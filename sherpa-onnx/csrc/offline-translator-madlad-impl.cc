// sherpa-onnx/csrc/offline-translator-madlad-impl.cc
//
// Copyright (c)  2026  Language Weaver

#include "sherpa-onnx/csrc/offline-translator-madlad-impl.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/session.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

namespace {

std::string NormalizeLangCode(const std::string &lang) {
  std::string out;
  out.reserve(lang.size());
  for (unsigned char c : lang) {
    if (std::isspace(c)) continue;
    out.push_back(static_cast<char>(std::tolower(c)));
  }
  return out;
}

std::string CanonicalMadladLangTag(const std::string &tgt_lang) {
  std::string code = NormalizeLangCode(tgt_lang);
  if (code.empty()) return code;
  // Strip optional "<2...>" wrapper if caller passed a raw MADLAD tag.
  if (code.size() > 3 && code[0] == '<' && code[1] == '2' &&
      code.back() == '>') {
    code = code.substr(2, code.size() - 3);
  }
  return code;
}

std::string ParentDir(const std::string &path) {
  size_t pos = path.find_last_of("/\\");
  if (pos == std::string::npos) return {};
  return path.substr(0, pos + 1);
}

// Crop a [1, H, P_new, D] float KV tensor along axis 2 to [1, H, keep_len, D].
Ort::Value CropKvTensor(const Ort::Value &src, int64_t keep_len,
                        Ort::AllocatorWithDefaultOptions &allocator) {
  auto shape = src.GetTensorTypeAndShapeInfo().GetShape();
  if (shape.size() != 4 || shape[0] != 1) {
    throw std::runtime_error("Unexpected MADLAD KV tensor rank/batch");
  }
  const int64_t heads = shape[1];
  const int64_t cur_len = shape[2];
  const int64_t dim = shape[3];
  std::array<int64_t, 4> dst_shape = {1, heads, keep_len, dim};
  Ort::Value dst = Ort::Value::CreateTensor<float>(
      allocator, dst_shape.data(), dst_shape.size());
  if (keep_len > 0) {
    const float *src_ptr = src.GetTensorData<float>();
    float *dst_ptr = dst.GetTensorMutableData<float>();
    const size_t row_bytes = static_cast<size_t>(keep_len * dim) * sizeof(float);
    for (int64_t h = 0; h < heads; ++h) {
      std::memcpy(dst_ptr + h * keep_len * dim, src_ptr + h * cur_len * dim,
                  row_bytes);
    }
  }
  return dst;
}

}  // namespace

OfflineTranslatorMadladImpl::OfflineTranslatorMadladImpl(
    const OfflineTranslatorConfig &config)
    : config_(config),
      tokenizer_(config.model.madlad.tokenizer),
      env_(ORT_LOGGING_LEVEL_ERROR),
      sess_opts_(GetSessionOptions(config.model)),
      allocator_{},
      cpu_mem_info_(
          Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault)) {
  encoder_sess_ = std::make_unique<Ort::Session>(
      env_, SHERPA_ONNX_TO_ORT_PATH(config.model.madlad.encoder), sess_opts_);

  std::string decoder_path = config.model.madlad.decoder;
  std::string cross_path = config.model.madlad.second_token_cross;
  const std::string dec_dir = ParentDir(decoder_path);
  if (config.model.madlad.use_draft) {
    if (cross_path.empty()) {
      std::string candidate_cross = dec_dir + "second_token_cross.onnx";
      if (FileExists(candidate_cross)) {
        cross_path = candidate_cross;
      }
    }
    if (!cross_path.empty() && EndsWith(decoder_path, "decoder_with_past.onnx")) {
      std::string candidate_dec = dec_dir + "decoder_second_token.onnx";
      if (FileExists(candidate_dec)) {
        decoder_path = candidate_dec;
      }
    }
  }

  decoder_sess_ = std::make_unique<Ort::Session>(
      env_, SHERPA_ONNX_TO_ORT_PATH(decoder_path), sess_opts_);

  GetInputNames(encoder_sess_.get(), &enc_input_names_, &enc_input_names_ptr_);
  GetOutputNames(encoder_sess_.get(), &enc_output_names_,
                 &enc_output_names_ptr_);
  GetInputNames(decoder_sess_.get(), &dec_input_names_, &dec_input_names_ptr_);
  GetOutputNames(decoder_sess_.get(), &dec_output_names_,
                 &dec_output_names_ptr_);

  for (size_t i = 0; i < enc_output_names_.size(); ++i) {
    enc_output_index_[enc_output_names_[i]] = i;
  }

  bool found_logits = false;
  bool found_tokens = false;
  bool found_accepted = false;
  bool found_guess = false;
  for (size_t i = 0; i < dec_output_names_.size(); ++i) {
    const std::string &name = dec_output_names_[i];
    if (name == "logits") {
      logits_out_index_ = i;
      found_logits = true;
    } else if (name == "tokens") {
      tokens_out_index_ = i;
      found_tokens = true;
    } else if (name == "accepted") {
      accepted_out_index_ = i;
      found_accepted = true;
    } else if (name == "guess") {
      guess_out_index_ = i;
      found_guess = true;
    } else if (name.compare(0, 8, "present.") == 0) {
      std::string past_name = "past." + name.substr(8);
      past_to_present_out_index_[past_name] = i;
    }
  }

  if (found_tokens && found_accepted && found_guess) {
    has_second_token_ = true;
    if (cross_path.empty()) {
      std::string candidate_cross = dec_dir + "second_token_cross.onnx";
      if (FileExists(candidate_cross)) {
        cross_path = candidate_cross;
      }
    }
    if (cross_path.empty() || !FileExists(cross_path)) {
      throw std::runtime_error(
          "MADLAD second-token decoder requires second_token_cross.onnx "
          "(pass --madlad-second-token-cross or place beside decoder)");
    }
    if (enc_output_index_.find("last_hidden_state") ==
        enc_output_index_.end()) {
      throw std::runtime_error(
          "MADLAD encoder ONNX model is missing 'last_hidden_state' output "
          "required for second-token decoding");
    }
    second_token_cross_sess_ = std::make_unique<Ort::Session>(
        env_, SHERPA_ONNX_TO_ORT_PATH(cross_path), sess_opts_);
    GetInputNames(second_token_cross_sess_.get(), &st_cross_input_names_,
                  &st_cross_input_names_ptr_);
    GetOutputNames(second_token_cross_sess_.get(), &st_cross_output_names_,
                   &st_cross_output_names_ptr_);
    for (size_t i = 0; i < st_cross_output_names_.size(); ++i) {
      st_cross_output_index_[st_cross_output_names_[i]] = i;
    }
  } else if (!found_logits) {
    throw std::runtime_error(
        "MADLAD decoder ONNX model is missing required 'logits' (or "
        "'tokens'/'accepted'/'guess') outputs");
  }

  // Infer num_heads and head_dim from the first `past.*.key` input shape
  // ([B, num_heads, P, head_dim]).
  for (size_t i = 0; i < dec_input_names_.size(); ++i) {
    if (dec_input_names_[i] == "tgt_lang_id") {
      has_tgt_lang_cond_ = true;
    } else if (dec_input_names_[i].compare(0, 5, "past.") == 0) {
      auto type_info = decoder_sess_->GetInputTypeInfo(i);
      auto shape = type_info.GetTensorTypeAndShapeInfo().GetShape();
      if (shape.size() == 4) {
        if (shape[1] > 0) num_heads_ = shape[1];
        if (shape[3] > 0) head_dim_ = shape[3];
      }
    }
  }

  if (has_tgt_lang_cond_) {
    Ort::ModelMetadata meta = decoder_sess_->GetModelMetadata();
    std::string langs_csv =
        LookupCustomModelMetaData(meta, "tgt_lang_cond_langs", allocator_);
    if (langs_csv.empty()) {
      throw std::runtime_error(
          "MADLAD decoder declares 'tgt_lang_id' input but is missing "
          "'tgt_lang_cond_langs' ONNX model metadata");
    }
    std::stringstream ss(langs_csv);
    std::string item;
    int64_t idx = 0;
    while (std::getline(ss, item, ',')) {
      tgt_lang_to_id_[NormalizeLangCode(item)] = idx++;
    }
  }

  if (config_.model.debug) {
    SHERPA_ONNX_LOGE(
        "MADLAD loaded: vocab=%lld, enc_outs=%zu, dec_ins=%zu, "
        "num_heads=%lld, head_dim=%lld, tgt_lang_cond=%s (%zu langs), "
        "second_token_draft=%s (%s)",
        static_cast<long long>(tokenizer_.VocabSize()),
        enc_output_names_.size(), dec_input_names_.size(),
        static_cast<long long>(num_heads_), static_cast<long long>(head_dim_),
        has_tgt_lang_cond_ ? "true" : "false", tgt_lang_to_id_.size(),
        has_second_token_ ? "true" : "false", decoder_path.c_str());
  }
}

int64_t OfflineTranslatorMadladImpl::ResolveTgtLangId(
    const std::string &tgt_lang) const {
  std::string code = CanonicalMadladLangTag(tgt_lang);
  auto it = tgt_lang_to_id_.find(code);
  if (it != tgt_lang_to_id_.end()) {
    return it->second;
  }
  // Map Norwegian macro-code "no" -> "nb" when checkpoint indexes "nb".
  if (code == "no") {
    auto nb = tgt_lang_to_id_.find("nb");
    if (nb != tgt_lang_to_id_.end()) return nb->second;
  }
  // Fall back to <unk> (index 0, zeroed embedding row for lang_emb_prefix).
  return 0;
}

std::string OfflineTranslatorMadladImpl::Translate(
    const std::string &text, const std::string & /*src_lang*/,
    const std::string &tgt_lang) const {
  if (text.empty()) {
    return {};
  }

  const std::string tgt_code = CanonicalMadladLangTag(tgt_lang);
  if (tgt_code.empty()) {
    throw std::invalid_argument(
        "MADLAD Translate requires a non-empty target language code");
  }

  // Format `<2TARGET> SOURCE` without forcing NFC (Main49/Main69 are
  // NFC/NFD-closed and Bengali is NFD-sensitive).
  std::string prefixed;
  prefixed.reserve(tgt_code.size() + 4 + text.size());
  prefixed.append("<2");
  prefixed.append(tgt_code);
  prefixed.append("> ");
  prefixed.append(text);

  std::vector<int64_t> src_ids = tokenizer_.Encode(prefixed, /*add_eos=*/true);
  if (src_ids.empty()) {
    return {};
  }

  std::lock_guard<std::mutex> lock(run_mutex_);

  const int64_t src_len = static_cast<int64_t>(src_ids.size());
  std::array<int64_t, 2> enc_ids_shape = {1, src_len};
  std::array<int64_t, 1> enc_len_shape = {1};
  int64_t src_len_val = src_len;

  std::vector<Ort::Value> enc_inputs;
  enc_inputs.reserve(enc_input_names_.size());
  for (const auto &name : enc_input_names_) {
    if (name == "input_ids") {
      enc_inputs.push_back(Ort::Value::CreateTensor<int64_t>(
          cpu_mem_info_, src_ids.data(), src_ids.size(), enc_ids_shape.data(),
          enc_ids_shape.size()));
    } else if (name == "input_lengths") {
      enc_inputs.push_back(Ort::Value::CreateTensor<int64_t>(
          cpu_mem_info_, &src_len_val, 1, enc_len_shape.data(),
          enc_len_shape.size()));
    } else {
      throw std::runtime_error("Unexpected MADLAD encoder input: " + name);
    }
  }

  auto enc_outputs = encoder_sess_->Run(
      Ort::RunOptions{nullptr}, enc_input_names_ptr_.data(), enc_inputs.data(),
      enc_inputs.size(), enc_output_names_ptr_.data(),
      enc_output_names_ptr_.size());

  // Initialize empty KV cache (P = 0) for every `past.*` decoder input.
  std::unordered_map<std::string, Ort::Value> past_kv;
  std::array<int64_t, 4> empty_kv_shape = {1, num_heads_, 0, head_dim_};
  float dummy_float = 0.0f;
  for (const auto &name : dec_input_names_) {
    if (name.compare(0, 5, "past.") == 0) {
      past_kv.emplace(name, Ort::Value::CreateTensor<float>(
                                cpu_mem_info_, &dummy_float, 0,
                                empty_kv_shape.data(), empty_kv_shape.size()));
    }
  }

  const int64_t eos_id = tokenizer_.EosId();
  int64_t tgt_lang_id = has_tgt_lang_cond_ ? ResolveTgtLangId(tgt_code) : 0;
  std::array<int64_t, 1> scalar_b_shape = {1};

  std::vector<int64_t> generated;
  const int32_t max_steps = config_.model.madlad.max_new_tokens;
  generated.reserve(static_cast<size_t>(max_steps));

  if (has_second_token_) {
    // Pre-project encoder last_hidden_state once for the second-token head.
    std::vector<Ort::Value> st_cross_inputs;
    st_cross_inputs.reserve(st_cross_input_names_.size());
    for (const auto &name : st_cross_input_names_) {
      auto it = enc_output_index_.find(name);
      if (it == enc_output_index_.end()) {
        throw std::runtime_error(
            "Missing encoder output for second_token_cross: " + name);
      }
      st_cross_inputs.push_back(View(&enc_outputs[it->second]));
    }
    auto st_cross_outputs = second_token_cross_sess_->Run(
        Ort::RunOptions{nullptr}, st_cross_input_names_ptr_.data(),
        st_cross_inputs.data(), st_cross_inputs.size(),
        st_cross_output_names_ptr_.data(), st_cross_output_names_ptr_.size());

    std::vector<int64_t> step_ids = {tokenizer_.BosId()};
    int32_t draft_guesses = 0;
    int32_t draft_hits = 0;
    int32_t passes = 0;
    bool draft_active = true;
    constexpr int32_t kMinAdaptiveChecks = 6;

    bool done = false;
    while (!done && static_cast<int32_t>(generated.size()) < max_steps) {
      std::array<int64_t, 2> dec_ids_shape = {
          1, static_cast<int64_t>(step_ids.size())};
      std::vector<Ort::Value> dec_inputs;
      dec_inputs.reserve(dec_input_names_.size());

      for (const auto &name : dec_input_names_) {
        if (name == "input_ids") {
          dec_inputs.push_back(Ort::Value::CreateTensor<int64_t>(
              cpu_mem_info_, step_ids.data(), step_ids.size(),
              dec_ids_shape.data(), dec_ids_shape.size()));
        } else if (name == "input_lengths") {
          dec_inputs.push_back(Ort::Value::CreateTensor<int64_t>(
              cpu_mem_info_, &src_len_val, 1, scalar_b_shape.data(),
              scalar_b_shape.size()));
        } else if (name == "tgt_lang_id") {
          dec_inputs.push_back(Ort::Value::CreateTensor<int64_t>(
              cpu_mem_info_, &tgt_lang_id, 1, scalar_b_shape.data(),
              scalar_b_shape.size()));
        } else if (name.compare(0, 6, "cross.") == 0) {
          auto it = enc_output_index_.find(name);
          if (it == enc_output_index_.end()) {
            throw std::runtime_error("Missing encoder cross output: " + name);
          }
          dec_inputs.push_back(View(&enc_outputs[it->second]));
        } else if (name.compare(0, 19, "second_token.cross.") == 0) {
          auto it = st_cross_output_index_.find(name);
          if (it == st_cross_output_index_.end()) {
            throw std::runtime_error("Missing second_token_cross output: " +
                                     name);
          }
          dec_inputs.push_back(View(&st_cross_outputs[it->second]));
        } else if (name.compare(0, 5, "past.") == 0) {
          auto it = past_kv.find(name);
          if (it == past_kv.end()) {
            throw std::runtime_error("Missing decoder past KV: " + name);
          }
          dec_inputs.push_back(View(&it->second));
        } else {
          throw std::runtime_error("Unexpected MADLAD decoder input: " + name);
        }
      }

      auto dec_outputs = decoder_sess_->Run(
          Ort::RunOptions{nullptr}, dec_input_names_ptr_.data(),
          dec_inputs.data(), dec_inputs.size(), dec_output_names_ptr_.data(),
          dec_output_names_ptr_.size());
      ++passes;

      const int64_t fed_count = static_cast<int64_t>(step_ids.size());
      const int64_t *tokens_ptr =
          dec_outputs[tokens_out_index_].GetTensorData<int64_t>();
      int64_t keep =
          dec_outputs[accepted_out_index_].GetTensorData<int64_t>()[0];
      if (keep < 1) keep = 1;
      if (keep > fed_count) keep = fed_count;
      const int64_t guess =
          dec_outputs[guess_out_index_].GetTensorData<int64_t>()[0];

      draft_guesses += static_cast<int32_t>(fed_count - 1);
      draft_hits += static_cast<int32_t>(keep - 1);
      if (draft_active && draft_guesses >= kMinAdaptiveChecks &&
          draft_hits * 4 < draft_guesses) {
        draft_active = false;
      }

      for (int64_t j = 0; j < keep; ++j) {
        if (tokens_ptr[j] == eos_id) {
          done = true;
          break;
        }
        generated.push_back(tokens_ptr[j]);
        if (static_cast<int32_t>(generated.size()) >= max_steps) {
          done = true;
          break;
        }
      }
      if (done) break;

      const int64_t drop = fed_count - keep;
      for (const auto &kv : past_to_present_out_index_) {
        if (drop == 0) {
          past_kv.insert_or_assign(kv.first, std::move(dec_outputs[kv.second]));
        } else {
          auto shape =
              dec_outputs[kv.second].GetTensorTypeAndShapeInfo().GetShape();
          const int64_t keep_len = shape[2] - drop;
          past_kv.insert_or_assign(
              kv.first, CropKvTensor(dec_outputs[kv.second], keep_len,
                                     allocator_));
        }
      }

      const int64_t last_tok = tokens_ptr[keep - 1];
      if (draft_active) {
        step_ids = {last_tok, guess};
      } else {
        step_ids = {last_tok};
      }
    }

    if (config_.model.debug) {
      SHERPA_ONNX_LOGE(
          "MADLAD draft decode: tokens=%zu, passes=%d, hits=%d/%d (%.1f%%), "
          "draft_active_end=%s",
          generated.size(), passes, draft_hits, draft_guesses,
          draft_guesses > 0 ? (100.0 * draft_hits / draft_guesses) : 0.0,
          draft_active ? "true" : "false");
    }

    return tokenizer_.Decode(generated);
  }

  int64_t cur_tok = tokenizer_.BosId();
  std::array<int64_t, 2> dec_ids_shape = {1, 1};

  for (int32_t step = 0; step < max_steps; ++step) {
    std::vector<Ort::Value> dec_inputs;
    dec_inputs.reserve(dec_input_names_.size());

    for (const auto &name : dec_input_names_) {
      if (name == "input_ids") {
        dec_inputs.push_back(Ort::Value::CreateTensor<int64_t>(
            cpu_mem_info_, &cur_tok, 1, dec_ids_shape.data(),
            dec_ids_shape.size()));
      } else if (name == "input_lengths") {
        dec_inputs.push_back(Ort::Value::CreateTensor<int64_t>(
            cpu_mem_info_, &src_len_val, 1, scalar_b_shape.data(),
            scalar_b_shape.size()));
      } else if (name == "tgt_lang_id") {
        dec_inputs.push_back(Ort::Value::CreateTensor<int64_t>(
            cpu_mem_info_, &tgt_lang_id, 1, scalar_b_shape.data(),
            scalar_b_shape.size()));
      } else if (name.compare(0, 6, "cross.") == 0) {
        auto it = enc_output_index_.find(name);
        if (it == enc_output_index_.end()) {
          throw std::runtime_error("Missing encoder cross output: " + name);
        }
        dec_inputs.push_back(View(&enc_outputs[it->second]));
      } else if (name.compare(0, 5, "past.") == 0) {
        auto it = past_kv.find(name);
        if (it == past_kv.end()) {
          throw std::runtime_error("Missing decoder past KV: " + name);
        }
        dec_inputs.push_back(View(&it->second));
      } else {
        throw std::runtime_error("Unexpected MADLAD decoder input: " + name);
      }
    }

    auto dec_outputs = decoder_sess_->Run(
        Ort::RunOptions{nullptr}, dec_input_names_ptr_.data(),
        dec_inputs.data(), dec_inputs.size(), dec_output_names_ptr_.data(),
        dec_output_names_ptr_.size());

    // Argmax over logits [1, 1, V].
    const Ort::Value &logits = dec_outputs[logits_out_index_];
    auto shape = logits.GetTensorTypeAndShapeInfo().GetShape();
    const int64_t vocab_size = shape.back();
    const float *data = logits.GetTensorData<float>();
    const float *best = std::max_element(data, data + vocab_size);
    int64_t next_tok = static_cast<int64_t>(best - data);

    if (next_tok == eos_id) {
      break;
    }
    generated.push_back(next_tok);
    cur_tok = next_tok;

    // Advance KV cache: move present.* outputs into past_kv.
    for (const auto &kv : past_to_present_out_index_) {
      past_kv.insert_or_assign(kv.first, std::move(dec_outputs[kv.second]));
    }
  }

  return tokenizer_.Decode(generated);
}

}  // namespace sherpa_onnx
