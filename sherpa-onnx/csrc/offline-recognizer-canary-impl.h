// sherpa-onnx/csrc/offline-recognizer-canary-impl.h
//
// Copyright (c)  2025  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_CANARY_IMPL_H_
#define SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_CANARY_IMPL_H_

#include <algorithm>
#include <cmath>
#include <ios>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/autoregressive-repetition-guard.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/offline-canary-beam-search.h"
#include "sherpa-onnx/csrc/offline-canary-model.h"
#include "sherpa-onnx/csrc/offline-recognizer-impl.h"
#include "sherpa-onnx/csrc/offline-recognizer.h"
#include "sherpa-onnx/csrc/offline-stream-encoder.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/speech-token-bounds.h"
#include "sherpa-onnx/csrc/symbol-table.h"
#include "sherpa-onnx/csrc/utils.h"

namespace sherpa_onnx {

// The greedy decoder in this file treats eos as "end of transcript". For
// audio that contains signal, eos can win the argmax at the very first
// generated position only as a numerical near-tie (a 0.1% amplitude change
// of the input flips the result; see
// https://github.com/k2-fsa/sherpa-onnx/issues/3919). Once eos has been
// generated, the decoder keeps emitting eos, so the whole transcript would
// be lost and the result would silently be an empty string.
//
// To avoid that, eos is never selected as the first token of an utterance
// that contains signal. For silence, eos is the model's correct
// "nothing was said" answer, so it is kept there.
//
// Silence is detected on the normalized fbank features returned by
// OfflineStream::GetFrames(). Those features are scale invariant, so the
// recording level does not matter. For
// sherpa-onnx-nemo-canary-180m-flash-en-es-de-fr-int8, digital silence gives
// a max |feature| of about 0.09 while any audio with content stays above 4,
// regardless of its level.
inline constexpr float kCanarySilenceFeatureAbsMax = 1.0f;

inline bool CanaryHasSignal(const float *features, int32_t n) {
  float abs_max = 0;
  for (int32_t i = 0; i != n; ++i) {
    abs_max = std::max(abs_max, std::abs(features[i]));
  }

  return abs_max > kCanarySilenceFeatureAbsMax;
}

inline int32_t SelectCanaryFirstToken(const float *logits, int32_t vocab_size,
                                      int32_t eos_id, bool has_signal) {
  int32_t first = static_cast<int32_t>(
      std::distance(logits, std::max_element(logits, logits + vocab_size)));

  if (first != eos_id || !has_signal) {
    return first;
  }

  SHERPA_ONNX_LOGE(
      "The first generated token is <|endoftext|> for audio that contains "
      "signal. Using the best non-eos token instead, otherwise the "
      "transcript would be empty (see issue #3919)");

  int32_t best = eos_id;
  float best_logit = 0;
  for (int32_t i = 0; i != vocab_size; ++i) {
    if (i == eos_id) {
      continue;
    }

    if (best == eos_id || logits[i] > best_logit) {
      best = i;
      best_logit = logits[i];
    }
  }

  return best;
}

// A canary language token is <|xx|> with a two-letter (ISO 639-1) code:
// <|en|>, <|it|>, ... Longer bracketed specials (<|pnc|>, <|noitn|>,
// <|startoftranscript|>, timestamp tokens) are not languages.
inline bool ParseCanaryLangToken(const std::string &token, std::string *code) {
  if (token.size() != 6 || token[0] != '<' || token[1] != '|' ||
      token[4] != '|' || token[5] != '>') {
    return false;
  }
  if (token[2] < 'a' || token[2] > 'z' || token[3] < 'a' || token[3] > 'z') {
    return false;
  }
  *code = token.substr(2, 2);
  return true;
}

// Derive the language -> token-id map from the model's own vocab instead of
// a hardcoded four-entry list, so multilingual exports (canary-1b-v2: 25
// languages) work without code changes. For canary-180m-flash, whose vocab
// carries exactly <|en|>, <|es|>, <|de|>, <|fr|>, the result is identical
// to the previous hardcoded map.
inline std::unordered_map<std::string, int32_t> DeriveCanaryLang2Id(
    const std::unordered_map<std::string, int32_t> &sym2id) {
  std::unordered_map<std::string, int32_t> ans;
  std::string code;
  for (const auto &p : sym2id) {
    if (ParseCanaryLangToken(p.first, &code)) {
      ans[code] = p.second;
    }
  }
  return ans;
}

// Resolve src/tgt_lang against the derived map. A KNOWN code passes through;
// an unknown code warns and falls back to en (or the first language the
// vocab has) instead of silently switching; an empty code keeps the
// historical silent en fallback.
inline int32_t ResolveCanaryLang(
    const std::unordered_map<std::string, int32_t> &lang2id,
    const std::string &lang, const char *which) {
  if (!lang.empty()) {
    auto it = lang2id.find(lang);
    if (it != lang2id.end()) {
      return it->second;
    }
  }

  std::string chosen = "en";
  if (lang2id.find("en") == lang2id.end()) {
    // Deterministic across implementations: the language with the lowest
    // token id (unordered_map order would be unspecified). lang2id is never
    // empty here: PostInit exits at load time when the vocab carries no
    // language tokens.
    auto min_id = std::min_element(
        lang2id.begin(), lang2id.end(),
        [](const auto &a, const auto &b) { return a.second < b.second; });
    chosen = min_id->first;
  }
  if (!lang.empty()) {
    SHERPA_ONNX_LOGE("Canary %s_lang '%s' is not offered by this model; "
                     "falling back to '%s'",
                     which, lang.c_str(), chosen.c_str());
  }
  return lang2id.at(chosen);
}

class OfflineRecognizerCanaryImpl : public OfflineRecognizerImpl {
 public:
  explicit OfflineRecognizerCanaryImpl(const OfflineRecognizerConfig &config)
      : OfflineRecognizerImpl(config),
        config_(config),
        symbol_table_(config_.model_config.tokens),
        model_(std::make_unique<OfflineCanaryModel>(config_.model_config)) {
    PostInit();
  }

  template <typename Manager>
  explicit OfflineRecognizerCanaryImpl(Manager *mgr,
                                       const OfflineRecognizerConfig &config)
      : OfflineRecognizerImpl(mgr, config),
        config_(config),
        symbol_table_(mgr, config_.model_config.tokens),
        model_(
            std::make_unique<OfflineCanaryModel>(mgr, config_.model_config)) {
    PostInit();
  }

  std::unique_ptr<OfflineStream> CreateStream() const override {
    return std::make_unique<OfflineStream>(config_.feat_config);
  }

  bool HonorsEncoderOptions() const override { return true; }

  void EncodeStreams(OfflineStream **ss, int32_t n) const override {
    encoder_->Encode(ss, n);
  }

  void DecodeStreams(OfflineStream **ss, int32_t n) const override {
    if (encoder_->Active() || (n > 1 && model_->FixedEncoderBatch() > 1) ||
        AnyHasEncoderOutput(ss, n)) {
      EncodeStreams(ss, n);
    }
    for (int32_t i = 0; i < n; ++i) {
      DecodeStream(ss[i]);
    }
  }

  void DecodeStream(OfflineStream *s) const {
    std::vector<float> frames = s->GetFrames();
    std::vector<int32_t> tokens;
    if (s->HasEncoderOutput()) {
      // The pieces of a long utterance are searched one at a time and
      // their tokens joined; an utterance encoded whole is one piece.
      int32_t item = 0;
      auto batch = s->TakeEncoderOutput(&item);
      int64_t dim = batch->Dim();
      const auto feat_dim = static_cast<size_t>(s->FeatureDim());
      const auto pieces = batch->Pieces(item);
      for (const auto &piece : pieces) {
        int64_t time = piece.end - piece.begin;
        if (time == 0) continue;
        // The piece's own features: whether it has signal, and its share
        // of the utterance's token bounds.
        const size_t from = piece.input_begin * feat_dim;
        const size_t to = std::min(frames.size(), piece.input_end * feat_dim);
        const bool has_signal = HasSignal(frames.data() + from, to - from);
        // A silent piece of a recording has no text; the search could only
        // invent some.
        if (pieces.size() > 1 && !has_signal) continue;
        std::array<int64_t, 3> shape{1, time, dim};
        Ort::Value enc_states = Ort::Value::CreateTensor<float>(
            model_->Allocator(), shape.data(), 3);
        std::copy_n(batch->Row(item) + static_cast<size_t>(piece.begin) * dim,
                    static_cast<size_t>(time) * dim,
                    enc_states.GetTensorMutableData<float>());
        std::array<int64_t, 2> mask_shape{1, time};
        Ort::Value enc_mask = Ort::Value::CreateTensor<bool>(
            model_->Allocator(), mask_shape.data(), 2);
        std::fill_n(enc_mask.GetTensorMutableData<bool>(), time, true);
        auto piece_tokens = Search(
            s, has_signal, static_cast<double>(to - from) / frames.size(),
            std::move(enc_states), std::move(enc_mask));
        tokens.insert(tokens.end(), piece_tokens.begin(), piece_tokens.end());
      }
    } else {
      auto enc_out = RunEncoder(frames);
      // enc_out[1] is discarded
      tokens = Search(s, HasSignal(frames.data(), frames.size()), 1.0,
                      std::move(enc_out[0]), std::move(enc_out[2]));
    }

    auto r = Convert(tokens);

    r.text = ApplyInverseTextNormalization(std::move(r.text));
    r.text = ApplyHomophoneReplacer(std::move(r.text));

    s->SetResult(r);
  }

  // Whether n feature values hold more than silence.
  bool HasSignal(const float *features, size_t n) const {
    if (config_.feat_config.nemo_normalize_in_stream) {
      return CanaryHasSignal(features, static_cast<int32_t>(n));
    }
    if (n == 0) return false;
    auto mm = std::minmax_element(features, features + n);
    return (*mm.second - *mm.first) > 1e-3f;
  }

  // One search over encoder states that came from `fraction` of the
  // stream's frames, which have signal or not. Returns the tokens without
  // the final eos.
  std::vector<int32_t> Search(OfflineStream *s, bool has_signal,
                              double fraction, Ort::Value enc_states,
                              Ort::Value enc_mask) const {
    auto meta = model_->GetModelMetadata();
    std::vector<int32_t> decoder_input = GetInitialDecoderInput(*s);
    auto decoder_states = model_->GetInitialDecoderStates();
    Ort::Value logits{nullptr};

    for (int32_t i = 0; i < decoder_input.size(); ++i) {
      std::tie(logits, decoder_states) =
          RunDecoder(decoder_input[i], i, std::move(decoder_states),
                     View(&enc_states), View(&enc_mask));
    }

    int32_t eos = symbol_table_["<|endoftext|>"];

    int32_t num_feature_frames =
        enc_states.GetTensorTypeAndShapeInfo().GetShape()[1] *
        meta.subsampling_factor;

    // Assume 30 tokens per second. It is to avoid the following for loop
    // running indefinitely.
    int32_t num_tokens =
        static_cast<int32_t>(num_feature_frames / 100.0 * 30) + 1;
    int32_t min_tokens = 0;
    if (!config_.fusion.speech_token_bounds.empty()) {
      SpeechTokenBoundsConfig sb_cfg;
      if (SpeechTokenBoundsConfig::ParseJson(config_.fusion.speech_token_bounds,
                                             &sb_cfg)) {
        auto tb = ScaleSpeechTokenBounds(
            ComputeSpeechTokenBounds(*s, sb_cfg, /*model_max_ctx=*/0,
                                     /*fallback_max_tokens_per_second=*/30),
            fraction);
        num_tokens = tb.max_tokens;
        min_tokens = tb.min_tokens;
      }
    }

    std::vector<int32_t> tokens;
    if (beam_) {
      tokens = beam_->Decode(std::move(logits), std::move(decoder_states),
                             std::move(enc_states), std::move(enc_mask),
                             static_cast<int32_t>(decoder_input.size()), eos,
                             num_tokens, has_signal, min_tokens);
    } else {
      tokens = {SelectCanaryFirstToken(logits.GetTensorData<float>(),
                                       meta.vocab_size, eos, has_signal)};

      for (int32_t i = 1; i <= num_tokens; ++i) {
        if (tokens.back() == eos) {
          break;
        }

        std::tie(logits, decoder_states) = RunDecoder(
            tokens.back(), decoder_input.size() + i - 1,
            std::move(decoder_states), View(&enc_states), View(&enc_mask));
        if (config_.fusion.loop_guard.Enabled()) {
          tokens.push_back(SelectGuardedGreedyToken(
              logits.GetTensorData<float>(), meta.vocab_size, eos, tokens,
              config_.fusion.loop_guard));
        } else {
          tokens.push_back(GetMaxTokenId(&logits));
        }
      }

      // remove the last eos token
      tokens.pop_back();
    }

    return tokens;
  }

  OfflineRecognizerConfig GetConfig() const override { return config_; }

  void SetConfig(const OfflineRecognizerConfig &config) override {
    config_.model_config.canary.src_lang = config.model_config.canary.src_lang;
    config_.model_config.canary.tgt_lang = config.model_config.canary.tgt_lang;
    config_.model_config.canary.use_pnc = config.model_config.canary.use_pnc;

    const auto &meta = model_->GetModelMetadata();
    src_lang_id_ =
        ResolveCanaryLang(meta.lang2id, config.model_config.canary.src_lang, "src");
    tgt_lang_id_ =
        ResolveCanaryLang(meta.lang2id, config.model_config.canary.tgt_lang, "tgt");

    // we don't change the config_ in the base class
  }

 private:
  OfflineRecognitionResult Convert(const std::vector<int32_t> &tokens) const {
    OfflineRecognitionResult r;
    r.tokens.reserve(tokens.size());

    std::string text;
    for (auto i : tokens) {
      if (!symbol_table_.Contains(i)) {
        continue;
      }

      const auto &s = symbol_table_[i];
      text += s;
      r.tokens.push_back(s);
    }

    r.text = std::move(text);

    return r;
  }

  int32_t GetMaxTokenId(Ort::Value *logits) const {
    // logits is of shape (1, 1, vocab_size)
    auto meta = model_->GetModelMetadata();
    const float *p_logits = logits->GetTensorData<float>();

    int32_t max_token_id = static_cast<int32_t>(std::distance(
        p_logits, std::max_element(p_logits, p_logits + meta.vocab_size)));

    return max_token_id;
  }

  std::vector<Ort::Value> RunEncoder(std::vector<float> &frames) const {
    auto memory_info =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

    int32_t feat_dim = config_.feat_config.feature_dim;

    int32_t num_frames = frames.size() / feat_dim;

    std::array<int64_t, 3> shape = {1, num_frames, feat_dim};

    Ort::Value x = Ort::Value::CreateTensor(
        memory_info, frames.data(), frames.size(), shape.data(), shape.size());

    int64_t x_length_scalar = num_frames;
    std::array<int64_t, 1> x_length_shape = {1};
    Ort::Value x_length =
        Ort::Value::CreateTensor(memory_info, &x_length_scalar, 1,
                                 x_length_shape.data(), x_length_shape.size());
    return model_->ForwardEncoder(std::move(x), std::move(x_length));
  }

  std::pair<Ort::Value, std::vector<Ort::Value>> RunDecoder(
      int32_t token, int32_t pos, std::vector<Ort::Value> decoder_states,
      Ort::Value enc_states, Ort::Value enc_mask) const {
    auto memory_info =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

    std::array<int64_t, 2> shape = {1, 2};
    std::array<int32_t, 2> _decoder_input = {token, pos};

    Ort::Value decoder_input = Ort::Value::CreateTensor(
        memory_info, _decoder_input.data(), _decoder_input.size(), shape.data(),
        shape.size());

    return model_->ForwardDecoder(std::move(decoder_input),
                                  std::move(decoder_states),
                                  std::move(enc_states), std::move(enc_mask));
  }

  // see
  // https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/nemo/canary/test_180m_flash.py#L242
  std::vector<int32_t> GetInitialDecoderInput(
      const OfflineStream &stream) const {
    auto canary_config = config_.model_config.canary;
    const auto &meta = model_->GetModelMetadata();

    // Per-stream languages take precedence over the recognizer-level config:
    // one recognizer can decode streams with different languages. Only
    // present options are resolved here (and warned once each); absent ones
    // reuse the ids cached at PostInit/SetConfig time.

    std::vector<int32_t> decoder_input(9);
    decoder_input[0] = symbol_table_["<|startofcontext|>"];
    decoder_input[1] = symbol_table_["<|startoftranscript|>"];
    decoder_input[2] = symbol_table_["<|emo:undefined|>"];

    decoder_input[3] =
        stream.HasOption("src_lang")
            ? ResolveCanaryLang(meta.lang2id, stream.GetOption("src_lang"), "src")
            : src_lang_id_;
    decoder_input[4] =
        stream.HasOption("tgt_lang")
            ? ResolveCanaryLang(meta.lang2id, stream.GetOption("tgt_lang"), "tgt")
            : tgt_lang_id_;

    if (canary_config.use_pnc) {
      decoder_input[5] = symbol_table_["<|pnc|>"];
    } else {
      decoder_input[5] = symbol_table_["<|nopnc|>"];
    }

    decoder_input[6] = symbol_table_["<|noitn|>"];
    decoder_input[7] = symbol_table_["<|notimestamp|>"];
    decoder_input[8] = symbol_table_["<|nodiarize|>"];

    return decoder_input;
  }

 private:
  // Recognizer-level language ids resolved once (PostInit/SetConfig), so an
  // unsupported config language warns once instead of on every stream.
  int32_t src_lang_id_ = -1;
  int32_t tgt_lang_id_ = -1;

  void PostInit() {
    auto &meta = model_->GetModelMetadata();
    config_.feat_config.feature_dim = meta.feat_dim;

    config_.feat_config.nemo_normalize_type = meta.normalize_type;

    config_.feat_config.dither = 0;
    config_.feat_config.remove_dc_offset = false;
    config_.feat_config.low_freq = 0;
    config_.feat_config.window_type = "hann";
    config_.feat_config.is_librosa = true;

    // Derived from the vocab (canary-1b-v2 and future multilingual exports
    // carry more than the four languages the 180m-flash port hardcoded).
    meta.lang2id = DeriveCanaryLang2Id(symbol_table_.sym2id());
    if (meta.lang2id.empty()) {
      SHERPA_ONNX_LOGE(
          "tokens.txt carries no canary language tokens <|xx|>; this does "
          "not look like a canary model. Language resolution is disabled.");
      SHERPA_ONNX_EXIT(-1);
    }

    // Resolve recognizer-level languages once: warns at load time for
    // unsupported codes and caches the ids for every later stream.
    src_lang_id_ =
        ResolveCanaryLang(meta.lang2id, config_.model_config.canary.src_lang, "src");
    tgt_lang_id_ =
        ResolveCanaryLang(meta.lang2id, config_.model_config.canary.tgt_lang, "tgt");

    if (symbol_table_.NumSymbols() != meta.vocab_size) {
      SHERPA_ONNX_LOGE("number of lines in tokens.txt %d != %d (vocab_size)",
                       symbol_table_.NumSymbols(), meta.vocab_size);
      SHERPA_ONNX_EXIT(-1);
    }

    if (config_.decoding_method == "modified_beam_search" ||
        config_.decoding_method == "prefix_beam_search" ||
        config_.decoding_method == "beam_search") {
      beam_ = std::make_unique<OfflineCanaryBeamSearch>(
          model_.get(), symbol_table_, config_.fusion,
          config_.max_active_paths);
    } else if (config_.decoding_method != "greedy_search") {
      SHERPA_ONNX_LOGE(
          "Unsupported decoding_method for Canary: '%s' "
          "(expected greedy_search, modified_beam_search, or "
          "prefix_beam_search)",
          config_.decoding_method.c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    OfflineEncoderAdapter adapter;
    adapter.allocator = model_->Allocator();
    adapter.subsampling_factor = meta.subsampling_factor;
    adapter.batch = model_->CanBatchEncoder();
    adapter.fixed_input_frames = model_->FixedEncoderFrames();
    // The fixed-length graph is exported without the length mask.
    adapter.continue_short_input = adapter.fixed_input_frames > 0;
    adapter.max_batch_size = model_->FixedEncoderBatch();
    adapter.search_per_window = true;
    adapter.encode = [model = model_.get()](Ort::Value features,
                                            Ort::Value lengths) {
      auto out = model->ForwardEncoder(std::move(features), std::move(lengths));
      std::vector<Ort::Value> ans;
      ans.reserve(2);
      ans.push_back(std::move(out[0]));
      ans.push_back(std::move(out[1]));
      return ans;
    };
    MoveStreamNormalizationToEncoder(config_.model_config.encoder,
                                     &config_.feat_config, &adapter);
    encoder_ = std::make_unique<OfflineStreamEncoder>(
        std::move(adapter), config_.model_config.encoder,
        config_.feat_config.frame_shift_ms);
  }

 private:
  OfflineRecognizerConfig config_;
  SymbolTable symbol_table_;
  std::unique_ptr<OfflineCanaryModel> model_;
  std::unique_ptr<OfflineCanaryBeamSearch> beam_;
  std::unique_ptr<OfflineStreamEncoder> encoder_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_CANARY_IMPL_H_
