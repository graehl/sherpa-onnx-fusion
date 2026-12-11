// sherpa-onnx/csrc/offline-recognizer-omnilingual-asr-llm-impl.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_OMNILINGUAL_ASR_LLM_IMPL_H_
#define SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_OMNILINGUAL_ASR_LLM_IMPL_H_

#include <algorithm>
#include <array>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/offline-model-config.h"
#include "sherpa-onnx/csrc/offline-omnilingual-asr-llm-beam-search.h"
#include "sherpa-onnx/csrc/offline-omnilingual-asr-llm-model.h"
#include "sherpa-onnx/csrc/offline-recognizer-impl.h"
#include "sherpa-onnx/csrc/offline-recognizer.h"
#include "sherpa-onnx/csrc/offline-stream-encoder.h"
#include "sherpa-onnx/csrc/speech-token-bounds.h"
#include "sherpa-onnx/csrc/symbol-table.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

class OfflineRecognizerOmnilingualAsrLlmImpl : public OfflineRecognizerImpl {
 public:
  explicit OfflineRecognizerOmnilingualAsrLlmImpl(
      const OfflineRecognizerConfig &config)
      : OfflineRecognizerImpl(config),
        config_(config),
        symbol_table_(config_.model_config.tokens),
        model_(std::make_unique<OfflineOmnilingualAsrLlmModel>(
            config.model_config)) {
    Init();
  }

  template <typename Manager>
  OfflineRecognizerOmnilingualAsrLlmImpl(Manager *mgr,
                                         const OfflineRecognizerConfig &config)
      : OfflineRecognizerImpl(mgr, config),
        config_(config),
        symbol_table_(mgr, config_.model_config.tokens),
        model_(std::make_unique<OfflineOmnilingualAsrLlmModel>(
            mgr, config.model_config)) {
    Init();
  }

  void Init() {
    const auto &meta = model_->GetModelMetadata();
    int32_t width = 1;
    if (config_.decoding_method == "modified_beam_search" ||
        config_.decoding_method == "prefix_beam_search" ||
        config_.decoding_method == "beam_search") {
      width = std::max<int32_t>(1, config_.max_active_paths);
    } else if (config_.decoding_method != "greedy_search") {
      SHERPA_ONNX_LOGE(
          "Unsupported decoding_method for OmniASR-LLM: '%s' "
          "(expected greedy_search, modified_beam_search, or "
          "prefix_beam_search)",
          config_.decoding_method.c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    decoder_ = std::make_unique<OfflineOmnilingualAsrLlmBeamSearch>(
        model_.get(), symbol_table_, config_.fusion, width);

    OfflineEncoderAdapter adapter;
    adapter.allocator = model_->Allocator();
    adapter.subsampling_factor = meta.subsampling_factor;
    adapter.fixed_feat_dim = 1;
    adapter.batch = model_->CanBatchEncoder();
    adapter.fixed_input_frames = model_->FixedEncoderSamples();
    adapter.max_batch_size = model_->FixedEncoderBatch();
    adapter.normalize = OfflineOmnilingualAsrLlmModel::NormalizeWaveform;
    adapter.encode = [model = model_.get()](Ort::Value samples,
                                            Ort::Value lengths) {
      return model->ForwardEncoder(std::move(samples), std::move(lengths));
    };
    const float sample_shift_ms =
        1000.0f / static_cast<float>(meta.sample_rate);
    encoder_ = std::make_unique<OfflineStreamEncoder>(
        std::move(adapter), config_.model_config.encoder, sample_shift_ms);
  }

  std::unique_ptr<OfflineStream> CreateStream() const override {
    return std::make_unique<OfflineStream>(OmnilingualAsrTag{});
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
    for (int32_t i = 0; i != n; ++i) {
      DecodeStream(ss[i]);
    }
  }

  OfflineRecognizerConfig GetConfig() const override { return config_; }

 private:
  int64_t ResolveLangId(const OfflineStream &s) const {
    const auto &meta = model_->GetModelMetadata();
    std::string lang = s.GetOption("language");
    if (lang.empty()) lang = config_.model_config.omnilingual_llm.language;
    if (lang.empty()) return 0;
    auto it = meta.lang2id.find(lang);
    if (it != meta.lang2id.end()) return it->second;
    SHERPA_ONNX_LOGE(
        "Unknown OmniASR-LLM language '%s'; falling back to lang_id=0",
        lang.c_str());
    return 0;
  }

  void DecodeStream(OfflineStream *s) const {
    const auto &meta = model_->GetModelMetadata();
    Ort::Value audio_embeds{nullptr};
    int64_t num_frames = 0;

    if (s->HasEncoderOutput()) {
      int32_t item = 0;
      auto batch = s->TakeEncoderOutput(&item);
      num_frames = batch->Frames(item);
      if (num_frames <= 0) {
        s->SetResult({});
        return;
      }
      int64_t dim = batch->Dim();
      std::array<int64_t, 3> shape{1, num_frames, dim};
      audio_embeds =
          Ort::Value::CreateTensor<float>(model_->Allocator(), shape.data(), 3);
      std::copy_n(batch->Row(item), static_cast<size_t>(num_frames) * dim,
                  audio_embeds.GetTensorMutableData<float>());
    } else {
      std::vector<float> samples = s->GetFrames();
      if (samples.empty()) {
        s->SetResult({});
        return;
      }
      OfflineOmnilingualAsrLlmModel::NormalizeWaveform(
          samples.data(), static_cast<int32_t>(samples.size()));
      auto mem_info =
          Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
      std::array<int64_t, 2> shape{1, static_cast<int64_t>(samples.size())};
      Ort::Value x = Ort::Value::CreateTensor<float>(
          mem_info, samples.data(), samples.size(), shape.data(), 2);
      int64_t len_v = static_cast<int64_t>(samples.size());
      std::array<int64_t, 1> len_shape{1};
      Ort::Value lengths = Ort::Value::CreateTensor<int64_t>(
          mem_info, &len_v, 1, len_shape.data(), 1);
      auto out = model_->ForwardEncoder(std::move(x), std::move(lengths));
      audio_embeds = std::move(out[0]);
      num_frames = out[1].GetTensorData<int64_t>()[0];
    }

    const double seconds = static_cast<double>(num_frames) *
                           meta.subsampling_factor /
                           static_cast<double>(meta.sample_rate);
    const int32_t max_tps =
        config_.model_config.omnilingual_llm.max_tokens_per_second;
    int32_t max_tokens =
        max_tps > 0
            ? std::max<int32_t>(16, static_cast<int32_t>(seconds * max_tps))
            : meta.max_seq_len;
    int32_t min_tokens = 0;
    if (!config_.fusion.speech_token_bounds.empty()) {
      SpeechTokenBoundsConfig sb_cfg;
      if (SpeechTokenBoundsConfig::ParseJson(config_.fusion.speech_token_bounds,
                                             &sb_cfg)) {
        auto tb =
            ComputeSpeechTokenBounds(*s, sb_cfg, meta.max_seq_len, max_tps);
        max_tokens = tb.max_tokens;
        min_tokens = tb.min_tokens;
      }
    }

    try {
      int64_t lang_id = ResolveLangId(*s);
      auto tokens = decoder_->Decode(std::move(audio_embeds), lang_id,
                                     max_tokens, min_tokens);
      auto r = Convert(tokens);
      s->SetResult(r);
    } catch (const Ort::Exception &ex) {
      SHERPA_ONNX_LOGE("OmniASR-LLM decode failed: %s", ex.what());
      s->SetResult({});
    }
  }

  OfflineRecognitionResult Convert(const std::vector<int32_t> &tokens) const {
    OfflineRecognitionResult r;
    r.tokens.reserve(tokens.size());
    std::string text;
    for (int32_t id : tokens) {
      if (!symbol_table_.Contains(id)) continue;
      std::string piece = symbol_table_[id];
      text += piece;
      r.tokens.push_back(std::move(piece));
    }
    // Replace SentencePiece U+2581 (\xe2\x96\x81) with ASCII space and trim.
    std::string cleaned;
    cleaned.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
      if (i + 2 < text.size() && static_cast<uint8_t>(text[i]) == 0xe2 &&
          static_cast<uint8_t>(text[i + 1]) == 0x96 &&
          static_cast<uint8_t>(text[i + 2]) == 0x81) {
        if (!cleaned.empty()) cleaned.push_back(' ');
        i += 3;
      } else {
        cleaned.push_back(text[i]);
        ++i;
      }
    }
    cleaned = ApplyInverseTextNormalization(std::move(cleaned));
    cleaned = ApplyHomophoneReplacer(std::move(cleaned));
    r.text = std::move(cleaned);
    return r;
  }

  OfflineRecognizerConfig config_;
  SymbolTable symbol_table_;
  std::unique_ptr<OfflineOmnilingualAsrLlmModel> model_;
  std::unique_ptr<OfflineOmnilingualAsrLlmBeamSearch> decoder_;
  std::unique_ptr<OfflineStreamEncoder> encoder_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_OMNILINGUAL_ASR_LLM_IMPL_H_
