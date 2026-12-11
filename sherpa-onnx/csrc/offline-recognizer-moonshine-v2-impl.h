// sherpa-onnx/csrc/offline-recognizer-moonshine-v2-impl.h
//
// Copyright (c)  2024-2026  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_MOONSHINE_V2_IMPL_H_
#define SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_MOONSHINE_V2_IMPL_H_

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/offline-model-config.h"
#include "sherpa-onnx/csrc/offline-moonshine-decoder.h"
#include "sherpa-onnx/csrc/offline-moonshine-encoder.h"
#include "sherpa-onnx/csrc/offline-moonshine-model-v2.h"
#include "sherpa-onnx/csrc/offline-moonshine-v2-greedy-search-decoder.h"
#include "sherpa-onnx/csrc/offline-recognizer-impl.h"
#include "sherpa-onnx/csrc/offline-recognizer.h"
#include "sherpa-onnx/csrc/symbol-table.h"
#include "sherpa-onnx/csrc/transpose.h"

namespace sherpa_onnx {

// defined in ./offline-recognizer-moonshine-impl.h
OfflineRecognitionResult Convert(const OfflineMoonshineDecoderResult &src,
                                 const SymbolTable &sym_table);

// Returns true when the raw audio samples are all (numerically) zero, i.e.
// the clip is digital silence. GetFrames() returns raw samples for moonshine,
// so no feature extraction is involved.
//
// Exposed here (rather than kept file-local) so it can be unit tested.
inline constexpr float kMoonshineSilenceSampleAbsMax = 1e-6f;

inline bool MoonshineV2AudioIsSilent(const float *samples, int32_t n) {
  if (n <= 0) {
    return false;
  }

  for (int32_t i = 0; i != n; ++i) {
    if (std::abs(samples[i]) > kMoonshineSilenceSampleAbsMax) {
      return false;
    }
  }

  return true;
}

class OfflineRecognizerMoonshineV2Impl : public OfflineRecognizerImpl {
 public:
  explicit OfflineRecognizerMoonshineV2Impl(
      const OfflineRecognizerConfig &config)
      : OfflineRecognizerImpl(config),
        config_(config),
        symbol_table_(config_.model_config.tokens),
        model_(std::make_unique<OfflineMoonshineModelV2>(config.model_config)) {
    Init();
  }

  template <typename Manager>
  OfflineRecognizerMoonshineV2Impl(Manager *mgr,
                                   const OfflineRecognizerConfig &config)
      : OfflineRecognizerImpl(mgr, config),
        config_(config),
        symbol_table_(mgr, config_.model_config.tokens),
        model_(std::make_unique<OfflineMoonshineModelV2>(mgr,
                                                         config.model_config)) {
    Init();
  }

  void Init() {
    // tokens.txt from whisper is base64 encoded, so we need to decode it
    // See also ../../scripts/moonshine/v2/generate_tokens.py
    symbol_table_.ApplyBase64Decode();

    if (config_.decoding_method == "greedy_search") {
      decoder_ =
          std::make_unique<OfflineMoonshineV2GreedySearchDecoder>(model_.get());
    } else {
      SHERPA_ONNX_LOGE(
          "Only greedy_search is supported at present for moonshine. Given %s",
          config_.decoding_method.c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    encoder_ = MakeMoonshineStreamEncoder(
        [this](Ort::Value samples) {
          return model_->ForwardEncoder(std::move(samples));
        },
        model_->Allocator(), config_.model_config.encoder);
  }

  std::unique_ptr<OfflineStream> CreateStream() const override {
    MoonshineTag tag;
    return std::make_unique<OfflineStream>(tag);
  }

  bool HonorsEncoderOptions() const override { return true; }

  void EncodeStreams(OfflineStream **ss, int32_t n) const override {
    encoder_->Encode(ss, n);
  }

  void DecodeStreams(OfflineStream **ss, int32_t n) const override {
    if (encoder_->Active() || AnyHasEncoderOutput(ss, n)) {
      EncodeStreams(ss, n);
    }
    // batch decoding is not implemented yet
    for (int32_t i = 0; i != n; ++i) {
      DecodeStream(ss[i]);
    }
  }

  OfflineRecognizerConfig GetConfig() const override { return config_; }

 private:
  void DecodeStream(OfflineStream *s) const {
    auto memory_info =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

    std::vector<float> audio = s->GetFrames();

    if (MoonshineV2AudioIsSilent(audio.data(),
                                 static_cast<int32_t>(audio.size()))) {
      // The whole clip is silence. Return an empty result before running the
      // encoder, so the decoder cannot hallucinate text (e.g. "You") for
      // silent audio.
      OfflineRecognitionResult r;
      s->SetResult(r);
      return;
    }

    try {
      OfflineMoonshineDecoderResult result;
      if (s->HasEncoderOutput()) {
        // The pieces of a long utterance are searched one at a time and
        // their tokens joined; an utterance encoded whole is one piece.
        int32_t item = 0;
        auto batch = s->TakeEncoderOutput(&item);
        for (const auto &piece : batch->Pieces(item)) {
          if (piece.first == piece.second) continue;
          auto results = decoder_->Decode(MoonshineEncoderStates(
              model_->Allocator(), *batch, item, piece.first, piece.second));
          result.tokens.insert(result.tokens.end(), results[0].tokens.begin(),
                               results[0].tokens.end());
        }
      } else {
        std::array<int64_t, 2> shape{1, static_cast<int64_t>(audio.size())};

        Ort::Value audio_tensor =
            Ort::Value::CreateTensor(memory_info, audio.data(), audio.size(),
                                     shape.data(), shape.size());

        result = std::move(decoder_->Decode(
            model_->ForwardEncoder(std::move(audio_tensor)))[0]);
      }

      auto r = Convert(result, symbol_table_);
      r.text = ApplyInverseTextNormalization(std::move(r.text));
      r.text = ApplyHomophoneReplacer(std::move(r.text));
      s->SetResult(r);
    } catch (const Ort::Exception &ex) {
      SHERPA_ONNX_LOGE(
          "\n\nCaught exception:\n\n%s\n\nReturn an empty result. Number of "
          "audio samples: %d",
          ex.what(), static_cast<int32_t>(audio.size()));
      return;
    }
  }

 private:
  OfflineRecognizerConfig config_;
  SymbolTable symbol_table_;
  std::unique_ptr<OfflineMoonshineModelV2> model_;
  std::unique_ptr<OfflineMoonshineDecoder> decoder_;
  std::unique_ptr<OfflineStreamEncoder> encoder_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_MOONSHINE_V2_IMPL_H_
