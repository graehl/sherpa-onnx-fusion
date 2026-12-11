// sherpa-onnx/csrc/offline-recognizer-moonshine-impl.h
//
// Copyright (c)  2024  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_MOONSHINE_IMPL_H_
#define SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_MOONSHINE_IMPL_H_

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
#include "sherpa-onnx/csrc/offline-moonshine-greedy-search-decoder.h"
#include "sherpa-onnx/csrc/offline-moonshine-model.h"
#include "sherpa-onnx/csrc/offline-recognizer-impl.h"
#include "sherpa-onnx/csrc/offline-recognizer.h"
#include "sherpa-onnx/csrc/symbol-table.h"
#include "sherpa-onnx/csrc/transpose.h"

namespace sherpa_onnx {

inline OfflineRecognitionResult Convert(
    const OfflineMoonshineDecoderResult &src, const SymbolTable &sym_table) {
  OfflineRecognitionResult r;
  r.tokens.reserve(src.tokens.size());

  std::string text;
  for (auto i : src.tokens) {
    if (!sym_table.Contains(i)) {
      continue;
    }

    const auto &s = sym_table[i];
    text += s;
    r.tokens.push_back(s);
  }

  r.text = text;

  return r;
}

class OfflineRecognizerMoonshineImpl : public OfflineRecognizerImpl {
 public:
  explicit OfflineRecognizerMoonshineImpl(const OfflineRecognizerConfig &config)
      : OfflineRecognizerImpl(config),
        config_(config),
        symbol_table_(config_.model_config.tokens),
        model_(std::make_unique<OfflineMoonshineModel>(config.model_config)) {
    Init();
  }

  template <typename Manager>
  OfflineRecognizerMoonshineImpl(Manager *mgr,
                                 const OfflineRecognizerConfig &config)
      : OfflineRecognizerImpl(mgr, config),
        config_(config),
        symbol_table_(mgr, config_.model_config.tokens),
        model_(
            std::make_unique<OfflineMoonshineModel>(mgr, config.model_config)) {
    Init();
  }

  void Init() {
    if (config_.decoding_method == "greedy_search") {
      decoder_ =
          std::make_unique<OfflineMoonshineGreedySearchDecoder>(model_.get());
    } else {
      SHERPA_ONNX_LOGE(
          "Only greedy_search is supported at present for moonshine. Given %s",
          config_.decoding_method.c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    encoder_ = MakeMoonshineStreamEncoder(
        [this](Ort::Value samples) {
          return EncodeSamples(std::move(samples));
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

        result = std::move(
            decoder_->Decode(EncodeSamples(std::move(audio_tensor)))[0]);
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

  // Waveform samples (1, T) to encoder states (1, T', D).
  Ort::Value EncodeSamples(Ort::Value samples) const {
    auto memory_info =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

    Ort::Value features = model_->ForwardPreprocessor(std::move(samples));

    int32_t features_len = features.GetTensorTypeAndShapeInfo().GetShape()[1];

    int64_t features_shape = 1;

    Ort::Value features_len_tensor = Ort::Value::CreateTensor(
        memory_info, &features_len, 1, &features_shape, 1);

    return model_->ForwardEncoder(std::move(features),
                                  std::move(features_len_tensor));
  }

 private:
  OfflineRecognizerConfig config_;
  SymbolTable symbol_table_;
  std::unique_ptr<OfflineMoonshineModel> model_;
  std::unique_ptr<OfflineMoonshineDecoder> decoder_;
  std::unique_ptr<OfflineStreamEncoder> encoder_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_MOONSHINE_IMPL_H_
