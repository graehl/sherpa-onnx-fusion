// sherpa-onnx/csrc/offline-whisper-greedy-search-decoder.h
//
// Copyright (c)  2023  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_OFFLINE_WHISPER_GREEDY_SEARCH_DECODER_H_
#define SHERPA_ONNX_CSRC_OFFLINE_WHISPER_GREEDY_SEARCH_DECODER_H_

#include <memory>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/autoregressive-repetition-guard.h"
#include "sherpa-onnx/csrc/offline-whisper-beam-search.h"
#include "sherpa-onnx/csrc/offline-whisper-decoder.h"
#include "sherpa-onnx/csrc/offline-whisper-model.h"

namespace sherpa_onnx {

class OfflineWhisperGreedySearchDecoder : public OfflineWhisperDecoder {
 public:
  OfflineWhisperGreedySearchDecoder(
      const OfflineWhisperModelConfig &config, OfflineWhisperModel *model,
      std::unique_ptr<OfflineWhisperBeamSearch> beam = {},
      const RepetitionGuardConfig &loop_guard = {})
      : model_(model), beam_(std::move(beam)), loop_guard_(loop_guard) {
    SetConfig(config);
  }

  std::vector<OfflineWhisperDecoderResult> Decode(
      Ort::Value cross_k, Ort::Value cross_v, int32_t num_feature_frames,
      const OfflineWhisperDecodeParams &params) override;

  void SetConfig(const OfflineWhisperModelConfig &config) override;

 private:
  OfflineWhisperModelConfig config_;
  OfflineWhisperModel *model_;  // not owned
  std::unique_ptr<OfflineWhisperBeamSearch> beam_;
  RepetitionGuardConfig loop_guard_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_WHISPER_GREEDY_SEARCH_DECODER_H_
