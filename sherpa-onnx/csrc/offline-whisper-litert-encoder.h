// sherpa-onnx/csrc/offline-whisper-litert-encoder.h
//
// Copyright (c)  2026  graehl
#ifndef SHERPA_ONNX_CSRC_OFFLINE_WHISPER_LITERT_ENCODER_H_
#define SHERPA_ONNX_CSRC_OFFLINE_WHISPER_LITERT_ENCODER_H_

#include <memory>
#include <utility>
#include <vector>

#include "onnxruntime_cxx_api.h"  // NOLINT
#include "sherpa-onnx/csrc/offline-model-config.h"

namespace sherpa_onnx {
class OfflineWhisperLiteRtEncoder {
 public:
  OfflineWhisperLiteRtEncoder(const OfflineModelConfig &config,
                              std::vector<char> asset = {});
  ~OfflineWhisperLiteRtEncoder();
  int32_t Frames() const;
  int32_t Batch() const;
  void CheckDecoder(int32_t mels, int32_t layers, int32_t state) const;
  std::pair<Ort::Value, Ort::Value> Run(Ort::Value mel,
                                        const std::vector<int64_t> &starts,
                                        OrtAllocator *allocator);

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace sherpa_onnx
#endif  // SHERPA_ONNX_CSRC_OFFLINE_WHISPER_LITERT_ENCODER_H_
