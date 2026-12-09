// sherpa-onnx/csrc/offline-fixed-litert-encoder.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_OFFLINE_FIXED_LITERT_ENCODER_H_
#define SHERPA_ONNX_CSRC_OFFLINE_FIXED_LITERT_ENCODER_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "onnxruntime_cxx_api.h"  // NOLINT
#include "sherpa-onnx/csrc/offline-model-config.h"

namespace sherpa_onnx {

// Generic fixed-shape, fixed-batch LiteRT (.tflite) encoder for AED/LLM models
// whose encoder maps either:
//   - 3-D features (B, T_in, C) -> 3-D hidden states (B, T_out, D) (e.g.
//   Canary)
//   - 2-D waveform (B, S_in)    -> 3-D hidden states (B, T_out, D) (e.g.
//   OmniASR-LLM)
// Supports NPU (TPU), GPU, or CPU (XNNPACK) via OfflineModelConfig::provider.
class OfflineFixedLiteRtEncoder {
 public:
  OfflineFixedLiteRtEncoder(const OfflineModelConfig &config,
                            const std::string &model_path,
                            std::vector<char> asset = {});
  ~OfflineFixedLiteRtEncoder();

  int32_t Batch() const;
  int32_t InputLength() const;  // T_in (3-D) or S_in (2-D)
  int32_t InputDim() const;     // C (3-D) or 1 (2-D)
  int32_t OutputFrames() const;
  int32_t OutputDim() const;
  int32_t InputRank() const;

  // Runs the compiled LiteRT signature on `input` of shape (n, T_in, C) or
  // (n, S_in) with 1 <= n <= Batch(), zero-padding any unused batch slots.
  // Returns {encoder_states (n, T_out, D), encoder_lengths (n) int64} where
  // each output length is clamped to OutputFrames() after dividing by
  // `subsampling_factor`.
  std::vector<Ort::Value> Run(Ort::Value input, const Ort::Value &lengths,
                              int32_t subsampling_factor,
                              OrtAllocator *allocator);

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_FIXED_LITERT_ENCODER_H_
