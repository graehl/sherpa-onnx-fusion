// sherpa-onnx/csrc/offline-omnilingual-asr-llm-model.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_OFFLINE_OMNILINGUAL_ASR_LLM_MODEL_H_
#define SHERPA_ONNX_CSRC_OFFLINE_OMNILINGUAL_ASR_LLM_MODEL_H_

#include <cstdint>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include "onnxruntime_cxx_api.h"  // NOLINT
#include "sherpa-onnx/csrc/offline-model-config.h"
#include "sherpa-onnx/csrc/offline-omnilingual-asr-llm-model-meta-data.h"

namespace sherpa_onnx {

class OfflineOmnilingualAsrLlmModel {
 public:
  explicit OfflineOmnilingualAsrLlmModel(const OfflineModelConfig &config);

  template <typename Manager>
  OfflineOmnilingualAsrLlmModel(Manager *mgr, const OfflineModelConfig &config);

  ~OfflineOmnilingualAsrLlmModel();

  // Runs the wav2vec2 + projection encoder on normalized 16kHz waveforms of
  // shape (N, S) or (N, S, 1) and lengths int64 (N).
  // Returns {audio_embeds (N, T', model_dim), out_lengths int64 (N)}.
  std::vector<Ort::Value> ForwardEncoder(Ort::Value samples,
                                         Ort::Value lengths) const;

  // Runs the unified Llama decoder for either prefill (T_audio > 0, T_past = 0)
  // or a cached autoregressive step (T_audio = 0, T_lang = 0, T_tok = 1).
  // Returns {logits (1, 1, vocab_size), next_k, next_v}.
  std::tuple<Ort::Value, Ort::Value, Ort::Value> ForwardDecoder(
      Ort::Value audio_embeds, Ort::Value lang_ids, Ort::Value token_ids,
      Ort::Value past_k, Ort::Value past_v) const;

  std::pair<Ort::Value, Ort::Value> GetInitialKVCache() const;

  // Zero-mean, unit-variance normalization matching fairseq2/omnilingual-asr.
  static void NormalizeWaveform(float *samples, int32_t num_samples,
                                int32_t dim = 1);

  OrtAllocator *Allocator() const;
  const OfflineOmnilingualAsrLlmModelMetaData &GetModelMetadata() const;

  int32_t FixedEncoderSamples() const;
  int32_t FixedEncoderBatch() const;
  bool CanBatchEncoder() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_OMNILINGUAL_ASR_LLM_MODEL_H_
