// sherpa-onnx/csrc/offline-omnilingual-asr-llm-model-config.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_OFFLINE_OMNILINGUAL_ASR_LLM_MODEL_CONFIG_H_
#define SHERPA_ONNX_CSRC_OFFLINE_OMNILINGUAL_ASR_LLM_MODEL_CONFIG_H_

#include <cstdint>
#include <string>

#include "sherpa-onnx/csrc/parse-options.h"

namespace sherpa_onnx {

struct OfflineOmnilingualAsrLlmModelConfig {
  // Path to encoder.onnx or fixed-shape LiteRT encoder.tflite.
  std::string encoder;
  // Path to decoder.onnx (unified prefill + cached-step Llama decoder).
  std::string decoder;
  // Optional FLORES/omniASR language code (e.g. "srp_Cyrl", "eng_Latn").
  // Empty uses language ID 0 (no language conditioning).
  std::string language;
  // Token generation cap per second of audio (<= 0 disables per-second cap).
  int32_t max_tokens_per_second = 30;

  OfflineOmnilingualAsrLlmModelConfig() = default;

  OfflineOmnilingualAsrLlmModelConfig(const std::string &encoder,
                                      const std::string &decoder,
                                      const std::string &language = "",
                                      int32_t max_tokens_per_second = 30)
      : encoder(encoder),
        decoder(decoder),
        language(language),
        max_tokens_per_second(max_tokens_per_second) {}

  void Register(ParseOptions *po);
  bool Validate() const;

  std::string ToString() const;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_OMNILINGUAL_ASR_LLM_MODEL_CONFIG_H_
