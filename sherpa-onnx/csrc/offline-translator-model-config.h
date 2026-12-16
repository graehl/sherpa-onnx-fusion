// sherpa-onnx/csrc/offline-translator-model-config.h
//
// Copyright (c)  2026  Language Weaver

#ifndef SHERPA_ONNX_CSRC_OFFLINE_TRANSLATOR_MODEL_CONFIG_H_
#define SHERPA_ONNX_CSRC_OFFLINE_TRANSLATOR_MODEL_CONFIG_H_

#include <cstdint>
#include <string>

#include "sherpa-onnx/csrc/parse-options.h"

namespace sherpa_onnx {

struct OfflineMadladModelConfig {
  // Path to encoder.onnx (required for MADLAD).
  std::string encoder;

  // Path to decoder_with_past.onnx (or decoder_second_token.onnx) (required
  // for MADLAD).
  std::string decoder;

  // Path to Hugging Face tokenizer.json (required for MADLAD).
  std::string tokenizer;

  // Maximum number of generated tokens per translation.
  int32_t max_new_tokens = 256;

  // Optional path to second_token_cross.onnx for speculative second-token
  // decoding. When empty and use_draft is true, auto-detected beside decoder.
  std::string second_token_cross;

  // Whether to use second-token verified speculative decoding when a
  // second-token decoder graph is passed or found beside decoder.onnx.
  bool use_draft = true;

  void Register(ParseOptions *po);
  bool Validate() const;
  std::string ToString() const;
};

struct OfflineGemmaMtModelConfig {
  // Path to .litertlm bundle (e.g. gemma-4-E2B-it.litertlm or E4B-it).
  std::string model;

  // Path to liblitert-lm.so (optional; defaults to "liblitert-lm.so" via
  // dlopen / LD_LIBRARY_PATH / LITERT_LM_LIB).
  std::string litert_lm_lib;

  // LiteRT-LM backend: "cpu", "gpu", or "npu".
  std::string backend = "cpu";

  // Optional LiteRT dispatch library directory for NPU/GPU backends.
  std::string dispatch_dir;

  // Maximum total context tokens (prompt + output) for LiteRT-LM engine.
  int32_t max_num_tokens = 1024;

  // Maximum number of generated output tokens per translation.
  int32_t max_new_tokens = 256;

  // Sampling parameters (greedy by default: top_k=1, temperature=0.0).
  int32_t top_k = 1;
  float top_p = 0.95f;
  float temperature = 0.0f;

  // Whether to enable Gemma 4 thinking mode (disabled by default for MT).
  bool enable_thinking = false;

  // Optional custom MT prompt template supporting placeholders:
  // {src_lang}, {tgt_lang}, {src_name}, {tgt_name}, {text}.
  // When empty, uses the standard Gemma 4 MT prompt.
  std::string prompt_template;

  void Register(ParseOptions *po);
  bool Validate() const;
  std::string ToString() const;
};

struct OfflineTranslatorModelConfig {
  OfflineMadladModelConfig madlad;
  OfflineGemmaMtModelConfig gemma;

  int32_t num_threads = 4;
  bool debug = false;
  std::string provider = "cpu";

  void Register(ParseOptions *po);
  bool Validate() const;
  std::string ToString() const;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_TRANSLATOR_MODEL_CONFIG_H_
