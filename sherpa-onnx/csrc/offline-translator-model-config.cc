// sherpa-onnx/csrc/offline-translator-model-config.cc
//
// Copyright (c)  2026  Language Weaver

#include "sherpa-onnx/csrc/offline-translator-model-config.h"

#include <sstream>
#include <string>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

void OfflineMadladModelConfig::Register(ParseOptions *po) {
  po->Register("madlad-encoder", &encoder,
               "Path to MADLAD-400 encoder.onnx model");
  po->Register("madlad-decoder", &decoder,
               "Path to MADLAD-400 decoder_with_past.onnx (or "
               "decoder_second_token.onnx) model");
  po->Register("madlad-tokenizer", &tokenizer,
               "Path to MADLAD-400 Hugging Face tokenizer.json");
  po->Register("madlad-max-new-tokens", &max_new_tokens,
               "Maximum number of generated tokens for MADLAD-400");
  po->Register("madlad-second-token-cross", &second_token_cross,
               "Optional path to MADLAD-400 second_token_cross.onnx "
               "(auto-detected beside decoder when empty)");
  po->Register("madlad-use-draft", &use_draft,
               "Enable second-token verified speculative decoding when "
               "second-token graphs are available (default true)");
}

bool OfflineMadladModelConfig::Validate() const {
  if (encoder.empty() || decoder.empty() || tokenizer.empty()) {
    SHERPA_ONNX_LOGE(
        "MADLAD requires --madlad-encoder, --madlad-decoder, and "
        "--madlad-tokenizer");
    return false;
  }
  if (!FileExists(encoder)) {
    SHERPA_ONNX_LOGE("--madlad-encoder '%s' does not exist", encoder.c_str());
    return false;
  }
  if (!FileExists(decoder)) {
    SHERPA_ONNX_LOGE("--madlad-decoder '%s' does not exist", decoder.c_str());
    return false;
  }
  if (!FileExists(tokenizer)) {
    SHERPA_ONNX_LOGE("--madlad-tokenizer '%s' does not exist",
                     tokenizer.c_str());
    return false;
  }
  if (!second_token_cross.empty() && !FileExists(second_token_cross)) {
    SHERPA_ONNX_LOGE("--madlad-second-token-cross '%s' does not exist",
                     second_token_cross.c_str());
    return false;
  }
  if (max_new_tokens <= 0) {
    SHERPA_ONNX_LOGE("--madlad-max-new-tokens must be > 0, got %d",
                     max_new_tokens);
    return false;
  }
  return true;
}

std::string OfflineMadladModelConfig::ToString() const {
  std::ostringstream os;
  os << "OfflineMadladModelConfig("
     << "encoder=\"" << encoder << "\", "
     << "decoder=\"" << decoder << "\", "
     << "tokenizer=\"" << tokenizer << "\", "
     << "max_new_tokens=" << max_new_tokens << ", "
     << "second_token_cross=\"" << second_token_cross << "\", "
     << "use_draft=" << (use_draft ? "True" : "False") << ")";
  return os.str();
}

void OfflineGemmaMtModelConfig::Register(ParseOptions *po) {
  po->Register("gemma-model", &model,
               "Path to Gemma 4 E2B/E4B .litertlm model bundle");
  po->Register("gemma-litert-lm-lib", &litert_lm_lib,
               "Path to liblitert-lm.so (optional; defaults to "
               "$LITERT_LM_LIB or liblitert-lm.so)");
  po->Register("gemma-backend", &backend,
               "LiteRT-LM backend: cpu, gpu, or npu");
  po->Register("gemma-dispatch-dir", &dispatch_dir,
               "Optional LiteRT dispatch library directory for NPU/GPU");
  po->Register("gemma-max-num-tokens", &max_num_tokens,
               "Maximum total context tokens for Gemma LiteRT-LM engine");
  po->Register("gemma-max-new-tokens", &max_new_tokens,
               "Maximum number of generated tokens for Gemma MT");
  po->Register("gemma-top-k", &top_k, "Top-k sampling parameter (1 = greedy)");
  po->Register("gemma-top-p", &top_p, "Top-p sampling parameter");
  po->Register("gemma-temperature", &temperature,
               "Sampling temperature (0.0 = greedy)");
  po->Register("gemma-enable-thinking", &enable_thinking,
               "Enable Gemma 4 thinking mode (default false for MT)");
  po->Register("gemma-prompt-template", &prompt_template,
               "Optional MT prompt template with {src_lang}, {tgt_lang}, "
               "{src_name}, {tgt_name}, {text}");
}

bool OfflineGemmaMtModelConfig::Validate() const {
  if (model.empty()) {
    SHERPA_ONNX_LOGE("Please provide --gemma-model");
    return false;
  }
  if (!FileExists(model)) {
    SHERPA_ONNX_LOGE("--gemma-model '%s' does not exist", model.c_str());
    return false;
  }
  if (!litert_lm_lib.empty() && !FileExists(litert_lm_lib)) {
    SHERPA_ONNX_LOGE("--gemma-litert-lm-lib '%s' does not exist",
                     litert_lm_lib.c_str());
    return false;
  }
  if (backend != "cpu" && backend != "gpu" && backend != "npu") {
    SHERPA_ONNX_LOGE("--gemma-backend must be cpu, gpu, or npu; got '%s'",
                     backend.c_str());
    return false;
  }
  if (max_num_tokens <= 0) {
    SHERPA_ONNX_LOGE("--gemma-max-num-tokens must be > 0, got %d",
                     max_num_tokens);
    return false;
  }
  if (max_new_tokens <= 0) {
    SHERPA_ONNX_LOGE("--gemma-max-new-tokens must be > 0, got %d",
                     max_new_tokens);
    return false;
  }
  if (top_k <= 0) {
    SHERPA_ONNX_LOGE("--gemma-top-k must be > 0, got %d", top_k);
    return false;
  }
  if (temperature < 0.0f) {
    SHERPA_ONNX_LOGE("--gemma-temperature must be >= 0, got %f", temperature);
    return false;
  }
  return true;
}

std::string OfflineGemmaMtModelConfig::ToString() const {
  std::ostringstream os;
  os << "OfflineGemmaMtModelConfig("
     << "model=\"" << model << "\", "
     << "litert_lm_lib=\"" << litert_lm_lib << "\", "
     << "backend=\"" << backend << "\", "
     << "dispatch_dir=\"" << dispatch_dir << "\", "
     << "max_num_tokens=" << max_num_tokens << ", "
     << "max_new_tokens=" << max_new_tokens << ", "
     << "top_k=" << top_k << ", "
     << "top_p=" << top_p << ", "
     << "temperature=" << temperature << ", "
     << "enable_thinking=" << (enable_thinking ? "True" : "False") << ", "
     << "prompt_template=\"" << prompt_template << "\")";
  return os.str();
}

void OfflineTranslatorModelConfig::Register(ParseOptions *po) {
  madlad.Register(po);
  gemma.Register(po);
  po->Register("num-threads", &num_threads,
               "Number of threads to run the neural network");
  po->Register("debug", &debug,
               "true to print model information while loading it");
  po->Register("provider", &provider,
               "Specify an ONNX Runtime provider to use: cpu, cuda, coreml");
}

bool OfflineTranslatorModelConfig::Validate() const {
  const bool has_madlad = !madlad.encoder.empty() || !madlad.decoder.empty() ||
                          !madlad.tokenizer.empty();
  const bool has_gemma = !gemma.model.empty();

  if (has_madlad && has_gemma) {
    SHERPA_ONNX_LOGE(
        "Please specify only one translator backend (either MADLAD or Gemma)");
    return false;
  }
  if (!has_madlad && !has_gemma) {
    SHERPA_ONNX_LOGE(
        "Please specify a translator model (--madlad-encoder/... or "
        "--gemma-model)");
    return false;
  }
  if (has_madlad) {
    return madlad.Validate();
  }
  return gemma.Validate();
}

std::string OfflineTranslatorModelConfig::ToString() const {
  std::ostringstream os;
  os << "OfflineTranslatorModelConfig("
     << "madlad=" << madlad.ToString() << ", "
     << "gemma=" << gemma.ToString() << ", "
     << "num_threads=" << num_threads << ", "
     << "debug=" << (debug ? "True" : "False") << ", "
     << "provider=\"" << provider << "\")";
  return os.str();
}

}  // namespace sherpa_onnx
