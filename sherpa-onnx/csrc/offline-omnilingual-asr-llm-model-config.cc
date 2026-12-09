// sherpa-onnx/csrc/offline-omnilingual-asr-llm-model-config.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/offline-omnilingual-asr-llm-model-config.h"

#include <sstream>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

void OfflineOmnilingualAsrLlmModelConfig::Register(ParseOptions *po) {
  po->Register("omnilingual-asr-llm-encoder", &encoder,
               "Path to encoder.onnx (or .tflite) for OmniASR-LLM v2");
  po->Register("omnilingual-asr-llm-decoder", &decoder,
               "Path to decoder.onnx for OmniASR-LLM v2");
  po->Register(
      "omnilingual-asr-llm-language", &language,
      "Optional FLORES/omniASR language code (e.g. srp_Cyrl, eng_Latn)");
  po->Register("omnilingual-asr-llm-max-tokens-per-second",
               &max_tokens_per_second,
               "Max generated tokens per second of audio for OmniASR-LLM v2 "
               "(<= 0 disables the per-second cap)");
}

bool OfflineOmnilingualAsrLlmModelConfig::Validate() const {
  if (!encoder.empty() && !FileExists(encoder)) {
    SHERPA_ONNX_LOGE("OmniASR-LLM encoder '%s' does not exist",
                     encoder.c_str());
    return false;
  }
  if (!decoder.empty() && !FileExists(decoder)) {
    SHERPA_ONNX_LOGE("OmniASR-LLM decoder '%s' does not exist",
                     decoder.c_str());
    return false;
  }
  if (encoder.empty() != decoder.empty()) {
    SHERPA_ONNX_LOGE(
        "Both --omnilingual-asr-llm-encoder and --omnilingual-asr-llm-decoder "
        "must be provided");
    return false;
  }
  return true;
}

std::string OfflineOmnilingualAsrLlmModelConfig::ToString() const {
  std::ostringstream os;
  os << "OfflineOmnilingualAsrLlmModelConfig(";
  os << "encoder=\"" << encoder << "\", ";
  os << "decoder=\"" << decoder << "\", ";
  os << "language=\"" << language << "\", ";
  os << "max_tokens_per_second=" << max_tokens_per_second << ")";
  return os.str();
}

}  // namespace sherpa_onnx
