// sherpa-onnx/csrc/offline-translator-impl.cc
//
// Copyright (c)  2026  Language Weaver

#include "sherpa-onnx/csrc/offline-translator-impl.h"

#include <memory>

#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/offline-translator-gemma-litertlm-impl.h"
#include "sherpa-onnx/csrc/offline-translator-madlad-impl.h"

namespace sherpa_onnx {

std::unique_ptr<OfflineTranslatorImpl> OfflineTranslatorImpl::Create(
    const OfflineTranslatorConfig &config) {
  if (!config.model.madlad.encoder.empty()) {
    return std::make_unique<OfflineTranslatorMadladImpl>(config);
  }
  if (!config.model.gemma.model.empty()) {
    return std::make_unique<OfflineTranslatorGemmaLiteRtLmImpl>(config);
  }

  SHERPA_ONNX_LOGE("Please specify a translator model! Return a null pointer");
  return nullptr;
}

}  // namespace sherpa_onnx
