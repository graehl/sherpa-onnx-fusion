// sherpa-onnx/csrc/offline-translator-impl.h
//
// Copyright (c)  2026  Language Weaver

#ifndef SHERPA_ONNX_CSRC_OFFLINE_TRANSLATOR_IMPL_H_
#define SHERPA_ONNX_CSRC_OFFLINE_TRANSLATOR_IMPL_H_

#include <memory>
#include <string>

#include "sherpa-onnx/csrc/offline-translator.h"

namespace sherpa_onnx {

class OfflineTranslatorImpl {
 public:
  virtual ~OfflineTranslatorImpl() = default;

  static std::unique_ptr<OfflineTranslatorImpl> Create(
      const OfflineTranslatorConfig &config);

  virtual std::string Translate(const std::string &text,
                                const std::string &src_lang,
                                const std::string &tgt_lang) const = 0;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_TRANSLATOR_IMPL_H_
