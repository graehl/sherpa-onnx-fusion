// sherpa-onnx/csrc/offline-translator-gemma-litertlm-impl.h
//
// Copyright (c)  2026  Language Weaver

#ifndef SHERPA_ONNX_CSRC_OFFLINE_TRANSLATOR_GEMMA_LITERTLM_IMPL_H_
#define SHERPA_ONNX_CSRC_OFFLINE_TRANSLATOR_GEMMA_LITERTLM_IMPL_H_

#include <memory>
#include <mutex>
#include <string>

#include "sherpa-onnx/csrc/offline-translator-impl.h"
#include "sherpa-onnx/csrc/offline-translator.h"

namespace sherpa_onnx {

// Offline Gemma 4 E2B / E4B MT translator backed by LiteRT-LM (.litertlm),
// loading `liblitert-lm.so` dynamically via dlopen so default builds require
// no compile-time LiteRT-LM dependency.
class OfflineTranslatorGemmaLiteRtLmImpl : public OfflineTranslatorImpl {
 public:
  explicit OfflineTranslatorGemmaLiteRtLmImpl(
      const OfflineTranslatorConfig &config);
  ~OfflineTranslatorGemmaLiteRtLmImpl() override;

  std::string Translate(const std::string &text, const std::string &src_lang,
                        const std::string &tgt_lang) const override;

 private:
  struct Api;
  OfflineTranslatorConfig config_;
  std::unique_ptr<Api> api_;
  void *engine_ = nullptr;
  mutable std::mutex run_mutex_;
};

// Extract the assistant text from a LiteRT-LM conversation JSON response.
// Exposed for unit testing.
std::string ExtractLiteRtLmResponseText(const std::string &resp_json);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_TRANSLATOR_GEMMA_LITERTLM_IMPL_H_
