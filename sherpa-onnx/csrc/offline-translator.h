// sherpa-onnx/csrc/offline-translator.h
//
// Copyright (c)  2026  Language Weaver

#ifndef SHERPA_ONNX_CSRC_OFFLINE_TRANSLATOR_H_
#define SHERPA_ONNX_CSRC_OFFLINE_TRANSLATOR_H_

#include <memory>
#include <string>

#include "sherpa-onnx/csrc/offline-translator-model-config.h"
#include "sherpa-onnx/csrc/parse-options.h"

namespace sherpa_onnx {

struct OfflineTranslatorConfig {
  OfflineTranslatorModelConfig model;

  OfflineTranslatorConfig() = default;

  explicit OfflineTranslatorConfig(const OfflineTranslatorModelConfig &model)
      : model(model) {}

  void Register(ParseOptions *po);
  bool Validate() const;
  std::string ToString() const;
};

class OfflineTranslatorImpl;

class OfflineTranslator {
 public:
  explicit OfflineTranslator(const OfflineTranslatorConfig &config);
  ~OfflineTranslator();

  // Translate `text` from `src_lang` to `tgt_lang` (ISO 639-1/3 codes such as
  // "en", "fr", "ja", "nb"). `src_lang` may be empty for backends that do not
  // require a source language tag (e.g. MADLAD-400).
  std::string Translate(const std::string &text, const std::string &src_lang,
                        const std::string &tgt_lang) const;

 private:
  std::unique_ptr<OfflineTranslatorImpl> impl_;
};

// Format the default or custom Gemma 4 MT user prompt for a language pair.
// Exposed for unit testing and reuse.
std::string FormatGemmaMtPrompt(const std::string &text,
                                const std::string &src_lang,
                                const std::string &tgt_lang,
                                const std::string &prompt_template = "");

// Return the canonical English language name for an ISO code (e.g. "fr" ->
// "French", "nb" -> "Norwegian Bokmal"), or the code itself if unknown.
std::string LookupMtLanguageName(const std::string &lang_code);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_TRANSLATOR_H_
