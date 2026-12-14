// sherpa-onnx/csrc/offline-translator.cc
//
// Copyright (c)  2026  Language Weaver

#include "sherpa-onnx/csrc/offline-translator.h"

#include <cctype>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "sherpa-onnx/csrc/offline-translator-impl.h"

namespace sherpa_onnx {

namespace {

std::string NormalizeCode(const std::string &lang) {
  std::string out;
  out.reserve(lang.size());
  for (unsigned char c : lang) {
    if (std::isspace(c)) continue;
    out.push_back(static_cast<char>(std::tolower(c)));
  }
  return out;
}

void ReplaceAll(std::string *s, const std::string &from,
                const std::string &to) {
  if (from.empty()) return;
  size_t pos = 0;
  while ((pos = s->find(from, pos)) != std::string::npos) {
    s->replace(pos, from.size(), to);
    pos += to.size();
  }
}

}  // namespace

std::string LookupMtLanguageName(const std::string &lang_code) {
  static const std::unordered_map<std::string, std::string> kNames = {
      {"ar", "Arabic"},
      {"az", "Azerbaijani"},
      {"bg", "Bulgarian"},
      {"bn", "Bengali"},
      {"bs", "Bosnian"},
      {"ca", "Catalan"},
      {"ckb", "Central Kurdish"},
      {"cs", "Czech"},
      {"da", "Danish"},
      {"de", "German"},
      {"el", "Greek"},
      {"en", "English"},
      {"es", "Spanish"},
      {"et", "Estonian"},
      {"fa", "Persian"},
      {"fi", "Finnish"},
      {"fil", "Filipino"},
      {"fr", "French"},
      {"ga", "Irish"},
      {"ha", "Hausa"},
      {"he", "Hebrew"},
      {"hi", "Hindi"},
      {"hr", "Croatian"},
      {"ht", "Haitian Creole"},
      {"hu", "Hungarian"},
      {"hy", "Armenian"},
      {"id", "Indonesian"},
      {"is", "Icelandic"},
      {"it", "Italian"},
      {"ja", "Japanese"},
      {"jv", "Javanese"},
      {"ka", "Georgian"},
      {"km", "Khmer"},
      {"ko", "Korean"},
      {"ku", "Kurdish"},
      {"lo", "Lao"},
      {"lt", "Lithuanian"},
      {"lv", "Latvian"},
      {"mk", "Macedonian"},
      {"ms", "Malay"},
      {"mt", "Maltese"},
      {"my", "Burmese"},
      {"nb", "Norwegian Bokmal"},
      {"ne", "Nepali"},
      {"nl", "Dutch"},
      {"no", "Norwegian"},
      {"pa", "Punjabi"},
      {"pl", "Polish"},
      {"prs", "Dari"},
      {"ps", "Pashto"},
      {"pt", "Portuguese"},
      {"ro", "Romanian"},
      {"ru", "Russian"},
      {"rw", "Kinyarwanda"},
      {"si", "Sinhala"},
      {"sk", "Slovak"},
      {"sl", "Slovenian"},
      {"so", "Somali"},
      {"sq", "Albanian"},
      {"sr", "Serbian"},
      {"sv", "Swedish"},
      {"sw", "Swahili"},
      {"ta", "Tamil"},
      {"te", "Telugu"},
      {"th", "Thai"},
      {"tr", "Turkish"},
      {"uk", "Ukrainian"},
      {"ur", "Urdu"},
      {"uz", "Uzbek"},
      {"vi", "Vietnamese"},
      {"zh", "Chinese"},
  };

  const std::string code = NormalizeCode(lang_code);
  auto it = kNames.find(code);
  if (it != kNames.end()) {
    return it->second;
  }
  return code;
}

std::string FormatGemmaMtPrompt(const std::string &text,
                                const std::string &src_lang,
                                const std::string &tgt_lang,
                                const std::string &prompt_template) {
  const std::string s_code = NormalizeCode(src_lang);
  const std::string t_code = NormalizeCode(tgt_lang);
  const std::string s_name = LookupMtLanguageName(s_code);
  const std::string t_name = LookupMtLanguageName(t_code);

  if (!prompt_template.empty()) {
    std::string out = prompt_template;
    ReplaceAll(&out, "{src_lang}", s_code);
    ReplaceAll(&out, "{tgt_lang}", t_code);
    ReplaceAll(&out, "{src_name}", s_name);
    ReplaceAll(&out, "{tgt_name}", t_name);
    ReplaceAll(&out, "{text}", text);
    return out;
  }

  std::ostringstream os;
  if (!s_code.empty()) {
    os << "You are a professional " << s_name << " (" << s_code << ") to "
       << t_name << " (" << t_code << ") translator. "
       << "Produce only the " << t_name
       << " translation, without any additional explanations or commentary."
       << "\n\n"
       << text;
  } else {
    os << "You are a professional translator into " << t_name << " (" << t_code
       << "). Produce only the " << t_name
       << " translation, without any additional explanations or commentary."
       << "\n\n"
       << text;
  }
  return os.str();
}

void OfflineTranslatorConfig::Register(ParseOptions *po) { model.Register(po); }

bool OfflineTranslatorConfig::Validate() const { return model.Validate(); }

std::string OfflineTranslatorConfig::ToString() const {
  std::ostringstream os;
  os << "OfflineTranslatorConfig(model=" << model.ToString() << ")";
  return os.str();
}

OfflineTranslator::OfflineTranslator(const OfflineTranslatorConfig &config)
    : impl_(OfflineTranslatorImpl::Create(config)) {
  if (!impl_) {
    throw std::runtime_error(
        "OfflineTranslator: failed to create translator implementation");
  }
}

OfflineTranslator::~OfflineTranslator() = default;

std::string OfflineTranslator::Translate(const std::string &text,
                                         const std::string &src_lang,
                                         const std::string &tgt_lang) const {
  return impl_->Translate(text, src_lang, tgt_lang);
}

}  // namespace sherpa_onnx
