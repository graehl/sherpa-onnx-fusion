// sherpa-onnx/csrc/offline-recognizer.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-recognizer.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#include "android/asset_manager_jni.h"
#endif

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/offline-lm-config.h"
#include "sherpa-onnx/csrc/offline-recognizer-impl.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

namespace {

// --encoder.* options must never be silently ignored: a family that does
// not encode through OfflineStreamEncoder fails at load when one is set.
void RejectUnhonoredEncoderOptions(const OfflineRecognizerImpl &impl,
                                   const OfflineRecognizerConfig &config) {
  if (!config.model_config.encoder.Active() || impl.HonorsEncoderOptions()) {
    return;
  }
  // The implementation class names the family, e.g.
  // OfflineRecognizerParaformerImpl.
  std::string family = typeid(impl).name();
  auto begin = family.find("OfflineRecognizer");
  auto end = family.find("Impl", begin);
  if (begin != std::string::npos && end != std::string::npos) {
    family = family.substr(begin, end + 4 - begin);
  }
  SHERPA_ONNX_LOGE(
      "%s does not support --encoder.window.seconds, --encoder.lengths or "
      "--encoder.pad-to: its encoder is not wired to windowed or fixed-length "
      "encoding (topics/chunked-encoding.md). Unset them for this model.",
      family.c_str());
  SHERPA_ONNX_EXIT(-1);
}

}  // namespace

void OfflineRecognizerConfig::Register(ParseOptions *po) {
  feat_config.Register(po);
  model_config.Register(po);
  lm_config.Register(po);
  ctc_fst_decoder_config.Register(po);
  fusion.Register(po);
  hr.Register(po);
  presentation.Register(po);

  po->Register(
      "decoding-method", &decoding_method,
      "decoding method,"
      "Valid values: greedy_search, modified_beam_search, "
      "prefix_beam_search. "
      "modified_beam_search is applicable only for transducer models. "
      "prefix_beam_search can fuse --scorer with supported CTC, transducer "
      "and ONNX Whisper models.");

  po->Register("max-active-paths", &max_active_paths,
               "Maximum paths retained by beam search.");

  po->Register("blank-penalty", &blank_penalty,
               "Pre-softmax value subtracted from the transducer blank logit "
               "at every (t, u) step before log-softmax (positive values shift "
               "the log-partition adaptively per frame rather than cancelling "
               "over fixed-T alignments, lowering deletions at the cost of "
               "higher insertions). Useful to patch blank-bias drift from "
               "training/eval length or silence mismatch (e.g., concatenated "
               "long-clip training vs short/conversational eval); for LM "
               "shallow-fusion tax in beam search, prefer --length-bonus. "
               "Currently only applicable for transducer models.");

  po->Register(
      "hotwords-file", &hotwords_file,
      "The file containing hotwords, one words/phrases per line, For example: "
      "HELLO WORLD"
      "你好世界");

  po->Register("hotwords-score", &hotwords_score,
               "The bonus score for each token in context word/phrase. "
               "Used only when decoding_method is modified_beam_search");

  po->Register(
      "rule-fsts", &rule_fsts,
      "If not empty, it specifies fsts for inverse text normalization. "
      "If there are multiple fsts, they are separated by a comma.");

  po->Register(
      "rule-fars", &rule_fars,
      "If not empty, it specifies fst archives for inverse text normalization. "
      "If there are multiple archives, they are separated by a comma.");
}

// 'exists' resolves a path either against the file system or against a
// resource manager. 'validate_lm', 'validate_hr' and 'validate_model'
// validate the sub-configs the same way.
template <typename Exists, typename ValidateLM, typename ValidateHR,
          typename ValidateModel>
static bool ValidateOfflineRecognizerConfig(
    const OfflineRecognizerConfig &config, const Exists &exists,
    const ValidateLM &validate_lm, const ValidateHR &validate_hr,
    const ValidateModel &validate_model) {
  if (config.decoding_method == "modified_beam_search" ||
      config.decoding_method == "beam_search") {
    if (config.max_active_paths <= 0) {
      SHERPA_ONNX_LOGE("max_active_paths is less than 0! Given: %d",
                       config.max_active_paths);
      return false;
    }
    if (config.decoding_method == "modified_beam_search" &&
        !config.lm_config.model.empty() && !validate_lm()) {
      return false;
    }
  }

  if (!config.hotwords_file.empty() &&
      config.decoding_method != "modified_beam_search") {
    SHERPA_ONNX_LOGE(
        "Please use --decoding-method=modified_beam_search if you"
        " provide --hotwords-file. Given --decoding-method='%s'",
        config.decoding_method.c_str());
    return false;
  }

  // The CTC FST graph is always read from the file system, also when the
  // recognizer is created from a resource manager.
  if (!config.ctc_fst_decoder_config.graph.empty() &&
      !config.ctc_fst_decoder_config.Validate()) {
    SHERPA_ONNX_LOGE("Errors in fst_decoder");
    return false;
  }

  if (config.decoding_method == "prefix_beam_search") {
    const auto &whisper = config.model_config.whisper;
    if (!whisper.encoder.empty() && (whisper.enable_token_timestamps ||
                                     whisper.enable_segment_timestamps)) {
      SHERPA_ONNX_LOGE(
          "Whisper prefix_beam_search requires text-only decoding");
      return false;
    }
    if (!config.ctc_fst_decoder_config.graph.empty()) {
      SHERPA_ONNX_LOGE(
          "--decoding-method=prefix_beam_search cannot be used with "
          "--ctc-graph");
      return false;
    }
    if (config.max_active_paths <= 0) {
      SHERPA_ONNX_LOGE("max_active_paths is less than 0! Given: %d",
                       config.max_active_paths);
      return false;
    }
    if (!config.fusion.Validate()) {
      return false;
    }
  } else if (!config.fusion.scorers.empty()) {
    SHERPA_ONNX_LOGE(
        "--scorer is used only with --decoding-method=prefix_beam_search. "
        "Given --decoding-method='%s'",
        config.decoding_method.c_str());
    return false;
  } else if (!config.fusion.loop_guard.Validate()) {
    return false;
  }

  if (!config.hotwords_file.empty() && !exists(config.hotwords_file)) {
    SHERPA_ONNX_LOGE("--hotwords-file: '%s' does not exist",
                     config.hotwords_file.c_str());
    return false;
  }

  if (!config.rule_fsts.empty()) {
    std::vector<std::string> files;
    SplitStringToVector(config.rule_fsts, ",", false, &files);
    for (const auto &f : files) {
      if (!exists(f)) {
        SHERPA_ONNX_LOGE("Rule fst '%s' does not exist. ", f.c_str());
        return false;
      }
    }
  }

  if (!config.rule_fars.empty()) {
    std::vector<std::string> files;
    SplitStringToVector(config.rule_fars, ",", false, &files);
    for (const auto &f : files) {
      if (!exists(f)) {
        SHERPA_ONNX_LOGE("Rule far '%s' does not exist. ", f.c_str());
        return false;
      }
    }
  }

  if (!config.hr.lexicon.empty() && !config.hr.rule_fsts.empty() &&
      !validate_hr()) {
    return false;
  }

  if (!config.presentation.config_path.empty() &&
      !config.presentation.Validate()) {
    return false;
  }

  return validate_model();
}

// bpe_vocab is only read by the transducer recognizers (including the QNN
// ones) with modified_beam_search, to encode hotwords. Clearing modeling_unit
// for the other models and decoding methods skips that check and keeps every
// other check of the model config.
static OfflineModelConfig ModelConfigToValidate(
    const OfflineRecognizerConfig &config) {
  const auto &transducer = config.model_config.transducer;
  // Same rule OfflineModelConfig uses to decide whether to validate the
  // transducer. It also covers QNN transducers given only by context binaries.
  bool is_transducer = !transducer.encoder_filename.empty() ||
                       !transducer.decoder_filename.empty() ||
                       !transducer.joiner_filename.empty() ||
                       !transducer.qnn_config.context_binary.empty();

  OfflineModelConfig ans = config.model_config;
  if (!is_transducer || config.decoding_method != "modified_beam_search") {
    ans.modeling_unit.clear();
  }
  return ans;
}

bool OfflineRecognizerConfig::Validate() const {
  return ValidateOfflineRecognizerConfig(
      *this, [](const std::string &p) -> bool { return FileExists(p); },
      [this]() -> bool { return lm_config.Validate(); },
      [this]() -> bool { return hr.Validate(); },
      [this]() -> bool { return ModelConfigToValidate(*this).Validate(); });
}

template <typename Manager>
bool OfflineRecognizerConfig::Validate(Manager *mgr) const {
  return ValidateOfflineRecognizerConfig(
      *this, [mgr](const std::string &p) -> bool { return FileExists(mgr, p); },
      [this, mgr]() -> bool { return lm_config.Validate(mgr); },
      [this, mgr]() -> bool { return hr.Validate(mgr); },
      [this, mgr]() -> bool {
        return ModelConfigToValidate(*this).Validate(mgr);
      });
}

#if __ANDROID_API__ >= 9
template bool OfflineRecognizerConfig::Validate(AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool OfflineRecognizerConfig::Validate(
    NativeResourceManager *mgr) const;
#endif

std::string OfflineRecognizerConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineRecognizerConfig(";
  os << "feat_config=" << feat_config.ToString() << ", ";
  os << "model_config=" << model_config.ToString() << ", ";
  os << "lm_config=" << lm_config.ToString() << ", ";
  os << "ctc_fst_decoder_config=" << ctc_fst_decoder_config.ToString() << ", ";
  os << "fusion=" << fusion.ToString() << ", ";

  os << "decoding_method=\"" << decoding_method << "\", ";
  os << "max_active_paths=" << max_active_paths << ", ";
  os << "hotwords_file=\"" << hotwords_file << "\", ";
  os << "hotwords_score=" << hotwords_score << ", ";
  os << "blank_penalty=" << blank_penalty << ", ";
  os << "rule_fsts=\"" << rule_fsts << "\", ";
  os << "rule_fars=\"" << rule_fars << "\", ";
  os << "hr=" << hr.ToString() << ", ";
  os << "presentation=" << presentation.ToString() << ")";

  return os.str();
}

template <typename Manager>
OfflineRecognizer::OfflineRecognizer(Manager *mgr,
                                     const OfflineRecognizerConfig &config)
    : impl_(OfflineRecognizerImpl::Create(mgr, config)) {
  if (!impl_) {
    throw std::runtime_error(
        "Failed to create an OfflineRecognizer from the given config and "
        "resource manager");
  }
  RejectUnhonoredEncoderOptions(*impl_, config);
  if (!config.presentation.config_path.empty()) {
    presentation_ = std::make_unique<OfflinePresentation>(config.presentation);
  }
}

OfflineRecognizer::OfflineRecognizer(const OfflineRecognizerConfig &config)
    : impl_(OfflineRecognizerImpl::Create(config)) {
  if (impl_) RejectUnhonoredEncoderOptions(*impl_, config);
  if (!config.presentation.config_path.empty()) {
    presentation_ = std::make_unique<OfflinePresentation>(config.presentation);
  }
}

OfflineRecognizer::~OfflineRecognizer() = default;

std::unique_ptr<OfflineStream> OfflineRecognizer::CreateStream(
    const std::string &hotwords) const {
  return impl_->CreateStream(hotwords);
}

std::unique_ptr<OfflineStream> OfflineRecognizer::CreateStream() const {
  return impl_->CreateStream();
}

void OfflineRecognizer::EncodeStreams(OfflineStream **ss, int32_t n) const {
  impl_->EncodeStreams(ss, n);
}

void OfflineRecognizer::DecodeStreams(OfflineStream **ss, int32_t n) const {
  impl_->DecodeStreams(ss, n);

  for (int32_t i = 0; i < n; ++i) {
    auto r = ss[i]->GetResult();
    r.text = RemoveLeadingSpaces(r.text);
    if (presentation_) {
      r.display_text = presentation_->Present(r.text, r.tokens);
    }
    ss[i]->SetResult(r);
  }
}

void OfflineRecognizer::SetConfig(const OfflineRecognizerConfig &config) {
  impl_->SetConfig(config);
}

OfflineRecognizerConfig OfflineRecognizer::GetConfig() const {
  return impl_->GetConfig();
}

#if __ANDROID_API__ >= 9
template OfflineRecognizer::OfflineRecognizer(
    AAssetManager *mgr, const OfflineRecognizerConfig &config);
#endif

#if __OHOS__
template OfflineRecognizer::OfflineRecognizer(
    NativeResourceManager *mgr, const OfflineRecognizerConfig &config);
#endif

}  // namespace sherpa_onnx
