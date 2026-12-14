// sherpa-onnx/csrc/offline-translator-gemma-litertlm-impl.cc
//
// Copyright (c)  2026  Language Weaver

#include "sherpa-onnx/csrc/offline-translator-gemma-litertlm-impl.h"

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

#include "nlohmann/json.hpp"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

namespace {

constexpr int kLiteRtLmStatusOk = 0;
constexpr int kLiteRtLmSamplerTypeTopP = 2;

std::string TrimWhitespace(const std::string &s) {
  size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) {
    ++b;
  }
  size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) {
    --e;
  }
  return s.substr(b, e - b);
}

}  // namespace

struct OfflineTranslatorGemmaLiteRtLmImpl::Api {
  void *dl = nullptr;

  using FnGetLastError = const char *(*)();
  using FnSettingsCreate = int (*)(const char *, const char *, const char *,
                                   const char *, void **);
  using FnSettingsDelete = void (*)(void *);
  using FnSettingsSetMaxNumTokens = int (*)(void *, int);
  using FnSettingsSetNumThreads = int (*)(void *, int);
  using FnSettingsSetDispatchDir = int (*)(void *, const char *);
  using FnEngineCreate = int (*)(const void *, void **);
  using FnEngineDelete = void (*)(void *);

  using FnSamplerCreate = int (*)(int, void **);
  using FnSamplerDelete = void (*)(void *);
  using FnSamplerSetTopK = int (*)(void *, int32_t);
  using FnSamplerSetTopP = int (*)(void *, float);
  using FnSamplerSetTemp = int (*)(void *, float);

  using FnSessionConfigCreate = int (*)(void **);
  using FnSessionConfigDelete = void (*)(void *);
  using FnSessionConfigSetSampler = int (*)(void *, const void *);
  using FnSessionConfigSetMaxOut = int (*)(void *, int);

  using FnThinkingCreate = int (*)(void **);
  using FnThinkingDelete = void (*)(void *);
  using FnThinkingSetEnable = int (*)(void *, bool);

  using FnConvConfigCreate = int (*)(void **);
  using FnConvConfigDelete = void (*)(void *);
  using FnConvConfigSetSession = int (*)(void *, const void *);
  using FnConvConfigSetThinking = int (*)(void *, const void *);

  using FnConvCreate = int (*)(void *, const void *, void **);
  using FnConvDelete = void (*)(void *);
  using FnConvSendMessage = int (*)(void *, const char *, const void *,
                                    const void *, void **);

  using FnRespGetString = int (*)(const void *, const char **);
  using FnRespDelete = void (*)(void *);

  FnGetLastError get_last_error = nullptr;
  FnSettingsCreate settings_create = nullptr;
  FnSettingsDelete settings_delete = nullptr;
  FnSettingsSetMaxNumTokens settings_set_max_num_tokens = nullptr;
  FnSettingsSetNumThreads settings_set_num_threads = nullptr;
  FnSettingsSetDispatchDir settings_set_dispatch_dir = nullptr;
  FnEngineCreate engine_create = nullptr;
  FnEngineDelete engine_delete = nullptr;

  FnSamplerCreate sampler_create = nullptr;
  FnSamplerDelete sampler_delete = nullptr;
  FnSamplerSetTopK sampler_set_top_k = nullptr;
  FnSamplerSetTopP sampler_set_top_p = nullptr;
  FnSamplerSetTemp sampler_set_temp = nullptr;

  FnSessionConfigCreate session_config_create = nullptr;
  FnSessionConfigDelete session_config_delete = nullptr;
  FnSessionConfigSetSampler session_config_set_sampler = nullptr;
  FnSessionConfigSetMaxOut session_config_set_max_out = nullptr;

  FnThinkingCreate thinking_create = nullptr;
  FnThinkingDelete thinking_delete = nullptr;
  FnThinkingSetEnable thinking_set_enable = nullptr;

  FnConvConfigCreate conv_config_create = nullptr;
  FnConvConfigDelete conv_config_delete = nullptr;
  FnConvConfigSetSession conv_config_set_session = nullptr;
  FnConvConfigSetThinking conv_config_set_thinking = nullptr;

  FnConvCreate conv_create = nullptr;
  FnConvDelete conv_delete = nullptr;
  FnConvSendMessage conv_send_message = nullptr;

  FnRespGetString resp_get_string = nullptr;
  FnRespDelete resp_delete = nullptr;

  ~Api() {
#if !defined(_WIN32)
    if (dl != nullptr) {
      dlclose(dl);
    }
#endif
  }

  void Check(int status, const char *what) const {
    if (status != kLiteRtLmStatusOk) {
      const char *msg = get_last_error ? get_last_error() : "";
      std::ostringstream os;
      os << "LiteRT-LM " << what << " failed (status=" << status
         << "): " << (msg ? msg : "");
      throw std::runtime_error(os.str());
    }
  }

  template <typename Fn>
  void LoadSym(Fn *dst, const char *name) {
#if !defined(_WIN32)
    void *sym = dlsym(dl, name);
    if (!sym) {
      throw std::runtime_error(std::string("LiteRT-LM missing symbol: ") +
                               name);
    }
    *dst = reinterpret_cast<Fn>(sym);
#else
    (void)dst;
    (void)name;
    throw std::runtime_error(
        "LiteRT-LM dynamic loading not supported on Win32");
#endif
  }

  void Load(const std::string &lib_path) {
#if !defined(_WIN32)
    std::string target = lib_path;
    if (target.empty()) {
      const char *env_lib = std::getenv("LITERT_LM_LIB");
      if (env_lib != nullptr && env_lib[0] != '\0') {
        target = env_lib;
      } else {
        target = "liblitert-lm.so";
      }
    }
    dl = dlopen(target.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
      const char *err = dlerror();
      throw std::runtime_error("Failed to dlopen LiteRT-LM library '" + target +
                               "': " + (err ? err : "unknown error"));
    }

    LoadSym(&get_last_error, "litert_lm_get_last_error_message");
    LoadSym(&settings_create, "litert_lm_engine_settings_create");
    LoadSym(&settings_delete, "litert_lm_engine_settings_delete");
    LoadSym(&settings_set_max_num_tokens,
            "litert_lm_engine_settings_set_max_num_tokens");
    LoadSym(&settings_set_num_threads,
            "litert_lm_engine_settings_set_num_threads");
    LoadSym(&settings_set_dispatch_dir,
            "litert_lm_engine_settings_set_litert_dispatch_lib_dir");
    LoadSym(&engine_create, "litert_lm_engine_create");
    LoadSym(&engine_delete, "litert_lm_engine_delete");

    LoadSym(&sampler_create, "litert_lm_sampler_params_create");
    LoadSym(&sampler_delete, "litert_lm_sampler_params_delete");
    LoadSym(&sampler_set_top_k, "litert_lm_sampler_params_set_top_k");
    LoadSym(&sampler_set_top_p, "litert_lm_sampler_params_set_top_p");
    LoadSym(&sampler_set_temp, "litert_lm_sampler_params_set_temperature");

    LoadSym(&session_config_create, "litert_lm_session_config_create");
    LoadSym(&session_config_delete, "litert_lm_session_config_delete");
    LoadSym(&session_config_set_sampler,
            "litert_lm_session_config_set_sampler_params");
    LoadSym(&session_config_set_max_out,
            "litert_lm_session_config_set_max_output_tokens");

    LoadSym(&thinking_create, "litert_lm_thinking_config_create");
    LoadSym(&thinking_delete, "litert_lm_thinking_config_delete");
    LoadSym(&thinking_set_enable,
            "litert_lm_thinking_config_set_enable_thinking");

    LoadSym(&conv_config_create, "litert_lm_conversation_config_create");
    LoadSym(&conv_config_delete, "litert_lm_conversation_config_delete");
    LoadSym(&conv_config_set_session,
            "litert_lm_conversation_config_set_session_config");
    LoadSym(&conv_config_set_thinking,
            "litert_lm_conversation_config_set_thinking_config");

    LoadSym(&conv_create, "litert_lm_conversation_create");
    LoadSym(&conv_delete, "litert_lm_conversation_delete");
    LoadSym(&conv_send_message, "litert_lm_conversation_send_message");

    LoadSym(&resp_get_string, "litert_lm_json_response_get_string");
    LoadSym(&resp_delete, "litert_lm_json_response_delete");
#else
    (void)lib_path;
    throw std::runtime_error(
        "LiteRT-LM dynamic loading not supported on Win32");
#endif
  }
};

std::string ExtractLiteRtLmResponseText(const std::string &resp_json) {
  if (resp_json.empty()) {
    return {};
  }
  nlohmann::json j = nlohmann::json::parse(resp_json);
  std::string out;
  if (j.is_object() && j.contains("content")) {
    const auto &content = j["content"];
    if (content.is_string()) {
      out = content.get<std::string>();
    } else if (content.is_array()) {
      for (const auto &part : content) {
        if (part.is_object() && part.value("type", "") == "text" &&
            part.contains("text") && part["text"].is_string()) {
          out.append(part["text"].get<std::string>());
        }
      }
    }
  } else if (j.is_string()) {
    out = j.get<std::string>();
  }
  return TrimWhitespace(out);
}

OfflineTranslatorGemmaLiteRtLmImpl::OfflineTranslatorGemmaLiteRtLmImpl(
    const OfflineTranslatorConfig &config)
    : config_(config), api_(std::make_unique<Api>()) {
  const auto &g = config_.model.gemma;
  api_->Load(g.litert_lm_lib);

  void *settings = nullptr;
  api_->Check(api_->settings_create(g.model.c_str(), g.backend.c_str(), nullptr,
                                    nullptr, &settings),
              "engine_settings_create");

  auto delete_settings = [&]() {
    if (settings) {
      api_->settings_delete(settings);
      settings = nullptr;
    }
  };

  try {
    api_->Check(api_->settings_set_max_num_tokens(settings, g.max_num_tokens),
                "set_max_num_tokens");
    if (config_.model.num_threads > 0 && g.backend == "cpu") {
      api_->Check(
          api_->settings_set_num_threads(settings, config_.model.num_threads),
          "set_num_threads");
    }
    if (!g.dispatch_dir.empty()) {
      api_->Check(
          api_->settings_set_dispatch_dir(settings, g.dispatch_dir.c_str()),
          "set_litert_dispatch_lib_dir");
    }
    api_->Check(api_->engine_create(settings, &engine_), "engine_create");
  } catch (...) {
    delete_settings();
    throw;
  }
  delete_settings();

  if (config_.model.debug) {
    SHERPA_ONNX_LOGE(
        "Gemma LiteRT-LM loaded: model=%s backend=%s max_num_tokens=%d "
        "max_new_tokens=%d enable_thinking=%s",
        g.model.c_str(), g.backend.c_str(), g.max_num_tokens, g.max_new_tokens,
        g.enable_thinking ? "true" : "false");
  }
}

OfflineTranslatorGemmaLiteRtLmImpl::~OfflineTranslatorGemmaLiteRtLmImpl() {
  if (engine_ != nullptr && api_ != nullptr && api_->engine_delete != nullptr) {
    api_->engine_delete(engine_);
    engine_ = nullptr;
  }
}

std::string OfflineTranslatorGemmaLiteRtLmImpl::Translate(
    const std::string &text, const std::string &src_lang,
    const std::string &tgt_lang) const {
  if (text.empty()) {
    return {};
  }
  if (tgt_lang.empty()) {
    throw std::invalid_argument(
        "Gemma MT Translate requires a non-empty target language code");
  }

  const auto &g = config_.model.gemma;
  const std::string prompt =
      FormatGemmaMtPrompt(text, src_lang, tgt_lang, g.prompt_template);

  std::lock_guard<std::mutex> lock(run_mutex_);

  void *sp = nullptr;
  void *sc = nullptr;
  void *tc = nullptr;
  void *cc = nullptr;
  void *conv = nullptr;
  void *resp = nullptr;

  auto cleanup = [&]() {
    if (resp) api_->resp_delete(resp);
    if (conv) api_->conv_delete(conv);
    if (cc) api_->conv_config_delete(cc);
    if (tc) api_->thinking_delete(tc);
    if (sc) api_->session_config_delete(sc);
    if (sp) api_->sampler_delete(sp);
  };

  try {
    // LiteRT-LM's CPU sampler factory implements TopP (enum 2); greedy is
    // achieved via top_k=1 and temperature=0.0.
    api_->Check(api_->sampler_create(kLiteRtLmSamplerTypeTopP, &sp),
                "sampler_params_create");
    api_->Check(api_->sampler_set_top_k(sp, g.top_k), "sampler_set_top_k");
    api_->Check(api_->sampler_set_top_p(sp, g.top_p), "sampler_set_top_p");
    api_->Check(api_->sampler_set_temp(sp, g.temperature),
                "sampler_set_temperature");

    api_->Check(api_->session_config_create(&sc), "session_config_create");
    api_->Check(api_->session_config_set_sampler(sc, sp),
                "session_config_set_sampler_params");
    api_->Check(api_->session_config_set_max_out(sc, g.max_new_tokens),
                "session_config_set_max_output_tokens");

    api_->Check(api_->thinking_create(&tc), "thinking_config_create");
    api_->Check(api_->thinking_set_enable(tc, g.enable_thinking),
                "thinking_config_set_enable_thinking");

    api_->Check(api_->conv_config_create(&cc), "conversation_config_create");
    api_->Check(api_->conv_config_set_session(cc, sc),
                "conversation_config_set_session_config");
    api_->Check(api_->conv_config_set_thinking(cc, tc),
                "conversation_config_set_thinking_config");

    api_->Check(api_->conv_create(engine_, cc, &conv), "conversation_create");

    nlohmann::json msg = {
        {"role", "user"},
        {"content",
         nlohmann::json::array({{{"type", "text"}, {"text", prompt}}})},
    };
    const std::string msg_str = msg.dump();

    api_->Check(
        api_->conv_send_message(conv, msg_str.c_str(), nullptr, nullptr, &resp),
        "conversation_send_message");

    const char *resp_cstr = "";
    api_->Check(api_->resp_get_string(resp, &resp_cstr),
                "json_response_get_string");
    std::string result =
        ExtractLiteRtLmResponseText(resp_cstr ? resp_cstr : "");
    cleanup();
    return result;
  } catch (...) {
    cleanup();
    throw;
  }
}

}  // namespace sherpa_onnx
