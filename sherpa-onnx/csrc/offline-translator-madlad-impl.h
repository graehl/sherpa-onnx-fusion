// sherpa-onnx/csrc/offline-translator-madlad-impl.h
//
// Copyright (c)  2026  Language Weaver

#ifndef SHERPA_ONNX_CSRC_OFFLINE_TRANSLATOR_MADLAD_IMPL_H_
#define SHERPA_ONNX_CSRC_OFFLINE_TRANSLATOR_MADLAD_IMPL_H_

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "onnxruntime_cxx_api.h"  // NOLINT
#include "sherpa-onnx/csrc/madlad-tokenizer.h"
#include "sherpa-onnx/csrc/offline-translator-impl.h"
#include "sherpa-onnx/csrc/offline-translator.h"

namespace sherpa_onnx {

// Offline MADLAD-400 ONNX translator supporting both:
//  - stock encoder+decoder_with_past exports (e.g. Main69 v3 wo-int8), and
//  - decoder-conditioned (`tgt_lang_cond`) exports carrying an extra int64
//    `tgt_lang_id [B]` input and `tgt_lang_cond_langs` ONNX model metadata.
class OfflineTranslatorMadladImpl : public OfflineTranslatorImpl {
 public:
  explicit OfflineTranslatorMadladImpl(const OfflineTranslatorConfig &config);

  std::string Translate(const std::string &text, const std::string &src_lang,
                        const std::string &tgt_lang) const override;

  bool HasTgtLangCond() const { return has_tgt_lang_cond_; }
  bool HasSecondTokenDraft() const { return has_second_token_; }

 private:
  int64_t ResolveTgtLangId(const std::string &tgt_lang) const;

  OfflineTranslatorConfig config_;
  MadladTokenizer tokenizer_;

  Ort::Env env_;
  Ort::SessionOptions sess_opts_;
  mutable Ort::AllocatorWithDefaultOptions allocator_;
  Ort::MemoryInfo cpu_mem_info_;

  std::unique_ptr<Ort::Session> encoder_sess_;
  std::unique_ptr<Ort::Session> decoder_sess_;
  std::unique_ptr<Ort::Session> second_token_cross_sess_;

  std::vector<std::string> enc_input_names_;
  std::vector<const char *> enc_input_names_ptr_;
  std::vector<std::string> enc_output_names_;
  std::vector<const char *> enc_output_names_ptr_;

  std::vector<std::string> dec_input_names_;
  std::vector<const char *> dec_input_names_ptr_;
  std::vector<std::string> dec_output_names_;
  std::vector<const char *> dec_output_names_ptr_;

  std::vector<std::string> st_cross_input_names_;
  std::vector<const char *> st_cross_input_names_ptr_;
  std::vector<std::string> st_cross_output_names_;
  std::vector<const char *> st_cross_output_names_ptr_;

  // Indices of encoder outputs (cross.{i}.{key,value}, last_hidden_state),
  // keyed by name.
  std::unordered_map<std::string, size_t> enc_output_index_;
  // Indices of second_token_cross outputs (second_token.cross.{key,value}),
  // keyed by name.
  std::unordered_map<std::string, size_t> st_cross_output_index_;
  // Indices of present.{i}.{key,value} in decoder outputs, keyed by past name.
  std::unordered_map<std::string, size_t> past_to_present_out_index_;
  size_t logits_out_index_ = 0;
  size_t tokens_out_index_ = 0;
  size_t accepted_out_index_ = 0;
  size_t guess_out_index_ = 0;

  int64_t num_heads_ = 16;
  int64_t head_dim_ = 128;

  bool has_tgt_lang_cond_ = false;
  bool has_second_token_ = false;
  std::unordered_map<std::string, int64_t> tgt_lang_to_id_;
  mutable std::mutex run_mutex_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_TRANSLATOR_MADLAD_IMPL_H_
