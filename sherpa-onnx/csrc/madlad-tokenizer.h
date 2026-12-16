// sherpa-onnx/csrc/madlad-tokenizer.h
//
// Copyright (c)  2026  Language Weaver

#ifndef SHERPA_ONNX_CSRC_MADLAD_TOKENIZER_H_
#define SHERPA_ONNX_CSRC_MADLAD_TOKENIZER_H_

#include <cstdint>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/unigram-tokenizer.h"

namespace sherpa_onnx {

// Minimal Hugging Face `tokenizer.json` Unigram tokenizer for MADLAD-400
// (WhitespaceSplit -> Metaspace('▁', always) -> Viterbi Unigram -> append </s>;
// decode via Metaspace('▁', always), skipping special tokens).
//
// Does NOT apply Unicode NFC/NFD or Precompiled normalization: Main49/Main69
// vocabularies are NFC/NFD-closed and Bengali embeddings are NFD-sensitive.
class MadladTokenizer {
 public:
  explicit MadladTokenizer(const std::string &tokenizer_json_path);

  // Encode raw UTF-8 text (e.g. "<2fr> Hello, world!").
  // When add_eos is true, appends eos_id() (2).
  std::vector<int64_t> Encode(const std::string &text,
                              bool add_eos = true) const;

  // Decode token ids back to UTF-8 text, skipping special tokens (<unk>, <s>,
  // </s>).
  std::string Decode(const std::vector<int64_t> &ids) const;

  int64_t BosId() const { return bos_id_; }
  int64_t PadId() const { return tok_.PadId(); }
  int64_t EosId() const { return tok_.EosId(); }
  int64_t UnkId() const { return tok_.UnkId(); }
  int64_t VocabSize() const { return tok_.VocabSize(); }

 private:
  UnigramTokenizer tok_;
  int64_t bos_id_ = 0;  // T5 decoder_start_token_id = 0
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_MADLAD_TOKENIZER_H_
