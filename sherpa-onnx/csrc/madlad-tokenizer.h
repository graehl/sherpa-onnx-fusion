// sherpa-onnx/csrc/madlad-tokenizer.h
//
// Copyright (c)  2026  Language Weaver

#ifndef SHERPA_ONNX_CSRC_MADLAD_TOKENIZER_H_
#define SHERPA_ONNX_CSRC_MADLAD_TOKENIZER_H_

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace sherpa_onnx {

// Minimal Hugging Face `tokenizer.json` Unigram tokenizer for MADLAD-400
// (WhitespaceSplit -> Metaspace('▁', always) -> Viterbi Unigram -> append </s>;
// decode via Metaspace('▁', always), skipping special tokens).
//
// Does NOT apply Unicode NFC/NFD normalization: Main49/Main69 vocabularies are
// NFC/NFD-closed and Bengali embeddings are NFD-sensitive.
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
  int64_t PadId() const { return pad_id_; }
  int64_t EosId() const { return eos_id_; }
  int64_t UnkId() const { return unk_id_; }
  int64_t VocabSize() const { return static_cast<int64_t>(pieces_.size()); }

 private:
  struct TrieNode {
    std::unordered_map<uint8_t, int32_t> children;
    int32_t token_id = -1;
    float score = 0.0f;
  };

  void InsertPiece(const std::string &piece, int32_t id, float score);
  void EncodeWord(const std::string &word, std::vector<int64_t> *out) const;

  std::vector<std::string> pieces_;
  std::vector<uint8_t> is_special_;
  std::vector<TrieNode> trie_;

  int64_t bos_id_ = 0;  // T5 decoder_start_token_id = 0
  int64_t pad_id_ = 1;  // MADLAD pad_token_id = 1 (<s>)
  int64_t eos_id_ = 2;  // </s>
  int64_t unk_id_ = 0;  // <unk>
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_MADLAD_TOKENIZER_H_
