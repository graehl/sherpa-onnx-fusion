// sherpa-onnx/csrc/unigram-tokenizer.h
//
// Copyright (c)  2026  Language Weaver

#ifndef SHERPA_ONNX_CSRC_UNIGRAM_TOKENIZER_H_
#define SHERPA_ONNX_CSRC_UNIGRAM_TOKENIZER_H_

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace sherpa_onnx {

// Minimal Hugging Face `tokenizer.json` Unigram SentencePiece tokenizer
// (optional Precompiled charsmap normalizer -> Metaspace('▁', always) ->
// Viterbi Unigram -> optional BOS/EOS; decode via Metaspace('▁', always),
// skipping special tokens).
//
// Supports both sentence-level Encode/Decode (e.g. MADLAD-400) and
// pre-tokenized word-level EncodeWords with word_id tracking and max_length
// truncation (e.g. XLM-RoBERTa / multilingual-e5 token classifiers).
class UnigramTokenizer {
 public:
  struct Options {
    // Apply the `Precompiled` normalizer from `tokenizer.json` when present.
    // Set false for models whose vocabularies are NFD/NFC-sensitive (e.g.
    // MADLAD-400).
    bool apply_precompiled_normalizer = true;
  };

  struct WordEncoding {
    std::vector<int64_t> input_ids;
    // Parallel to input_ids: index into the input `words` vector, or -1 for
    // special tokens (BOS/EOS).
    std::vector<int32_t> word_ids;
  };

  explicit UnigramTokenizer(const std::string &tokenizer_json_path);
  UnigramTokenizer(const std::string &tokenizer_json_path,
                   const Options &options);

  // Split `text` on Unicode whitespace, encode each word with Metaspace +
  // Viterbi Unigram, optionally prepending BOS and/or appending EOS.
  std::vector<int64_t> Encode(const std::string &text, bool add_bos = false,
                              bool add_eos = true) const;

  // Encode pre-split `words` (matching HF `is_split_into_words=True`),
  // tracking the source word index for each subword token. When
  // `add_special_tokens` is true, wraps with [bos_id, ..., eos_id]. If
  // `max_length > 0`, truncates the total sequence to at most `max_length`
  // tokens (keeping the trailing EOS when `add_special_tokens` is true).
  WordEncoding EncodeWords(const std::vector<std::string> &words,
                           bool add_special_tokens = true,
                           int32_t max_length = 0) const;

  // Decode token IDs back to UTF-8 text, skipping special tokens.
  std::string Decode(const std::vector<int64_t> &ids) const;

  int64_t BosId() const { return bos_id_; }
  int64_t PadId() const { return pad_id_; }
  int64_t EosId() const { return eos_id_; }
  int64_t UnkId() const { return unk_id_; }
  int64_t VocabSize() const { return static_cast<int64_t>(pieces_.size()); }

  // Split UTF-8 text on Unicode whitespace (matching Rust `char::is_whitespace`
  // / Python `str.split()`).
  static std::vector<std::string> SplitUnicodeWhitespace(
      const std::string &text);

 private:
  struct TrieNode {
    std::unordered_map<uint8_t, int32_t> children;
    int32_t token_id = -1;
    float score = 0.0f;
  };

  void InsertPiece(const std::string &piece, int32_t id, float score);
  std::string NormalizePrecompiled(const std::string &text) const;
  void EncodeWord(const std::string &word, std::vector<int64_t> *out) const;

  std::vector<std::string> pieces_;
  std::vector<uint8_t> is_special_;
  std::vector<TrieNode> trie_;

  // Optional SentencePiece Precompiled charsmap (Darts double-array + string
  // pool).
  std::vector<uint32_t> precompiled_trie_;
  std::string precompiled_normalized_;
  bool apply_precompiled_normalizer_ = true;

  int64_t bos_id_ = 0;
  int64_t pad_id_ = 1;
  int64_t eos_id_ = 2;
  int64_t unk_id_ = 3;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_UNIGRAM_TOKENIZER_H_
