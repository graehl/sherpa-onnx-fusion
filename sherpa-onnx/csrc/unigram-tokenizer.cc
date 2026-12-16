// sherpa-onnx/csrc/unigram-tokenizer.cc
//
// Copyright (c)  2026  Language Weaver

#include "sherpa-onnx/csrc/unigram-tokenizer.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"

namespace sherpa_onnx {

namespace {

constexpr const char *kMetaspace = "\xE2\x96\x81";  // U+2581 '▁'
constexpr size_t kMetaspaceLen = 3;

size_t Utf8CharLen(const std::string &s, size_t pos) {
  const uint8_t c = static_cast<uint8_t>(s[pos]);
  size_t len = 1;
  if ((c & 0x80) == 0) {
    len = 1;
  } else if ((c & 0xE0) == 0xC0) {
    len = 2;
  } else if ((c & 0xF0) == 0xE0) {
    len = 3;
  } else if ((c & 0xF8) == 0xF0) {
    len = 4;
  }
  return (pos + len <= s.size()) ? len : (s.size() - pos);
}

uint32_t NextUtf8Codepoint(const std::string &s, size_t *pos) {
  const size_t i = *pos;
  const uint8_t c = static_cast<uint8_t>(s[i]);
  if ((c & 0x80) == 0) {
    *pos = i + 1;
    return c;
  }
  if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
    *pos = i + 2;
    return ((c & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3Fu);
  }
  if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
    *pos = i + 3;
    return ((c & 0x0Fu) << 12) |
           ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
           (static_cast<uint8_t>(s[i + 2]) & 0x3Fu);
  }
  if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
    *pos = i + 4;
    return ((c & 0x07u) << 18) |
           ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 12) |
           ((static_cast<uint8_t>(s[i + 2]) & 0x3Fu) << 6) |
           (static_cast<uint8_t>(s[i + 3]) & 0x3Fu);
  }
  *pos = i + 1;
  return c;
}

// Matches Rust `char::is_whitespace()` and Python `str.isspace()` for Unicode
// whitespace separators and ASCII control whitespace.
bool IsUnicodeWhitespace(uint32_t cp) {
  if (cp <= 0x20) {
    return cp == 0x09 || cp == 0x0A || cp == 0x0B || cp == 0x0C || cp == 0x0D ||
           cp == 0x20;
  }
  if (cp == 0x85 || cp == 0xA0 || cp == 0x1680 || cp == 0x2028 ||
      cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000) {
    return true;
  }
  if (cp >= 0x2000 && cp <= 0x200A) {
    return true;
  }
  return false;
}

std::string Base64Decode(const std::string &in) {
  static constexpr int8_t kDec[256] = {
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, 62, -1, -1, -1, 63, 52, 53, 54, 55, 56, 57,
      58, 59, 60, 61, -1, -1, -1, -1, -1, -1, -1, 0,  1,  2,  3,  4,  5,  6,
      7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
      25, -1, -1, -1, -1, -1, -1, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36,
      37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1,
  };
  std::string out;
  out.reserve((in.size() / 4) * 3);
  uint32_t val = 0;
  int bits = -8;
  for (unsigned char c : in) {
    if (c == '=') break;
    int8_t d = kDec[c];
    if (d < 0) continue;
    val = (val << 6) | static_cast<uint32_t>(d);
    bits += 6;
    if (bits >= 0) {
      out.push_back(static_cast<char>((val >> bits) & 0xFFu));
      bits -= 8;
    }
  }
  return out;
}

std::string FindPrecompiledCharsmap(const nlohmann::json &norm) {
  if (!norm.is_object()) return {};
  const std::string type = norm.value("type", "");
  if (type == "Precompiled") {
    return norm.value("precompiled_charsmap", "");
  }
  if (type == "Sequence" && norm.contains("normalizers") &&
      norm["normalizers"].is_array()) {
    for (const auto &sub : norm["normalizers"]) {
      std::string found = FindPrecompiledCharsmap(sub);
      if (!found.empty()) return found;
    }
  }
  return {};
}

// Darts double-array unit helpers (matching SentencePiece Precompiled).
inline uint32_t DartsOffset(uint32_t unit) {
  return (unit >> 10) << ((unit & (1u << 9)) >> 6);
}
inline bool DartsHasLeaf(uint32_t unit) { return ((unit >> 8) & 1u) != 0; }
inline uint32_t DartsLabel(uint32_t unit) {
  return unit & ((1u << 31) | 0xFFu);
}
inline uint32_t DartsValue(uint32_t unit) { return unit & ((1u << 31) - 1u); }

}  // namespace

std::vector<std::string> UnigramTokenizer::SplitUnicodeWhitespace(
    const std::string &text) {
  std::vector<std::string> out;
  size_t i = 0;
  const size_t n = text.size();
  while (i < n) {
    while (i < n) {
      size_t next = i;
      uint32_t cp = NextUtf8Codepoint(text, &next);
      if (!IsUnicodeWhitespace(cp)) break;
      i = next;
    }
    const size_t start = i;
    while (i < n) {
      size_t next = i;
      uint32_t cp = NextUtf8Codepoint(text, &next);
      if (IsUnicodeWhitespace(cp)) break;
      i = next;
    }
    if (i > start) {
      out.emplace_back(text.substr(start, i - start));
    }
  }
  return out;
}

UnigramTokenizer::UnigramTokenizer(const std::string &tokenizer_json_path)
    : UnigramTokenizer(tokenizer_json_path, Options{}) {}

UnigramTokenizer::UnigramTokenizer(const std::string &tokenizer_json_path,
                                   const Options &options)
    : apply_precompiled_normalizer_(options.apply_precompiled_normalizer) {
  std::ifstream ifs(tokenizer_json_path, std::ios::binary);
  if (!ifs) {
    throw std::runtime_error("UnigramTokenizer: failed to open " +
                             tokenizer_json_path);
  }

  nlohmann::json root = nlohmann::json::parse(ifs);
  const auto &model = root.at("model");
  const std::string model_type = model.value("type", "");
  if (model_type != "Unigram") {
    throw std::runtime_error("UnigramTokenizer: expected Unigram model, got '" +
                             model_type + "'");
  }

  const auto &vocab = model.at("vocab");
  if (!vocab.is_array() || vocab.empty()) {
    throw std::runtime_error("UnigramTokenizer: empty vocab in " +
                             tokenizer_json_path);
  }

  if (model.contains("unk_id") && model["unk_id"].is_number_integer()) {
    unk_id_ = model["unk_id"].get<int64_t>();
  }

  pieces_.reserve(vocab.size());
  is_special_.assign(vocab.size(), 0);
  trie_.clear();
  trie_.emplace_back();  // root = 0

  bool found_pad = false;
  int32_t id = 0;
  for (const auto &entry : vocab) {
    const std::string piece = entry.at(0).get<std::string>();
    pieces_.push_back(piece);
    if (piece == "<s>") {
      bos_id_ = id;
      is_special_[id] = 1;
    } else if (piece == "<pad>") {
      pad_id_ = id;
      found_pad = true;
      is_special_[id] = 1;
    } else if (piece == "</s>") {
      eos_id_ = id;
      is_special_[id] = 1;
    } else if (piece == "<unk>") {
      unk_id_ = id;
      is_special_[id] = 1;
    }
    ++id;
  }
  if (!found_pad) {
    pad_id_ = bos_id_;
  }

  if (root.contains("added_tokens") && root["added_tokens"].is_array()) {
    for (const auto &tok : root["added_tokens"]) {
      const int32_t tid = tok.value("id", -1);
      if (tid >= 0 && static_cast<size_t>(tid) < is_special_.size() &&
          tok.value("special", false)) {
        is_special_[tid] = 1;
      }
    }
  }

  for (int32_t i = 0; i < static_cast<int32_t>(pieces_.size()); ++i) {
    if (is_special_[i] || pieces_[i].empty()) {
      continue;
    }
    const float score = vocab[i].at(1).get<float>();
    InsertPiece(pieces_[i], i, score);
  }

  if (apply_precompiled_normalizer_ && root.contains("normalizer")) {
    const std::string b64 = FindPrecompiledCharsmap(root["normalizer"]);
    if (!b64.empty()) {
      const std::string blob = Base64Decode(b64);
      if (blob.size() >= 4) {
        uint32_t trie_bytes = 0;
        std::memcpy(&trie_bytes, blob.data(), sizeof(uint32_t));
        if ((trie_bytes % 4) == 0 && 4u + trie_bytes <= blob.size()) {
          const size_t n_units = trie_bytes / 4;
          precompiled_trie_.resize(n_units);
          std::memcpy(precompiled_trie_.data(), blob.data() + 4, trie_bytes);
          precompiled_normalized_.assign(blob.data() + 4 + trie_bytes,
                                         blob.size() - 4 - trie_bytes);
        }
      }
    }
  }
}

void UnigramTokenizer::InsertPiece(const std::string &piece, int32_t id,
                                   float score) {
  int32_t node = 0;
  for (unsigned char ch : piece) {
    auto it = trie_[node].children.find(ch);
    if (it == trie_[node].children.end()) {
      int32_t next = static_cast<int32_t>(trie_.size());
      trie_[node].children.emplace(ch, next);
      trie_.emplace_back();
      node = next;
    } else {
      node = it->second;
    }
  }
  trie_[node].token_id = id;
  trie_[node].score = score;
}

std::string UnigramTokenizer::NormalizePrecompiled(
    const std::string &text) const {
  if (precompiled_trie_.empty() || text.empty()) {
    return text;
  }

  std::string out;
  out.reserve(text.size());
  const size_t n = text.size();
  size_t i = 0;
  while (i < n) {
    size_t node_pos = 0;
    uint32_t unit = precompiled_trie_[0];
    node_pos ^= DartsOffset(unit);

    size_t best_len = 0;
    uint32_t best_val = 0;
    bool found = false;

    for (size_t j = i; j < n; ++j) {
      const uint8_t ch = static_cast<uint8_t>(text[j]);
      if (ch == 0) break;
      node_pos ^= ch;
      if (node_pos >= precompiled_trie_.size()) break;
      unit = precompiled_trie_[node_pos];
      if (DartsLabel(unit) != ch) break;
      node_pos ^= DartsOffset(unit);
      if (DartsHasLeaf(unit) && node_pos < precompiled_trie_.size()) {
        best_len = j - i + 1;
        best_val = DartsValue(precompiled_trie_[node_pos]);
        found = true;
      }
    }

    if (found && best_val < precompiled_normalized_.size()) {
      const char *repl = precompiled_normalized_.c_str() + best_val;
      out.append(repl);
      i += best_len;
    } else {
      const size_t clen = Utf8CharLen(text, i);
      out.append(text, i, clen);
      i += clen;
    }
  }
  return out;
}

void UnigramTokenizer::EncodeWord(const std::string &word,
                                  std::vector<int64_t> *out) const {
  const std::string norm = NormalizePrecompiled(word);
  if (norm.empty()) return;

  // Metaspace(replacement='▁', add_prefix_space=true): prepend '▁' and replace
  // any internal ASCII spaces introduced by normalization with '▁'.
  std::string s;
  s.reserve(kMetaspaceLen + norm.size());
  s.append(kMetaspace, kMetaspaceLen);
  for (char c : norm) {
    if (c == ' ') {
      s.append(kMetaspace, kMetaspaceLen);
    } else {
      s.push_back(c);
    }
  }

  const size_t n = s.size();
  constexpr double kNegInf = -std::numeric_limits<double>::infinity();
  constexpr double kUnkPenalty = -10.0;

  std::vector<double> best_score(n + 1, kNegInf);
  std::vector<int32_t> best_prev(n + 1, -1);
  std::vector<int32_t> best_id(n + 1, -1);
  best_score[0] = 0.0;

  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(best_score[i])) continue;

    bool matched = false;
    int32_t node = 0;
    for (size_t j = i; j < n; ++j) {
      auto it = trie_[node].children.find(static_cast<uint8_t>(s[j]));
      if (it == trie_[node].children.end()) break;
      node = it->second;
      if (trie_[node].token_id >= 0) {
        matched = true;
        const size_t end = j + 1;
        const double cand =
            best_score[i] + static_cast<double>(trie_[node].score);
        if (cand > best_score[end]) {
          best_score[end] = cand;
          best_prev[end] = static_cast<int32_t>(i);
          best_id[end] = trie_[node].token_id;
        }
      }
    }

    if (!matched) {
      const size_t clen = Utf8CharLen(s, i);
      const size_t end = i + clen;
      const double cand = best_score[i] + kUnkPenalty;
      if (cand > best_score[end]) {
        best_score[end] = cand;
        best_prev[end] = static_cast<int32_t>(i);
        best_id[end] = static_cast<int32_t>(unk_id_);
      }
    }
  }

  std::vector<int64_t> rev;
  for (int32_t pos = static_cast<int32_t>(n); pos > 0; pos = best_prev[pos]) {
    if (best_prev[pos] < 0) {
      rev.push_back(unk_id_);
      break;
    }
    rev.push_back(best_id[pos]);
  }

  for (auto it = rev.rbegin(); it != rev.rend(); ++it) {
    if (*it == unk_id_ && !out->empty() && out->back() == unk_id_) {
      continue;
    }
    out->push_back(*it);
  }
}

std::vector<int64_t> UnigramTokenizer::Encode(const std::string &text,
                                              bool add_bos,
                                              bool add_eos) const {
  std::vector<int64_t> ids;
  const auto words = SplitUnicodeWhitespace(text);
  ids.reserve(words.size() * 2 + 2);
  if (add_bos) {
    ids.push_back(bos_id_);
  }
  for (const auto &w : words) {
    EncodeWord(w, &ids);
  }
  if (add_eos) {
    ids.push_back(eos_id_);
  }
  return ids;
}

UnigramTokenizer::WordEncoding UnigramTokenizer::EncodeWords(
    const std::vector<std::string> &words, bool add_special_tokens,
    int32_t max_length) const {
  WordEncoding enc;
  enc.input_ids.reserve(words.size() * 2 + 2);
  enc.word_ids.reserve(words.size() * 2 + 2);

  const int32_t content_limit =
      (max_length > 0)
          ? (add_special_tokens ? std::max(0, max_length - 2) : max_length)
          : std::numeric_limits<int32_t>::max();

  if (add_special_tokens && (max_length <= 0 || max_length >= 1)) {
    enc.input_ids.push_back(bos_id_);
    enc.word_ids.push_back(-1);
  }

  std::vector<int64_t> subwords;
  int32_t content_count = 0;
  for (int32_t wi = 0; wi < static_cast<int32_t>(words.size()); ++wi) {
    if (content_count >= content_limit) break;
    subwords.clear();
    EncodeWord(words[wi], &subwords);
    for (int64_t id : subwords) {
      if (content_count >= content_limit) break;
      enc.input_ids.push_back(id);
      enc.word_ids.push_back(wi);
      ++content_count;
    }
  }

  if (add_special_tokens && (max_length <= 0 || max_length >= 2)) {
    enc.input_ids.push_back(eos_id_);
    enc.word_ids.push_back(-1);
  }

  return enc;
}

std::string UnigramTokenizer::Decode(const std::vector<int64_t> &ids) const {
  std::string joined;
  joined.reserve(ids.size() * 4);
  for (int64_t id : ids) {
    if (id < 0 || static_cast<size_t>(id) >= pieces_.size()) continue;
    if (is_special_[id]) continue;
    joined.append(pieces_[id]);
  }

  std::string out;
  out.reserve(joined.size());
  size_t i = 0;
  while (i < joined.size()) {
    if (i + kMetaspaceLen <= joined.size() &&
        joined.compare(i, kMetaspaceLen, kMetaspace, kMetaspaceLen) == 0) {
      out.push_back(' ');
      i += kMetaspaceLen;
    } else {
      out.push_back(joined[i]);
      ++i;
    }
  }
  if (!out.empty() && out[0] == ' ') {
    out.erase(out.begin());
  }
  return out;
}

}  // namespace sherpa_onnx
