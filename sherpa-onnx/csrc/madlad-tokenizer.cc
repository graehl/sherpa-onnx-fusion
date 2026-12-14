// sherpa-onnx/csrc/madlad-tokenizer.cc
//
// Copyright (c)  2026  Language Weaver

#include "sherpa-onnx/csrc/madlad-tokenizer.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

namespace {

constexpr const char *kMetaspace = "\xE2\x96\x81";  // U+2581 '▁'
constexpr size_t kMetaspaceLen = 3;

// Return byte length of the UTF-8 codepoint starting at s[pos], clamped to
// remaining bytes.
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

// Decode UTF-8 codepoint at s[pos] and advance pos.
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

// Matches Rust's `char::is_whitespace()` used by HF `WhitespaceSplit`.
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

std::vector<std::string> SplitUnicodeWhitespace(const std::string &text) {
  std::vector<std::string> out;
  size_t i = 0;
  const size_t n = text.size();
  while (i < n) {
    size_t start = i;
    while (i < n) {
      size_t next = i;
      uint32_t cp = NextUtf8Codepoint(text, &next);
      if (!IsUnicodeWhitespace(cp)) break;
      i = next;
    }
    start = i;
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

}  // namespace

MadladTokenizer::MadladTokenizer(const std::string &tokenizer_json_path) {
  std::ifstream ifs(tokenizer_json_path, std::ios::binary);
  if (!ifs) {
    throw std::runtime_error("MadladTokenizer: failed to open " +
                             tokenizer_json_path);
  }

  nlohmann::json root = nlohmann::json::parse(ifs);
  const auto &model = root.at("model");
  const std::string model_type = model.value("type", "");
  if (model_type != "Unigram") {
    throw std::runtime_error("MadladTokenizer: expected Unigram model, got '" +
                             model_type + "'");
  }

  const auto &vocab = model.at("vocab");
  if (!vocab.is_array() || vocab.empty()) {
    throw std::runtime_error("MadladTokenizer: empty vocab in " +
                             tokenizer_json_path);
  }

  pieces_.reserve(vocab.size());
  is_special_.assign(vocab.size(), 0);
  trie_.clear();
  trie_.emplace_back();  // root = 0

  int32_t id = 0;
  for (const auto &entry : vocab) {
    const std::string piece = entry.at(0).get<std::string>();
    const float score = entry.at(1).get<float>();
    pieces_.push_back(piece);
    if (piece == "</s>") {
      eos_id_ = id;
      is_special_[id] = 1;
    } else if (piece == "<unk>") {
      unk_id_ = id;
      is_special_[id] = 1;
    } else if (piece == "<s>") {
      pad_id_ = id;
      is_special_[id] = 1;
    }
    ++id;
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

  // Insert non-special pieces into the trie.
  for (int32_t i = 0; i < static_cast<int32_t>(pieces_.size()); ++i) {
    if (is_special_[i] || pieces_[i].empty()) {
      continue;
    }
    const float score = vocab[i].at(1).get<float>();
    InsertPiece(pieces_[i], i, score);
  }
}

void MadladTokenizer::InsertPiece(const std::string &piece, int32_t id,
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

void MadladTokenizer::EncodeWord(const std::string &word,
                                 std::vector<int64_t> *out) const {
  // Prepend U+2581 '▁' (Metaspace prepend_scheme=always after WhitespaceSplit).
  std::string s;
  s.reserve(kMetaspaceLen + word.size());
  s.append(kMetaspace, kMetaspaceLen);
  s.append(word);

  const size_t n = s.size();
  constexpr double kNegInf = -std::numeric_limits<double>::infinity();
  // Match SentencePiece / HF tokenizers unknown-character penalty.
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
      // Defensive fallback if lattice disconnected.
      rev.push_back(unk_id_);
      break;
    }
    rev.push_back(best_id[pos]);
  }

  // Collapse consecutive <unk> tokens as SentencePiece / HF Unigram does.
  for (auto it = rev.rbegin(); it != rev.rend(); ++it) {
    if (*it == unk_id_ && !out->empty() && out->back() == unk_id_) {
      continue;
    }
    out->push_back(*it);
  }
}

std::vector<int64_t> MadladTokenizer::Encode(const std::string &text,
                                             bool add_eos) const {
  std::vector<int64_t> ids;
  const auto words = SplitUnicodeWhitespace(text);
  ids.reserve(words.size() * 2 + 1);
  for (const auto &w : words) {
    EncodeWord(w, &ids);
  }
  if (add_eos) {
    ids.push_back(eos_id_);
  }
  return ids;
}

std::string MadladTokenizer::Decode(const std::vector<int64_t> &ids) const {
  std::string joined;
  joined.reserve(ids.size() * 4);
  for (int64_t id : ids) {
    if (id < 0 || static_cast<size_t>(id) >= pieces_.size()) continue;
    if (is_special_[id]) continue;
    joined.append(pieces_[id]);
  }

  // Metaspace decode: replace every '▁' with ' ', then strip a single leading
  // space (prepend_scheme=always).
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
