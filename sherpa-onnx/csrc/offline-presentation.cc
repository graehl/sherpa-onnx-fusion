// sherpa-onnx/csrc/offline-presentation.cc
//
// Copyright (c)  2026  Language Weaver

#include "sherpa-onnx/csrc/offline-presentation.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "fst/extensions/far/far.h"
#include "kaldifst/csrc/kaldi-fst-io.h"
#include "kaldifst/csrc/text-normalizer.h"
#include "nlohmann/json.hpp"
#include "onnxruntime_cxx_api.h"  // NOLINT
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/homophone-replacer.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/offline-diacritization.h"
#include "sherpa-onnx/csrc/offline-punctuation.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/session.h"
#include "sherpa-onnx/csrc/text-utils.h"
#include "sherpa-onnx/csrc/unigram-tokenizer.h"
#include "utf8proc.h"  // NOLINT

namespace sherpa_onnx {

namespace {

// ---------------------------------------------------------------------------
// Path helpers
// ---------------------------------------------------------------------------

std::string DirName(const std::string &path) {
  const size_t pos = path.find_last_of("/\\");
  if (pos == std::string::npos) return ".";
  if (pos == 0) return "/";
  return path.substr(0, pos);
}

bool IsAbsolutePath(const std::string &path) {
  if (path.empty()) return false;
  if (path[0] == '/') return true;
  if (path.size() >= 2 && path[1] == ':') return true;
  return false;
}

std::string ResolveRelativePath(const std::string &base_dir,
                                const std::string &path) {
  if (path.empty() || IsAbsolutePath(path)) return path;
  if (base_dir.empty() || base_dir == ".") return path;
  if (base_dir.back() == '/' || base_dir.back() == '\\') {
    return base_dir + path;
  }
  return base_dir + "/" + path;
}

// ---------------------------------------------------------------------------
// Unicode helpers (via utf8proc)
// ---------------------------------------------------------------------------

std::vector<int32_t> Utf8ToCodepoints(const std::string &s) {
  std::vector<int32_t> cps;
  cps.reserve(s.size());
  const auto *p = reinterpret_cast<const utf8proc_uint8_t *>(s.data());
  const utf8proc_ssize_t n = static_cast<utf8proc_ssize_t>(s.size());
  utf8proc_ssize_t i = 0;
  while (i < n) {
    utf8proc_int32_t cp = 0;
    utf8proc_ssize_t len = utf8proc_iterate(p + i, n - i, &cp);
    if (len <= 0 || cp < 0) {
      cps.push_back(static_cast<unsigned char>(s[i]));
      i += 1;
    } else {
      cps.push_back(cp);
      i += len;
    }
  }
  return cps;
}

void AppendCodepoint(int32_t cp, std::string *out) {
  utf8proc_uint8_t buf[4];
  utf8proc_ssize_t len = utf8proc_encode_char(cp, buf);
  if (len > 0) {
    out->append(reinterpret_cast<const char *>(buf), static_cast<size_t>(len));
  }
}

std::string CodepointsToUtf8(const std::vector<int32_t> &cps) {
  std::string out;
  out.reserve(cps.size() * 2);
  for (int32_t cp : cps) {
    AppendCodepoint(cp, &out);
  }
  return out;
}

bool IsUnicodeSpace(int32_t cp) {
  if (cp <= 0x20) {
    return (cp >= 0x09 && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x1F) ||
           cp == 0x20;
  }
  if (cp == 0x85) return true;
  const auto cat = utf8proc_category(cp);
  return cat == UTF8PROC_CATEGORY_ZS || cat == UTF8PROC_CATEGORY_ZL ||
         cat == UTF8PROC_CATEGORY_ZP;
}

bool IsUnicodePunct(int32_t cp) {
  const auto cat = utf8proc_category(cp);
  return cat == UTF8PROC_CATEGORY_PC || cat == UTF8PROC_CATEGORY_PD ||
         cat == UTF8PROC_CATEGORY_PS || cat == UTF8PROC_CATEGORY_PE ||
         cat == UTF8PROC_CATEGORY_PI || cat == UTF8PROC_CATEGORY_PF ||
         cat == UTF8PROC_CATEGORY_PO;
}

bool IsUnicodeLetter(int32_t cp) {
  const auto cat = utf8proc_category(cp);
  return cat == UTF8PROC_CATEGORY_LU || cat == UTF8PROC_CATEGORY_LL ||
         cat == UTF8PROC_CATEGORY_LT || cat == UTF8PROC_CATEGORY_LM ||
         cat == UTF8PROC_CATEGORY_LO;
}

bool IsNoSpaceScriptChar(int32_t cp) {
  // CJK Unified Ideographs + Extensions + Compatibility, Hiragana, Katakana,
  // Thai, Lao, Tibetan, Myanmar, Khmer.
  return (cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x31F0 && cp <= 0x31FF) ||
         (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x4E00 && cp <= 0x9FFF) ||
         (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x20000 && cp <= 0x2FA1F) ||
         (cp >= 0x0E00 && cp <= 0x0EFF) || (cp >= 0x0F00 && cp <= 0x0FFF) ||
         (cp >= 0x1000 && cp <= 0x109F) || (cp >= 0x1780 && cp <= 0x17FF);
}

void SplitTextUnits(const std::string &text, const std::string &unit_mode,
                    std::vector<std::string> *units,
                    std::vector<std::string> *gaps) {
  units->clear();
  gaps->clear();
  if (unit_mode == "whitespace") {
    *units = UnigramTokenizer::SplitUnicodeWhitespace(text);
    gaps->assign(units->size(), " ");
    if (!gaps->empty()) (*gaps)[0].clear();
    return;
  }

  const bool split_all = (unit_mode == "char");
  const auto cps = Utf8ToCodepoints(text);
  bool saw_space = false;
  std::string cur;
  auto flush_cur = [&]() {
    if (!cur.empty()) {
      gaps->push_back(units->empty() ? "" : (saw_space ? " " : ""));
      units->push_back(std::move(cur));
      cur.clear();
      saw_space = false;
    }
  };
  for (int32_t cp : cps) {
    if (IsUnicodeSpace(cp)) {
      flush_cur();
      saw_space = true;
    } else if (split_all || IsNoSpaceScriptChar(cp)) {
      flush_cur();
      std::string one;
      AppendCodepoint(cp, &one);
      gaps->push_back(units->empty() ? "" : (saw_space ? " " : ""));
      units->push_back(std::move(one));
      saw_space = false;
    } else {
      AppendCodepoint(cp, &cur);
    }
  }
  flush_cur();
}

std::string CollapseWhitespace(const std::string &s) {
  const auto cps = Utf8ToCodepoints(s);
  std::string out;
  out.reserve(s.size());
  bool in_space = true;
  bool emitted_any = false;
  for (int32_t cp : cps) {
    if (IsUnicodeSpace(cp)) {
      in_space = true;
    } else {
      if (in_space && emitted_any) {
        out.push_back(' ');
      }
      AppendCodepoint(cp, &out);
      in_space = false;
      emitted_any = true;
    }
  }
  return out;
}

std::string ToLowerUtf8(const std::string &s) {
  const auto cps = Utf8ToCodepoints(s);
  std::string out;
  out.reserve(s.size());
  for (int32_t cp : cps) {
    AppendCodepoint(utf8proc_tolower(cp), &out);
  }
  return out;
}

std::string ToUpperUtf8(const std::string &s) {
  const auto cps = Utf8ToCodepoints(s);
  std::string out;
  out.reserve(s.size());
  for (int32_t cp : cps) {
    AppendCodepoint(utf8proc_toupper(cp), &out);
  }
  return out;
}

std::string CapitalizeFirstUtf8(const std::string &s, bool lowercase_rest) {
  const auto cps = Utf8ToCodepoints(s);
  if (cps.empty()) return s;
  std::string out;
  out.reserve(s.size());
  if (lowercase_rest) {
    AppendCodepoint(utf8proc_toupper(cps[0]), &out);
    for (size_t i = 1; i < cps.size(); ++i) {
      AppendCodepoint(utf8proc_tolower(cps[i]), &out);
    }
  } else {
    if (utf8proc_category(cps[0]) == UTF8PROC_CATEGORY_LL) {
      AppendCodepoint(utf8proc_toupper(cps[0]), &out);
    } else {
      AppendCodepoint(cps[0], &out);
    }
    for (size_t i = 1; i < cps.size(); ++i) {
      AppendCodepoint(cps[i], &out);
    }
  }
  return out;
}

std::string StripFormatChars(const std::string &s) {
  const auto cps = Utf8ToCodepoints(s);
  std::string out;
  out.reserve(s.size());
  for (int32_t cp : cps) {
    if (utf8proc_category(cp) != UTF8PROC_CATEGORY_CF) {
      AppendCodepoint(cp, &out);
    }
  }
  return out.empty() ? s : out;
}

// ---------------------------------------------------------------------------
// Character set (supports literal chars and `a-b` codepoint ranges)
// ---------------------------------------------------------------------------

struct CharSet {
  std::vector<std::pair<int32_t, int32_t>> ranges;

  bool Empty() const { return ranges.empty(); }

  bool Contains(int32_t cp) const {
    for (const auto &r : ranges) {
      if (cp >= r.first && cp <= r.second) return true;
    }
    return false;
  }

  static CharSet Parse(const std::string &spec) {
    CharSet cs;
    const auto cps = Utf8ToCodepoints(spec);
    for (size_t i = 0; i < cps.size(); ++i) {
      if (i + 2 < cps.size() && cps[i + 1] == '-') {
        cs.ranges.emplace_back(cps[i], cps[i + 2]);
        i += 2;
      } else {
        cs.ranges.emplace_back(cps[i], cps[i]);
      }
    }
    return cs;
  }
};

// ---------------------------------------------------------------------------
// Boundary anchors
// ---------------------------------------------------------------------------

enum class BoundaryKind {
  kNone,
  kSpace,
  kSpaceStart,
  kSpaceEnd,
  kWord,
  kWordStart,
  kWordEnd,
};

BoundaryKind ParseBoundary(const std::string &s) {
  if (s.empty() || s == "none") return BoundaryKind::kNone;
  if (s == "space") return BoundaryKind::kSpace;
  if (s == "space_start") return BoundaryKind::kSpaceStart;
  if (s == "space_end") return BoundaryKind::kSpaceEnd;
  if (s == "word") return BoundaryKind::kWord;
  if (s == "word_start") return BoundaryKind::kWordStart;
  if (s == "word_end") return BoundaryKind::kWordEnd;
  throw std::runtime_error("OfflinePresentation: unknown boundary '" + s + "'");
}

bool CheckBoundary(const std::vector<int32_t> &cps, size_t pos, size_t len,
                   BoundaryKind b) {
  switch (b) {
    case BoundaryKind::kNone:
      return true;
    case BoundaryKind::kSpaceStart:
      return pos == 0 || IsUnicodeSpace(cps[pos - 1]);
    case BoundaryKind::kSpaceEnd:
      return pos + len == cps.size() || IsUnicodeSpace(cps[pos + len]);
    case BoundaryKind::kSpace:
      return (pos == 0 || IsUnicodeSpace(cps[pos - 1])) &&
             (pos + len == cps.size() || IsUnicodeSpace(cps[pos + len]));
    case BoundaryKind::kWordStart:
      return pos == 0 || IsUnicodeSpace(cps[pos - 1]) ||
             IsUnicodePunct(cps[pos - 1]);
    case BoundaryKind::kWordEnd:
      return pos + len == cps.size() || IsUnicodeSpace(cps[pos + len]) ||
             IsUnicodePunct(cps[pos + len]);
    case BoundaryKind::kWord:
      return (pos == 0 || IsUnicodeSpace(cps[pos - 1]) ||
              IsUnicodePunct(cps[pos - 1])) &&
             (pos + len == cps.size() || IsUnicodeSpace(cps[pos + len]) ||
              IsUnicodePunct(cps[pos + len]));
  }
  return true;
}

// ---------------------------------------------------------------------------
// Pipeline execution state & rules
// ---------------------------------------------------------------------------

struct PipelineState {
  std::string text;
  const std::vector<std::string> *asr_tokens = nullptr;
  bool has_initial_style = false;
  TranscriptStyle initial_style;
  bool stopped = false;

  void EnsureInitialStyle() {
    if (!has_initial_style) {
      initial_style = ClassifyTranscriptStyle(text);
      has_initial_style = true;
    }
  }
};

struct ReplacePair {
  std::vector<int32_t> from;
  std::vector<int32_t> to;
};

struct ReplaceTableRule {
  std::vector<ReplacePair> pairs;
  std::unordered_map<int32_t, std::vector<size_t>> by_first;
  BoundaryKind boundary = BoundaryKind::kNone;
  CharSet not_preceded_by;
  CharSet not_followed_by;
  bool repeat = false;

  void BuildIndex(bool longest_first) {
    if (longest_first) {
      std::stable_sort(pairs.begin(), pairs.end(),
                       [](const ReplacePair &a, const ReplacePair &b) {
                         return a.from.size() > b.from.size();
                       });
    }
    by_first.clear();
    for (size_t idx = 0; idx < pairs.size(); ++idx) {
      if (!pairs[idx].from.empty()) {
        by_first[pairs[idx].from[0]].push_back(idx);
      }
    }
  }

  std::string Apply(const std::string &text) const {
    if (pairs.empty() || text.empty()) return text;
    std::vector<int32_t> cps = Utf8ToCodepoints(text);
    const int max_passes = repeat ? 64 : 1;
    for (int pass = 0; pass < max_passes; ++pass) {
      bool changed = false;
      std::vector<int32_t> out;
      out.reserve(cps.size());
      const size_t n = cps.size();
      size_t i = 0;
      while (i < n) {
        bool matched = false;
        auto it = by_first.find(cps[i]);
        if (it != by_first.end()) {
          for (size_t idx : it->second) {
            const auto &p = pairs[idx];
            const size_t m = p.from.size();
            if (i + m > n) continue;
            if (!std::equal(p.from.begin(), p.from.end(), cps.begin() + i)) {
              continue;
            }
            if (!CheckBoundary(cps, i, m, boundary)) continue;
            if (!not_preceded_by.Empty() && i > 0 &&
                not_preceded_by.Contains(cps[i - 1])) {
              continue;
            }
            if (!not_followed_by.Empty() && i + m < n &&
                not_followed_by.Contains(cps[i + m])) {
              continue;
            }
            out.insert(out.end(), p.to.begin(), p.to.end());
            i += m;
            matched = true;
            changed = true;
            break;
          }
        }
        if (!matched) {
          out.push_back(cps[i]);
          ++i;
        }
      }
      cps = std::move(out);
      if (!changed) break;
    }
    return CodepointsToUtf8(cps);
  }
};

// Matches maximal runs of codepoints in [script_lo, script_hi], bridging any
// codepoint in `bridge` when immediately followed by a script codepoint.
template <typename Callback>
std::string TransformScriptWords(const std::string &text, int32_t script_lo,
                                 int32_t script_hi, const CharSet &bridge,
                                 Callback &&fn) {
  const auto cps = Utf8ToCodepoints(text);
  const size_t n = cps.size();
  auto in_script = [&](int32_t cp) {
    return cp >= script_lo && cp <= script_hi;
  };

  std::vector<int32_t> out;
  out.reserve(n);
  size_t i = 0;
  while (i < n) {
    if (!in_script(cps[i])) {
      out.push_back(cps[i]);
      ++i;
      continue;
    }
    size_t j = i + 1;
    while (j < n) {
      if (in_script(cps[j])) {
        ++j;
      } else if (!bridge.Empty() && bridge.Contains(cps[j]) && j + 1 < n &&
                 in_script(cps[j + 1])) {
        ++j;
      } else {
        break;
      }
    }
    std::vector<int32_t> word(cps.begin() + i, cps.begin() + j);
    std::vector<int32_t> replaced = fn(word);
    out.insert(out.end(), replaced.begin(), replaced.end());
    i = j;
  }
  return CodepointsToUtf8(out);
}

struct WordLexiconRule {
  int32_t script_lo = 0;
  int32_t script_hi = 0;
  CharSet ignore_chars;
  int32_t prefix_replace_len = 0;
  std::unordered_map<std::string, std::vector<int32_t>> exact;
  std::vector<std::pair<std::vector<int32_t>, std::vector<int32_t>>> prefixes;

  std::string Apply(const std::string &text) const {
    if (text.empty()) return text;
    return TransformScriptWords(
        text, script_lo, script_hi, ignore_chars,
        [this](const std::vector<int32_t> &word) -> std::vector<int32_t> {
          std::vector<int32_t> bare;
          bare.reserve(word.size());
          for (int32_t cp : word) {
            if (!ignore_chars.Contains(cp)) bare.push_back(cp);
          }
          const std::string bare_utf8 = CodepointsToUtf8(bare);
          auto it = exact.find(bare_utf8);
          if (it != exact.end()) {
            return it->second;
          }
          for (const auto &kv : prefixes) {
            const auto &pref = kv.first;
            if (bare.size() >= pref.size() &&
                std::equal(pref.begin(), pref.end(), bare.begin())) {
              const size_t drop =
                  prefix_replace_len > 0
                      ? std::min(static_cast<size_t>(prefix_replace_len),
                                 word.size())
                      : std::min(pref.size(), word.size());
              std::vector<int32_t> res = kv.second;
              res.insert(res.end(), word.begin() + drop, word.end());
              return res;
            }
          }
          return word;
        });
  }
};

struct JunctionJoinerRule {
  int32_t script_lo = 0;
  int32_t script_hi = 0;
  int32_t trigger = 0;
  int32_t joiner = 0;
  CharSet following;
  CharSet exclude_preceding;
  int32_t prefix_min_tail = 3;
  std::unordered_map<std::string, std::vector<bool>> exceptions;

  void AddExceptionWritten(const std::string &written) {
    const auto cps = Utf8ToCodepoints(written);
    std::vector<int32_t> bare;
    bare.reserve(cps.size());
    std::vector<bool> flags;
    for (size_t i = 0; i < cps.size(); ++i) {
      if (cps[i] == joiner) continue;
      bare.push_back(cps[i]);
      if (cps[i] == trigger) {
        size_t next = i + 1;
        bool has_joiner = false;
        if (next < cps.size() && cps[next] == joiner) {
          has_joiner = true;
          ++next;
        }
        if (next < cps.size() && following.Contains(cps[next])) {
          flags.push_back(has_joiner);
        }
      }
    }
    exceptions[CodepointsToUtf8(bare)] = std::move(flags);
  }

  std::vector<bool> PredictFlags(const std::vector<int32_t> &bare,
                                 const std::vector<size_t> &starts) const {
    const std::string bare_utf8 = CodepointsToUtf8(bare);
    auto it = exceptions.find(bare_utf8);
    if (it != exceptions.end()) {
      return it->second;
    }

    std::vector<bool> rule_flags;
    rule_flags.reserve(starts.size());
    for (size_t s : starts) {
      bool join = (s == 0) || !exclude_preceding.Contains(bare[s - 1]);
      rule_flags.push_back(join);
    }
    if (rule_flags.empty()) return rule_flags;

    for (size_t end = bare.size() - 1; end >= 2; --end) {
      const std::string pref_utf8 = CodepointsToUtf8(
          std::vector<int32_t>(bare.begin(), bare.begin() + end));
      auto pit = exceptions.find(pref_utf8);
      if (pit == exceptions.end()) continue;
      const auto &pflags = pit->second;
      std::vector<size_t> covered;
      for (size_t s : starts) {
        if (s + 2 <= end) covered.push_back(s);
      }
      if (covered.size() == pflags.size() && !covered.empty() &&
          static_cast<int32_t>(end - covered.back()) >= prefix_min_tail) {
        std::vector<bool> out = pflags;
        out.insert(out.end(), rule_flags.begin() + pflags.size(),
                   rule_flags.end());
        return out;
      }
    }
    return rule_flags;
  }

  std::string Apply(const std::string &text) const {
    if (text.empty()) return text;
    CharSet bridge;
    bridge.ranges.emplace_back(joiner, joiner);
    return TransformScriptWords(
        text, script_lo, script_hi, bridge,
        [this](const std::vector<int32_t> &word) -> std::vector<int32_t> {
          std::vector<int32_t> bare;
          bare.reserve(word.size());
          for (int32_t cp : word) {
            if (cp != joiner) bare.push_back(cp);
          }
          std::vector<size_t> starts;
          for (size_t i = 0; i + 1 < bare.size(); ++i) {
            if (bare[i] == trigger && following.Contains(bare[i + 1])) {
              starts.push_back(i);
            }
          }
          if (starts.empty()) return bare;
          const auto flags = PredictFlags(bare, starts);
          std::vector<int32_t> out;
          out.reserve(bare.size() + starts.size());
          size_t jidx = 0;
          for (size_t i = 0; i < bare.size(); ++i) {
            out.push_back(bare[i]);
            if (jidx < starts.size() && starts[jidx] == i) {
              if (jidx < flags.size() && flags[jidx]) {
                out.push_back(joiner);
              }
              ++jidx;
            }
          }
          return out;
        });
  }
};

struct RuleOp {
  enum class Kind {
    kNfc,
    kCollapseWhitespace,
    kCaptureStyle,
    kLowercaseIfAllCaps,
    kLowercase,
    kUppercase,
    kCapitalizeFirst,
    kCapitalizeSentences,
    kReplaceTable,
    kWordLexicon,
    kJunctionJoiner,
  };

  Kind kind = Kind::kNfc;
  CharSet sentence_terminators;
  ReplaceTableRule replace_table;
  WordLexiconRule word_lexicon;
  JunctionJoinerRule junction_joiner;

  void Apply(PipelineState *st) const {
    switch (kind) {
      case Kind::kNfc:
        st->text = NormalizeNfc(st->text);
        break;
      case Kind::kCollapseWhitespace:
        st->text = CollapseWhitespace(st->text);
        break;
      case Kind::kCaptureStyle:
        st->initial_style = ClassifyTranscriptStyle(st->text);
        st->has_initial_style = true;
        break;
      case Kind::kLowercaseIfAllCaps:
        st->EnsureInitialStyle();
        if (st->initial_style.letter_case == TranscriptCase::kUpper) {
          st->text = ToLowerUtf8(st->text);
        }
        break;
      case Kind::kLowercase:
        st->text = ToLowerUtf8(st->text);
        break;
      case Kind::kUppercase:
        st->text = ToUpperUtf8(st->text);
        break;
      case Kind::kCapitalizeFirst:
        st->text = CapitalizeFirstUtf8(st->text, /*lowercase_rest=*/false);
        break;
      case Kind::kCapitalizeSentences: {
        const auto cps = Utf8ToCodepoints(st->text);
        std::string out;
        out.reserve(st->text.size());
        bool at_sentence_start = true;
        for (int32_t cp : cps) {
          if (at_sentence_start && IsUnicodeLetter(cp)) {
            if (utf8proc_category(cp) == UTF8PROC_CATEGORY_LL) {
              AppendCodepoint(utf8proc_toupper(cp), &out);
            } else {
              AppendCodepoint(cp, &out);
            }
            at_sentence_start = false;
          } else {
            AppendCodepoint(cp, &out);
            if (sentence_terminators.Contains(cp)) {
              at_sentence_start = true;
            }
          }
        }
        st->text = std::move(out);
        break;
      }
      case Kind::kReplaceTable:
        st->text = replace_table.Apply(st->text);
        break;
      case Kind::kWordLexicon:
        st->text = word_lexicon.Apply(st->text);
        break;
      case Kind::kJunctionJoiner:
        st->text = junction_joiner.Apply(st->text);
        break;
    }
  }
};

// ---------------------------------------------------------------------------
// ONNX Token Classifier Tagger
// ---------------------------------------------------------------------------

class OnnxPresentationTagger {
 public:
  struct TokenAction {
    std::string prefix;
    std::string case_op;  // "", "keep", "lower", "capitalized"/"cap", "upper"
    std::string suffix;
    bool sentence_end = false;
  };

  struct HeadSpec {
    std::string output_name;  // optional; empty => positional index
    int32_t output_index = -1;
    bool use_last_subword = false;
    std::vector<TokenAction> actions;
  };

  OnnxPresentationTagger(const nlohmann::json &cfg, const std::string &base_dir,
                         int32_t num_threads, const std::string &provider)
      : env_(ORT_LOGGING_LEVEL_ERROR, "sherpa-onnx-presentation"),
        sess_opts_(GetSessionOptions(num_threads, provider)) {
    piece_words_ = cfg.value("piece_words", 0);
    max_subwords_ = cfg.value("max_subwords", 512);
    init_subwords_ = cfg.value("init_subwords", 0);
    strip_format_chars_ = cfg.value("strip_format_chars", true);
    lowercase_input_ = cfg.value("lowercase_input", true);
    const bool default_last =
        (cfg.value("subword_position", "first") == "last");
    input_mode_ = cfg.value("input", "text");
    unit_mode_ = cfg.value("unit", "whitespace");
    if (unit_mode_ != "whitespace" && unit_mode_ != "char" &&
        unit_mode_ != "cjk_char" && unit_mode_ != "subword") {
      throw std::runtime_error("OfflinePresentation: unknown tagger unit '" +
                               unit_mode_ + "'");
    }
    if (cfg.contains("join_with") && cfg["join_with"].is_string()) {
      has_join_with_ = true;
      join_with_ = cfg["join_with"].get<std::string>();
    }
    fallback_capitalize_first_ = cfg.value("fallback_capitalize_first", true);

    if (cfg.contains("heads") && cfg["heads"].is_array()) {
      int32_t idx = 0;
      for (const auto &hj : cfg["heads"]) {
        HeadSpec h;
        h.output_name = hj.value("output", hj.value("name", ""));
        h.output_index = hj.value("index", idx);
        h.use_last_subword =
            hj.contains("subword_position")
                ? (hj["subword_position"].get<std::string>() == "last")
                : default_last;
        for (const auto &aj : hj.at("actions")) {
          TokenAction a;
          if (aj.is_object()) {
            a.prefix = aj.value("prefix", "");
            a.case_op = aj.value("case", "");
            a.suffix = aj.value("suffix", "");
            a.sentence_end = aj.value("sentence_end", false);
          } else if (aj.is_string()) {
            a.suffix = aj.get<std::string>();
          }
          h.actions.push_back(std::move(a));
        }
        heads_.push_back(std::move(h));
        ++idx;
      }
    } else {
      // Shorthand: two heads (case_labels on output 0, mark_labels +
      // mark_glyphs on output 1).
      std::vector<std::string> case_labels = {"lower", "capitalized", "upper"};
      if (cfg.contains("case_labels") && cfg["case_labels"].is_array()) {
        case_labels = cfg["case_labels"].get<std::vector<std::string>>();
      }
      std::vector<std::string> mark_labels = {"", ",", ".", "?", "!", ":"};
      if (cfg.contains("mark_labels") && cfg["mark_labels"].is_array()) {
        mark_labels = cfg["mark_labels"].get<std::vector<std::string>>();
      }
      std::unordered_map<std::string, std::string> mark_glyphs;
      if (cfg.contains("mark_glyphs") && cfg["mark_glyphs"].is_object()) {
        for (const auto &kv : cfg["mark_glyphs"].items()) {
          mark_glyphs[kv.key()] = kv.value().get<std::string>();
        }
      }

      HeadSpec case_head;
      case_head.output_index = 0;
      case_head.use_last_subword = default_last;
      for (const auto &c : case_labels) {
        case_head.actions.push_back(TokenAction{"", c, ""});
      }
      heads_.push_back(std::move(case_head));

      HeadSpec mark_head;
      mark_head.output_index = 1;
      mark_head.use_last_subword = default_last;
      for (const auto &m : mark_labels) {
        auto git = mark_glyphs.find(m);
        const bool is_end = (m == "." || m == "?" || m == "!");
        mark_head.actions.push_back(TokenAction{
            "", "", git != mark_glyphs.end() ? git->second : m, is_end});
      }
      heads_.push_back(std::move(mark_head));
    }

    // Resolve model path.
    std::string model_path;
    if (cfg.contains("model") && cfg["model"].is_string() &&
        !cfg["model"].get<std::string>().empty()) {
      model_path =
          ResolveRelativePath(base_dir, cfg["model"].get<std::string>());
    } else if (cfg.contains("onnx") && cfg["onnx"].is_string() &&
               !cfg["onnx"].get<std::string>().empty()) {
      model_path =
          ResolveRelativePath(base_dir, cfg["onnx"].get<std::string>());
    } else {
      const std::string int8_cand =
          ResolveRelativePath(base_dir, "tagger.int8.onnx");
      const std::string fp32_cand =
          ResolveRelativePath(base_dir, "tagger.onnx");
      if (FileExists(int8_cand)) {
        model_path = int8_cand;
      } else if (FileExists(fp32_cand)) {
        model_path = fp32_cand;
      }
    }

    if (!model_path.empty() && !FileExists(model_path)) {
      throw std::runtime_error("OfflinePresentation: tagger model not found: " +
                               model_path);
    }

    // Resolve tokenizer.json path. Loaded even when no ONNX model is present
    // so --tokenize / TokenizeForTagger works during training data preparation.
    std::string tok_path;
    const bool explicit_tok =
        cfg.contains("tokenizer") && cfg["tokenizer"].is_string() &&
        !cfg["tokenizer"].get<std::string>().empty();
    if (explicit_tok) {
      tok_path =
          ResolveRelativePath(base_dir, cfg["tokenizer"].get<std::string>());
      if (FileExists(tok_path + "/tokenizer.json")) {
        tok_path += "/tokenizer.json";
      }
    } else {
      tok_path = ResolveRelativePath(base_dir, "tokenizer/tokenizer.json");
    }

    if (FileExists(tok_path)) {
      tokenizer_ = std::make_unique<UnigramTokenizer>(tok_path);
    } else if (explicit_tok || !model_path.empty()) {
      throw std::runtime_error(
          "OfflinePresentation: tokenizer.json not found: " + tok_path);
    }

    // Optional pieces.json vocab remap.
    if (tokenizer_) {
      std::string pieces_path;
      if (cfg.contains("pieces") && cfg["pieces"].is_string() &&
          !cfg["pieces"].get<std::string>().empty()) {
        pieces_path =
            ResolveRelativePath(base_dir, cfg["pieces"].get<std::string>());
      } else {
        const std::string pieces_dir =
            model_path.empty() ? base_dir : DirName(model_path);
        const std::string cand =
            ResolveRelativePath(pieces_dir, "pieces.json");
        if (FileExists(cand)) pieces_path = cand;
      }
      if (!pieces_path.empty()) {
        std::ifstream pifs(pieces_path, std::ios::binary);
        if (!pifs) {
          throw std::runtime_error("OfflinePresentation: failed to open " +
                                   pieces_path);
        }
        const auto kept =
            nlohmann::json::parse(pifs).get<std::vector<int64_t>>();
        int64_t unk_mapped = 0;
        bool found_unk = false;
        for (size_t i = 0; i < kept.size(); ++i) {
          if (kept[i] == tokenizer_->UnkId()) {
            unk_mapped = static_cast<int64_t>(i);
            found_unk = true;
            break;
          }
        }
        if (!found_unk) {
          throw std::runtime_error(
              "OfflinePresentation: unk_id not found in pieces.json: " +
              pieces_path);
        }
        remap_.assign(static_cast<size_t>(tokenizer_->VocabSize()), unk_mapped);
        for (size_t i = 0; i < kept.size(); ++i) {
          if (kept[i] >= 0 && kept[i] < tokenizer_->VocabSize()) {
            remap_[static_cast<size_t>(kept[i])] = static_cast<int64_t>(i);
          }
        }
      }
    }

    if (model_path.empty()) {
      // Optional tagger model absent -> fallback_capitalize_first_ will be
      // used for Present(), while TokenizeForTagger() still works.
      return;
    }

    sess_ = std::make_unique<Ort::Session>(
        env_, SHERPA_ONNX_TO_ORT_PATH(model_path), sess_opts_);
    GetInputNames(sess_.get(), &input_names_, &input_names_ptr_);
    GetOutputNames(sess_.get(), &output_names_, &output_names_ptr_);

    // Resolve named head outputs against ONNX output names.
    for (auto &h : heads_) {
      if (!h.output_name.empty()) {
        int32_t found = -1;
        for (size_t i = 0; i < output_names_.size(); ++i) {
          if (output_names_[i] == h.output_name) {
            found = static_cast<int32_t>(i);
            break;
          }
        }
        if (found < 0) {
          throw std::runtime_error(
              "OfflinePresentation: tagger output name not found: " +
              h.output_name);
        }
        h.output_index = found;
      }
      if (h.output_index < 0 ||
          static_cast<size_t>(h.output_index) >= output_names_.size()) {
        throw std::runtime_error(
            "OfflinePresentation: tagger head output index out of range");
      }
    }
  }

  void BuildUnits(const std::string &text,
                  const std::vector<std::string> *asr_tokens,
                  std::vector<std::string> *words,
                  std::vector<std::string> *gaps,
                  std::vector<int64_t> *pretok_ids) const {
    words->clear();
    gaps->clear();
    pretok_ids->clear();

    if (unit_mode_ == "subword") {
      if (!tokenizer_) {
        throw std::runtime_error(
            "OfflinePresentation: unit='subword' requires a tokenizer.json");
      }
      std::vector<std::string> base_words;
      if (input_mode_ == "asr_tokens" && asr_tokens != nullptr &&
          !asr_tokens->empty()) {
        base_words = *asr_tokens;
      } else {
        const std::string base = lowercase_input_ ? ToLowerUtf8(text) : text;
        base_words = UnigramTokenizer::SplitUnicodeWhitespace(base);
      }
      if (base_words.empty()) return;
      std::vector<std::string> plain_base;
      plain_base.reserve(base_words.size());
      for (const auto &w : base_words) {
        plain_base.push_back(strip_format_chars_ ? StripFormatChars(w) : w);
      }
      auto enc = tokenizer_->EncodeWords(plain_base,
                                         /*add_special_tokens=*/false, 0);
      if (enc.input_ids.empty()) return;
      words->reserve(enc.input_ids.size());
      gaps->reserve(enc.input_ids.size());
      *pretok_ids = std::move(enc.input_ids);
      for (size_t i = 0; i < pretok_ids->size(); ++i) {
        words->push_back(tokenizer_->Decode({(*pretok_ids)[i]}));
        if (i == 0) {
          gaps->emplace_back("");
        } else if (has_join_with_) {
          gaps->push_back(join_with_);
        } else {
          gaps->emplace_back(enc.word_ids[i] != enc.word_ids[i - 1] ? " " : "");
        }
      }
    } else if (input_mode_ == "asr_tokens" && asr_tokens != nullptr &&
               !asr_tokens->empty()) {
      *words = *asr_tokens;
      gaps->assign(words->size(), has_join_with_ ? join_with_ : " ");
      if (!gaps->empty()) (*gaps)[0].clear();
    } else {
      const std::string base = lowercase_input_ ? ToLowerUtf8(text) : text;
      SplitTextUnits(base, unit_mode_, words, gaps);
      if (has_join_with_) {
        for (size_t i = 1; i < gaps->size(); ++i) (*gaps)[i] = join_with_;
      }
    }
  }

  void Tokenize(const std::string &text,
                const std::vector<std::string> *asr_tokens,
                PresentationTaggerInput *out) const {
    out->text = text;
    std::vector<int64_t> pretok_ids;
    BuildUnits(text, asr_tokens, &out->units, &out->gaps, &pretok_ids);
    out->input_ids.clear();
    out->word_ids.clear();
    if (!tokenizer_ || out->units.empty()) return;

    UnigramTokenizer::WordEncoding enc;
    if (!pretok_ids.empty()) {
      enc.input_ids.reserve(pretok_ids.size() + 2);
      enc.word_ids.reserve(pretok_ids.size() + 2);
      enc.input_ids.push_back(tokenizer_->BosId());
      enc.word_ids.push_back(-1);
      for (size_t i = 0; i < pretok_ids.size(); ++i) {
        enc.input_ids.push_back(pretok_ids[i]);
        enc.word_ids.push_back(static_cast<int32_t>(i));
      }
      enc.input_ids.push_back(tokenizer_->EosId());
      enc.word_ids.push_back(-1);
    } else {
      std::vector<std::string> plain;
      plain.reserve(out->units.size());
      for (const auto &w : out->units) {
        plain.push_back(strip_format_chars_ ? StripFormatChars(w) : w);
      }
      enc = tokenizer_->EncodeWords(plain, /*add_special_tokens=*/true, 0);
    }

    out->input_ids.resize(enc.input_ids.size());
    for (size_t i = 0; i < enc.input_ids.size(); ++i) {
      int64_t id = enc.input_ids[i];
      if (!remap_.empty() && id >= 0 &&
          static_cast<size_t>(id) < remap_.size()) {
        id = remap_[static_cast<size_t>(id)];
      }
      out->input_ids[i] = id;
    }
    out->word_ids = std::move(enc.word_ids);
  }

  std::string Run(const std::string &text,
                  const std::vector<std::string> *asr_tokens) const {
    if (!sess_) {
      return fallback_capitalize_first_
                 ? CapitalizeFirstUtf8(text, /*lowercase_rest=*/false)
                 : text;
    }

    std::vector<std::string> words;
    std::vector<std::string> gaps;
    std::vector<int64_t> pretok_ids;
    BuildUnits(text, asr_tokens, &words, &gaps, &pretok_ids);
    if (words.empty()) return {};

    // Chunking policy:
    // - piece_words > 0: explicit fixed unit-count tiling.
    // - piece_words == 0 (default): single pass if the remaining units fit in
    //   max_subwords (or both max_subwords <= 0 and init_subwords <= 0);
    //   otherwise start at init_subwords (0 => use full max_subwords),
    //   re-anchor after the last predicted sentence_end when a chunk does not
    //   reach the end of the transcript, and double the window up to
    //   max_subwords if no sentence_end appeared in the window.
    std::string out;
    out.reserve(text.size() + words.size() * 2);
    auto slice_ids = [&](size_t start, size_t end) -> std::vector<int64_t> {
      if (pretok_ids.empty()) return {};
      return std::vector<int64_t>(pretok_ids.begin() + start,
                                  pretok_ids.begin() + end);
    };
    if (piece_words_ > 0) {
      for (size_t start = 0; start < words.size(); start += piece_words_) {
        const size_t end =
            std::min(words.size(), start + static_cast<size_t>(piece_words_));
        std::vector<std::string> chunk(words.begin() + start,
                                       words.begin() + end);
        std::vector<std::string> chunk_gaps(gaps.begin() + start,
                                            gaps.begin() + end);
        LabelAndAppendChunk(chunk, chunk_gaps, slice_ids(start, end),
                            /*subword_limit=*/max_subwords_, &out);
      }
      return out;
    }

    std::vector<int32_t> word_lens(words.size(), 1);
    int64_t total_subwords = 0;
    if (!pretok_ids.empty()) {
      total_subwords = static_cast<int64_t>(words.size());
    } else {
      for (size_t i = 0; i < words.size(); ++i) {
        const std::string plain =
            strip_format_chars_ ? StripFormatChars(words[i]) : words[i];
        word_lens[i] = static_cast<int32_t>(
            tokenizer_->EncodeWords({plain}, /*add_special_tokens=*/false, 0)
                .input_ids.size());
        total_subwords += word_lens[i];
      }
    }

    const bool unbounded = (max_subwords_ <= 0 && init_subwords_ <= 0);
    if (unbounded || (max_subwords_ > 0 && init_subwords_ <= 0 &&
                      total_subwords + 2 <= max_subwords_)) {
      LabelAndAppendChunk(words, gaps, pretok_ids,
                          /*subword_limit=*/max_subwords_, &out);
      return out;
    }

    const int32_t base_win =
        (init_subwords_ > 0) ? init_subwords_ : max_subwords_;
    size_t pos = 0;
    while (pos < words.size()) {
      int32_t cur_win = base_win;
      while (true) {
        const int32_t budget = std::max(1, cur_win - 2);
        size_t end = pos;
        int32_t used = 0;
        while (end < words.size() &&
               (end == pos || used + word_lens[end] <= budget)) {
          used += word_lens[end];
          ++end;
        }
        std::vector<std::string> chunk(words.begin() + pos,
                                       words.begin() + end);
        std::vector<std::string> chunk_gaps(gaps.begin() + pos,
                                            gaps.begin() + end);
        const bool reached_end = (end == words.size());
        auto preds = PredictChunk(chunk, slice_ids(pos, end), cur_win);

        if (reached_end) {
          AppendPredictions(chunk, chunk_gaps, preds, chunk.size(), &out);
          pos = end;
          break;
        }

        int32_t last_sent = -1;
        for (size_t i = 0; i < preds.size(); ++i) {
          if (preds[i].sentence_end) last_sent = static_cast<int32_t>(i);
        }
        if (last_sent >= 0) {
          const size_t keep = static_cast<size_t>(last_sent) + 1;
          AppendPredictions(chunk, chunk_gaps, preds, keep, &out);
          pos += keep;
          break;
        }

        const bool can_grow = (max_subwords_ <= 0) || (cur_win < max_subwords_);
        if (can_grow) {
          cur_win = (max_subwords_ > 0) ? std::min(cur_win * 2, max_subwords_)
                                        : (cur_win * 2);
          continue;
        }

        AppendPredictions(chunk, chunk_gaps, preds, chunk.size(), &out);
        pos = end;
        break;
      }
    }
    return out;
  }

 private:
  struct WordPred {
    std::string prefix;
    std::string case_op;
    std::string suffix;
    bool sentence_end = false;
  };

  std::vector<WordPred> PredictChunk(const std::vector<std::string> &words,
                                     const std::vector<int64_t> &pretok_ids,
                                     int32_t subword_limit) const {
    UnigramTokenizer::WordEncoding enc;
    if (!pretok_ids.empty()) {
      const size_t content_limit =
          (subword_limit > 0)
              ? static_cast<size_t>(std::max(0, subword_limit - 2))
              : pretok_ids.size();
      const size_t take = std::min(pretok_ids.size(), content_limit);
      enc.input_ids.reserve(take + 2);
      enc.word_ids.reserve(take + 2);
      enc.input_ids.push_back(tokenizer_->BosId());
      enc.word_ids.push_back(-1);
      for (size_t i = 0; i < take; ++i) {
        enc.input_ids.push_back(pretok_ids[i]);
        enc.word_ids.push_back(static_cast<int32_t>(i));
      }
      enc.input_ids.push_back(tokenizer_->EosId());
      enc.word_ids.push_back(-1);
    } else {
      std::vector<std::string> plain;
      plain.reserve(words.size());
      for (const auto &w : words) {
        plain.push_back(strip_format_chars_ ? StripFormatChars(w) : w);
      }
      enc = tokenizer_->EncodeWords(plain, /*add_special_tokens=*/true,
                                    subword_limit);
    }
    const size_t seq_len = enc.input_ids.size();
    std::vector<int64_t> ids(seq_len);
    for (size_t i = 0; i < seq_len; ++i) {
      int64_t id = enc.input_ids[i];
      if (!remap_.empty() && id >= 0 &&
          static_cast<size_t>(id) < remap_.size()) {
        id = remap_[static_cast<size_t>(id)];
      }
      ids[i] = id;
    }
    std::vector<int64_t> mask(seq_len, 1);

    auto mem_info =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    std::array<int64_t, 2> shape = {1, static_cast<int64_t>(seq_len)};
    std::array<Ort::Value, 2> inputs = {
        Ort::Value::CreateTensor<int64_t>(mem_info, ids.data(), ids.size(),
                                          shape.data(), shape.size()),
        Ort::Value::CreateTensor<int64_t>(mem_info, mask.data(), mask.size(),
                                          shape.data(), shape.size()),
    };

    auto outputs = sess_->Run(
        Ort::RunOptions{nullptr}, input_names_ptr_.data(), inputs.data(),
        inputs.size(), output_names_ptr_.data(), output_names_ptr_.size());

    std::vector<int32_t> first_pos(words.size(), -1);
    std::vector<int32_t> last_pos(words.size(), -1);
    for (size_t pos = 0; pos < seq_len; ++pos) {
      const int32_t wi = enc.word_ids[pos];
      if (wi < 0 || static_cast<size_t>(wi) >= words.size()) continue;
      if (first_pos[wi] < 0) first_pos[wi] = static_cast<int32_t>(pos);
      last_pos[wi] = static_cast<int32_t>(pos);
    }

    std::vector<WordPred> preds(words.size());
    for (size_t wi = 0; wi < words.size(); ++wi) {
      for (const auto &head : heads_) {
        const int32_t pos =
            head.use_last_subword ? last_pos[wi] : first_pos[wi];
        if (pos < 0) continue;
        const auto &tensor = outputs[static_cast<size_t>(head.output_index)];
        const auto tshape = tensor.GetTensorTypeAndShapeInfo().GetShape();
        const int64_t num_classes = tshape.back();
        const float *logits = tensor.GetTensorData<float>() + pos * num_classes;
        const int64_t cid = static_cast<int64_t>(std::distance(
            logits, std::max_element(logits, logits + num_classes)));
        if (cid >= 0 && static_cast<size_t>(cid) < head.actions.size()) {
          const auto &a = head.actions[static_cast<size_t>(cid)];
          if (!a.prefix.empty()) preds[wi].prefix.append(a.prefix);
          if (!a.case_op.empty() && a.case_op != "keep") {
            preds[wi].case_op = a.case_op;
          }
          if (!a.suffix.empty()) preds[wi].suffix.append(a.suffix);
          if (a.sentence_end) preds[wi].sentence_end = true;
        }
      }
    }
    return preds;
  }

  static void AppendPredictions(const std::vector<std::string> &words,
                                const std::vector<std::string> &gaps,
                                const std::vector<WordPred> &preds,
                                size_t count, std::string *out) {
    for (size_t wi = 0; wi < count; ++wi) {
      const auto &p = preds[wi];
      if (!out->empty()) out->append(gaps[wi]);
      out->append(p.prefix);
      if (p.case_op == "upper") {
        out->append(ToUpperUtf8(words[wi]));
      } else if (p.case_op == "capitalized" || p.case_op == "cap") {
        out->append(CapitalizeFirstUtf8(words[wi], /*lowercase_rest=*/true));
      } else if (p.case_op == "lower") {
        out->append(ToLowerUtf8(words[wi]));
      } else {
        out->append(words[wi]);
      }
      out->append(p.suffix);
    }
  }

  void LabelAndAppendChunk(const std::vector<std::string> &words,
                           const std::vector<std::string> &gaps,
                           const std::vector<int64_t> &pretok_ids,
                           int32_t subword_limit, std::string *out) const {
    auto preds = PredictChunk(words, pretok_ids, subword_limit);
    AppendPredictions(words, gaps, preds, words.size(), out);
  }

  Ort::Env env_;
  Ort::SessionOptions sess_opts_;
  std::unique_ptr<Ort::Session> sess_;
  std::vector<std::string> input_names_;
  std::vector<const char *> input_names_ptr_;
  std::vector<std::string> output_names_;
  std::vector<const char *> output_names_ptr_;

  std::unique_ptr<UnigramTokenizer> tokenizer_;
  std::vector<int64_t> remap_;

  int32_t piece_words_ = 0;
  int32_t max_subwords_ = 512;
  int32_t init_subwords_ = 0;
  bool strip_format_chars_ = true;
  bool lowercase_input_ = true;
  bool fallback_capitalize_first_ = true;
  std::string input_mode_ = "text";
  std::string unit_mode_ = "whitespace";
  bool has_join_with_ = false;
  std::string join_with_;
  std::vector<HeadSpec> heads_;
};

// ---------------------------------------------------------------------------
// Parsing helpers
// ---------------------------------------------------------------------------

RuleOp ParseRuleOp(const nlohmann::json &j, const std::string &base_dir) {
  RuleOp op;
  const std::string name = j.at("op").get<std::string>();
  if (name == "nfc") {
    op.kind = RuleOp::Kind::kNfc;
  } else if (name == "collapse_whitespace") {
    op.kind = RuleOp::Kind::kCollapseWhitespace;
  } else if (name == "capture_style") {
    op.kind = RuleOp::Kind::kCaptureStyle;
  } else if (name == "lowercase_if_all_caps") {
    op.kind = RuleOp::Kind::kLowercaseIfAllCaps;
  } else if (name == "lowercase") {
    op.kind = RuleOp::Kind::kLowercase;
  } else if (name == "uppercase") {
    op.kind = RuleOp::Kind::kUppercase;
  } else if (name == "capitalize_first") {
    op.kind = RuleOp::Kind::kCapitalizeFirst;
  } else if (name == "capitalize_sentences") {
    op.kind = RuleOp::Kind::kCapitalizeSentences;
    op.sentence_terminators = CharSet::Parse(j.value(
        "terminators", ".?!\xD8\x9F\xE0\xA5\xA4\xE0\xA5\xA5\xE2\x80\xA6"));
  } else if (name == "replace" || name == "replace_table") {
    op.kind = RuleOp::Kind::kReplaceTable;
    op.replace_table.boundary = ParseBoundary(j.value("boundary", "none"));
    if (j.contains("not_preceded_by")) {
      op.replace_table.not_preceded_by =
          CharSet::Parse(j["not_preceded_by"].get<std::string>());
    }
    if (j.contains("not_followed_by")) {
      op.replace_table.not_followed_by =
          CharSet::Parse(j["not_followed_by"].get<std::string>());
    }
    op.replace_table.repeat = j.value("repeat", false);
    if (name == "replace") {
      ReplacePair p;
      p.from = Utf8ToCodepoints(j.at("from").get<std::string>());
      p.to = Utf8ToCodepoints(j.at("to").get<std::string>());
      op.replace_table.pairs.push_back(std::move(p));
      op.replace_table.BuildIndex(/*longest_first=*/false);
    } else {
      for (const auto &item : j.at("pairs")) {
        ReplacePair p;
        p.from = Utf8ToCodepoints(item.at(0).get<std::string>());
        p.to = Utf8ToCodepoints(item.at(1).get<std::string>());
        op.replace_table.pairs.push_back(std::move(p));
      }
      op.replace_table.BuildIndex(j.value("longest_first", true));
    }
  } else if (name == "word_lexicon") {
    op.kind = RuleOp::Kind::kWordLexicon;
    const auto &sr = j.at("script_range");
    op.word_lexicon.script_lo = sr.at(0).get<int32_t>();
    op.word_lexicon.script_hi = sr.at(1).get<int32_t>();
    if (j.contains("ignore_chars")) {
      op.word_lexicon.ignore_chars =
          CharSet::Parse(j["ignore_chars"].get<std::string>());
    }
    op.word_lexicon.prefix_replace_len = j.value("prefix_replace_len", 0);

    nlohmann::json data;
    if (j.contains("file")) {
      const std::string path =
          ResolveRelativePath(base_dir, j["file"].get<std::string>());
      std::ifstream ifs(path, std::ios::binary);
      if (!ifs) {
        throw std::runtime_error(
            "OfflinePresentation: failed to open word_lexicon file: " + path);
      }
      data = nlohmann::json::parse(ifs);
    } else {
      data = j;
    }

    auto strip_ignored = [&](const std::string &s) -> std::vector<int32_t> {
      std::vector<int32_t> bare;
      for (int32_t cp : Utf8ToCodepoints(s)) {
        if (!op.word_lexicon.ignore_chars.Contains(cp)) bare.push_back(cp);
      }
      return bare;
    };

    if (data.contains("exact") && data["exact"].is_object()) {
      for (const auto &kv : data["exact"].items()) {
        const std::string bare_key = CodepointsToUtf8(strip_ignored(kv.key()));
        op.word_lexicon.exact[bare_key] =
            Utf8ToCodepoints(kv.value().get<std::string>());
      }
    }
    if (data.contains("prefixes") && data["prefixes"].is_object()) {
      for (const auto &kv : data["prefixes"].items()) {
        op.word_lexicon.prefixes.emplace_back(
            strip_ignored(kv.key()),
            Utf8ToCodepoints(kv.value().get<std::string>()));
      }
      std::stable_sort(op.word_lexicon.prefixes.begin(),
                       op.word_lexicon.prefixes.end(),
                       [](const auto &a, const auto &b) {
                         return a.first.size() > b.first.size();
                       });
    }
  } else if (name == "junction_joiner") {
    op.kind = RuleOp::Kind::kJunctionJoiner;
    const auto &sr = j.at("script_range");
    op.junction_joiner.script_lo = sr.at(0).get<int32_t>();
    op.junction_joiner.script_hi = sr.at(1).get<int32_t>();
    const auto trig_cps = Utf8ToCodepoints(j.at("trigger").get<std::string>());
    const auto join_cps = Utf8ToCodepoints(j.at("joiner").get<std::string>());
    if (trig_cps.size() != 1 || join_cps.size() != 1) {
      throw std::runtime_error(
          "OfflinePresentation: junction_joiner trigger and joiner must be "
          "single codepoints");
    }
    op.junction_joiner.trigger = trig_cps[0];
    op.junction_joiner.joiner = join_cps[0];
    op.junction_joiner.following =
        CharSet::Parse(j.at("following").get<std::string>());
    if (j.contains("exclude_preceding")) {
      op.junction_joiner.exclude_preceding =
          CharSet::Parse(j["exclude_preceding"].get<std::string>());
    }
    op.junction_joiner.prefix_min_tail = j.value("prefix_min_tail", 3);

    if (j.contains("exceptions_file")) {
      const std::string path = ResolveRelativePath(
          base_dir, j["exceptions_file"].get<std::string>());
      std::ifstream ifs(path, std::ios::binary);
      if (!ifs) {
        throw std::runtime_error(
            "OfflinePresentation: failed to open exceptions_file: " + path);
      }
      std::string line;
      while (std::getline(ifs, line)) {
        const size_t tab = line.find('\t');
        std::string written =
            (tab == std::string::npos) ? line : line.substr(0, tab);
        written = CollapseWhitespace(written);
        if (!written.empty() && written[0] != '#') {
          op.junction_joiner.AddExceptionWritten(written);
        }
      }
    }
    if (j.contains("exceptions") && j["exceptions"].is_array()) {
      for (const auto &w : j["exceptions"]) {
        op.junction_joiner.AddExceptionWritten(w.get<std::string>());
      }
    }
  } else {
    throw std::runtime_error("OfflinePresentation: unknown rule op '" + name +
                             "'");
  }
  return op;
}

struct PipelineStep {
  enum class Kind {
    kRules,
    kStyleGate,
    kTagger,
    kRuleFsts,
    kHomophoneReplacer,
    kOfflinePunctuation,
    kOfflineDiacritization,
  };

  Kind kind = Kind::kRules;
  std::vector<RuleOp> rules;
  bool style_gate_use_initial = true;
  std::unique_ptr<OnnxPresentationTagger> tagger;
  std::vector<std::unique_ptr<kaldifst::TextNormalizer>> itn_list;
  std::unique_ptr<HomophoneReplacer> hr;
  std::unique_ptr<OfflinePunctuation> punct;
  std::unique_ptr<OfflineDiacritization> diacrit;
};

std::vector<std::string> ParsePathList(const nlohmann::json &j,
                                       const std::string &key,
                                       const std::string &base_dir) {
  std::vector<std::string> out;
  if (!j.contains(key)) return out;
  const auto &v = j.at(key);
  if (v.is_string()) {
    std::vector<std::string> parts;
    SplitStringToVector(v.get<std::string>(), ",", false, &parts);
    for (const auto &p : parts) {
      if (!p.empty()) out.push_back(ResolveRelativePath(base_dir, p));
    }
  } else if (v.is_array()) {
    for (const auto &item : v) {
      const std::string p = item.get<std::string>();
      if (!p.empty()) out.push_back(ResolveRelativePath(base_dir, p));
    }
  } else {
    throw std::runtime_error("OfflinePresentation: '" + key +
                             "' must be a string or array of strings");
  }
  return out;
}

void ApplyNonTaggerStep(const PipelineStep &step, PipelineState *st) {
  switch (step.kind) {
    case PipelineStep::Kind::kRules:
      for (const auto &rule : step.rules) {
        rule.Apply(st);
      }
      break;
    case PipelineStep::Kind::kStyleGate: {
      TranscriptStyle s = step.style_gate_use_initial
                              ? (st->EnsureInitialStyle(), st->initial_style)
                              : ClassifyTranscriptStyle(st->text);
      if (s.Formatted()) {
        st->stopped = true;
      }
      break;
    }
    case PipelineStep::Kind::kRuleFsts:
      for (const auto &itn : step.itn_list) {
        st->text = itn->Normalize(st->text);
      }
      break;
    case PipelineStep::Kind::kHomophoneReplacer:
      if (step.hr) {
        st->text = step.hr->Apply(st->text);
      }
      break;
    case PipelineStep::Kind::kOfflinePunctuation:
      if (step.punct) {
        st->text = step.punct->AddPunctuation(st->text);
      }
      break;
    case PipelineStep::Kind::kOfflineDiacritization:
      if (step.diacrit) {
        st->text = step.diacrit->AddDiacritics(st->text);
      }
      break;
    case PipelineStep::Kind::kTagger:
      break;
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Public free function
// ---------------------------------------------------------------------------

TranscriptStyle ClassifyTranscriptStyle(const std::string &text) {
  int32_t upper = 0;
  int32_t lower = 0;
  int32_t letters = 0;
  bool marks = false;
  bool digits = false;

  const auto cps = Utf8ToCodepoints(text);
  for (int32_t cp : cps) {
    const auto cat = utf8proc_category(cp);
    if (IsUnicodeLetter(cp)) {
      ++letters;
    }
    if (cat == UTF8PROC_CATEGORY_LU) {
      ++upper;
    } else if (cat == UTF8PROC_CATEGORY_LL) {
      ++lower;
    } else if (IsUnicodePunct(cp) && cp != '\'' && cp != 0x2019 && cp != '-' &&
               cp != 0x2010) {
      marks = true;
    } else if (cat == UTF8PROC_CATEGORY_ND) {
      digits = true;
    }
  }

  TranscriptCase c = TranscriptCase::kLower;
  if (letters == 0 || 2 * (upper + lower) < letters) {
    c = TranscriptCase::kCaseless;
  } else if (upper > 0 && lower > 0) {
    c = TranscriptCase::kMixed;
  } else if (upper > 0) {
    c = TranscriptCase::kUpper;
  } else {
    c = TranscriptCase::kLower;
  }

  return TranscriptStyle{c, marks, digits};
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

void OfflinePresentationConfig::Register(ParseOptions *po) {
  po->Register("presentation-config", &config_path,
               "Path to a declarative presentation restoration JSON config "
               "(e.g. present.json). Empty disables presentation restoration.");
  po->Register("presentation-num-threads", &num_threads,
               "Number of threads for presentation ONNX tagger.");
  po->Register("presentation-provider", &provider,
               "Execution provider for presentation ONNX tagger (e.g. cpu).");
}

void OfflinePresentationConfig::RegisterStandalone(ParseOptions *po) {
  po->Register("presentation-config", &config_path,
               "Path to a declarative presentation restoration JSON config "
               "(e.g. present.json).");
  po->Register("num-threads", &num_threads,
               "Number of threads for presentation ONNX tagger.");
  po->Register("provider", &provider,
               "Execution provider for presentation ONNX tagger (e.g. cpu).");
  po->Register("debug", &debug, "Print parsed presentation config info.");
}

bool OfflinePresentationConfig::Validate() const {
  if (config_path.empty()) return true;
  if (!IsInlineJsonObject(config_path) && !FileExists(config_path)) {
    SHERPA_ONNX_LOGE("presentation config '%s' does not exist",
                     config_path.c_str());
    return false;
  }
  if (num_threads < 1) {
    SHERPA_ONNX_LOGE("presentation num_threads must be >= 1, got %d",
                     num_threads);
    return false;
  }
  return true;
}

std::string OfflinePresentationConfig::ToString() const {
  std::ostringstream os;
  os << "OfflinePresentationConfig(";
  os << "config_path=\"" << config_path << "\", ";
  os << "num_threads=" << num_threads << ", ";
  os << "provider=\"" << provider << "\", ";
  os << "debug=" << (debug ? "True" : "False") << ")";
  return os.str();
}

// ---------------------------------------------------------------------------
// Impl & OfflinePresentation
// ---------------------------------------------------------------------------

class OfflinePresentation::Impl {
 public:
  explicit Impl(const OfflinePresentationConfig &config) : config_(config) {
    if (config.config_path.empty()) return;

    std::string json_text;
    std::string base_dir;
    std::string err;
    if (!ReadJsonFileOrInline(config.config_path, &json_text, &base_dir,
                              &err)) {
      throw std::runtime_error("OfflinePresentation: " + err);
    }
    const nlohmann::json root = nlohmann::json::parse(json_text);

    if (root.contains("steps") && root["steps"].is_array()) {
      for (const auto &s : root["steps"]) {
        AddStepFromJson(s, base_dir);
      }
    } else {
      // Shorthand schema: pre_rules -> style_gate -> tagger -> post_rules.
      if (root.contains("pre_rules") && root["pre_rules"].is_array()) {
        PipelineStep step;
        step.kind = PipelineStep::Kind::kRules;
        for (const auto &r : root["pre_rules"]) {
          step.rules.push_back(ParseRuleOp(r, base_dir));
        }
        steps_.push_back(std::move(step));
      }
      if (root.value("style_gate", true)) {
        PipelineStep gate;
        gate.kind = PipelineStep::Kind::kStyleGate;
        gate.style_gate_use_initial = true;
        steps_.push_back(std::move(gate));
      }
      if (root.contains("tagger") && root["tagger"].is_object()) {
        PipelineStep tstep;
        tstep.kind = PipelineStep::Kind::kTagger;
        tstep.tagger = std::make_unique<OnnxPresentationTagger>(
            root["tagger"], base_dir, config_.num_threads, config_.provider);
        steps_.push_back(std::move(tstep));
      }
      if (root.contains("post_rules") && root["post_rules"].is_array()) {
        PipelineStep step;
        step.kind = PipelineStep::Kind::kRules;
        for (const auto &r : root["post_rules"]) {
          step.rules.push_back(ParseRuleOp(r, base_dir));
        }
        steps_.push_back(std::move(step));
      }
    }
  }

  std::string Present(const std::string &text,
                      const std::vector<std::string> *asr_tokens) const {
    if (steps_.empty()) return text;
    PipelineState st;
    st.text = text;
    st.asr_tokens = asr_tokens;

    for (const auto &step : steps_) {
      if (st.stopped) break;
      if (step.kind == PipelineStep::Kind::kTagger) {
        if (step.tagger) {
          st.text = step.tagger->Run(st.text, st.asr_tokens);
        }
      } else {
        ApplyNonTaggerStep(step, &st);
      }
    }
    return st.text;
  }

  PresentationTaggerInput TokenizeForTagger(
      const std::string &text,
      const std::vector<std::string> *asr_tokens) const {
    PresentationTaggerInput res;
    res.text = text;
    if (steps_.empty()) return res;

    PipelineState st;
    st.text = text;
    st.asr_tokens = asr_tokens;

    for (const auto &step : steps_) {
      if (st.stopped) break;
      if (step.kind == PipelineStep::Kind::kTagger) {
        if (step.tagger) {
          step.tagger->Tokenize(st.text, st.asr_tokens, &res);
          return res;
        }
      } else {
        ApplyNonTaggerStep(step, &st);
        if (st.stopped) {
          res.skipped_by_gate = true;
        }
      }
    }
    res.text = st.text;
    if (!res.skipped_by_gate) {
      // No tagger step in pipeline: still return whitespace units of final text.
      SplitTextUnits(st.text, "whitespace", &res.units, &res.gaps);
    }
    return res;
  }

 private:
  void AddStepFromJson(const nlohmann::json &s, const std::string &base_dir) {
    const std::string type = s.at("type").get<std::string>();
    PipelineStep step;
    if (type == "rules") {
      step.kind = PipelineStep::Kind::kRules;
      for (const auto &r : s.at("rules")) {
        step.rules.push_back(ParseRuleOp(r, base_dir));
      }
    } else if (type == "style_gate") {
      step.kind = PipelineStep::Kind::kStyleGate;
      step.style_gate_use_initial = (s.value("source", "initial") != "current");
    } else if (type == "tagger") {
      step.kind = PipelineStep::Kind::kTagger;
      step.tagger = std::make_unique<OnnxPresentationTagger>(
          s, base_dir, config_.num_threads, config_.provider);
    } else if (type == "rule_fsts") {
      step.kind = PipelineStep::Kind::kRuleFsts;
      const auto fsts = ParsePathList(s, "fsts", base_dir);
      const auto fars = ParsePathList(s, "fars", base_dir);
      if (fsts.empty() && fars.empty()) {
        throw std::runtime_error(
            "OfflinePresentation: rule_fsts step requires 'fsts' or 'fars'");
      }
      for (const auto &f : fsts) {
        if (!FileExists(f)) {
          throw std::runtime_error(
              "OfflinePresentation: rule_fsts file not found: " + f);
        }
        step.itn_list.push_back(std::make_unique<kaldifst::TextNormalizer>(f));
      }
      for (const auto &f : fars) {
        if (!FileExists(f)) {
          throw std::runtime_error(
              "OfflinePresentation: rule_fars file not found: " + f);
        }
        std::unique_ptr<fst::FarReader<fst::StdArc>> reader(
            fst::FarReader<fst::StdArc>::Open(f));
        if (!reader) {
          throw std::runtime_error(
              "OfflinePresentation: failed to open FAR archive: " + f);
        }
        for (; !reader->Done(); reader->Next()) {
          std::unique_ptr<fst::StdConstFst> r(
              fst::CastOrConvertToConstFst(reader->GetFst()->Copy()));
          step.itn_list.push_back(
              std::make_unique<kaldifst::TextNormalizer>(std::move(r)));
        }
      }
    } else if (type == "homophone_replacer") {
      step.kind = PipelineStep::Kind::kHomophoneReplacer;
      const std::string lex =
          ResolveRelativePath(base_dir, s.at("lexicon").get<std::string>());
      const auto fsts = ParsePathList(s, "rule_fsts", base_dir);
      if (lex.empty() || !FileExists(lex)) {
        throw std::runtime_error(
            "OfflinePresentation: homophone_replacer lexicon not found: " +
            lex);
      }
      if (fsts.empty()) {
        throw std::runtime_error(
            "OfflinePresentation: homophone_replacer requires 'rule_fsts'");
      }
      std::string joined_fsts;
      for (size_t i = 0; i < fsts.size(); ++i) {
        if (!FileExists(fsts[i])) {
          throw std::runtime_error(
              "OfflinePresentation: homophone_replacer fst not found: " +
              fsts[i]);
        }
        if (i > 0) joined_fsts.push_back(',');
        joined_fsts.append(fsts[i]);
      }
      HomophoneReplacerConfig hr_cfg("", lex, joined_fsts, config_.debug);
      step.hr = std::make_unique<HomophoneReplacer>(hr_cfg);
    } else if (type == "offline_punctuation") {
      step.kind = PipelineStep::Kind::kOfflinePunctuation;
      std::string model = s.value("ct_transformer", s.value("model", ""));
      if (model.empty()) {
        throw std::runtime_error(
            "OfflinePresentation: offline_punctuation requires "
            "'ct_transformer' (or 'model')");
      }
      model = ResolveRelativePath(base_dir, model);
      if (!FileExists(model)) {
        throw std::runtime_error(
            "OfflinePresentation: offline_punctuation model not found: " +
            model);
      }
      OfflinePunctuationConfig pcfg;
      pcfg.model.ct_transformer = model;
      pcfg.model.num_threads = s.value("num_threads", config_.num_threads);
      pcfg.model.provider = s.value("provider", config_.provider);
      pcfg.model.debug = config_.debug;
      step.punct = std::make_unique<OfflinePunctuation>(pcfg);
    } else if (type == "offline_diacritization") {
      step.kind = PipelineStep::Kind::kOfflineDiacritization;
      std::string enc = s.value("catt_encoder", "");
      std::string dec = s.value("catt_decoder", "");
      if (enc.empty() || dec.empty()) {
        throw std::runtime_error(
            "OfflinePresentation: offline_diacritization requires "
            "'catt_encoder' and 'catt_decoder'");
      }
      enc = ResolveRelativePath(base_dir, enc);
      dec = ResolveRelativePath(base_dir, dec);
      if (!FileExists(enc) || !FileExists(dec)) {
        throw std::runtime_error(
            "OfflinePresentation: offline_diacritization model not found");
      }
      OfflineDiacritizationConfig dcfg;
      dcfg.model.catt_encoder = enc;
      dcfg.model.catt_decoder = dec;
      dcfg.model.num_threads = s.value("num_threads", config_.num_threads);
      dcfg.model.provider = s.value("provider", config_.provider);
      dcfg.model.debug = config_.debug;
      step.diacrit = std::make_unique<OfflineDiacritization>(dcfg);
    } else {
      throw std::runtime_error("OfflinePresentation: unknown step type '" +
                               type + "'");
    }
    steps_.push_back(std::move(step));
  }

  OfflinePresentationConfig config_;
  std::vector<PipelineStep> steps_;
};

OfflinePresentation::OfflinePresentation(
    const OfflinePresentationConfig &config)
    : impl_(std::make_unique<Impl>(config)) {}

OfflinePresentation::~OfflinePresentation() = default;

OfflinePresentation::OfflinePresentation(OfflinePresentation &&) noexcept =
    default;
OfflinePresentation &OfflinePresentation::operator=(
    OfflinePresentation &&) noexcept = default;

std::string OfflinePresentation::Present(const std::string &text) const {
  return impl_->Present(text, nullptr);
}

std::string OfflinePresentation::Present(
    const std::string &text, const std::vector<std::string> &asr_tokens) const {
  return impl_->Present(text, &asr_tokens);
}

PresentationTaggerInput OfflinePresentation::TokenizeForTagger(
    const std::string &text) const {
  return impl_->TokenizeForTagger(text, nullptr);
}

PresentationTaggerInput OfflinePresentation::TokenizeForTagger(
    const std::string &text, const std::vector<std::string> &asr_tokens) const {
  return impl_->TokenizeForTagger(text, &asr_tokens);
}

}  // namespace sherpa_onnx
