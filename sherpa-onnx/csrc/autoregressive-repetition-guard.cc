// sherpa-onnx/csrc/autoregressive-repetition-guard.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/autoregressive-repetition-guard.h"

#include <algorithm>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

void RepetitionGuardConfig::Register(ParseOptions *po) {
  ParseOptions p("loop-guard", po);
  p.Register("max-repeats", &max_repeats,
             "Autoregressive decoders (Canary, Cohere Transcribe, Whisper, "
             "OmniASR-LLM): maximum consecutive identical copies of a token "
             "n-gram (length in [min-ngram, max-ngram]) allowed before the "
             "next copy is forbidden. 0 disables (default); 3 is the "
             "recommended enabled value.");
  p.Register("min-ngram", &min_ngram,
             "With --loop-guard.max-repeats > 0: shortest token n-gram length "
             "checked for consecutive repetition.");
  p.Register("max-ngram", &max_ngram,
             "With --loop-guard.max-repeats > 0: longest token n-gram length "
             "checked for consecutive repetition.");
}

bool RepetitionGuardConfig::Validate() const {
  if (max_repeats < 0) {
    SHERPA_ONNX_LOGE("--loop-guard.max-repeats must be >= 0. Given: %d",
                     max_repeats);
    return false;
  }
  if (min_ngram < 1) {
    SHERPA_ONNX_LOGE("--loop-guard.min-ngram must be >= 1. Given: %d",
                     min_ngram);
    return false;
  }
  if (max_ngram < min_ngram) {
    SHERPA_ONNX_LOGE(
        "--loop-guard.max-ngram (%d) must be >= --loop-guard.min-ngram (%d)",
        max_ngram, min_ngram);
    return false;
  }
  return true;
}

std::string RepetitionGuardConfig::ToString() const {
  std::ostringstream os;
  os << "RepetitionGuardConfig(max_repeats=" << max_repeats
     << ", min_ngram=" << min_ngram << ", max_ngram=" << max_ngram << ")";
  return os.str();
}

bool WouldTriggerRepetitionLoop(const std::vector<int32_t> &prefix,
                                int32_t next_token,
                                const RepetitionGuardConfig &config) {
  if (!config.Enabled()) return false;

  const int32_t k = config.max_repeats;
  const int32_t len = static_cast<int32_t>(prefix.size());
  const int32_t total = len + 1;  // Length after appending next_token.
  const int32_t min_n = std::max<int32_t>(1, config.min_ngram);
  const int32_t max_n = std::min<int32_t>(config.max_ngram, total / (k + 1));

  // Virtual sequence s of length `total` where s[0..len-1] = prefix and
  // s[len] = next_token. Appending next_token completes (k + 1) consecutive
  // identical copies of the trailing n-gram iff:
  //   1. s[len] == s[len - n] == ... == s[len - k * n], AND
  //   2. for every offset j in [0, n - 1),
  //      s[len - (n - 1) + j] == s[len - (n - 1) + j - n] == ...
  //      (total of k * n pairwise equality checks).
  for (int32_t n = min_n; n <= max_n; ++n) {
    // Fast rejection: next_token must match the last token of every previous
    // copy first.
    bool match = true;
    for (int32_t r = 1; r <= k; ++r) {
      if (prefix[len - r * n] != next_token) {
        match = false;
        break;
      }
    }
    if (!match) continue;

    // Check the remaining n - 1 positions across all k adjacent copy pairs.
    const int32_t base = len - (k + 1) * n + 1;
    // We need s[p] == s[p + n] for p in [base, len - n).
    for (int32_t p = base; p < len - n; ++p) {
      if (prefix[p] != prefix[p + n]) {
        match = false;
        break;
      }
    }
    if (match) return true;
  }

  return false;
}

int32_t SelectGuardedGreedyToken(const float *logits, int32_t vocab_size,
                                 int32_t eos,
                                 const std::vector<int32_t> &prefix,
                                 const RepetitionGuardConfig &config) {
  if (vocab_size <= 0) return eos;
  int32_t best = static_cast<int32_t>(
      std::distance(logits, std::max_element(logits, logits + vocab_size)));
  if (!config.Enabled() || best == eos ||
      !WouldTriggerRepetitionLoop(prefix, best, config)) {
    return best;
  }

  // Fallback: pick the highest-logit token that does not trigger a loop.
  // `eos` is always eligible and breaks ties if every other token is blocked.
  int32_t fallback = eos;
  float fallback_logit = (eos >= 0 && eos < vocab_size)
                             ? logits[eos]
                             : -std::numeric_limits<float>::infinity();
  for (int32_t id = 0; id < vocab_size; ++id) {
    if (id == best || id == eos) continue;
    if (logits[id] <= fallback_logit) continue;
    if (WouldTriggerRepetitionLoop(prefix, id, config)) continue;
    fallback = id;
    fallback_logit = logits[id];
  }
  return fallback;
}

}  // namespace sherpa_onnx
