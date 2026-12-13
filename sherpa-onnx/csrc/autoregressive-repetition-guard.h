// sherpa-onnx/csrc/autoregressive-repetition-guard.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_AUTOREGRESSIVE_REPETITION_GUARD_H_
#define SHERPA_ONNX_CSRC_AUTOREGRESSIVE_REPETITION_GUARD_H_

#include <cstdint>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/parse-options.h"

namespace sherpa_onnx {

// Stops consecutive token n-gram repetition loops in autoregressive
// encoder-decoder search (Canary, Cohere Transcribe, Whisper, OmniASR-LLM).
// Registered under `--loop-guard.*`.
//
// Off by default (`max_repeats == 0`): when disabled, decoders take their exact
// original path with zero output change. When `max_repeats > 0`, extending a
// token prefix with candidate token `next_token` is forbidden whenever doing so
// would create more than `max_repeats` consecutive identical copies of the
// trailing n-gram for any `n` in `[min_ngram, max_ngram]` (equivalently, that
// n-gram already occurred `max_repeats` times consecutively immediately before
// and `next_token` would complete copy `max_repeats + 1`).
struct RepetitionGuardConfig {
  // Maximum consecutive identical copies of a token n-gram allowed before the
  // next copy is forbidden. 0 disables the guard (default).
  // Recommended enabled value: 3 (allows up to 3 consecutive copies, forbids
  // the 4th).
  int32_t max_repeats = 0;

  // Shortest token n-gram length checked (default 2: leaves single-token digit
  // runs such as "30000" untouched while catching multi-token digit groups like
  // " 000" and word/clause loops).
  int32_t min_ngram = 2;

  // Longest token n-gram length checked (default 24: covers multi-word clause
  // loops without scanning arbitrarily long histories).
  int32_t max_ngram = 24;

  bool Enabled() const { return max_repeats > 0; }

  void Register(ParseOptions *po);
  bool Validate() const;
  std::string ToString() const;
};

// Returns true iff appending `next_token` to `prefix` would end with
// `config.max_repeats + 1` consecutive identical copies of some suffix of
// length `n` in `[config.min_ngram, config.max_ngram]`.
// Returns false immediately when `!config.Enabled()`.
bool WouldTriggerRepetitionLoop(const std::vector<int32_t> &prefix,
                                int32_t next_token,
                                const RepetitionGuardConfig &config);

// Returns the argmax token id in `logits[0, vocab_size)` that does not trigger
// `config` when appended to `prefix`, or `eos` if every non-eos token is
// forbidden. When `!config.Enabled()`, returns the plain argmax (identical to
// `MaxElementIndex`). `eos` is never blocked by the repetition guard.
int32_t SelectGuardedGreedyToken(const float *logits, int32_t vocab_size,
                                 int32_t eos,
                                 const std::vector<int32_t> &prefix,
                                 const RepetitionGuardConfig &config);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_AUTOREGRESSIVE_REPETITION_GUARD_H_
