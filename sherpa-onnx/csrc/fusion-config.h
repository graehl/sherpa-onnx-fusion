// sherpa-onnx/csrc/fusion-config.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_FUSION_CONFIG_H_
#define SHERPA_ONNX_CSRC_FUSION_CONFIG_H_

#include <cstdint>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/autoregressive-repetition-guard.h"
#include "sherpa-onnx/csrc/parse-options.h"
#include "sherpa-onnx/csrc/scorer-options.h"

namespace sherpa_onnx {

// Scorers fused into a search, and how the search itself is run, for
// --decoding-method=prefix_beam_search.
// See topics/beam-search-and-scorer-fusion.md.
struct FusionConfig {
  // --scorer.N.<option>, or --scorer.<option> for the first.
  std::vector<ScorerOptions> scorers;

  // Added to a hypothesis's score per token or per word of its output.
  float length_bonus = 0;
  std::string length_bonus_unit = "token";  // "token" or "word"

  // CTC prefix search.
  std::string ctc_alignment = "sum";  // "sum" or "max"
  int32_t token_candidates = 8;
  // Transducer prefix search: when > 0, skip expanding non-blank token
  // candidates for any hypothesis whose P(blank) >= blank_skip_threshold at
  // the current frame (cuts joiner/LM work on silence frames). 0 disables.
  float blank_skip_threshold = 0.0f;
  // A hypothesis survives a frame only within this score of the best.
  // Zero or less means no limit. See the topic for the sweep behind 12.
  float score_beam = 12.0f;
  // A label-prior correction: a file of "token-id log-prior" lines. Each
  // listed token other than blank has ctc_prior_weight times its log prior
  // subtracted from its log probability in every frame.
  std::string ctc_prior;
  float ctc_prior_weight = 1.0f;

  // The case of the text that character scorers are given: "keep" as the
  // recognizer writes it, or "lower". The recognizer's output is unchanged.
  std::string scorer_text_case = "keep";

  // Transducers: rank results by score divided by output length, counting
  // the model's leading context, as modified_beam_search does.
  bool length_normalize = false;
  // Stateless-decoder transducers: search as modified_beam_search does
  // (TransducerPrefixSearchOptions::prune_steps, the unknown-word token taken
  // as blank, and length_normalize), so that decoder's results are
  // reproduced, with or without scorers.
  bool modified_beam_search_rules = false;
  // Offline transducer prefix search: trace what pruning each result needed
  // and how full the lists waiting for later frames are, and log a summary
  // when the decoder is destroyed (TransducerPrefixSearchOptions::
  // trace_survival). Costs memory and time; off by default.
  bool trace_survival = false;
  // Optional decode-trace-v1 Tier-1 `.nbest.jsonl` output path (and sibling
  // `.meta.json`). Off when empty.
  std::string trace_nbest_out;
  int32_t trace_nbest = 8;
  // TDT prefix search: also cut the lists of arrivals waiting past the next
  // frame at the end of every round (TransducerPrefixSearchOptions::
  // prune_waiting); 0 for a limit means twice max-active-paths, or half of
  // score-beam.
  bool prune_waiting = true;
  int32_t waiting_max_active = 0;
  float waiting_score_beam = 0;

  // Autoregressive beam search: gated post-EOS continuation ("quasi-beam").
  // When eos_continue_steps > 0, best_finished is tracked outside `beam` and
  // decoding may continue up to this many extra steps while trailing
  // best_finished (0 disables with zero extra bookkeeping).
  int32_t eos_continue_steps = 0;
  // Aggressive early stop when eos_continue_steps > 0: terminate immediately
  // if best_finished.score - beam.front().score > eos_continue_margin (<= 0
  // disables the margin check).
  float eos_continue_margin = 0.0f;
  // Autoregressive beam search: each step's next-token score is
  // log P_AED - internal_lm_weight * log P_ILM, the internal-LM estimate
  // coming from the decoder's own run. Nonzero needs a decoder graph with an
  // internal_lm_logits output. The weight applies whether or not a scorer is
  // configured: the term is tuned with a fused LM, so decoding without one
  // is meant to run at 0, where the output is not requested.
  float internal_lm_weight = 0.0f;
  // Optional JSON object (or `@path.json`) configuring SpeechTokenBoundsConfig
  // for estimating live speech duration (excising >0.5s silence/noise) and
  // deriving safe [min_tokens, max_tokens] per utterance.
  std::string speech_token_bounds;

  // Autoregressive decoder repetition-loop guard (--loop-guard.*). Off by
  // default (max_repeats == 0).
  RepetitionGuardConfig loop_guard;

  void Register(ParseOptions *po);
  bool Validate() const;
  std::string ToString() const;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_FUSION_CONFIG_H_
