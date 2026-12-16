// sherpa-onnx/csrc/code-switch-scorer.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_CODE_SWITCH_SCORER_H_
#define SHERPA_ONNX_CSRC_CODE_SWITCH_SCORER_H_

#include <cstdint>
#include <memory>
#include <string>

#include "sherpa-onnx/csrc/scorer.h"

namespace sherpa_onnx {

// Parameters for the 2-state Viterbi code-switch composite scorer
// (--scorer.N.type=code-switch). Wraps a primary (native) scorer and a
// secondary (code-switch, e.g. English) scorer behind the standard Scorer
// interface, so it works uniformly across AED, CTC, and transducer/TDT beam
// searches over both token and character units.
//
// Each prefix tracks two Viterbi state scores (in the scorer's raw log space,
// before the outer ScorerOptions::weight scales the returned increment):
//   v_prim(t) = max(v_prim(t-1), v_sec(t-1) - exit_cost) + lp_prim(u)
//   v_sec(t)  = max(v_sec(t-1)  + s * lp_sec_cont(u),
//                   v_prim(t-1) - enter_cost + s * lp_sec_enter(u)) + offset
// and returns the telescoping delta:
//   max(v_prim(t), v_sec(t)) - max(v_prim(t-1), v_sec(t-1)).
//
// When v_sec falls more than (enter_cost + prune_margin) below v_prim, the
// secondary state is destroyed; any later primary->secondary entry restarts
// from the secondary scorer's cached BOS root state (zero catch-up).
struct CodeSwitchScorerOptions {
  float secondary_scale = 1.0f;
  float secondary_offset = 0.0f;
  float enter_cost = 2.0f;
  float exit_cost = 0.5f;
  bool reset_secondary_on_enter = true;
  // Prune secondary state when v_sec < v_prim - enter_cost - prune_margin.
  // Negative disables pruning.
  float prune_margin = 4.0f;
  bool score_secondary_end = true;
  std::string stats_name;
};

std::unique_ptr<Scorer> MakeCodeSwitchScorer(
    std::unique_ptr<Scorer> primary, std::unique_ptr<Scorer> secondary,
    CodeSwitchScorerOptions options = {});

// Factory for --scorer.N.type=code-switch.
std::unique_ptr<ScorerFactory> MakeCodeSwitchScorerFactory();

// Live CodeSwitchScorer state records across all utterances, for tests.
int32_t CodeSwitchScorerLiveStates();

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_CODE_SWITCH_SCORER_H_
