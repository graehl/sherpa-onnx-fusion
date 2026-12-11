// sherpa-onnx/csrc/onnx-kv-cache-lm-step.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_ONNX_KV_CACHE_LM_STEP_H_
#define SHERPA_ONNX_CSRC_ONNX_KV_CACHE_LM_STEP_H_

#include <cstdint>
#include <memory>

#include "sherpa-onnx/csrc/recurrent-lm-scorer.h"
#include "sherpa-onnx/csrc/scorer-options.h"

namespace sherpa_onnx {

// A RecurrentLmStep over an ONNX model whose state grows by one position per
// unit: a causal transformer LM's cached keys and values.
//
// The first input is the previous unit IDs, int64 [batch, 1]. Every other
// input is a state tensor [layers, batch, time, ...]: batch on axis 1, a
// dynamic time on axis 2, and fixed sizes elsewhere. The outputs are log
// probabilities [batch, vocab], then each state with time + 1. The state
// before any unit has time 0, so the graph takes a unit's position from its
// states' shape.
//
// One model run needs states of one time, so Run makes one run per distinct
// time among its items' parents. A parent is a row of the run that computed
// it; a run's outputs live while the result does. States stay on the host.
//
// typical_length is the time ItemBytes assumes, since an item's size grows
// with its prefix.
std::unique_ptr<RecurrentLmStep> MakeOnnxKvCacheLmStep(
    const CommonScorerOptions &common, int32_t typical_length);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_ONNX_KV_CACHE_LM_STEP_H_
