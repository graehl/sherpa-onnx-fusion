// sherpa-onnx/csrc/offline-canary-beam-search.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_OFFLINE_CANARY_BEAM_SEARCH_H_
#define SHERPA_ONNX_CSRC_OFFLINE_CANARY_BEAM_SEARCH_H_

#include <cstdint>
#include <vector>

#include "onnxruntime_cxx_api.h"  // NOLINT
#include "sherpa-onnx/csrc/autoregressive-beam-search.h"
#include "sherpa-onnx/csrc/fusion-config.h"
#include "sherpa-onnx/csrc/offline-canary-model.h"
#include "sherpa-onnx/csrc/symbol-table.h"

namespace sherpa_onnx {

class OfflineCanaryBeamSearch {
 public:
  OfflineCanaryBeamSearch(OfflineCanaryModel *model, const SymbolTable &symbols,
                          const FusionConfig &fusion, int32_t width);

  std::vector<int32_t> Decode(Ort::Value initial_logits,
                              std::vector<Ort::Value> initial_states,
                              Ort::Value enc_states, Ort::Value enc_mask,
                              int32_t prompt_len, int32_t eos, int32_t limit,
                              bool has_signal, int32_t min_tokens = 0) const;

 private:
  OfflineCanaryModel *model_;
  AutoregressiveBeamSearch search_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_CANARY_BEAM_SEARCH_H_
