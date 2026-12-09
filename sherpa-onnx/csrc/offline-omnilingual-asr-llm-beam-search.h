// sherpa-onnx/csrc/offline-omnilingual-asr-llm-beam-search.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_OFFLINE_OMNILINGUAL_ASR_LLM_BEAM_SEARCH_H_
#define SHERPA_ONNX_CSRC_OFFLINE_OMNILINGUAL_ASR_LLM_BEAM_SEARCH_H_

#include <cstdint>
#include <vector>

#include "onnxruntime_cxx_api.h"  // NOLINT
#include "sherpa-onnx/csrc/autoregressive-beam-search.h"
#include "sherpa-onnx/csrc/fusion-config.h"
#include "sherpa-onnx/csrc/offline-omnilingual-asr-llm-model.h"
#include "sherpa-onnx/csrc/symbol-table.h"

namespace sherpa_onnx {

class OfflineOmnilingualAsrLlmBeamSearch {
 public:
  OfflineOmnilingualAsrLlmBeamSearch(OfflineOmnilingualAsrLlmModel *model,
                                     const SymbolTable &symbols,
                                     const FusionConfig &fusion, int32_t width);

  std::vector<int32_t> Decode(Ort::Value audio_embeds, int64_t lang_id,
                              int32_t max_tokens, int32_t min_tokens = 0) const;

 private:
  OfflineOmnilingualAsrLlmModel *model_;
  AutoregressiveBeamSearch search_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_OMNILINGUAL_ASR_LLM_BEAM_SEARCH_H_
