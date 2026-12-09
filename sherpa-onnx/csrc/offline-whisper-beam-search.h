// sherpa-onnx/csrc/offline-whisper-beam-search.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_OFFLINE_WHISPER_BEAM_SEARCH_H_
#define SHERPA_ONNX_CSRC_OFFLINE_WHISPER_BEAM_SEARCH_H_

#include <cstdint>
#include <vector>

#include "sherpa-onnx/csrc/autoregressive-beam-search.h"
#include "sherpa-onnx/csrc/fusion-config.h"
#include "sherpa-onnx/csrc/offline-whisper-model.h"
#include "sherpa-onnx/csrc/symbol-table.h"

namespace sherpa_onnx {

class OfflineWhisperBeamSearch {
 public:
  OfflineWhisperBeamSearch(OfflineWhisperModel *model,
                           const SymbolTable &symbols,
                           const FusionConfig &fusion, int32_t width);

  std::vector<int32_t> Decode(OfflineWhisperModel::DecoderOutput initial,
                              int32_t limit, int32_t min_tokens = 0) const;

 private:
  OfflineWhisperModel *model_;
  AutoregressiveBeamSearch search_;
};

}  // namespace sherpa_onnx
#endif  // SHERPA_ONNX_CSRC_OFFLINE_WHISPER_BEAM_SEARCH_H_
