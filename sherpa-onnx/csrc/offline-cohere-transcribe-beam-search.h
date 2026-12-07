// sherpa-onnx/csrc/offline-cohere-transcribe-beam-search.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_OFFLINE_COHERE_TRANSCRIBE_BEAM_SEARCH_H_
#define SHERPA_ONNX_CSRC_OFFLINE_COHERE_TRANSCRIBE_BEAM_SEARCH_H_

#include <memory>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/fusion-config.h"
#include "sherpa-onnx/csrc/offline-cohere-transcribe-decoder.h"
#include "sherpa-onnx/csrc/offline-cohere-transcribe-model.h"
#include "sherpa-onnx/csrc/scored-prefix-trie.h"
#include "sherpa-onnx/csrc/symbol-table.h"

namespace sherpa_onnx {

class OfflineCohereTranscribeBeamSearch : public OfflineCohereTranscribeDecoder {
 public:
  OfflineCohereTranscribeBeamSearch(OfflineCohereTranscribeModel *model,
                                    const SymbolTable &symbols,
                                    const FusionConfig &fusion, int32_t width);

  std::vector<OfflineCohereTranscribeDecoderResult> Decode(
      Ort::Value cross_k, Ort::Value cross_v, const std::vector<int64_t> &prompt,
      int32_t eos, int32_t num_feature_frames) override;

 private:
  OfflineCohereTranscribeModel *model_;
  FusionConfig fusion_;
  int32_t width_;
  std::vector<std::string> pieces_;
  std::shared_ptr<SearchVocabulary> vocabulary_;
  std::vector<std::unique_ptr<Scorer>> owned_;
  std::vector<Scorer *> scorers_;
  std::vector<float> weights_;
};

}  // namespace sherpa_onnx
#endif  // SHERPA_ONNX_CSRC_OFFLINE_COHERE_TRANSCRIBE_BEAM_SEARCH_H_
