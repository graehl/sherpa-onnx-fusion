// sherpa-onnx/csrc/offline-cohere-transcribe-encoder.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_OFFLINE_COHERE_TRANSCRIBE_ENCODER_H_
#define SHERPA_ONNX_CSRC_OFFLINE_COHERE_TRANSCRIBE_ENCODER_H_

#include <memory>
#include <utility>

#include "sherpa-onnx/csrc/features.h"
#include "sherpa-onnx/csrc/offline-cohere-transcribe-model.h"
#include "sherpa-onnx/csrc/offline-model-config.h"
#include "sherpa-onnx/csrc/offline-stream-encoder.h"

namespace sherpa_onnx {

// 10 ms filterbank frames per encoder frame (three stride-two convolutions).
inline constexpr int32_t kCohereSubsamplingFactor = 8;

// The Cohere Transcribe encoder as an OfflineStreamEncoder: it keeps each
// decoder layer's cross-attention keys and values on a stream as packed rows
// (offline-cross-attention-rows.h) on the 80 ms encoder grid. The decoder
// loses its place in joined windows, so a long utterance is cut into
// pieces that are encoded and searched separately
// (OfflineEncoderAdapter::search_per_window). The encoder takes one unpadded
// utterance per call, so --encoder.lengths and --encoder.pad-to are an
// error. With windows on, the per_feature normalization moves from the
// stream (`feat_config`) to the encoder. Its outputs must be on the host: a
// CUDA provider with windows on is an error at load.
std::unique_ptr<OfflineStreamEncoder> MakeCohereTranscribeStreamEncoder(
    OfflineCohereTranscribeModel *model, const OfflineModelConfig &config,
    FeatureExtractorConfig *feat_config);

// Frames [begin, end) of a stream's encoder output as the decoder's
// (layers, 1, end - begin, hidden) cross-attention keys and values.
std::pair<Ort::Value, Ort::Value> CohereTranscribeCrossAttention(
    OfflineCohereTranscribeModel *model, const EncoderOutputBatch &batch,
    int32_t item, int32_t begin, int32_t end);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_COHERE_TRANSCRIBE_ENCODER_H_
