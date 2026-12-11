// sherpa-onnx/csrc/offline-whisper-encoder.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_OFFLINE_WHISPER_ENCODER_H_
#define SHERPA_ONNX_CSRC_OFFLINE_WHISPER_ENCODER_H_

#include "sherpa-onnx/csrc/offline-stream-encoder.h"
#include "sherpa-onnx/csrc/offline-whisper-model.h"

namespace sherpa_onnx {

// (Audio frames, frames including the silent tail) of a recording that is
// encoded in one call, which must fit the encoder's position table. With
// --encoder.window.seconds a longer recording is kept whole and cut into
// pieces, each with a tail of its own (WhisperPieceTail).
std::pair<int32_t, int32_t> WhisperInputExtent(const OfflineWhisperModel &model,
                                               const OfflineModelConfig &config,
                                               int32_t frames);

// The frames of silence that follow a piece of `frames` frames.
int32_t WhisperPieceTail(const OfflineWhisperModel &model,
                         const OfflineModelConfig &config, int32_t frames);

std::unique_ptr<OfflineStreamEncoder> MakeWhisperStreamEncoder(
    OfflineWhisperModel *model, const OfflineModelConfig &config);

// The cross-attention keys and values of output frames [begin, end) of an
// item, on the decoder's device.
std::pair<Ort::Value, Ort::Value> WhisperCrossAttention(
    OfflineWhisperModel *model, const EncoderOutputBatch &batch, int32_t item,
    int32_t begin, int32_t end);

}  // namespace sherpa_onnx
#endif  // SHERPA_ONNX_CSRC_OFFLINE_WHISPER_ENCODER_H_
