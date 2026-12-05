// sherpa-onnx/csrc/offline-whisper-encoder.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_OFFLINE_WHISPER_ENCODER_H_
#define SHERPA_ONNX_CSRC_OFFLINE_WHISPER_ENCODER_H_

#include "sherpa-onnx/csrc/offline-stream-encoder.h"
#include "sherpa-onnx/csrc/offline-whisper-model.h"

namespace sherpa_onnx {

// (Audio frames, frames including the EOT tail). A windowed decode keeps
// all of the recording. A single encoder call must fit its position table.
std::pair<int32_t, int32_t> WhisperInputExtent(const OfflineWhisperModel &model,
                                               const OfflineModelConfig &config,
                                               int32_t frames);

std::unique_ptr<OfflineStreamEncoder> MakeWhisperStreamEncoder(
    OfflineWhisperModel *model, const OfflineModelConfig &config);

std::pair<Ort::Value, Ort::Value> TakeWhisperCrossAttention(
    OfflineWhisperModel *model, OfflineStream *stream);

}  // namespace sherpa_onnx
#endif  // SHERPA_ONNX_CSRC_OFFLINE_WHISPER_ENCODER_H_
