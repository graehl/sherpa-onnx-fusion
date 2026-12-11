// sherpa-onnx/csrc/offline-moonshine-encoder.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_OFFLINE_MOONSHINE_ENCODER_H_
#define SHERPA_ONNX_CSRC_OFFLINE_MOONSHINE_ENCODER_H_

#include <functional>
#include <memory>

#include "onnxruntime_cxx_api.h"  // NOLINT
#include "sherpa-onnx/csrc/offline-encoder-window.h"
#include "sherpa-onnx/csrc/offline-stream-encoder.h"

namespace sherpa_onnx {

// A Moonshine encoder (either generation) as an OfflineStreamEncoder, for
// --encoder.window.*: `encode_samples` maps waveform samples (1, T) to
// encoder states (1, T', D). The decoder loses its place in joined windows,
// so a long utterance is cut into pieces that are encoded and searched
// separately (OfflineEncoderAdapter::search_per_window); cuts are on a
// multiple of the convolutional front end's stride (384 samples, 24 ms). The
// encoder takes one unpadded utterance per call, so --encoder.lengths and
// --encoder.pad-to are an error.
std::unique_ptr<OfflineStreamEncoder> MakeMoonshineStreamEncoder(
    std::function<Ort::Value(Ort::Value samples)> encode_samples,
    OrtAllocator *allocator, const OfflineEncoderConfig &config);

// Frames [begin, end) of a stream's encoder output as the decoder's
// (1, end - begin, D) encoder states.
Ort::Value MoonshineEncoderStates(OrtAllocator *allocator,
                                  const EncoderOutputBatch &batch, int32_t item,
                                  int32_t begin, int32_t end);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_MOONSHINE_ENCODER_H_
