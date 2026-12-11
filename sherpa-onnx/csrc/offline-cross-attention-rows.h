// sherpa-onnx/csrc/offline-cross-attention-rows.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_OFFLINE_CROSS_ATTENTION_ROWS_H_
#define SHERPA_ONNX_CSRC_OFFLINE_CROSS_ATTENTION_ROWS_H_

#include <cstdint>
#include <utility>

#include "onnxruntime_cxx_api.h"  // NOLINT
#include "sherpa-onnx/csrc/encoder-output.h"

namespace sherpa_onnx {

// An attention encoder-decoder whose encoder emits each decoder layer's
// cross-attention keys and values, (layers, N, T, state) each, keeps them
// on a stream as encoder output rows (N, T, 2 * layers * state): per frame,
// layer 0's key then its value, then layer 1's, and so on. Windows' rows
// are then joined per frame like hidden states (OfflineStreamEncoder).
// Where the keys and values are affine in the encoder's last hidden state
// (Whisper), a weighted average of rows is the projection of the averaged
// hidden state; where a key is normalized (Cohere Transcribe) it is not,
// and each frame should come from one window.

// Packs host tensors `keys` and `values` into rows. Throws
// std::runtime_error unless both are rank four of one shape.
Ort::Value PackCrossAttentionRows(OrtAllocator *allocator,
                                  const Ort::Value &keys,
                                  const Ort::Value &values);

// Unpacks `time` rows of `item`, from row `begin`, into keys and values of
// shape (layers, 1, time, state). begin + time may exceed the item's frames
// up to batch.MaxFrames(), for a decoder that takes a fixed length.
std::pair<Ort::Value, Ort::Value> UnpackCrossAttentionRows(
    OrtAllocator *allocator, const EncoderOutputBatch &batch, int32_t item,
    int64_t begin, int64_t time, int64_t layers);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_CROSS_ATTENTION_ROWS_H_
