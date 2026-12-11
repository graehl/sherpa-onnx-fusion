// sherpa-onnx/csrc/offline-cross-attention-rows.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/offline-cross-attention-rows.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

namespace sherpa_onnx {

Ort::Value PackCrossAttentionRows(OrtAllocator *allocator,
                                  const Ort::Value &keys,
                                  const Ort::Value &values) {
  auto dims = keys.GetTensorTypeAndShapeInfo().GetShape();
  if (dims.size() != 4 ||
      values.GetTensorTypeAndShapeInfo().GetShape() != dims) {
    throw std::runtime_error(
        "Expected cross-attention keys and values of one rank-four shape");
  }
  const int64_t layers = dims[0], batch = dims[1], time = dims[2],
                state = dims[3];
  const int64_t width = 2 * layers * state;
  std::array<int64_t, 3> shape{batch, time, width};
  auto rows = Ort::Value::CreateTensor<float>(allocator, shape.data(), 3);
  float *dst = rows.GetTensorMutableData<float>();
  const float *k = keys.GetTensorData<float>();
  const float *v = values.GetTensorData<float>();
  for (int64_t l = 0; l < layers; ++l) {
    for (int64_t i = 0; i < batch * time; ++i) {
      const int64_t offset = (l * batch * time + i) * state;
      float *row = dst + i * width + 2 * l * state;
      std::copy_n(k + offset, state, row);
      std::copy_n(v + offset, state, row + state);
    }
  }
  return rows;
}

std::pair<Ort::Value, Ort::Value> UnpackCrossAttentionRows(
    OrtAllocator *allocator, const EncoderOutputBatch &batch, int32_t item,
    int64_t begin, int64_t time, int64_t layers) {
  const int64_t width = batch.Dim();
  if (layers <= 0 || width % (2 * layers) != 0 || begin < 0 || time < 0 ||
      begin + time > batch.MaxFrames()) {
    throw std::runtime_error(
        "Encoder output rows do not hold this decoder's cross-attention");
  }
  const int64_t state = width / (2 * layers);
  std::array<int64_t, 4> shape{layers, 1, time, state};
  auto k = Ort::Value::CreateTensor<float>(allocator, shape.data(), 4);
  auto v = Ort::Value::CreateTensor<float>(allocator, shape.data(), 4);
  float *keys = k.GetTensorMutableData<float>();
  float *values = v.GetTensorMutableData<float>();
  for (int64_t l = 0; l < layers; ++l) {
    for (int64_t t = 0; t < time; ++t) {
      const float *row = batch.Row(item) + (begin + t) * width + 2 * l * state;
      const int64_t offset = (l * time + t) * state;
      std::copy_n(row, state, keys + offset);
      std::copy_n(row + state, state, values + offset);
    }
  }
  return {std::move(k), std::move(v)};
}

}  // namespace sherpa_onnx
