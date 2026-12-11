// sherpa-onnx/csrc/offline-moonshine-encoder.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/offline-moonshine-encoder.h"

#include <algorithm>
#include <array>
#include <memory>
#include <utility>
#include <vector>

namespace sherpa_onnx {

namespace {

// Samples per encoder frame: convolutions of stride 64, 3 and 2.
constexpr int32_t kMoonshineSamplesPerFrame = 384;
constexpr float kMoonshineSampleShiftMs = 1000.0f / 16000;

}  // namespace

std::unique_ptr<OfflineStreamEncoder> MakeMoonshineStreamEncoder(
    std::function<Ort::Value(Ort::Value samples)> encode_samples,
    OrtAllocator *allocator, const OfflineEncoderConfig &config) {
  OfflineEncoderAdapter adapter;
  adapter.allocator = allocator;
  adapter.subsampling_factor = kMoonshineSamplesPerFrame;
  adapter.fixed_feat_dim = 1;
  adapter.batch = false;
  adapter.search_per_window = true;
  adapter.encode = [encode_samples = std::move(encode_samples)](
                       Ort::Value x, Ort::Value lengths) {
    // The encoder takes (1, T) samples, not (1, T, 1).
    auto shape = x.GetTensorTypeAndShapeInfo().GetShape();
    std::array<int64_t, 2> samples_shape = {shape[0], shape[1]};
    auto memory_info =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    Ort::Value samples = Ort::Value::CreateTensor(
        memory_info, x.GetTensorMutableData<float>(), shape[0] * shape[1],
        samples_shape.data(), samples_shape.size());
    Ort::Value states = encode_samples(std::move(samples));
    // One utterance per call: all of its encoder frames are valid.
    lengths.GetTensorMutableData<int64_t>()[0] =
        states.GetTensorTypeAndShapeInfo().GetShape()[1];
    std::vector<Ort::Value> ans;
    ans.reserve(2);
    ans.push_back(std::move(states));
    ans.push_back(std::move(lengths));
    return ans;
  };
  return std::make_unique<OfflineStreamEncoder>(std::move(adapter), config,
                                                kMoonshineSampleShiftMs);
}

Ort::Value MoonshineEncoderStates(OrtAllocator *allocator,
                                  const EncoderOutputBatch &batch, int32_t item,
                                  int32_t begin, int32_t end) {
  const int64_t time = end - begin, dim = batch.Dim();
  std::array<int64_t, 3> shape{1, time, dim};
  auto states = Ort::Value::CreateTensor<float>(allocator, shape.data(), 3);
  std::copy_n(batch.Row(item) + static_cast<size_t>(begin) * dim,
              static_cast<size_t>(time) * dim,
              states.GetTensorMutableData<float>());
  return states;
}

}  // namespace sherpa_onnx
