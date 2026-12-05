// sherpa-onnx/csrc/offline-whisper-encoder.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/offline-whisper-encoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/transpose.h"

namespace sherpa_onnx {

std::pair<int32_t, int32_t> WhisperInputExtent(const OfflineWhisperModel &model,
                                               const OfflineModelConfig &config,
                                               int32_t frames) {
  int32_t limit = model.MaxEncoderFrames();
  int32_t tail = config.whisper.tail_paddings;
  if (tail <= 0) tail = model.IsMultiLingual() ? 300 : 50;
  if (!config.encoder.window.Enabled()) {
    const int32_t max_audio =
        model.FixedEncoderFrames() ? limit : limit - std::min(50, limit / 2);
    if (frames > max_audio) {
      SHERPA_ONNX_LOGE(
          "Whisper truncating %d frames to %d; set --encoder.window.seconds "
          "for longer audio",
          frames, max_audio);
      frames = max_audio;
    }
  } else {
    int32_t window = std::lround(config.encoder.window.seconds * 100);
    if (frames > window) {
      // Silence is appended to the recording once, not to each window.
      limit = std::numeric_limits<int32_t>::max();
      tail = std::min(tail, window);
    } else {
      limit = window;
    }
  }
  if (!config.encoder.window.Enabled() && model.FixedEncoderFrames() > 0)
    return {frames, limit};
  return {frames, frames + std::min(tail, limit - frames)};
}

std::unique_ptr<OfflineStreamEncoder> MakeWhisperStreamEncoder(
    OfflineWhisperModel *model, const OfflineModelConfig &config) {
  const auto &options = config.encoder;
  if (options.window.Enabled() && !model->HasPositionOffset())
    throw std::invalid_argument(
        "Whisper stitching requires a position_offset encoder. Convert the "
        "encoder with scripts/whisper/add_global_positions.py");
  if (options.window.Enabled() &&
      (!model->DynamicCrossAttention() ||
       std::lround(options.window.seconds * 100) > model->MaxEncoderFrames())) {
    throw std::invalid_argument(
        "Whisper stitching requires a window within the encoder context and a "
        "decoder with variable cross-attention length");
  }
  OfflineEncoderAdapter adapter;
  adapter.allocator = model->Allocator();
  adapter.normalize = OfflineWhisperModel::NormalizeFeatures;
  adapter.subsampling_factor = 2;
  adapter.fixed_input_frames = model->FixedEncoderFrames();
  adapter.batch = model->CanBatchEncoder();
  adapter.max_batch_size = model->FixedEncoderBatch();
  adapter.batch_equal_lengths = true;
  adapter.input_extent = [model, &config](int32_t n) {
    return WhisperInputExtent(*model, config, n);
  };
  adapter.encode_at = [model](Ort::Value features, Ort::Value lengths,
                              std::vector<int64_t> starts) {
    auto shape = features.GetTensorTypeAndShapeInfo().GetShape();
    if (shape[1] > model->MaxEncoderFrames())
      throw std::invalid_argument(
          "Padded Whisper window exceeds encoder context");
    auto kv = model->ForwardEncoderOnHost(
        Transpose12(model->Allocator(), &features), std::move(starts));
    // [layer, batch, time, state] -> [batch, time, layer * 2 * state].
    auto dims = kv.first.GetTensorTypeAndShapeInfo().GetShape();
    if (dims.size() != 4)
      throw std::runtime_error("Expected rank-four Whisper cross-attention");
    const int64_t layers = dims[0], batch = dims[1], time = dims[2],
                  state = dims[3];
    if (layers != model->DecoderLayers() || batch != shape[0] ||
        time != (shape[1] + 1) / 2 ||
        kv.second.GetTensorTypeAndShapeInfo().GetShape() != dims) {
      throw std::runtime_error(
          "Whisper window encoder requires matching stride-two cross-attention "
          "keys and values");
    }
    const int64_t width = 2 * layers * state;
    std::array<int64_t, 3> packed_shape{batch, time, width};
    auto rows = Ort::Value::CreateTensor<float>(model->Allocator(),
                                                packed_shape.data(), 3);
    auto dst = rows.GetTensorMutableData<float>();
    const auto keys = kv.first.GetTensorData<float>();
    const auto values = kv.second.GetTensorData<float>();
    for (int64_t l = 0; l < layers; ++l) {
      for (int64_t i = 0; i < batch * time; ++i) {
        int64_t offset = (l * batch * time + i) * state;
        auto row = dst + i * width + 2 * l * state;
        std::copy_n(keys + offset, state, row);
        std::copy_n(values + offset, state, row + state);
      }
    }
    auto n = lengths.GetTensorMutableData<int64_t>();
    for (int64_t i = 0; i < batch; ++i) n[i] = (n[i] + 1) / 2;
    std::vector<Ort::Value> result;
    result.push_back(std::move(rows));
    result.push_back(std::move(lengths));
    return result;
  };
  return std::make_unique<OfflineStreamEncoder>(std::move(adapter), options,
                                                10);
}

std::pair<Ort::Value, Ort::Value> TakeWhisperCrossAttention(
    OfflineWhisperModel *model, OfflineStream *stream) {
  int32_t item;
  auto batch = stream->TakeEncoderOutput(&item);
  int64_t time =
      model->DynamicCrossAttention() ? batch->Frames(item) : batch->MaxFrames();
  int64_t width = batch->Dim(), layers = model->DecoderLayers();
  int64_t state = width / (2 * layers);
  std::array<int64_t, 4> shape{layers, 1, time, state};
  auto k = Ort::Value::CreateTensor<float>(model->Allocator(), shape.data(), 4);
  auto v = Ort::Value::CreateTensor<float>(model->Allocator(), shape.data(), 4);
  auto keys = k.GetTensorMutableData<float>();
  auto values = v.GetTensorMutableData<float>();
  for (int64_t l = 0; l < layers; ++l) {
    for (int64_t t = 0; t < time; ++t) {
      auto row = batch->Row(item) + t * width + 2 * l * state;
      int64_t offset = (l * time + t) * state;
      std::copy_n(row, state, keys + offset);
      std::copy_n(row + state, state, values + offset);
    }
  }
  return {model->ToDecoderDevice(std::move(k)),
          model->ToDecoderDevice(std::move(v))};
}

}  // namespace sherpa_onnx
