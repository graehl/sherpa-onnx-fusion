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
#include "sherpa-onnx/csrc/offline-cross-attention-rows.h"
#include "sherpa-onnx/csrc/transpose.h"

namespace sherpa_onnx {

namespace {

int32_t TailFrames(const OfflineWhisperModel &model,
                   const OfflineModelConfig &config) {
  int32_t tail = config.whisper.tail_paddings;
  return tail > 0 ? tail : model.IsMultiLingual() ? 300 : 50;
}

}  // namespace

std::pair<int32_t, int32_t> WhisperInputExtent(const OfflineWhisperModel &model,
                                               const OfflineModelConfig &config,
                                               int32_t frames) {
  int32_t limit = model.MaxEncoderFrames();
  int32_t tail = TailFrames(model, config);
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
    // A longer recording is cut into pieces, which get their own tails.
    if (frames > window) return {frames, frames};
    limit = window;
  }
  if (!config.encoder.window.Enabled() && model.FixedEncoderFrames() > 0)
    return {frames, limit};
  return {frames, frames + std::min(tail, limit - frames)};
}

int32_t WhisperPieceTail(const OfflineWhisperModel &model,
                         const OfflineModelConfig &config, int32_t frames) {
  return std::max(0, std::min(TailFrames(model, config),
                              model.MaxEncoderFrames() - frames));
}

std::unique_ptr<OfflineStreamEncoder> MakeWhisperStreamEncoder(
    OfflineWhisperModel *model, const OfflineModelConfig &config) {
  const auto &options = config.encoder;
  if (options.window.Enabled() &&
      (!model->DynamicCrossAttention() ||
       std::lround(options.window.seconds * 100) > model->MaxEncoderFrames())) {
    throw std::invalid_argument(
        "Whisper --encoder.window.seconds requires a window within the encoder "
        "context and a decoder with variable cross-attention length");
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
  // Whisper's decoder does not follow joined windows, even with absolute
  // positions on the encoder input: it stops after the first window or
  // repeats one. A long recording is cut into pieces, each encoded from
  // position zero with its own silent tail and searched on its own.
  adapter.search_per_window = true;
  adapter.piece_tail = [model, &config](int32_t n) {
    return WhisperPieceTail(*model, config, n);
  };
  adapter.encode = [model](Ort::Value features, Ort::Value lengths) {
    auto shape = features.GetTensorTypeAndShapeInfo().GetShape();
    if (shape[1] > model->MaxEncoderFrames())
      throw std::invalid_argument(
          "Padded Whisper window exceeds encoder context");
    auto kv = model->ForwardEncoderOnHost(
        Transpose12(model->Allocator(), &features), {});
    // [layer, batch, time, state] -> [batch, time, layer * 2 * state].
    auto dims = kv.first.GetTensorTypeAndShapeInfo().GetShape();
    if (dims.size() != 4)
      throw std::runtime_error("Expected rank-four Whisper cross-attention");
    const int64_t layers = dims[0], batch = dims[1], time = dims[2];
    if (layers != model->DecoderLayers() || batch != shape[0] ||
        time != (shape[1] + 1) / 2 ||
        kv.second.GetTensorTypeAndShapeInfo().GetShape() != dims) {
      throw std::runtime_error(
          "Whisper window encoder requires matching stride-two cross-attention "
          "keys and values");
    }
    auto rows = PackCrossAttentionRows(model->Allocator(), kv.first, kv.second);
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

std::pair<Ort::Value, Ort::Value> WhisperCrossAttention(
    OfflineWhisperModel *model, const EncoderOutputBatch &batch, int32_t item,
    int32_t begin, int32_t end) {
  // A decoder with a fixed cross-attention length takes the padding too;
  // its item is never cut.
  int64_t time =
      model->DynamicCrossAttention() ? end - begin : batch.MaxFrames() - begin;
  auto kv = UnpackCrossAttentionRows(model->Allocator(), batch, item, begin,
                                     time, model->DecoderLayers());
  return {model->ToDecoderDevice(std::move(kv.first)),
          model->ToDecoderDevice(std::move(kv.second))};
}

}  // namespace sherpa_onnx
