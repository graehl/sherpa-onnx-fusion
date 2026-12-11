// sherpa-onnx/csrc/offline-cohere-transcribe-encoder.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/offline-cohere-transcribe-encoder.h"

#include <memory>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/offline-cross-attention-rows.h"
#include "sherpa-onnx/csrc/text-utils.h"
#include "sherpa-onnx/csrc/transpose.h"

namespace sherpa_onnx {

namespace {

int64_t CohereDecoderLayers(const OfflineCohereTranscribeModel &model) {
  auto cache = model.GetInitialSelfKVCache();
  return cache.first.GetTensorTypeAndShapeInfo().GetShape()[0];
}

}  // namespace

std::unique_ptr<OfflineStreamEncoder> MakeCohereTranscribeStreamEncoder(
    OfflineCohereTranscribeModel *model, const OfflineModelConfig &config,
    FeatureExtractorConfig *feat_config) {
  OfflineEncoderAdapter adapter;
  adapter.allocator = model->Allocator();
  adapter.subsampling_factor = kCohereSubsamplingFactor;
  // The encoder takes features (1, C, T) and no lengths.
  adapter.batch = false;
  adapter.search_per_window = true;
  adapter.encode = [model](Ort::Value features, Ort::Value lengths) {
    // The keys and values are cut and kept on the host; each piece goes to
    // the decoder's device when it is searched.
    auto kv =
        model->ForwardEncoderOnHost(Transpose12(model->Allocator(), &features));
    auto dims = kv.first.GetTensorTypeAndShapeInfo().GetShape();
    auto rows = PackCrossAttentionRows(model->Allocator(), kv.first, kv.second);
    // One utterance per call: all of its encoder frames are valid.
    lengths.GetTensorMutableData<int64_t>()[0] = dims[2];
    std::vector<Ort::Value> ans;
    ans.reserve(2);
    ans.push_back(std::move(rows));
    ans.push_back(std::move(lengths));
    return ans;
  };
  MoveStreamNormalizationToEncoder(config.encoder, feat_config, &adapter);
  return std::make_unique<OfflineStreamEncoder>(
      std::move(adapter), config.encoder, feat_config->frame_shift_ms);
}

std::pair<Ort::Value, Ort::Value> CohereTranscribeCrossAttention(
    OfflineCohereTranscribeModel *model, const EncoderOutputBatch &batch,
    int32_t item, int32_t begin, int32_t end) {
  auto kv = UnpackCrossAttentionRows(model->Allocator(), batch, item, begin,
                                     end - begin, CohereDecoderLayers(*model));
  return {model->ToDecoderDevice(std::move(kv.first)),
          model->ToDecoderDevice(std::move(kv.second))};
}

}  // namespace sherpa_onnx
