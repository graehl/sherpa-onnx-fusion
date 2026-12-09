// sherpa-onnx/csrc/offline-cohere-transcribe-beam-search.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/offline-cohere-transcribe-beam-search.h"

#include <algorithm>
#include <array>
#include <memory>
#include <string>
#include <utility>

#include "sherpa-onnx/csrc/onnx-utils.h"

namespace sherpa_onnx {
namespace {

using Cache = std::pair<Ort::Value, Ort::Value>;

class CohereStepper : public AutoregressiveStepper {
 public:
  CohereStepper(OfflineCohereTranscribeModel *model, Ort::Value cross_k,
                Ort::Value cross_v, const std::vector<int64_t> &prompt)
      : model_(model),
        cross_k_(std::move(cross_k)),
        cross_v_(std::move(cross_v)),
        prompt_(prompt),
        vocab_size_(model->VocabSize()),
        memory_info_(Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator,
                                                OrtMemTypeDefault)) {}

  std::shared_ptr<void> Initial(std::vector<float> *logits) override {
    std::array<int64_t, 2> token_shape{1, static_cast<int64_t>(prompt_.size())};
    Ort::Value init_tokens = Ort::Value::CreateTensor(
        memory_info_, const_cast<int64_t *>(prompt_.data()), prompt_.size(),
        token_shape.data(), token_shape.size());
    int64_t init_offset_v = 0;
    Ort::Value init_offset = Ort::Value::CreateTensor<int64_t>(
        memory_info_, &init_offset_v, 1, nullptr, 0);
    auto init_kv = model_->GetInitialSelfKVCache();
    auto out =
        model_->ForwardDecoder(std::move(init_tokens), std::move(init_kv.first),
                               std::move(init_kv.second), View(&cross_k_),
                               View(&cross_v_), std::move(init_offset));
    CopyLastLogits(std::get<0>(out), logits);
    return std::make_shared<Cache>(std::move(std::get<1>(out)),
                                   std::move(std::get<2>(out)));
  }

  std::shared_ptr<void> Step(int32_t last_token, int32_t step,
                             const std::shared_ptr<void> &cache,
                             std::vector<float> *logits) override {
    auto &prev = *std::static_pointer_cast<Cache>(cache);
    std::array<int64_t, 2> step_shape{1, 1};
    int64_t tok_v = last_token;
    int64_t off_v = static_cast<int64_t>(prompt_.size()) + step - 1;
    auto token = Ort::Value::CreateTensor<int64_t>(memory_info_, &tok_v, 1,
                                                   step_shape.data(), 2);
    auto offset =
        Ort::Value::CreateTensor<int64_t>(memory_info_, &off_v, 1, nullptr, 0);
    auto out = model_->ForwardDecoder(std::move(token), View(&prev.first),
                                      View(&prev.second), View(&cross_k_),
                                      View(&cross_v_), std::move(offset));
    CopyLastLogits(std::get<0>(out), logits);
    return std::make_shared<Cache>(std::move(std::get<1>(out)),
                                   std::move(std::get<2>(out)));
  }

 private:
  void CopyLastLogits(const Ort::Value &t, std::vector<float> *out) const {
    auto info = t.GetTensorTypeAndShapeInfo();
    const float *p =
        t.GetTensorData<float>() + info.GetElementCount() - vocab_size_;
    out->assign(p, p + vocab_size_);
  }

  OfflineCohereTranscribeModel *model_;
  Ort::Value cross_k_;
  Ort::Value cross_v_;
  const std::vector<int64_t> &prompt_;
  int32_t vocab_size_;
  Ort::MemoryInfo memory_info_;
};

}  // namespace

OfflineCohereTranscribeBeamSearch::OfflineCohereTranscribeBeamSearch(
    OfflineCohereTranscribeModel *model, const SymbolTable &symbols,
    const FusionConfig &fusion, int32_t width)
    : model_(model),
      search_(symbols,
              {model->VocabSize(), WordStartMarker::kSentencePieceOrSpace,
               IsDefaultSpecialPiece},
              fusion, width) {}

std::vector<OfflineCohereTranscribeDecoderResult>
OfflineCohereTranscribeBeamSearch::Decode(Ort::Value cross_k,
                                          Ort::Value cross_v,
                                          const std::vector<int64_t> &prompt,
                                          int32_t eos,
                                          int32_t num_feature_frames) {
  int32_t limit = std::max<int32_t>(
      32, static_cast<int32_t>(num_feature_frames / 100.0 * 12));
  return DecodeWithBounds(std::move(cross_k), std::move(cross_v), prompt, eos,
                          limit, /*min_tokens=*/0);
}

std::vector<OfflineCohereTranscribeDecoderResult>
OfflineCohereTranscribeBeamSearch::DecodeWithBounds(
    Ort::Value cross_k, Ort::Value cross_v, const std::vector<int64_t> &prompt,
    int32_t eos, int32_t max_tokens, int32_t min_tokens) {
  int32_t limit = std::min<int32_t>(
      max_tokens, model_->GetMaxSeqLen() - static_cast<int32_t>(prompt.size()));
  CohereStepper stepper(model_, std::move(cross_k), std::move(cross_v), prompt);
  std::vector<OfflineCohereTranscribeDecoderResult> ans(1);
  ans[0].tokens = search_.Decode(&stepper, {eos, 0, limit, false, min_tokens});
  return ans;
}

}  // namespace sherpa_onnx
