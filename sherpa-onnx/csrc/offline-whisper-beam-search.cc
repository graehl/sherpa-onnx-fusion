// sherpa-onnx/csrc/offline-whisper-beam-search.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/offline-whisper-beam-search.h"

#include <algorithm>
#include <array>
#include <memory>
#include <utility>

#include "sherpa-onnx/csrc/onnx-utils.h"

namespace sherpa_onnx {
namespace {

using Cache = std::pair<Ort::Value, Ort::Value>;

class WhisperStepper : public AutoregressiveStepper {
 public:
  WhisperStepper(OfflineWhisperModel *model,
                 OfflineWhisperModel::DecoderOutput initial, int64_t prompt,
                 int32_t eot)
      : model_(model),
        initial_(std::move(initial)),
        prompt_(prompt),
        eot_(eot) {}

  std::shared_ptr<void> Initial(std::vector<float> *logits) override {
    CopyLastLogits(std::get<0>(initial_), logits);
    return std::make_shared<Cache>(std::move(std::get<1>(initial_)),
                                   std::move(std::get<2>(initial_)));
  }

  std::shared_ptr<void> Step(int32_t last_token, int32_t step,
                             const std::shared_ptr<void> &cache,
                             std::vector<float> *logits) override {
    auto &prev = *std::static_pointer_cast<Cache>(cache);
    std::array<int64_t, 2> shape{1, 1};
    auto token =
        Ort::Value::CreateTensor<int64_t>(model_->Allocator(), shape.data(), 2);
    auto offset =
        Ort::Value::CreateTensor<int64_t>(model_->Allocator(), shape.data(), 1);
    *token.GetTensorMutableData<int64_t>() = last_token;
    *offset.GetTensorMutableData<int64_t>() = prompt_ + step - 1;
    auto out =
        model_->ForwardDecoder(std::move(token), View(&prev.first),
                               View(&prev.second), View(&std::get<3>(initial_)),
                               View(&std::get<4>(initial_)), std::move(offset));
    CopyLastLogits(std::get<0>(out), logits);
    return std::make_shared<Cache>(std::move(std::get<1>(out)),
                                   std::move(std::get<2>(out)));
  }

 private:
  void CopyLastLogits(const Ort::Value &t, std::vector<float> *out) const {
    auto info = t.GetTensorTypeAndShapeInfo();
    const float *p = t.GetTensorData<float>() + info.GetElementCount() -
                     info.GetShape().back();
    // In text mode only regular tokens [0, eot) and EOT are legal.
    out->assign(p, p + eot_ + 1);
  }

  OfflineWhisperModel *model_;
  OfflineWhisperModel::DecoderOutput initial_;
  int64_t prompt_;
  int32_t eot_;
};

}  // namespace

OfflineWhisperBeamSearch::OfflineWhisperBeamSearch(OfflineWhisperModel *model,
                                                   const SymbolTable &symbols,
                                                   const FusionConfig &fusion,
                                                   int32_t width)
    : model_(model),
      search_(symbols, {model->EOT(), WordStartMarker::kAsciiSpace, nullptr},
              fusion, width) {}

std::vector<int32_t> OfflineWhisperBeamSearch::Decode(
    OfflineWhisperModel::DecoderOutput initial, int32_t limit,
    int32_t min_tokens) const {
  const int32_t eot = model_->EOT();
  const int64_t prompt = *std::get<5>(initial).GetTensorData<int64_t>();
  limit = std::min<int32_t>(limit, model_->TextCtx() - prompt);
  WhisperStepper stepper(model_, std::move(initial), prompt, eot);
  return search_.Decode(&stepper, {eot, eot, limit, false, min_tokens});
}

}  // namespace sherpa_onnx
