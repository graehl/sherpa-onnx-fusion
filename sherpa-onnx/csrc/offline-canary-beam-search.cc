// sherpa-onnx/csrc/offline-canary-beam-search.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/offline-canary-beam-search.h"

#include <array>
#include <memory>
#include <string>
#include <utility>

#include "sherpa-onnx/csrc/onnx-utils.h"

namespace sherpa_onnx {
namespace {

bool IsSpecialPiece(int32_t, const std::string &s) {
  if (s.empty()) return true;
  if (s.size() >= 4 && s[0] == '<' && s[1] == '|' && s[s.size() - 2] == '|' &&
      s.back() == '>') {
    return true;
  }
  return s == "<pad>" || s == "<unk>" || s == "<s>" || s == "</s>";
}

using Cache = std::vector<Ort::Value>;

class CanaryStepper : public AutoregressiveStepper {
 public:
  CanaryStepper(OfflineCanaryModel *model, Ort::Value initial_logits,
                std::vector<Ort::Value> initial_states, Ort::Value enc_states,
                Ort::Value enc_mask, int32_t prompt_len, int32_t vocab_size)
      : model_(model),
        initial_logits_(std::move(initial_logits)),
        initial_states_(std::move(initial_states)),
        enc_states_(std::move(enc_states)),
        enc_mask_(std::move(enc_mask)),
        prompt_len_(prompt_len),
        vocab_size_(vocab_size),
        memory_info_(Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator,
                                                OrtMemTypeDefault)) {}

  std::shared_ptr<void> Initial(std::vector<float> *logits) override {
    CopyLogits(initial_logits_, logits);
    return std::make_shared<Cache>(std::move(initial_states_));
  }

  std::shared_ptr<void> Step(int32_t last_token, int32_t step,
                             const std::shared_ptr<void> &cache,
                             std::vector<float> *logits) override {
    auto &prev = *std::static_pointer_cast<Cache>(cache);
    std::vector<Ort::Value> state_views;
    state_views.reserve(prev.size());
    for (auto &s : prev) state_views.push_back(View(&s));

    std::array<int64_t, 2> shape{1, 2};
    std::array<int32_t, 2> token_pos{last_token, prompt_len_ + step - 1};
    Ort::Value decoder_input =
        Ort::Value::CreateTensor(memory_info_, token_pos.data(),
                                 token_pos.size(), shape.data(), shape.size());

    auto out =
        model_->ForwardDecoder(std::move(decoder_input), std::move(state_views),
                               View(&enc_states_), View(&enc_mask_));
    CopyLogits(out.first, logits);
    return std::make_shared<Cache>(std::move(out.second));
  }

 private:
  void CopyLogits(const Ort::Value &t, std::vector<float> *out) const {
    const float *p = t.GetTensorData<float>();
    out->assign(p, p + vocab_size_);
  }

  OfflineCanaryModel *model_;
  Ort::Value initial_logits_;
  std::vector<Ort::Value> initial_states_;
  Ort::Value enc_states_;
  Ort::Value enc_mask_;
  int32_t prompt_len_;
  int32_t vocab_size_;
  Ort::MemoryInfo memory_info_;
};

}  // namespace

OfflineCanaryBeamSearch::OfflineCanaryBeamSearch(OfflineCanaryModel *model,
                                                 const SymbolTable &symbols,
                                                 const FusionConfig &fusion,
                                                 int32_t width)
    : model_(model),
      search_(symbols,
              {model->GetModelMetadata().vocab_size,
               WordStartMarker::kSentencePieceOrSpace, IsSpecialPiece},
              fusion, width) {}

std::vector<int32_t> OfflineCanaryBeamSearch::Decode(
    Ort::Value initial_logits, std::vector<Ort::Value> initial_states,
    Ort::Value enc_states, Ort::Value enc_mask, int32_t prompt_len, int32_t eos,
    int32_t limit, bool has_signal) const {
  const int32_t vocab_size = model_->GetModelMetadata().vocab_size;
  CanaryStepper stepper(model_, std::move(initial_logits),
                        std::move(initial_states), std::move(enc_states),
                        std::move(enc_mask), prompt_len, vocab_size);
  return search_.Decode(&stepper, {eos, 0, limit, has_signal});
}

}  // namespace sherpa_onnx
