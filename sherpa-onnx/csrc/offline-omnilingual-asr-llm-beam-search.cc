// sherpa-onnx/csrc/offline-omnilingual-asr-llm-beam-search.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/offline-omnilingual-asr-llm-beam-search.h"

#include <algorithm>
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
  return s == "<pad>" || s == "<unk>" || s == "<s>" || s == "</s>" ||
         s == "<blk>";
}

using Cache = std::pair<Ort::Value, Ort::Value>;

class OmniAsrLlmStepper : public AutoregressiveStepper {
 public:
  OmniAsrLlmStepper(OfflineOmnilingualAsrLlmModel *model,
                    Ort::Value audio_embeds, int64_t lang_id)
      : model_(model),
        audio_embeds_(std::move(audio_embeds)),
        lang_id_(lang_id),
        meta_(model->GetModelMetadata()),
        memory_info_(Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator,
                                                OrtMemTypeDefault)) {}

  std::shared_ptr<void> Initial(std::vector<float> *logits) override {
    auto kv = model_->GetInitialKVCache();
    std::array<int64_t, 2> lang_shape{1, meta_.has_lang_embeddings ? 1 : 0};
    int64_t lang_v = lang_id_;
    Ort::Value lang_ids = Ort::Value::CreateTensor<int64_t>(
        memory_info_, &lang_v, meta_.has_lang_embeddings ? 1 : 0,
        lang_shape.data(), 2);

    std::array<int64_t, 2> tok_shape{1, 1};
    int64_t bos_v = meta_.bos_id;
    Ort::Value token_ids = Ort::Value::CreateTensor<int64_t>(
        memory_info_, &bos_v, 1, tok_shape.data(), 2);

    auto out = model_->ForwardDecoder(
        std::move(audio_embeds_), std::move(lang_ids), std::move(token_ids),
        std::move(kv.first), std::move(kv.second));
    CopyLogits(std::get<0>(out), logits);
    return std::make_shared<Cache>(std::move(std::get<1>(out)),
                                   std::move(std::get<2>(out)));
  }

  std::shared_ptr<void> Step(int32_t last_token, int32_t /*step*/,
                             const std::shared_ptr<void> &cache,
                             std::vector<float> *logits) override {
    auto &prev = *std::static_pointer_cast<Cache>(cache);
    std::array<int64_t, 3> empty_audio_shape{1, 0, meta_.model_dim};
    Ort::Value empty_audio = Ort::Value::CreateTensor<float>(
        model_->Allocator(), empty_audio_shape.data(), 3);

    std::array<int64_t, 2> empty_lang_shape{1, 0};
    Ort::Value empty_lang = Ort::Value::CreateTensor<int64_t>(
        model_->Allocator(), empty_lang_shape.data(), 2);

    std::array<int64_t, 2> tok_shape{1, 1};
    int64_t tok_v = last_token;
    Ort::Value token_ids = Ort::Value::CreateTensor<int64_t>(
        memory_info_, &tok_v, 1, tok_shape.data(), 2);

    auto out = model_->ForwardDecoder(
        std::move(empty_audio), std::move(empty_lang), std::move(token_ids),
        View(&prev.first), View(&prev.second));
    CopyLogits(std::get<0>(out), logits);
    return std::make_shared<Cache>(std::move(std::get<1>(out)),
                                   std::move(std::get<2>(out)));
  }

 private:
  void CopyLogits(const Ort::Value &t, std::vector<float> *out) const {
    auto info = t.GetTensorTypeAndShapeInfo();
    const float *p =
        t.GetTensorData<float>() + info.GetElementCount() - meta_.vocab_size;
    out->assign(p, p + meta_.vocab_size);
  }

  OfflineOmnilingualAsrLlmModel *model_;
  Ort::Value audio_embeds_;
  int64_t lang_id_;
  OfflineOmnilingualAsrLlmModelMetaData meta_;
  Ort::MemoryInfo memory_info_;
};

}  // namespace

OfflineOmnilingualAsrLlmBeamSearch::OfflineOmnilingualAsrLlmBeamSearch(
    OfflineOmnilingualAsrLlmModel *model, const SymbolTable &symbols,
    const FusionConfig &fusion, int32_t width)
    : model_(model),
      search_(symbols,
              {model->GetModelMetadata().vocab_size,
               WordStartMarker::kSentencePieceOrSpace, IsSpecialPiece},
              fusion, width) {}

std::vector<int32_t> OfflineOmnilingualAsrLlmBeamSearch::Decode(
    Ort::Value audio_embeds, int64_t lang_id, int32_t max_tokens) const {
  const auto &meta = model_->GetModelMetadata();
  auto shape = audio_embeds.GetTensorTypeAndShapeInfo().GetShape();
  int32_t prefix_len =
      static_cast<int32_t>(shape[1]) + (meta.has_lang_embeddings ? 3 : 1);
  int32_t limit = std::min<int32_t>(
      max_tokens, std::max<int32_t>(0, meta.max_seq_len - prefix_len));
  OmniAsrLlmStepper stepper(model_, std::move(audio_embeds), lang_id);
  return search_.Decode(&stepper, {meta.eos_id, 0, limit, false});
}

}  // namespace sherpa_onnx
