// sherpa-onnx/csrc/offline-cohere-transcribe-beam-search.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/offline-cohere-transcribe-beam-search.h"

#include <algorithm>
#include <array>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/onnx-utils.h"

namespace sherpa_onnx {
namespace {

// The self-attention caches one decoder run returned, each
// [layers, rows, heads, max_seq_len, head_dim].
struct RunCaches {
  Ort::Value k{nullptr};
  Ort::Value v{nullptr};
};

// A hypothesis's cache: one row of a run's caches. The run's caches live
// while any hypothesis refers to one of their rows.
struct Cache {
  std::shared_ptr<RunCaches> run;
  int64_t row = 0;
};

class CohereStepper : public AutoregressiveStepper {
 public:
  CohereStepper(OfflineCohereTranscribeModel *model, Ort::Value cross_k,
                Ort::Value cross_v, const std::vector<int64_t> &prompt,
                bool internal_lm)
      : model_(model),
        cross_k_(std::move(cross_k)),
        cross_v_(std::move(cross_v)),
        prompt_(prompt),
        vocab_size_(model->VocabSize()),
        batches_(model->DecoderBatches()),
        internal_lm_(internal_lm),
        memory_info_(Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator,
                                                OrtMemTypeDefault)) {}

  void Start(AutoregressiveStepResult *result) override {
    std::array<int64_t, 2> token_shape{1, static_cast<int64_t>(prompt_.size())};
    Ort::Value tokens = Ort::Value::CreateTensor(
        memory_info_, const_cast<int64_t *>(prompt_.data()), prompt_.size(),
        token_shape.data(), token_shape.size());
    auto init_kv = model_->GetInitialSelfKVCache();
    Run(std::move(tokens), std::move(init_kv.first), std::move(init_kv.second),
        0, result, 1);
  }

  void StepBatch(int32_t step, const std::vector<AutoregressiveStepItem> &items,
                 std::vector<AutoregressiveStepResult> *results) override {
    results->resize(items.size());
    const int64_t offset = static_cast<int64_t>(prompt_.size()) + step - 1;
    if (batches_ && items.size() > 1) {
      const auto rows = static_cast<int64_t>(items.size());
      std::vector<int64_t> tokens(items.size());
      for (size_t i = 0; i < items.size(); ++i) tokens[i] = items[i].last_token;
      std::array<int64_t, 2> token_shape{rows, 1};
      Run(Ort::Value::CreateTensor<int64_t>(memory_info_, tokens.data(),
                                            tokens.size(), token_shape.data(),
                                            token_shape.size()),
          Gather(items, offset, /*keys=*/true),
          Gather(items, offset, /*keys=*/false), offset, results->data(), rows);
      return;
    }
    // One run per hypothesis: its cache row is passed without a copy when
    // its run had that row alone.
    for (size_t i = 0; i < items.size(); ++i) {
      int64_t token = items[i].last_token;
      std::array<int64_t, 2> token_shape{1, 1};
      auto &prev = *std::static_pointer_cast<Cache>(items[i].cache);
      const bool alone = Rows(prev.run->k) == 1;
      Run(Ort::Value::CreateTensor<int64_t>(
              memory_info_, &token, 1, token_shape.data(), token_shape.size()),
          alone ? View(&prev.run->k) : Gather({items[i]}, offset, true),
          alone ? View(&prev.run->v) : Gather({items[i]}, offset, false),
          offset, &(*results)[i], 1);
    }
  }

  std::shared_ptr<void> Initial(std::vector<float> *logits) override {
    AutoregressiveStepResult result;
    Start(&result);
    *logits = std::move(result.logits);
    return result.cache;
  }

  std::shared_ptr<void> Step(int32_t last_token, int32_t step,
                             const std::shared_ptr<void> &cache,
                             std::vector<float> *logits) override {
    std::vector<AutoregressiveStepResult> results;
    StepBatch(step, {{last_token, cache}}, &results);
    *logits = std::move(results[0].logits);
    return results[0].cache;
  }

 private:
  static int64_t Rows(const Ort::Value &cache) {
    return cache.GetTensorTypeAndShapeInfo().GetShape()[1];
  }

  // The items' cache rows in one tensor, for a step at `offset`. Only the
  // first `offset` positions of a row hold anything the decoder reads.
  Ort::Value Gather(const std::vector<AutoregressiveStepItem> &items,
                    int64_t offset, bool keys) const {
    auto first = std::static_pointer_cast<Cache>(items[0].cache);
    auto shape = (keys ? first->run->k : first->run->v)
                     .GetTensorTypeAndShapeInfo()
                     .GetShape();
    const int64_t layers = shape[0], heads = shape[2], length = shape[3],
                  dim = shape[4];
    const auto rows = static_cast<int64_t>(items.size());
    shape[1] = rows;
    Ort::Value out = Ort::Value::CreateTensor<float>(
        model_->Allocator(), shape.data(), shape.size());
    float *to = out.GetTensorMutableData<float>();
    for (int64_t i = 0; i < rows; ++i) {
      auto &cache = *std::static_pointer_cast<Cache>(items[i].cache);
      const Ort::Value &from_value = keys ? cache.run->k : cache.run->v;
      const int64_t from_rows = Rows(from_value);
      const float *from = from_value.GetTensorData<float>();
      for (int64_t layer = 0; layer < layers; ++layer) {
        for (int64_t head = 0; head < heads; ++head) {
          std::copy_n(from + ((layer * from_rows + cache.row) * heads + head) *
                                 length * dim,
                      offset * dim,
                      to + ((layer * rows + i) * heads + head) * length * dim);
        }
      }
    }
    return out;
  }

  // Runs the decoder and writes results[0, rows): each row's logits at the
  // last token position, and its cache.
  void Run(Ort::Value tokens, Ort::Value self_k, Ort::Value self_v,
           int64_t offset, AutoregressiveStepResult *results, int64_t rows) {
    auto out = model_->RunDecoder(
        std::move(tokens), std::move(self_k), std::move(self_v),
        View(&cross_k_), View(&cross_v_),
        Ort::Value::CreateTensor<int64_t>(memory_info_, &offset, 1, nullptr, 0),
        internal_lm_);
    auto run = std::make_shared<RunCaches>();
    run->k = std::move(out[1]);
    run->v = std::move(out[2]);
    for (int64_t i = 0; i < rows; ++i) {
      CopyLastLogits(out[0], i, rows, &results[i].logits);
      if (out.size() > 3) {
        CopyLastLogits(out[3], i, rows, &results[i].internal_lm_logits);
      }
      results[i].cache = std::make_shared<Cache>(Cache{run, i});
    }
  }

  // Row `row` of [rows, positions, vocab] at its last position.
  void CopyLastLogits(const Ort::Value &t, int64_t row, int64_t rows,
                      std::vector<float> *out) const {
    const int64_t per_row =
        static_cast<int64_t>(t.GetTensorTypeAndShapeInfo().GetElementCount()) /
        rows;
    const float *p =
        t.GetTensorData<float>() + (row + 1) * per_row - vocab_size_;
    out->assign(p, p + vocab_size_);
  }

  OfflineCohereTranscribeModel *model_;
  Ort::Value cross_k_;
  Ort::Value cross_v_;
  const std::vector<int64_t> &prompt_;
  int32_t vocab_size_;
  bool batches_;
  bool internal_lm_;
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
              fusion, width),
      internal_lm_(fusion.internal_lm_weight != 0) {}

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
  CohereStepper stepper(model_, std::move(cross_k), std::move(cross_v), prompt,
                        internal_lm_);
  std::vector<OfflineCohereTranscribeDecoderResult> ans(1);
  ans[0].tokens = search_.Decode(&stepper, {eos, 0, limit, false, min_tokens});
  return ans;
}

}  // namespace sherpa_onnx
