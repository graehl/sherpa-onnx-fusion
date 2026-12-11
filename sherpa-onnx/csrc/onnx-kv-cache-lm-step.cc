// sherpa-onnx/csrc/onnx-kv-cache-lm-step.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/onnx-kv-cache-lm-step.h"

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "onnxruntime_cxx_api.h"  // NOLINT
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/session.h"

namespace sherpa_onnx {

namespace {

const char kWho[] = "onnx-kv scorer: ";

class OnnxKvCacheLmStep : public RecurrentLmStep {
 public:
  OnnxKvCacheLmStep(const CommonScorerOptions &common, int32_t typical_length)
      : env_(ORT_LOGGING_LEVEL_ERROR),
        session_options_(GetSessionOptionsImpl(
            common.num_threads, common.provider.provider, &common.provider)),
        typical_length_(typical_length) {
    auto model = ReadFile(common.model);
    if (model.empty()) {
      throw std::runtime_error(std::string(kWho) + "cannot read model '" +
                               common.model + "'");
    }
    session_ = std::make_unique<Ort::Session>(env_, model.data(), model.size(),
                                              session_options_);
    GetInputNames(session_.get(), &input_names_, &input_names_ptr_);
    GetOutputNames(session_.get(), &output_names_, &output_names_ptr_);
    if (input_names_.size() < 2 ||
        output_names_.size() != input_names_.size()) {
      throw std::runtime_error(
          std::string(kWho) +
          "expected inputs (units, states...) and outputs (log "
          "probabilities, states...) in '" +
          common.model + "'");
    }
    for (size_t k = 1; k != input_names_.size(); ++k) {
      auto shape = session_->GetInputTypeInfo(k)
                       .GetTensorTypeAndShapeInfo()
                       .GetShape();  // [layers, batch, time, ...]
      bool ok = shape.size() >= 3 && shape[0] > 0 && shape[2] < 0;
      for (size_t d = 3; ok && d < shape.size(); ++d) ok = shape[d] > 0;
      if (!ok) {
        throw std::runtime_error(
            std::string(kWho) + "state input '" + input_names_[k] +
            "' is not [layers, batch, time, ...] with a dynamic time in '" +
            common.model + "'");
      }
      StateShape s;
      s.dims = shape;
      for (size_t d = 3; d < shape.size(); ++d) s.position *= shape[d];
      shapes_.push_back(std::move(s));
    }
    auto shape = session_->GetOutputTypeInfo(0)
                     .GetTensorTypeAndShapeInfo()
                     .GetShape();  // [batch, vocab]
    if (shape.size() != 2 || shape[1] <= 0) {
      throw std::runtime_error(std::string(kWho) +
                               "first output is not [batch, vocab] in '" +
                               common.model + "'");
    }
    vocab_size_ = static_cast<int32_t>(shape[1]);
  }

  int32_t VocabSize() const override { return vocab_size_; }

  size_t ItemBytes() const override {
    size_t position_floats = 0;
    for (const StateShape &s : shapes_) {
      position_floats += static_cast<size_t>(s.dims[0] * s.position);
    }
    // Gathered parent states in, new states and log probabilities out, at
    // the typical time.
    return sizeof(int64_t) +
           (2 * position_floats * static_cast<size_t>(typical_length_) +
            static_cast<size_t>(vocab_size_)) *
               sizeof(float);
  }

  std::shared_ptr<const Result> Run(
      const std::vector<int64_t> &units,
      const std::vector<Parent> &parents) const override {
    auto result = std::make_shared<StepResult>();
    result->vocab_size = vocab_size_;
    result->where.resize(units.size());

    // Items by their parents' time: a run's states have one shape.
    std::map<int64_t, std::vector<int32_t>> by_time;
    for (size_t i = 0; i != parents.size(); ++i) {
      by_time[TimeOf(parents[i])].push_back(static_cast<int32_t>(i));
    }
    result->runs.reserve(by_time.size());
    for (const auto &entry : by_time) {
      const std::vector<int32_t> &items = entry.second;
      const int32_t run = static_cast<int32_t>(result->runs.size());
      result->runs.push_back(RunOnce(entry.first, items, units, parents));
      for (size_t row = 0; row != items.size(); ++row) {
        result->where[items[row]] = {run, static_cast<int32_t>(row)};
      }
    }
    return result;
  }

 private:
  struct StateShape {
    std::vector<int64_t> dims;  // as the model declares: batch and time < 0
    int64_t position = 1;       // floats of one layer's one position
  };

  // One model run: log probabilities [rows, vocab], then each state
  // [layers, rows, time, ...].
  struct ModelRun {
    std::vector<Ort::Value> values;
    int64_t time = 0;  // of its output states
    const float *log_probs = nullptr;
  };

  // A Run's model runs, and each item's (run, row).
  struct StepResult : public Result {
    std::vector<ModelRun> runs;
    std::vector<std::pair<int32_t, int32_t>> where;
    int32_t vocab_size = 0;

    const float *LogProbs(int32_t item) const override {
      return runs[where[item].first].log_probs +
             static_cast<size_t>(where[item].second) * vocab_size;
    }
  };

  // The model run holding a parent's states, and its row there.
  static const ModelRun &RunOf(const Parent &parent, int32_t *row) {
    const auto *result = static_cast<const StepResult *>(parent.result);
    *row = result->where[parent.item].second;
    return result->runs[result->where[parent.item].first];
  }

  static int64_t TimeOf(const Parent &parent) {
    if (parent.result == nullptr) return 0;
    int32_t row = 0;
    return RunOf(parent, &row).time;
  }

  // One model run for `items`, whose parents all have states of `time`.
  ModelRun RunOnce(int64_t time, const std::vector<int32_t> &items,
                   const std::vector<int64_t> &units,
                   const std::vector<Parent> &parents) const {
    auto host =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    const auto rows = static_cast<int64_t>(items.size());
    std::vector<int64_t> run_units(items.size());
    for (size_t i = 0; i != items.size(); ++i) run_units[i] = units[items[i]];
    std::array<int64_t, 2> units_shape = {rows, 1};

    std::vector<Ort::Value> inputs;
    inputs.reserve(input_names_.size());
    inputs.push_back(Ort::Value::CreateTensor<int64_t>(
        host, run_units.data(), run_units.size(), units_shape.data(),
        units_shape.size()));
    for (size_t k = 0; k != shapes_.size(); ++k) {
      inputs.push_back(Gather(k, time, items, parents));
    }

    ModelRun run;
    run.values = session_->Run(
        Ort::RunOptions{}, input_names_ptr_.data(), inputs.data(),
        inputs.size(), output_names_ptr_.data(), output_names_ptr_.size());
    for (size_t k = 0; k != shapes_.size(); ++k) {
      auto shape = run.values[k + 1].GetTensorTypeAndShapeInfo().GetShape();
      if (shape.size() != shapes_[k].dims.size() || shape[1] != rows ||
          shape[2] != time + 1) {
        throw std::runtime_error(std::string(kWho) + "state output '" +
                                 output_names_[k + 1] +
                                 "' did not grow by one position");
      }
    }
    run.time = time + 1;
    run.log_probs = run.values[0].GetTensorData<float>();
    return run;
  }

  // State k of the items' parents, [layers, rows, time, ...]: each parent's
  // row of the run that computed it.
  Ort::Value Gather(size_t k, int64_t time, const std::vector<int32_t> &items,
                    const std::vector<Parent> &parents) const {
    const auto rows = static_cast<int64_t>(items.size());
    std::vector<int64_t> shape = shapes_[k].dims;
    shape[1] = rows;
    shape[2] = time;
    Ort::Value state = Ort::Value::CreateTensor<float>(
        host_allocator_, shape.data(), shape.size());
    if (time == 0) return state;

    const int64_t layers = shape[0];
    const int64_t row_floats = time * shapes_[k].position;
    float *to = state.GetTensorMutableData<float>();
    for (int64_t i = 0; i != rows; ++i) {
      int32_t row = 0;
      const Ort::Value &from = RunOf(parents[items[i]], &row).values[k + 1];
      const int64_t width = from.GetTensorTypeAndShapeInfo().GetShape()[1];
      const float *p = from.GetTensorData<float>();
      for (int64_t layer = 0; layer != layers; ++layer) {
        std::copy_n(p + (layer * width + row) * row_floats, row_floats,
                    to + (layer * rows + i) * row_floats);
      }
    }
    return state;
  }

  Ort::Env env_;
  Ort::SessionOptions session_options_;
  std::unique_ptr<Ort::Session> session_;
  std::vector<std::string> input_names_;
  std::vector<const char *> input_names_ptr_;
  std::vector<std::string> output_names_;
  std::vector<const char *> output_names_ptr_;
  std::vector<StateShape> shapes_;
  int32_t vocab_size_ = 0;
  int32_t typical_length_ = 0;
  // Mutable: older onnxruntime headers (1.11) convert a const wrapper only
  // to const OrtAllocator*, which CreateTensor does not take.
  mutable Ort::AllocatorWithDefaultOptions host_allocator_;
};

}  // namespace

std::unique_ptr<RecurrentLmStep> MakeOnnxKvCacheLmStep(
    const CommonScorerOptions &common, int32_t typical_length) {
  return std::make_unique<OnnxKvCacheLmStep>(common, typical_length);
}

}  // namespace sherpa_onnx
