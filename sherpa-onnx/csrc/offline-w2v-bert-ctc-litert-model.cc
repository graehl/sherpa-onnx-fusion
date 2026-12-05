// sherpa-onnx/csrc/offline-w2v-bert-ctc-litert-model.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/offline-w2v-bert-ctc-litert-model.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>  // NOLINT
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "sherpa-onnx/csrc/litert-signature.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/offline-encoder-window.h"
#include "sherpa-onnx/csrc/offline-w2v-bert-ctc-model.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

namespace {

// Two filterbank frames of 80 bins become one input row of 160 values.
constexpr int32_t kStack = 2;
constexpr float kRowSeconds = 0.02f;

// The graph's inputs and outputs by name; an enumerator is the name's
// position in its list.
constexpr const char *kInputNames[] = {"input_features", "input_lengths"};
constexpr const char *kOutputNames[] = {"logits", "logits_lengths"};
// The same outputs as k2-fsa's export names them since it normalizes in the
// graph; a graph may use either pair.
constexpr const char *kLogProbOutputNames[] = {"log_probs",
                                               "log_probs_lengths"};
enum Input { kFeatures = 0, kLengths = 1 };
enum Output { kLogits = 0, kLogitsLengths = 1 };

using litert_internal::Locked;
using litert_internal::Port;
// One fixed length of the model: a signature of a compiled .tflite file,
// with its own buffers. A file of several signatures holds its weights once.
class FixedLengthGraph : public litert_internal::Signature {
 public:
  FixedLengthGraph(LiteRtEnvironment env, LiteRtModel model,
                   LiteRtCompiledModel compiled, LiteRtParamIndex signature,
                   const std::string &path)
      : Signature(env, model, compiled, signature, kInputNames, kOutputNames,
                  &kLogProbOutputNames) {
    const auto &features = In(kFeatures).type.layout;
    const auto &logits = Out(kLogits).type.layout;
    const auto is_length = [](const Port &port) {
      return port.type.element_type == kLiteRtElementTypeInt32 &&
             port.type.layout.rank == 1 && port.type.layout.dimensions[0] == 1;
    };
    if (features.rank != 3 || features.dimensions[0] != 1 || logits.rank != 3 ||
        features.dimensions[1] < 2 || features.dimensions[2] != 160 ||
        logits.dimensions[0] != 1 || logits.dimensions[1] <= 0 ||
        logits.dimensions[2] <= 0 ||
        In(kFeatures).type.element_type != kLiteRtElementTypeFloat32 ||
        Out(kLogits).type.element_type != kLiteRtElementTypeFloat32 ||
        !is_length(In(kLengths)) || !is_length(Out(kLogitsLengths))) {
      SHERPA_ONNX_LOGE(
          "%s is not a w2v-BERT CTC LiteRT graph: each signature must take "
          "input_features (1, P, 160) and input_lengths int32 (1) and return "
          "log_probs (1, F, vocab_size) and log_probs_lengths int32 (1), or "
          "the same as logits and logits_lengths.",
          path.c_str());
      SHERPA_ONNX_EXIT(-1);
    }
    positions_ = features.dimensions[1];
    feat_dim_ = features.dimensions[2];
    out_frames_ = logits.dimensions[1];
    vocab_size_ = logits.dimensions[2];
    output_stride_ = out_frames_ == positions_ ? 1 : 2;
    if (out_frames_ != (positions_ + output_stride_ - 1) / output_stride_) {
      SHERPA_ONNX_LOGE(
          "LiteRT w2v-BERT needs one output per one or two input "
          "rows: %s has %d input rows and %d output frames",
          path.c_str(), positions_, out_frames_);
      SHERPA_ONNX_EXIT(-1);
    }
  }
  FixedLengthGraph(const FixedLengthGraph &) = delete;
  FixedLengthGraph &operator=(const FixedLengthGraph &) = delete;

  int32_t positions() const { return positions_; }
  int32_t feat_dim() const { return feat_dim_; }
  int32_t out_frames() const { return out_frames_; }
  int32_t vocab_size() const { return vocab_size_; }
  int32_t output_stride() const { return output_stride_; }

  // Runs `rows` (at most positions()) rows of normalized features, zero
  // padded; returns the valid output frames.
  int32_t Run(const float *features, int32_t rows) {
    {
      Locked in(In(kFeatures).buffer, kLiteRtTensorBufferLockModeWrite);
      size_t valid = static_cast<size_t>(rows) * feat_dim_;
      std::copy_n(features, valid, in.As<float>());
      std::fill(in.As<float>() + valid,
                in.As<float>() + static_cast<size_t>(positions_) * feat_dim_,
                0.0f);
    }
    {
      Locked in(In(kLengths).buffer, kLiteRtTensorBufferLockModeWrite);
      *in.As<int32_t>() = rows;
    }
    Invoke();
    Locked lengths(Out(kLogitsLengths).buffer, kLiteRtTensorBufferLockModeRead);
    const int32_t frames = *lengths.As<int32_t>();
    if (frames != (rows + output_stride_ - 1) / output_stride_) {
      SHERPA_ONNX_LOGE(
          "LiteRT logits_lengths %d disagrees with %d input rows "
          "and output stride %d",
          frames, rows, output_stride_);
      SHERPA_ONNX_EXIT(-1);
    }
    return frames;
  }

  // Adds the last run's logits of its first `frames` frames to `blend`, the
  // first at output frame `offset`.
  void AccumulateLogits(int32_t frames, int32_t offset,
                        WindowBlend *blend) const {
    Locked logits(Out(kLogits).buffer, kLiteRtTensorBufferLockModeRead);
    blend->Add(logits.As<float>(), frames, offset);
  }

 private:
  int32_t positions_ = 0;  // P, input rows
  int32_t feat_dim_ = 0;   // 160
  int32_t out_frames_ = 0;
  int32_t vocab_size_ = 0;
  int32_t output_stride_ = 1;
};

// --litert-window W:O:S, in seconds, as a schedule in input rows of 20 ms;
// without it, --encoder.window.*. A window of 0 rows means the longest graph.
WindowSchedule ParseWindowSchedule(const OfflineModelConfig &config) {
  const std::string &spec = config.litert_window;
  if (spec.empty()) return ScheduleInUnits(config.encoder.window, kRowSeconds);
  std::vector<float> seconds;
  std::istringstream in(spec);
  for (std::string part; std::getline(in, part, ':');) {
    std::istringstream number(part);
    double value;
    if (!(number >> value) || !(number >> std::ws).eof() ||
        !std::isfinite(value) || value < 0 ||
        value / kRowSeconds > std::numeric_limits<int32_t>::max() / 2) {
      SHERPA_ONNX_LOGE("--litert-window needs finite nonnegative seconds: %s",
                       spec.c_str());
      SHERPA_ONNX_EXIT(-1);
    }
    seconds.push_back(value);
  }
  if (seconds.size() != 3 || spec.back() == ':') {
    SHERPA_ONNX_LOGE("--litert-window is WINDOW_S:OVERLAP_S:SLACK_S, not %s",
                     spec.c_str());
    SHERPA_ONNX_EXIT(-1);
  }
  WindowSchedule s;
  s.window = static_cast<int32_t>(std::lround(seconds[0] / kRowSeconds));
  s.min_overlap = static_cast<int32_t>(std::lround(seconds[1] / kRowSeconds));
  s.slack = static_cast<int32_t>(std::lround(seconds[2] / kRowSeconds));
  if (s.window < 2) {
    SHERPA_ONNX_LOGE(
        "--litert-window needs a positive window of at least 0.04 s");
    SHERPA_ONNX_EXIT(-1);
  }
  return s;
}

}  // namespace

class OfflineW2vBertCtcLiteRtModel::Impl {
 public:
  explicit Impl(const OfflineModelConfig &config)
      : allocator_{},
        windows_(ParseWindowSchedule(config)),
        window_config_(config.encoder.window) {
    bool npu = config.provider == "npu";
    if (config.litert_environment) {
      env_ = static_cast<LiteRtEnvironment>(config.litert_environment);
      owns_env_ = false;
    } else {
      LiteRtEnvOption env_option;
      env_option.tag = kLiteRtEnvOptionTagDispatchLibraryDir;
      env_option.value.type = kLiteRtAnyTypeString;
      env_option.value.str_value = config.litert_dispatch_dir.c_str();
      SHERPA_ONNX_LITERT_OK(LiteRtCreateEnvironment(
          config.litert_dispatch_dir.empty() ? 0 : 1, &env_option, &env_));
    }

    std::vector<std::string> paths;
    SplitStringToVector(config.w2v_bert_ctc.model, ",", true, &paths);
    for (const auto &path : paths) {
      LiteRtModel model;
      SHERPA_ONNX_LITERT_OK(
          LiteRtCreateModelFromFile(env_, path.c_str(), &model));
      LiteRtOptions options;
      SHERPA_ONNX_LITERT_OK(LiteRtCreateOptions(&options));
      SHERPA_ONNX_LITERT_OK(LiteRtSetOptionsHardwareAccelerators(
          options, npu ? kLiteRtHwAcceleratorNpu : kLiteRtHwAcceleratorCpu));
      LiteRtCompiledModel compiled;
      SHERPA_ONNX_LITERT_OK(
          LiteRtCreateCompiledModel(env_, model, options, &compiled));
      LiteRtDestroyOptions(options);
      models_.push_back(model);
      compiled_.push_back(compiled);
      LiteRtParamIndex signatures = 0;
      SHERPA_ONNX_LITERT_OK(LiteRtGetNumModelSignatures(model, &signatures));
      for (LiteRtParamIndex s = 0; s < signatures; ++s) {
        graphs_.push_back(
            std::make_unique<FixedLengthGraph>(env_, model, compiled, s, path));
      }
      if (config.debug) {
        bool accelerated = false;
        LiteRtCompiledModelIsFullyAccelerated(compiled, &accelerated);
        SHERPA_ONNX_LOGE(
            "LiteRT %s: %d signature(s), accelerator %s, fully "
            "accelerated: %d",
            path.c_str(), static_cast<int32_t>(signatures), npu ? "npu" : "cpu",
            static_cast<int32_t>(accelerated));
      }
    }
    if (graphs_.empty()) {
      SHERPA_ONNX_LOGE("LiteRT model has no signatures");
      SHERPA_ONNX_EXIT(-1);
    }
    std::sort(graphs_.begin(), graphs_.end(),
              [](auto &a, auto &b) { return a->positions() < b->positions(); });
    for (const auto &graph : graphs_) {
      if (graph->vocab_size() != graphs_[0]->vocab_size() ||
          graph->feat_dim() != graphs_[0]->feat_dim() ||
          graph->output_stride() != graphs_[0]->output_stride()) {
        SHERPA_ONNX_LOGE(
            "The LiteRT graphs differ in vocabulary, features "
            "or output stride");
        SHERPA_ONNX_EXIT(-1);
      }
      if (config.debug) {
        SHERPA_ONNX_LOGE(
            "LiteRT length: %d input rows (%.1f s), %d output "
            "frames, vocabulary %d",
            graph->positions(), graph->positions() * kRowSeconds,
            graph->out_frames(), graph->vocab_size());
      }
    }
    window_graph_ = graphs_.back().get();
    if (windows_.window > 0) {
      auto fits = std::find_if(graphs_.begin(), graphs_.end(), [&](auto &g) {
        return g->positions() >= windows_.window;
      });
      if (fits == graphs_.end()) {
        SHERPA_ONNX_LOGE(
            "The LiteRT window (--litert-window or --encoder.window.seconds) "
            "exceeds every supplied graph length");
        SHERPA_ONNX_EXIT(-1);
      }
      window_graph_ = fits->get();
    }
    if (windows_.min_overlap >
        window_graph_->positions() - window_graph_->output_stride()) {
      SHERPA_ONNX_LOGE(
          "The LiteRT window overlap (--litert-window or "
          "--encoder.window.overlap) leaves no step for the selected graph "
          "length");
      SHERPA_ONNX_EXIT(-1);
    }
  }

  ~Impl() {
    graphs_.clear();
    for (auto compiled : compiled_) LiteRtDestroyCompiledModel(compiled);
    for (auto model : models_) LiteRtDestroyModel(model);
    if (owns_env_) LiteRtDestroyEnvironment(env_);
  }

  // features: (1, T, 80) filterbank frames as the recognizer computed them,
  // not yet normalized (NormalizeFeatures leaves them for this).
  std::vector<Ort::Value> Forward(Ort::Value features,
                                  Ort::Value features_length) {
    auto shape = features.GetTensorTypeAndShapeInfo().GetShape();
    const int32_t bins = graphs_[0]->feat_dim() / kStack;
    if (shape[0] != 1 || shape[2] != bins) {
      SHERPA_ONNX_LOGE(
          "A LiteRT w2v-BERT CTC graph takes one utterance of %d-dimensional "
          "features per call. Given: batch %d, dimension %d",
          bins, static_cast<int32_t>(shape[0]), static_cast<int32_t>(shape[2]));
      SHERPA_ONNX_EXIT(-1);
    }
    const auto num_frames =
        static_cast<int32_t>(features_length.GetTensorData<int64_t>()[0]);
    const float *raw = features.GetTensorData<float>();
    // An odd last frame is dropped, as the feature extractor's attention mask
    // drops it; the normalization still counts it.
    const int32_t rows = num_frames / kStack;
    const int32_t stride = graphs_[0]->output_stride();
    const int32_t total_frames = (rows + stride - 1) / stride;
    const int32_t vocab = graphs_[0]->vocab_size();

    auto fits = std::find_if(graphs_.begin(), graphs_.end(), [rows](auto &g) {
      return g->positions() >= rows;
    });
    FixedLengthGraph &graph =
        (fits != graphs_.end() &&
         (*fits)->positions() <= window_graph_->positions())
            ? **fits
            : *window_graph_;

    // Per row, the mean log filterbank energy: low means quiet.
    std::vector<float> loudness(rows);
    for (int32_t r = 0; r < rows; ++r) {
      const float *row = raw + static_cast<size_t>(r) * kStack * bins;
      loudness[r] = std::accumulate(row, row + kStack * bins, 0.0f);
    }
    std::vector<int32_t> starts =
        EvenWindowStarts(rows, graph.positions(), windows_, loudness, stride);

    // With --encoder.window.normalize=utterance, normalized once over every
    // frame; else each window over its own frames, so that it looks like an
    // utterance of its own (the last also counting an odd last frame).
    const bool per_window =
        starts.size() > 1 && window_config_.normalize == "window";
    std::vector<float> normalized;
    if (!per_window) {
      normalized.assign(raw, raw + static_cast<size_t>(num_frames) * bins);
      NormalizeW2vBertFeatures(normalized.data(), num_frames, bins);
      raw = normalized.data();
    }

    WindowBlend blend(total_frames, vocab, WindowBlend::Rows::kScores,
                      window_config_);
    {
      // The buffers belong to the model, so one utterance runs at a time.
      std::lock_guard<std::mutex> lock(mutex_);
      for (int32_t start : starts) {
        const int32_t valid = std::min(graph.positions(), rows - start);
        const int32_t first = start * kStack;
        const int32_t end =
            start + valid == rows ? num_frames : (start + valid) * kStack;
        std::vector<float> window(raw + static_cast<size_t>(first) * bins,
                                  raw + static_cast<size_t>(end) * bins);
        if (per_window) {
          NormalizeW2vBertFeatures(window.data(), end - first, bins);
        }
        const int32_t frames = std::min(graph.Run(window.data(), valid),
                                        total_frames - start / stride);
        graph.AccumulateLogits(frames, start / stride, &blend);
      }
    }

    std::array<int64_t, 3> logits_shape = {1, total_frames, vocab};
    Ort::Value logits = Ort::Value::CreateTensor<float>(
        allocator_, logits_shape.data(), logits_shape.size());
    if (!blend.Finish(logits.GetTensorMutableData<float>())) {
      SHERPA_ONNX_LOGE("LiteRT windows leave an output frame uncovered");
      SHERPA_ONNX_EXIT(-1);
    }
    std::array<int64_t, 1> length_shape = {1};
    Ort::Value logits_length = Ort::Value::CreateTensor<int64_t>(
        allocator_, length_shape.data(), length_shape.size());
    logits_length.GetTensorMutableData<int64_t>()[0] = total_frames;

    std::vector<Ort::Value> ans;
    ans.push_back(std::move(logits));
    ans.push_back(std::move(logits_length));
    return ans;
  }

  int32_t VocabSize() const { return graphs_[0]->vocab_size(); }
  int32_t SubsamplingFactor() const {
    return kStack * graphs_[0]->output_stride();
  }
  OrtAllocator *Allocator() { return allocator_; }

 private:
  Ort::AllocatorWithDefaultOptions allocator_;
  WindowSchedule windows_;  // in input rows
  // Normalization scope, weight and blend.
  OfflineEncoderWindowConfig window_config_;
  LiteRtEnvironment env_ = nullptr;
  // False when env_ is the caller's (OfflineModelConfig::litert_environment).
  bool owns_env_ = true;
  std::vector<LiteRtModel> models_;
  std::vector<LiteRtCompiledModel> compiled_;
  // Every signature of every file, shortest first.
  std::vector<std::unique_ptr<FixedLengthGraph>> graphs_;
  // Runs clips longer than every graph shorter than it.
  FixedLengthGraph *window_graph_ = nullptr;
  std::mutex mutex_;
};

OfflineW2vBertCtcLiteRtModel::OfflineW2vBertCtcLiteRtModel(
    const OfflineModelConfig &config)
    : impl_(std::make_unique<Impl>(config)) {}

OfflineW2vBertCtcLiteRtModel::~OfflineW2vBertCtcLiteRtModel() = default;

std::vector<Ort::Value> OfflineW2vBertCtcLiteRtModel::Forward(
    Ort::Value features, Ort::Value features_length) {
  return impl_->Forward(std::move(features), std::move(features_length));
}

int32_t OfflineW2vBertCtcLiteRtModel::VocabSize() const {
  return impl_->VocabSize();
}

int32_t OfflineW2vBertCtcLiteRtModel::SubsamplingFactor() const {
  return impl_->SubsamplingFactor();
}

OrtAllocator *OfflineW2vBertCtcLiteRtModel::Allocator() const {
  return impl_->Allocator();
}

void OfflineW2vBertCtcLiteRtModel::NormalizeFeatures(float *, int32_t,
                                                     int32_t) const {}

}  // namespace sherpa_onnx
