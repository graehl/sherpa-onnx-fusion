// sherpa-onnx/csrc/onnx-kv-cache-lm-step-test.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/onnx-kv-cache-lm-step.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "onnxruntime_cxx_api.h"  // NOLINT
#include "sherpa-onnx/csrc/scorer.h"

namespace sherpa_onnx {
namespace {

#if ORT_API_VERSION >= 22

constexpr int32_t kVocab = 6;

// Writes a model with the onnx-kv contract and two growing states, built
// here so that no model file is kept in the repository. With u_t the units
// so far, each as a float:
//   h [1, batch, time, 1] holds u_t;
//   g [2, batch, time, 2] holds w_t = u_t + 0.5 * (u_1 + ... + u_{t-1}) in
//     every element, so it depends on the order of the units;
//   the logit of next unit v is 0.01 * v * (the sum of g), which is
//     4 * (w_1 + ... + w_t), and the output is its log-softmax.
// False when this onnxruntime cannot build graphs.
bool WriteModel(const std::string &path) {
  if (Ort::GetApi().GetModelEditorApi() == nullptr) return false;
  const auto kFloat = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  const auto kInt64 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  auto info = [](const std::string &name, ONNXTensorElementDataType type,
                 const std::vector<int64_t> &dims) {
    Ort::TensorTypeAndShapeInfo shape(type, dims);
    Ort::TypeInfo type_info = Ort::TypeInfo::CreateTensorInfo(shape.GetConst());
    return Ort::ValueInfo(name, type_info.GetConst());
  };
  Ort::AllocatorWithDefaultOptions allocator;
  Ort::Graph graph;
  auto ints = [&](const std::string &name, const std::vector<int64_t> &v) {
    std::array<int64_t, 1> shape = {static_cast<int64_t>(v.size())};
    Ort::Value value =
        Ort::Value::CreateTensor<int64_t>(allocator, shape.data(), 1);
    std::copy(v.begin(), v.end(), value.GetTensorMutableData<int64_t>());
    graph.AddInitializer(name, value, false);
  };
  auto floats = [&](const std::string &name, const std::vector<int64_t> &shape,
                    const std::vector<float> &v) {
    Ort::Value value =
        Ort::Value::CreateTensor<float>(allocator, shape.data(), shape.size());
    std::copy(v.begin(), v.end(), value.GetTensorMutableData<float>());
    graph.AddInitializer(name, value, false);
  };
  auto node = [&](const std::string &op, const std::vector<std::string> &in,
                  const std::string &out, const char *attr = nullptr,
                  int64_t attr_value = 0) {
    std::vector<Ort::OpAttr> attrs;
    if (attr != nullptr) {
      attrs.emplace_back(attr, &attr_value, 1, ORT_OP_ATTR_INT);
    }
    Ort::Node n(op, "", "make_" + out, in, {out}, attrs);
    graph.AddNode(n);
  };

  ints("axes_03", {0, 3});
  ints("axes_1", {1});
  ints("axes_2", {2});
  ints("axes_023", {0, 2, 3});
  floats("half", {1}, {0.5f});
  std::vector<float> weights(kVocab);
  for (int32_t v = 0; v != kVocab; ++v) weights[v] = 0.01f * v;
  floats("weights", {1, kVocab}, weights);

  node("Cast", {"units"}, "u", "to", kFloat);
  node("Unsqueeze", {"u", "axes_03"}, "u4");  // [1, batch, 1, 1]
  node("Concat", {"h", "u4"}, "h_new", "axis", 2);
  node("ReduceSum", {"h", "axes_2"}, "before", "keepdims", 1);
  node("Mul", {"before", "half"}, "half_before");
  node("Add", {"u4", "half_before"}, "w");
  node("Concat", {"w", "w"}, "w2", "axis", 0);
  node("Concat", {"w2", "w2"}, "entry", "axis", 3);  // [2, batch, 1, 2]
  node("Concat", {"g", "entry"}, "g_new", "axis", 2);
  node("ReduceSum", {"g_new", "axes_023"}, "total", "keepdims", 0);
  node("Unsqueeze", {"total", "axes_1"}, "total2");  // [batch, 1]
  node("Mul", {"total2", "weights"}, "logits");
  node("LogSoftmax", {"logits"}, "log_probs", "axis", 1);

  std::vector<Ort::ValueInfo> inputs, outputs;
  inputs.push_back(info("units", kInt64, {-1, 1}));
  inputs.push_back(info("h", kFloat, {1, -1, -1, 1}));
  inputs.push_back(info("g", kFloat, {2, -1, -1, 2}));
  outputs.push_back(info("log_probs", kFloat, {-1, kVocab}));
  outputs.push_back(info("h_new", kFloat, {1, -1, -1, 1}));
  outputs.push_back(info("g_new", kFloat, {2, -1, -1, 2}));
  graph.SetInputs(inputs);
  graph.SetOutputs(outputs);
  Ort::Model model({{"", 17}});
  model.AddGraph(graph);

  // Creating a session writes the model to `path`.
  Ort::Env env(ORT_LOGGING_LEVEL_ERROR);
  Ort::SessionOptions options;
  options.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
  options.SetOptimizedModelFilePath(path.c_str());
  Ort::Session session(env, model, options);
  return true;
}

// What the model gives after `units`, computed without it.
std::vector<float> Reference(const std::vector<int64_t> &units) {
  double before = 0, total = 0;
  for (int64_t u : units) {
    total += 4 * (u + 0.5 * before);
    before += u;
  }
  std::vector<double> logits(kVocab);
  double sum = 0;
  for (int32_t v = 0; v != kVocab; ++v) {
    logits[v] = 0.01 * v * total;
    sum += std::exp(logits[v]);
  }
  std::vector<float> out(kVocab);
  for (int32_t v = 0; v != kVocab; ++v) {
    out[v] = static_cast<float>(logits[v] - std::log(sum));
  }
  return out;
}

void ExpectLogProbs(const RecurrentLmStep::Result &result, int32_t item,
                    const std::vector<int64_t> &units) {
  std::vector<float> expected = Reference(units);
  for (int32_t v = 0; v != kVocab; ++v) {
    EXPECT_NEAR(result.LogProbs(item)[v], expected[v], 1e-4)
        << "item " << item << " unit " << v;
  }
}

std::string ModelPath() {
  static const std::string path = [] {
    std::string p = testing::TempDir() + "/onnx-kv-cache-lm-step-test.onnx";
    return WriteModel(p) ? p : std::string();
  }();
  return path;
}

TEST(OnnxKvCacheLmStep, ExtendsPrefixesOfDifferentLengthsInOneCall) {
  CommonScorerOptions common;
  common.model = ModelPath();
  if (common.model.empty()) GTEST_SKIP() << "onnxruntime cannot build graphs";
  auto step = MakeOnnxKvCacheLmStep(common, 8);
  EXPECT_EQ(step->VocabSize(), kVocab);
  // One position is 1 float of h and 2 * 2 of g.
  EXPECT_EQ(step->ItemBytes(),
            sizeof(int64_t) + (2 * 5 * 8 + kVocab) * sizeof(float));

  auto one = step->Run({1}, {{}});
  ExpectLogProbs(*one, 0, {1});

  // Two continuations share the prefix's cache.
  auto two = step->Run({2, 3}, {{one.get(), 0}, {one.get(), 0}});
  ExpectLogProbs(*two, 0, {1, 2});
  ExpectLogProbs(*two, 1, {1, 3});

  // Parents of three lengths, and two rows of one run in the other order.
  auto mixed = step->Run({4, 5, 2, 1},
                         {{two.get(), 1}, {}, {one.get(), 0}, {two.get(), 0}});
  ExpectLogProbs(*mixed, 0, {1, 3, 4});
  ExpectLogProbs(*mixed, 1, {5});
  ExpectLogProbs(*mixed, 2, {1, 2});
  ExpectLogProbs(*mixed, 3, {1, 2, 1});

  // A result keeps what it needs of the runs before it.
  auto last = step->Run({3, 3}, {{mixed.get(), 3}, {mixed.get(), 1}});
  one.reset();
  two.reset();
  mixed.reset();
  ExpectLogProbs(*last, 0, {1, 2, 1, 3});
  ExpectLogProbs(*last, 1, {5, 3});
}

TEST(OnnxKvCacheLmStep, ScorerTypeOnnxKvScoresTokensAndFreesItsNodes) {
  ScorerOptions options;
  options.type = "onnx-kv";
  options.common.model = ModelPath();
  if (options.common.model.empty()) {
    GTEST_SKIP() << "onnxruntime cannot build graphs";
  }
  options.common.unit = "token";
  options.extra = R"({"boundary-id": 0, "unknown-id": 1, "typical-length": 8})";
  auto scorer = CreateScorer(options);
  const ScorerInfo &info = scorer->Info();
  auto utterance = scorer->NewUtterance();
  alignas(8) std::byte start[8], three[8], three_two[8], three_four[8];
  scorer->Start(utterance.get(), start);

  // A sentence begins after the boundary unit, 0.
  ScorerExtension first = {{utterance.get(), start}, 3, three};
  ScorerAdvanceResult result;
  scorer->Advance({&first, 1}, &result);
  EXPECT_NEAR(result.log_score, Reference({0})[3], 1e-4);

  ScorerExtension second[2] = {{{utterance.get(), three}, 2, three_two},
                               {{utterance.get(), three}, 4, three_four}};
  ScorerAdvanceResult results[2];
  scorer->Advance({second, 2}, results);
  EXPECT_NEAR(results[0].log_score, Reference({0, 3})[2], 1e-4);
  EXPECT_NEAR(results[1].log_score, Reference({0, 3})[4], 1e-4);

  ScorerStateRef end = {utterance.get(), three_four};
  ScorerFinalScore final_score;
  scorer->Finish({&end, 1}, &final_score);
  EXPECT_NEAR(final_score.log_score, Reference({0, 3, 4})[0], 1e-4);

  for (std::byte *state : {start, three, three_two, three_four}) {
    info.destroy_state(state);
  }
  EXPECT_EQ(RecurrentLmLiveNodes(), 0);

  options.extra = R"({"typical-length": 0})";
  EXPECT_THROW(CreateScorer(options), std::runtime_error);
  options.type = "onnx-rnn";  // which takes no growing state
  options.extra = "{}";
  EXPECT_THROW(CreateScorer(options), std::runtime_error);
}

#endif  // ORT_API_VERSION >= 22

}  // namespace
}  // namespace sherpa_onnx
