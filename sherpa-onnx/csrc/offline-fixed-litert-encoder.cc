// sherpa-onnx/csrc/offline-fixed-litert-encoder.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/offline-fixed-litert-encoder.h"

#include <algorithm>
#include <array>
#include <mutex>  // NOLINT
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "sherpa-onnx/csrc/litert-signature.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {
namespace {

using litert_internal::Locked;

class FixedEncoderSignature {
 public:
  FixedEncoderSignature(LiteRtEnvironment env, LiteRtModel model,
                        LiteRtCompiledModel compiled)
      : compiled_(compiled) {
    LiteRtSignature sig{};
    SHERPA_ONNX_LITERT_OK(LiteRtGetModelSignature(model, 0, &sig));

    LiteRtParamIndex num_in = 0, num_out = 0;
    SHERPA_ONNX_LITERT_OK(LiteRtGetNumSignatureInputs(sig, &num_in));
    SHERPA_ONNX_LITERT_OK(LiteRtGetNumSignatureOutputs(sig, &num_out));
    if (num_in != 1 || num_out != 1) {
      throw std::invalid_argument(
          "Fixed LiteRT encoder requires a 1-input, 1-output signature");
    }

    LiteRtTensor in_tensor{}, out_tensor{};
    SHERPA_ONNX_LITERT_OK(LiteRtGetSignatureInputTensorByIndex(sig, 0, &in_tensor));
    SHERPA_ONNX_LITERT_OK(LiteRtGetSignatureOutputTensorByIndex(sig, 0, &out_tensor));
    SHERPA_ONNX_LITERT_OK(LiteRtGetCompiledModelInputBufferRequirements(
        compiled_, 0, 0, &in_port_.requirements));
    SHERPA_ONNX_LITERT_OK(LiteRtGetCompiledModelOutputBufferRequirements(
        compiled_, 0, 0, &out_port_.requirements));
    SHERPA_ONNX_LITERT_OK(LiteRtGetRankedTensorType(in_tensor, &in_port_.type));
    SHERPA_ONNX_LITERT_OK(LiteRtGetRankedTensorType(out_tensor, &out_port_.type));

    for (auto *port : {&in_port_, &out_port_}) {
      if (port->type.layout.has_strides) {
        throw std::invalid_argument("Fixed LiteRT encoder requires contiguous tensors");
      }
      SHERPA_ONNX_LITERT_OK(LiteRtCreateManagedTensorBufferFromRequirements(
          env, &port->type, port->requirements, &port->buffer));
    }

    auto get_shape = [](const litert_internal::Port &p) {
      if (p.type.element_type != kLiteRtElementTypeFloat32) {
        throw std::invalid_argument(
            "Fixed LiteRT encoder signature needs float32 I/O");
      }
      const auto &l = p.type.layout;
      return std::vector<int32_t>(l.dimensions, l.dimensions + l.rank);
    };

    auto in_shape = get_shape(in_port_);
    auto out_shape = get_shape(out_port_);
    if ((in_shape.size() != 2 && in_shape.size() != 3) ||
        out_shape.size() != 3 || in_shape[0] < 1 ||
        out_shape[0] != in_shape[0] || in_shape[1] < 1 || out_shape[1] < 1 ||
        out_shape[2] < 1 || (in_shape.size() == 3 && in_shape[2] < 1)) {
      throw std::invalid_argument(
          "Invalid fixed LiteRT encoder input/output tensor shapes");
    }

    input_rank = static_cast<int32_t>(in_shape.size());
    batch = in_shape[0];
    input_length = in_shape[1];
    input_dim = input_rank == 3 ? in_shape[2] : 1;
    output_frames = out_shape[1];
    output_dim = out_shape[2];
  }

  ~FixedEncoderSignature() {
    if (in_port_.buffer) LiteRtDestroyTensorBuffer(in_port_.buffer);
    if (out_port_.buffer) LiteRtDestroyTensorBuffer(out_port_.buffer);
  }

  FixedEncoderSignature(const FixedEncoderSignature &) = delete;
  FixedEncoderSignature &operator=(const FixedEncoderSignature &) = delete;

  std::vector<Ort::Value> Run(Ort::Value input, const Ort::Value &lengths,
                              int32_t subsampling_factor,
                              OrtAllocator *allocator) {
    const auto dims = input.GetTensorTypeAndShapeInfo().GetShape();
    const int32_t n = static_cast<int32_t>(dims.at(0));
    if (n <= 0 || n > batch ||
        static_cast<int32_t>(dims.size()) != input_rank ||
        dims[1] != input_length || (input_rank == 3 && dims[2] != input_dim)) {
      throw std::invalid_argument(
          "Fixed LiteRT encoder input batch does not match signature");
    }

    std::lock_guard<std::mutex> lock(mutex);
    {
      Locked in_buf(in_port_.buffer, kLiteRtTensorBufferLockModeWrite);
      const size_t item_elems = static_cast<size_t>(input_length) * input_dim;
      auto *dst = in_buf.As<float>();
      std::copy_n(input.GetTensorData<float>(), n * item_elems, dst);
      std::fill(dst + n * item_elems, dst + batch * item_elems, 0.0f);
    }

    SHERPA_ONNX_LITERT_OK(LiteRtRunCompiledModel(
        compiled_, 0, 1, &in_port_.buffer, 1, &out_port_.buffer));

    std::array<int64_t, 3> out_shape{n, output_frames, output_dim};
    Ort::Value states =
        Ort::Value::CreateTensor<float>(allocator, out_shape.data(), 3);
    {
      Locked out_buf(out_port_.buffer, kLiteRtTensorBufferLockModeRead);
      const size_t item_elems = static_cast<size_t>(output_frames) * output_dim;
      std::copy_n(out_buf.As<float>(), n * item_elems,
                  states.GetTensorMutableData<float>());
    }

    std::array<int64_t, 1> len_shape{n};
    Ort::Value out_lengths =
        Ort::Value::CreateTensor<int64_t>(allocator, len_shape.data(), 1);
    const auto *in_lens = lengths.GetTensorData<int64_t>();
    auto *dst_lens = out_lengths.GetTensorMutableData<int64_t>();
    const int32_t sub = std::max<int32_t>(1, subsampling_factor);
    for (int32_t i = 0; i < n; ++i) {
      int64_t frames = (in_lens[i] + sub - 1) / sub;
      dst_lens[i] =
          std::clamp<int64_t>(frames, 1, static_cast<int64_t>(output_frames));
    }

    std::vector<Ort::Value> ans;
    ans.reserve(2);
    ans.push_back(std::move(states));
    ans.push_back(std::move(out_lengths));
    return ans;
  }

  int32_t input_rank = 3;
  int32_t batch = 1;
  int32_t input_length = 0;
  int32_t input_dim = 1;
  int32_t output_frames = 0;
  int32_t output_dim = 0;
  std::mutex mutex;

 private:
  LiteRtCompiledModel compiled_ = nullptr;
  litert_internal::Port in_port_{};
  litert_internal::Port out_port_{};
};

}  // namespace

class OfflineFixedLiteRtEncoder::Impl {
 public:
  void Init(const OfflineModelConfig &config, const std::string &model_path,
            std::vector<char> bytes) {
    asset = std::move(bytes);
    if (config.litert_environment) {
      env = static_cast<LiteRtEnvironment>(config.litert_environment);
    } else {
      LiteRtEnvOption opt{};
      opt.tag = kLiteRtEnvOptionTagDispatchLibraryDir;
      opt.value.type = kLiteRtAnyTypeString;
      opt.value.str_value = config.litert_dispatch_dir.c_str();
      SHERPA_ONNX_LITERT_OK(LiteRtCreateEnvironment(
          config.litert_dispatch_dir.empty() ? 0 : 1, &opt, &env));
      owns_env = true;
    }
    SHERPA_ONNX_LITERT_OK(
        asset.empty()
            ? LiteRtCreateModelFromFile(env, model_path.c_str(), &model)
            : LiteRtCreateModelFromBuffer(env, asset.data(), asset.size(),
                                          &model));
    LiteRtParamIndex count = 0;
    SHERPA_ONNX_LITERT_OK(LiteRtGetNumModelSignatures(model, &count));
    if (count != 1) {
      throw std::invalid_argument(
          "Fixed LiteRT encoder requires one fixed-shape signature");
    }
    LiteRtOptions options;
    SHERPA_ONNX_LITERT_OK(LiteRtCreateOptions(&options));
    if (config.provider == "cpu") {
      cpu_options =
          "num_threads = " + std::to_string(config.num_threads) + "\n";
      LiteRtOpaqueOptions threads;
      SHERPA_ONNX_LITERT_OK(LiteRtCreateOpaqueOptions(
          "xnnpack", cpu_options.data(), [](void *) {}, &threads));
      SHERPA_ONNX_LITERT_OK(LiteRtAddOpaqueOptions(options, threads));
    }
    auto accel = config.provider == "npu"   ? kLiteRtHwAcceleratorNpu
                 : config.provider == "gpu" ? kLiteRtHwAcceleratorGpu
                                            : kLiteRtHwAcceleratorCpu;
    SHERPA_ONNX_LITERT_OK(LiteRtSetOptionsHardwareAccelerators(options, accel));
    SHERPA_ONNX_LITERT_OK(
        LiteRtCreateCompiledModel(env, model, options, &compiled));
    LiteRtDestroyOptions(options);

    bool full = false;
    SHERPA_ONNX_LITERT_OK(
        LiteRtCompiledModelIsFullyAccelerated(compiled, &full));
    if (config.debug || (config.provider == "npu" && !full)) {
      SHERPA_ONNX_LOGE(
          "Fixed LiteRT encoder (%s): provider %s, fully accelerated: %d",
          model_path.c_str(), config.provider.c_str(), static_cast<int>(full));
    }
    graph = std::make_unique<FixedEncoderSignature>(env, model, compiled);
  }

  ~Impl() {
    graph.reset();
    if (compiled) LiteRtDestroyCompiledModel(compiled);
    if (model) LiteRtDestroyModel(model);
    if (owns_env) LiteRtDestroyEnvironment(env);
  }

  std::vector<char> asset;
  std::string cpu_options;
  LiteRtEnvironment env{};
  LiteRtModel model{};
  LiteRtCompiledModel compiled{};
  bool owns_env = false;
  std::unique_ptr<FixedEncoderSignature> graph;
};

OfflineFixedLiteRtEncoder::OfflineFixedLiteRtEncoder(
    const OfflineModelConfig &config, const std::string &model_path,
    std::vector<char> asset)
    : impl_(std::make_unique<Impl>()) {
  impl_->Init(config, model_path, std::move(asset));
}

OfflineFixedLiteRtEncoder::~OfflineFixedLiteRtEncoder() = default;

int32_t OfflineFixedLiteRtEncoder::Batch() const { return impl_->graph->batch; }
int32_t OfflineFixedLiteRtEncoder::InputLength() const {
  return impl_->graph->input_length;
}
int32_t OfflineFixedLiteRtEncoder::InputDim() const {
  return impl_->graph->input_dim;
}
int32_t OfflineFixedLiteRtEncoder::OutputFrames() const {
  return impl_->graph->output_frames;
}
int32_t OfflineFixedLiteRtEncoder::OutputDim() const {
  return impl_->graph->output_dim;
}
int32_t OfflineFixedLiteRtEncoder::InputRank() const {
  return impl_->graph->input_rank;
}

std::vector<Ort::Value> OfflineFixedLiteRtEncoder::Run(
    Ort::Value input, const Ort::Value &lengths, int32_t subsampling_factor,
    OrtAllocator *allocator) {
  return impl_->graph->Run(std::move(input), lengths, subsampling_factor,
                           allocator);
}

}  // namespace sherpa_onnx
