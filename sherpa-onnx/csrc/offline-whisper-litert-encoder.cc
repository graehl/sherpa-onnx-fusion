// sherpa-onnx/csrc/offline-whisper-litert-encoder.cc
//
// Copyright (c)  2026  graehl
#include "sherpa-onnx/csrc/offline-whisper-litert-encoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <mutex>  // NOLINT
#include <stdexcept>

#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "sherpa-onnx/csrc/litert-signature.h"

namespace sherpa_onnx {
namespace {
constexpr const char *kInputs[] = {"mel", "position"};
constexpr const char *kOutputs[] = {"cross_k", "cross_v"};
using litert_internal::Locked;

class WhisperSignature : public litert_internal::Signature {
 public:
  WhisperSignature(LiteRtEnvironment env, LiteRtModel model,
                   LiteRtCompiledModel compiled)
      : Signature(env, model, compiled, 0, kInputs, kOutputs) {
    const auto shape = [](const litert_internal::Port &p) {
      const auto &l = p.type.layout;
      if (p.type.element_type != kLiteRtElementTypeFloat32)
        throw std::invalid_argument(
            "Whisper LiteRT signature needs float32 I/O");
      return std::vector<int32_t>(l.dimensions, l.dimensions + l.rank);
    };
    auto mel = shape(In(0)), pos = shape(In(1)), kv = shape(Out(0));
    if (mel.size() != 3 || pos.size() != 3 || kv.size() != 4 ||
        kv != shape(Out(1)) || pos[0] != mel[0] || kv[1] != mel[0] ||
        pos[1] * 2 != mel[2] || kv[2] != pos[1] || kv[3] != pos[2] ||
        mel[0] < 1 || mel[1] < 1 || pos[1] < 1 || pos[2] < 4 || pos[2] % 2 ||
        kv[0] < 1)
      throw std::invalid_argument(
          "Invalid fixed Whisper LiteRT mel/position/cross-KV shapes");
    batch = mel[0];
    mels = mel[1];
    frames = mel[2];
    state = pos[2];
    layers = kv[0];
    for (int32_t i = 0; i < state / 2; ++i)
      frequencies.push_back(
          std::exp(i * (-std::log(10000.0) / (state / 2 - 1))));
    first_positions.resize(static_cast<size_t>(frames / 2) * state);
    WritePositions(0, first_positions.data());
  }

  void WritePositions(int64_t start, float *p) const {
    for (int32_t t = 0; t < frames / 2; ++t, p += state)
      for (int32_t j = 0; j < state / 2; ++j) {
        float phase = static_cast<float>(start + t) * frequencies[j];
        p[j] = std::sin(phase);
        p[state / 2 + j] = std::cos(phase);
      }
  }

  std::pair<Ort::Value, Ort::Value> Run(Ort::Value mel,
                                        const std::vector<int64_t> &starts,
                                        OrtAllocator *allocator) {
    const auto dims = mel.GetTensorTypeAndShapeInfo().GetShape();
    int32_t n = dims.at(0);
    if (n <= 0 || n > batch || dims != std::vector<int64_t>{n, mels, frames} ||
        (!starts.empty() && starts.size() != static_cast<size_t>(n)))
      throw std::invalid_argument(
          "Whisper LiteRT mel batch does not fit signature");
    std::lock_guard<std::mutex> lock(mutex);
    {
      Locked input(In(0).buffer, kLiteRtTensorBufferLockModeWrite);
      size_t stride = static_cast<size_t>(mels) * frames;
      auto p = input.As<float>();
      std::copy_n(mel.GetTensorData<float>(), n * stride, p);
      std::fill(p + n * stride, p + batch * stride, 0.0f);
    }
    {
      Locked pos(In(1).buffer, kLiteRtTensorBufferLockModeWrite);
      auto p = pos.As<float>();
      for (int32_t b = 0; b < batch; ++b) {
        int64_t start = b < n && !starts.empty() ? starts[b] : 0;
        if (start == 0)
          std::copy(first_positions.begin(), first_positions.end(), p);
        else
          WritePositions(start, p);
        p += first_positions.size();
      }
    }
    Invoke();
    const auto read = [&](int port) {
      std::array<int64_t, 4> shape{layers, n, frames / 2, state};
      auto result = Ort::Value::CreateTensor<float>(allocator, shape.data(), 4);
      Locked buf(Out(port).buffer, kLiteRtTensorBufferLockModeRead);
      const size_t stride = static_cast<size_t>(frames / 2) * state;
      for (int32_t l = 0; l < layers; ++l)
        std::copy_n(buf.As<float>() + l * batch * stride, n * stride,
                    result.GetTensorMutableData<float>() + l * n * stride);
      return result;
    };
    return {read(0), read(1)};
  }
  int32_t batch, mels, frames, state, layers;
  std::vector<float> frequencies;
  std::vector<float> first_positions;
  std::mutex mutex;
};
}  // namespace

class OfflineWhisperLiteRtEncoder::Impl {
 public:
  void Init(const OfflineModelConfig &config, std::vector<char> bytes) {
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
    SHERPA_ONNX_LITERT_OK(asset.empty()
                              ? LiteRtCreateModelFromFile(
                                    env, config.whisper.encoder.c_str(), &model)
                              : LiteRtCreateModelFromBuffer(
                                    env, asset.data(), asset.size(), &model));
    LiteRtParamIndex count = 0;
    SHERPA_ONNX_LITERT_OK(LiteRtGetNumModelSignatures(model, &count));
    if (count != 1)
      throw std::invalid_argument(
          "Whisper LiteRT encoder requires one fixed-shape signature");
    LiteRtOptions options;
    SHERPA_ONNX_LITERT_OK(LiteRtCreateOptions(&options));
    if (config.provider == "cpu") {
      // LiteRT 2.3's CPU option is an XNNPACK TOML string. Keep the
      // payload alive with the compiled model, including partial batches.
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
    if (config.debug || (config.provider == "npu" && !full))
      SHERPA_ONNX_LOGE(
          "Whisper LiteRT encoder: provider %s, fully accelerated: %d",
          config.provider.c_str(), static_cast<int>(full));
    graph = std::make_unique<WhisperSignature>(env, model, compiled);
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
  std::unique_ptr<WhisperSignature> graph;
};

OfflineWhisperLiteRtEncoder::OfflineWhisperLiteRtEncoder(
    const OfflineModelConfig &config, std::vector<char> asset)
    : impl_(std::make_unique<Impl>()) {
  impl_->Init(config, std::move(asset));
}
OfflineWhisperLiteRtEncoder::~OfflineWhisperLiteRtEncoder() = default;
int32_t OfflineWhisperLiteRtEncoder::Frames() const {
  return impl_->graph->frames;
}
int32_t OfflineWhisperLiteRtEncoder::Batch() const {
  return impl_->graph->batch;
}
void OfflineWhisperLiteRtEncoder::CheckDecoder(int32_t mels, int32_t layers,
                                               int32_t state) const {
  if (impl_->graph->mels != mels || impl_->graph->layers != layers ||
      impl_->graph->state != state)
    throw std::invalid_argument(
        "Whisper LiteRT encoder dimensions disagree with decoder metadata");
}
std::pair<Ort::Value, Ort::Value> OfflineWhisperLiteRtEncoder::Run(
    Ort::Value mel, const std::vector<int64_t> &starts,
    OrtAllocator *allocator) {
  return impl_->graph->Run(std::move(mel), starts, allocator);
}
}  // namespace sherpa_onnx
