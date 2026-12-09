// sherpa-onnx/csrc/offline-omnilingual-asr-llm-model.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/offline-omnilingual-asr-llm-model.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#include "android/asset_manager_jni.h"
#endif

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#if SHERPA_ONNX_ENABLE_LITERT
#include "sherpa-onnx/csrc/offline-fixed-litert-encoder.h"
#endif
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/session.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {
namespace {

Ort::SessionOptions OmniLlmSessionOptions(const OfflineModelConfig &config) {
  if (EndsWith(config.omnilingual_llm.encoder, ".tflite")) {
    return GetSessionOptions(config.num_threads, "cpu");
  }
  return GetSessionOptions(config);
}

void ParseLangMapping(const std::string &raw,
                      std::unordered_map<std::string, int64_t> *out) {
  size_t pos = 0;
  while (pos < raw.size()) {
    size_t comma = raw.find(',', pos);
    if (comma == std::string::npos) comma = raw.size();
    size_t colon = raw.find(':', pos);
    if (colon != std::string::npos && colon < comma) {
      std::string code = raw.substr(pos, colon - pos);
      std::string id_str = raw.substr(colon + 1, comma - colon - 1);
      if (!code.empty() && !id_str.empty()) {
        try {
          (*out)[std::move(code)] = std::stoll(id_str);
        } catch (const std::exception &) {
          SHERPA_ONNX_LOGE("Ignoring malformed lang_mapping entry '%s:%s'",
                           code.c_str(), id_str.c_str());
        }
      }
    }
    pos = comma + 1;
  }
}

}  // namespace

class OfflineOmnilingualAsrLlmModel::Impl {
 public:
  explicit Impl(const OfflineModelConfig &config)
      : config_(config),
        env_(ORT_LOGGING_LEVEL_ERROR),
        sess_opts_(OmniLlmSessionOptions(config)),
        allocator_{} {
    decoder_sess_ = std::make_unique<Ort::Session>(
        env_, SHERPA_ONNX_TO_ORT_PATH(config.omnilingual_llm.decoder),
        sess_opts_);
    InitDecoder(nullptr, 0);

    if (EndsWith(config.omnilingual_llm.encoder, ".tflite")) {
      InitLiteRt({});
      return;
    }
    encoder_sess_ = std::make_unique<Ort::Session>(
        env_, SHERPA_ONNX_TO_ORT_PATH(config.omnilingual_llm.encoder),
        sess_opts_);
    InitEncoder(nullptr, 0);
  }

  template <typename Manager>
  Impl(Manager *mgr, const OfflineModelConfig &config)
      : config_(config),
        env_(ORT_LOGGING_LEVEL_ERROR),
        sess_opts_(OmniLlmSessionOptions(config)),
        allocator_{} {
    {
      auto buf = ReadFile(mgr, config.omnilingual_llm.decoder);
      InitDecoder(buf.data(), buf.size());
    }
    if (EndsWith(config.omnilingual_llm.encoder, ".tflite")) {
      InitLiteRt(ReadFile(mgr, config.omnilingual_llm.encoder));
      return;
    }
    {
      auto buf = ReadFile(mgr, config.omnilingual_llm.encoder);
      InitEncoder(buf.data(), buf.size());
    }
  }

  std::vector<Ort::Value> ForwardEncoder(Ort::Value samples,
                                         Ort::Value lengths) {
    auto mem_info =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    auto shape = samples.GetTensorTypeAndShapeInfo().GetShape();
    Ort::Value input_2d{nullptr};
    const Ort::Value *in_ptr = &samples;
    if (shape.size() == 3 && shape[2] == 1) {
      std::array<int64_t, 2> shape2d{shape[0], shape[1]};
      input_2d = Ort::Value::CreateTensor<float>(
          mem_info, const_cast<float *>(samples.GetTensorData<float>()),
          static_cast<size_t>(shape[0] * shape[1]), shape2d.data(), 2);
      in_ptr = &input_2d;
    }

#if SHERPA_ONNX_ENABLE_LITERT
    if (litert_) {
      Ort::Value to_run =
          in_ptr == &samples ? std::move(samples) : std::move(input_2d);
      return litert_->Run(std::move(to_run), lengths, meta_.subsampling_factor,
                          allocator_);
    }
#endif

    auto out = encoder_sess_->Run({}, encoder_input_names_ptr_.data(), in_ptr,
                                  1, encoder_output_names_ptr_.data(),
                                  encoder_output_names_ptr_.size());

    auto out_shape = out[0].GetTensorTypeAndShapeInfo().GetShape();
    int64_t batch = out_shape[0];
    int64_t max_frames = out_shape[1];
    std::array<int64_t, 1> len_shape{batch};
    Ort::Value out_lengths =
        Ort::Value::CreateTensor<int64_t>(allocator_, len_shape.data(), 1);
    const auto *in_lens = lengths.GetTensorData<int64_t>();
    auto *dst_lens = out_lengths.GetTensorMutableData<int64_t>();
    const int32_t sub = std::max<int32_t>(1, meta_.subsampling_factor);
    for (int64_t i = 0; i < batch; ++i) {
      int64_t frames = (in_lens[i] + sub - 1) / sub;
      dst_lens[i] = std::clamp<int64_t>(frames, 1, max_frames);
    }

    std::vector<Ort::Value> ans;
    ans.reserve(2);
    ans.push_back(std::move(out[0]));
    ans.push_back(std::move(out_lengths));
    return ans;
  }

  std::tuple<Ort::Value, Ort::Value, Ort::Value> ForwardDecoder(
      Ort::Value audio_embeds, Ort::Value lang_ids, Ort::Value token_ids,
      Ort::Value past_k, Ort::Value past_v) {
    std::array<Ort::Value, 5> inputs = {
        std::move(audio_embeds), std::move(lang_ids), std::move(token_ids),
        std::move(past_k), std::move(past_v)};
    auto out = decoder_sess_->Run(
        {}, decoder_input_names_ptr_.data(), inputs.data(), inputs.size(),
        decoder_output_names_ptr_.data(), decoder_output_names_ptr_.size());
    return {std::move(out[0]), std::move(out[1]), std::move(out[2])};
  }

  std::pair<Ort::Value, Ort::Value> GetInitialKVCache() {
    std::array<int64_t, 5> shape{meta_.num_decoder_layers, 1,
                                 meta_.num_kv_heads, 0, meta_.head_dim};
    auto k = Ort::Value::CreateTensor<float>(allocator_, shape.data(), 5);
    auto v = Ort::Value::CreateTensor<float>(allocator_, shape.data(), 5);
    return {std::move(k), std::move(v)};
  }

  OrtAllocator *Allocator() { return allocator_; }
  const OfflineOmnilingualAsrLlmModelMetaData &GetModelMetadata() const {
    return meta_;
  }
  int32_t FixedEncoderSamples() const { return fixed_samples_; }
  int32_t FixedEncoderBatch() const { return fixed_batch_; }
  bool CanBatchEncoder() const { return fixed_batch_ > 1; }

 private:
  void InitDecoder(void *model_data, size_t model_data_length) {
    if (model_data) {
      decoder_sess_ = std::make_unique<Ort::Session>(
          env_, model_data, model_data_length, sess_opts_);
    }
    GetInputNames(decoder_sess_.get(), &decoder_input_names_,
                  &decoder_input_names_ptr_);
    GetOutputNames(decoder_sess_.get(), &decoder_output_names_,
                   &decoder_output_names_ptr_);

    Ort::ModelMetadata meta_data = decoder_sess_->GetModelMetadata();
    if (config_.debug) {
      std::ostringstream os;
      os << "---omnilingual-asr-llm decoder---\n";
      PrintModelMetadata(os, meta_data);
      SHERPA_ONNX_LOGE("%s\n", os.str().c_str());
    }

    Ort::AllocatorWithDefaultOptions allocator;
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(meta_.sample_rate, "sample_rate",
                                            16000);
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(meta_.vocab_size, "vocab_size",
                                            10288);
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(meta_.model_dim, "model_dim", 4096);
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(meta_.subsampling_factor,
                                            "subsampling_factor", 320);
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(meta_.num_decoder_layers,
                                            "num_decoder_layers", 12);
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(meta_.num_kv_heads, "num_kv_heads",
                                            8);
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(meta_.head_dim, "head_dim", 512);
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(meta_.bos_id, "bos_id", 0);
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(meta_.pad_id, "pad_id", 1);
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(meta_.eos_id, "eos_id", 2);
    int32_t has_lang = 1;
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(has_lang, "has_lang_embeddings", 1);
    meta_.has_lang_embeddings = has_lang != 0;
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(meta_.max_seq_len, "max_seq_len",
                                            8192);

    std::string lang_mapping_str;
    SHERPA_ONNX_READ_META_DATA_STR_ALLOW_EMPTY(lang_mapping_str,
                                               "lang_mapping");
    ParseLangMapping(lang_mapping_str, &meta_.lang2id);
  }

  void InitEncoder(void *model_data, size_t model_data_length) {
    if (model_data) {
      encoder_sess_ = std::make_unique<Ort::Session>(
          env_, model_data, model_data_length, sess_opts_);
    }
    GetInputNames(encoder_sess_.get(), &encoder_input_names_,
                  &encoder_input_names_ptr_);
    GetOutputNames(encoder_sess_.get(), &encoder_output_names_,
                   &encoder_output_names_ptr_);
  }

  void InitLiteRt(std::vector<char> asset) {
#if SHERPA_ONNX_ENABLE_LITERT
    litert_ = std::make_unique<OfflineFixedLiteRtEncoder>(
        config_, config_.omnilingual_llm.encoder, std::move(asset));
    fixed_samples_ = litert_->InputLength();
    fixed_batch_ = litert_->Batch();
#else
    (void)asset;
    SHERPA_ONNX_LOGE(
        "Rebuild with SHERPA_ONNX_ENABLE_LITERT=ON for a .tflite OmniASR-LLM "
        "encoder");
    SHERPA_ONNX_EXIT(-1);
#endif
  }

  OfflineModelConfig config_;
  OfflineOmnilingualAsrLlmModelMetaData meta_;
  Ort::Env env_;
  Ort::SessionOptions sess_opts_;
  Ort::AllocatorWithDefaultOptions allocator_;

  std::unique_ptr<Ort::Session> encoder_sess_;
  std::unique_ptr<Ort::Session> decoder_sess_;

  std::vector<std::string> encoder_input_names_;
  std::vector<const char *> encoder_input_names_ptr_;
  std::vector<std::string> encoder_output_names_;
  std::vector<const char *> encoder_output_names_ptr_;

  std::vector<std::string> decoder_input_names_;
  std::vector<const char *> decoder_input_names_ptr_;
  std::vector<std::string> decoder_output_names_;
  std::vector<const char *> decoder_output_names_ptr_;

  int32_t fixed_samples_ = 0;
  int32_t fixed_batch_ = 0;
#if SHERPA_ONNX_ENABLE_LITERT
  std::unique_ptr<OfflineFixedLiteRtEncoder> litert_;
#endif
};

OfflineOmnilingualAsrLlmModel::OfflineOmnilingualAsrLlmModel(
    const OfflineModelConfig &config)
    : impl_(std::make_unique<Impl>(config)) {}

template <typename Manager>
OfflineOmnilingualAsrLlmModel::OfflineOmnilingualAsrLlmModel(
    Manager *mgr, const OfflineModelConfig &config)
    : impl_(std::make_unique<Impl>(mgr, config)) {}

OfflineOmnilingualAsrLlmModel::~OfflineOmnilingualAsrLlmModel() = default;

std::vector<Ort::Value> OfflineOmnilingualAsrLlmModel::ForwardEncoder(
    Ort::Value samples, Ort::Value lengths) const {
  return impl_->ForwardEncoder(std::move(samples), std::move(lengths));
}

std::tuple<Ort::Value, Ort::Value, Ort::Value>
OfflineOmnilingualAsrLlmModel::ForwardDecoder(Ort::Value audio_embeds,
                                              Ort::Value lang_ids,
                                              Ort::Value token_ids,
                                              Ort::Value past_k,
                                              Ort::Value past_v) const {
  return impl_->ForwardDecoder(std::move(audio_embeds), std::move(lang_ids),
                               std::move(token_ids), std::move(past_k),
                               std::move(past_v));
}

std::pair<Ort::Value, Ort::Value>
OfflineOmnilingualAsrLlmModel::GetInitialKVCache() const {
  return impl_->GetInitialKVCache();
}

void OfflineOmnilingualAsrLlmModel::NormalizeWaveform(float *samples,
                                                      int32_t num_samples,
                                                      int32_t dim) {
  const int64_t total = static_cast<int64_t>(num_samples) * dim;
  if (total <= 0) return;
  double sum = 0.0;
  for (int64_t i = 0; i < total; ++i) sum += samples[i];
  const double mean = sum / static_cast<double>(total);
  double sq = 0.0;
  for (int64_t i = 0; i < total; ++i) {
    double d = samples[i] - mean;
    sq += d * d;
  }
  const float inv_std =
      1.0f /
      std::sqrt(static_cast<float>(sq / static_cast<double>(total)) + 1e-7f);
  const float fmean = static_cast<float>(mean);
  for (int64_t i = 0; i < total; ++i) {
    samples[i] = (samples[i] - fmean) * inv_std;
  }
}

OrtAllocator *OfflineOmnilingualAsrLlmModel::Allocator() const {
  return impl_->Allocator();
}

const OfflineOmnilingualAsrLlmModelMetaData &
OfflineOmnilingualAsrLlmModel::GetModelMetadata() const {
  return impl_->GetModelMetadata();
}

int32_t OfflineOmnilingualAsrLlmModel::FixedEncoderSamples() const {
  return impl_->FixedEncoderSamples();
}

int32_t OfflineOmnilingualAsrLlmModel::FixedEncoderBatch() const {
  return impl_->FixedEncoderBatch();
}

bool OfflineOmnilingualAsrLlmModel::CanBatchEncoder() const {
  return impl_->CanBatchEncoder();
}

#if __ANDROID_API__ >= 9
template OfflineOmnilingualAsrLlmModel::OfflineOmnilingualAsrLlmModel(
    AAssetManager *mgr, const OfflineModelConfig &config);
#endif

#if __OHOS__
template OfflineOmnilingualAsrLlmModel::OfflineOmnilingualAsrLlmModel(
    NativeResourceManager *mgr, const OfflineModelConfig &config);
#endif

}  // namespace sherpa_onnx
