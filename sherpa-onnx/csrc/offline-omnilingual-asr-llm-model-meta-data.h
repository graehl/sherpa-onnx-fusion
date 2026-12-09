// sherpa-onnx/csrc/offline-omnilingual-asr-llm-model-meta-data.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_OFFLINE_OMNILINGUAL_ASR_LLM_MODEL_META_DATA_H_
#define SHERPA_ONNX_CSRC_OFFLINE_OMNILINGUAL_ASR_LLM_MODEL_META_DATA_H_

#include <cstdint>
#include <string>
#include <unordered_map>

namespace sherpa_onnx {

struct OfflineOmnilingualAsrLlmModelMetaData {
  int32_t sample_rate = 16000;
  int32_t vocab_size = 10288;
  int32_t model_dim = 4096;
  int32_t subsampling_factor = 320;
  int32_t num_decoder_layers = 12;
  int32_t num_kv_heads = 8;
  int32_t head_dim = 512;
  int32_t bos_id = 0;
  int32_t pad_id = 1;
  int32_t eos_id = 2;
  bool has_lang_embeddings = true;
  int32_t max_seq_len = 8192;
  std::unordered_map<std::string, int64_t> lang2id;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_OMNILINGUAL_ASR_LLM_MODEL_META_DATA_H_
