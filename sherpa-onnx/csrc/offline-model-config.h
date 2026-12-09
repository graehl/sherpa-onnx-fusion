// sherpa-onnx/csrc/offline-model-config.h
//
// Copyright (c)  2023  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_OFFLINE_MODEL_CONFIG_H_
#define SHERPA_ONNX_CSRC_OFFLINE_MODEL_CONFIG_H_

#include <string>

#include "sherpa-onnx/csrc/kaldi-model-config.h"
#include "sherpa-onnx/csrc/offline-canary-model-config.h"
#include "sherpa-onnx/csrc/offline-cohere-transcribe-model-config.h"
#include "sherpa-onnx/csrc/offline-dolphin-model-config.h"
#include "sherpa-onnx/csrc/offline-encoder-window.h"
#include "sherpa-onnx/csrc/offline-fire-red-asr-ctc-model-config.h"
#include "sherpa-onnx/csrc/offline-fire-red-asr-model-config.h"
#include "sherpa-onnx/csrc/offline-funasr-nano-model-config.h"
#include "sherpa-onnx/csrc/offline-medasr-ctc-model-config.h"
#include "sherpa-onnx/csrc/offline-qwen3-asr-model-config.h"
#include "sherpa-onnx/csrc/offline-moonshine-model-config.h"
#include "sherpa-onnx/csrc/offline-nemo-enc-dec-ctc-model-config.h"
#include "sherpa-onnx/csrc/offline-omnilingual-asr-ctc-model-config.h"
#include "sherpa-onnx/csrc/offline-omnilingual-asr-llm-model-config.h"
#include "sherpa-onnx/csrc/offline-paraformer-model-config.h"
#include "sherpa-onnx/csrc/offline-sense-voice-model-config.h"
#include "sherpa-onnx/csrc/offline-tdnn-model-config.h"
#include "sherpa-onnx/csrc/offline-transducer-model-config.h"
#include "sherpa-onnx/csrc/offline-w2v-bert-ctc-model-config.h"
#include "sherpa-onnx/csrc/offline-wenet-ctc-model-config.h"
#include "sherpa-onnx/csrc/offline-whisper-model-config.h"
#include "sherpa-onnx/csrc/offline-zipformer-ctc-model-config.h"

namespace sherpa_onnx {

struct OfflineModelConfig {
  OfflineTransducerModelConfig transducer;
  OfflineParaformerModelConfig paraformer;
  OfflineNemoEncDecCtcModelConfig nemo_ctc;
  OfflineWhisperModelConfig whisper;
  OfflineFireRedAsrModelConfig fire_red_asr;
  OfflineTdnnModelConfig tdnn;
  OfflineZipformerCtcModelConfig zipformer_ctc;
  OfflineWenetCtcModelConfig wenet_ctc;
  OfflineSenseVoiceModelConfig sense_voice;
  OfflineMoonshineModelConfig moonshine;
  OfflineDolphinModelConfig dolphin;
  OfflineCanaryModelConfig canary;
  OfflineCohereTranscribeModelConfig cohere_transcribe;
  OfflineOmnilingualAsrCtcModelConfig omnilingual;
  OfflineOmnilingualAsrLlmModelConfig omnilingual_llm;
  OfflineFunASRNanoModelConfig funasr_nano;
  OfflineMedAsrCtcModelConfig medasr;
  OfflineFireRedAsrCtcModelConfig fire_red_asr_ctc;
  OfflineQwen3ASRModelConfig qwen3_asr;
  OfflineW2vBertCtcModelConfig w2v_bert_ctc;
  KaldiModelConfig kaldi;
  std::string telespeech_ctc;
  // Where LiteRT finds its accelerator library (for a Pixel,
  // libLiteRtDispatch_GoogleTensor.so); used with a .tflite model and
  // --provider=npu. See offline-w2v-bert-ctc-litert-model.h.
  std::string litert_dispatch_dir;
  // WINDOW_S:OVERLAP_S:SLACK_S, how a .tflite model runs an utterance longer
  // than its window length; empty: windows of its longest length.
  std::string litert_window;
  // A LiteRtEnvironment the caller owns, for a .tflite model to be built in
  // instead of its own, so that it shares the caller's device context (e.g.
  // with an MT engine). Borrowed: it must outlive the recognizer, and the
  // caller configures it, so litert_dispatch_dir must be empty. Set only
  // through the API (SherpaOnnxCreateOfflineRecognizerWithLiteRtEnvironment),
  // not an option; nullptr: the model creates and owns its environment.
  void *litert_environment = nullptr;
  // --encoder.*: how the encoder runs, e.g. a long utterance in windows.
  OfflineEncoderConfig encoder;

  std::string tokens;
  int32_t num_threads = 2;
  bool debug = false;
  std::string provider = "cpu";

  // With the help of this field, we only need to load the model once
  // instead of twice; and therefore it reduces initialization time.
  //
  // Valid values:
  //  - transducer. The given model is from icefall
  //  - paraformer. It is a paraformer model
  //  - nemo_ctc. It is a NeMo CTC model.
  //
  // All other values are invalid and lead to loading the model twice.
  std::string model_type;

  std::string modeling_unit = "cjkchar";
  std::string bpe_vocab;

  OfflineModelConfig() = default;
  OfflineModelConfig(const OfflineTransducerModelConfig &transducer,
                     const OfflineParaformerModelConfig &paraformer,
                     const OfflineNemoEncDecCtcModelConfig &nemo_ctc,
                     const OfflineWhisperModelConfig &whisper,
                     const OfflineFireRedAsrModelConfig &fire_red_asr,
                     const OfflineTdnnModelConfig &tdnn,
                     const OfflineZipformerCtcModelConfig &zipformer_ctc,
                     const OfflineWenetCtcModelConfig &wenet_ctc,
                     const OfflineSenseVoiceModelConfig &sense_voice,
                     const OfflineMoonshineModelConfig &moonshine,
                     const OfflineDolphinModelConfig &dolphin,
                     const OfflineCanaryModelConfig &canary,
                     const OfflineCohereTranscribeModelConfig
                         &cohere_transcribe,
                     const OfflineOmnilingualAsrCtcModelConfig &omnilingual,
                     const OfflineFunASRNanoModelConfig &funasr_nano,
                     const OfflineMedAsrCtcModelConfig &medasr,
                     const OfflineFireRedAsrCtcModelConfig &fire_red_asr_ctc,
                     const OfflineQwen3ASRModelConfig &qwen3_asr,
                     const OfflineW2vBertCtcModelConfig &w2v_bert_ctc,
                     const KaldiModelConfig &kaldi,
                     const std::string &telespeech_ctc,
                     const std::string &tokens, int32_t num_threads, bool debug,
                     const std::string &provider, const std::string &model_type,
                     const std::string &modeling_unit,
                     const std::string &bpe_vocab)
      : transducer(transducer),
        paraformer(paraformer),
        nemo_ctc(nemo_ctc),
        whisper(whisper),
        fire_red_asr(fire_red_asr),
        tdnn(tdnn),
        zipformer_ctc(zipformer_ctc),
        wenet_ctc(wenet_ctc),
        sense_voice(sense_voice),
        moonshine(moonshine),
        dolphin(dolphin),
        canary(canary),
        cohere_transcribe(cohere_transcribe),
        omnilingual(omnilingual),
        funasr_nano(funasr_nano),
        medasr(medasr),
        fire_red_asr_ctc(fire_red_asr_ctc),
        qwen3_asr(qwen3_asr),
        w2v_bert_ctc(w2v_bert_ctc),
        kaldi(kaldi),
        telespeech_ctc(telespeech_ctc),
        tokens(tokens),
        num_threads(num_threads),
        debug(debug),
        provider(provider),
        model_type(model_type),
        modeling_unit(modeling_unit),
        bpe_vocab(bpe_vocab) {}

  void Register(ParseOptions *po);
  bool Validate() const;

  // Like Validate(), for files given by a resource manager (Android asset
  // manager / OHOS native resource manager): paths are relative to the
  // resource root.
  template <typename Manager>
  bool Validate(Manager *mgr) const;

  std::string ToString() const;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_MODEL_CONFIG_H_
