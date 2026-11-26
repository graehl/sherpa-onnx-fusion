// sherpa-onnx/csrc/vad-model-config.h
//
// Copyright (c)  2023  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_VAD_MODEL_CONFIG_H_
#define SHERPA_ONNX_CSRC_VAD_MODEL_CONFIG_H_

#include <string>

#include "sherpa-onnx/csrc/parse-options.h"
#include "sherpa-onnx/csrc/fire-red-vad-model-config.h"
#include "sherpa-onnx/csrc/silero-vad-model-config.h"
#include "sherpa-onnx/csrc/ten-vad-model-config.h"

namespace sherpa_onnx {

struct VadModelConfig {
  SileroVadModelConfig silero_vad;
  TenVadModelConfig ten_vad;
  FireRedVadModelConfig fire_red_vad;

  // VAD models determine their sample rate from metadata; this field is
  // retained for source compatibility and ignored.
  // Keep the deprecated annotation in the public C API. An attribute here
  // also warns every internal constructor, parser, and ToString() call.
  int32_t sample_rate = 16000;
  int32_t num_threads = 1;
  std::string provider = "cpu";

  // true to show debug information when loading models
  bool debug = false;

  // Segment edge context, in seconds: recorded audio kept before a segment's
  // detected start and after its detected end, beyond the detector's own
  // two windows of lead. A recognizer can lose the first or last word of a
  // segment cut at the detected boundary. trail_context is limited to the
  // model's min_silence_duration, the audio seen when a segment closes.
  float lead_context = 0;
  float trail_context = 0;

  VadModelConfig() = default;

  VadModelConfig(const SileroVadModelConfig &silero_vad,
                 const TenVadModelConfig &ten_vad,
                 const FireRedVadModelConfig &fire_red_vad, int32_t sample_rate,
                 int32_t num_threads, const std::string &provider, bool debug)
      : silero_vad(silero_vad),
        ten_vad(ten_vad),
        fire_red_vad(fire_red_vad),
        sample_rate(sample_rate),
        num_threads(num_threads),
        provider(provider),
        debug(debug) {}

  void Register(ParseOptions *po);
  bool Validate() const;

  // Like Validate(), for model files given by a resource manager (Android
  // asset manager / OHOS native resource manager): model paths in
  // `silero_vad` and `ten_vad` are relative to the resource root.
  template <typename Manager>
  bool Validate(Manager *mgr) const;

  std::string ToString() const;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_VAD_MODEL_CONFIG_H_
