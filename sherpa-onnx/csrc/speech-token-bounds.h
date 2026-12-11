// sherpa-onnx/csrc/speech-token-bounds.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_SPEECH_TOKEN_BOUNDS_H_
#define SHERPA_ONNX_CSRC_SPEECH_TOKEN_BOUNDS_H_

#include <cstdint>
#include <string>
#include <vector>

namespace sherpa_onnx {

class OfflineStream;

inline constexpr int32_t kSpeechRmsFrameMs = 20;

// Safe output token bounds as a function of estimated live speech duration
// (excising contiguous silence / stationary background-noise intervals longer
// than `min_silence_seconds`).
struct SpeechTokenBoundsConfig {
  // Contiguous non-speech intervals strictly longer than this are subtracted
  // from clip duration; shorter inter-word pauses stay counted as live speech.
  float min_silence_seconds = 0.5f;

  // Lower bound rate/floor. Default 0 because a clip may contain no speech.
  float min_tokens_per_second = 0.0f;
  int32_t min_tokens_floor = 0;

  // Upper bound rate (expected from model config/training stats; <= 0 falls
  // back to the model's existing max_tokens_per_second or model_max_ctx).
  float max_tokens_per_second = 0.0f;
  int32_t max_tokens_pad = 8;

  // Frame-energy activity detector parameters.
  float noise_margin_db = 6.0f;
  float min_rms_dbfs = -50.0f;

  // Parses an inline JSON object or `@path.json`. Empty spec leaves defaults.
  static bool ParseJson(const std::string &spec, SpeechTokenBoundsConfig *out);

  bool Validate() const;
  std::string ToString() const;
};

struct SpeechTokenBounds {
  int32_t min_tokens = 0;
  int32_t max_tokens = 0;
  float speech_seconds = 0.0f;
};

// Computes per-frame RMS energy in dBFS (10 * log10(mean_sq + 1e-12)) over
// normalized PCM samples in [-1, 1].
std::vector<float> ComputeFrameRmsDbfs(const float *waveform, int32_t n,
                                       int32_t sampling_rate,
                                       int32_t frame_ms = kSpeechRmsFrameMs);

// Estimates live speech duration in seconds from frame RMS dBFS values by
// excising contiguous non-speech runs longer than `config.min_silence_seconds`.
float EstimateSpeechSeconds(const std::vector<float> &frame_rms_dbfs,
                            int32_t frame_ms,
                            const SpeechTokenBoundsConfig &config);

// Computes safe [min_tokens, max_tokens] for `stream`. If the stream sets the
// "speech_seconds" option (>= 0), that external VAD duration is used directly;
// otherwise `EstimateSpeechSeconds` is run on the stream's 20 ms RMS profile.
SpeechTokenBounds ComputeSpeechTokenBounds(
    const OfflineStream &stream, const SpeechTokenBoundsConfig &config,
    int32_t model_max_ctx, int32_t fallback_max_tokens_per_second = 0);

// The bounds for a piece of the stream that holds `fraction` of its frames,
// taking the speech to be spread evenly: a recording cut into pieces that
// are searched one at a time (EncoderOutputBatch::Pieces) must not ask of
// each piece the tokens of all of it. `fraction` >= 1 returns the bounds
// unchanged.
SpeechTokenBounds ScaleSpeechTokenBounds(SpeechTokenBounds bounds,
                                         double fraction);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_SPEECH_TOKEN_BOUNDS_H_
