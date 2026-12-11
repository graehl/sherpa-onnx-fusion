// sherpa-onnx/csrc/speech-token-bounds.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/speech-token-bounds.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/offline-stream.h"

namespace sherpa_onnx {

bool SpeechTokenBoundsConfig::ParseJson(const std::string &spec,
                                        SpeechTokenBoundsConfig *out) {
  if (!out) return false;
  *out = SpeechTokenBoundsConfig{};
  if (spec.empty()) return true;

  std::string raw;
  if (spec[0] == '@') {
    const std::string path = spec.substr(1);
    std::ifstream is(path);
    if (!is) {
      SHERPA_ONNX_LOGE("Cannot open --speech-token-bounds file '%s'",
                       path.c_str());
      return false;
    }
    std::ostringstream ss;
    ss << is.rdbuf();
    raw = ss.str();
  } else {
    raw = spec;
  }

  nlohmann::json j;
  try {
    j = nlohmann::json::parse(raw);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Invalid JSON in --speech-token-bounds: %s", e.what());
    return false;
  }
  if (!j.is_object()) {
    SHERPA_ONNX_LOGE("--speech-token-bounds must be a JSON object");
    return false;
  }

  auto read_float = [&](const char *key, float *dst) -> bool {
    auto it = j.find(key);
    if (it == j.end()) return true;
    if (!it->is_number()) {
      SHERPA_ONNX_LOGE("--speech-token-bounds.%s must be a number", key);
      return false;
    }
    *dst = it->get<float>();
    return true;
  };
  auto read_int = [&](const char *key, int32_t *dst) -> bool {
    auto it = j.find(key);
    if (it == j.end()) return true;
    if (!it->is_number_integer()) {
      SHERPA_ONNX_LOGE("--speech-token-bounds.%s must be an integer", key);
      return false;
    }
    *dst = it->get<int32_t>();
    return true;
  };

  for (auto it = j.begin(); it != j.end(); ++it) {
    const auto &k = it.key();
    if (k != "min_silence_seconds" && k != "min_tokens_per_second" &&
        k != "min_tokens_floor" && k != "max_tokens_per_second" &&
        k != "max_tokens_pad" && k != "noise_margin_db" &&
        k != "min_rms_dbfs") {
      SHERPA_ONNX_LOGE("Unknown key '%s' in --speech-token-bounds", k.c_str());
      return false;
    }
  }

  if (!read_float("min_silence_seconds", &out->min_silence_seconds) ||
      !read_float("min_tokens_per_second", &out->min_tokens_per_second) ||
      !read_int("min_tokens_floor", &out->min_tokens_floor) ||
      !read_float("max_tokens_per_second", &out->max_tokens_per_second) ||
      !read_int("max_tokens_pad", &out->max_tokens_pad) ||
      !read_float("noise_margin_db", &out->noise_margin_db) ||
      !read_float("min_rms_dbfs", &out->min_rms_dbfs)) {
    return false;
  }
  return out->Validate();
}

bool SpeechTokenBoundsConfig::Validate() const {
  if (!(min_silence_seconds >= 0.0f)) {
    SHERPA_ONNX_LOGE("speech-token-bounds.min_silence_seconds must be >= 0");
    return false;
  }
  if (!(min_tokens_per_second >= 0.0f)) {
    SHERPA_ONNX_LOGE("speech-token-bounds.min_tokens_per_second must be >= 0");
    return false;
  }
  if (min_tokens_floor < 0) {
    SHERPA_ONNX_LOGE("speech-token-bounds.min_tokens_floor must be >= 0");
    return false;
  }
  if (!(max_tokens_per_second >= 0.0f)) {
    SHERPA_ONNX_LOGE("speech-token-bounds.max_tokens_per_second must be >= 0");
    return false;
  }
  if (max_tokens_pad < 0) {
    SHERPA_ONNX_LOGE("speech-token-bounds.max_tokens_pad must be >= 0");
    return false;
  }
  if (!(noise_margin_db >= 0.0f)) {
    SHERPA_ONNX_LOGE("speech-token-bounds.noise_margin_db must be >= 0");
    return false;
  }
  if (max_tokens_per_second > 0.0f &&
      min_tokens_per_second > max_tokens_per_second) {
    SHERPA_ONNX_LOGE(
        "speech-token-bounds.min_tokens_per_second (%g) > "
        "max_tokens_per_second (%g)",
        min_tokens_per_second, max_tokens_per_second);
    return false;
  }
  return true;
}

std::string SpeechTokenBoundsConfig::ToString() const {
  std::ostringstream os;
  os << "SpeechTokenBoundsConfig("
     << "min_silence_seconds=" << min_silence_seconds << ", "
     << "min_tokens_per_second=" << min_tokens_per_second << ", "
     << "min_tokens_floor=" << min_tokens_floor << ", "
     << "max_tokens_per_second=" << max_tokens_per_second << ", "
     << "max_tokens_pad=" << max_tokens_pad << ", "
     << "noise_margin_db=" << noise_margin_db << ", "
     << "min_rms_dbfs=" << min_rms_dbfs << ")";
  return os.str();
}

std::vector<float> ComputeFrameRmsDbfs(const float *waveform, int32_t n,
                                       int32_t sampling_rate,
                                       int32_t frame_ms) {
  std::vector<float> out;
  if (!waveform || n <= 0 || sampling_rate <= 0 || frame_ms <= 0) {
    return out;
  }
  const int32_t frame_samples = std::max<int32_t>(
      1, static_cast<int32_t>(static_cast<int64_t>(sampling_rate) * frame_ms /
                              1000));
  const int32_t num_frames = (n + frame_samples - 1) / frame_samples;
  out.reserve(num_frames);
  for (int32_t start = 0; start < n; start += frame_samples) {
    const int32_t end = std::min<int32_t>(start + frame_samples, n);
    double sum_sq = 0.0;
    for (int32_t i = start; i < end; ++i) {
      const double v = waveform[i];
      sum_sq += v * v;
    }
    const double mean_sq = sum_sq / static_cast<double>(end - start);
    out.push_back(static_cast<float>(10.0 * std::log10(mean_sq + 1e-12)));
  }
  return out;
}

float EstimateSpeechSeconds(const std::vector<float> &frame_rms_dbfs,
                            int32_t frame_ms,
                            const SpeechTokenBoundsConfig &config) {
  if (frame_rms_dbfs.empty() || frame_ms <= 0) return 0.0f;

  const float max_rms =
      *std::max_element(frame_rms_dbfs.begin(), frame_rms_dbfs.end());
  if (max_rms < config.min_rms_dbfs) return 0.0f;

  // Estimate stationary background noise floor from the 15th percentile frame.
  std::vector<float> sorted = frame_rms_dbfs;
  const size_t p15 = sorted.size() * 15 / 100;
  std::nth_element(sorted.begin(), sorted.begin() + p15, sorted.end());
  const float noise_floor = sorted[p15];
  const float thresh =
      std::max(config.min_rms_dbfs, noise_floor + config.noise_margin_db);

  // If no frame exceeds noise_floor + noise_margin_db, treat flat stationary
  // noise as non-speech unless the floor itself is already strong speech-level
  // continuous energy (e.g. a clipped/continuous utterance with no pauses at
  // all: noise_floor >= -30 dBFS and max_rms - noise_floor < margin).
  const bool all_flat_stationary = (max_rms < thresh);
  if (all_flat_stationary) {
    // Pure continuous speech with zero pauses has high RMS (> -30 dBFS) and
    // natural modulation, whereas stationary background hum/noise sits lower;
    // return 0 for low-level flat noise, full duration only if strongly above
    // min_rms_dbfs + 20 dB.
    if (noise_floor < config.min_rms_dbfs + 20.0f) return 0.0f;
    return static_cast<float>(frame_rms_dbfs.size()) *
           (static_cast<float>(frame_ms) / 1000.0f);
  }

  const float frame_sec = static_cast<float>(frame_ms) / 1000.0f;
  const int32_t max_pause_frames = static_cast<int32_t>(
      std::floor(config.min_silence_seconds / frame_sec + 1e-6f));

  const size_t n = frame_rms_dbfs.size();
  int32_t kept_frames = 0;
  size_t i = 0;
  while (i < n) {
    if (frame_rms_dbfs[i] >= thresh) {
      ++kept_frames;
      ++i;
      continue;
    }
    size_t j = i;
    while (j < n && frame_rms_dbfs[j] < thresh) ++j;
    const int32_t run_len = static_cast<int32_t>(j - i);
    // Keep brief pauses (<= min_silence_seconds); excise longer silence/noise.
    if (run_len <= max_pause_frames) {
      kept_frames += run_len;
    }
    i = j;
  }
  return static_cast<float>(kept_frames) * frame_sec;
}

SpeechTokenBounds ComputeSpeechTokenBounds(
    const OfflineStream &stream, const SpeechTokenBoundsConfig &config,
    int32_t model_max_ctx, int32_t fallback_max_tokens_per_second) {
  SpeechTokenBounds bounds;
  float speech_sec = -1.0f;
  if (stream.HasOption("speech_seconds")) {
    speech_sec = stream.GetOptionFloat("speech_seconds", -1.0f);
  }
  if (speech_sec < 0.0f) {
    speech_sec =
        EstimateSpeechSeconds(stream.FrameRmsDbfs(), kSpeechRmsFrameMs, config);
  }
  bounds.speech_seconds = std::max(0.0f, speech_sec);

  const float max_rate = config.max_tokens_per_second > 0.0f
                             ? config.max_tokens_per_second
                             : static_cast<float>(std::max<int32_t>(
                                   0, fallback_max_tokens_per_second));

  if (max_rate > 0.0f) {
    const int32_t raw_max =
        static_cast<int32_t>(std::ceil(bounds.speech_seconds * max_rate)) +
        config.max_tokens_pad;
    bounds.max_tokens = std::max<int32_t>(1, raw_max);
    if (model_max_ctx > 0) {
      bounds.max_tokens = std::min(bounds.max_tokens, model_max_ctx);
    }
  } else {
    bounds.max_tokens = model_max_ctx > 0 ? model_max_ctx : 0;
  }

  if (bounds.speech_seconds > 0.0f &&
      (config.min_tokens_per_second > 0.0f || config.min_tokens_floor > 0)) {
    const int32_t raw_min = static_cast<int32_t>(
        std::floor(bounds.speech_seconds * config.min_tokens_per_second));
    bounds.min_tokens = std::max(config.min_tokens_floor, raw_min);
    if (bounds.max_tokens > 0) {
      bounds.min_tokens = std::min(bounds.min_tokens, bounds.max_tokens);
    }
  }
  return bounds;
}

SpeechTokenBounds ScaleSpeechTokenBounds(SpeechTokenBounds bounds,
                                         double fraction) {
  if (fraction >= 1) return bounds;
  fraction = std::max(fraction, 0.0);
  if (bounds.max_tokens > 0) {
    bounds.max_tokens = std::max<int32_t>(
        1, static_cast<int32_t>(std::ceil(bounds.max_tokens * fraction)));
  }
  bounds.min_tokens =
      static_cast<int32_t>(std::floor(bounds.min_tokens * fraction));
  bounds.speech_seconds = static_cast<float>(bounds.speech_seconds * fraction);
  return bounds;
}

}  // namespace sherpa_onnx
