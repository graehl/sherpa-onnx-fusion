// sherpa-onnx/csrc/offline-recognizer-cohere-transcribe-impl.h
//
// Copyright (c)  2022-2023  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_COHERE_TRANSCRIBE_IMPL_H_
#define SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_COHERE_TRANSCRIBE_IMPL_H_

#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/math.h"
#include "sherpa-onnx/csrc/offline-cohere-transcribe-beam-search.h"
#include "sherpa-onnx/csrc/offline-cohere-transcribe-decoder.h"
#include "sherpa-onnx/csrc/offline-cohere-transcribe-encoder.h"
#include "sherpa-onnx/csrc/offline-cohere-transcribe-greedy-search-decoder.h"
#include "sherpa-onnx/csrc/offline-cohere-transcribe-model.h"
#include "sherpa-onnx/csrc/offline-model-config.h"
#include "sherpa-onnx/csrc/offline-recognizer-impl.h"
#include "sherpa-onnx/csrc/offline-recognizer.h"
#include "sherpa-onnx/csrc/speech-token-bounds.h"
#include "sherpa-onnx/csrc/symbol-table.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

// The decoder in this file happily transcribes silence into hallucinated
// sentences for most languages (measured with
// sherpa-onnx-cohere-transcribe-14-lang-int8-2026-04-01: e.g. "Herr
// Präsident, meine Damen und Herren!" for de, "Sous-titrage Société
// Radio-Canada" for fr, "谢谢" for zh; only en returns an empty string), so
// digitally silent clips must be detected and short-circuited before the
// decoder runs.
//
// Silence is detected on the normalized fbank features returned by
// OfflineStream::GetFrames(). Those features are scale invariant, so the
// recording level does not matter. The fbank configuration is the same as
// for Canary (see offline-recognizer-canary-impl.h), where digital silence
// measures a max |feature| of about 0.09 while audio with content stays
// above 4 regardless of its level.
inline constexpr float kCohereSilenceFeatureAbsMax = 1.0f;

inline bool CohereHasSignal(const float *features, int32_t n) {
  float abs_max = 0;
  for (int32_t i = 0; i != n; ++i) {
    abs_max = std::max(abs_max, std::abs(features[i]));
  }

  return abs_max > kCohereSilenceFeatureAbsMax;
}

inline std::vector<std::string> CohereTranscribePromptStrings(
    bool is_v2, const std::string &language, bool use_punct, bool use_itn,
    const std::string &transcript_mode = "verbatim") {
  std::vector<std::string> prompt_str;
  if (is_v2) {
    // v2 prompt, see prompt_template/prompt_slots in the checkpoint's
    // processor_config.json: <|pnc|> is a fixed literal; transcript_mode
    // selects <|verbatim|> or <|clean|>; there is no punctuation or ITN slot,
    // so use_punct/use_itn cannot change the v2 prompt. The language
    // slot maps "auto" to <|unklang|>.
    if (transcript_mode != "verbatim" && transcript_mode != "clean") {
      return prompt_str;
    }
    prompt_str.reserve(6);
    prompt_str.emplace_back("\xe2\x96\x81");
    prompt_str.emplace_back("<|startofcontext|>");
    prompt_str.emplace_back("<|startoftranscript|>");
    prompt_str.emplace_back("<|pnc|>");
    prompt_str.push_back(std::string("<|") + transcript_mode + "|>");
    if (language == "auto") {
      prompt_str.emplace_back("<|unklang|>");
    } else {
      prompt_str.push_back(std::string("<|") + language + "|>");
    }
  } else {
    if (language == "auto") {
      // "auto" has no v1 language token; return an empty prompt
      // instead of templating <|auto|>.
      return prompt_str;
    }
    prompt_str.reserve(9);
    prompt_str.emplace_back("<|startofcontext|>");
    prompt_str.emplace_back("<|startoftranscript|>");
    prompt_str.emplace_back("<|emo:undefined|>");
    prompt_str.push_back(std::string("<|") + language + "|>");
    prompt_str.push_back(std::string("<|") + language + "|>");
    if (use_punct) {
      prompt_str.emplace_back("<|pnc|>");
    } else {
      prompt_str.emplace_back("<|nopnc|>");
    }
    if (use_itn) {
      prompt_str.emplace_back("<|itn|>");
    } else {
      prompt_str.emplace_back("<|noitn|>");
    }
    prompt_str.emplace_back("<|notimestamp|>");
    prompt_str.emplace_back("<|nodiarize|>");
  }

  return prompt_str;
}

class OfflineRecognizerCohereTranscribeImpl : public OfflineRecognizerImpl {
 public:
  explicit OfflineRecognizerCohereTranscribeImpl(
      const OfflineRecognizerConfig &config)
      : OfflineRecognizerImpl(config),
        config_(config),
        symbol_table_(config_.model_config.tokens),
        model_(std::make_unique<OfflineCohereTranscribeModel>(
            config.model_config)) {
    Init();
  }

  template <typename Manager>
  OfflineRecognizerCohereTranscribeImpl(Manager *mgr,
                                        const OfflineRecognizerConfig &config)
      : OfflineRecognizerImpl(mgr, config),
        config_(config),
        symbol_table_(mgr, config_.model_config.tokens),
        model_(std::make_unique<OfflineCohereTranscribeModel>(
            mgr, config.model_config)) {
    Init();
  }

  void Init() {
    if (config_.decoding_method == "modified_beam_search" ||
        config_.decoding_method == "prefix_beam_search" ||
        config_.decoding_method == "beam_search") {
      decoder_ = std::make_unique<OfflineCohereTranscribeBeamSearch>(
          model_.get(), symbol_table_, config_.fusion,
          config_.max_active_paths);
    } else if (config_.decoding_method == "greedy_search") {
      decoder_ = std::make_unique<OfflineCohereTranscribeGreedySearchDecoder>(
          model_.get(), config_.fusion.loop_guard);
    } else {
      SHERPA_ONNX_LOGE(
          "Unsupported decoding_method for Cohere Transcribe: '%s' "
          "(expected greedy_search, modified_beam_search, or prefix_beam_search)",
          config_.decoding_method.c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    config_.feat_config.feature_dim = 128;
    config_.feat_config.low_freq = 0;
    config_.feat_config.high_freq = 8000;
    config_.feat_config.use_nemo_fbank = true;
    config_.feat_config.nemo_sample_variance = true;
    config_.feat_config.nemo_normalize_type = "per_feature";
    // Match the original centered STFT and sample-variance normalization.
    // Dither is omitted for deterministic inference.
    config_.feat_config.dither = 0;
    config_.feat_config.normalize_samples = true;
    config_.feat_config.remove_dc_offset = false;
    config_.feat_config.window_type = "hann";
    config_.feat_config.is_librosa = true;

    encoder_ = MakeCohereTranscribeStreamEncoder(
        model_.get(), config_.model_config, &config_.feat_config);
  }

  std::unique_ptr<OfflineStream> CreateStream() const override {
    return std::make_unique<OfflineStream>(config_.feat_config);
  }

  bool HonorsEncoderOptions() const override { return true; }

  // A silent stream is never encoded, as in DecodeStream. On the GPU with
  // no --encoder.* option the encoder output stays on the device, so
  // DecodeStream encodes.
  void EncodeStreams(OfflineStream **ss, int32_t n) const override {
    if (!encoder_->Active() && Contains(config_.model_config.provider, "cuda"))
      return;
    std::vector<OfflineStream *> todo;
    for (int32_t i = 0; i != n; ++i) {
      if (!ss[i]->HasEncoderOutput() && HasSignal(ss[i]->GetFrames())) {
        todo.push_back(ss[i]);
      }
    }
    encoder_->Encode(todo.data(), static_cast<int32_t>(todo.size()));
  }

  void DecodeStreams(OfflineStream **ss, int32_t n) const override {
    if (encoder_->Active() || AnyHasEncoderOutput(ss, n)) {
      EncodeStreams(ss, n);
    }
    // batch decoding is not implemented yet
    for (int32_t i = 0; i != n; ++i) {
      DecodeStream(ss[i]);
    }
  }

  OfflineRecognizerConfig GetConfig() const override { return config_; }

 private:
  void DecodeStream(OfflineStream *s) const {
    auto language = s->GetOption("language");

    if (language.empty()) {
      language = config_.model_config.cohere_transcribe.language;
    }

    if (language.empty()) {
      SHERPA_ONNX_LOGE("Please specify a language for Cohere Transcribe");
      return;
    }
    if (!IsValidCohereTranscribeLanguage(language)) {
      SHERPA_ONNX_LOGE(
          "Invalid language: '%s'. "
          "Supported values: ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, "
          "vi, zh, auto (v2 only)",
          language.c_str());
      return;
    }

    bool use_itn = s->GetOptionInt(
        "use_itn", config_.model_config.cohere_transcribe.use_itn);

    bool use_punct = s->GetOptionInt(
        "use_punct", config_.model_config.cohere_transcribe.use_punct);

    if (!model_->IsV2() && language == "auto") {
      SHERPA_ONNX_LOGE(
          "Language 'auto' is not supported by Cohere Transcribe v1");
      return;
    }

    std::string transcript_mode = "verbatim";
    // Cohere Transcribe v2 supports the per-stream transcript_mode option.
    // The original processor accepts only "verbatim" and "clean"; v1 has
    // no transcript-mode slot and always uses the legacy prompt.
    if (model_->IsV2() && s->HasOption("transcript_mode")) {
      transcript_mode = s->GetOption("transcript_mode");
      if (transcript_mode != "verbatim" && transcript_mode != "clean") {
        SHERPA_ONNX_LOGE(
            "Invalid Cohere Transcribe v2 transcript_mode: '%s'. "
            "Expected verbatim or clean",
            transcript_mode.c_str());
        s->SetResult(OfflineRecognitionResult());
        return;
      }
    }

    auto prompt_str = CohereTranscribePromptStrings(
        model_->IsV2(), language, use_punct, use_itn, transcript_mode);

    if (model_->IsV2()) {
      if (!use_punct) {
        static std::once_flag punct_flag;
        std::call_once(punct_flag, []() {
          SHERPA_ONNX_LOGE(
              "use_punct has no effect on the Cohere Transcribe v2 prompt");
        });
      }
      if (!use_itn) {
        static std::once_flag itn_flag;
        std::call_once(itn_flag, []() {
          SHERPA_ONNX_LOGE(
              "use_itn has no effect on the Cohere Transcribe v2 prompt");
        });
      }
    }

    std::vector<int64_t> prompt_ids;
    prompt_ids.reserve(prompt_str.size());
    for (const auto &str : prompt_str) {
      if (!symbol_table_.Contains(str)) {
        SHERPA_ONNX_LOGE(
            "Cohere Transcribe cannot find prompt token '%s' in tokens",
            str.c_str());
        s->SetResult(OfflineRecognitionResult());
        return;
      }
      prompt_ids.push_back(symbol_table_[str]);
    }

    if (!symbol_table_.Contains("<|endoftext|>")) {
      SHERPA_ONNX_LOGE(
          "Cohere Transcribe cannot find prompt token '<|endoftext|>' in "
          "tokens");
      s->SetResult(OfflineRecognitionResult());
      return;
    }
    int64_t eos = symbol_table_["<|endoftext|>"];

    auto memory_info =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

    int32_t feat_dim = s->FeatureDim();
    std::vector<float> f = s->GetFrames();
    int32_t num_frames = f.size() / feat_dim;

    if (!HasSignal(f)) {
      // The whole clip is silence. Return an empty result before the
      // encoder/decoder run, so they cannot hallucinate text for silent
      // audio.
      OfflineRecognitionResult r;
      s->SetResult(r);
      return;
    }

    try {
      OfflineCohereTranscribeDecoderResult result;
      if (s->HasEncoderOutput()) {
        // The pieces of a long utterance are searched one at a time and
        // their tokens joined; an utterance encoded whole is one piece.
        int32_t item = 0;
        auto batch = s->TakeEncoderOutput(&item);
        const auto pieces = batch->Pieces(item);
        for (const auto &piece : pieces) {
          if (piece.begin == piece.end) continue;
          const int32_t piece_frames =
              std::min(piece.input_end, num_frames) - piece.input_begin;
          // A silent piece of a recording has no text, like a silent clip.
          if (pieces.size() > 1 &&
              !HasSignal({f.begin() + piece.input_begin * feat_dim,
                          f.begin() +
                              (piece.input_begin + piece_frames) * feat_dim})) {
            continue;
          }
          auto tokens =
              Search(s,
                     CohereTranscribeCrossAttention(model_.get(), *batch, item,
                                                    piece.begin, piece.end),
                     prompt_ids, eos,
                     (piece.end - piece.begin) * kCohereSubsamplingFactor,
                     static_cast<double>(piece_frames) / num_frames);
          result.tokens.insert(result.tokens.end(), tokens.begin(),
                               tokens.end());
        }
      } else {
        f = Transpose(f.data(), num_frames, feat_dim);
        // now f is (1, feat_dim, num_frames)
        std::array<int64_t, 3> shape{1, feat_dim, num_frames};
        Ort::Value mel = Ort::Value::CreateTensor(
            memory_info, f.data(), f.size(), shape.data(), shape.size());
        result.tokens = Search(s, model_->ForwardEncoder(std::move(mel)),
                               prompt_ids, eos, num_frames, 1.0);
      }

      auto r = Convert(result, symbol_table_);
      s->SetResult(r);
    } catch (const Ort::Exception &ex) {
      SHERPA_ONNX_LOGE(
          "\n\nCaught exception:\n\n%s\n\nReturn an empty result. Number of "
          "input frames: %d.",
          ex.what(), num_frames);
      return;
    }
  }

 private:
  // One search over cross-attention keys and values that came from
  // `num_feature_frames` feature frames, `fraction` of the stream's;
  // returns its tokens.
  std::vector<int32_t> Search(OfflineStream *s,
                              std::pair<Ort::Value, Ort::Value> cross_kv,
                              const std::vector<int64_t> &prompt_ids,
                              int64_t eos, int32_t num_feature_frames,
                              double fraction) const {
    std::vector<OfflineCohereTranscribeDecoderResult> results;
    if (!config_.fusion.speech_token_bounds.empty()) {
      if (auto *beam = dynamic_cast<OfflineCohereTranscribeBeamSearch *>(
              decoder_.get())) {
        SpeechTokenBoundsConfig sb_cfg;
        if (SpeechTokenBoundsConfig::ParseJson(
                config_.fusion.speech_token_bounds, &sb_cfg)) {
          auto tb = ScaleSpeechTokenBounds(
              ComputeSpeechTokenBounds(*s, sb_cfg, model_->GetMaxSeqLen(),
                                       /*fallback_max_tokens_per_second=*/12),
              fraction);
          results = beam->DecodeWithBounds(
              std::move(cross_kv.first), std::move(cross_kv.second), prompt_ids,
              eos, tb.max_tokens, tb.min_tokens);
        }
      }
    }
    if (results.empty()) {
      results = decoder_->Decode(std::move(cross_kv.first),
                                 std::move(cross_kv.second), prompt_ids, eos,
                                 num_feature_frames);
    }
    return std::move(results[0].tokens);
  }

  // CohereHasSignal on the stream's features normalized per feature, where
  // with windows on the encoder rather than the stream normalizes them.
  bool HasSignal(const std::vector<float> &f) const {
    if (config_.feat_config.nemo_normalize_in_stream || f.empty()) {
      return CohereHasSignal(f.data(), static_cast<int32_t>(f.size()));
    }
    const int32_t dim = config_.feat_config.feature_dim;
    std::vector<float> g = f;
    NemoNormalizePerFeature(g.data(), static_cast<int32_t>(g.size()) / dim,
                            dim);
    return CohereHasSignal(g.data(), static_cast<int32_t>(g.size()));
  }

  OfflineRecognitionResult Convert(
      const OfflineCohereTranscribeDecoderResult &src,
      const SymbolTable &sym_table) const {
    OfflineRecognitionResult r;
    r.tokens.reserve(src.tokens.size());

    std::string text;

    for (auto i : src.tokens) {
      if (!sym_table.Contains(i)) {
        continue;
      }

      // See offline-recognizer-whisper-impl.h: ITN must run on the
      // concatenated text, not on individual byte-level-BPE tokens.
      std::string s = sym_table[i];

      text += s;
      r.tokens.push_back(s);
    }

    text = ApplyInverseTextNormalization(text);
    text = ApplyHomophoneReplacer(std::move(text));

    r.text = text;

    return r;
  }

 private:
  OfflineRecognizerConfig config_;
  SymbolTable symbol_table_;
  std::unique_ptr<OfflineCohereTranscribeModel> model_;
  std::unique_ptr<OfflineCohereTranscribeDecoder> decoder_;
  std::unique_ptr<OfflineStreamEncoder> encoder_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_COHERE_TRANSCRIBE_IMPL_H_
