// sherpa-onnx/csrc/offline-recognizer-whisper-impl.h
//
// Copyright (c)  2022-2023  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_WHISPER_IMPL_H_
#define SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_WHISPER_IMPL_H_

#include <algorithm>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/offline-model-config.h"
#include "sherpa-onnx/csrc/offline-recognizer-impl.h"
#include "sherpa-onnx/csrc/offline-recognizer.h"
#include "sherpa-onnx/csrc/offline-whisper-decoder.h"
#include "sherpa-onnx/csrc/offline-whisper-dtw.h"
#include "sherpa-onnx/csrc/offline-whisper-encoder.h"
#include "sherpa-onnx/csrc/offline-whisper-greedy-search-decoder.h"
#include "sherpa-onnx/csrc/offline-whisper-lang-probs.h"
#include "sherpa-onnx/csrc/offline-whisper-language-candidates.h"
#include "sherpa-onnx/csrc/offline-whisper-model.h"
#include "sherpa-onnx/csrc/speech-token-bounds.h"
#include "sherpa-onnx/csrc/symbol-table.h"
#include "sherpa-onnx/csrc/transpose.h"

namespace sherpa_onnx {

class OfflineRecognizerWhisperImpl : public OfflineRecognizerImpl {
 public:
  explicit OfflineRecognizerWhisperImpl(const OfflineRecognizerConfig &config)
      : OfflineRecognizerImpl(config),
        config_(config),
        symbol_table_(config_.model_config.tokens),
        model_(std::make_unique<OfflineWhisperModel>(config.model_config)) {
    Init();
  }

  template <typename Manager>
  OfflineRecognizerWhisperImpl(Manager *mgr,
                               const OfflineRecognizerConfig &config)
      : OfflineRecognizerImpl(mgr, config),
        config_(config),
        symbol_table_(mgr, config_.model_config.tokens),
        model_(
            std::make_unique<OfflineWhisperModel>(mgr, config.model_config)) {
    Init();
  }

  void Init() {
    // tokens.txt from whisper is base64 encoded, so we need to decode it
    symbol_table_.ApplyBase64Decode();
    encoder_ = MakeWhisperStreamEncoder(model_.get(), config_.model_config);

    if (config_.decoding_method == "greedy_search") {
      decoder_ = std::make_unique<OfflineWhisperGreedySearchDecoder>(
          config_.model_config.whisper, model_.get(),
          std::unique_ptr<OfflineWhisperBeamSearch>{},
          config_.fusion.loop_guard);
    } else if (config_.decoding_method == "prefix_beam_search") {
      auto beam = std::make_unique<OfflineWhisperBeamSearch>(
          model_.get(), symbol_table_, config_.fusion,
          config_.max_active_paths);
      decoder_ = std::make_unique<OfflineWhisperGreedySearchDecoder>(
          config_.model_config.whisper, model_.get(), std::move(beam));
    } else {
      SHERPA_ONNX_LOGE(
          "Whisper supports greedy_search and prefix_beam_search. Given %s",
          config_.decoding_method.c_str());
      SHERPA_ONNX_EXIT(-1);
    }
  }

  std::unique_ptr<OfflineStream> CreateStream() const override {
    WhisperTag tag;
    tag.dim = model_->FeatureDim();
    return std::make_unique<OfflineStream>(tag);
  }

  bool HonorsEncoderOptions() const override { return true; }

  void EncodeStreams(OfflineStream **ss, int32_t n) const override {
    encoder_->Encode(ss, n);
  }

  void DecodeStreams(OfflineStream **ss, int32_t n) const override {
    if (encoder_->Active() || (n > 1 && model_->FixedEncoderBatch() > 1) ||
        AnyHasEncoderOutput(ss, n))
      EncodeStreams(ss, n);
    for (int32_t i = 0; i != n; ++i) {
      DecodeStream(ss[i]);
    }
  }

  void SetConfig(const OfflineRecognizerConfig &config) override {
    decoder_->SetConfig(config.model_config.whisper);
    config_.model_config.whisper = config.model_config.whisper;
  }

  OfflineRecognizerConfig GetConfig() const override { return config_; }

 private:
  void DecodeStream(OfflineStream *s) const {
    // Per-stream 'language' overrides the configured one. Setting the option
    // to an empty string explicitly switches this decode to auto-detect.
    std::string effective_language = config_.model_config.whisper.language;
    if (s->HasOption("language")) {
      effective_language = s->GetOption("language");

      if (!model_->IsMultiLingual()) {
        SHERPA_ONNX_LOGE(
            "Warning: per-stream language is ignored by non-multilingual "
            "Whisper models");
      } else if (!effective_language.empty() &&
                 !model_->GetLang2ID().count(effective_language)) {
        // Clear stream result and warn on bad 'language' code override
        SHERPA_ONNX_LOGE("Invalid language: '%s'", effective_language.c_str());
        s->SetResult({});
        return;
      }
    }

    std::vector<int32_t> language_candidate_ids;
    if (s->HasOption("language_candidates")) {
      const auto &candidates = s->GetOption("language_candidates");
      bool is_multilingual = model_->IsMultiLingual();
      const auto &lang2id = model_->GetLang2ID();
      bool is_ok = ResolveWhisperLanguageCandidates(
          candidates, effective_language, is_multilingual, lang2id,
          &language_candidate_ids);
      if (!is_ok) {
        s->SetResult({});
        return;
      }
    }

    auto extent = WhisperInputExtent(*model_, config_.model_config,
                                     s->WhisperFeatureFrames());
    int32_t num_frames = extent.first;
    try {
      // A recording that was cut into pieces is searched one piece at a
      // time and the results joined; any other is one piece.
      int32_t item = 0;
      std::shared_ptr<const EncoderOutputBatch> batch;
      std::vector<EncoderOutputPiece> pieces(1);
      pieces[0].input_end = num_frames;
      if (s->HasEncoderOutput()) {
        batch = s->TakeEncoderOutput(&item);
        pieces = batch->Pieces(item);
      }
      OfflineWhisperDecodeParams params{
          std::move(effective_language), std::move(language_candidate_ids),
          s->GetOptionInt("max_tokens_per_second",
                          config_.model_config.whisper.max_tokens_per_second),
          s->GetOptionInt("max_context_tokens", 0)};
      SpeechTokenBounds bounds;
      bool bounded = false;
      if (!config_.fusion.speech_token_bounds.empty()) {
        SpeechTokenBoundsConfig sb_cfg;
        if (SpeechTokenBoundsConfig::ParseJson(
                config_.fusion.speech_token_bounds, &sb_cfg)) {
          bounds = ComputeSpeechTokenBounds(*s, sb_cfg, /*model_max_ctx=*/0,
                                            params.max_tokens_per_second);
          bounded = true;
        }
      }
      // For telling a piece of digital silence, which has no text but for
      // which Whisper invents some.
      std::vector<float> features;
      if (pieces.size() > 1) features = s->GetFrames();
      const auto dim = static_cast<size_t>(s->FeatureDim());
      OfflineRecognitionResult r;
      for (size_t k = 0; k != pieces.size(); ++k) {
        const auto &piece = pieces[k];
        const int32_t piece_frames =
            std::min(piece.input_end, num_frames) - piece.input_begin;
        if (batch && (piece.begin == piece.end || piece_frames <= 0)) continue;
        if (pieces.size() > 1) {
          auto range = std::minmax_element(
              features.begin() + piece.input_begin * dim,
              features.begin() + (piece.input_begin + piece_frames) * dim);
          if (*range.second - *range.first <= 1e-3f) continue;
        }
        if (config_.model_config.whisper.enable_segment_timestamps &&
            piece_frames > 3000) {
          SHERPA_ONNX_LOGE(
              "Whisper segment timestamp tokens cover only 30 seconds");
          s->SetResult({});
          return;
        }
        auto cross_kv = batch
                            ? WhisperCrossAttention(model_.get(), *batch, item,
                                                    piece.begin, piece.end)
                            : EncodeOne(s, extent);
        if (bounded) {
          const auto part = ScaleSpeechTokenBounds(
              bounds, num_frames > 0
                          ? static_cast<double>(piece_frames) / num_frames
                          : 1.0);
          params.max_tokens_override = part.max_tokens;
          params.min_tokens = part.min_tokens;
        }
        auto results =
            decoder_->Decode(std::move(cross_kv.first),
                             std::move(cross_kv.second), piece_frames, params);
        auto part = Convert(results[0], symbol_table_);
        // Every piece is in the language of the first.
        if (params.language.empty()) params.language = part.lang;
        if (pieces.size() == 1) {
          r = std::move(part);
        } else {
          AppendPiece(std::move(part), piece.input_begin * 0.01f, &r);
        }
      }
      ApplyTopKLangProbs(s->GetOptionInt("top_k_langs", 0), &r.lang_probs);
      s->SetResult(r);
    } catch (const Ort::Exception &ex) {
      SHERPA_ONNX_LOGE("Whisper decode failed for %d frames: %s", num_frames,
                       ex.what());
      s->SetResult({});
    }
  }

  // Adds the result of a piece that starts `offset` seconds into the
  // recording to the recording's result.
  static void AppendPiece(OfflineRecognitionResult piece, float offset,
                          OfflineRecognitionResult *r) {
    if (r->lang.empty()) {
      r->lang = std::move(piece.lang);
      r->lang_probs = std::move(piece.lang_probs);
    }
    r->text += piece.text;
    r->tokens.insert(r->tokens.end(), piece.tokens.begin(), piece.tokens.end());
    for (float t : piece.timestamps) r->timestamps.push_back(t + offset);
    r->durations.insert(r->durations.end(), piece.durations.begin(),
                        piece.durations.end());
    for (float t : piece.segment_timestamps) {
      r->segment_timestamps.push_back(t + offset);
    }
    r->segment_durations.insert(r->segment_durations.end(),
                                piece.segment_durations.begin(),
                                piece.segment_durations.end());
    for (auto &text : piece.segment_texts) {
      r->segment_texts.push_back(std::move(text));
    }
  }

  std::pair<Ort::Value, Ort::Value> EncodeOne(
      OfflineStream *s, std::pair<int32_t, int32_t> extent) const {
    int32_t feat_dim = s->FeatureDim();
    std::vector<float> f = s->GetFrames();
    int32_t num_frames = extent.first, actual_frames = extent.second;
    if (num_frames) model_->NormalizeFeatures(f.data(), num_frames, feat_dim);

    std::array<int64_t, 3> shape{1, actual_frames, feat_dim};

    Ort::Value mel = Ort::Value::CreateTensor<float>(
        model_->Allocator(), shape.data(), shape.size());

    float *p_mel = mel.GetTensorMutableData<float>();
    std::copy(f.data(), f.data() + num_frames * feat_dim, p_mel);

    std::fill_n(p_mel + num_frames * feat_dim,
                (actual_frames - num_frames) * feat_dim, 0);

    mel = Transpose12(model_->Allocator(), &mel);

    return model_->ForwardEncoder(std::move(mel));
  }

 private:
  OfflineRecognitionResult Convert(const OfflineWhisperDecoderResult &src,
                                   const SymbolTable &sym_table) const {
    OfflineRecognitionResult r;
    r.tokens.reserve(src.tokens.size());

    std::string text;

    // Get timestamp begin token ID to filter out timestamp tokens
    int32_t timestamp_begin = model_->TimestampBegin();
    bool enable_segment_timestamps =
        config_.model_config.whisper.enable_segment_timestamps;

    // Build text, skipping timestamp tokens if in segment timestamp mode
    for (auto i : src.tokens) {
      // Skip timestamp tokens (they are >= timestamp_begin)
      if (enable_segment_timestamps && i >= timestamp_begin) {
        continue;
      }

      if (!sym_table.Contains(i)) {
        continue;
      }

      // NOTE: We must not apply inverse text normalization (ITN) or the
      // homophone replacer to individual tokens here. Tokens from
      // byte-level-BPE vocabularies can split a single multi-byte UTF-8
      // character across two token boundaries, so a token on its own may
      // contain invalid UTF-8. ApplyInverseTextNormalization() always calls
      // RemoveInvalidUtf8Sequences(), which would silently delete such
      // dangling bytes and thus whole characters from the output text
      // (seen with whisper + Hebrew). Concatenate first, then normalize
      // the complete text once.
      std::string s = sym_table[i];

      text += s;
      r.tokens.push_back(s);
    }

    text = ApplyInverseTextNormalization(text);
    text = ApplyHomophoneReplacer(std::move(text));

    r.text = text;
    r.lang = src.lang;
    r.lang_probs = src.lang_probs;

    // Convert segments from segment timestamp mode to parallel vectors
    if (enable_segment_timestamps && !src.segments.empty()) {
      r.segment_timestamps.reserve(src.segments.size());
      r.segment_durations.reserve(src.segments.size());
      r.segment_texts.reserve(src.segments.size());

      // Total audio duration for fallback when segment has no explicit end time
      float total_audio_duration = src.num_audio_frames * 0.02f;

      for (const auto &seg : src.segments) {
        r.segment_timestamps.push_back(seg.start_time);
        // Use remaining audio duration if end_time is sentinel (-1.0f)
        float duration = (seg.end_time == -1.0f)
                             ? (total_audio_duration - seg.start_time)
                             : (seg.end_time - seg.start_time);
        // Clamp to non-negative to handle rounding/model quirks
        duration = std::max(0.0f, duration);
        r.segment_durations.push_back(duration);

        // Convert token IDs to text; ITN runs on the complete segment for
        // the same byte-level-BPE reason as above.
        std::string seg_text;
        for (int32_t tok_id : seg.token_ids) {
          if (sym_table.Contains(tok_id)) {
            seg_text += sym_table[tok_id];
          }
        }
        seg_text = ApplyInverseTextNormalization(seg_text);
        seg_text = ApplyHomophoneReplacer(std::move(seg_text));
        r.segment_texts.push_back(std::move(seg_text));
      }
    }

    // Compute token-level timestamps using DTW if enabled
    if (config_.model_config.whisper.enable_token_timestamps &&
        !src.attention_weights.empty() &&
        !r.tokens.empty()) {
      ComputeTimestamps(src, r);
    }

    return r;
  }

  // Compute token-level timestamps using cross-attention DTW
  void ComputeTimestamps(const OfflineWhisperDecoderResult &src,
                         OfflineRecognitionResult &r) const {
    WhisperDTW dtw;

    // Note: src.attention includes all tokens (initial + decoded)
    // The first few are SOT sequence tokens which DTW will skip.
    // Initial tokens are: [sot, lang, task, no_timestamps] for multilingual,
    // or [sot, no_timestamps] for English-only models.
    int32_t sot_sequence_length =
        static_cast<int32_t>(model_->GetInitialTokens().size());

    // Use ComputeTokenTimings which extracts both start times and durations
    // directly from the DTW jump_times, following OpenAI's approach:
    //   start_times[i] = jump_times[i]
    //   end_times[i] = jump_times[i+1]
    //   durations[i] = end_times[i] - start_times[i]
    // Pass timestamp_token_indices to filter out timestamp tokens from DTW
    // (needed when enable_segment_timestamps=true to avoid alignment issues)
    TokenTimingResult timing = dtw.ComputeTokenTimings(
        src.attention_weights.data(), src.attention_n_heads,
        src.attention_n_tokens, src.attention_n_frames, src.num_audio_frames,
        sot_sequence_length, static_cast<int32_t>(r.tokens.size()),
        src.timestamp_token_indices);

    // Populate timestamps and durations
    r.timestamps = std::move(timing.start_times);
    r.durations = std::move(timing.durations);

    // Ensure vectors match token count
    if (r.timestamps.size() != r.tokens.size()) {
      SHERPA_ONNX_LOGE(
          "DTW returned %zu timestamps for %zu tokens, padding/truncating",
          r.timestamps.size(), r.tokens.size());
    }
    float fill_time = r.timestamps.empty() ? 0.0f : r.timestamps.back();
    r.timestamps.resize(r.tokens.size(), fill_time);
    r.durations.resize(r.tokens.size(), 0.0f);

    // Clamp token end times to segment boundaries (like OpenAI timing.py)
    // If a token ends more than 0.5s after segment end, truncate it.
    // This prevents DTW-derived timings from extending past segment bounds.
    if (!src.segments.empty() && !r.timestamps.empty()) {
      float segment_end = src.segments.back().end_time;
      if (segment_end > 0) {
        for (size_t i = 0; i < r.timestamps.size(); ++i) {
          float token_end = r.timestamps[i] + r.durations[i];
          // Like OpenAI: if token_end > segment_end + 0.5, clamp it
          if (token_end > segment_end + 0.5f) {
            r.durations[i] = std::max(0.0f, segment_end - r.timestamps[i]);
          }
        }
      }
    }
  }

 private:
  OfflineRecognizerConfig config_;
  SymbolTable symbol_table_;
  std::unique_ptr<OfflineWhisperModel> model_;
  std::unique_ptr<OfflineWhisperDecoder> decoder_;
  std::unique_ptr<OfflineStreamEncoder> encoder_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_WHISPER_IMPL_H_
