// sherpa-onnx/csrc/offline-presentation.h
//
// Copyright (c)  2026  Language Weaver

#ifndef SHERPA_ONNX_CSRC_OFFLINE_PRESENTATION_H_
#define SHERPA_ONNX_CSRC_OFFLINE_PRESENTATION_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/parse-options.h"

namespace sherpa_onnx {

enum class TranscriptCase {
  kCaseless,
  kLower,
  kUpper,
  kMixed,
};

struct TranscriptStyle {
  TranscriptCase letter_case = TranscriptCase::kCaseless;
  bool marks = false;
  bool digits = false;

  bool Formatted() const {
    return letter_case == TranscriptCase::kMixed || marks;
  }
};

// Classify a UTF-8 transcript's letter case, sentence punctuation, and digits.
// Matches `scripts/asr_transcript_style.py:classify_transcript_style`:
// - `kCaseless` when fewer than half of letters (L*) are cased (Lu/Ll), or
//   there are no letters.
// - `kMixed` when both Lu and Ll occur.
// - `marks` is true when any Unicode punctuation (P*) other than word-internal
//   apostrophe/hyphen (' U+2019 - U+2010) occurs.
TranscriptStyle ClassifyTranscriptStyle(const std::string &text);

struct OfflinePresentationConfig {
  // Path to a declarative presentation JSON config (e.g. `present.json`).
  // When empty, presentation restoration is disabled.
  std::string config_path;

  int32_t num_threads = 1;
  std::string provider = "cpu";
  bool debug = false;

  OfflinePresentationConfig() = default;
  explicit OfflinePresentationConfig(const std::string &config_path,
                                     int32_t num_threads = 1,
                                     const std::string &provider = "cpu",
                                     bool debug = false)
      : config_path(config_path),
        num_threads(num_threads),
        provider(provider),
        debug(debug) {}

  // Register flags prefixed with `presentation-` (for OfflineRecognizerConfig).
  void Register(ParseOptions *po);

  // Register unprefixed `--num-threads`, `--provider`, `--debug` alongside
  // `--presentation-config` (for the standalone `sherpa-onnx-offline-present`
  // CLI).
  void RegisterStandalone(ParseOptions *po);

  bool Validate() const;
  std::string ToString() const;
};

// Tagger preprocessing output produced by OfflinePresentation::TokenizeForTagger.
// Matches the exact unit splitting, gap preservation, and UnigramTokenizer ID
// sequence (including optional pieces.json remap) fed to the tagger at serving
// time, so training pipelines can preprocess data with zero train/serve skew.
struct PresentationTaggerInput {
  // Text after all pipeline steps preceding the first tagger step.
  std::string text;
  // Taggable units (words, CJK/char units, asr_tokens, or subword pieces).
  std::vector<std::string> units;
  // Inter-unit separator emitted before units[i] (gaps[0] == "").
  std::vector<std::string> gaps;
  // Remapped subword token IDs (with BOS/EOS) when a tokenizer is loaded.
  std::vector<int64_t> input_ids;
  // Parallel to input_ids: unit index in [0, units.size()), or -1 for BOS/EOS.
  std::vector<int32_t> word_ids;
  // True if a style_gate stopped the pipeline before reaching the tagger.
  bool skipped_by_gate = false;
};

// Declarative post-ASR transcript presentation restorer (rules, style gate,
// and optional ONNX token classifier for casing/punctuation).
class OfflinePresentation {
 public:
  explicit OfflinePresentation(const OfflinePresentationConfig &config);
  ~OfflinePresentation();

  OfflinePresentation(const OfflinePresentation &) = delete;
  OfflinePresentation &operator=(const OfflinePresentation &) = delete;
  OfflinePresentation(OfflinePresentation &&) noexcept;
  OfflinePresentation &operator=(OfflinePresentation &&) noexcept;

  // Format a raw recognizer transcript according to the configured pipeline.
  std::string Present(const std::string &text) const;

  // Format a raw transcript with optional recognizer token strings (used when
  // a tagger step sets `"input": "asr_tokens"`).
  std::string Present(const std::string &text,
                      const std::vector<std::string> &asr_tokens) const;

  // Run all pre-tagger steps and emit the exact units, gaps, and tokenized
  // input_ids/word_ids that the first tagger step would consume. Works even
  // when no ONNX tagger model file is present (e.g. during training data prep).
  PresentationTaggerInput TokenizeForTagger(const std::string &text) const;
  PresentationTaggerInput TokenizeForTagger(
      const std::string &text,
      const std::vector<std::string> &asr_tokens) const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_PRESENTATION_H_
