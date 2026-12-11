// sherpa-onnx/csrc/autoregressive-beam-search.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_AUTOREGRESSIVE_BEAM_SEARCH_H_
#define SHERPA_ONNX_CSRC_AUTOREGRESSIVE_BEAM_SEARCH_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/fusion-config.h"
#include "sherpa-onnx/csrc/scored-prefix-trie.h"
#include "sherpa-onnx/csrc/symbol-table.h"

namespace sherpa_onnx {

// How a model's vocabulary pieces mark the start of a word.
enum class WordStartMarker {
  kAsciiSpace,            // Byte-BPE (e.g. Whisper): leading ' '.
  kSentencePieceOrSpace,  // SentencePiece (e.g. Cohere): leading U+2581 or ' '.
};

// Model-specific vocabulary description for autoregressive beam search.
struct AutoregressiveVocabSpec {
  int32_t vocab_size = 0;  // Token IDs in [0, vocab_size) are indexed.
  WordStartMarker word_start = WordStartMarker::kAsciiSpace;
  // Returns true for non-emitting tokens (special/control tokens).
  // When unset, empty pieces are treated as non-emitting.
  std::function<bool(int32_t id, const std::string &piece)> is_special;
};

// Shared special-token filter for SentencePiece / AED vocabularies: returns
// true for empty strings, <|...|> control tokens, and
// <pad>/<unk>/<s>/</s>/<blk>.
bool IsDefaultSpecialPiece(int32_t id, const std::string &piece);

// Decodes a token piece (possibly prefixed by a parent hypothesis's unfinished
// UTF-8 byte suffix) into Unicode scalars for character scorers. Any trailing
// incomplete multi-byte UTF-8 sequence is written to `unfinished_suffix`.
SearchToken DecodeUtf8Piece(const std::string &bytes,
                            WordStartMarker word_start, bool lower,
                            std::string *unfinished_suffix);

// One live hypothesis to advance: its last token and the opaque KV cache from
// before that token.
struct AutoregressiveStepItem {
  int32_t last_token = 0;
  std::shared_ptr<void> cache;
};

// What a decoder step gives for one hypothesis.
struct AutoregressiveStepResult {
  // Next-token logits, over the legal range to normalize with LogSoftmax.
  std::vector<float> logits;
  // The model's internal-LM logits for the same next token, same size as
  // `logits`; empty when the model has no internal-LM output.
  std::vector<float> internal_lm_logits;
  std::shared_ptr<void> cache;  // The KV cache after the step.
};

// Per-utterance model transition interface for AutoregressiveBeamSearch.
// Each AED model adapter implements this over its own ONNX/LiteRT decoder and
// opaque KV cache representation.
//
// The search calls Start once and StepBatch once per later step. An adapter
// implements Initial and Step, and overrides Start and StepBatch when its
// decoder returns internal-LM logits or takes several hypotheses in one run.
class AutoregressiveStepper {
 public:
  virtual ~AutoregressiveStepper() = default;

  // Step 0 (prefill). The default calls Initial.
  virtual void Start(AutoregressiveStepResult *result);

  // Step `step` (>= 1) for every item; results[i] is for items[i]. The default
  // calls Step once per item.
  virtual void StepBatch(int32_t step,
                         const std::vector<AutoregressiveStepItem> &items,
                         std::vector<AutoregressiveStepResult> *results);

  // Step 0 (prefill): writes the initial next-token logits into `logits`
  // (containing the legal range to normalize with LogSoftmax) and returns the
  // initial opaque KV cache.
  virtual std::shared_ptr<void> Initial(std::vector<float> *logits) = 0;

  // Step `step` (>= 1): advances from `cache` with `last_token`, writes the
  // next-token logits into `logits`, and returns the updated opaque KV cache.
  virtual std::shared_ptr<void> Step(int32_t last_token, int32_t step,
                                     const std::shared_ptr<void> &cache,
                                     std::vector<float> *logits) = 0;
};

struct AutoregressiveDecodeParams {
  int32_t eos_id = 0;
  // Number of leading logits eligible as non-EOS continuation candidates.
  // When <= 0, defaults to the full `logits.size()` returned by the stepper
  // (skipping `eos_id`). Models like Whisper pass `eot` so tokens >= eot are
  // excluded from continuation candidates.
  int32_t candidate_vocab_size = 0;
  int32_t max_tokens = 0;
  // When true, disallow finishing with an empty transcript at step 0
  // (e.g. Canary's non-silence guard against issue #3919).
  bool forbid_empty = false;
  // Optional lower bound on emitted tokens (from live speech duration) used
  // when post-EOS continuation is enabled: while step < min_tokens, an early
  // <eos> does not consume the eos_continue_steps budget.
  int32_t min_tokens = 0;
};

// Shared autoregressive prefix beam search with external scorer fusion
// (ScoredPrefixTrie) for encoder-decoder ASR models (Whisper, Cohere, etc.).
class AutoregressiveBeamSearch {
 public:
  AutoregressiveBeamSearch(const SymbolTable &symbols,
                           const AutoregressiveVocabSpec &vocab,
                           const FusionConfig &fusion, int32_t width);

  // Overload accepting pre-built scorers and weights (primarily for tests).
  AutoregressiveBeamSearch(const SymbolTable &symbols,
                           const AutoregressiveVocabSpec &vocab,
                           const FusionConfig &fusion, int32_t width,
                           std::vector<std::unique_ptr<Scorer>> scorers,
                           std::vector<float> weights);

  std::vector<int32_t> Decode(AutoregressiveStepper *stepper,
                              const AutoregressiveDecodeParams &params) const;

 private:
  void InitVocabulary(const SymbolTable &symbols,
                      const AutoregressiveVocabSpec &vocab);

  FusionConfig fusion_;
  int32_t width_;
  WordStartMarker word_start_;
  std::vector<std::string> pieces_;
  std::shared_ptr<SearchVocabulary> vocabulary_;
  std::vector<std::unique_ptr<Scorer>> owned_;
  std::vector<Scorer *> scorers_;
  std::vector<float> weights_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_AUTOREGRESSIVE_BEAM_SEARCH_H_
