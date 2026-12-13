// sherpa-onnx/csrc/autoregressive-repetition-guard-test.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/autoregressive-repetition-guard.h"

#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/autoregressive-beam-search.h"
#include "sherpa-onnx/csrc/fusion-config.h"
#include "sherpa-onnx/csrc/parse-options.h"

namespace sherpa_onnx {
namespace {

SymbolTable MakeSymbols(const std::vector<std::string> &pieces) {
  std::ostringstream os;
  for (size_t i = 0; i < pieces.size(); ++i) {
    os << pieces[i] << " " << i << "\n";
  }
  return SymbolTable(os.str(), /*is_file=*/false);
}

class CountingStepper : public AutoregressiveStepper {
 public:
  using LogitsFn =
      std::function<std::vector<float>(const std::vector<int32_t> &)>;

  explicit CountingStepper(LogitsFn fn) : fn_(std::move(fn)) {}

  std::shared_ptr<void> Initial(std::vector<float> *logits) override {
    auto state = std::make_shared<std::vector<int32_t>>();
    *logits = fn_(*state);
    return state;
  }

  std::shared_ptr<void> Step(int32_t last_token, int32_t step,
                             const std::shared_ptr<void> &cache,
                             std::vector<float> *logits) override {
    auto prev = *std::static_pointer_cast<std::vector<int32_t>>(cache);
    EXPECT_EQ(static_cast<int32_t>(prev.size()) + 1, step);
    prev.push_back(last_token);
    *logits = fn_(prev);
    return std::make_shared<std::vector<int32_t>>(std::move(prev));
  }

 private:
  LogitsFn fn_;
};

TEST(RepetitionGuard, OffByDefaultAndValidates) {
  RepetitionGuardConfig cfg;
  EXPECT_FALSE(cfg.Enabled());
  EXPECT_EQ(cfg.max_repeats, 0);
  EXPECT_EQ(cfg.min_ngram, 2);
  EXPECT_EQ(cfg.max_ngram, 24);
  EXPECT_TRUE(cfg.Validate());

  // Never triggers when disabled even on long runs.
  std::vector<int32_t> run(100, 7);
  EXPECT_FALSE(WouldTriggerRepetitionLoop(run, 7, cfg));

  // Invalid configurations are rejected.
  RepetitionGuardConfig bad = cfg;
  bad.max_repeats = -1;
  EXPECT_FALSE(bad.Validate());

  bad = cfg;
  bad.min_ngram = 0;
  EXPECT_FALSE(bad.Validate());

  bad = cfg;
  bad.min_ngram = 10;
  bad.max_ngram = 5;
  EXPECT_FALSE(bad.Validate());
}

TEST(RepetitionGuard, ParsesOptionsUnderLoopGuardPrefix) {
  FusionConfig fusion;
  ParseOptions po("test");
  fusion.Register(&po);
  const char *argv[] = {"prog", "--loop-guard.max-repeats=3",
                        "--loop-guard.min-ngram=2",
                        "--loop-guard.max-ngram=16"};
  po.Read(4, argv);
  EXPECT_TRUE(fusion.Validate());
  EXPECT_TRUE(fusion.loop_guard.Enabled());
  EXPECT_EQ(fusion.loop_guard.max_repeats, 3);
  EXPECT_EQ(fusion.loop_guard.min_ngram, 2);
  EXPECT_EQ(fusion.loop_guard.max_ngram, 16);
}

TEST(RepetitionGuard, AllowsLegitimateRepetition) {
  RepetitionGuardConfig cfg;
  cfg.max_repeats = 3;
  cfg.min_ngram = 2;
  cfg.max_ngram = 24;

  // "600 000" in Canary SPM: ['▁', '6', '0', '0', '▁', '0', '0', '0']
  // Token IDs: 1='▁', 6='6', 0='0'.
  // Also "600 000 000" (600 million) and "1 000 000 000" (1 billion).
  std::vector<int32_t> billion = {1, 2, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
  std::vector<int32_t> prefix;
  for (int32_t tok : billion) {
    EXPECT_FALSE(WouldTriggerRepetitionLoop(prefix, tok, cfg));
    prefix.push_back(tok);
  }
  // A fourth " 000" group ("1 000 000 000 000" -> trillions, or digit loop)
  // triggers on the final '0' of the 4th group of [1, 0, 0, 0] (n=4).
  EXPECT_FALSE(WouldTriggerRepetitionLoop(prefix, 1, cfg));
  prefix.push_back(1);
  EXPECT_FALSE(WouldTriggerRepetitionLoop(prefix, 0, cfg));
  prefix.push_back(0);
  EXPECT_FALSE(WouldTriggerRepetitionLoop(prefix, 0, cfg));
  prefix.push_back(0);
  EXPECT_TRUE(WouldTriggerRepetitionLoop(prefix, 0, cfg));

  // Unspaced multi-zero numbers like "30000" -> ['▁', '3', '0', '0', '0', '0']:
  // min_ngram=2 means four consecutive '0' tokens (two copies of ['0','0'])
  // are allowed, and five '0's ("100000") are also allowed (2 copies of
  // ['0','0'], not 4).
  std::vector<int32_t> hundred_thousand = {1, 3, 0, 0, 0, 0, 0};
  prefix.clear();
  for (int32_t tok : hundred_thousand) {
    EXPECT_FALSE(WouldTriggerRepetitionLoop(prefix, tok, cfg));
    prefix.push_back(tok);
  }

  // Repeated words / emphasis up to 3 times: "no, no, no" = [10, 11] x 3.
  std::vector<int32_t> three_nos = {10, 11, 10, 11, 10, 11};
  prefix.clear();
  for (int32_t tok : three_nos) {
    EXPECT_FALSE(WouldTriggerRepetitionLoop(prefix, tok, cfg));
    prefix.push_back(tok);
  }
  // 4th copy of [10, 11] is blocked when completing the 4th occurrence.
  EXPECT_FALSE(WouldTriggerRepetitionLoop(three_nos, 10, cfg));
  three_nos.push_back(10);
  EXPECT_TRUE(WouldTriggerRepetitionLoop(three_nos, 11, cfg));

  // List items with repeated separator/prefix: "a, b, c, d, e"
  std::vector<int32_t> list_items = {20, 11, 21, 11, 22, 11, 23, 11, 24};
  prefix.clear();
  for (int32_t tok : list_items) {
    EXPECT_FALSE(WouldTriggerRepetitionLoop(prefix, tok, cfg));
    prefix.push_back(tok);
  }

  // Non-consecutive repetition of the same clause (separated by other text)
  // is allowed.
  std::vector<int32_t> clause = {30, 31, 32, 33, 34};
  prefix.clear();
  for (int rep = 0; rep < 6; ++rep) {
    for (int32_t tok : clause) {
      EXPECT_FALSE(WouldTriggerRepetitionLoop(prefix, tok, cfg));
      prefix.push_back(tok);
    }
    prefix.push_back(100 + rep);  // Distinct separator breaks consecutiveness.
  }
}

TEST(RepetitionGuard, CatchesClauseAndDigitLoopsAtExactBoundary) {
  RepetitionGuardConfig cfg;
  cfg.max_repeats = 3;
  cfg.min_ngram = 2;
  cfg.max_ngram = 24;

  // 9-token clause loop (like Czech vp_test).
  std::vector<int32_t> clause = {10, 11, 12, 13, 14, 15, 16, 17, 18};
  std::vector<int32_t> prefix = {1, 2, 3};
  // First 3 copies are allowed.
  for (int rep = 0; rep < 3; ++rep) {
    for (int32_t tok : clause) {
      EXPECT_FALSE(WouldTriggerRepetitionLoop(prefix, tok, cfg));
      prefix.push_back(tok);
    }
  }
  // During the 4th copy, the first 8 tokens are still allowed; the 9th token
  // completes the 4th consecutive copy and is blocked.
  for (size_t i = 0; i + 1 < clause.size(); ++i) {
    EXPECT_FALSE(WouldTriggerRepetitionLoop(prefix, clause[i], cfg));
    prefix.push_back(clause[i]);
  }
  EXPECT_TRUE(WouldTriggerRepetitionLoop(prefix, clause.back(), cfg));
  // Any different token at that position is allowed.
  EXPECT_FALSE(WouldTriggerRepetitionLoop(prefix, 99, cfg));

  // Respects max_ngram upper bound.
  RepetitionGuardConfig short_max = cfg;
  short_max.max_ngram = 8;
  EXPECT_FALSE(WouldTriggerRepetitionLoop(prefix, clause.back(), short_max));
}

TEST(RepetitionGuard, GreedySelectorFallsBackToNextBestOrEos) {
  RepetitionGuardConfig cfg;
  cfg.max_repeats = 2;
  cfg.min_ngram = 2;
  cfg.max_ngram = 8;

  // Prefix already has [1, 2, 1, 2, 1]. Appending 2 completes 3rd copy of
  // [1,2].
  std::vector<int32_t> prefix = {1, 2, 1, 2, 1};
  // Token 2 has highest logit, token 3 is second, eos=0 is lowest.
  std::vector<float> logits = {-1.0f, -2.0f, 10.0f, 4.0f};
  EXPECT_EQ(SelectGuardedGreedyToken(logits.data(), 4, /*eos=*/0, prefix, cfg),
            3);

  // When disabled, returns the plain argmax (2).
  RepetitionGuardConfig off;
  EXPECT_EQ(SelectGuardedGreedyToken(logits.data(), 4, /*eos=*/0, prefix, off),
            2);

  // If eos beats all non-looping alternatives, returns eos.
  std::vector<float> eos_next = {5.0f, -2.0f, 10.0f, 1.0f};
  EXPECT_EQ(
      SelectGuardedGreedyToken(eos_next.data(), 4, /*eos=*/0, prefix, cfg), 0);
}

TEST(RepetitionGuard, BeamSearchEscapesLoopToAlternativeOrEos) {
  // Vocab: 0="a", 1="b", 2="c", 3="<|eos|>".
  // The stepper strongly prefers repeating [0, 1] forever, while offering
  // token 2 ("c") as a second-best continuation that leads cleanly to <eos>.
  auto symbols = MakeSymbols({"a", "b", "c", "<|eos|>"});
  AutoregressiveVocabSpec vocab;
  vocab.vocab_size = 4;
  vocab.word_start = WordStartMarker::kSentencePieceOrSpace;
  vocab.is_special = IsDefaultSpecialPiece;

  auto logits_fn = [](const std::vector<int32_t> &prefix) {
    if (!prefix.empty() && prefix.back() == 2) {
      return std::vector<float>{-5.0f, -5.0f, -5.0f, 8.0f};
    }
    // Alternate 0, 1 with high logit; offer 2 as runner-up; eos low.
    if (prefix.size() % 2 == 0) {
      return std::vector<float>{6.0f, -5.0f, 1.0f, -4.0f};
    }
    return std::vector<float>{-5.0f, 6.0f, 1.0f, -4.0f};
  };

  // Guard off: with a small positive length bonus (like LM fusion), the loop
  // outscores finishing early and runs all the way to max_tokens = 12 (ending
  // with token 2 only at step 12 where EOS is forced).
  FusionConfig off;
  off.token_candidates = 4;
  off.length_bonus = 0.5f;
  AutoregressiveBeamSearch search_off(symbols, vocab, off, /*width=*/2);
  CountingStepper stepper_off(logits_fn);
  auto looped = search_off.Decode(&stepper_off, {/*eos_id=*/3, 0, 12});
  EXPECT_EQ(looped.size(), 12u);
  EXPECT_EQ(looped, (std::vector<int32_t>{0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 2}));

  // Guard on (max_repeats=2, min_ngram=2): allows two copies [0,1,0,1],
  // blocks completing the 3rd copy at [0,1,0,1,0] -> 1, so the beam takes 2
  // ("c") and finishes cleanly at <eos>.
  FusionConfig on = off;
  on.loop_guard.max_repeats = 2;
  on.loop_guard.min_ngram = 2;
  on.loop_guard.max_ngram = 16;
  AutoregressiveBeamSearch search_on(symbols, vocab, on, /*width=*/2);
  CountingStepper stepper_on(logits_fn);
  auto escaped = search_on.Decode(&stepper_on, {/*eos_id=*/3, 0, 12});
  EXPECT_EQ(escaped, (std::vector<int32_t>{0, 1, 0, 1, 0, 2}));
}

}  // namespace
}  // namespace sherpa_onnx
