// sherpa-onnx/csrc/autoregressive-beam-search-test.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/autoregressive-beam-search.h"

#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/offline-stream.h"
#include "sherpa-onnx/csrc/speech-token-bounds.h"

namespace sherpa_onnx {
namespace {

SymbolTable MakeSymbols(const std::vector<std::string> &pieces) {
  std::ostringstream os;
  for (size_t i = 0; i < pieces.size(); ++i) {
    os << pieces[i] << " " << i << "\n";
  }
  return SymbolTable(os.str(), /*is_file=*/false);
}

// Stepper driven by a prefix-to-logits callback, storing the emitted prefix in
// the opaque cache to verify cache propagation across beam branches.
class PrefixStepper : public AutoregressiveStepper {
 public:
  using LogitsFn =
      std::function<std::vector<float>(const std::vector<int32_t> &)>;

  explicit PrefixStepper(LogitsFn fn) : fn_(std::move(fn)) {}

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

// Character scorer that rewards a target Unicode scalar and rejects any
// forbidden scalar.
class TargetCharScorer : public Scorer {
 public:
  TargetCharScorer(UnitId rewarded_cp, float bonus, UnitId forbidden_cp = -1)
      : rewarded_cp_(rewarded_cp), bonus_(bonus), forbidden_cp_(forbidden_cp) {
    info_.unit = ScorerUnit::kCharacter;
    info_.state_bytes = 0;
  }

  const ScorerInfo &Info() const override { return info_; }

  std::unique_ptr<ScorerUtterance> NewUtterance() override { return nullptr; }

  void Start(ScorerUtterance *, std::byte *) override {}

  void Advance(Span<const ScorerExtension> extensions,
               ScorerAdvanceResult *results) override {
    for (size_t i = 0; i < extensions.size; ++i) {
      if (extensions[i].unit == forbidden_cp_) {
        results[i] = {0.0f, true};
      } else {
        results[i] = {extensions[i].unit == rewarded_cp_ ? bonus_ : 0.0f,
                      false};
      }
    }
  }

  void Finish(Span<const ScorerStateRef> states,
              ScorerFinalScore *results) override {
    for (size_t i = 0; i < states.size; ++i) results[i] = {0.0f, true};
  }

 private:
  ScorerInfo info_;
  UnitId rewarded_cp_;
  float bonus_;
  UnitId forbidden_cp_;
};

TEST(AutoregressiveBeamSearch, DecodeUtf8PieceHandlesSplitScalarsAndMarkers) {
  // U+00E9 ('é') is UTF-8 bytes \xc3\xa9.
  std::string suffix;
  auto t1 =
      DecodeUtf8Piece(" \xc3", WordStartMarker::kAsciiSpace, false, &suffix);
  EXPECT_TRUE(t1.starts_word);
  EXPECT_TRUE(t1.chars.empty());
  EXPECT_EQ(suffix, "\xc3");

  std::string suffix2;
  auto t2 = DecodeUtf8Piece(suffix + "\xa9", WordStartMarker::kAsciiSpace,
                            false, &suffix2);
  EXPECT_FALSE(t2.starts_word);
  EXPECT_TRUE(suffix2.empty());
  ASSERT_EQ(t2.chars.size(), 1u);
  EXPECT_EQ(t2.chars[0], 0x00e9);

  // SentencePiece U+2581 (\xe2\x96\x81) sets starts_word only in SP mode.
  std::string sp_suffix;
  auto sp =
      DecodeUtf8Piece("\xe2\x96\x81Hello",
                      WordStartMarker::kSentencePieceOrSpace, true, &sp_suffix);
  EXPECT_TRUE(sp.starts_word);
  EXPECT_TRUE(sp_suffix.empty());
  EXPECT_EQ(sp.chars, (std::vector<UnitId>{'h', 'e', 'l', 'l', 'o'}));
}

TEST(AutoregressiveBeamSearch, FusesCharScorerAcrossSplitUtf8Tokens) {
  // Tokens: 0 = "\xc3", 1 = "\xa9" (completes 'é' U+00E9),
  //         2 = "\xa8" (completes 'è' U+00E8), 3 = "<|eot|>".
  // Acoustically [0, 2] beats [0, 1], but the character scorer rewards 'é'
  // (0x00e9) and flips the winner to [0, 1].
  auto symbols = MakeSymbols({"\xc3", "\xa9", "\xa8", "<|eot|>"});
  AutoregressiveVocabSpec vocab;
  vocab.vocab_size = 3;  // Whisper style: regular tokens < eot (3).
  vocab.word_start = WordStartMarker::kAsciiSpace;

  FusionConfig fusion;
  fusion.token_candidates = 4;
  std::vector<std::unique_ptr<Scorer>> scorers;
  scorers.push_back(std::make_unique<TargetCharScorer>(0x00e9, 2.0f));
  AutoregressiveBeamSearch search(symbols, vocab, fusion, /*width=*/4,
                                  std::move(scorers), {1.0f});

  PrefixStepper stepper([](const std::vector<int32_t> &prefix) {
    if (prefix.empty()) return std::vector<float>{5.0f, 0.0f, 0.0f, -5.0f};
    if (prefix.size() == 1 && prefix[0] == 0) {
      return std::vector<float>{-5.0f, 1.0f, 1.5f, -5.0f};
    }
    return std::vector<float>{-5.0f, -5.0f, -5.0f, 5.0f};
  });

  auto tokens = search.Decode(&stepper, {/*eos_id=*/3,
                                         /*candidate_vocab_size=*/3,
                                         /*max_tokens=*/4});
  EXPECT_EQ(tokens, (std::vector<int32_t>{0, 1}));
}

TEST(AutoregressiveBeamSearch, ScoresEosAtTokenLimitAndSkipsSpecials) {
  // Tokens: 0 = "<pad>", 1 = "a", 2 = "b", 3 = "<|eos|>".
  // At max_tokens = 1, two hypotheses ("a" and "b") tie acoustically at step 0,
  // and at step 1 (the limit) "b" has much higher EOS log-prob so "b" must win.
  auto symbols = MakeSymbols({"<pad>", "a", "b", "<|eos|>"});
  AutoregressiveVocabSpec vocab;
  vocab.vocab_size = 4;
  vocab.word_start = WordStartMarker::kSentencePieceOrSpace;
  vocab.is_special = [](int32_t, const std::string &s) {
    return s.empty() || s == "<pad>" || s == "<|eos|>";
  };

  FusionConfig fusion;
  fusion.token_candidates = 4;
  AutoregressiveBeamSearch search(symbols, vocab, fusion, /*width=*/4);

  PrefixStepper stepper([](const std::vector<int32_t> &prefix) {
    if (prefix.empty()) {
      // Token 0 ("<pad>") has the highest logit but must be skipped as special.
      return std::vector<float>{10.0f, 2.0f, 2.0f, -5.0f};
    }
    if (prefix[0] == 1) return std::vector<float>{0.0f, 3.0f, 0.0f, -4.0f};
    return std::vector<float>{0.0f, 0.0f, 0.0f, 4.0f};
  });

  auto tokens = search.Decode(&stepper, {/*eos_id=*/3,
                                         /*candidate_vocab_size=*/0,
                                         /*max_tokens=*/1});
  EXPECT_EQ(tokens, (std::vector<int32_t>{2}));
}

TEST(AutoregressiveBeamSearch, ForbidEmptySuppressesStepZeroEos) {
  auto symbols = MakeSymbols({"a", "<|endoftext|>"});
  AutoregressiveVocabSpec vocab;
  vocab.vocab_size = 2;
  vocab.word_start = WordStartMarker::kSentencePieceOrSpace;

  FusionConfig fusion;
  fusion.token_candidates = 2;
  AutoregressiveBeamSearch search(symbols, vocab, fusion, /*width=*/2);

  // EOS has the highest logit at step 0, then EOS again at step 1.
  PrefixStepper stepper([](const std::vector<int32_t> &prefix) {
    if (prefix.empty()) return std::vector<float>{1.0f, 9.0f};
    return std::vector<float>{-5.0f, 5.0f};
  });

  auto allowed_empty = search.Decode(&stepper, {/*eos_id=*/1,
                                                /*candidate_vocab_size=*/0,
                                                /*max_tokens=*/4,
                                                /*forbid_empty=*/false});
  EXPECT_TRUE(allowed_empty.empty());

  auto non_empty = search.Decode(&stepper, {/*eos_id=*/1,
                                            /*candidate_vocab_size=*/0,
                                            /*max_tokens=*/4,
                                            /*forbid_empty=*/true});
  EXPECT_EQ(non_empty, (std::vector<int32_t>{0}));
}

TEST(AutoregressiveBeamSearch, PostEosContinuationRecoversAtBeamOne) {
  // Tokens: 0 = "a", 1 = "b", 2 = "c", 3 = "<|eos|>".
  // Prefix []: emits "a" strongly.
  // Prefix [0]: <eos> slightly beats "b" (so beam=1 with eos_continue_steps=0
  //   stops at [0]).
  // Prefix [0, 1]: emits "c" strongly.
  // Prefix [0, 1, 2]: emits <eos> strongly; with length_bonus=0.8, [0, 1, 2]
  //   beats [0].
  auto symbols = MakeSymbols({"a", "b", "c", "<|eos|>"});
  AutoregressiveVocabSpec vocab;
  vocab.vocab_size = 4;
  vocab.word_start = WordStartMarker::kSentencePieceOrSpace;
  vocab.is_special = IsDefaultSpecialPiece;

  auto logits_fn = [](const std::vector<int32_t> &prefix) {
    if (prefix.empty()) return std::vector<float>{5.0f, -5.0f, -5.0f, -5.0f};
    if (prefix == std::vector<int32_t>{0}) {
      // LogSoftmax gives logP(eos) ~ -0.31, logP("b") ~ -1.31.
      // With length_bonus=0.8:
      //   end [0] = acoustic(a) - 0.31 + 0.8
      //   cont [0,1] = acoustic(a) - 1.31 + 1.6 = end[0] - 0.20 (trails by
      //   0.20!)
      return std::vector<float>{-5.0f, 1.0f, -5.0f, 2.0f};
    }
    if (prefix == std::vector<int32_t>{0, 1}) {
      return std::vector<float>{-5.0f, -5.0f, 5.0f, -5.0f};
    }
    return std::vector<float>{-5.0f, -5.0f, -5.0f, 5.0f};
  };

  FusionConfig off;
  off.token_candidates = 4;
  off.length_bonus = 0.8f;
  off.eos_continue_steps = 0;
  AutoregressiveBeamSearch search_off(symbols, vocab, off, /*width=*/1);
  PrefixStepper stepper_off(logits_fn);
  EXPECT_EQ(search_off.Decode(&stepper_off, {3, 0, 6, false}),
            (std::vector<int32_t>{0}));

  FusionConfig on = off;
  on.eos_continue_steps = 3;
  AutoregressiveBeamSearch search_on(symbols, vocab, on, /*width=*/1);
  PrefixStepper stepper_on(logits_fn);
  EXPECT_EQ(search_on.Decode(&stepper_on, {3, 0, 6, false}),
            (std::vector<int32_t>{0, 1, 2}));

  // Aggressive margin smaller than the 0.20 dip stops immediately at [0].
  FusionConfig tight = on;
  tight.eos_continue_margin = 0.1f;
  AutoregressiveBeamSearch search_tight(symbols, vocab, tight, /*width=*/1);
  int32_t tight_calls = 0;
  PrefixStepper stepper_tight([&](const std::vector<int32_t> &prefix) {
    ++tight_calls;
    return logits_fn(prefix);
  });
  EXPECT_EQ(search_tight.Decode(&stepper_tight, {3, 0, 6, false}),
            (std::vector<int32_t>{0}));
  EXPECT_EQ(tight_calls, 2);  // Initial + step 1 only; stopped before step 2.
}

TEST(AutoregressiveBeamSearch, PostEosContinuationReturnsBestFinishedAtLimit) {
  // Even if an unfinished tail accumulates length_bonus up to max_tokens, if
  // no later <eos> beats the early <eos>, best_finished must be returned.
  auto symbols = MakeSymbols({"a", "b", "<|eos|>"});
  AutoregressiveVocabSpec vocab;
  vocab.vocab_size = 3;
  vocab.word_start = WordStartMarker::kSentencePieceOrSpace;
  vocab.is_special = IsDefaultSpecialPiece;

  FusionConfig cfg;
  cfg.token_candidates = 3;
  cfg.length_bonus = 1.0f;
  cfg.eos_continue_steps = 4;
  AutoregressiveBeamSearch search(symbols, vocab, cfg, /*width=*/1);

  PrefixStepper stepper([](const std::vector<int32_t> &prefix) {
    if (prefix.empty()) return std::vector<float>{5.0f, -5.0f, -5.0f};
    if (prefix.size() == 1) return std::vector<float>{-5.0f, 1.0f, 3.0f};
    // Subsequent steps never put mass on <eos> (so no later <eos> beats [0]).
    return std::vector<float>{-5.0f, 5.0f, -10.0f};
  });

  EXPECT_EQ(search.Decode(&stepper, {2, 0, 3, false}),
            (std::vector<int32_t>{0}));
}

TEST(AutoregressiveBeamSearch, PostEosContinuationMinTokensProtectsEarlyEos) {
  // Early <eos> leads at step 1 (trailing by ~0.3), continuation trails for 2
  // steps before recovering at step 3. With eos_continue_steps=1:
  // - min_tokens=0 stops before recovery -> [0]
  // - min_tokens=3 does not burn K=1 while step < 3 -> recovers [0, 1, 1, 2]
  auto symbols = MakeSymbols({"a", "b", "c", "<|eos|>"});
  AutoregressiveVocabSpec vocab;
  vocab.vocab_size = 4;
  vocab.word_start = WordStartMarker::kSentencePieceOrSpace;
  vocab.is_special = IsDefaultSpecialPiece;

  FusionConfig cfg;
  cfg.token_candidates = 4;
  cfg.length_bonus = 1.0f;
  cfg.eos_continue_steps = 1;
  AutoregressiveBeamSearch search(symbols, vocab, cfg, /*width=*/1);

  auto logits_fn = [](const std::vector<int32_t> &prefix) {
    if (prefix.empty()) return std::vector<float>{5.0f, -5.0f, -5.0f, -5.0f};
    if (prefix.size() == 1) return std::vector<float>{-5.0f, 1.0f, -5.0f, 2.5f};
    if (prefix.size() == 2) return std::vector<float>{-5.0f, 1.0f, -5.0f, 2.0f};
    if (prefix.size() == 3)
      return std::vector<float>{-5.0f, -5.0f, 5.0f, -5.0f};
    return std::vector<float>{-5.0f, -5.0f, -5.0f, 5.0f};
  };

  PrefixStepper s0(logits_fn);
  EXPECT_EQ(search.Decode(&s0, {3, 0, 6, false, /*min_tokens=*/0}),
            (std::vector<int32_t>{0}));

  PrefixStepper s1(logits_fn);
  EXPECT_EQ(search.Decode(&s1, {3, 0, 6, false, /*min_tokens=*/3}),
            (std::vector<int32_t>{0, 1, 1, 2}));
}

TEST(SpeechTokenBounds, EstimatesSpeechDurationAndParsesJson) {
  SpeechTokenBoundsConfig cfg;
  ASSERT_TRUE(SpeechTokenBoundsConfig::ParseJson(
      R"({"min_silence_seconds":0.5,"min_tokens_per_second":2.0,"max_tokens_per_second":10.0,"max_tokens_pad":4})",
      &cfg));
  EXPECT_FLOAT_EQ(cfg.min_silence_seconds, 0.5f);
  EXPECT_FLOAT_EQ(cfg.min_tokens_per_second, 2.0f);
  EXPECT_FLOAT_EQ(cfg.max_tokens_per_second, 10.0f);
  EXPECT_EQ(cfg.max_tokens_pad, 4);

  // Pure silence -> 0.0 s.
  std::vector<float> silence(100, -120.0f);
  EXPECT_FLOAT_EQ(EstimateSpeechSeconds(silence, 20, cfg), 0.0f);

  // Low-level flat stationary noise (-40 dBFS) -> 0.0 s.
  std::vector<float> flat_noise(100, -40.0f);
  EXPECT_FLOAT_EQ(EstimateSpeechSeconds(flat_noise, 20, cfg), 0.0f);

  // 1.0s speech (-15 dBFS) + 0.3s pause (-60 dBFS, <= 0.5s) + 1.0s speech
  // -> full 2.3s preserved.
  std::vector<float> short_pause;
  short_pause.insert(short_pause.end(), 50, -15.0f);
  short_pause.insert(short_pause.end(), 15, -60.0f);
  short_pause.insert(short_pause.end(), 50, -15.0f);
  EXPECT_NEAR(EstimateSpeechSeconds(short_pause, 20, cfg), 2.3f, 0.03f);

  // 1.0s speech + 2.0s silence (> 0.5s) + 1.0s speech -> 2.0s excised -> ~2.0s.
  std::vector<float> long_pause;
  long_pause.insert(long_pause.end(), 50, -15.0f);
  long_pause.insert(long_pause.end(), 100, -60.0f);
  long_pause.insert(long_pause.end(), 50, -15.0f);
  EXPECT_NEAR(EstimateSpeechSeconds(long_pause, 20, cfg), 2.0f, 0.03f);

  // OfflineStream integration + external VAD speech_seconds override.
  OfflineStream stream;
  std::vector<float> wav(16000 * 4, 0.0f);
  for (int i = 0; i < 16000; ++i) {
    wav[i] = 0.25f * std::sin(2.0f * 3.1415926f * 440.0f * i / 16000.0f);
  }
  stream.AcceptWaveform(16000, wav.data(), static_cast<int32_t>(wav.size()));
  auto tb = ComputeSpeechTokenBounds(stream, cfg, /*model_max_ctx=*/100);
  EXPECT_NEAR(tb.speech_seconds, 1.0f, 0.05f);
  EXPECT_EQ(tb.min_tokens, 2);
  EXPECT_EQ(tb.max_tokens, 14);

  stream.SetOption("speech_seconds", "3.0");
  auto tb_override =
      ComputeSpeechTokenBounds(stream, cfg, /*model_max_ctx=*/100);
  EXPECT_FLOAT_EQ(tb_override.speech_seconds, 3.0f);
  EXPECT_EQ(tb_override.min_tokens, 6);
  EXPECT_EQ(tb_override.max_tokens, 34);
}

TEST(AutoregressiveBeamSearch, PostEosContinuationRejectsLowScoreEarlyEos) {
  // Regression test: a low-probability <eos> at step 1 must NOT be admitted
  // into best_finished when it loses to the active beam, otherwise it can sit
  // unpruned outside the beam and beat a longer utterance whose cumulative
  // score drifts lower due to negative per-token log-probs.
  auto symbols = MakeSymbols({"a", "b", "c", "<|eos|>"});
  AutoregressiveVocabSpec vocab;
  vocab.vocab_size = 4;
  vocab.word_start = WordStartMarker::kSentencePieceOrSpace;
  vocab.is_special = IsDefaultSpecialPiece;

  FusionConfig cfg;
  cfg.token_candidates = 4;
  cfg.length_bonus = 0.0f;
  cfg.eos_continue_steps = 4;
  cfg.eos_continue_margin = 1.0f;
  AutoregressiveBeamSearch search(symbols, vocab, cfg, /*width=*/1);

  PrefixStepper stepper([](const std::vector<int32_t> &prefix) {
    if (prefix.empty()) return std::vector<float>{5.0f, -5.0f, -5.0f, -5.0f};
    if (prefix.size() == 1) {
      // Step 1: "b" beats <eos> by 2.0 (logP(b) ~ -0.13, logP(eos) ~ -2.13).
      return std::vector<float>{-5.0f, 5.0f, -5.0f, 3.0f};
    }
    if (prefix.size() == 2) {
      // Step 2: hard word drops cumulative score by ~3.0 (below step-1 <eos>!).
      return std::vector<float>{-1.0f, -1.0f, 0.0f, -5.0f};
    }
    // Step 3: clean utterance end after [0, 1, 2].
    return std::vector<float>{-5.0f, -5.0f, -5.0f, 5.0f};
  });

  EXPECT_EQ(search.Decode(&stepper, {3, 0, 6, false}),
            (std::vector<int32_t>{0, 1, 2}));
}

// A PrefixStepper that takes each step's hypotheses in one StepBatch call,
// records how many each call had, and optionally returns internal-LM logits.
class BatchStepper : public PrefixStepper {
 public:
  BatchStepper(LogitsFn fn, LogitsFn internal_lm)
      : PrefixStepper(fn), fn_(std::move(fn)), ilm_(std::move(internal_lm)) {}

  void Start(AutoregressiveStepResult *result) override { Fill({}, result); }

  void StepBatch(int32_t step, const std::vector<AutoregressiveStepItem> &items,
                 std::vector<AutoregressiveStepResult> *results) override {
    batch_sizes.push_back(static_cast<int32_t>(items.size()));
    results->resize(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
      auto prefix =
          *std::static_pointer_cast<std::vector<int32_t>>(items[i].cache);
      EXPECT_EQ(static_cast<int32_t>(prefix.size()) + 1, step);
      prefix.push_back(items[i].last_token);
      Fill(std::move(prefix), &(*results)[i]);
    }
  }

  std::vector<int32_t> batch_sizes;

 private:
  void Fill(std::vector<int32_t> prefix, AutoregressiveStepResult *result) {
    result->logits = fn_(prefix);
    if (ilm_) result->internal_lm_logits = ilm_(prefix);
    result->cache = std::make_shared<std::vector<int32_t>>(std::move(prefix));
  }

  LogitsFn fn_;
  LogitsFn ilm_;
};

TEST(AutoregressiveBeamSearch, StepsAllLiveHypothesesInOneCall) {
  // Tokens: 0 = "a", 1 = "b", 2 = "c", 3 = "<|eos|>". Every prefix prefers
  // the token after its last one, so a beam of 3 keeps several alive.
  auto symbols = MakeSymbols({"a", "b", "c", "<|eos|>"});
  AutoregressiveVocabSpec vocab;
  vocab.vocab_size = 4;
  vocab.is_special = [](int32_t, const std::string &s) {
    return s == "<|eos|>";
  };
  FusionConfig fusion;
  fusion.token_candidates = 3;
  AutoregressiveBeamSearch search(symbols, vocab, fusion, /*width=*/3);

  auto logits_fn = [](const std::vector<int32_t> &prefix) {
    std::vector<float> logits{0.3f, 0.2f, 0.1f, -3.0f};
    if (prefix.size() == 3) return std::vector<float>{0, 0, 0, 6.0f};
    if (!prefix.empty()) logits[(prefix.back() + 1) % 3] += 1.0f;
    return logits;
  };
  AutoregressiveDecodeParams params{/*eos_id=*/3, 0, /*max_tokens=*/5};

  PrefixStepper one_by_one(logits_fn);
  BatchStepper batched(logits_fn, nullptr);
  auto expected = search.Decode(&one_by_one, params);
  EXPECT_EQ(expected, (std::vector<int32_t>{0, 1, 2}));
  EXPECT_EQ(search.Decode(&batched, params), expected);
  // Steps 1 to 3 take the whole beam of 3 at once; step 4 would only have
  // finished hypotheses.
  EXPECT_EQ(batched.batch_sizes, (std::vector<int32_t>{3, 3, 3}));
}

TEST(AutoregressiveBeamSearch, SubtractsInternalLm) {
  // Tokens: 0 = "a", 1 = "b", 2 = "<|eos|>". The recognizer slightly prefers
  // "a", which its internal LM predicts strongly: log P_AED is about -0.31
  // for "a" and -1.31 for "b", log P_ILM -0.10 and -3.10.
  auto symbols = MakeSymbols({"a", "b", "<|eos|>"});
  AutoregressiveVocabSpec vocab;
  vocab.vocab_size = 3;
  vocab.is_special = [](int32_t, const std::string &s) {
    return s == "<|eos|>";
  };
  auto logits_fn = [](const std::vector<int32_t> &prefix) {
    if (prefix.empty()) return std::vector<float>{1.0f, 0.0f, -10.0f};
    return std::vector<float>{0.0f, 0.0f, 5.0f};
  };
  auto ilm_fn = [](const std::vector<int32_t> &prefix) {
    if (prefix.empty()) return std::vector<float>{3.0f, 0.0f, 0.0f};
    return std::vector<float>{0.0f, 0.0f, 0.0f};
  };
  AutoregressiveDecodeParams params{/*eos_id=*/2, 0, /*max_tokens=*/1};

  FusionConfig fusion;
  fusion.token_candidates = 3;
  {
    AutoregressiveBeamSearch search(symbols, vocab, fusion, /*width=*/2);
    BatchStepper stepper(logits_fn, ilm_fn);
    EXPECT_EQ(search.Decode(&stepper, params), (std::vector<int32_t>{0}));
  }
  fusion.internal_lm_weight = 1.0f;
  AutoregressiveBeamSearch search(symbols, vocab, fusion, /*width=*/2);
  BatchStepper stepper(logits_fn, ilm_fn);
  EXPECT_EQ(search.Decode(&stepper, params), (std::vector<int32_t>{1}));

  // A model without internal-LM logits cannot honor the weight.
  PrefixStepper no_internal_lm(logits_fn);
  EXPECT_THROW(search.Decode(&no_internal_lm, params), std::runtime_error);
}

}  // namespace
}  // namespace sherpa_onnx
