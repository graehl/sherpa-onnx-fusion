// sherpa-onnx/csrc/autoregressive-beam-search-test.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/autoregressive-beam-search.h"

#include <cstring>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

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

}  // namespace
}  // namespace sherpa_onnx
