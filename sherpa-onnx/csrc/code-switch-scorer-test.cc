// sherpa-onnx/csrc/code-switch-scorer-test.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/code-switch-scorer.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/ctc-prefix-search.h"
#include "sherpa-onnx/csrc/test-scorers.h"
#include "sherpa-onnx/csrc/transducer-prefix-search.h"

namespace sherpa_onnx {
namespace {

// Brute-force exact 2-state Viterbi over all 2^T mode assignments for a token
// sequence, matching CodeSwitchScorer's reset-on-enter and finish semantics.
double ExactViterbi(const BigramTableScorer &prim, const BigramTableScorer &sec,
                    const std::vector<UnitId> &seq,
                    const CodeSwitchScorerOptions &opt) {
  const double neg_inf = -std::numeric_limits<double>::infinity();
  const size_t T = seq.size();
  double best = neg_inf;
  const uint64_t total_masks = uint64_t{1} << T;
  for (uint64_t mask = 0; mask < total_masks; ++mask) {
    double score = 0.0;
    UnitId prev_p = BigramTableScorer::kStart;
    UnitId prev_s = BigramTableScorer::kStart;
    int prev_mode = 0;  // 0 = primary, 1 = secondary
    for (size_t t = 0; t < T; ++t) {
      int mode = static_cast<int>((mask >> t) & 1);
      UnitId u = seq[t];
      if (mode == 0) {
        if (prev_mode == 1) score -= opt.exit_cost;
        score += prim.LogScore(prev_p, u);
        if (!opt.reset_secondary_on_enter) prev_s = u;
      } else {
        if (prev_mode == 0) {
          score -= opt.enter_cost;
          if (opt.reset_secondary_on_enter) prev_s = BigramTableScorer::kStart;
        }
        score += opt.secondary_scale * sec.LogScore(prev_s, u) +
                 opt.secondary_offset;
        prev_s = u;
      }
      prev_p = u;
      prev_mode = mode;
    }
    // End of sequence: either end in prev_mode or exit secondary -> primary.
    double end_prim = (prev_mode == 1 ? score - opt.exit_cost : score) +
                      prim.FinalLogScore(prev_p);
    double end_sec = neg_inf;
    if (prev_mode == 1) {
      end_sec = score + (opt.score_secondary_end
                             ? opt.secondary_scale * sec.FinalLogScore(prev_s)
                             : 0.0);
    }
    best = std::max(best, std::max(end_prim, end_sec));
  }
  return best;
}

double ScoreSequence(Scorer *scorer, const std::vector<UnitId> &seq) {
  auto utt = scorer->NewUtterance();
  const ScorerInfo &info = scorer->Info();
  std::vector<uint64_t> a((info.state_bytes + 7) / 8 + 1);
  std::vector<uint64_t> b((info.state_bytes + 7) / 8 + 1);
  auto *cur = reinterpret_cast<std::byte *>(a.data());
  auto *nxt = reinterpret_cast<std::byte *>(b.data());
  scorer->Start(utt.get(), cur);
  double total = 0.0;
  for (UnitId u : seq) {
    ScorerExtension ext = {{utt.get(), cur}, u, nxt};
    ScorerAdvanceResult res;
    scorer->Advance({&ext, 1}, &res);
    EXPECT_FALSE(res.rejected);
    total += res.log_score;
    if (info.destroy_state != nullptr) info.destroy_state(cur);
    std::swap(cur, nxt);
  }
  ScorerStateRef ref = {utt.get(), cur};
  ScorerFinalScore fin;
  scorer->Finish({&ref, 1}, &fin);
  EXPECT_TRUE(fin.accepted);
  total += fin.log_score;
  if (info.destroy_state != nullptr) info.destroy_state(cur);
  return total;
}

std::unique_ptr<BigramTableScorer> NativeScorer() {
  // Tokens 1, 2 are native; tokens 3, 4 are foreign (English).
  auto m = std::make_unique<BigramTableScorer>(ScorerUnit::kAsrToken, -6.0f);
  m->Set(BigramTableScorer::kStart, 1, -0.5f);
  m->Set(BigramTableScorer::kStart, 2, -0.6f);
  m->Set(1, 1, -0.4f);
  m->Set(1, 2, -0.3f);
  m->Set(2, 1, -0.3f);
  m->Set(2, 2, -0.5f);
  // Weak bridge back from foreign tokens into native.
  m->Set(3, 1, -1.2f);
  m->Set(4, 1, -1.1f);
  m->Set(4, 2, -1.0f);
  m->SetFinal(1, -0.2f);
  m->SetFinal(2, -0.3f);
  m->SetFinal(3, -3.5f);
  m->SetFinal(4, -3.5f);
  return m;
}

std::unique_ptr<BigramTableScorer> ForeignScorer() {
  // Tokens 3, 4 are English; tokens 1, 2 are out-of-language.
  auto m = std::make_unique<BigramTableScorer>(ScorerUnit::kAsrToken, -7.0f);
  m->Set(BigramTableScorer::kStart, 3, -1.0f);
  m->Set(BigramTableScorer::kStart, 4, -1.2f);
  m->Set(3, 4, -0.2f);
  m->Set(4, 3, -0.4f);
  m->Set(3, 3, -0.8f);
  m->SetFinal(3, -0.4f);
  m->SetFinal(4, -0.2f);
  return m;
}

TEST(CodeSwitchScorer, MatchesExactBruteForceViterbiWithoutPruning) {
  CodeSwitchScorerOptions opt;
  opt.secondary_scale = 0.8f;
  opt.secondary_offset = 0.3f;
  opt.enter_cost = 1.8f;
  opt.exit_cost = 0.6f;
  opt.reset_secondary_on_enter = true;
  opt.prune_margin = -1.0f;  // Exact (no secondary pruning).
  opt.score_secondary_end = true;

  auto prim_ref = NativeScorer();
  auto sec_ref = ForeignScorer();
  auto cs = MakeCodeSwitchScorer(NativeScorer(), ForeignScorer(), opt);

  std::vector<std::vector<UnitId>> sequences = {
      {},
      {1, 2, 1, 2},
      {3, 4, 3},
      {1, 2, 3, 4, 1, 2},
      {1, 3, 4, 3, 4},
      {1, 3, 1, 3, 4, 2},
      {2, 4, 3, 2, 1, 3, 4},
  };
  for (const auto &seq : sequences) {
    double got = ScoreSequence(cs.get(), seq);
    double expected = ExactViterbi(*prim_ref, *sec_ref, seq, opt);
    EXPECT_NEAR(got, expected, 1e-4);
  }
  EXPECT_EQ(CodeSwitchScorerLiveStates(), 0);
}

TEST(CodeSwitchScorer, ExactPrimaryIdentityWhenSecondaryNeverWins) {
  CodeSwitchScorerOptions opt;
  opt.enter_cost = 50.0f;  // Secondary cannot win.
  opt.prune_margin = 2.0f;

  auto prim_only = NativeScorer();
  auto cs = MakeCodeSwitchScorer(NativeScorer(), ForeignScorer(), opt);

  for (const auto &seq : std::vector<std::vector<UnitId>>{
           {}, {1, 2, 1}, {1, 3, 4, 2}, {2, 2, 1, 1}}) {
    EXPECT_NEAR(ScoreSequence(cs.get(), seq),
                ScoreSequence(prim_only.get(), seq), 1e-5);
  }
  EXPECT_EQ(CodeSwitchScorerLiveStates(), 0);
}

TEST(CodeSwitchScorer, PruningPreservesViterbiOnNativeAndCodeSwitched) {
  CodeSwitchScorerOptions exact_opt;
  exact_opt.secondary_scale = 1.0f;
  exact_opt.secondary_offset = 0.0f;
  exact_opt.enter_cost = 1.5f;
  exact_opt.exit_cost = 0.5f;
  exact_opt.prune_margin = -1.0f;

  CodeSwitchScorerOptions pruned_opt = exact_opt;
  pruned_opt.prune_margin = 4.0f;

  auto cs_exact =
      MakeCodeSwitchScorer(NativeScorer(), ForeignScorer(), exact_opt);
  auto cs_pruned =
      MakeCodeSwitchScorer(NativeScorer(), ForeignScorer(), pruned_opt);

  for (const auto &seq :
       std::vector<std::vector<UnitId>>{{1, 2, 1, 2, 1},
                                        {1, 2, 3, 4, 1, 2},
                                        {3, 4, 3, 4},
                                        {1, 2, 1, 3, 4, 2, 1, 3, 4}}) {
    EXPECT_NEAR(ScoreSequence(cs_pruned.get(), seq),
                ScoreSequence(cs_exact.get(), seq), 1e-4);
  }
  EXPECT_EQ(CodeSwitchScorerLiveStates(), 0);
}

TEST(CodeSwitchScorer, RescuesCodeSwitchInCtcAndTransducerSearch) {
  // Acoustic frames prefer native (1, 2) then foreign span (3, 4) then native
  // (1). Under primary-only LM (penalizes 3, 4 by -6 each), CTC/TDT overwrites
  // 3, 4 with native tokens; under CodeSwitchScorer, 3, 4 survives!
  const int32_t vocab_size = 5;  // 0=blank, 1..4 tokens
  auto vocab = std::make_shared<CtcSearchVocabulary>();
  vocab->tokens.resize(vocab_size);
  for (int32_t v = 1; v < vocab_size; ++v) {
    vocab->tokens[v].chars = {'a' + v - 1};
  }

  // Construct 5 CTC frames: [1, 3 (ambiguous with 2), 4 (ambiguous with 1), 1]
  std::vector<std::vector<float>> frames = {
      {-4.0f, -0.1f, -3.0f, -5.0f, -5.0f},  // strong 1
      {-4.0f, -4.0f, -1.6f, -0.3f, -4.0f},  // 3 slightly better than 2
      {-4.0f, -1.6f, -4.0f, -4.0f, -0.3f},  // 4 slightly better than 1
      {-4.0f, -0.1f, -3.0f, -5.0f, -5.0f},  // strong 1
  };
  std::vector<float> flat;
  for (const auto &f : frames) flat.insert(flat.end(), f.begin(), f.end());

  CtcPrefixSearchOptions ctc_opt;
  ctc_opt.max_active = 8;
  ctc_opt.max_token_candidates = 4;

  auto prim = NativeScorer();
  CtcPrefixSearch prim_search(ctc_opt, vocab, {prim.get()}, {0.6f});
  prim_search.Decode(flat.data(), static_cast<int32_t>(frames.size()));
  auto prim_hyps = prim_search.Finish(1);
  ASSERT_FALSE(prim_hyps.empty());
  // Monolingual native LM overwrites {3, 4} with native {2, 1}.
  EXPECT_NE(prim_hyps[0].tokens, (std::vector<int32_t>{1, 3, 4, 1}));

  CodeSwitchScorerOptions cs_opt;
  cs_opt.enter_cost = 1.5f;
  cs_opt.exit_cost = 0.5f;
  cs_opt.prune_margin = 4.0f;
  auto cs = MakeCodeSwitchScorer(NativeScorer(), ForeignScorer(), cs_opt);
  {
    CtcPrefixSearch cs_search(ctc_opt, vocab, {cs.get()}, {0.6f});
    cs_search.Decode(flat.data(), static_cast<int32_t>(frames.size()));
    auto cs_hyps = cs_search.Finish(1);
    ASSERT_FALSE(cs_hyps.empty());
    EXPECT_EQ(cs_hyps[0].tokens, (std::vector<int32_t>{1, 3, 4, 1}));
  }
  EXPECT_EQ(CodeSwitchScorerLiveStates(), 0);
}

TEST(CodeSwitchScorer, RescuesCodeSwitchInTransducerSearch) {
  const int32_t vocab_size = 5;  // 0=blank, 1..4 tokens
  auto vocab = std::make_shared<SearchVocabulary>();
  vocab->blank_id = 0;
  vocab->tokens.resize(vocab_size);
  for (int32_t v = 1; v < vocab_size; ++v) {
    vocab->tokens[v].chars = {'a' + v - 1};
  }

  // 4 frames, stateless 1-symbol-per-frame transducer:
  // Frame 0: strong 1; Frame 1: 3 slightly beats 2; Frame 2: 4 slightly beats
  // 1; Frame 3: strong 1.
  std::vector<std::vector<float>> frames = {
      {-4.0f, -0.1f, -3.0f, -5.0f, -5.0f},
      {-4.0f, -4.0f, -1.6f, -0.3f, -4.0f},
      {-4.0f, -1.6f, -4.0f, -4.0f, -0.3f},
      {-4.0f, -0.1f, -3.0f, -5.0f, -5.0f},
  };

  auto run = [&](Scorer *scorer) {
    TransducerPrefixSearchOptions opt;
    opt.topology = TransducerTopology::kOneSymbolPerFrame;
    opt.max_active = 8;
    opt.max_token_candidates = 4;
    TransducerPrefixSearch search(opt, vocab, {scorer}, {0.6f});
    for (int32_t t = 0; t < static_cast<int32_t>(frames.size()); ++t) {
      do {
        const auto &frontier = search.Frontier();
        std::vector<float> rows;
        rows.reserve(frontier.size() * vocab_size);
        for (size_t i = 0; i < frontier.size(); ++i) {
          rows.insert(rows.end(), frames[t].begin(), frames[t].end());
        }
        search.Expand(rows.data(), nullptr);
        std::vector<ScorerExtension> exts;
        while (search.GatherScorerWave(0, &exts)) {
          std::vector<ScorerAdvanceResult> res(exts.size());
          scorer->Advance({exts.data(), exts.size()}, res.data());
          search.ApplyScorerWave(0, res.data());
          exts.clear();
        }
      } while (search.EndRound());
      search.EndFrame();
    }
    return search.Finish(1);
  };

  auto prim = NativeScorer();
  auto prim_hyps = run(prim.get());
  ASSERT_FALSE(prim_hyps.empty());
  EXPECT_NE(prim_hyps[0].tokens, (std::vector<int32_t>{1, 3, 4, 1}));

  CodeSwitchScorerOptions cs_opt;
  cs_opt.enter_cost = 1.5f;
  cs_opt.exit_cost = 0.5f;
  cs_opt.prune_margin = 4.0f;
  auto cs = MakeCodeSwitchScorer(NativeScorer(), ForeignScorer(), cs_opt);
  auto cs_hyps = run(cs.get());
  ASSERT_FALSE(cs_hyps.empty());
  EXPECT_EQ(cs_hyps[0].tokens, (std::vector<int32_t>{1, 3, 4, 1}));
  EXPECT_EQ(CodeSwitchScorerLiveStates(), 0);
}

TEST(CodeSwitchScorer, FactoryRejectsInvalidExtraOptions) {
  ScorerOptions opts;
  opts.type = "code-switch";
  opts.common.unit = "token";

  opts.extra = "{}";
  EXPECT_THROW(CreateScorer(opts), std::runtime_error);

  opts.extra =
      R"({"primary":{"type":"onnx-rnn"},"secondary":{"type":"onnx-rnn"},"unknown":1})";
  EXPECT_THROW(CreateScorer(opts), std::runtime_error);

  opts.extra =
      R"({"primary":{"type":"onnx-rnn"},"secondary":{"type":"onnx-rnn"},"enter-cost":-1})";
  EXPECT_THROW(CreateScorer(opts), std::runtime_error);
}

}  // namespace
}  // namespace sherpa_onnx
