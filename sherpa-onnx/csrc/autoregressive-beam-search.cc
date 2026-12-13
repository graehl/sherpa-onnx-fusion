// sherpa-onnx/csrc/autoregressive-beam-search.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/autoregressive-beam-search.h"

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/math.h"
#include "sherpa-onnx/csrc/text-utils.h"
#include "utf8proc.h"  // NOLINT

namespace sherpa_onnx {
namespace {

struct Hypothesis {
  uint32_t node = ScoredPrefixTrie::kRoot;
  float acoustic = 0;
  float score = 0;
  std::string suffix;
  std::shared_ptr<void> cache;  // State immediately before the last token.
  bool finished = false;
};

std::vector<float> ExtractWeights(const FusionConfig &fusion) {
  std::vector<float> weights;
  weights.reserve(fusion.scorers.size());
  for (const auto &s : fusion.scorers) weights.push_back(s.weight);
  return weights;
}

// Turns a step's logits into next-token log scores in place:
// log P_AED - internal_lm_weight * log P_ILM.
void NormalizeStep(float internal_lm_weight, AutoregressiveStepResult *r) {
  const int32_t n = static_cast<int32_t>(r->logits.size());
  LogSoftmax(r->logits.data(), n);
  if (internal_lm_weight == 0) return;
  if (r->internal_lm_logits.size() != r->logits.size()) {
    throw std::runtime_error(
        "internal-lm-weight is set, but the decoder returns no internal-LM "
        "logits (its graph needs an internal_lm_logits output)");
  }
  LogSoftmax(r->internal_lm_logits.data(), n);
  for (int32_t i = 0; i < n; ++i) {
    r->logits[i] -= internal_lm_weight * r->internal_lm_logits[i];
  }
}

}  // namespace

void AutoregressiveStepper::Start(AutoregressiveStepResult *result) {
  result->cache = Initial(&result->logits);
}

void AutoregressiveStepper::StepBatch(
    int32_t step, const std::vector<AutoregressiveStepItem> &items,
    std::vector<AutoregressiveStepResult> *results) {
  results->resize(items.size());
  for (size_t i = 0; i < items.size(); ++i) {
    (*results)[i].cache =
        Step(items[i].last_token, step, items[i].cache, &(*results)[i].logits);
  }
}

bool IsDefaultSpecialPiece(int32_t /*id*/, const std::string &piece) {
  if (piece.empty()) return true;
  if (piece.size() >= 4 && piece[0] == '<' && piece[1] == '|' &&
      piece[piece.size() - 2] == '|' && piece.back() == '>') {
    return true;
  }
  return piece == "<pad>" || piece == "<unk>" || piece == "<s>" ||
         piece == "</s>" || piece == "<blk>";
}

SearchToken DecodeUtf8Piece(const std::string &bytes,
                            WordStartMarker word_start, bool lower,
                            std::string *unfinished_suffix) {
  SearchToken text;
  size_t i = 0;
  if (word_start == WordStartMarker::kSentencePieceOrSpace &&
      bytes.size() >= 3 && static_cast<uint8_t>(bytes[0]) == 0xe2 &&
      static_cast<uint8_t>(bytes[1]) == 0x96 &&
      static_cast<uint8_t>(bytes[2]) == 0x81) {
    text.starts_word = true;
    i = 3;
  } else if (!bytes.empty() && bytes[0] == ' ') {
    text.starts_word = true;
    i = 1;
  }
  for (; i < bytes.size();) {
    const auto *p = reinterpret_cast<const uint8_t *>(bytes.data() + i);
    int32_t cp;
    auto n = utf8proc_iterate(p, bytes.size() - i, &cp);
    if (n <= 0) {
      if (*p >= 0xc2 && *p <= 0xf4 &&
          bytes.size() - i < static_cast<size_t>(utf8proc_utf8class[*p]) &&
          std::all_of(
              p + 1, p + (bytes.size() - i),
              [](uint8_t b) { return (b & 0xc0) == 0x80; })) {
        *unfinished_suffix = bytes.substr(i);
        break;
      }
      ++i;
      continue;
    }
    text.chars.push_back(lower ? ToSimpleLower(cp) : cp);
    i += n;
  }
  return text;
}

AutoregressiveBeamSearch::AutoregressiveBeamSearch(
    const SymbolTable &symbols, const AutoregressiveVocabSpec &vocab,
    const FusionConfig &fusion, int32_t width)
    : AutoregressiveBeamSearch(symbols, vocab, fusion, width,
                               CreateScorers(fusion.scorers),
                               ExtractWeights(fusion)) {}

AutoregressiveBeamSearch::AutoregressiveBeamSearch(
    const SymbolTable &symbols, const AutoregressiveVocabSpec &vocab,
    const FusionConfig &fusion, int32_t width,
    std::vector<std::unique_ptr<Scorer>> scorers, std::vector<float> weights)
    : fusion_(fusion),
      width_(std::max<int32_t>(1, width)),
      word_start_(vocab.word_start),
      pieces_(std::max<int32_t>(0, vocab.vocab_size)),
      vocabulary_(std::make_shared<SearchVocabulary>()),
      owned_(std::move(scorers)),
      weights_(std::move(weights)) {
  InitVocabulary(symbols, vocab);
  for (auto &s : owned_) scorers_.push_back(s.get());
  PrepareScorers(*vocabulary_, scorers_);
}

void AutoregressiveBeamSearch::InitVocabulary(
    const SymbolTable &symbols, const AutoregressiveVocabSpec &vocab) {
  const int32_t vocab_size = std::max<int32_t>(0, vocab.vocab_size);
  const bool lower = fusion_.scorer_text_case == "lower";
  vocabulary_->tokens.resize(vocab_size);
  for (int32_t id = 0; id < vocab_size; ++id) {
    if (symbols.Contains(id)) pieces_[id] = symbols[id];
    const bool special = vocab.is_special ? vocab.is_special(id, pieces_[id])
                                          : pieces_[id].empty();
    if (special) {
      vocabulary_->tokens[id].emit = false;
      continue;
    }
    std::string suffix;
    vocabulary_->tokens[id] =
        DecodeUtf8Piece(pieces_[id], word_start_, lower, &suffix);
    vocabulary_->tokens[id].emit = true;
  }
}

std::vector<int32_t> AutoregressiveBeamSearch::Decode(
    AutoregressiveStepper *stepper,
    const AutoregressiveDecodeParams &params) const {
  ScoredPrefixTrie trie(vocabulary_, scorers_, weights_, 0, ' ');
  const auto unit = fusion_.length_bonus_unit == "word"
                        ? LengthBonusUnit::kWord
                        : LengthBonusUnit::kToken;
  const bool lower = fusion_.scorer_text_case == "lower";
  const int32_t topk =
      fusion_.token_candidates > 0 ? fusion_.token_candidates : 8;
  const int32_t limit = std::max<int32_t>(0, params.max_tokens);
  const int32_t eos = params.eos_id;
  const bool continue_after_eos = fusion_.eos_continue_steps > 0;
  const int32_t min_tokens = std::max<int32_t>(0, params.min_tokens);

  auto score = [&](const Hypothesis &h, bool final) {
    const auto &node = *trie.At(h.node);
    return h.acoustic + node.scorer_total +
           fusion_.length_bonus * trie.LengthIn(node, unit, final);
  };

  std::vector<AutoregressiveStepItem> items;
  std::vector<AutoregressiveStepResult> stepped;
  std::vector<int32_t> parent_tokens;
  std::vector<Hypothesis> beam(1);
  bool has_best_finished = false;
  Hypothesis best_finished;
  int32_t trailing_steps = 0;
  for (int32_t step = 0; step <= limit; ++step) {
    trie.StartScoring();
    std::vector<Hypothesis> next;
    std::vector<Hypothesis> ends;
    std::vector<uint32_t> end_nodes;

    // One stepper call for every live hypothesis of the step.
    if (step == 0) {
      stepped.assign(1, AutoregressiveStepResult());
      stepper->Start(&stepped[0]);
    } else {
      items.clear();
      for (const auto &parent : beam) {
        if (!parent.finished) {
          items.push_back({trie.At(parent.node)->token, parent.cache});
        }
      }
      stepped.clear();
      stepper->StepBatch(step, items, &stepped);
    }
    size_t live = 0;

    for (const auto &parent : beam) {
      if (parent.finished) {
        next.push_back(parent);
        continue;
      }
      Hypothesis end = parent;
      end.finished = true;
      end.cache.reset();

      AutoregressiveStepResult &result = stepped[live++];
      NormalizeStep(fusion_.internal_lm_weight, &result);
      const std::shared_ptr<void> &cache = result.cache;
      const std::vector<float> &logits = result.logits;
      const int32_t logit_size = static_cast<int32_t>(logits.size());

      if (step < limit) {
        const int32_t cand_limit =
            params.candidate_vocab_size > 0
                ? std::min(params.candidate_vocab_size, logit_size)
                : logit_size;
        const int32_t k = std::min(topk, cand_limit);
        if (fusion_.loop_guard.Enabled()) {
          trie.TokensOf(parent.node, &parent_tokens);
        }
        for (int32_t id : TopkIndex(logits.data(), cand_limit, k)) {
          if (id == eos ||
              id >= static_cast<int32_t>(vocabulary_->tokens.size()) ||
              !vocabulary_->tokens[id].emit) {
            continue;
          }
          if (fusion_.loop_guard.Enabled() &&
              WouldTriggerRepetitionLoop(parent_tokens, id,
                                         fusion_.loop_guard)) {
            continue;
          }
          Hypothesis child;
          auto text = DecodeUtf8Piece(parent.suffix + pieces_[id], word_start_,
                                      lower, &child.suffix);
          child.node = trie.AppendChild(parent.node, id, text);
          child.cache = cache;
          child.acoustic = parent.acoustic + logits[id];
          next.push_back(std::move(child));
        }
      }
      if (!(params.forbid_empty && step == 0)) {
        end.acoustic += logits[eos];
        end_nodes.push_back(end.node);
        ends.push_back(std::move(end));
      }
    }

    for (size_t s = 0; s < scorers_.size(); ++s) {
      std::vector<ScorerExtension> extensions;
      while (trie.GatherScorerWave(s, &extensions)) {
        std::vector<ScorerAdvanceResult> results(extensions.size());
        scorers_[s]->Advance({extensions.data(), extensions.size()},
                             results.data());
        trie.ApplyScorerWave(s, results.data());
        extensions.clear();
      }
    }
    trie.FinishScoring();

    next.erase(std::remove_if(next.begin(), next.end(),
                              [&](Hypothesis &h) {
                                if (!h.finished) h.score = score(h, false);
                                return trie.At(h.node)->rejected;
                              }),
               next.end());

    std::vector<float> final_scores;
    std::vector<bool> accepted;
    trie.FinalScores(end_nodes, &final_scores, &accepted);

    if (!continue_after_eos) {
      for (size_t i = 0; i < ends.size(); ++i) {
        if (!accepted[i]) continue;
        auto &h = ends[i];
        h.score = score(h, true);
        for (size_t s = 0; s < weights_.size(); ++s) {
          h.score += weights_[s] * final_scores[i * weights_.size() + s];
        }
        next.push_back(std::move(h));
      }
      if (next.empty()) return {};
    }

    const auto keep = std::min<size_t>(width_, next.size());
    if (keep > 0) {
      std::partial_sort(next.begin(), next.begin() + keep, next.end(),
                        [](const Hypothesis &a, const Hypothesis &b) {
                          if (a.score != b.score) return a.score > b.score;
                          return a.node < b.node;
                        });
      next.resize(keep);
      if (fusion_.score_beam > 0) {
        while (next.back().score < next.front().score - fusion_.score_beam) {
          next.pop_back();
        }
      }
    }

    bool improved_finished = false;
    bool replaced_best_finished = false;
    uint32_t prev_best_finished_node = ScoredPrefixTrie::kRoot;
    if (continue_after_eos) {
      // Only admit an <eos> hypothesis into best_finished if it would have
      // survived the active beam cut (and score_beam) at this step. Otherwise a
      // low-probability early <eos> (e.g. step 1) can sit unpruned outside the
      // beam and beat a full utterance whenever net per-token score is
      // negative.
      const bool beam_full = next.size() >= width_;
      const float beam_floor = beam_full ? next.back().score : -1e30f;
      const float score_floor =
          (!next.empty() && fusion_.score_beam > 0)
              ? (next.front().score - fusion_.score_beam)
              : -1e30f;
      const float admit_floor = std::max(beam_floor, score_floor);

      for (size_t i = 0; i < ends.size(); ++i) {
        if (!accepted[i]) continue;
        if (step < min_tokens && !next.empty()) continue;
        auto &h = ends[i];
        h.score = score(h, true);
        for (size_t s = 0; s < weights_.size(); ++s) {
          h.score += weights_[s] * final_scores[i * weights_.size() + s];
        }
        if (!next.empty() && h.score < admit_floor) continue;
        if (!has_best_finished || h.score > best_finished.score ||
            (h.score == best_finished.score && h.node < best_finished.node)) {
          if (has_best_finished) {
            replaced_best_finished = true;
            prev_best_finished_node = best_finished.node;
            trie.At(prev_best_finished_node)->pinned = false;
          }
          best_finished = std::move(h);
          has_best_finished = true;
          improved_finished = true;
        }
      }
      if (next.empty()) {
        if (has_best_finished) break;
        return {};
      }
    }
    for (const auto &h : beam) trie.At(h.node)->pinned = false;
    for (const auto &h : next) trie.At(h.node)->pinned = true;
    if (has_best_finished) trie.At(best_finished.node)->pinned = true;
    if (replaced_best_finished) trie.ReleaseIfUnused(prev_best_finished_node);
    for (auto node : trie.NewNodes()) trie.ReleaseIfUnused(node);
    for (const auto &h : beam) trie.ReleaseIfUnused(h.node);
    beam = std::move(next);
    if (!continue_after_eos) {
      if (std::all_of(beam.begin(), beam.end(),
                      [](const Hypothesis &h) { return h.finished; })) {
        break;
      }
    } else if (step == limit) {
      break;
    } else if (has_best_finished) {
      const float gap = best_finished.score - beam.front().score;
      if (gap <= 0.0f) {
        trailing_steps = 0;
      } else {
        if (fusion_.eos_continue_margin > 0.0f &&
            gap > fusion_.eos_continue_margin) {
          break;
        }
        if (step >= min_tokens) {
          trailing_steps = improved_finished ? 1 : (trailing_steps + 1);
          if (trailing_steps > fusion_.eos_continue_steps) {
            break;
          }
        }
      }
    }
  }

  std::vector<int32_t> tokens;
  const uint32_t best_node = (continue_after_eos && has_best_finished)
                                 ? best_finished.node
                                 : beam.front().node;
  trie.TokensOf(best_node, &tokens);
  return tokens;
}

}  // namespace sherpa_onnx
