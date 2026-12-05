// sherpa-onnx/csrc/offline-whisper-beam-search.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/offline-whisper-beam-search.h"

#include <algorithm>
#include <array>
#include <utility>

#include "sherpa-onnx/csrc/math.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/text-utils.h"
#include "utf8proc.h"  // NOLINT

namespace sherpa_onnx {
namespace {

// A token can start or end inside one scalar. Keep the unfinished suffix
// with the hypothesis so siblings can complete it differently.
SearchToken DecodePiece(const std::string &bytes, bool lower,
                        std::string *suffix) {
  SearchToken text;
  for (size_t i = 0; i < bytes.size();) {
    const auto *p = reinterpret_cast<const uint8_t *>(bytes.data() + i);
    int32_t cp;
    auto n = utf8proc_iterate(p, bytes.size() - i, &cp);
    if (n <= 0) {
      if (*p >= 0xc2 && *p <= 0xf4 &&
          bytes.size() - i < static_cast<size_t>(utf8proc_utf8class[*p]) &&
          std::all_of(
              p + 1, p + (bytes.size() - i),
              [](uint8_t b) { return (b & 0xc0) == 0x80; })) {
        *suffix = bytes.substr(i);
        break;
      }
      ++i;
      continue;
    }
    if (i == 0 && cp == ' ') {
      text.starts_word = true;
    } else {
      text.chars.push_back(lower ? ToSimpleLower(cp) : cp);
    }
    i += n;
  }
  return text;
}

using Cache = std::pair<Ort::Value, Ort::Value>;

struct Hypothesis {
  uint32_t node = ScoredPrefixTrie::kRoot;
  float acoustic = 0;
  float score = 0;
  std::string suffix;
  std::shared_ptr<Cache> cache;  // State immediately before the last token.
  bool finished = false;
};

}  // namespace

OfflineWhisperBeamSearch::OfflineWhisperBeamSearch(OfflineWhisperModel *model,
                                                   const SymbolTable &symbols,
                                                   const FusionConfig &fusion,
                                                   int32_t width)
    : model_(model),
      fusion_(fusion),
      width_(width),
      pieces_(model->EOT()),
      vocabulary_(std::make_shared<SearchVocabulary>()),
      owned_(CreateScorers(fusion.scorers)) {
  vocabulary_->tokens.resize(model->EOT());
  for (int32_t id = 0; id < model->EOT(); ++id) {
    if (symbols.Contains(id)) pieces_[id] = symbols[id];
    std::string suffix;
    vocabulary_->tokens[id] =
        DecodePiece(pieces_[id], fusion.scorer_text_case == "lower", &suffix);
    vocabulary_->tokens[id].emit = !pieces_[id].empty();
  }
  for (auto &s : owned_) scorers_.push_back(s.get());
  for (const auto &s : fusion.scorers) weights_.push_back(s.weight);
  PrepareScorers(*vocabulary_, scorers_);
}

std::vector<int32_t> OfflineWhisperBeamSearch::Decode(
    OfflineWhisperModel::DecoderOutput initial, int32_t limit) const {
  ScoredPrefixTrie trie(vocabulary_, scorers_, weights_, 0, ' ');
  const auto unit = fusion_.length_bonus_unit == "word"
                        ? LengthBonusUnit::kWord
                        : LengthBonusUnit::kToken;
  const int32_t eot = model_->EOT();
  const int64_t prompt = *std::get<5>(initial).GetTensorData<int64_t>();
  limit = std::min<int32_t>(limit, model_->TextCtx() - prompt);
  auto score = [&](const Hypothesis &h, bool final) {
    const auto &node = *trie.At(h.node);
    return h.acoustic + node.scorer_total +
           fusion_.length_bonus * trie.LengthIn(node, unit, final);
  };
  std::vector<Hypothesis> beam(1);
  for (int32_t step = 0; step <= limit; ++step) {
    trie.StartScoring();
    std::vector<Hypothesis> next;
    std::vector<Hypothesis> ends;
    std::vector<uint32_t> end_nodes;
    for (const auto &parent : beam) {
      if (parent.finished) {
        next.push_back(parent);
        continue;
      }
      Hypothesis end = parent;
      end.finished = true;
      end.cache.reset();
      if (step < limit) {
        Ort::Value logits{nullptr};
        std::shared_ptr<Cache> cache;
        if (step == 0) {
          logits = std::move(std::get<0>(initial));
          cache = std::make_shared<Cache>(std::move(std::get<1>(initial)),
                                          std::move(std::get<2>(initial)));
        } else {
          std::array<int64_t, 2> shape{1, 1};
          auto token = Ort::Value::CreateTensor<int64_t>(model_->Allocator(),
                                                         shape.data(), 2);
          auto offset = Ort::Value::CreateTensor<int64_t>(model_->Allocator(),
                                                          shape.data(), 1);
          *token.GetTensorMutableData<int64_t>() = trie.At(parent.node)->token;
          *offset.GetTensorMutableData<int64_t>() = prompt + step - 1;
          auto out = model_->ForwardDecoder(
              std::move(token), View(&parent.cache->first),
              View(&parent.cache->second), View(&std::get<3>(initial)),
              View(&std::get<4>(initial)), std::move(offset));
          logits = std::move(std::get<0>(out));
          cache = std::make_shared<Cache>(std::move(std::get<1>(out)),
                                          std::move(std::get<2>(out)));
        }
        auto info = logits.GetTensorTypeAndShapeInfo();
        auto *p = logits.GetTensorMutableData<float>() +
                  info.GetElementCount() - info.GetShape().back();
        // In text mode only regular tokens and EOT are legal continuations.
        LogSoftmax(p, eot + 1);
        end.acoustic += p[eot];
        for (int32_t id : TopkIndex(p, eot, fusion_.token_candidates)) {
          if (!vocabulary_->tokens[id].emit) continue;
          Hypothesis child;
          auto text =
              DecodePiece(parent.suffix + pieces_[id],
                          fusion_.scorer_text_case == "lower", &child.suffix);
          child.node = trie.AppendChild(parent.node, id, text);
          child.cache = cache;
          child.acoustic = parent.acoustic + p[id];
          next.push_back(std::move(child));
        }
      }
      end_nodes.push_back(end.node);
      ends.push_back(std::move(end));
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
    for (size_t i = 0; i < ends.size(); ++i) {
      if (!accepted[i]) continue;
      auto &h = ends[i];
      h.score = score(h, true);
      for (size_t s = 0; s < weights_.size(); ++s)
        h.score += weights_[s] * final_scores[i * weights_.size() + s];
      next.push_back(std::move(h));
    }
    if (next.empty()) return {};
    const auto keep = std::min<size_t>(width_, next.size());
    std::partial_sort(next.begin(), next.begin() + keep, next.end(),
                      [](const Hypothesis &a, const Hypothesis &b) {
                        if (a.score != b.score) return a.score > b.score;
                        return a.node < b.node;
                      });
    next.resize(keep);
    if (fusion_.score_beam > 0) {
      while (next.back().score < next.front().score - fusion_.score_beam)
        next.pop_back();
    }
    for (const auto &h : beam) trie.At(h.node)->pinned = false;
    for (const auto &h : next) trie.At(h.node)->pinned = true;
    for (auto node : trie.NewNodes()) trie.ReleaseIfUnused(node);
    for (const auto &h : beam) trie.ReleaseIfUnused(h.node);
    beam = std::move(next);
    if (std::all_of(beam.begin(), beam.end(),
                    [](const Hypothesis &h) { return h.finished; }))
      break;
  }
  std::vector<int32_t> tokens;
  trie.TokensOf(beam.front().node, &tokens);
  return tokens;
}

}  // namespace sherpa_onnx
