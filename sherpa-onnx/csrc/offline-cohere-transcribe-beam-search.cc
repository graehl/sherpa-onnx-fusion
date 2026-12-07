// sherpa-onnx/csrc/offline-cohere-transcribe-beam-search.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/offline-cohere-transcribe-beam-search.h"

#include <algorithm>
#include <array>
#include <utility>

#include "sherpa-onnx/csrc/math.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/text-utils.h"
#include "utf8proc.h"  // NOLINT

namespace sherpa_onnx {
namespace {

bool IsSpecialPiece(const std::string &s) {
  if (s.empty()) return true;
  if (s.size() >= 4 && s[0] == '<' && s[1] == '|' && s[s.size() - 2] == '|' &&
      s.back() == '>') {
    return true;
  }
  return s == "<pad>" || s == "<unk>" || s == "<s>" || s == "</s>";
}

SearchToken DecodePiece(const std::string &bytes, bool lower,
                        std::string *suffix) {
  SearchToken text;
  size_t i = 0;
  // Handle SentencePiece word-start marker U+2581 (\xe2\x96\x81) or ASCII space
  if (bytes.size() >= 3 && static_cast<uint8_t>(bytes[0]) == 0xe2 &&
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
          std::all_of(p + 1, p + (bytes.size() - i),
                      [](uint8_t b) { return (b & 0xc0) == 0x80; })) {
        *suffix = bytes.substr(i);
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

using Cache = std::pair<Ort::Value, Ort::Value>;

struct Hypothesis {
  uint32_t node = ScoredPrefixTrie::kRoot;
  float acoustic = 0;
  float score = 0;
  std::string suffix;
  std::shared_ptr<Cache> cache;
  bool finished = false;
};

}  // namespace

OfflineCohereTranscribeBeamSearch::OfflineCohereTranscribeBeamSearch(
    OfflineCohereTranscribeModel *model, const SymbolTable &symbols,
    const FusionConfig &fusion, int32_t width)
    : model_(model),
      fusion_(fusion),
      width_(std::max<int32_t>(1, width)),
      pieces_(model->VocabSize()),
      vocabulary_(std::make_shared<SearchVocabulary>()),
      owned_(CreateScorers(fusion.scorers)) {
  const int32_t vocab_size = model->VocabSize();
  vocabulary_->tokens.resize(vocab_size);
  for (int32_t id = 0; id < vocab_size; ++id) {
    if (symbols.Contains(id)) pieces_[id] = symbols[id];
    if (IsSpecialPiece(pieces_[id])) {
      vocabulary_->tokens[id].emit = false;
      continue;
    }
    std::string suffix;
    vocabulary_->tokens[id] =
        DecodePiece(pieces_[id], fusion.scorer_text_case == "lower", &suffix);
    vocabulary_->tokens[id].emit = true;
  }
  for (auto &s : owned_) scorers_.push_back(s.get());
  for (const auto &s : fusion.scorers) weights_.push_back(s.weight);
  PrepareScorers(*vocabulary_, scorers_);
}

std::vector<OfflineCohereTranscribeDecoderResult>
OfflineCohereTranscribeBeamSearch::Decode(Ort::Value cross_k,
                                          Ort::Value cross_v,
                                          const std::vector<int64_t> &prompt,
                                          int32_t eos,
                                          int32_t num_feature_frames) {
  auto memory_info =
      Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

  // Initial prompt prefill
  std::array<int64_t, 2> token_shape{1, static_cast<int64_t>(prompt.size())};
  Ort::Value init_tokens = Ort::Value::CreateTensor(
      memory_info, const_cast<int64_t *>(prompt.data()), prompt.size(),
      token_shape.data(), token_shape.size());
  int64_t init_offset_v = 0;
  Ort::Value init_offset = Ort::Value::CreateTensor<int64_t>(
      memory_info, &init_offset_v, 1, nullptr, 0);
  auto init_kv = model_->GetInitialSelfKVCache();
  auto initial = model_->ForwardDecoder(
      std::move(init_tokens), std::move(init_kv.first),
      std::move(init_kv.second), View(&cross_k), View(&cross_v),
      std::move(init_offset));

  const int32_t vocab_size = model_->VocabSize();
  const int32_t max_seq_len = model_->GetMaxSeqLen();
  const int64_t prompt_len = static_cast<int64_t>(prompt.size());
  int32_t limit = std::max<int32_t>(
      32, static_cast<int32_t>(num_feature_frames / 100.0 * 12));
  limit = std::min<int32_t>(limit, max_seq_len - static_cast<int32_t>(prompt_len));

  ScoredPrefixTrie trie(vocabulary_, scorers_, weights_, 0, ' ');
  const auto unit = fusion_.length_bonus_unit == "word"
                        ? LengthBonusUnit::kWord
                        : LengthBonusUnit::kToken;
  auto score = [&](const Hypothesis &h, bool final) {
    const auto &node = *trie.At(h.node);
    return h.acoustic + node.scorer_total +
           fusion_.length_bonus * trie.LengthIn(node, unit, final);
  };

  const int32_t topk =
      fusion_.token_candidates > 0 ? fusion_.token_candidates : 8;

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
      Ort::Value logits{nullptr};
      std::shared_ptr<Cache> cache;
      if (step == 0) {
        logits = std::move(std::get<0>(initial));
        cache = std::make_shared<Cache>(std::move(std::get<1>(initial)),
                                        std::move(std::get<2>(initial)));
      } else {
        std::array<int64_t, 2> step_shape{1, 1};
        int64_t tok_v = trie.At(parent.node)->token;
        int64_t off_v = prompt_len + step - 1;
        auto token = Ort::Value::CreateTensor<int64_t>(
            memory_info, &tok_v, 1, step_shape.data(), 2);
        auto offset = Ort::Value::CreateTensor<int64_t>(memory_info, &off_v, 1,
                                                        nullptr, 0);
        auto out = model_->ForwardDecoder(
            std::move(token), View(&parent.cache->first),
            View(&parent.cache->second), View(&cross_k), View(&cross_v),
            std::move(offset));
        logits = std::move(std::get<0>(out));
        cache = std::make_shared<Cache>(std::move(std::get<1>(out)),
                                        std::move(std::get<2>(out)));
      }
      auto info = logits.GetTensorTypeAndShapeInfo();
      auto *p = logits.GetTensorMutableData<float>() + info.GetElementCount() -
                vocab_size;
      LogSoftmax(p, vocab_size);
      end.acoustic += p[eos];
      if (step < limit) {
        for (int32_t id : TopkIndex(p, vocab_size, topk)) {
          if (id == eos || !vocabulary_->tokens[id].emit) continue;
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
    if (next.empty()) break;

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

  std::vector<OfflineCohereTranscribeDecoderResult> ans(1);
  if (!beam.empty()) {
    trie.TokensOf(beam.front().node, &ans[0].tokens);
  }
  return ans;
}

}  // namespace sherpa_onnx
