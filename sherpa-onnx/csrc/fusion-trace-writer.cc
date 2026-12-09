// sherpa-onnx/csrc/fusion-trace-writer.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/fusion-trace-writer.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

namespace {

using nlohmann::json;

std::string SiblingMetaPath(const std::string &nbest_path) {
  const std::string suffix = ".nbest.jsonl";
  if (nbest_path.size() > suffix.size() &&
      nbest_path.compare(nbest_path.size() - suffix.size(), suffix.size(),
                         suffix) == 0) {
    return nbest_path.substr(0, nbest_path.size() - suffix.size()) +
           ".meta.json";
  }
  size_t dot = nbest_path.find_last_of('.');
  size_t slash = nbest_path.find_last_of("/\\");
  if (dot != std::string::npos &&
      (slash == std::string::npos || dot > slash)) {
    return nbest_path.substr(0, dot) + ".meta.json";
  }
  return nbest_path + ".meta.json";
}

std::string BasenameStem(const std::string &path) {
  size_t slash = path.find_last_of("/\\");
  std::string name =
      (slash == std::string::npos) ? path : path.substr(slash + 1);
  const std::string suffix = ".nbest.jsonl";
  if (name.size() > suffix.size() &&
      name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
    return name.substr(0, name.size() - suffix.size());
  }
  size_t dot = name.find_last_of('.');
  return dot == std::string::npos ? name : name.substr(0, dot);
}

// Replaces SentencePiece word-boundary markers (U+2581) with ASCII spaces.
void ReplaceWordStart(std::string *text) {
  const std::string sp = "\xe2\x96\x81";
  size_t pos = 0;
  while ((pos = text->find(sp, pos)) != std::string::npos) {
    text->replace(pos, sp.size(), " ");
    pos += 1;
  }
}

}  // namespace

FusionTraceWriter::FusionTraceWriter(const FusionConfig &config,
                                     int32_t max_active,
                                     const SymbolTable &symbol_table)
    : nbest_path_(config.trace_nbest_out),
      meta_path_(SiblingMetaPath(config.trace_nbest_out)),
      config_(config),
      max_active_(max_active),
      nbest_(std::max<int32_t>(1, config.trace_nbest)),
      symbol_table_(symbol_table),
      length_is_word_(config.length_bonus_unit == "word") {
  out_.open(nbest_path_);
  if (!out_) {
    throw std::runtime_error("Cannot open --trace-nbest-out: " + nbest_path_);
  }
  feature_names_.push_back("model");
  weights_.push_back(1.0);
  for (size_t i = 0; i != config_.scorers.size(); ++i) {
    std::string label = config_.scorers[i].type.empty()
                            ? ("scorer_" + std::to_string(i))
                            : (config_.scorers[i].type + "_" +
                               std::to_string(i));
    feature_names_.push_back(label);
    weights_.push_back(static_cast<double>(config_.scorers[i].weight));
  }
  feature_names_.push_back(length_is_word_ ? "len_words_decoder"
                                           : "len_tokens_decoder");
  weights_.push_back(static_cast<double>(config_.length_bonus));
}

FusionTraceWriter::~FusionTraceWriter() {
  try {
    std::lock_guard<std::mutex> lock(mutex_);
    if (out_.is_open()) {
      out_.flush();
      out_.close();
    }
    WriteMetaLocked();
  } catch (const std::exception &ex) {
    SHERPA_ONNX_LOGE("Failed to finalize fusion trace '%s': %s",
                     nbest_path_.c_str(), ex.what());
  }
}

std::string FusionTraceWriter::RenderText(
    const std::vector<int32_t> &tokens) const {
  std::string text;
  for (int32_t id : tokens) {
    if (!symbol_table_.Contains(id)) continue;
    text += symbol_table_[id];
  }
  ReplaceWordStart(&text);
  if (!text.empty() && text.front() == ' ') {
    text.erase(0, 1);
  }
  return text;
}

int32_t FusionTraceWriter::CountWords(
    const std::vector<int32_t> &tokens) const {
  const std::string sp = "\xe2\x96\x81";
  int32_t words = 0;
  bool word_open = false;
  for (int32_t id : tokens) {
    if (!symbol_table_.Contains(id)) continue;
    std::string sym = symbol_table_[id];
    bool starts_word = false;
    if (sym.size() >= sp.size() && sym.compare(0, sp.size(), sp) == 0) {
      starts_word = true;
      sym.erase(0, sp.size());
    } else if (!sym.empty() && sym.front() == ' ') {
      starts_word = true;
      sym.erase(0, 1);
    }
    if (starts_word && word_open) {
      ++words;
      word_open = false;
    }
    word_open = word_open || !sym.empty();
  }
  return words + (word_open ? 1 : 0);
}

void FusionTraceWriter::RecordTransducer(
    const std::string &utt_id, const TransducerPrefixSearch &search,
    const std::vector<TransducerPrefixHypothesis> &hyps) {
  std::lock_guard<std::mutex> lock(mutex_);
  const std::string id =
      utt_id.empty() ? ("utt_" + std::to_string(next_seq_++)) : utt_id;
  ++searches_;
  const auto &wh = search.WaitHistogram();
  wait_rounds_ += wh.rounds;
  peak_waiting_ = std::max(peak_waiting_, wh.peak_waiting);
  live_records_max_ =
      std::max<int64_t>(live_records_max_, search.NumLiveRecords());

  for (size_t rank = 0; rank != hyps.size(); ++rank) {
    const auto &hyp = hyps[rank];
    std::vector<double> feats;
    feats.reserve(feature_names_.size());
    feats.push_back(static_cast<double>(hyp.model_log_prob));
    for (float s : hyp.scorer_log_scores) {
      feats.push_back(static_cast<double>(s));
    }
    int32_t len_val = length_is_word_ ? CountWords(hyp.tokens)
                                      : static_cast<int32_t>(hyp.tokens.size());
    feats.push_back(static_cast<double>(len_val));

    json rec = {
        {"utt_id", id},
        {"rank", static_cast<int32_t>(rank)},
        {"score", hyp.score},
        {"features", feats},
        {"len_tokens", static_cast<int32_t>(hyp.tokens.size())},
        {"text", RenderText(hyp.tokens)},
    };
    if (config_.trace_survival) {
      rec["req_score_beam"] = hyp.required.gap;
      rec["req_max_active"] = hyp.required.rank;
      rec["req_wait_score_beam"] = hyp.required.wait_gap;
      rec["req_wait_max_active"] = hyp.required.wait_rank;
      rec["req_dom_score_beam"] = hyp.required_dominant.gap;
      rec["req_dom_max_active"] = hyp.required_dominant.rank;
    }
    out_ << rec.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace)
         << '\n';
  }
}

void FusionTraceWriter::WriteMetaLocked() {
  std::ofstream meta(meta_path_);
  if (!meta) {
    SHERPA_ONNX_LOGE("Failed to write trace metadata to '%s'",
                     meta_path_.c_str());
    return;
  }
  std::vector<std::string> pruning_names = {
      "max_active_paths",     "score_beam",
      "token_candidates",     "blank_skip_threshold",
      "prune_waiting",        "waiting_max_active",
      "waiting_score_beam",   "modified_beam_search_rules",
      "length_normalize",
  };
  std::vector<double> pruning_values = {
      static_cast<double>(max_active_),
      static_cast<double>(config_.score_beam),
      static_cast<double>(config_.token_candidates),
      static_cast<double>(config_.blank_skip_threshold),
      config_.prune_waiting ? 1.0 : 0.0,
      static_cast<double>(config_.waiting_max_active),
      static_cast<double>(config_.waiting_score_beam),
      config_.modified_beam_search_rules ? 1.0 : 0.0,
      config_.length_normalize ? 1.0 : 0.0,
  };
  json doc = {
      {"schema", "decode-trace-v1"},
      {"run_id", BasenameStem(nbest_path_)},
      {"split_id", "default"},
      {"domain_id", "default"},
      {"label_source", "human_gold"},
      {"beam",
       {
           {"active", max_active_},
           {"finished", nbest_},
           {"token_candidates", config_.token_candidates},
           {"score_beam", config_.score_beam},
           {"blank_skip_threshold", config_.blank_skip_threshold},
           {"prune_waiting", config_.prune_waiting},
           {"waiting_max_active", config_.waiting_max_active},
           {"waiting_score_beam", config_.waiting_score_beam},
           {"length_normalize", config_.length_normalize},
           {"trace_survival", config_.trace_survival},
       }},
      {"feature_names", feature_names_},
      {"weights", weights_},
      {"pruning_names", pruning_names},
      {"pruning_values", pruning_values},
      {"work",
       {
           {"searches", searches_},
           {"wait_rounds", wait_rounds_},
           {"peak_waiting", peak_waiting_},
           {"live_records_max", live_records_max_},
       }},
      {"is_oracle_run", false},
  };
  meta << doc.dump(2, ' ', false, nlohmann::json::error_handler_t::replace)
       << '\n';
}

}  // namespace sherpa_onnx
