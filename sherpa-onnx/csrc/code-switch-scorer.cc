// sherpa-onnx/csrc/code-switch-scorer.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/code-switch-scorer.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

namespace {

constexpr float kNegInf = -std::numeric_limits<float>::infinity();

std::atomic<int32_t> g_live_states(0);

size_t RoundUp8(size_t n) { return (n + 7) & ~static_cast<size_t>(7); }

void MoveScorerState(const ScorerInfo &info, std::byte *src, std::byte *dst) {
  if (info.state_bytes == 0) return;
  if (info.copy_state != nullptr) {
    info.copy_state(src, dst);
    if (info.destroy_state != nullptr) info.destroy_state(src);
  } else {
    std::memcpy(dst, src, info.state_bytes);
  }
}

void DestroyScorerState(const ScorerInfo &info, std::byte *buf) {
  if (info.destroy_state != nullptr) info.destroy_state(buf);
}

struct StateLayout {
  ScorerInfo prim_info;
  ScorerInfo sec_info;
  size_t prim_offset = 0;
  size_t sec_offset = 0;
  size_t total_bytes = 0;
};

struct State {
  const StateLayout *layout = nullptr;
  int32_t references = 1;
  float v_prim = 0.0f;
  float v_sec = kNegInf;
  bool has_sec = false;

  std::byte *PrimBytes() {
    return reinterpret_cast<std::byte *>(this) + layout->prim_offset;
  }
  const std::byte *PrimBytes() const {
    return reinterpret_cast<const std::byte *>(this) + layout->prim_offset;
  }
  std::byte *SecBytes() {
    return reinterpret_cast<std::byte *>(this) + layout->sec_offset;
  }
  const std::byte *SecBytes() const {
    return reinterpret_cast<const std::byte *>(this) + layout->sec_offset;
  }
};

State *AllocState(const StateLayout *layout) {
  auto *raw = new uint64_t[layout->total_bytes / 8];
  auto *s = new (raw) State();
  s->layout = layout;
  ++g_live_states;
  return s;
}

void ReleaseState(State *s) {
  if (s == nullptr || --s->references != 0) return;
  DestroyScorerState(s->layout->prim_info, s->PrimBytes());
  if (s->has_sec) {
    DestroyScorerState(s->layout->sec_info, s->SecBytes());
  }
  auto *raw = reinterpret_cast<uint64_t *>(s);
  s->~State();
  delete[] raw;
  --g_live_states;
}

State *ReadState(const std::byte *buf) {
  State *s = nullptr;
  std::memcpy(&s, buf, sizeof(s));
  return s;
}

void WriteState(State *s, std::byte *buf) { std::memcpy(buf, &s, sizeof(s)); }

void CopyState(const std::byte *from, std::byte *to) {
  State *s = ReadState(from);
  if (s != nullptr) ++s->references;
  WriteState(s, to);
}

void DestroyState(std::byte *buf) { ReleaseState(ReadState(buf)); }

struct CodeSwitchUtterance : public ScorerUtterance {
  CodeSwitchUtterance(Scorer *secondary,
                      std::unique_ptr<ScorerUtterance> prim_u,
                      std::unique_ptr<ScorerUtterance> sec_u)
      : sec_info(secondary->Info()),
        prim_utt(std::move(prim_u)),
        sec_utt(std::move(sec_u)),
        sec_root(RoundUp8(sec_info.state_bytes) / 8 + 1) {
    secondary->Start(sec_utt.get(), SecRootBytes());
  }

  ~CodeSwitchUtterance() override {
    DestroyScorerState(sec_info, SecRootBytes());
  }

  std::byte *SecRootBytes() {
    return reinterpret_cast<std::byte *>(sec_root.data());
  }
  const std::byte *SecRootBytes() const {
    return reinterpret_cast<const std::byte *>(sec_root.data());
  }

  ScorerInfo sec_info;
  std::unique_ptr<ScorerUtterance> prim_utt;
  std::unique_ptr<ScorerUtterance> sec_utt;
  std::vector<uint64_t> sec_root;
};

class CodeSwitchScorer : public Scorer {
 public:
  CodeSwitchScorer(std::unique_ptr<Scorer> primary,
                   std::unique_ptr<Scorer> secondary,
                   CodeSwitchScorerOptions options)
      : primary_(std::move(primary)),
        secondary_(std::move(secondary)),
        opt_(std::move(options)) {
    if (primary_ == nullptr || secondary_ == nullptr) {
      throw std::runtime_error(
          "code-switch scorer: primary and secondary scorers must be non-null");
    }
    if (primary_->Info().unit != secondary_->Info().unit) {
      throw std::runtime_error(
          "code-switch scorer: primary and secondary scorers must use the same "
          "unit (both char or both token)");
    }
    if (!std::isfinite(opt_.secondary_scale) || opt_.secondary_scale <= 0.0f) {
      throw std::runtime_error(
          "code-switch scorer: secondary-scale must be finite and positive");
    }
    if (!std::isfinite(opt_.secondary_offset)) {
      throw std::runtime_error(
          "code-switch scorer: secondary-offset must be finite");
    }
    if (!std::isfinite(opt_.enter_cost) || opt_.enter_cost < 0.0f) {
      throw std::runtime_error(
          "code-switch scorer: enter-cost must be finite and >= 0");
    }
    if (!std::isfinite(opt_.exit_cost) || opt_.exit_cost < 0.0f) {
      throw std::runtime_error(
          "code-switch scorer: exit-cost must be finite and >= 0");
    }
    if (!std::isfinite(opt_.prune_margin)) {
      throw std::runtime_error(
          "code-switch scorer: prune-margin must be finite");
    }

    layout_.prim_info = primary_->Info();
    layout_.sec_info = secondary_->Info();
    layout_.prim_offset = RoundUp8(sizeof(State));
    layout_.sec_offset =
        layout_.prim_offset + RoundUp8(layout_.prim_info.state_bytes);
    layout_.total_bytes =
        layout_.sec_offset + RoundUp8(layout_.sec_info.state_bytes);

    info_.unit = layout_.prim_info.unit;
    info_.state_bytes = sizeof(State *);
    info_.copy_state = &CopyState;
    info_.destroy_state = &DestroyState;
    info_.recombines = false;
  }

  ~CodeSwitchScorer() override {
    if (opt_.stats_name.empty()) return;
    const size_t total = total_advances_.load();
    const size_t sec_cont = sec_cont_advances_.load();
    const size_t sec_live = sec_live_children_.load();
    const size_t sec_win = sec_winner_children_.load();
    const double denom = total > 0 ? static_cast<double>(total) : 1.0;
    SHERPA_ONNX_LOGE(
        "%s: %zu extensions; secondary cont %.1f%% (%zu), live %.1f%% (%zu), "
        "winning %.1f%% (%zu)",
        opt_.stats_name.c_str(), total, 100.0 * sec_cont / denom, sec_cont,
        100.0 * sec_live / denom, sec_live, 100.0 * sec_win / denom, sec_win);
  }

  const ScorerInfo &Info() const override { return info_; }

  void Prepare(Span<const UnitId> units) override {
    primary_->Prepare(units);
    secondary_->Prepare(units);
  }

  std::unique_ptr<ScorerUtterance> NewUtterance() override {
    return std::make_unique<CodeSwitchUtterance>(
        secondary_.get(), primary_->NewUtterance(), secondary_->NewUtterance());
  }

  void Start(ScorerUtterance *utterance, std::byte *state_buf) override {
    auto *utt = static_cast<CodeSwitchUtterance *>(utterance);
    State *s = AllocState(&layout_);
    primary_->Start(utt->prim_utt.get(), s->PrimBytes());
    s->v_prim = 0.0f;
    s->v_sec = kNegInf;
    s->has_sec = false;
    WriteState(s, state_buf);
  }

  void Advance(Span<const ScorerExtension> extensions,
               ScorerAdvanceResult *results) override {
    const size_t n = extensions.size;
    if (n == 0) return;

    const size_t prim_words = RoundUp8(layout_.prim_info.state_bytes) / 8;
    const size_t sec_words = RoundUp8(layout_.sec_info.state_bytes) / 8;

    std::vector<uint64_t> prim_scratch(n * std::max<size_t>(1, prim_words));
    auto prim_buf = [&](size_t i) -> std::byte * {
      return reinterpret_cast<std::byte *>(prim_scratch.data() +
                                           i * std::max<size_t>(1, prim_words));
    };

    std::vector<ScorerExtension> prim_exts(n);
    for (size_t i = 0; i != n; ++i) {
      auto *utt =
          static_cast<CodeSwitchUtterance *>(extensions[i].parent.utterance);
      const State *parent = ReadState(extensions[i].parent.bytes);
      prim_exts[i] = {{utt->prim_utt.get(), parent->PrimBytes()},
                      extensions[i].unit,
                      prim_buf(i)};
    }
    std::vector<ScorerAdvanceResult> prim_res(n);
    primary_->Advance({prim_exts.data(), n}, prim_res.data());

    // Batch all secondary extensions (BOS entries and live continuations) into
    // a single secondary_->Advance call.
    std::vector<int32_t> bos_idx(n, -1);
    std::vector<int32_t> cont_idx(n, -1);
    size_t sec_count = 0;
    for (size_t i = 0; i != n; ++i) {
      if (prim_res[i].rejected) continue;
      const State *parent = ReadState(extensions[i].parent.bytes);
      if (opt_.reset_secondary_on_enter) {
        bos_idx[i] = static_cast<int32_t>(sec_count++);
        if (parent->has_sec) {
          cont_idx[i] = static_cast<int32_t>(sec_count++);
        }
      } else {
        if (parent->has_sec) {
          cont_idx[i] = static_cast<int32_t>(sec_count++);
        } else {
          bos_idx[i] = static_cast<int32_t>(sec_count++);
        }
      }
    }

    const size_t sec_stride = std::max<size_t>(1, sec_words);
    std::vector<uint64_t> sec_scratch(sec_count * sec_stride);
    auto sec_buf = [&](size_t j) -> std::byte * {
      return reinterpret_cast<std::byte *>(sec_scratch.data() + j * sec_stride);
    };
    std::vector<ScorerExtension> sec_exts(sec_count);
    size_t cont_batch = 0;
    for (size_t i = 0; i != n; ++i) {
      auto *utt =
          static_cast<CodeSwitchUtterance *>(extensions[i].parent.utterance);
      const State *parent = ReadState(extensions[i].parent.bytes);
      if (bos_idx[i] >= 0) {
        size_t j = static_cast<size_t>(bos_idx[i]);
        sec_exts[j] = {{utt->sec_utt.get(), utt->SecRootBytes()},
                       extensions[i].unit,
                       sec_buf(j)};
      }
      if (cont_idx[i] >= 0) {
        size_t j = static_cast<size_t>(cont_idx[i]);
        sec_exts[j] = {{utt->sec_utt.get(), parent->SecBytes()},
                       extensions[i].unit,
                       sec_buf(j)};
        ++cont_batch;
      }
    }
    std::vector<ScorerAdvanceResult> sec_res(sec_count);
    if (sec_count > 0) {
      secondary_->Advance({sec_exts.data(), sec_count}, sec_res.data());
    }

    size_t live_batch = 0;
    size_t win_batch = 0;
    for (size_t i = 0; i != n; ++i) {
      if (prim_res[i].rejected) {
        results[i] = {0.0f, true};
        continue;
      }
      const State *parent = ReadState(extensions[i].parent.bytes);
      const float prev_best = parent->has_sec
                                  ? std::max(parent->v_prim, parent->v_sec)
                                  : parent->v_prim;

      const float from_prim = parent->v_prim;
      const float from_sec =
          parent->has_sec ? (parent->v_sec - opt_.exit_cost) : kNegInf;
      const float v_prim_child =
          std::max(from_prim, from_sec) + prim_res[i].log_score;

      float enter_score = kNegInf;
      float stay_score = kNegInf;
      const bool has_bos = bos_idx[i] >= 0 && !sec_res[bos_idx[i]].rejected;
      const bool has_cont = cont_idx[i] >= 0 && !sec_res[cont_idx[i]].rejected;

      if (opt_.reset_secondary_on_enter) {
        if (has_bos) {
          enter_score = parent->v_prim - opt_.enter_cost +
                        opt_.secondary_scale * sec_res[bos_idx[i]].log_score +
                        opt_.secondary_offset;
        }
        if (has_cont) {
          stay_score = parent->v_sec +
                       opt_.secondary_scale * sec_res[cont_idx[i]].log_score +
                       opt_.secondary_offset;
        }
      } else {
        if (has_cont) {
          const float base =
              std::max(parent->v_sec, parent->v_prim - opt_.enter_cost);
          stay_score = base +
                       opt_.secondary_scale * sec_res[cont_idx[i]].log_score +
                       opt_.secondary_offset;
        } else if (has_bos) {
          enter_score = parent->v_prim - opt_.enter_cost +
                        opt_.secondary_scale * sec_res[bos_idx[i]].log_score +
                        opt_.secondary_offset;
        }
      }

      int32_t chosen_sec_slot = -1;
      float v_sec_child = kNegInf;
      if (has_cont && (!has_bos || stay_score >= enter_score)) {
        chosen_sec_slot = cont_idx[i];
        v_sec_child = stay_score;
        if (has_bos) DestroyScorerState(layout_.sec_info, sec_buf(bos_idx[i]));
      } else if (has_bos) {
        chosen_sec_slot = bos_idx[i];
        v_sec_child = enter_score;
        if (has_cont) {
          DestroyScorerState(layout_.sec_info, sec_buf(cont_idx[i]));
        }
      }

      bool keep_sec = chosen_sec_slot >= 0;
      if (keep_sec && opt_.prune_margin >= 0.0f &&
          v_sec_child < v_prim_child - opt_.enter_cost - opt_.prune_margin) {
        DestroyScorerState(layout_.sec_info, sec_buf(chosen_sec_slot));
        keep_sec = false;
        v_sec_child = kNegInf;
      }

      State *child = AllocState(&layout_);
      MoveScorerState(layout_.prim_info, prim_buf(i), child->PrimBytes());
      child->v_prim = v_prim_child;
      child->v_sec = v_sec_child;
      child->has_sec = keep_sec;
      if (keep_sec) {
        MoveScorerState(layout_.sec_info, sec_buf(chosen_sec_slot),
                        child->SecBytes());
        ++live_batch;
        if (v_sec_child > v_prim_child) ++win_batch;
      }

      const float next_best =
          keep_sec ? std::max(v_prim_child, v_sec_child) : v_prim_child;
      results[i].log_score = next_best - prev_best;
      results[i].rejected = false;
      WriteState(child, extensions[i].child);
    }

    total_advances_ += n;
    sec_cont_advances_ += cont_batch;
    sec_live_children_ += live_batch;
    sec_winner_children_ += win_batch;
  }

  void Finish(Span<const ScorerStateRef> states,
              ScorerFinalScore *results) override {
    const size_t n = states.size;
    if (n == 0) return;

    std::vector<ScorerStateRef> prim_refs(n);
    std::vector<ScorerStateRef> sec_refs;
    std::vector<int32_t> sec_map(n, -1);
    for (size_t i = 0; i != n; ++i) {
      auto *utt = static_cast<CodeSwitchUtterance *>(states[i].utterance);
      const State *s = ReadState(states[i].bytes);
      prim_refs[i] = {utt->prim_utt.get(), s->PrimBytes()};
      if (opt_.score_secondary_end && s->has_sec) {
        sec_map[i] = static_cast<int32_t>(sec_refs.size());
        sec_refs.push_back({utt->sec_utt.get(), s->SecBytes()});
      }
    }

    std::vector<ScorerFinalScore> prim_fin(n);
    primary_->Finish({prim_refs.data(), n}, prim_fin.data());

    std::vector<ScorerFinalScore> sec_fin(sec_refs.size());
    if (!sec_refs.empty()) {
      secondary_->Finish({sec_refs.data(), sec_refs.size()}, sec_fin.data());
    }

    for (size_t i = 0; i != n; ++i) {
      const State *s = ReadState(states[i].bytes);
      const float prev_best =
          s->has_sec ? std::max(s->v_prim, s->v_sec) : s->v_prim;

      float end_prim = kNegInf;
      if (prim_fin[i].accepted) {
        const float pre_end_prim = std::max(
            s->v_prim, s->has_sec ? (s->v_sec - opt_.exit_cost) : kNegInf);
        end_prim = pre_end_prim + prim_fin[i].log_score;
      }

      float end_sec = kNegInf;
      if (s->has_sec) {
        if (opt_.score_secondary_end) {
          const auto &sf = sec_fin[sec_map[i]];
          if (sf.accepted) {
            end_sec = s->v_sec + opt_.secondary_scale * sf.log_score;
          }
        } else {
          end_sec = s->v_sec;
        }
      }

      const float end_best = std::max(end_prim, end_sec);
      if (!std::isfinite(end_best)) {
        results[i] = {0.0f, false};
      } else {
        results[i] = {end_best - prev_best, true};
      }
    }
  }

 private:
  std::unique_ptr<Scorer> primary_;
  std::unique_ptr<Scorer> secondary_;
  CodeSwitchScorerOptions opt_;
  StateLayout layout_;
  ScorerInfo info_;
  mutable std::atomic<size_t> total_advances_{0};
  mutable std::atomic<size_t> sec_cont_advances_{0};
  mutable std::atomic<size_t> sec_live_children_{0};
  mutable std::atomic<size_t> sec_winner_children_{0};
};

ScorerOptions ParseSubScorer(const std::string &who,
                             const CommonScorerOptions &defaults,
                             const nlohmann::json &obj,
                             bool allow_default_model) {
  if (!obj.is_object()) {
    throw std::runtime_error(who + "must be a JSON object");
  }
  ScorerOptions opts;
  opts.common = defaults;
  if (!allow_default_model) {
    opts.common.model.clear();
  }
  for (const auto &kv : obj.items()) {
    const std::string &key = kv.key();
    const auto &val = kv.value();
    if (key == "type" && val.is_string()) {
      opts.type = val.get<std::string>();
    } else if (key == "model" && val.is_string()) {
      opts.common.model = val.get<std::string>();
    } else if (key == "unit" && val.is_string()) {
      opts.common.unit = val.get<std::string>();
    } else if (key == "space" && val.is_string()) {
      opts.common.space = val.get<std::string>();
    } else if (key == "num-threads" && val.is_number_integer()) {
      opts.common.num_threads = val.get<int32_t>();
    } else if (key == "provider" && val.is_string()) {
      opts.common.provider.provider = val.get<std::string>();
    } else if (key == "stats" && val.is_boolean()) {
      opts.common.stats = val.get<bool>();
    } else if (key == "extra") {
      if (val.is_string()) {
        opts.extra = val.get<std::string>();
      } else if (val.is_object()) {
        opts.extra = val.dump();
      } else {
        throw std::runtime_error(who + "extra must be a JSON object or string");
      }
    } else {
      throw std::runtime_error(who + "unknown or invalid option '" + key + "'");
    }
  }
  if (opts.type.empty()) {
    throw std::runtime_error(who + "needs \"type\"");
  }
  if (!opts.Validate()) {
    throw std::runtime_error(who + "invalid scorer options");
  }
  return opts;
}

class CodeSwitchScorerFactory : public ScorerFactory {
 public:
  std::unique_ptr<Scorer> Create(const CommonScorerOptions &common,
                                 const std::string &extra_text) const override {
    const std::string who = "code-switch scorer: ";
    nlohmann::json obj;
    try {
      obj = nlohmann::json::parse(extra_text);
    } catch (const std::exception &e) {
      throw std::runtime_error(who + "bad extra: " + e.what());
    }
    if (!obj.is_object()) {
      throw std::runtime_error(who + "extra must be a JSON object");
    }

    CodeSwitchScorerOptions opt;
    const nlohmann::json *prim_json = nullptr;
    const nlohmann::json *sec_json = nullptr;
    for (const auto &kv : obj.items()) {
      const std::string &key = kv.key();
      const auto &val = kv.value();
      if (key == "primary") {
        prim_json = &val;
      } else if (key == "secondary") {
        sec_json = &val;
      } else if (key == "secondary-scale" && val.is_number()) {
        opt.secondary_scale = val.get<float>();
      } else if (key == "secondary-offset" && val.is_number()) {
        opt.secondary_offset = val.get<float>();
      } else if (key == "enter-cost" && val.is_number()) {
        opt.enter_cost = val.get<float>();
      } else if (key == "exit-cost" && val.is_number()) {
        opt.exit_cost = val.get<float>();
      } else if (key == "reset-secondary-on-enter" && val.is_boolean()) {
        opt.reset_secondary_on_enter = val.get<bool>();
      } else if (key == "prune-margin" && val.is_number()) {
        opt.prune_margin = val.get<float>();
      } else if (key == "score-secondary-end" && val.is_boolean()) {
        opt.score_secondary_end = val.get<bool>();
      } else {
        throw std::runtime_error(who + "unknown or invalid option '" + key +
                                 "'");
      }
    }

    if (prim_json == nullptr || sec_json == nullptr) {
      throw std::runtime_error(
          who + "extra needs both \"primary\" and \"secondary\" objects");
    }

    ScorerOptions prim_opts =
        ParseSubScorer(who + "primary: ", common, *prim_json,
                       /*allow_default_model=*/true);
    ScorerOptions sec_opts =
        ParseSubScorer(who + "secondary: ", common, *sec_json,
                       /*allow_default_model=*/false);
    if (common.stats) {
      opt.stats_name = "code-switch scorer " + prim_opts.common.model + " + " +
                       sec_opts.common.model;
    }
    return MakeCodeSwitchScorer(CreateScorer(prim_opts), CreateScorer(sec_opts),
                                std::move(opt));
  }
};

}  // namespace

std::unique_ptr<Scorer> MakeCodeSwitchScorer(std::unique_ptr<Scorer> primary,
                                             std::unique_ptr<Scorer> secondary,
                                             CodeSwitchScorerOptions options) {
  return std::make_unique<CodeSwitchScorer>(
      std::move(primary), std::move(secondary), std::move(options));
}

std::unique_ptr<ScorerFactory> MakeCodeSwitchScorerFactory() {
  return std::make_unique<CodeSwitchScorerFactory>();
}

int32_t CodeSwitchScorerLiveStates() { return g_live_states; }

}  // namespace sherpa_onnx
