// sherpa-onnx/csrc/fusion-trace-writer.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_FUSION_TRACE_WRITER_H_
#define SHERPA_ONNX_CSRC_FUSION_TRACE_WRITER_H_

#include <cstdint>
#include <fstream>
#include <mutex>  // NOLINT
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/fusion-config.h"
#include "sherpa-onnx/csrc/symbol-table.h"
#include "sherpa-onnx/csrc/transducer-prefix-search.h"

namespace sherpa_onnx {

// Writes decode-trace-v1 Tier-1 `.nbest.jsonl` rows and a sibling `.meta.json`
// header on destruction, exposing per-hypothesis scores, raw features, subword
// token counts, and (when trace_survival is enabled) TransducerSurvivalNeed
// requirements plus aggregate wait/work statistics.
//
// Thread-safe: RecordTransducer may be called from multiple search threads.
class FusionTraceWriter {
 public:
  FusionTraceWriter(const FusionConfig &config, int32_t max_active,
                    const SymbolTable &symbol_table);
  ~FusionTraceWriter();

  FusionTraceWriter(const FusionTraceWriter &) = delete;
  FusionTraceWriter &operator=(const FusionTraceWriter &) = delete;

  int32_t Nbest() const { return nbest_; }

  void RecordTransducer(
      const std::string &utt_id, const TransducerPrefixSearch &search,
      const std::vector<TransducerPrefixHypothesis> &hyps);

 private:
  std::string RenderText(const std::vector<int32_t> &tokens) const;
  int32_t CountWords(const std::vector<int32_t> &tokens) const;
  void WriteMetaLocked();

  std::string nbest_path_;
  std::string meta_path_;
  FusionConfig config_;
  int32_t max_active_ = 0;
  int32_t nbest_ = 1;
  SymbolTable symbol_table_;
  std::vector<std::string> feature_names_;
  std::vector<double> weights_;
  bool length_is_word_ = false;

  mutable std::mutex mutex_;
  std::ofstream out_;
  int64_t next_seq_ = 0;
  int64_t searches_ = 0;
  int64_t wait_rounds_ = 0;
  int64_t peak_waiting_ = 0;
  int64_t live_records_max_ = 0;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_FUSION_TRACE_WRITER_H_
