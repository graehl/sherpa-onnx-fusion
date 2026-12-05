// sherpa-onnx/csrc/fusion-trace-writer-test.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/fusion-trace-writer.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"

namespace sherpa_onnx {

TEST(FusionTraceWriter, WritesDecodeTraceV1WithSurvivalAndPruning) {
  SymbolTable sym("<blk> 0\n\xe2\x96\x81hello 1\n\xe2\x96\x81world 2\n",
                  /*is_file=*/false);

  FusionConfig config;
  config.score_beam = 10.0f;
  config.token_candidates = 6;
  config.blank_skip_threshold = 0.85f;
  config.length_bonus = 0.5f;
  config.length_bonus_unit = "word";
  config.trace_survival = true;
  config.trace_nbest = 4;
  const std::string base = "/tmp/sherpa_fusion_trace_writer_test";
  config.trace_nbest_out = base + ".nbest.jsonl";
  const std::string meta_path = base + ".meta.json";

  // Create a tiny TransducerPrefixSearch to supply a live WaitHistogram.
  auto vocab = std::make_shared<SearchVocabulary>();
  vocab->blank_id = 0;
  vocab->tokens.resize(3);
  vocab->tokens[1].emit = true;
  vocab->tokens[2].emit = true;
  TransducerPrefixSearchOptions opts;
  opts.max_active = 8;
  opts.trace_survival = true;
  TransducerPrefixSearch search(opts, vocab, {}, {});

  TransducerPrefixHypothesis h0;
  h0.tokens = {1, 2};
  h0.model_log_prob = -4.0f;
  h0.score = -3.0f;  // -4.0 + 0.5 * 2 words
  h0.required = {3.25f, 2, 1.5f, 4};
  h0.required_dominant = {2.0f, 1, 1.0f, 2};

  TransducerPrefixHypothesis h1;
  h1.tokens = {1};
  h1.model_log_prob = -5.5f;
  h1.score = -5.0f;  // -5.5 + 0.5 * 1 word
  h1.required = {6.0f, 5, 3.0f, 8};
  h1.required_dominant = {4.5f, 3, 2.0f, 4};

  {
    FusionTraceWriter writer(config, /*max_active=*/8, sym);
    writer.RecordTransducer("clip:001", search, {h0, h1});
  }

  std::ifstream in(config.trace_nbest_out);
  ASSERT_TRUE(in.good());
  std::string line0, line1;
  ASSERT_TRUE(std::getline(in, line0));
  ASSERT_TRUE(std::getline(in, line1));
  auto j0 = nlohmann::json::parse(line0);
  auto j1 = nlohmann::json::parse(line1);
  EXPECT_EQ(j0.at("utt_id"), "clip:001");
  EXPECT_EQ(j0.at("rank"), 0);
  EXPECT_EQ(j0.at("text"), "hello world");
  EXPECT_EQ(j0.at("len_tokens"), 2);
  EXPECT_NEAR(j0.at("score").get<double>(), -3.0, 1e-5);
  EXPECT_NEAR(j0.at("features").at(0).get<double>(), -4.0, 1e-5);
  EXPECT_NEAR(j0.at("features").at(1).get<double>(), 2.0, 1e-5);
  EXPECT_NEAR(j0.at("req_score_beam").get<double>(), 3.25, 1e-5);
  EXPECT_EQ(j0.at("req_max_active").get<int>(), 2);
  EXPECT_NEAR(j0.at("req_wait_score_beam").get<double>(), 1.5, 1e-5);
  EXPECT_EQ(j0.at("req_wait_max_active").get<int>(), 4);
  EXPECT_NEAR(j0.at("req_dom_score_beam").get<double>(), 2.0, 1e-5);
  EXPECT_EQ(j0.at("req_dom_max_active").get<int>(), 1);
  EXPECT_EQ(j1.at("rank"), 1);
  EXPECT_EQ(j1.at("text"), "hello");

  std::ifstream min(meta_path);
  ASSERT_TRUE(min.good());
  auto meta = nlohmann::json::parse(min);
  EXPECT_EQ(meta.at("schema"), "decode-trace-v1");
  EXPECT_EQ(meta.at("feature_names"),
            nlohmann::json::array({"model", "len_words_decoder"}));
  EXPECT_NEAR(meta.at("weights").at(1).get<double>(), 0.5, 1e-5);
  EXPECT_EQ(meta.at("pruning_names").at(0), "max_active_paths");
  EXPECT_NEAR(meta.at("pruning_values").at(0).get<double>(), 8.0, 1e-5);
  EXPECT_NEAR(meta.at("pruning_values").at(3).get<double>(), 0.85, 1e-5);
  EXPECT_EQ(meta.at("work").at("searches").get<int>(), 1);

  std::remove(config.trace_nbest_out.c_str());
  std::remove(meta_path.c_str());
}

}  // namespace sherpa_onnx
