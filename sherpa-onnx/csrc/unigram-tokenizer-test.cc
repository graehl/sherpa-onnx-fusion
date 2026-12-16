// sherpa-onnx/csrc/unigram-tokenizer-test.cc
//
// Copyright (c)  2026  Language Weaver

#include "sherpa-onnx/csrc/unigram-tokenizer.h"

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"

namespace sherpa_onnx {

namespace {

std::string WriteTempTokenizerJson(const std::string &content) {
  std::string path = "/tmp/sherpa_onnx_unigram_tokenizer_test.json";
  std::ofstream ofs(path, std::ios::binary);
  ofs << content;
  return path;
}

}  // namespace

TEST(UnigramTokenizerTest, EncodeDecodeAndWordIds) {
  const std::string json_str = R"json({
    "added_tokens": [
      {"id": 0, "content": "<s>", "special": true},
      {"id": 1, "content": "<pad>", "special": true},
      {"id": 2, "content": "</s>", "special": true},
      {"id": 3, "content": "<unk>", "special": true}
    ],
    "model": {
      "type": "Unigram",
      "unk_id": 3,
      "vocab": [
        ["<s>", 0.0],
        ["<pad>", 0.0],
        ["</s>", 0.0],
        ["<unk>", 0.0],
        ["▁hello", -1.0],
        ["▁wor", -2.0],
        ["ld", -2.0],
        ["▁", -5.0],
        ["h", -6.0]
      ]
    }
  })json";

  const std::string path = WriteTempTokenizerJson(json_str);
  UnigramTokenizer tok(path);
  EXPECT_EQ(tok.BosId(), 0);
  EXPECT_EQ(tok.PadId(), 1);
  EXPECT_EQ(tok.EosId(), 2);
  EXPECT_EQ(tok.UnkId(), 3);
  EXPECT_EQ(tok.VocabSize(), 9);

  auto ids = tok.Encode("hello world", /*add_bos=*/false, /*add_eos=*/true);
  EXPECT_EQ(ids, (std::vector<int64_t>{4, 5, 6, 2}));
  EXPECT_EQ(tok.Decode(ids), "hello world");

  auto enc = tok.EncodeWords({"hello", "world"}, /*add_special_tokens=*/true,
                             /*max_length=*/10);
  EXPECT_EQ(enc.input_ids, (std::vector<int64_t>{0, 4, 5, 6, 2}));
  EXPECT_EQ(enc.word_ids, (std::vector<int32_t>{-1, 0, 1, 1, -1}));

  // Truncation keeps BOS and EOS within max_length=4.
  auto trunc = tok.EncodeWords({"hello", "world"}, /*add_special_tokens=*/true,
                               /*max_length=*/4);
  EXPECT_EQ(trunc.input_ids, (std::vector<int64_t>{0, 4, 5, 2}));
  EXPECT_EQ(trunc.word_ids, (std::vector<int32_t>{-1, 0, 1, -1}));

  std::remove(path.c_str());
}

}  // namespace sherpa_onnx
