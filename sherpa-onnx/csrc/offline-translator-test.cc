// sherpa-onnx/csrc/offline-translator-test.cc
//
// Copyright (c)  2026  Language Weaver

#include "sherpa-onnx/csrc/offline-translator.h"

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/madlad-tokenizer.h"
#include "sherpa-onnx/csrc/offline-translator-gemma-litertlm-impl.h"

namespace sherpa_onnx {

TEST(OfflineTranslatorPromptTest, LookupLanguageName) {
  EXPECT_EQ(LookupMtLanguageName("fr"), "French");
  EXPECT_EQ(LookupMtLanguageName("FR"), "French");
  EXPECT_EQ(LookupMtLanguageName("nb"), "Norwegian Bokmal");
  EXPECT_EQ(LookupMtLanguageName("prs"), "Dari");
  EXPECT_EQ(LookupMtLanguageName("xx_unknown"), "xx_unknown");
}

TEST(OfflineTranslatorPromptTest, DefaultAndCustomPrompt) {
  std::string p = FormatGemmaMtPrompt("Hello world.", "en", "fr");
  EXPECT_EQ(p,
            "You are a professional English (en) to French (fr) translator. "
            "Produce only the French translation, without any additional "
            "explanations or commentary.\n\nHello world.");

  std::string p_no_src = FormatGemmaMtPrompt("Hello world.", "", "ja");
  EXPECT_EQ(p_no_src,
            "You are a professional translator into Japanese (ja). "
            "Produce only the Japanese translation, without any additional "
            "explanations or commentary.\n\nHello world.");

  std::string p_custom = FormatGemmaMtPrompt(
      "Hi", "en", "de",
      "Translate {src_name}->{tgt_name} ({src_lang}/{tgt_lang}): {text}");
  EXPECT_EQ(p_custom, "Translate English->German (en/de): Hi");
}

TEST(OfflineTranslatorGemmaResponseTest, ExtractTextVariants) {
  EXPECT_EQ(
      ExtractLiteRtLmResponseText(
          R"({"role":"assistant","content":[{"type":"text","text":"  Bonjour le monde.\n"}]})"),
      "Bonjour le monde.");
  EXPECT_EQ(
      ExtractLiteRtLmResponseText(
          R"({"role":"assistant","content":[{"type":"text","text":"Hello "},{"type":"text","text":"world"}]})"),
      "Hello world");
  EXPECT_EQ(ExtractLiteRtLmResponseText(
                R"({"role":"assistant","content":"  Hallo  "})"),
            "Hallo");
  EXPECT_EQ(ExtractLiteRtLmResponseText(""), "");
}

TEST(MadladTokenizerTest, SyntheticUnigramRoundTrip) {
  const std::string path = "/tmp/sherpa_onnx_madlad_tok_test.json";
  {
    std::ofstream ofs(path);
    ofs << R"({
      "added_tokens": [
        {"id": 0, "content": "<unk>", "special": true},
        {"id": 1, "content": "<s>", "special": true},
        {"id": 2, "content": "</s>", "special": true}
      ],
      "model": {
        "type": "Unigram",
        "unk_id": 2,
        "byte_fallback": false,
        "vocab": [
          ["<unk>", 0.0],
          ["<s>", 0.0],
          ["</s>", 0.0],
          ["▁", -3.0],
          ["<2fr>", 0.0],
          ["▁Hello", -1.0],
          [",", -2.0],
          ["▁world", -1.0],
          ["!", -2.0]
        ]
      }
    })";
  }

  MadladTokenizer tok(path);
  EXPECT_EQ(tok.BosId(), 0);
  EXPECT_EQ(tok.PadId(), 1);
  EXPECT_EQ(tok.EosId(), 2);
  EXPECT_EQ(tok.UnkId(), 0);

  auto ids = tok.Encode("<2fr> Hello, world!", /*add_eos=*/true);
  std::vector<int64_t> expected = {3, 4, 5, 6, 7, 8, 2};
  EXPECT_EQ(ids, expected);
  EXPECT_EQ(tok.Decode(ids), "<2fr> Hello, world!");

  std::remove(path.c_str());
}

TEST(OfflineMadladModelConfigTest, DraftDefaultsAndString) {
  OfflineMadladModelConfig cfg;
  EXPECT_TRUE(cfg.use_draft);
  EXPECT_TRUE(cfg.second_token_cross.empty());
  EXPECT_NE(cfg.ToString().find("use_draft=True"), std::string::npos);
  cfg.use_draft = false;
  EXPECT_NE(cfg.ToString().find("use_draft=False"), std::string::npos);
}

}  // namespace sherpa_onnx
