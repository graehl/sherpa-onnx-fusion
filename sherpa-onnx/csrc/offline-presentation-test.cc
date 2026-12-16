// sherpa-onnx/csrc/offline-presentation-test.cc
//
// Copyright (c)  2026  Language Weaver

#include "sherpa-onnx/csrc/offline-presentation.h"

#include <cstdio>
#include <fstream>
#include <string>

#include "fst/vector-fst.h"
#include "gtest/gtest.h"

namespace sherpa_onnx {

namespace {

std::string WriteTempFile(const std::string &name, const std::string &content) {
  const std::string path = "/tmp/sherpa_onnx_present_test_" + name;
  std::ofstream ofs(path, std::ios::binary);
  ofs << content;
  return path;
}

}  // namespace

TEST(OfflinePresentationTest, ClassifyTranscriptStyle) {
  {
    auto s = ClassifyTranscriptStyle("VĂN HÓA VÀ BỘ LẠC");
    EXPECT_EQ(s.letter_case, TranscriptCase::kUpper);
    EXPECT_FALSE(s.marks);
    EXPECT_FALSE(s.digits);
    EXPECT_FALSE(s.Formatted());
  }
  {
    auto s = ClassifyTranscriptStyle("văn hóa và bộ lạc");
    EXPECT_EQ(s.letter_case, TranscriptCase::kLower);
    EXPECT_FALSE(s.marks);
    EXPECT_FALSE(s.Formatted());
  }
  {
    auto s = ClassifyTranscriptStyle("Văn hóa, và bộ lạc.");
    EXPECT_EQ(s.letter_case, TranscriptCase::kMixed);
    EXPECT_TRUE(s.marks);
    EXPECT_TRUE(s.Formatted());
  }
  {
    auto s = ClassifyTranscriptStyle("ນ້ຳຖ້ວມ 1963");
    EXPECT_EQ(s.letter_case, TranscriptCase::kCaseless);
    EXPECT_FALSE(s.marks);
    EXPECT_TRUE(s.digits);
    EXPECT_FALSE(s.Formatted());
  }
  {
    auto s = ClassifyTranscriptStyle("k'ap vin");
    EXPECT_EQ(s.letter_case, TranscriptCase::kLower);
    EXPECT_FALSE(s.marks);
  }
  {
    auto s = ClassifyTranscriptStyle("وكالة NASA الفضائية");
    EXPECT_EQ(s.letter_case, TranscriptCase::kCaseless);
    EXPECT_FALSE(s.Formatted());
  }
}

TEST(OfflinePresentationTest, RulesAndStyleGate) {
  const std::string cfg_json = R"json({
    "version": 1,
    "steps": [
      {
        "type": "rules",
        "rules": [
          {"op": "nfc"},
          {"op": "collapse_whitespace"},
          {"op": "capture_style"},
          {"op": "lowercase_if_all_caps"},
          {
            "op": "replace_table",
            "boundary": "space_end",
            "pairs": [
              ["oà", "òa"], ["oá", "óa"], ["oã", "õa"], ["oả", "ỏa"], ["oạ", "ọa"],
              ["oè", "òe"], ["oé", "óe"], ["oẽ", "õe"], ["oẻ", "ỏe"], ["oẹ", "ọe"]
            ]
          },
          {
            "op": "replace_table",
            "boundary": "space_end",
            "not_preceded_by": "q",
            "pairs": [
              ["uỳ", "ùy"], ["uý", "úy"], ["uỹ", "ũy"], ["uỷ", "ủy"], ["uỵ", "ụy"]
            ]
          }
        ]
      },
      {"type": "style_gate"},
      {
        "type": "rules",
        "rules": [
          {"op": "capitalize_first"}
        ]
      }
    ]
  })json";

  const std::string path = WriteTempFile("vi.json", cfg_json);
  OfflinePresentation p{OfflinePresentationConfig(path)};

  // ALL-CAPS + new-style tone -> lowercased, old-style tone, capitalized first.
  EXPECT_EQ(p.Present("  HOÀ   KHOẺ   THUỶ  QUÝ  "), "Hòa khỏe thủy quý");
  // Already formatted (mixed case + punctuation) -> style gate preserves it
  // while still applying NFC/whitespace/spelling on space-delimited tokens.
  EXPECT_EQ(p.Present("Văn hoà và bộ lạc."), "Văn hòa và bộ lạc.");
  // ALL-CAPS with punctuation -> lowercased + spelling, stopped at style gate.
  EXPECT_EQ(p.Present("HOÀ QUÝ."), "hòa quý.");

  std::remove(path.c_str());
}

TEST(OfflinePresentationTest, LookaheadRepeatAndWordBoundaries) {
  const std::string cfg_json = R"json({
    "steps": [
      {
        "type": "rules",
        "rules": [
          {"op": "nfc"},
          {"op": "collapse_whitespace"},
          {"op": "replace_table", "pairs": [["ຫນ", "ໜ"], ["ຫມ", "ໝ"], ["ຫລ", "ຫຼ"]]},
          {"op": "replace", "from": "ຳ", "to": "ໍາ"},
          {"op": "replace", "from": "ໍາ", "to": "ຳ", "not_preceded_by": "່-໋"},
          {
            "op": "replace_table",
            "repeat": true,
            "pairs": [["່ໍ", "ໍ່"], ["້ໍ", "ໍ້"], ["໊ໍ", "ໍ໊"], ["໋ໍ", "ໍ໋"]]
          },
          {"op": "replace", "from": "ெள", "to": "ௌ", "not_followed_by": "\u0BBE-\u0BCD\u0BD7"},
          {"op": "replace", "from": "σ", "to": "ς", "boundary": "word_end"}
        ]
      }
    ]
  })json";

  const std::string path = WriteTempFile("multi.json", cfg_json);
  OfflinePresentation p{OfflinePresentationConfig(path)};

  // Lao: precomposed cluster + toned am + tone-after-niggahita.
  EXPECT_EQ(p.Present("ຫນັງສື ນ້ຳ ກໍາ"), "ໜັງສື ນໍ້າ ກຳ");
  // Tamil au sign vs ordinary lla with vowel sign.
  EXPECT_EQ(p.Present("கெளரவம் வெளி"), "கௌரவம் வெளி");
  // Greek final sigma at word_end (including before punctuation).
  EXPECT_EQ(p.Present("λόγοσ, κόσμοσ."), "λόγος, κόσμος.");

  std::remove(path.c_str());
}

TEST(OfflinePresentationTest, JunctionJoinerAndWordLexicon) {
  const std::string exc_path = WriteTempFile("si_exc.txt", "දුම්රිය\n");
  const std::string cfg_json = std::string(R"json({
    "steps": [
      {
        "type": "rules",
        "rules": [
          {
            "op": "junction_joiner",
            "script_range": [3456, 3583],
            "trigger": "්",
            "joiner": "\u200D",
            "following": "යර",
            "exclude_preceding": "ර",
            "exceptions_file": ")json") +
                               exc_path + R"json(",
            "prefix_min_tail": 3
          },
          {
            "op": "word_lexicon",
            "script_range": [3456, 3583],
            "ignore_chars": "\u200D",
            "prefix_replace_len": 3,
            "exact": {"අයිතිහාසික": "ඓතිහාසික", "අවුෂධ": "ඖෂධ"},
            "prefixes": {"අවුෂධ": "ඖ"}
          }
        ]
      }
    ]
  })json";

  const std::string path = WriteTempFile("si.json", cfg_json);
  OfflinePresentation p{OfflinePresentationConfig(path)};

  EXPECT_EQ(p.Present("ප්රශ්නය වෛද්යවරයා කාර්යය දුම්රිය දුම්රියේ"),
            "ප්‍රශ්නය වෛද්‍යවරයා කාර්යය "
            "දුම්රිය "
            "දුම්රියේ");
  EXPECT_EQ(p.Present("අයිතිහාසික අවුෂධ අවුෂධවල අයිති"), "ඓතිහාසික ඖෂධ ඖෂධවල අයිති");

  std::remove(exc_path.c_str());
  std::remove(path.c_str());
}

TEST(OfflinePresentationTest, CapitalizeSentences) {
  const std::string cfg_json = R"json({
    "steps": [
      {
        "type": "rules",
        "rules": [
          {"op": "capitalize_sentences"}
        ]
      }
    ]
  })json";

  const std::string path = WriteTempFile("capsent.json", cfg_json);
  OfflinePresentation p{OfflinePresentationConfig(path)};

  EXPECT_EQ(p.Present("hello world. how are you? fine! NASA stays upper."),
            "Hello world. How are you? Fine! NASA stays upper.");
  EXPECT_EQ(p.Present("¿cómo estás? bien."), "¿Cómo estás? Bien.");

  std::remove(path.c_str());
}

TEST(OfflinePresentationTest, TaggerUnitConfigValidation) {
  for (const char *u : {"whitespace", "char", "cjk_char", "subword"}) {
    const std::string cfg_json =
        std::string(R"json({"steps":[{"type":"tagger","unit":")json") + u +
        R"json(","join_with":"","fallback_capitalize_first":false}]})json";
    const std::string path =
        WriteTempFile(std::string("unit_") + u + ".json", cfg_json);
    OfflinePresentation p{OfflinePresentationConfig(path)};
    EXPECT_EQ(p.Present("今天天气很好"), "今天天气很好");
    std::remove(path.c_str());
  }

  const std::string bad_path = WriteTempFile(
      "unit_bad.json",
      R"json({"steps":[{"type":"tagger","unit":"bogus"}]})json");
  EXPECT_THROW(OfflinePresentation{OfflinePresentationConfig(bad_path)},
               std::runtime_error);
  std::remove(bad_path.c_str());
}

TEST(OfflinePresentationTest, TokenizeForTaggerModes) {
  // Minimal HF Unigram tokenizer.json with Metaspace and CJK + Latin pieces.
  const std::string tok_json = R"json({
    "model": {
      "type": "Unigram",
      "unk_id": 3,
      "vocab": [
        ["<s>", 0.0],
        ["<pad>", 0.0],
        ["</s>", 0.0],
        ["<unk>", 0.0],
        ["▁", -5.0],
        ["▁今", -1.0],
        ["▁天", -1.0],
        ["天", -1.5],
        ["▁api", -1.0],
        ["▁hel", -1.0],
        ["lo", -1.0]
      ]
    },
    "added_tokens": [
      {"id": 0, "content": "<s>", "special": true},
      {"id": 1, "content": "<pad>", "special": true},
      {"id": 2, "content": "</s>", "special": true},
      {"id": 3, "content": "<unk>", "special": true}
    ]
  })json";
  const std::string tok_path = WriteTempFile("tok_unit_test.json", tok_json);

  // 1) cjk_char splits Hanzi individually while keeping Latin words intact,
  //    preserving original inter-unit whitespace.
  const std::string cjk_cfg = std::string(R"json({
    "steps": [
      {"type": "rules", "rules": [{"op": "collapse_whitespace"}]},
      {"type": "tagger", "unit": "cjk_char", "tokenizer": ")json") +
                              tok_path + R"json("}
    ]
  })json";
  const std::string cjk_path = WriteTempFile("tok_cjk.json", cjk_cfg);
  {
    OfflinePresentation p{OfflinePresentationConfig(cjk_path)};
    const auto ti = p.TokenizeForTagger("今天 API hello");
    EXPECT_FALSE(ti.skipped_by_gate);
    EXPECT_EQ(ti.units, (std::vector<std::string>{"今", "天", "api", "hello"}));
    EXPECT_EQ(ti.gaps, (std::vector<std::string>{"", "", " ", " "}));
    // <s>, ▁今(5), ▁天(6), ▁api(8), ▁hel(9), lo(10), </s>
    EXPECT_EQ(ti.input_ids, (std::vector<int64_t>{0, 5, 6, 8, 9, 10, 2}));
    EXPECT_EQ(ti.word_ids, (std::vector<int32_t>{-1, 0, 1, 2, 3, 3, -1}));
  }

  // 2) subword mode emits each Unigram subword as its own unit, with spaces
  //    only at original whitespace-word boundaries.
  const std::string sub_cfg = std::string(R"json({
    "steps": [
      {"type": "tagger", "unit": "subword", "tokenizer": ")json") +
                              tok_path + R"json("}
    ]
  })json";
  const std::string sub_path = WriteTempFile("tok_sub.json", sub_cfg);
  {
    OfflinePresentation p{OfflinePresentationConfig(sub_path)};
    const auto ti = p.TokenizeForTagger("今天 hello");
    // "今天" -> ▁今(5), 天(7); "hello" -> ▁hel(9), lo(10)
    EXPECT_EQ(ti.units, (std::vector<std::string>{"今", "天", "hel", "lo"}));
    EXPECT_EQ(ti.gaps, (std::vector<std::string>{"", "", " ", ""}));
    EXPECT_EQ(ti.input_ids, (std::vector<int64_t>{0, 5, 7, 9, 10, 2}));
    EXPECT_EQ(ti.word_ids, (std::vector<int32_t>{-1, 0, 1, 2, 3, -1}));
  }

  std::remove(tok_path.c_str());
  std::remove(cjk_path.c_str());
  std::remove(sub_path.c_str());
}

TEST(OfflinePresentationTest, InlineJsonConfig) {
  const std::string inline_cfg =
      R"json({"steps":[{"type":"rules","rules":[{"op":"lowercase_if_all_caps"},{"op":"capitalize_sentences"}]}]})json";
  OfflinePresentationConfig cfg(inline_cfg);
  EXPECT_TRUE(cfg.Validate());
  OfflinePresentation p(cfg);
  EXPECT_EQ(p.Present("HELLO WORLD. HOW ARE YOU?"),
            "Hello world. How are you?");
}

TEST(OfflinePresentationTest, BuiltinPostprocessorSteps) {
  // Build a minimal byte-level OpenFst transducer mapping "ab" -> "XY"
  // (kaldifst::TextNormalizer uses raw byte labels, 0 = epsilon).
  fst::StdVectorFst fst;
  const int s0 = fst.AddState();
  const int s1 = fst.AddState();
  const int s2 = fst.AddState();
  fst.SetStart(s0);
  fst.SetFinal(s2, fst::StdArc::Weight::One());
  fst.AddArc(s0, fst::StdArc(static_cast<unsigned char>('a'),
                             static_cast<unsigned char>('X'),
                             fst::StdArc::Weight::One(), s1));
  fst.AddArc(s1, fst::StdArc(static_cast<unsigned char>('b'),
                             static_cast<unsigned char>('Y'),
                             fst::StdArc::Weight::One(), s2));
  const std::string fst_path = ::testing::TempDir() + "test_itn_ab.fst";
  ASSERT_TRUE(fst.Write(fst_path));

  const std::string cfg =
      std::string(R"json({"steps":[{"type":"rule_fsts","fsts":[")json") +
      fst_path + R"json("]}]})json";
  OfflinePresentation p{OfflinePresentationConfig(cfg)};
  EXPECT_EQ(p.Present("ab"), "XY");
  std::remove(fst_path.c_str());

  // Missing-file validation for all four built-in postprocessor step types.
  EXPECT_THROW(
      OfflinePresentation{OfflinePresentationConfig(
          R"json({"steps":[{"type":"rule_fsts","fsts":["/no/such.fst"]}]})json")},
      std::runtime_error);
  EXPECT_THROW(
      OfflinePresentation{OfflinePresentationConfig(
          R"json({"steps":[{"type":"homophone_replacer","lexicon":"/no/lex","rule_fsts":"/no/r.fst"}]})json")},
      std::runtime_error);
  EXPECT_THROW(
      OfflinePresentation{OfflinePresentationConfig(
          R"json({"steps":[{"type":"offline_punctuation","ct_transformer":"/no/p.onnx"}]})json")},
      std::runtime_error);
  EXPECT_THROW(
      OfflinePresentation{OfflinePresentationConfig(
          R"json({"steps":[{"type":"offline_diacritization","catt_encoder":"/no/e.onnx","catt_decoder":"/no/d.onnx"}]})json")},
      std::runtime_error);
}

}  // namespace sherpa_onnx
