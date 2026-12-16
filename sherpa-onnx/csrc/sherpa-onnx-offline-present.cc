// sherpa-onnx/csrc/sherpa-onnx-offline-present.cc
//
// Copyright (c)  2026  Language Weaver

#include <cstdio>
#include <iostream>
#include <string>

#include "nlohmann/json.hpp"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/offline-presentation.h"
#include "sherpa-onnx/csrc/parse-options.h"

namespace {

nlohmann::json TaggerInputToJson(
    const sherpa_onnx::PresentationTaggerInput &ti) {
  return nlohmann::json{
      {"text", ti.text},
      {"units", ti.units},
      {"gaps", ti.gaps},
      {"input_ids", ti.input_ids},
      {"word_ids", ti.word_ids},
      {"skipped_by_gate", ti.skipped_by_gate},
  };
}

void EmitPlainLine(std::ostream &out,
                   const sherpa_onnx::OfflinePresentation &presenter,
                   const std::string &s, bool tokenize) {
  if (tokenize) {
    out << TaggerInputToJson(presenter.TokenizeForTagger(s))
               .dump(-1, ' ', false, nlohmann::json::error_handler_t::replace)
        << "\n";
  } else {
    out << presenter.Present(s) << "\n";
  }
}

void ProcessJsonlStream(std::istream &in, std::ostream &out,
                        const sherpa_onnx::OfflinePresentation &presenter,
                        bool tokenize) {
  std::string line;
  while (std::getline(in, line)) {
    const size_t first = line.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
      out << line << "\n";
      continue;
    }
    if (line[first] == '{') {
      try {
        nlohmann::json obj = nlohmann::json::parse(line);
        if (obj.is_object() && obj.contains("text") &&
            obj["text"].is_string()) {
          const std::string text = obj["text"].get<std::string>();
          std::vector<std::string> tokens;
          if (obj.contains("tokens") && obj["tokens"].is_array()) {
            for (const auto &t : obj["tokens"]) {
              if (t.is_string()) tokens.push_back(t.get<std::string>());
            }
          }
          if (tokenize) {
            const auto ti = tokens.empty()
                                ? presenter.TokenizeForTagger(text)
                                : presenter.TokenizeForTagger(text, tokens);
            obj["tagger_input"] = TaggerInputToJson(ti);
          } else {
            obj["display_text"] = tokens.empty()
                                      ? presenter.Present(text)
                                      : presenter.Present(text, tokens);
          }
          out << obj.dump(-1, ' ', false,
                          nlohmann::json::error_handler_t::replace)
              << "\n";
          continue;
        }
      } catch (const nlohmann::json::exception &) {
        // Pass non-JSON lines through unchanged.
      }
    }
    out << line << "\n";
  }
}

}  // namespace

int main(int32_t argc, char *argv[]) {
  const char *kUsageMessage = R"usage(
Apply declarative post-ASR presentation restoration (casing, punctuation,
script/spelling normalization) to text or JSONL transcripts.

Usage:
  # Single transcript argument:
  ./bin/sherpa-onnx-offline-present \
    --presentation-config=/path/to/present.json \
    "văn hóa và bộ lạc"

  # Line-by-line plain text from stdin:
  ./bin/sherpa-onnx-offline-present \
    --presentation-config=/path/to/present.json < transcripts.txt

  # JSONL stream filter (adds "display_text" to each object containing "text"):
  ./bin/sherpa-onnx-offline-present --jsonl \
    --presentation-config=/path/to/present.json < decodes.jsonl

  # Training-data preprocessing (emit exact tagger units, gaps, input_ids, word_ids):
  ./bin/sherpa-onnx-offline-present --tokenize \
    --presentation-config=/path/to/present.json < raw_transcripts.txt
)usage";

  sherpa_onnx::ParseOptions po(kUsageMessage);
  sherpa_onnx::OfflinePresentationConfig config;
  config.RegisterStandalone(&po);
  bool jsonl = false;
  po.Register("jsonl", &jsonl,
              "Read JSONL lines from stdin, populating \"display_text\" (or "
              "\"tagger_input\" with --tokenize) on each JSON object that has "
              "a string \"text\" field.");
  bool tokenize = false;
  po.Register("tokenize", &tokenize,
              "Run pre-tagger rules and emit JSON with exact tagger units, "
              "gaps, input_ids, and word_ids (for train/serve-matched data "
              "preprocessing; works even without an ONNX tagger model).");
  po.Read(argc, argv);

  if (config.config_path.empty()) {
    fprintf(stderr, "Error: --presentation-config is required.\n\n");
    po.PrintUsage();
    SHERPA_ONNX_EXIT(EXIT_FAILURE);
  }
  if (!config.Validate()) {
    fprintf(stderr, "Errors in config!\n");
    return -1;
  }

  sherpa_onnx::OfflinePresentation presenter(config);

  if (jsonl) {
    ProcessJsonlStream(std::cin, std::cout, presenter, tokenize);
    return 0;
  }

  if (po.NumArgs() > 0) {
    for (int32_t i = 1; i <= po.NumArgs(); ++i) {
      EmitPlainLine(std::cout, presenter, po.GetArg(i), tokenize);
    }
    return 0;
  }

  std::string line;
  while (std::getline(std::cin, line)) {
    EmitPlainLine(std::cout, presenter, line, tokenize);
  }
  return 0;
}
