// sherpa-onnx/csrc/sherpa-onnx-offline-translator.cc
//
// Copyright (c)  2026  Language Weaver

#include <stdio.h>

#include <chrono>
#include <iostream>
#include <string>

#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/offline-translator.h"
#include "sherpa-onnx/csrc/parse-options.h"

int main(int32_t argc, char *argv[]) {
  const char *kUsageMessage = R"usage(
Translate text offline using MADLAD-400 (ONNX) or Gemma 4 E2B/E4B (LiteRT-LM).

Usage (MADLAD-400 ONNX):
  ./bin/sherpa-onnx-offline-translator \
    --madlad-encoder=/path/to/encoder.onnx \
    --madlad-decoder=/path/to/decoder_with_past.onnx \
    --madlad-tokenizer=/path/to/tokenizer.json \
    --tgt-lang=fr \
    "Hello, world!"

Usage (Gemma 4 LiteRT-LM):
  ./bin/sherpa-onnx-offline-translator \
    --gemma-model=/path/to/gemma-4-E2B-it.litertlm \
    --gemma-litert-lm-lib=/path/to/liblitert-lm.so \
    --src-lang=en \
    --tgt-lang=fr \
    "Hello, world!"

If no positional text argument is given, reads one line per sentence from stdin.
)usage";

  sherpa_onnx::ParseOptions po(kUsageMessage);
  sherpa_onnx::OfflineTranslatorConfig config;
  std::string src_lang;
  std::string tgt_lang;

  config.Register(&po);
  po.Register("src-lang", &src_lang,
              "Source language ISO code (e.g. en); optional for MADLAD");
  po.Register("tgt-lang", &tgt_lang,
              "Target language ISO code (e.g. fr, ja, nb)");

  po.Read(argc, argv);

  if (tgt_lang.empty()) {
    fprintf(stderr, "Error: Please provide --tgt-lang (e.g. --tgt-lang=fr).\n");
    po.PrintUsage();
    return 1;
  }

  if (!config.Validate()) {
    fprintf(stderr, "Errors in config!\n");
    return 1;
  }

  if (config.model.debug) {
    fprintf(stderr, "%s\n", config.ToString().c_str());
  }

  sherpa_onnx::OfflineTranslator translator(config);

  auto run_one = [&](const std::string &text) {
    const auto begin = std::chrono::steady_clock::now();
    std::string translated = translator.Translate(text, src_lang, tgt_lang);
    const auto end = std::chrono::steady_clock::now();
    const double elapsed_s = std::chrono::duration<double>(end - begin).count();
    fprintf(stdout, "%s\n", translated.c_str());
    fflush(stdout);
    if (config.model.debug) {
      fprintf(stderr, "Elapsed: %.3f s\n", elapsed_s);
    }
  };

  if (po.NumArgs() > 0) {
    for (int32_t i = 1; i <= po.NumArgs(); ++i) {
      run_one(po.GetArg(i));
    }
  } else {
    std::string line;
    while (std::getline(std::cin, line)) {
      if (line.empty()) {
        fprintf(stdout, "\n");
        fflush(stdout);
        continue;
      }
      run_one(line);
    }
  }

  return 0;
}
