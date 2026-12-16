// sherpa-onnx/csrc/madlad-tokenizer.cc
//
// Copyright (c)  2026  Language Weaver

#include "sherpa-onnx/csrc/madlad-tokenizer.h"

#include <string>
#include <vector>

namespace sherpa_onnx {

namespace {

UnigramTokenizer::Options MadladOptions() {
  UnigramTokenizer::Options opts;
  opts.apply_precompiled_normalizer = false;
  return opts;
}

}  // namespace

MadladTokenizer::MadladTokenizer(const std::string &tokenizer_json_path)
    : tok_(tokenizer_json_path, MadladOptions()) {}

std::vector<int64_t> MadladTokenizer::Encode(const std::string &text,
                                             bool add_eos) const {
  return tok_.Encode(text, /*add_bos=*/false, add_eos);
}

std::string MadladTokenizer::Decode(const std::vector<int64_t> &ids) const {
  return tok_.Decode(ids);
}

}  // namespace sherpa_onnx
