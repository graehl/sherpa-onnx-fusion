// sherpa-onnx/csrc/encoder-output.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/encoder-output.h"

#include <limits>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

EncoderOutputBatch::EncoderOutputBatch(Ort::Value values,
                                       const Ort::Value &lengths)
    : values_(std::move(values)) {
  auto shape = values_.GetTensorTypeAndShapeInfo().GetShape();
  max_frames_ = static_cast<int32_t>(shape[1]);
  dim_ = static_cast<int32_t>(shape[2]);
  data_ = values_.GetTensorData<float>();
  auto info = lengths.GetTensorTypeAndShapeInfo();
  auto n = static_cast<size_t>(info.GetShape()[0]);
  frames_.resize(n);
  if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) {
    const int32_t *p = lengths.GetTensorData<int32_t>();
    frames_.assign(p, p + n);
  } else if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
    const int64_t *p = lengths.GetTensorData<int64_t>();
    for (size_t i = 0; i != n; ++i) frames_[i] = static_cast<int32_t>(p[i]);
  } else {
    SHERPA_ONNX_LOGE("Unsupported encoder output length type: %d",
                     static_cast<int32_t>(info.GetElementType()));
    SHERPA_ONNX_EXIT(-1);
  }
}

EncoderOutputBatch::EncoderOutputBatch(std::vector<float> rows, int32_t frames,
                                       int32_t dim,
                                       std::vector<int32_t> piece_ends,
                                       std::vector<int32_t> piece_input_ends)
    : rows_(std::move(rows)),
      data_(rows_.data()),
      max_frames_(frames),
      dim_(dim),
      frames_{frames},
      piece_ends_(std::move(piece_ends)),
      piece_input_ends_(std::move(piece_input_ends)) {
  if (piece_input_ends_.size() != piece_ends_.size()) {
    SHERPA_ONNX_LOGE("%d pieces with %d input ends",
                     static_cast<int32_t>(piece_ends_.size()),
                     static_cast<int32_t>(piece_input_ends_.size()));
    SHERPA_ONNX_EXIT(-1);
  }
}

std::vector<EncoderOutputPiece> EncoderOutputBatch::Pieces(int32_t item) const {
  if (piece_ends_.empty()) {
    return {{0, frames_[item], 0, std::numeric_limits<int32_t>::max()}};
  }
  std::vector<EncoderOutputPiece> pieces;
  int32_t begin = 0, input_begin = 0;
  for (size_t k = 0; k != piece_ends_.size(); ++k) {
    pieces.push_back(
        {begin, piece_ends_[k], input_begin, piece_input_ends_[k]});
    begin = piece_ends_[k];
    input_begin = piece_input_ends_[k];
  }
  return pieces;
}

}  // namespace sherpa_onnx
