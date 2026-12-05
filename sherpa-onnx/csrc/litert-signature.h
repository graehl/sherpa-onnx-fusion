// sherpa-onnx/csrc/litert-signature.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_LITERT_SIGNATURE_H_
#define SHERPA_ONNX_CSRC_LITERT_SIGNATURE_H_
#include <algorithm>
#include <array>
#include <cstring>
#include <iterator>
#include <vector>

#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "sherpa-onnx/csrc/macros.h"

// LiteRT's C API reports failure by status; none of these calls can be
// recovered from, so each failure names its call and ends the program.
#define SHERPA_ONNX_LITERT_OK(call)                                 \
  do {                                                              \
    LiteRtStatus litert_status = (call);                            \
    if (litert_status != kLiteRtStatusOk) {                         \
      SHERPA_ONNX_LOGE("LiteRT call failed with status %d: %s",     \
                       static_cast<int32_t>(litert_status), #call); \
      SHERPA_ONNX_EXIT(-1);                                         \
    }                                                               \
  } while (0)

namespace sherpa_onnx {
namespace litert_internal {
// One input or output of a signature, with the buffer it is run on.
struct Port {
  LiteRtTensorBuffer buffer = nullptr;
  LiteRtRankedTensorType type;
  LiteRtTensorBufferRequirements requirements = nullptr;
};

// Locks a tensor buffer for the lifetime of the object.
class Locked {
 public:
  Locked(LiteRtTensorBuffer buffer, LiteRtTensorBufferLockMode mode)
      : buffer_(buffer) {
    SHERPA_ONNX_LITERT_OK(LiteRtLockTensorBuffer(buffer_, &memory_, mode));
  }
  ~Locked() { LiteRtUnlockTensorBuffer(buffer_); }
  Locked(const Locked &) = delete;
  Locked &operator=(const Locked &) = delete;

  template <typename T>
  T *As() const {
    return static_cast<T *>(memory_);
  }

 private:
  LiteRtTensorBuffer buffer_;
  void *memory_ = nullptr;
};

class Signature {
 public:
  Signature(LiteRtEnvironment env, LiteRtModel model,
            LiteRtCompiledModel compiled, LiteRtParamIndex signature,
            const char *const (&inputs)[2], const char *const (&outputs)[2],
            const char *const (*aliases)[2] = nullptr)
      : compiled_(compiled), signature_(signature) {
    LiteRtSignature handle;
    SHERPA_ONNX_LITERT_OK(LiteRtGetModelSignature(model, signature, &handle));
    inputs_ = Ports(env, handle, true, inputs, &input_index_);
    outputs_ = Ports(env, handle, false, outputs, &output_index_, aliases);
    for (auto *ports : {&inputs_, &outputs_}) {
      for (auto &port : *ports) {
        if (port.type.layout.has_strides) {
          SHERPA_ONNX_LOGE("LiteRT signature requires contiguous tensors");
          SHERPA_ONNX_EXIT(-1);
        }
        SHERPA_ONNX_LITERT_OK(LiteRtCreateManagedTensorBufferFromRequirements(
            env, &port.type, port.requirements, &port.buffer));
      }
    }
  }
  ~Signature() {
    for (auto *ports : {&inputs_, &outputs_}) {
      for (auto &port : *ports) LiteRtDestroyTensorBuffer(port.buffer);
    }
  }

  Signature(const Signature &) = delete;
  Signature &operator=(const Signature &) = delete;

 protected:
  void Invoke() {
    std::array<LiteRtTensorBuffer, 2> in = {inputs_[0].buffer,
                                            inputs_[1].buffer};
    std::array<LiteRtTensorBuffer, 2> out = {outputs_[0].buffer,
                                             outputs_[1].buffer};
    SHERPA_ONNX_LITERT_OK(LiteRtRunCompiledModel(
        compiled_, signature_, in.size(), in.data(), out.size(), out.data()));
  }
  const Port &In(size_t i) const { return inputs_[input_index_[i]]; }
  const Port &Out(size_t i) const { return outputs_[output_index_[i]]; }

 private:
  std::vector<Port> Ports(LiteRtEnvironment env, LiteRtSignature signature,
                          bool input, const char *const (&names)[2],
                          std::array<size_t, 2> *index,
                          const char *const (*other_names)[2] = nullptr) {
    LiteRtParamIndex n = 0;
    SHERPA_ONNX_LITERT_OK(input ? LiteRtGetNumSignatureInputs(signature, &n)
                                : LiteRtGetNumSignatureOutputs(signature, &n));
    if (n != std::size(names)) {
      SHERPA_ONNX_LOGE("Expected %d %s in the LiteRT graph, found %d",
                       static_cast<int32_t>(std::size(names)),
                       input ? "inputs" : "outputs", static_cast<int32_t>(n));
      SHERPA_ONNX_EXIT(-1);
    }
    std::vector<Port> ports(n);
    std::array<bool, 2> seen{};
    for (LiteRtParamIndex i = 0; i != n; ++i) {
      const char *name = nullptr;
      LiteRtTensor tensor;
      if (input) {
        SHERPA_ONNX_LITERT_OK(LiteRtGetSignatureInputName(signature, i, &name));
        SHERPA_ONNX_LITERT_OK(
            LiteRtGetSignatureInputTensorByIndex(signature, i, &tensor));
        SHERPA_ONNX_LITERT_OK(LiteRtGetCompiledModelInputBufferRequirements(
            compiled_, signature_, i, &ports[i].requirements));
      } else {
        SHERPA_ONNX_LITERT_OK(
            LiteRtGetSignatureOutputName(signature, i, &name));
        SHERPA_ONNX_LITERT_OK(
            LiteRtGetSignatureOutputTensorByIndex(signature, i, &tensor));
        SHERPA_ONNX_LITERT_OK(LiteRtGetCompiledModelOutputBufferRequirements(
            compiled_, signature_, i, &ports[i].requirements));
      }
      // The position of name in names, else in other_names.
      auto position = [name](const char *const(&list)[2]) {
        auto found =
            std::find_if(std::begin(list), std::end(list),
                         [name](auto *s) { return std::strcmp(s, name) == 0; });
        return found - std::begin(list);
      };
      auto at = position(names);
      if (at == 2 && other_names) at = position(*other_names);
      if (at == 2 || seen[at]) {
        SHERPA_ONNX_LOGE("Unexpected or duplicate %s in the LiteRT graph: %s",
                         input ? "input" : "output", name);
        SHERPA_ONNX_EXIT(-1);
      }
      (*index)[at] = i;
      seen[at] = true;
      SHERPA_ONNX_LITERT_OK(LiteRtGetRankedTensorType(tensor, &ports[i].type));
    }
    return ports;
  }

  LiteRtCompiledModel compiled_;
  LiteRtParamIndex signature_;
  std::vector<Port> inputs_;   // in the signature's order
  std::vector<Port> outputs_;  // in the signature's order
  // Position in inputs_ of each Input; in outputs_ of each Output.
  std::array<size_t, 2> input_index_ = {0, 1};
  std::array<size_t, 2> output_index_ = {0, 1};
};
}  // namespace litert_internal
}  // namespace sherpa_onnx
#endif  // SHERPA_ONNX_CSRC_LITERT_SIGNATURE_H_
