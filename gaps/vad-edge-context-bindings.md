---
slug: vad-edge-context-bindings
noticed: 2026-11-26
where: sherpa-onnx/csrc/vad-model-config.h, voice-activity-detector.cc, and every binding's VAD config
---

# Segment edge context has no binding or automated test

**Gap:** `VadModelConfig::lead_context` and `trail_context` (the
`--vad-lead-context` and `--vad-trail-context` options) exist only in the
C++ core and the command-line programs.

- **No binding exposes them.** The C API's `SherpaOnnxVadModelConfig` and
  the bindings built on it (Python, Rust, Java and Kotlin, Go, C#, Swift,
  Node.js, Dart, Pascal, WebAssembly) have no such fields, so an
  application using a binding still gets the default segment edges. The
  fields were left out of the struct's constructor so existing callers
  compile unchanged.
- **No automated test.** The detector has no unit test, because it needs
  a model file and none is committed. The options were checked by hand
  with `sherpa-onnx-vad-with-offline-asr`: with 0.2 s each, segment start
  times moved 0.2 s earlier and end times 0.2 s later, and defaults
  reproduced the previous segments.
- **Lead and trail were not measured separately**, and no default other
  than 0 has been chosen.
- **The end-of-input fix covers one program.** Other callers of
  `VoiceActivityDetector`, in the examples and in applications, must
  call `Flush()` when their input ends; they were not audited.

## Closure

Add the two fields at the end of the C struct and through the bindings
the fork maintains, with the layout checks `topics/language-bindings.md`
describes; add a test that feeds a public Silero model a recording with a
known speech span and checks segment boundaries with and without the
options; audit the example programs for a missing `Flush()`. Remove this
file and its `FORK.md` links in the same commit.

Contributing-model: fable-5.2
