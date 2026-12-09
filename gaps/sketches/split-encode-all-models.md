# Split encode with windowing/stitching across all offline models

**Opened:** 2026-12-09 (graehl)  
**Contributing-model:** 4-neon  
**Status:** sketch

## Context

In phone and server deployments (e.g. encoder accelerated on a Pixel TPU via
LiteRT `.tflite` or on a GPU, decoder/search on CPU or separate decode threads),
every offline recognizer should support splitting encoding from decoding via
`OfflineRecognizerImpl::EncodeStreams` + `OfflineStream::SetEncoderOutput` /
`TakeEncoderOutput`, with `OfflineStreamEncoder` providing:

- overlapping-window chunking and frame blending (`--encoder.window.*`),
- fixed input lengths / padding (`--encoder.lengths`, `--encoder.pad-to`),
- separate encoder vs decode concurrency (`--decode-threads`), and
- optional fixed-shape LiteRT `.tflite` encoder acceleration
  (`OfflineFixedLiteRtEncoder`, `sherpa-onnx/csrc/offline-fixed-litert-encoder.{h,cc}`).

## Status by offline model family

### Already supported
- **CTC** (Zipformer, NeMo, WeNet, TDNN, MedASR, FireRedASR-CTC, OmniASR-CTC,
  w2v-BERT CTC + LiteRT)
- **Transducer** (Zipformer, NeMo RNN-T / TDT)
- **Whisper** (`OfflineWhisperEncoder` + `OfflineWhisperLiteRtEncoder`)
- **Canary** (`OfflineRecognizerCanaryImpl::EncodeStreams` +
  `OfflineFixedLiteRtEncoder`)
- **OmniASR-LLM v2** (in progress: `OfflineStreamEncoder` +
  `OfflineFixedLiteRtEncoder`)

### Remaining offline families (mechanical wiring)
All of these have a cleanly separable encoder producing `(N, T', D)` or
cross-attention tensors; wiring each is mechanical (~30–60 lines in
`OfflineRecognizer*Impl` plus optional `OfflineFixedLiteRtEncoder` hook in
`Offline*Model`):

1. **Cohere Transcribe** (`offline-recognizer-cohere-transcribe-impl.h`):
   encoder produces `(cross_k, cross_v)` — same packing/stitching pattern as
   `offline-whisper-encoder.cc`.
2. **Moonshine v1 & v2** (`offline-recognizer-moonshine*-impl.h`):
   encoder produces `(N, T', D)` hidden states — direct `OfflineStreamEncoder`
   + `OfflineFixedLiteRtEncoder` fit (like Canary).
3. **FireRedASR AED** (`offline-recognizer-fire-red-asr-impl.h`):
   encoder produces `(N, T', D)` + mask — direct `OfflineStreamEncoder` +
   `OfflineFixedLiteRtEncoder` fit.
4. **Qwen3-ASR** (`offline-recognizer-qwen3-asr-impl.h`):
   conv frontend + audio encoder produces `(N, T', D)` audio embeddings —
   direct `OfflineStreamEncoder` + `OfflineFixedLiteRtEncoder` fit.
5. **Fun-ASR-Nano** (`offline-recognizer-funasr-nano-impl.h`):
   encoder adaptor produces `(N, T', D)` audio embeddings — direct
   `OfflineStreamEncoder` + `OfflineFixedLiteRtEncoder` fit.
6. **Paraformer / SenseVoice / Dolphin** (single-pass non-autoregressive):
   window stitching can still help long utterances (>30s) when the encoder has
   a bounded context or fixed `.tflite` length.

## Notes

- Related: `gaps/sketches/separate-encode-for-other-model-families.md`,
  `gaps/sketches/autoregressive-beam-search-other-aed-models.md`,
  `topics/chunked-encoding.md`.
