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
- **OmniASR-LLM v2** (`OfflineStreamEncoder` + `OfflineFixedLiteRtEncoder`)
- **Cohere Transcribe** (2026-12-11; `offline-cohere-transcribe-encoder`,
  host only, no LiteRT hook)
- **Moonshine v1 & v2** (2026-12-11; `offline-moonshine-encoder`, no LiteRT
  hook)

Canary, OmniASR-LLM, Cohere Transcribe and Moonshine split encode from
search, but a long utterance is cut into pieces rather than stitched:
their decoders cannot follow joined windows
([chunked encoding](../../topics/chunked-encoding.md#pieces-for-attention-decoders)).
Expect the same of the attention decoders below.

### Remaining offline families
`--encoder.*` is an error at load for these until they are wired:

1. **FireRedASR AED** (`offline-recognizer-fire-red-asr-impl.h`):
   encoder produces `(N, T', D)` + mask.
2. **Qwen3-ASR** (`offline-recognizer-qwen3-asr-impl.h`):
   conv frontend + audio encoder produces `(N, T', D)` audio embeddings.
3. **Fun-ASR-Nano** (`offline-recognizer-funasr-nano-impl.h`):
   encoder adaptor produces `(N, T', D)` audio embeddings.
4. **Paraformer / SenseVoice** (single-pass non-autoregressive):
   window stitching can still help long utterances (>30s) when the encoder has
   a bounded context or fixed `.tflite` length.

## Notes

- Related: `gaps/sketches/separate-encode-for-other-model-families.md`,
  `gaps/sketches/autoregressive-beam-search-other-aed-models.md`,
  `topics/chunked-encoding.md`.
