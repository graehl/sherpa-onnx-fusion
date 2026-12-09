# Autoregressive beam search for remaining AED / LLM decoders

**Opened:** 2026-12-09 (graehl)  
**Contributing-model:** 4-neon  
**Status:** sketch

## Context

`AutoregressiveBeamSearch` (`sherpa-onnx/csrc/autoregressive-beam-search.{h,cc}`,
landed in `cb6307e89`) now backs both autoregressive recognizers shipped in
`~/pub/asr`: Whisper (`OfflineWhisperBeamSearch`) and Cohere Transcribe
(`OfflineCohereTranscribeBeamSearch`).

Five other autoregressive model families already exist in `sherpa-onnx/csrc/`
as upstream greedy-only decoders (none currently shipped in `~/pub/asr`;
Fun-ASR-Nano is withheld for `zh`):

1. **Canary** (`sherpa-onnx/csrc/offline-recognizer-canary-impl.h`)
2. **Moonshine v1 & v2** (`sherpa-onnx/csrc/offline-moonshine-greedy-search-decoder.{h,cc}`,
   `sherpa-onnx/csrc/offline-moonshine-v2-greedy-search-decoder.{h,cc}`)
3. **FireRedASR AED** (`sherpa-onnx/csrc/offline-fire-red-asr-greedy-search-decoder.{h,cc}`)
4. **Qwen3-ASR** (`sherpa-onnx/csrc/offline-recognizer-qwen3-asr-impl.h`)
5. **Fun-ASR-Nano** (`sherpa-onnx/csrc/offline-recognizer-funasr-nano-impl.h`)

## Goal

Wire any of these five families into `AutoregressiveBeamSearch` on demand via
small fork-only `AutoregressiveStepper` adapters and `AutoregressiveVocabSpec`
definitions, without modifying upstream's greedy decoders.

## Model-by-model fit

### Tier 1 — Direct fit (immutable per-step KV states)

These three return fresh per-step decoder states from `ForwardDecoder`, so
beam branches share parent KV caches via `std::shared_ptr<void>` exactly like
Whisper and Cohere (~50–80 lines each):

- **Moonshine v1 & v2**: already have virtual `OfflineMoonshineDecoder`.
  - v1: `Initial()` calls `ForwardUnCachedDecoder(sos)`, `Step()` calls
    `ForwardCachedDecoder(last_token, states)`.
  - v2: both `Initial()` and `Step()` call `ForwardDecoder`.
  - `sos = 1`, `eos = 2`, SentencePiece vocabulary (`kSentencePieceOrSpace`).
- **FireRedASR AED**: already has virtual `OfflineFireRedAsrDecoder`.
  - `Initial()` prefills `meta_data.sos_id`; `Step()` advances with
    `ForwardDecoder`. `eos = meta_data.eos_id`.
- **Canary**: no virtual `OfflineCanaryDecoder` base (greedy loop lives in
  `OfflineRecognizerCanaryImpl::DecodeStream`), so add a fork-only
  `OfflineCanaryBeamSearch` member and branch in `DecodeStream`.
  - `ForwardDecoder` returns `(logits, std::vector<Ort::Value> states)`.
  - Preserve `SelectCanaryFirstToken`'s non-silence guard (issue #3919) by
    masking `logits[eos]` in `Initial()` when `has_signal` is true.
  - SentencePiece vocabulary (`kSentencePieceOrSpace`).

### Tier 2 — In-place fixed-size KV cache (needs cache-branching strategy)

- **Qwen3-ASR** and **Fun-ASR-Nano**: both allocate one fixed-size KV buffer
  `[1, max_total_len, kv_h, hd]` via `CreateEmptyKVCache` and mutate it in
  place via `ApplyKVDelta(cache_kv, kv_delta, cache_position)`.
- Because `ApplyKVDelta` mutates the buffer, beam branches cannot share one
  mutable cache directly. Two adapter-local options (no change to
  `AutoregressiveBeamSearch` required):
  1. **Simple**: clone the cache buffer per surviving branch (fine for small
     beams/short utterances, `O(width * max_total_len)` memory).
  2. **Shared-prefix + delta chain**: keep the prefilled audio+prompt KV
     prefix read-only and store each step's `kv_delta` in the immutable
     per-hypothesis node, writing only the hypothesis's short suffix deltas
     into a single reusable scratch KV buffer before each `ForwardLLM` call.
- Neither family has a virtual decoder base; wire via a fork-only beam-search
  member and one branch in `OfflineRecognizer{Qwen3Asr,FunAsrNano}Impl`.

## Notes

- All five adapters can live in new fork-only files, keeping upstream diffs
  to a single dispatch branch in `OfflineRecognizer*Impl` plus `CMakeLists.txt`.
- Related: `gaps/sketches/shared-autoregressive-beam-search.md`,
  `gaps/sketches/omniasr-llm-v2-loader.md`.
