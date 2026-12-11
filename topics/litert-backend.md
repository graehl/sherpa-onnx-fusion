# LiteRT model backend

> Running a recognizer's model through LiteRT's `.tflite` form instead of
> ONNX Runtime, so a phone's accelerator (a Pixel's Tensor TPU) can run it;
> built for offline w2v-BERT 2.0 CTC models and Whisper encoders.

Topic: litert-backend

## What is built

- **Build.** `-DSHERPA_ONNX_ENABLE_LITERT=ON`, off by default;
  `cmake/litert.cmake` fetches the pinned SDK headers and, on Android,
  `libLiteRt.so` and the Tensor dispatch library.
- **Model.** `offline-w2v-bert-ctc-litert-model.{h,cc}` is chosen when
  `--w2v-bert-ctc` names a `.tflite` file. `--provider=npu` with
  `--litert-dispatch-dir` runs a compiled graph on the TPU; any other
  provider runs a portable graph on LiteRT's CPU kernels. The search and
  scorers stay outside LiteRT. Graphs from the research exporter since
  2026-11-24 end in a log-softmax and name their outputs `log_probs` and
  `log_probs_lengths`, as k2-fsa's w2v-BERT export does (all of it on the
  TPU when compiled); older graphs' `logits` and `logits_lengths` still
  load. The window blend normalizes again, which changes nothing for the
  new graphs and normalizes older ones. Blends that need raw logits are
  [no longer possible](../gaps/w2v-bert-blends-lack-raw-logits.md).
- **Fixed lengths.** A graph has one length per signature and takes
  `input_lengths`, so a shorter utterance is padded and masked.
  `--w2v-bert-ctc` takes several files, comma separated; an utterance runs
  in the shortest length that holds it.
- **Long audio.** A longer utterance runs in overlapping windows of one
  length (`--litert-window W:O:S`, seconds), blended per frame before one
  search, the same scheme as [chunked encoding](chunked-encoding.md),
  whose `--encoder.window.*` options it shares.
- **Bindings.** `litert_dispatch_dir` and `litert_window` are fields of
  the offline model config in every binding
  ([language bindings](language-bindings.md)).
- **A caller's environment.** By default the model creates and destroys
  its own LiteRT environment. `SherpaOnnxCreateOfflineRecognizerWithLiteRtEnvironment`
  (C), `OfflineRecognizer::Create(config, env)` (C++ wrapper) and
  `OfflineRecognizer::create_with_litert_environment` (Rust) build it in
  a `LiteRtEnvironment` the caller owns instead, so it shares that
  environment's device context with, say, an MT engine on LiteRT. The
  environment is borrowed and must outlive the recognizer;
  `litert_dispatch_dir` must then be empty, since the dispatch library is
  set when the environment is created. A null environment is the default.

Smoke-scale accuracy checks on one model, and phone timings, are recorded
in the [design sketch](../gaps/sketches/litert-model-backend.md#built).

## Whisper

Build with `SHERPA_ONNX_ENABLE_LITERT=ON`. Convert the same OpenAI-format
checkpoint used for the ONNX decoder. The exporter needs OpenAI Whisper,
PyTorch and `litert-torch`. For Pixel compilation install Google's Tensor
compiler plugin for the target SoC.

```sh
python scripts/whisper/export_litert.py --model turbo --frames 1200 \
  --batch 1 --output turbo-12s.tflite --soc Tensor_G6
```

The portable graph runs on LiteRT CPU. For Pixel 11 use
`--whisper-encoder=turbo-12s.Tensor_G6.tflite --provider=npu` and
`--litert-dispatch-dir` pointing to the device's dispatch libraries.
`Tensor_G5` targets Pixel 10. Select `--provider=gpu` with a portable
graph and a LiteRT GPU accelerator installed. The decoder runs on ONNX
Runtime CPU and uses the usual Whisper language, search and scorer settings.

New decoders from `scripts/whisper/export-onnx.py` carry the tokenizer
and cache metadata. To pair an existing sherpa decoder, including int8,
copy the metadata from its matching ONNX encoder:

```sh
python scripts/whisper/copy_encoder_metadata.py \
  turbo-encoder.int8.onnx turbo-decoder.int8.onnx turbo-paired.int8.onnx
```

Pass that file as `--whisper-decoder` with the original tokens. Each
LiteRT file has one fixed mel length and batch size. The offline parallel
driver packs window or utterance batches up to that size. A partial batch
uses spare slots and returns only the requested items. A recording
longer than the graph's length needs
`--encoder.window.seconds=12 --encoder.window.weight=cut`, which cuts it
into [pieces](chunked-encoding.md#whisper), each encoded from position
zero; pieces have not been run on a LiteRT Whisper encoder. The host
supplies the sinusoidal position rows on Whisper's 20 ms grid.

The Tensor G6 compiler (2.3.0) placed all 1,705 operations of the
12 s large-v3-turbo encoder (batch 1) and all 267 operations of the
12 s tiny encoder (batch 2) into one partition apiece. Portable Turbo
ran with an int8 ONNX decoder on host CPU. Pixel inference latency and
accuracy remain unmeasured for Whisper.

## Design and remaining work

The [LiteRT sketch](../gaps/sketches/litert-model-backend.md) holds the
intended outcome (encoder first, the per-step models later if measurements
justify it), the design notes, the proposed Tensor backend path, and the
remaining steps in order: public test-set error rates against ONNX, the
model's description file, the Android app's packaging, and transducers
with the encoder in LiteRT.
