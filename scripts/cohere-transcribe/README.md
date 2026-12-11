# Introduction

This directory exports
[CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
(transformers' `cohere_asr_v2`) to ONNX for sherpa-onnx's Cohere Transcribe
recognizer.

```bash
pip install torch transformers onnx onnxruntime numpy
./export-onnx.py --out-dir out
```

# Files

- `encoder.fp32.onnx`, `encoder.int8.onnx`
- `decoder.fp32.onnx`, `decoder.int8.onnx`
- `decoder-ilm.fp32.onnx`, `decoder-ilm.int8.onnx`: only with `--ilm-head`
- `tokens.txt`
- `export.json`: the options, each file's SHA-256 and the export's checks

The int8 graphs have their `MatMul` weights dynamically quantized to int8
per channel. The header of `export-onnx.py` gives every input and output.

# Options

- `--decoder-only` skips the encoder, which the options below do not change.
- `--batch` gives the decoder a dynamic batch axis over the hypotheses of
  one utterance, which `--decoding-method=prefix_beam_search` then advances
  in one decoder run. The recognizer does that only for a graph whose
  `quantization` metadata is `none` (the fp32 graph) or `static`: dynamic
  quantization takes each activation's range over the whole batch, so a
  hypothesis's logits would depend on the others in its run. An int8 graph
  exported with `--batch` is run one hypothesis at a time, as one exported
  without it is.
- `--ilm-head HEADS.pt` also writes `decoder-ilm`, the decoder with one more
  output, `internal_lm_logits`, for `--internal-lm-weight`. It estimates the
  decoder's own language model with a linear map on the first layer's state
  after self-attention, which has seen the token prefix and nothing of the
  audio, so it needs no second decoder pass. `HEADS.pt` is a torch file
  mapping `--ilm-head-key` to a state dict with `map.weight` `(1024, 1024)`
  and `map.bias` `(1024,)`; training one is not part of this directory. Use
  `decoder-ilm` with a fused language model and the plain `decoder` without
  one.

# Checks

The export compares each fp32 decoder with PyTorch and, with `--batch`, four
hypotheses in one run against one run each, on random states, and records
the largest logit differences in `export.json`. It decodes no audio; to do
that, run the recognizer:

```bash
sherpa-onnx-offline \
  --cohere-transcribe-encoder=out/encoder.int8.onnx \
  --cohere-transcribe-decoder=out/decoder.int8.onnx \
  --tokens=out/tokens.txt \
  --cohere-transcribe-language=en \
  test.wav
```

With a language model, the decoder with the internal-LM output and both
weights:

```bash
sherpa-onnx-offline \
  --cohere-transcribe-encoder=out/encoder.int8.onnx \
  --cohere-transcribe-decoder=out/decoder-ilm.int8.onnx \
  --tokens=out/tokens.txt \
  --cohere-transcribe-language=en \
  --decoding-method=prefix_beam_search --max-active-paths=4 \
  --scorer.0.type=onnx-rnn --scorer.0.model=lm.onnx --scorer.0.unit=token \
  --scorer.0.weight=0.5 --internal-lm-weight=0.2 \
  test.wav
```
