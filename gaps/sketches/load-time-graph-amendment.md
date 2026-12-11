# Amending a model graph at load time

**Opened:** 2026-12-11 (graehl)  
**Contributing-model:** fable-5.2  
**Status:** sketch; nothing built; not needed by the current packaging

## Context

An internal-LM (ILM) head, or a later head that estimates another model's
remaining cost, is a small set of weights applied to states the decoder
already computes. Today such a head is folded into the decoder at export, so
a recognizer whose ILM term is kept ships two decoder files: one without the
extra output, for decoding without an LM and for upstream compatibility, and
one with `internal_lm_logits`. A loaded recognizer always runs with the same
options, so nothing has to change between requests (graehl, 2026-12-11).

Two files per decoder duplicate every decoder weight on disk and tie a head
to one export of the recognizer. Attaching a head when the model is loaded
would keep one decoder file and let a head ship, and be refitted, on its
own.

## Goal

One decoder file per recognizer, plus small head files that the loader
attaches as extra outputs when the configuration asks for them. A
configuration that asks for none runs the decoder file unchanged, at the
cost of the plain decoder.

## What ONNX Runtime offers

Checked on 2026-12-11 in the C API headers of the ONNX Runtime this fork
builds against (C API version 28); nothing below has been run.

- **Model Editor API**, since ONNX Runtime 1.22: `CreateModelEditorSession`
  opens an existing model without finalizing it, `AddNodeToGraph` and
  `SetGraphOutputs` extend it, `ApplyModelToModelEditorSession` and
  `FinalizeModelEditorSession` produce the session. It only augments a
  model: nodes and outputs can be added, none removed. It is absent from
  minimal builds.
- **A finalized session is immutable.** There is no call that adds or
  removes an output afterwards, so amendment happens once, at load.
- **An output that is not fetched is still computed.** The run option
  `only_execute_path_to_fetches` defaults to false and the C API exposes no
  setter for it. An unused head output therefore costs its nodes on every
  step; one file with an always-present, sometimes-ignored output is not
  free.
- **A model loads from a byte buffer**, so the loader can also rewrite the
  serialized model in memory before creating the session, with no file
  written. This needs a protobuf writer in the loader but no particular
  ONNX Runtime version or build type, and it can remove as well as add.

## Rejected: head weights as optional inputs

Feeding head weights as graph inputs, absent when the head is unused, was
considered and dropped (graehl, 2026-12-11). ONNX Runtime has no "if this
optional input was supplied" execution, so the head's nodes run either way,
and it has no advantage over an extra output. It also hands the weights to
the session on every step, where an output's weights are initializers loaded
once; whether that per-step hand-off copies or is zero-copy was not
measured.

## Design

1. A head file is an ONNX model whose inputs are named decoder
   intermediates (for the current ILM head, the first decoder layer's state
   after self-attention) and whose outputs are the extra decoder outputs.
   Its metadata names the recognizer export it was fitted to and the
   intermediates it reads.
2. The decoder export gives those intermediates stable value names and
   records them in its metadata. It does not expose them as outputs, which
   would cost a copy per step.
3. At load, when the configuration names a head, the loader checks the
   head's recorded recognizer identity against the decoder, splices the
   head's nodes and initializers onto the named intermediates, appends its
   outputs, and creates the session. With no head named, the decoder loads
   as it does today.
4. Splicing uses the Model Editor API where the build has it and the
   in-memory rewrite otherwise; pick one after the first question below is
   answered, not both.

## Open questions

- Which of this fork's builds are minimal ONNX Runtime builds? The Android
  and LiteRT targets decide whether the Model Editor API is usable at all.
- Does a spliced session match the export-time folded decoder exactly, in
  float and in dynamic int8? Quantized heads need their own quantization
  parameters; splicing a float head onto an int8 decoder is the simple case
  to check first.
- Graph optimization runs after the splice, so the intermediate a head
  reads must survive it. Does naming it in the decoder's metadata suffice,
  or must the export pin it?
- Load time and peak memory of the splice on a phone, against loading a
  second decoder file.

## When to build

When a second head per recognizer appears (a remaining-cost estimator beside
the ILM), or when heads start being refitted more often than recognizers are
exported. With one head per recognizer, fixed at export, the two-file
packaging is simpler and has no runtime dependency.
