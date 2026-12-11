# Internal-LM subtraction in the autoregressive beam search

**Opened:** 2026-12-11 (graehl)  
**Contributing-model:** fable-5.2  
**Status:** sketch

## Context

An attention encoder-decoder recognizer's decoder is also a language model of
its training transcripts (its internal LM, ILM). When an external LM is fused
for a domain the recognizer was not trained on, the two priors are counted
twice. The density-ratio correction subtracts an estimate of the internal one:

    log P_AED(y | x) + w_lm log P_LM(y) - w_ilm log P_ILM(y)

`AutoregressiveBeamSearch` (`sherpa-onnx/csrc/autoregressive-beam-search.{h,cc}`)
fuses scorers through `ScoredPrefixTrie` but has no ILM term. The usual ILM
estimate, the decoder run a second time with its cross-attention removed or
replaced by a learned constant, doubles the decoder work of every step.

A cheaper estimate needs no second pass. In a decoder layer ordered
self-attention, cross-attention, feed-forward, the first layer's state after
self-attention and before cross-attention depends on the token prefix only.
A small head on that state (one linear map, then the decoder's own final norm
and output projection), trained on text alone to match the second-pass ILM,
gives ILM logits from the pass the search already runs.

## Goal

Let a recognizer whose decoder graph also returns ILM logits have them
subtracted in the search, at no extra decoder call, and with no effect on a
model that returns none.

## Design

- **Model contract.** The decoder graph gains one optional output after its
  existing ones, `internal_lm_logits`, shaped like `logits`. For Cohere
  Transcribe the export computes it from layer 0's post-self-attention
  residual state. A graph without the output is used as today.
- **Stepper.** `AutoregressiveStepper` gains result-returning entry points
  whose result carries the next-token logits, the optional ILM logits and the
  new cache. Their defaults call the existing `Initial`/`Step`, so the Whisper
  and Canary adapters do not change. The batched form is shared with
  [batched steps](autoregressive-batched-decoder-step.md).
- **Search.** After the log-softmax of both vectors, the search uses
  `log P_AED - w_ilm log P_ILM` wherever it used `log P_AED`: for choosing
  token candidates, for the hypothesis score and for `<eos>`. Scorers and the
  length bonus are unchanged.
- **Option.** `FusionConfig::internal_lm_weight`
  (`--internal-lm-weight`, default 0). A nonzero weight with a model that
  returns no ILM logits is an error, not a silent no-op.
- **Model class.** `OfflineCohereTranscribeModel` reports whether the decoder
  has the output and returns it beside the existing three; the change to that
  upstream-derived file stays additive.

## Test plan

- Unit: a stepper returning fixed AED and ILM logits; weight 0 reproduces the
  search without the term; a positive weight changes the winner as the
  arithmetic says, including the `<eos>` case; a nonzero weight without ILM
  logits throws.
- Real model: a Cohere Transcribe decoder exported with the output decodes a
  set of recordings with and without the term, with the same external LM;
  word error and decode time are compared. Weight 0 gives the transcripts of
  the unmodified decoder graph.

## Open questions

- **Bindings.** The option is in `FusionConfig` and the command line only,
  like `eos_continue_steps`; the language bindings follow with the other
  fusion options ([bindings gap](../fork-feature-bindings.md)).
- **Where the head is trained and published.** The head's weights live in the
  exported decoder graph, so a recognizer's ILM is fixed at export. Whether a
  per-domain head is worth a second small graph (ILM head only, fed the
  layer-0 state as an extra decoder output) is undecided.
- **Whisper and Canary.** Both decoders have the same layer order, so the
  same head applies; neither export has it yet.
- **Candidate choice.** Candidates are the top `token_candidates` of the
  corrected score. Whether choosing them by the uncorrected score is better
  at large weights is unmeasured.
