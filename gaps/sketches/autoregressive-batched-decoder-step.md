# Batched decoder steps in the autoregressive beam search

**Opened:** 2026-12-11 (graehl)  
**Contributing-model:** fable-5.2  
**Status:** sketch

## Context

`AutoregressiveBeamSearch::Decode` advances each live hypothesis with its own
`AutoregressiveStepper::Step` call: a beam of 4 is four decoder runs per
output token. Each hypothesis holds a `shared_ptr` to its key-value cache
(the state before its last token), a hypothesis is stepped only if it
survives to the next round, and a pruned one releases its cache; that part
needs no change.

The topic asks that a model's search loop be free to batch its neural work
(`topics/beam-search-and-scorer-fusion.md` § Scope across model families),
and the scorers already are: a recurrent LM scores every node a round needs
in one call. The autoregressive stepper is the exception; its interface has
no batched form, and the Cohere Transcribe, Whisper and Canary decoder graphs
are exported with a batch of 1.

## Goal

One decoder run per search step over all live hypotheses of an utterance,
for a model whose decoder graph accepts a batch, with unchanged results and
unchanged per-hypothesis cache lifetime. Models whose graphs do not batch
keep working through the same interface.

## Design

- **Interface.** `AutoregressiveStepper` gains

      struct AutoregressiveStepItem { int32_t last_token; std::shared_ptr<void> cache; };
      struct AutoregressiveStepResult {
        std::vector<float> logits;
        std::vector<float> internal_lm_logits;  // empty: the model has none
        std::shared_ptr<void> cache;
      };
      virtual void Start(AutoregressiveStepResult *result);
      virtual void StepBatch(int32_t step, const std::vector<AutoregressiveStepItem> &items,
                             std::vector<AutoregressiveStepResult> *results);

  with defaults that call `Initial` and, per item, `Step`. The search calls
  only these two; an adapter overrides `StepBatch` when its graph batches.
- **Search.** Each round first collects the unfinished hypotheses, makes one
  `StepBatch` call, then expands them in their old order, so candidate order,
  ties and results do not change.
- **Cohere adapter.** The decoder graph keeps its fixed-length cache layout
  `[layers, batch, heads, max_seq_len, head_dim]` and scalar `offset` (every
  hypothesis of a step has the same length) but with a dynamic batch axis;
  the cross-attention keys and values stay at batch 1 and broadcast, so an
  utterance's encoder output is not copied per hypothesis. A hypothesis's
  cache is a row of the batch output that produced it, held by `shared_ptr`
  to that output: the output lives while any hypothesis refers to one of its
  rows. Gathering a step's input copies only each parent row's first
  `offset` positions.
- **Detection.** The model class reports a batching decoder from the graph's
  dynamic batch axis. With the CUDA I/O binding the caches stay on the
  device, where the host-side gather cannot reach them; that path keeps one
  run per hypothesis until a device gather exists
  (`onnx-recurrent-lm-step.cc` has one for recurrent states).

## Test plan

- Unit: a stepper overriding `StepBatch` records its calls; the search makes
  one call per step with every live hypothesis, and returns the tokens the
  per-hypothesis default returns for the same logits function.
- Real model: the same recordings decoded with a batch-1 graph and with a
  batching graph give identical transcripts; decode time is compared.

## Open questions

- **Across utterances.** This batches the hypotheses of one utterance. A
  batch over utterances needs the search to be resumable per step and the
  cross-attention inputs to be batched with lengths; it belongs with
  [encoder-inclusive scheduling](encoder-decoder-inflight-scheduling.md).
- **Cache layout.** A fixed-length cache makes the graph copy the whole cache
  every step. A graph that takes and returns only the used prefix would copy
  less; it changes the export contract of every autoregressive model.
- **Device gather** for the CUDA I/O binding, as above.
- **Whisper and Canary** adapters and exports.
