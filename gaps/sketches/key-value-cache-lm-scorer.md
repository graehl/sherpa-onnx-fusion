# A language-model scorer whose state is a growing key-value cache

**Opened:** 2026-12-11 (graehl)  
**Contributing-model:** fable-5.2  
**Status:** sketch

## Context

The neural scorer today is the recurrent one
(`sherpa-onnx/csrc/recurrent-lm-scorer.{h,cc}`): a hypothesis's state refers
to a node holding the model state after its last unit, a node is computed
only when a unit is scored after it, in one batched step, and freed when
nothing refers to it. Its ONNX step (`onnx-recurrent-lm-step.cc`, scorer type
`onnx-rnn`) requires every state tensor to be `[layers, batch, hidden]`:
constant size. That covers LSTM and GRU models and gated-linear-attention
models, whose state is constant-size by construction.

A transformer decoder LM does not fit: the state after `t` units is the
keys and values of `t` positions. Scoring one more unit must reuse them and
must not recompute the prefix.

## Goal

A scorer for a causal transformer LM that extends a prefix by one unit at the
cost of one position, shares a prefix's cache among its continuations, and
frees the cache of a pruned prefix, with the batching the recurrent scorer
has.

## Design

- **Reuse the node machinery.** `MakeRecurrentLmScorer` depends only on
  `RecurrentLmStep`: `Run(units, parents)` returns a `Result` that the
  scorer's nodes keep alive by `shared_ptr` while any of them refers to it.
  A key-value-cache step is another `RecurrentLmStep`; prefix sharing,
  lazy computation, chunking and release are unchanged.
- **Model contract** (scorer type `onnx-kv`). First input: previous unit IDs,
  int64 `[batch, 1]`. Every other input is a state tensor
  `[layers, batch, time, hidden]` with a dynamic `time` axis; outputs are log
  probabilities `[batch, vocab]`, then each state with `time + 1`. The graph
  takes the position from the state's shape. The state before any unit has
  `time` 0.
- **Step.** A parent is a row of an earlier result. `Run` groups its items by
  the parents' `time`, since a call's states must have one shape; an
  autoregressive search scores prefixes of one length per round, so it makes
  one call, while a CTC or transducer round may make several. Each group's
  input is gathered by copying the parents' rows. The result holds one output
  set per group and maps an item to its group and row.
- **Memory.** A node keeps its whole group's output alive, as a recurrent
  result does, and a row's size grows with `time`, so `ItemBytes` is an
  estimate at a configured typical length (`"typical-length"`, default 64).

## Cross-tokenizer LMs

A large LM usually has its own subword vocabulary. Its score can still be
applied inside the search by telescoping over words: when a hypothesis
completes a word (its next recognizer token starts a new one, or the
hypothesis ends), score the completed word's pieces in the LM's own
tokenization and add them then. The sum over a finished hypothesis is exactly
the LM's score of its text; mid-word hypotheses compete without the pending
word's score. This is the existing character-scorer shape with words as the
unit: the scorer needs each hypothesis's completed text, the LM's tokenizer
at run time, and one LM call per completed word that may span several LM
tokens. Not built here.

## Test plan

- Unit: a fake `RecurrentLmStep` is already how the scorer is tested; the new
  step is tested through a small transformer LM graph built by a script at
  test time (no model is committed): scores of a sentence scored unit by unit
  equal the scores of the same model run on the whole sentence, a shared
  prefix is computed once, mixed-length parents in one call give the same
  scores as separate calls, and all nodes are freed at the end.

## Open questions

- **Device residency.** The recurrent step keeps states on the GPU and
  gathers there; the first version gathers on the host.
- **Padding against grouping.** With a length input and an attention mask a
  graph could take parents of different lengths in one call. Grouping needs
  nothing from the graph and is exact; which is faster for CTC searches is
  unmeasured.
- **Cost model.** `max-batch-mb` assumes a constant item size.
