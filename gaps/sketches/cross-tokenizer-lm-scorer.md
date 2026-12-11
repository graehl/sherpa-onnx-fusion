# A neural LM scorer with its own subword vocabulary

**Opened:** 2026-12-11 (graehl)  
**Contributing-model:** fable-5.2  
**Status:** sketch; nothing built

## Context

The neural scorers take the recognizer's tokens or characters as their
units. Both extend a prefix at the cost of one model step, not of the whole
prefix (graehl, 2026-12-11: this is the intent), in
`sherpa-onnx/csrc/recurrent-lm-scorer.cc`:

- `Node` (lines 27-42) keeps `result` and `item`: its row of the step that
  computed it, which holds the state after its last unit and the next-unit
  log probabilities. Hypotheses with a common prefix refer to one node.
- `Compute` (lines 255-290) runs one model step for all nodes a call needs,
  each from its parent's row (`parents[i] = {parent->result, parent->item}`),
  then drops each node's reference to its parent.
- A node is freed when no hypothesis and no uncomputed successor refers to
  it, and a step's result when none of its nodes remains.

`onnx-rnn` does this for a constant-size state (LSTM, GRU, gated linear
attention) and `onnx-kv` for a transformer LM's growing key-value cache
(`topics/beam-search-and-scorer-fusion.md` § Scorer types).

A large LM usually has its own subword vocabulary, which is neither the
recognizer's tokens nor characters. No scorer here takes one. The recorded
preference under a subword recognizer is an LM over the recognizer's own
tokens ([word LM remaining cost](word-lm-remaining-cost.md), graehl,
2026-11-15), which needs none of this; the sketch is for an LM that cannot
be retrained on those tokens.

## Goal

Fuse, during the search, an LM whose units are its own subwords, with the
prefix sharing and release the token and character scorers have.

## Design

Telescope over words. When a hypothesis completes a word (its next
recognizer token starts a new one, or the hypothesis ends), score the
completed word's pieces in the LM's own tokenization and add them then. The
sum over a finished hypothesis is exactly the LM's score of its text;
mid-word hypotheses compete without the pending word's score.

This is the character scorer's shape with words as the unit, as the `kenlm`
scorer's `"words": true` mode is. The scorer needs each hypothesis's
completed text, the LM's tokenizer at run time, and a chain of nodes per
completed word, since a word may span several LM units. The node machinery
and both step backends apply unchanged below that.

## Open questions

- **The pending word.** A hypothesis in the middle of a long word carries no
  LM score for it, so pruning between word boundaries sees less than the
  final ranking will; the remaining-cost sketch linked above is the same
  problem for the n-gram word scorer.
- **Tokenizer at run time.** A SentencePiece or byte-pair model must be
  loaded and applied per word; whether leading-space handling matches the
  LM's training text decides whether the telescoped sum is exact.
- **Steps per round.** A round whose hypotheses complete words of different
  piece counts needs several model steps before its scores are known.
