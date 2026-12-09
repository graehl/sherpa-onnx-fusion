# Post-ASR presentation restoration (`--presentation-config`)

> Proposed upstream issue framing and design for optional, zero-new-dependency
> declarative post-ASR text postprocessing and presentation restoration.
> Companion sketch: [gaps/sketches/presentation-restoration.md](../gaps/sketches/presentation-restoration.md).

Topic: presentation-restoration

## Proposed upstream issue (verbatim)

**Title:** Proposal: Optional declarative post-ASR text postprocessing / presentation restoration (`--presentation-config`)

**Problem / Motivation:**
- Many compact CTC and transducer recognizers (w2v-BERT CTC, omniASR-CTC, FastConformer, Zipformer) emit monocase and/or unpunctuated text, or need lightweight script-specific codepoint/display rewrites.
- `sherpa-onnx` already ships OpenFst ITN (`rule_fsts`/`rule_fars`), `OfflinePunctuation` (`ct-transformer`), and `HomophoneReplacer`, but each is a rigid single-purpose hook, and WFSTs are awkward for general Unicode/casing/script rewrites or learned casing+punctuation tagging.
- Apps that embed `sherpa-onnx` directly (Android/mobile/edge apps without a Python or separate wrapper layer) need this to run natively inside `sherpa-onnx` with zero new dependencies.

**Proposed design (zero new dependencies — reuses ORT, `ssentencepiece`, `nlohmann/json`):**
- An optional post-decode config (e.g., `--presentation-config=<dir>/present.json` on `OfflineRecognizerConfig`, plus a standalone CLI entrypoint like `sherpa-onnx-offline-present`) that populates `display_text` (or post-processed text) while keeping raw `text` intact.
- `present.json` runs a fixed 4-stage pipeline:
  1. **`pre_rules`** (always runs): deterministic declarative rewrites — Unicode NFC + whitespace collapse, conditional all-caps lowercasing (for all-caps recognizers), and ordered per-language script/spelling projections (e.g., Vietnamese tone placement, Lao/Tamil encoding normalization, Sinhala ZWJ conjuncts).
  2. **Style gate**: inspects the transcript after `pre_rules`; if the recognizer already produced mixed case or sentence punctuation, skips stage 3 so a recognizer's own formatting is preserved.
  3. **`tagger` (optional ONNX token classifier)**: runs on whitespace-split words (chunked by word/subword cap) using `sentencepiece.model` + optional trimmed-vocab `pieces.json` remap.
     - *Interaction with `pre_rules`:* optionally strips invisible Unicode format characters (`Cf`, e.g., Sinhala ZWJ added in `pre_rules`) from the tokenizer input while preserving the original word string on output.
     - *Word-level action:* reads the first subword (or last subword via optional per-head `subword_position: "first" | "last"`, default `"first"`, so causal/left-to-right taggers are also supported) of each word from the model's label heads (e.g. `case_logits`, `mark_logits`) and applies `{prefix, case, suffix}` to that word's span (covering casing transforms, trailing/leading or multi-character punctuation, and per-language glyph maps such as Arabic `،` / `؟`), then rejoins with spaces.
     - When no tagger is configured, falls back to optional simple capitalization (e.g., capitalize first letter).
  4. **`post_rules`** (optional): deterministic declarative rewrites on the rejoined string.
- Roughly ~250 LOC of C++ alongside `offline-punctuation-ct-transformer-impl.h`, off by default when unset.

**Questions for maintainer:**
1. Would you welcome this as an optional post-decode hook on `OfflineRecognizerConfig` (and standalone CLI), or prefer it strictly as a standalone post-processor class (like `OfflinePunctuation`)?
2. Should it write a separate `display_text` field on `OfflineRecognizerResult` or transform `text` in place when enabled?

## Follow-up refinement (posted on #4444)

Instead of a fixed 4-stage order (`pre_rules` → style gate → `tagger` → `post_rules`), `present.json` can declare an **ordered `steps` list** of composable stages (`"rules"`, `"style_gate"`, `"tagger"`), where `"tagger"` supports either:
- `input: "text"` (re-tokenizes via `sentencepiece.model` + optional `pieces.json` remap — recognizer-agnostic and works in standalone CLI), or
- `input: "asr_tokens"` (feeds the recognizer's own token IDs directly from `OfflineRecognizerResult`, skipping re-tokenization when a tagger is trained specifically for one recognizer to restore missing features).

This covers both `[rules, style_gate, tagger(text), rules]` and recognizer-coupled pipelines like `[tagger(asr_tokens), rules]` in one simpler schema.

## Implementation notes (for PR)

- **No normalization on JSON string values:** `nlohmann::json` preserves UTF-8 strings (and `\uXXXX` escapes) verbatim without NFC/NFKC/NFD normalization; keep it that way so `replace` rules can match and emit exact codepoint sequences (combining-mark order, compatibility forms, ZWJ, etc.) before or without NFC.
- **Boundary-anchored literal replaces (no regex dependency):** `sherpa-onnx` has no Unicode regex engine (`re2`/`pcre`/`icu`), and `std::regex` is not codepoint-aware. Support optional boundary anchors on literal `replace` rules (`word_start`, `word_end` = bounded by start/end of sequence, whitespace, or punctuation; `subword_start`, `subword_end`) so cases like Greek final sigma (`σ` → `ς` at `word_end`) work in ~20 LOC of plain UTF-8 C++ without pulling in a regex engine.
