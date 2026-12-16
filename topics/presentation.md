# Post-ASR Presentation Restoration (`OfflinePresentation`)

> User and integration guide for declarative post-ASR transcript formatting
> (Unicode/script normalization, style gating, and optional ONNX token
> classification for casing and punctuation) via CLI, C++, C API, and Rust.

Topic: `presentation`

## How this relates to existing post-processing in `sherpa-onnx`

`sherpa-onnx` already includes several single-purpose post-processing hooks:

- **OpenFst ITN (`--rule-fsts`, `--rule-fars`):** WFST inverse text
  normalization (numbers, dates, units).
- **`HomophoneReplacer` (`--hr-*`):** FST + lexicon homophone substitution.
- **`OfflinePunctuation` (`ct-transformer`) & `OnlinePunctuation`:** fixed
  punctuation-only models.
- **`OfflineDiacritization` (`CATT`):** standalone Arabic diacritization.

`OfflinePresentation` complements these with a **zero-new-dependency**
(ONNX Runtime, `utf8proc`, `nlohmann/json`, `UnigramTokenizer`) declarative
pipeline (`present.json`) for recognizers that emit monocase, unpunctuated,
or script-variant transcripts (e.g. CTC / Zipformer / FastConformer /
w2v-BERT / omniASR models). It runs strictly after ASR, leaves raw `text`
untouched for scoring or raw-text MT, and writes formatted `display_text`.

## CLI usage

### Integrated into offline ASR (`--presentation-config`)

`OfflineRecognizerConfig` registers `--presentation-config`,
`--presentation-num-threads`, and `--presentation-provider`, so
`sherpa-onnx-offline`, `sherpa-onnx-offline-parallel`, and
`sherpa-onnx-vad-with-offline-asr` all support it directly:

```bash
./bin/sherpa-onnx-offline \
  --tokens=tokens.txt \
  --encoder=encoder.int8.onnx \
  --decoder=decoder.onnx \
  --joiner=joiner.int8.onnx \
  --presentation-config=./punct-case/present.json \
  --presentation-num-threads=1 \
  test.wav
```

When `--presentation-config` is set, `OfflineRecognitionResult::AsJsonString()`
includes `"display_text"` alongside the unchanged raw `"text"` field. When
unset, there is zero overhead and JSON output is unchanged.

### Standalone CLI (`sherpa-onnx-offline-present`)

Run the exact same `present.json` independently on raw text or as a JSONL
stream filter:

```bash
# Single transcript argument:
./bin/sherpa-onnx-offline-present \
  --presentation-config=./punct-case/present.json \
  "VĂN HOÀ VÀ BỘ LẠC"

# Plain text, one utterance per line from stdin:
./bin/sherpa-onnx-offline-present \
  --presentation-config=./punct-case/present.json < transcripts.txt

# JSONL stream filter (adds "display_text" to each object with "text"):
./bin/sherpa-onnx-offline-present --jsonl \
  --presentation-config=./punct-case/present.json \
  --num-threads=1 < decodes.jsonl

# Training-data preprocessing (runs pre-tagger rules and emits exact tagger
# units, gaps, input_ids, word_ids as JSON; works even without an ONNX model,
# guaranteeing zero train/serve skew with C++ serving):
./bin/sherpa-onnx-offline-present --tokenize \
  --presentation-config=./punct-case/present.json < raw_transcripts.txt
```

## API usage (C++, C API, Rust)

### Rust (`sherpa-onnx` crate)

```rust
use sherpa_onnx::{OfflinePresentation, OfflinePresentationConfig};

let config = OfflinePresentationConfig {
    config_path: Some("./punct-case/present.json".into()),
    num_threads: 1,
    provider: Some("cpu".into()),
    debug: false,
};
let presenter = OfflinePresentation::create(&config)
    .expect("create OfflinePresentation");
let display = presenter.present("VĂN HOÀ VÀ BỘ LẠC").unwrap();
```

### C API (`sherpa-onnx/c-api/c-api.h`)

```c
SherpaOnnxOfflinePresentationConfig cfg = {0};
cfg.config_path = "./punct-case/present.json";
cfg.num_threads = 1;
cfg.provider = "cpu";

const SherpaOnnxOfflinePresentation *pres =
    SherpaOnnxCreateOfflinePresentation(&cfg);
const char *display = SherpaOnnxOfflinePresentationPresent(pres, raw_text);
// use display ...
SherpaOnnxOfflinePresentationFreeText(display);
SherpaOnnxDestroyOfflinePresentation(pres);
```

### C++ (`sherpa-onnx/csrc/offline-presentation.h`)

```cpp
sherpa_onnx::OfflinePresentationConfig cfg("./punct-case/present.json");
sherpa_onnx::OfflinePresentation presenter(cfg);
std::string display = presenter.Present(raw_text);
```

## Configuration format (`present.json`)

Pass either a path to a JSON file or an **inline JSON object** (any value whose
first non-whitespace character is `{`) to `--presentation-config` /
`OfflinePresentationConfig::config_path`. All relative paths inside
`present.json` resolve against the directory containing `present.json` (or `.`
for inline JSON). JSON string values are preserved verbatim without
implicit normalization so exact codepoint sequences can be matched before NFC.

### Top-level keys

| Key | Type | Default | Description |
|---|---|---|---|
| `version` | int | `1` | Schema version (informational). |
| `lang` | string | `""` | Language tag (informational). |
| `steps` | array | — | Ordered pipeline of step objects (`type`: `"rules"`, `"style_gate"`, or `"tagger"`). Recommended. |
| `pre_rules`, `style_gate`, `tagger`, `post_rules` | — | — | Shorthand alternative to `steps` (`style_gate` defaults `true` in shorthand). |

### Step: `{"type": "rules", "rules": [...]}`

Each entry in `rules` has an `"op"` key plus op-specific options:

| `op` | Keys & defaults | Description |
|---|---|---|
| `nfc` | — | Unicode NFC normalization. |
| `collapse_whitespace` | — | Trim and collapse Unicode whitespace runs to single ASCII spaces. |
| `capture_style` | — | Snapshot transcript style (`upper`/`lower`/`mixed`/`caseless`, `marks`, `digits`) for later `lowercase_if_all_caps` and `style_gate`. |
| `lowercase_if_all_caps` | — | Lowercase the transcript only if the captured style is all-uppercase. |
| `lowercase`, `uppercase` | — | Unconditional Unicode case conversion. |
| `capitalize_first` | — | Uppercase the first character of the transcript if it is a lowercase letter. |
| `capitalize_sentences` | `terminators` (`".?!؟।॥…"`) | Opt-in sentence-initial capitalization: uppercase the first lowercase letter of the transcript and after any codepoint in `terminators`, leaving already-cased words intact (pairs cleanly with a mark-only tagger). |
| `replace` | `from`, `to`, `boundary` (`"none"`), `not_preceded_by` (`""`), `not_followed_by` (`""`), `repeat` (`false`) | Literal replacement. `boundary` is `"none"`, `"space"`, `"space_start"`, `"space_end"`, `"word"`, `"word_start"`, or `"word_end"`. Lookaround sets accept `a-b` ranges (e.g. `"\u0EC8-\u0ECB"`). `repeat: true` iterates to fixed point. |
| `replace_table` | `pairs` (`[[from, to], ...]`), `longest_first` (`true`), plus all `replace` keys | Single-pass leftmost-longest literal replacement over a table of pairs. |
| `word_lexicon` | `script_range` (`[lo, hi]`), `ignore_chars` (`""`), `prefix_replace_len` (`0`), `file` or inline `exact` + `prefixes` | Exact and longest-prefix word replacement over a Unicode script block (e.g. Sinhala `අයි`/`අවු` → `ඓ`/`ඖ` while preserving ZWJ). |
| `junction_joiner` | `script_range` (`[lo, hi]`), `trigger`, `joiner`, `following`, `exclude_preceding` (`""`), `exceptions_file` or `exceptions`, `prefix_min_tail` (`3`) | Rule + exception-lexicon joiner restoration (e.g. Sinhala ZWJ conjuncts). |

### Step: `{"type": "style_gate"}` *(optional)*

Per-utterance guard that stops the remaining steps when the transcript is
already formatted (`mixed` letter case, or contains any Unicode `P*`
punctuation other than word-internal `'`, `’`, `-`, `‐`). Useful when one
`present.json` is shared across both formatted and featureless recognizers (or
a recognizer that punctuates only some utterances).

| Key | Type | Default | Description |
|---|---|---|---|
| `source` | string | `"initial"` | `"initial"` checks the `capture_style` snapshot; `"current"` classifies the current text. |

### Step: `{"type": "tagger", ...}`

Runs an ONNX token classifier over words and applies per-word output actions.

**How units and subwords are defined:**
- Taggers use Hugging Face Unigram SentencePiece (`tokenizer.json`, Metaspace
  `▁` U+2581 convention).
- `"unit": "whitespace"` (default, with `"input": "text"`): a unit is a
  non-empty run separated by Unicode whitespace (after optional
  `lowercase_input`); units are joined with single ASCII spaces.
- `"unit": "cjk_char"`: splits CJK/Japanese/Thai/Lao/Khmer/Myanmar/Tibetan
  characters into individual units while keeping Latin/digit runs as whole
  words, and preserves original inter-unit whitespace (no spurious spaces
  inserted between Hanzi/kana).
- `"unit": "char"`: every non-whitespace Unicode codepoint is a unit,
  preserving original inter-unit whitespace.
- `"unit": "subword"`: native tokenizer mode — runs `UnigramTokenizer` once and
  applies head actions directly to each subword piece, preserving spaces only
  at original whitespace-word boundaries.
- `"input": "asr_tokens"`: uses the recognizer's token list (falling back to
  text if empty). Set `"join_with": ""` if ASR tokens already encode word
  boundaries or come from a character-level Chinese/Japanese model.
- For multi-subword units (`whitespace`, `cjk_char`, `char`, `asr_tokens`),
  each unit is encoded with `UnigramTokenizer::EncodeWords` and
  `subword_position` (`"first"` or `"last"`) selects which subword's logits
  drive that unit's action.

By default (`piece_words: 0`), utterances fitting within `max_subwords` run in
a single pass; longer inputs start at `init_subwords` (`0` = use full
`max_subwords`), emit through the last word whose winning action has
`"sentence_end": true` and restart the next chunk there, doubling the window up
to `max_subwords` if no `sentence_end` appeared.

| Key | Type | Default | Description |
|---|---|---|---|
| `model` | string | `tagger.int8.onnx` else `tagger.onnx` | ONNX model path relative to `present.json` (alias: `onnx`). |
| `tokenizer` | string | `tokenizer/tokenizer.json` | Hugging Face Unigram `tokenizer.json` file or directory. |
| `pieces` | string | `pieces.json` next to model | Optional trimmed-vocab ID list; no remap if absent. |
| `max_subwords` | int | `512` | Maximum subwords per forward pass (`0` = unbounded). |
| `init_subwords` | int | `0` | Initial chunk window for long inputs (`0` = use full `max_subwords`). |
| `piece_words` | int | `0` | `0` = no word cap (subword-budgeted); `>0` forces legacy fixed word-count tiling. |
| `strip_format_chars` | bool | `true` | Strip Unicode `Cf` characters (e.g. ZWJ) on tokenizer input while preserving them in output words. |
| `lowercase_input` | bool | `true` | Lowercase text before splitting into words. |
| `subword_position` | string | `"first"` | Default subword to read per word (`"first"` or `"last"`), overridable per head. |
| `input` | string | `"text"` | `"text"` (split text by `unit`) or `"asr_tokens"` (use recognizer token list). |
| `unit` | string | `"whitespace"` | Taggable unit: `"whitespace"`, `"cjk_char"` (splits CJK/no-space scripts per char, keeps Latin words), `"char"`, or `"subword"` (native `UnigramTokenizer` pieces). |
| `join_with` | string | *(auto)* | Optional output separator override (e.g. `""` for char-level CJK `asr_tokens`). Default: `" "` for `whitespace`/`asr_tokens`, original inter-unit gaps for `cjk_char`/`char`/`subword`. |
| `fallback_capitalize_first` | bool | `true` | Capitalize first letter if no ONNX model file is present. |
| `heads` | array | *(see below)* | Recommended output-head action specs (supports 1-head mark-only, 1-head case-only, joint, or multi-head models). |
| `case_labels`, `mark_labels`, `mark_glyphs` | — | `["lower","capitalized","upper"]`, `["",",",".","?","!",":"]`, `{}` | Legacy 2-head shorthand (used only when `heads` is omitted; auto-marks `.`, `?`, `!` as `sentence_end: true`). |

### Subconfig: `tagger.heads[]` and `actions[]`

Each element of `heads` maps one ONNX output tensor (`[1, T, K]`) to word
actions. Multiple heads compose in order: prefixes concatenate, the last
non-`keep` case wins (omitting `case` preserves existing casing), and suffixes
concatenate.

| Key | Type | Default | Description |
|---|---|---|---|
| `output` | string | `""` | ONNX output tensor name (alias: `name`). Empty uses positional `index`. |
| `index` | int | array index | Positional ONNX output index (`0, 1, ...`). |
| `subword_position` | string | tagger default (`"first"`) | `"first"` or `"last"` (e.g. `"last"` for causal encoders). |
| `actions` | array | *(required)* | Array of `K` action objects (or bare string shorthand = `{"suffix": "..."}`). |

Each `actions[class_id]` object:

| Key | Type | Default | Description |
|---|---|---|---|
| `prefix` | string | `""` | Text prepended before the word (e.g. `"¿"`, `"¡"`). |
| `case` | string | `""` (`"keep"`) | `"keep"` (no-op), `"lower"`, `"capitalized"` (alias `"cap"`), or `"upper"`. |
| `suffix` | string | `""` | Text appended after the word (e.g. `","`, `"."`, `"،"`, `"؟"`, `"।"`). |
| `sentence_end` | bool | `false` | Marks this class as a full stop for chunk re-anchoring on long inputs. |

### Step: Built-in `sherpa-onnx` postprocessors

Existing `sherpa-onnx` postprocessors can also be invoked as composable
`steps[]` entries (obeying `style_gate` and resolving all paths relative to
`present.json` or `.` for inline JSON):

| Step `type` | Keys & defaults | Invokes |
|---|---|---|
| `rule_fsts` | `fsts` (string or array), `fars` (string or array) | OpenFst ITN (`kaldifst::TextNormalizer`), in listed order. |
| `homophone_replacer` | `lexicon` (string), `rule_fsts` (string or array) | `HomophoneReplacer::Apply()`. |
| `offline_punctuation` | `ct_transformer` (alias `model`), `num_threads` *(inherits)*, `provider` *(inherits)* | `OfflinePunctuation::AddPunctuation()`. |
| `offline_diacritization` | `catt_encoder`, `catt_decoder`, `num_threads` *(inherits)*, `provider` *(inherits)* | `OfflineDiacritization::AddDiacritics()`. |

### Example: Vietnamese (`present.json`)

```json
{
  "version": 1,
  "lang": "vi",
  "steps": [
    {
      "type": "rules",
      "rules": [
        {"op": "nfc"},
        {"op": "collapse_whitespace"},
        {"op": "capture_style"},
        {"op": "lowercase_if_all_caps"},
        {
          "op": "replace_table",
          "boundary": "space_end",
          "pairs": [
            ["oà", "òa"], ["oá", "óa"], ["oã", "õa"], ["oả", "ỏa"], ["oạ", "ọa"],
            ["oè", "òe"], ["oé", "óe"], ["oẽ", "õe"], ["oẻ", "ỏe"], ["oẹ", "ọe"]
          ]
        },
        {
          "op": "replace_table",
          "boundary": "space_end",
          "not_preceded_by": "q",
          "pairs": [
            ["uỳ", "ùy"], ["uý", "úy"], ["uỹ", "ũy"], ["uỷ", "ủy"], ["uỵ", "ụy"]
          ]
        }
      ]
    },
    {"type": "style_gate"},
    {
      "type": "tagger",
      "model": "tagger.int8.onnx",
      "tokenizer": "tokenizer/tokenizer.json",
      "pieces": "pieces.json",
      "max_subwords": 512,
      "strip_format_chars": true,
      "lowercase_input": true,
      "heads": [
        {
          "output": "case_logits",
          "actions": [
            {"case": "lower"},
            {"case": "capitalized"},
            {"case": "upper"}
          ]
        },
        {
          "output": "mark_logits",
          "actions": [
            {},
            {"suffix": ","},
            {"suffix": ".", "sentence_end": true},
            {"suffix": "?", "sentence_end": true},
            {"suffix": "!", "sentence_end": true},
            {"suffix": ":"}
          ]
        }
      ]
    }
  ]
}
```

For languages without a trained tagger, replace the `"tagger"` step with
`{"type": "rules", "rules": [{"op": "capitalize_first"}]}`.

## Tagger training, export, and runtime footprint

- **Architecture:** A 4–6 layer encoder initialized from a multilingual
  SentencePiece Unigram backbone (such as `intfloat/multilingual-e5-small`
  6 layers or `FacebookAI/xlm-roberta-base` 4 layers) with two linear token
  classification heads:
  - `case_logits`: `[batch, seq_len, 3]` (`lower`, `capitalized`, `upper`)
  - `mark_logits`: `[batch, seq_len, 6]` (`""`, `","`, `"."`, `"?"`, `"!"`, `":"`)
  Labels are supervised on the first subword of each word (or last subword for
  causal backbones, configured via `"subword_position": "last"`).
- **Training data & cost:** Clean, properly cased/punctuated target-language
  text (Wikipedia, news, clean transcripts) stripped to the recognizer's word
  surface form (lowercase, no punctuation, `Cf` characters stripped). Typically
  50k–500k sentences for 1–3 epochs trains in tens of minutes on a single GPU.
- **Train/serve-matched preprocessing (`--tokenize`):** To guarantee training
  splits and token IDs match C++ serving bit-for-bit (including pre-tagger
  `rules`, `unit` splitting such as `cjk_char`/`subword`, `strip_format_chars`,
  `UnigramTokenizer`, and optional `pieces.json` remap), pipe raw text or JSONL
  through `sherpa-onnx-offline-present --tokenize --presentation-config=present.json`
  (works even before an ONNX `model` file exists). Each output JSON object
  contains `text`, `units`, `gaps`, `input_ids`, `word_ids`, and
  `skipped_by_gate`.
- **Trimming & quantization:** Trim the multilingual embedding table to the
  active subwords observed in the target language and write the kept original
  vocab IDs to `pieces.json`, then apply dynamic int8 quantization to export
  `tagger.int8.onnx`. Typical bundle sizes:
  - **11–18 MB** (`tagger.int8.onnx`) for a 6-layer `multilingual-e5-small`
    tagger with a language-trimmed vocabulary (e.g. `lo` 12 MB, `si` 12 MB,
    `ar` 15 MB, `bn` 16 MB, `sq`/`vi` 17 MB).
  - **~50 MB** for a 4-layer `xlm-roberta-base` tagger with a wider
    multi-script vocabulary (e.g. `sr` Cyrillic + Latin).
- **Runtime footprint (RTF & memory):** Running on CPU at 1–2 threads, a
  trimmed int8 tagger takes only a few milliseconds per utterance
  (**RTF << 0.01**, negligible next to ASR encoding/decoding) and uses modest
  RAM (~30–80 MB). Long transcripts are tiled into non-overlapping chunks of up
  to `max_subwords` (default 512) complete words so memory stays bounded.
