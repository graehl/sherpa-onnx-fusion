# Post-EOS continuation (quasi-beam) and speech-duration token bounds

**Opened:** 2026-12-09 (graehl)  
**Contributing-model:** 4-neon  
**Status:** sketch

## Context

In `AutoregressiveBeamSearch` (`sherpa-onnx/csrc/autoregressive-beam-search.cc`),
finished hypotheses (`<eos>`) currently compete inside the same `width_`-slot
`beam` vector. At `width_ == 1` (`--decoding-method=prefix_beam_search
--max-active-paths=1` + external LM, which runs at 1× greedy decoder RTF), the
first step where `<eos>` outscores every continuation terminates immediately.

With `length_bonus == 0` (and standard non-positive LM log-probs), stopping on
the first top-ranked `<eos>` is already optimal. With `length_bonus > 0` (e.g.
Canary's `0.4`–`0.6`), a continuation can overtake an early `<eos>` within a few
steps; tracking `best_finished` outside `beam` gives a quasi-beam at `width_ == 1`
decoder cost and zero extra KV caches.

Separately, per-model `max_tokens_per_second` caps currently multiply raw clip
duration (including long silence or background-noise intervals) and have no
symmetric lower bound (`min_tokens`) to distinguish a premature mid-utterance
`<eos>` from a normal end-of-utterance `<eos>`.

## Design

### 1. Post-EOS continuation in `AutoregressiveBeamSearch`

Strictly gated behind default-off `FusionConfig` options (zero extra bookkeeping
and identical behavior when `--eos-continue-steps=0`):

- `--eos-continue-steps` (`int32_t`, default `0`): max extra active steps allowed
  while `best_finished` leads `beam.front()`.
- `--eos-continue-margin` (`float`, default `0.0f`, `<= 0` disabled): tunable
  aggressive early stop — terminate immediately once
  `best_finished.score - beam.front().score > margin` (tighter than an admissible
  `K_rem * length_bonus` bound, which assumes \(\log P = 0\) per future token and
  wastes RTF / risks hallucination tails).

Mechanics when `eos_continue_steps > 0`:

1. **Separate `best_finished` from `beam`:**
   - `beam` holds only active (unfinished) hypotheses; `<eos>` candidates update
     `best_finished` if their final-scored score beats the current
     `best_finished`.
   - `best_finished.node` stays `pinned = true` in `ScoredPrefixTrie` until
     superseded (then unpinned + `ReleaseIfUnused`) or decode finishes.
   - Works identically for `width_ == 1` (1 KV cache, 1× decoder RTF) and
     `width_ > 1` (prevents finished hypotheses from starving active beam slots).
2. **Countdown and early-stop reset policy:**
   - When `best_finished` exists and `best_finished.score > beam.front().score`:
     - If `eos_continue_margin > 0` and
       `best_finished.score - beam.front().score > eos_continue_margin`, stop.
     - If `step >= min_tokens` (from speech-duration bounds below), increment
       `trailing_steps`; stop once `trailing_steps >= eos_continue_steps`.
     - While `step < min_tokens` (output is still shorter than expected for the
       live speech duration), do not burn `trailing_steps` on an early `<eos>`
       (still subject to `eos_continue_margin` and `max_tokens`), so an early
       stop during active speech is not hard-capped to `K` steps.
   - When `beam.front().score >= best_finished.score`: reset `trailing_steps = 0`
     (the continuation genuinely recovered). Total decode length remains strictly
     bounded by `max_tokens`.
3. **Final selection:**
   - Whenever `best_finished` exists at termination (including when `max_tokens`
     is reached), return `best_finished` — never an unfinished post-EOS
     hallucination tail that only beat `best_finished` on `length_bonus` without
     producing a higher-scoring `<eos>`.
   - Only fall back to `beam.front()` if no `<eos>` was ever produced.

### 2. Live speech duration & safe `[min_tokens, max_tokens]` config/JSON

A shared, model-agnostic config option (usable from CLI, C/C++ API, and runner
JSON) specifying safe token bounds as a function of estimated live speech
duration (`speech_seconds`), after excising silence / stationary background-noise
intervals longer than `min_silence_seconds` (default `0.5` s).

#### JSON schema (`--speech-token-bounds` JSON string or `@path.json`)

```json
{
  "min_silence_seconds": 0.5,
  "min_tokens_per_second": 0.0,
  "min_tokens_floor": 0,
  "max_tokens_per_second": 0.0,
  "max_tokens_pad": 8,
  "noise_margin_db": 6.0,
  "min_rms_dbfs": -50.0,
  "frame_ms": 20
}
```

- `min_silence_seconds` (default `0.5`): contiguous non-speech intervals strictly
  longer than this are subtracted from clip duration; shorter pauses (inter-word
  gaps) stay counted as live speech.
- `min_tokens_per_second` (default `0.0`) & `min_tokens_floor` (default `0`):
  default `0` because an audio segment may contain no speech (or non-speech
  audio); opt-in when callers want early-EOS protection during active speech:
  \[
  \text{min\_tokens} =
  \begin{cases}
    0 & \text{if } \text{speech\_seconds} = 0, \\
    \max(\text{min\_tokens\_floor}, \lfloor \text{speech\_seconds} \cdot \text{min\_tokens\_per\_second} \rfloor) & \text{otherwise.}
  \end{cases}
  \]
- `max_tokens_per_second` (expected in model config/cards, recorded or computed
  from training/tokenizer statistics; if missing/unset, falls back to a very
  large safe ceiling, e.g. `model_max_ctx`) & `max_tokens_pad` (default `8`):
  \[
  \text{max\_tokens} = \min\!\big(\text{model\_max\_ctx},\; \lceil \text{speech\_seconds} \cdot \text{max\_tokens\_per\_second} \rceil + \text{max\_tokens\_pad}\big).
  \]
  Model-family configs/cards should record empirically computed rates matching
  tokenizer granularity (e.g. ~12–20 max tok/s for BPE models like Canary and
  Whisper; ~3–5× higher for character-level models like OmniASR-LLM).
- `noise_margin_db` / `min_rms_dbfs` / `frame_ms`: lightweight frame-energy
  speech activity estimator (adaptive noise floor from low-percentile frame
  energy + margin, with hangover) operating directly on PCM or fbank frames
  without requiring an external VAD model.
- **External VAD override:** if a caller already ran Silero/TEN VAD (e.g. in
  `lwpa`), allow passing per-stream `speech_seconds` via
  `OfflineStream::SetOption("speech_seconds", ...)` to bypass the built-in
  estimator.

#### Plumbing into `AutoregressiveDecodeParams`

- Add `int32_t min_tokens = 0;` alongside existing `int32_t max_tokens = 0;` in
  `AutoregressiveDecodeParams`.
- Each AED recognizer (`Whisper`, `Canary`, `Cohere`, `OmniASR-LLM`) computes
  `(min_tokens, max_tokens)` once per stream from `speech_seconds` and
  `SpeechTokenBoundsConfig` before calling `AutoregressiveBeamSearch::Decode`.
- Replaces raw-duration `max_tokens_per_second` over-allocation on clips with
  long silence while keeping full backward compatibility when
  `--speech-token-bounds` is unset.

## Validation plan (when implemented)

1. Unit tests in `autoregressive-beam-search-test`:
   - `eos_continue_steps == 0` reproduces exact legacy termination.
   - `width == 1` + `length_bonus > 0` + `eos_continue_steps > 0` recovers a
     higher-scoring post-EOS continuation and returns `best_finished` when
     `max_tokens` is hit without a new `<eos>`.
   - `eos_continue_margin` stops early before `K` steps when the active prefix
     falls behind by `> margin`.
   - `min_tokens` prevents burning `K` on an early `<eos>` while `step < min_tokens`.
2. Unit tests for `EstimateSpeechSeconds`:
   - Pure silence / stationary noise → `0.0 s` (`min_tokens == 0`).
   - Speech + `0.3 s` pause + speech → full duration preserved (`<= 0.5 s`).
   - Speech + `2.0 s` silence/noise + speech → `2.0 s` excised.
3. Live FLEURS val check on Canary (`cs`, `da`) and OmniASR-LLM (`ur`) at
   `width == 1` + GLA comparing ER3 and RTF with and without post-EOS
   continuation.

## Related

- `gaps/sketches/shared-autoregressive-beam-search.md`
- `sherpa-onnx/csrc/autoregressive-beam-search.{h,cc}`
- `sherpa-onnx/csrc/fusion-config.{h,cc}`
- Orthogonal speedup for `width_ > 1`: batching `AutoregressiveStepper::Step`
  across `B` active beams (`[B, 1]`/`[B, 2]`) to amortize decoder weight reads.
