---
slug: long-audio-regime-presets
noticed: 2026-12-10
where: offline-encoder-window, offline-stream-encoder, OfflineRecognizer* (EncodeStreams / DecodeStreams), sherpa-onnx-offline-parallel
---

# Long-audio regimes as tuned presets: pause pieces, pause-anchored windows, seam diagnostics

**Contributing-model:** fable-5.2

## Intended outcome

User-directed (graehl, 2026-12-10): how a recognizer handles audio longer
than its model likes is chosen per condition (model, language, device) by
a sweep, and every choice the sweep covers is a prefab option here, tuned
automatically as far as possible, rather than a script wrapped around the
recognizer.

Today the fork offers one regime: overlapping windows, blended, then one
search ([chunked encoding](../../topics/chunked-encoding.md)). The other
regime that wins in practice, cutting at pauses and recognizing each piece
separately, exists only as a script in `~/draft`
(`scripts/asr_pause_sweep.py`, which writes each piece to a wav file).
The measurements below say neither regime is right everywhere, and that
the window regime's seam is where it loses.

## Evidence so far

36 Earnings-22 chains of 55 to 63 s, int8 ONNX, CPU (`~/draft`
`research/speech-recognition/papers/encoder-stitching/sections/_90-work-plan.qmd`;
receipts `/local/graehl/trtllm-speculative/asr-poc-work/pause-sweep-smoke-v{1,2}/`).
WER, with the paired 95% interval of the difference from the whole clip:

| arm | Cohere-nano (attention decoder) | Parakeet-ultra (transducer) |
|---|---|---|
| whole clip | 20.52 | 12.15 |
| pause pieces, 8 to 12 s | 11.37 (−9.15) | 13.82 (+1.68) |
| pause pieces, 30 to 45 s | 10.69 (−9.83, −14.76 to −5.28) | 12.03 (−0.12, −0.62 to +0.38) |
| stitched windows, 10 / 15 / 20 s | not supported | +4.17 / +1.12 / +0.80 |

Intervals are given where the source table has them.

Earlier, on Lao w2v-BERT CTC with a fixed 10 s LiteRT graph, the default
windows cost nothing measurable (the topic's § Evidence). A CTC model's
windows are joined as distributions; a transducer's as hidden states.

## Priority and what the accelerator needs (graehl, 2026-12-11)

`~/draft`'s deployment rules now make the regime a per-model test
(`research/speech-recognition/_PROGRAM/deployment.md` § encoder window
cap): try silence-cut and fixed-width windows, and independent pieces
against stitched encodings, and ship the most accurate once the phone
budget of RTF 0.3 is met. Windows cut at silences are expected to win
more often, and attention-decoder and raw-sample models are the ones for
which independent pieces are expected to beat stitching. The fork can run
only the fixed-width stitched arm today, so facilities 1 (independent
pieces, joined) and 2 (pause-anchored windows) block that test for every
published model and come first.

A Tensor TPU graph has one fixed length, and each length costs about
1.2 GB of device memory whatever its duration (`~/draft`
`topics/google-tensor-tpu.md`), so a model ships few lengths:

1. the longest length the model handles well encoded whole;
2. about the 90th percentile of the widths the silence-cut schedule
   produces; a wider window or piece runs in the longest graph, padded;
3. a short-utterance length of 8 to 12 s when 2 does not cover it.

So that these can be chosen, facility 5's report should include the
distribution of piece and window lengths a schedule produced, and
facilities 1 and 2 should accept the compiled lengths, placing
`max-seconds` at one of them and preferring a cut that lets a piece fit
the next shorter graph when two pauses are otherwise equally good.

## Planned facilities

Each is off by default, so a run with none of these options is unchanged.

### 1. Pause pieces inside the recognizer

`--segment.*`: split an utterance longer than the limit at pauses, encode
and search each piece as its own utterance, and join the results in order:
text with a space, token times offset by the piece's start. No audio is
dropped or added, unlike the voice-activity segmenter. This works for
every family, including attention encoder-decoders that have no window
support, because nothing below the recognizer changes.

Options, mirroring `SplitConfig` in the script:

| option | meaning |
|---|---|
| `--segment.min-seconds`, `--segment.max-seconds` | the bracket in which a cut is looked for; 0 for both turns it off |
| `--segment.min-pause` | least unvoiced run that counts as a confident pause (0.3) |
| `--segment.relaxed-min-pause` | shorter pause accepted when no confident one is in the bracket (0.15) |
| `--segment.ceiling-seconds` | longest piece the model decodes safely; a piece may run past `max-seconds` to a pause before it. 0: `max-seconds` |
| `--segment.forced-cut` | past the ceiling with no pause: `quietest` (cut at the quietest frame of the bracket) or `none` (leave the remainder whole) |

Where the pauses come from (graehl, 2026-12-11): spans supplied with the
stream, else a voice-activity model named in the recognizer's
configuration, else energy-based silence regions with no model, the
default. The options above place cuts within whatever silence is known.
[Silence-split recognition](silence-split-recognition.md) has the
sources, the span interface, the join, how pieces compose with windows,
batches, fusion and fixed-length graphs, and carrying LM state across a
brief pause. The energy source reads sample level
(`OfflineStream::FrameRmsDbfs`, kept for every stream), not filterbank
energy as first written here, so one detector serves filterbank and
waveform models ([raw-sample pause splits](raw-sample-pause-splits.md)).
Pieces of all utterances in a call batch together like utterances.

New files (`offline-pause-segmenter.{h,cc}`) hold the plan and the join;
the change sits in `OfflineRecognizer`, above the per-family
implementations.

### 2. Pause-anchored windows

`--encoder.window.max-seconds`: a window may be any length from `seconds`
to `max-seconds`, and a seam is put at a pause found in that range, instead
of `slack` moving an evenly spaced window by at most a second or so. An
utterance no longer than `max-seconds` is encoded whole. `~/draft`
`scripts/asr_chunked_encoding.py` `plan_aligned_windows` already has this
schedule for training, and reduces to `EvenWindowStarts` when the two
lengths are equal; the fork's schedule should take the same rule so that
training and inference see the same seams.

Windows of different lengths pad to the longest in a batch; with
`--encoder.lengths` they still land on few shapes. A fixed-shape LiteRT
graph cannot use this except by choosing among its signatures.

### 3. A seam chosen from the two windows' outputs

The join is geometric today: `center` weights by distance from the window
edge with `center-power` setting how sharp the crossfade is (0 uniform,
1 linear, large approaching `cut`), `context-frames` discards edge frames,
and `cut` switches at the midpoint. None of them looks at what the two
windows computed. Planned `--encoder.window.weight=agree`: in each
overlap, switch from one window to the next at the frame where their
outputs are closest (hidden states: cosine; scores: both most confident
of blank), within the retained region. It is `cut` with a data-chosen
switch point, so it never averages two encodings that disagree about
where a token falls.

Open: whether a named rolloff (raised cosine) earns an option. Between
two windows the weight of the later one at fraction `u` of the overlap is
`u^p / (u^p + (1-u)^p)` for `center-power` `p`; a raised cosine,
`(1 - cos(pi u)) / 2`, is within 0.005 of that at `p = 1.6`. The existing
exponent already spans it, so add a name only if the sweep finds an
optimum the exponent cannot reach.

### 4. Windows for the encoder, pieces for the search

For an attention encoder-decoder with a decoder length cliff and a cheap
bounded encoder: encode in windows and join, then cut the joined memory at
pause frames and run the autoregressive search per piece. The encoder sees
context across the cut; the decoder never sees more than a piece. Needs 1
(pause frames on the output grid) and window support in the family
([split encode for all models](split-encode-all-models.md); Cohere
Transcribe is not wired yet).

### 5. What the run reports, for tuning without transcripts

In the JSON result, when any of the above is on:

- pieces: start, end, and why each cut was made (confident pause, relaxed
  pause, forced, left whole);
- windows: start, length, and per seam the agreement of the two windows
  over the overlap (mean cosine for hidden states; mean KL or top-token
  agreement for scores).

Seam agreement needs no reference, so a tuner can rank window settings on
unlabelled audio from the target condition and spend labelled clips only
on confirming the few best.

### 6. Presets

A tuned regime is a Kaldi-style options file read with the existing
`--config=FILE` (`ParseOptions::ReadConfigFile`), kept beside the model
(`~/draft` model family cards already carry Sherpa option sidecars). No new
loader. The tuner stays in `~/draft`: it drives
`sherpa-onnx-offline-parallel` over a manifest, sweeps coarse to fine
(regime, bracket or window, pause threshold, join), keeps the arms not
significantly worse than the best by paired bootstrap, picks among those by
measured cost on the target device, and writes the options file with its
evidence.

### 7. Window offsets for every position-carrying model

User-directed (graehl, 2026-12-10): any model that carries a position
signal gets its windows' offsets handled before it is stitch-encoded;
Whisper's `--global-positions` is the one case done.

Finding (2026-12-11, [chunked encoding](../../topics/chunked-encoding.md)):
offsets on the encoder input were not sufficient for Whisper. With each
window at its absolute position, one search over the joined memory
still lost its place on recordings of several windows, as the other
attention decoders do without any position table. Those families now
take independently encoded pieces, so this audit matters for the
families that blend windows (CTC, transducers) and for any future
attempt to join an attention decoder's memory.

A window at offset `s` needs treatment when a position signal depends on
the index within the encoder call, at either of two places:

- **Encoder input.** An absolute position table or sinusoid added before
  self-attention makes the same audio encode differently at offset 0 and
  offset `s`. The window must be given its global index (Whisper: done,
  with analytic extension past the table, which is outside what the model
  was trained on) or the model must be trained on windows. Relative
  schemes need nothing: Conformer relative positions, and rotary
  embeddings, under which attention depends only on index differences.
- **Joined memory.** A decoder that reads positions in the memory, added
  by the encoder's last stage, by a projection, or by the decoder to the
  memory, sees a sawtooth after a join unless positions are applied to the
  joined sequence. An LLM-style decoder that takes audio embeddings as
  tokens positions the concatenated sequence itself.

Planned: `OfflineEncoderAdapter` declares the family's scheme (`none`,
`relative`, `absolute-input`, `absolute-memory`) and, for the absolute
ones, takes the window's start frame. Enabling windows on a family whose
adapter declares an absolute scheme without offset support is an error
when the model loads, not a silently degraded transcript.

Audit, to complete before a family's windows are called supported:

| family | encoder position signal | status |
|---|---|---|
| Whisper | absolute sinusoid table, input | offsets done (`--global-positions`) and not enough: the decoder did not follow the joined memory; takes pieces from position zero |
| Cohere Transcribe | rotary (`/encoder/rotary_emb` in the shipped nano graph) | relative; the decoder did not follow joined memory; takes pieces |
| NeMo Parakeet, Canary (FastConformer) | relative, by architecture | not verified in the exports; Parakeet windows blend; Canary's decoder did not follow joined memory and takes pieces |
| zipformer, w2v-BERT, WeNet, FireRed, Dolphin, MedASR, TeleSpeech, TDNN | not audited | windows run today without an offset |
| Moonshine, OmniASR-LLM | not audited | decoders did not follow joined memory; take pieces |
| Qwen3-ASR, Fun-ASR-Nano | not audited | no window support yet |

## Unresolved

- Pause pieces belong in the recognizer (graehl, 2026-12-11: inside the
  runtime, chosen by its configuration, for any family), not only in
  `sherpa-onnx-offline-parallel`. Not started: implement it as
  [silence-split recognition](silence-split-recognition.md) describes
  when it is needed.
- Pause detection by energy alone fails in steady noise and music; a
  voice-activity model is the optional upgrade and supplied spans
  override both. See that sketch for the sources and what is open.
- Piece-joined text loses casing and punctuation context at each cut for
  models that write them, and an external LM restarts at each cut; that
  sketch's § Carrying language-model state covers both.
- How 2 and 3 interact: with a seam already at a pause, the switch point
  matters less.
- Order of work. Proposed: 5 (diagnostics) and 1 first, since they make the
  sweep self-contained; then 2; then 3 and 4 if the sweep still shows a
  seam loss.
