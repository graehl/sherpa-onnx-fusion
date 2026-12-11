---
slug: silence-split-recognition
noticed: 2026-12-11
where: OfflineRecognizer (DecodeStreams / EncodeStreams), OfflineStream, sherpa-onnx-offline, sherpa-onnx-offline-parallel, C API, scorer.h
---

# Cut a recording at silences, recognize the pieces, join the output

**Contributing-model:** fable-5.2

Status: sketch, not started (2026-12-11). Nothing here is built.

## Intended outcome

User-directed (graehl, 2026-12-11): the runtime itself, selected by its
configuration, cuts a long recording at silences, recognizes each piece
and concatenates the output, for any model family. It needs nothing from
a model but a way to recognize a piece, so it sits above the recognizer
implementations and every family gets it at once.

This sketch owns what the two earlier ones leave without a home: where
the cut points come from, the caller's interface for them, the join, how
pieces compose with everything else, and carrying language-model state
across a cut. The cut-placement options are
[long-audio regimes § 1](long-audio-regime-presets.md); a detector that
reads samples, and what a waveform model needs, are
[pause splits for raw-sample models](raw-sample-pause-splits.md).

## Where the cut points come from

Decided (graehl, 2026-12-11). Silence is known from one of three sources,
in this order of precedence, all producing the same list of silence spans
(a **hint**, below, is one such span):

1. **Spans supplied with the stream** override everything else for that
   stream.
2. **A voice-activity model named in the recognizer's configuration**, if
   any: the optional upgrade, meant for the split-and-recognize path.
3. **Energy-based silence regions, with no model**: the default, cheap
   source. It needs no extra model file and serves both uses of silence:
   choosing cut points here, and choosing seams for stitched windows
   ([seam on silence](window-seam-on-silence.md)).

So the normal deployed path is that the fork finds silence itself, and
the detector is part of the recognizer's configuration; spans from the
caller are supported and win where given. For upstream, the order of
offering is the reverse: the spans-as-input interface is the smallest
piece and the one most likely to be accepted, so it goes first; a
detector inside the recognizer second.

A cut may be placed anywhere inside a silence span and nowhere else.
Spans, not points, because the placement rule (bracket, preference for
the next shorter compiled length) needs room to choose, and because a
span's length is what "brief" means for LM carry below.

The placement rule is the one in long-audio regimes § 1, reading the
spans: within `[min-seconds, max-seconds]` after the last cut prefer the
longest span of at least `min-pause`, else one of at least
`relaxed-min-pause`, else run on to `ceiling-seconds`; the cut goes at the
span's midpoint, moved to the model's output grid where the family has
one. Past the ceiling with no span, `forced-cut` decides.

### Source 1: spans supplied by the caller

Either of two equivalent lists, in seconds from the start of the
recording:

- **silence spans**: intervals `[begin, end)` that hold no speech; or
- **activity spans**: intervals `[begin, end)` that hold speech, the
  inverse specification.

Internally there is one form, silence spans: activity spans are
normalized on input to their complement within the recording (from 0 to
the first span, between consecutive spans, and from the last span to the
recording's end; empty gaps dropped). A stream is given one kind, not a
mixture. A caller that has only points gives zero-length silence spans.

A stream with supplied spans does not run the detector: the caller's list
is taken as complete, not merged with detected silence (decided by
default, pending objection).

Upstream already ships voice-activity detection (the silero and ten-vad
models behind `VoiceActivityDetector`, and the
`sherpa-onnx-vad-with-offline-asr` program), composed at the application
level: the application runs the detector, then gives each detected
segment to `OfflineRecognizer` as its own stream. It is not inside
`OfflineRecognizer`. The detector's `SpeechSegment` (start in samples,
and the segment's samples) is exactly an activity-span list, start and
length over the sample rate, so a caller can produce spans from it today
with no new fork code.

### Source 2: a voice-activity model in the recognizer's configuration

A `--segment.vad.*` group that reuses `VadModelConfig` as it is (the
silero or ten-vad model path, threshold, minimum silence and speech
durations, and the fork's lead and trail context) instead of a new
configuration type. The recognizer runs the detector over the stream's
samples and takes its speech segments as activity spans. For locating
cuts it produces spans only.

### Source 3: energy-based silence regions (default)

No model. Sketch-level parameters:

| parameter | meaning | starting value |
|---|---|---|
| frame length | hop over which root-mean-square level is taken | 20 ms (what `OfflineStream::FrameRmsDbfs` already keeps for every stream, filterbank or waveform) |
| threshold | a frame is silent below it; relative to an estimate of the recording's own level, with an absolute floor | open, see below |
| minimum silence duration | shortest run of silent frames reported as a span | the `relaxed-min-pause` of the placement rule, so that the rule sees every span it could use |

The detector is then a threshold and a run-length pass over values the
stream already has, not a new front end.

Open:

- **Which algorithm to port.** The research repository's evaluation
  recipe (`detect_pauses` in its pause sweep, behind
  [raw-sample pause splits](raw-sample-pause-splits.md)) thresholds at
  5% of the recording's 95th-percentile frame level with an absolute
  floor of 1e-4, and reports interior unvoiced runs only. That is
  relative to the speech level. The alternative named by graehl is
  relative to a noise-floor estimate (a low percentile of the frame
  levels plus a margin in dB), or an absolute level in dBFS. The recipe
  is what the pause-piece measurements were taken with, which argues for
  porting it first and comparing the others against it.
- Energy alone fails in steady noise and music: every frame is above a
  speech-relative threshold, so no silence is found and the recording
  falls to the ceiling and `forced-cut`. Whether that failure is common
  enough on deployed audio to make the model the default for some
  systems is unmeasured.
- **Cost of the model source**: real-time factor and memory on a phone,
  and one more model file per shipped system (likely one shared,
  language-independent file).
- Whether a span may carry a confidence, so a weak one is used only as a
  relaxed pause. Proposed: no.

`--segment.detect=energy|none` (default `energy`) turns the default
detector off for a deployment that wants cuts only where the caller says.

### Locating cuts and trimming pieces are separate (graehl, 2026-12-11)

Two settings must not be conflated:

1. **Detector output, unpadded, chooses the cut points.** The silence
   spans as detected or supplied, before any padding, are what the
   placement rule reads. Lead and trail context play no part in locating
   a cut.
2. **Then, only for independently recognized pieces, per-piece lead and
   trail context** (the fork's `--vad-lead-context` and
   `--vad-trail-context`, here `--segment.vad.lead-context` and
   `trail-context` through the reused `VadModelConfig`) says how much
   audio around its speech each piece keeps, and so how much silence is
   kept or trimmed at each piece's ends. With both unset, pieces
   partition the recording and no sample is dropped. With them set, a
   piece is its speech plus that context, never reaching past the cut
   into the neighbouring piece; token times are still offset by where the
   piece's audio actually starts in the recording.

Neither context applies to stitched windowed encoding: there no audio is
dropped and nothing is recognized independently, so the seam rule reads
the unpadded spans and has no trimming step.

Open: whether trimming is offered with the energy detector too, or only
with a model, whose boundaries are trusted more.

### With no spans

`--segment.*` set, no spans for a stream and no model: the energy
detector supplies them. With `--segment.detect=none` as well, or when the
detector finds no silence, a recording is recognized whole up to
`ceiling-seconds`, exactly as with the options off, and past it
`forced-cut` decides: `quietest` cuts at the quietest 20 ms frame in the
bracket (which needs only `FrameRmsDbfs`), `none` leaves the remainder
whole and logs one warning. `--segment.*` unset: spans on a stream are
ignored and nothing changes.

### Interface

C++, on the stream, beside the existing per-stream options; which kind a
list is, is in the function's name:

```c++
struct OfflineAudioSpan { float begin_seconds, end_seconds; };
void OfflineStream::SetSilenceSpans(std::vector<OfflineAudioSpan> spans);
void OfflineStream::SetActivitySpans(std::vector<OfflineAudioSpan> spans);
```

Set before `DecodeStreams`, one or the other; sorted and non-overlapping,
else an exception at the call. Times are in the stream's own audio as
given to `AcceptWaveform`, before any resampling. `SetActivitySpans`
stores the complement, as above.

C API: `SherpaOnnxOfflineStreamSetSilenceSpans(stream, const float
*begin_end_pairs, int32_t n)` and `...SetActivitySpans` likewise. New
functions, so no existing struct changes size and the WASM packers are
untouched. Other bindings follow
[fork feature bindings](../fork-feature-bindings.md).

Command line (`sherpa-onnx-offline`, `sherpa-onnx-offline-parallel`):
`--segment.silence-spans=FILE` or `--segment.activity-spans=FILE` (one of
the two), one line per recording, `<wav path or id> <begin> <end>
[<begin> <end> ...]`, matching recordings by the path given on the
command line or in the manifest. The option's name says which kind the
file holds; the file format is the same. Open: whether to also read an
RTTM (activity spans by definition), and whether a per-wav sidecar
(`x.wav` → `x.spans`) is wanted so a manifest needs no second file.

The result reports the cuts made and why (long-audio regimes § 5), so a
caller can see what its hints did.

## Where it sits

In `OfflineRecognizer`, not in any `OfflineRecognizer*Impl`:
`DecodeStreams` (and `EncodeStreams`, so encode-ahead keeps working)
replaces each stream that is to be cut by piece streams made with the
implementation's own `CreateStream`, fed the piece's samples, carrying
the parent's per-stream options (language, hotwords, context graph). The
pieces of all streams of the call go to the implementation in one call,
so they batch like utterances. Then each parent's result is the join of
its pieces'. The implementation sees ordinary streams; a family added
later needs nothing.

The cost is that the parent stream must keep its samples. Waveform
families already do (`keep_samples_`); filterbank streams would keep them
when `--segment.*` is set. Cutting features instead of samples would
avoid that but makes each piece's edge frames differ from those of the
piece decoded alone, and does not work for waveform models; proposed:
always cut samples.

Cuts are placed on a multiple of the model's input stride (10 ms
filterbank shift times the subsampling factor, or the waveform front
end's stride), so that piece frame times add to the recording's. A piece
shorter than the family's minimum input is not made: the cut is skipped.

## The join

- **Text.** Piece texts joined with one space; an empty piece contributes
  nothing and no extra space. For a language written without spaces the
  joiner is empty: take it from the same place the fork's display
  conventions do ([presentation restoration](../../topics/presentation-restoration.md)),
  not from a new option, unless that proves insufficient. Inverse text
  normalization and the homophone replacer have already run per piece;
  open whether they should instead run once on the joined text, which is
  what they see without cuts.
- **Tokens.** Concatenated. A family whose first token of an utterance
  carries a word-start mark keeps it; nothing is inserted between pieces.
- **Timestamps and durations.** Each piece's token times plus the piece's
  start; durations unchanged. Segment times (Whisper) likewise. Because
  cuts are on the input stride, the offsets are exact. Monotonic by
  construction, which the test asserts.
- **Other fields.** `ys_log_probs` concatenated; `lang`, `emotion`,
  `event` from the first non-empty piece (open: majority by duration);
  `words` concatenated with indices offset.

## How it composes

- **Encoder windows.** Pieces first, then windows inside any piece longer
  than `--encoder.window.seconds`. A piece is an utterance to everything
  below, so this needs no code: with `max-seconds` at or below the window
  no piece is windowed, and with only a ceiling above it the rare long
  piece is. A setting with `ceiling-seconds` above the window and
  `forced-cut=none` is the intended way to say "cut at silence where
  there is one, stitch where there is none".
- **Seam on silence for stitched windows.** When silence is used to place
  windows rather than to cut, it goes at the boundary between the
  portions each window contributes, not at the window's edge
  ([seam on silence](window-seam-on-silence.md)); the same hint list
  should drive that placement, so that pieces and seams agree about where
  the recording is quiet. That sketch stays the home of the rule.
- **Fixed-length accelerator graphs.** A piece runs in the shortest
  compiled length that holds it, padded (or continued with the
  recording's own quiet frames for an unmasked encoder:
  `continue_short_input`). Placement should prefer, between two otherwise
  equal hints, the one that lets the piece fit the next shorter graph,
  and `max-seconds` belongs at a compiled length (long-audio regimes
  § Priority). An encoder whose cost is quadratic in length wastes more
  on padding, so it wants more compiled lengths than a linear one; each
  costs device memory, so the piece-length distribution a schedule
  produced (regimes § 5) is what chooses them.
- **Batch and parallel decode.** Pieces of all streams in a call form one
  batch, subject to the existing batch limits. In
  `sherpa-onnx-offline-parallel` the unit of work becomes the piece: the
  encode thread encodes pieces, search threads search them, and a
  recording's result is assembled when its last piece finishes. Open:
  whether the driver's length-sorted batching should sort pieces across
  recordings (better packing, results arrive out of order) or keep a
  recording's pieces together.
- **LM fusion.** Each piece is an independent search with its own scorer
  utterance: the scorer starts from its start state and scores end of
  input at the piece's end. That is the default because it keeps pieces
  independent and parallel; the next section is the alternative.
- **Hotwords and context graphs.** Per piece, from the parent stream. A
  phrase split by a cut is lost; cuts are at silence, so this should be
  rare.

## Carrying language-model state across a brief silence

graehl, 2026-12-11: LM state should ideally carry across brief silences,
so that each piece's search does not start the external LM from sentence
start. A cut at a 0.2 s breath is mid-sentence; scoring the piece's first
word as sentence-initial and charging an end-of-sentence at its end both
misprice it.

### What carries

In rising order of coupling:

1. **External scorer state (proposed first).** After piece `k`, take the
   best hypothesis's scorer state for each scorer; piece `k+1`'s search
   starts from it instead of `Scorer::Start`, and piece `k` does not call
   `Finish` (no end-of-input score) when the cut after it is brief. For an
   n-gram this is a context of a few tokens; for a recurrent or
   transformer scorer, its hidden state or key-value cache. Needs one
   addition to `scorer.h`: starting an utterance from a state exported
   from another utterance (`ScorerUtterance` owns state storage today, so
   a state does not outlive it). An exported state as the token sequence
   that produced it is the scorer-independent form and costs a replay.
2. **Left-context tokens instead of state.** Carry the last `n` tokens of
   the previous piece's best hypothesis and replay them through each
   scorer at the start. No scorer change beyond a "score nothing while
   replaying" pass; exact for an n-gram once `n` reaches its order, an
   approximation for a neural scorer with long memory. Proposed as the
   first implementation, since it also serves 3.
3. **The model's own decoder context.** An attention decoder can take the
   previous piece's text as a prompt where the family has one (Whisper's
   previous-text tokens; Canary and Cohere have no trained slot, so
   feeding text there is untested conditioning). A transducer's predictor
   can start from the previous piece's last tokens instead of blank; the
   stateless zipformer predictor needs only its context tokens, an LSTM
   predictor its state. CTC has no decoder context to carry. Open, and
   lower priority than the external LM: these change the acoustic model's
   own conditioning, which it may not have been trained for at an
   arbitrary cut, whereas an external LM is exactly a model of running
   text.
4. **The whole beam.** Carry every surviving hypothesis with its states,
   not the best one. This is one search over the recording with the
   encoder run per piece, which for CTC and transducers is what
   stitching's single search already is. Not proposed here: it removes
   the independence that makes pieces cheap. Named so the choice is
   explicit.

### What counts as brief, and what resets

`--segment.lm-carry-max-pause` (seconds; 0, the default, never carries):
state carries across a cut whose hint is no longer than this. Proposed
starting value for experiments 0.5 to 1.0 s; the value is a tuning
result, not a constant. A forced cut (no silence at all) always carries
when carry is on, since it is certainly mid-utterance.

Resets, each returning the next piece to the scorer's start state and
restoring the end-of-input score for the piece before:

- a hint longer than the threshold;
- the previous piece's best hypothesis ending in sentence-final
  punctuation, for a model that writes it (open: whether to trust that
  over the pause length; proposed yes, because the LM then predicts a
  sentence start correctly either way);
- a caller flag on the hint, `reset` (a speaker change from diarization,
  a known segment boundary), which the span line and the API struct would
  carry as a third field (with activity spans, on the span that follows
  the boundary);
- an empty previous piece.

### What it costs: pieces become sequential

A piece that starts from its predecessor's state cannot be searched
before the predecessor's search ends. So with carry on, the pieces of one
recording between two resets form a chain searched in order. Encoding is
unaffected: all pieces still encode in one batch, ahead of the searches.
Chains of different recordings, and different chains of one recording,
stay parallel; in the parallel driver a chain is one search job. Batched
scorer calls across pieces of a chain are lost. Open: whether a
speculative variant is worth it (search every piece from the start state
in parallel, then re-search or rescore only pieces whose predecessor's
carried context would change their first few tokens).

Carry also makes a piece's output depend on the previous piece's
transcript, including its errors. That is the price of any left context.

### Testing that it helps

- **Mechanism.** A unit test with a stand-in scorer that records its
  start state: with carry, piece `k+1` starts from piece `k`'s best
  final state and piece `k` gets no end-of-input score; a hint over the
  threshold, a `reset` flag and sentence-final punctuation each reset.
- **Equivalence at the limit.** For CTC with an n-gram scorer and beam 1,
  cutting inside a stretch of blank frames with carry on gives the same
  token sequence and total score as the uncut search; without carry the
  score differs by the start and end terms. This pins the bookkeeping.
- **Benefit.** On recordings of running speech with reference transcripts
  (the long-talk and earnings-call sets the window comparisons use), same
  hints and LM, three arms: no cuts, cuts without carry, cuts with carry.
  Report WER with a paired bootstrap interval, and separately the error
  rate on the first three words after each cut, where the effect should
  concentrate. Carry earns its sequencing cost only if it recovers a
  measurable part of the gap between cut and uncut fused decoding; if
  cuts without carry already match uncut, it does not.
- **Threshold.** Sweep `lm-carry-max-pause` over 0, 0.3, 0.5, 1, 2 s and
  infinity on the same set.

## Tests for the feature itself

- Placement from hints: synthetic hint lists (none, one long, several
  short, none in the bracket, piece under the family minimum, forced cut)
  against expected cut times. No audio or model needed.
- The energy detector: synthetic signals with silent gaps, steady
  noise, and no silence.
- Source precedence: supplied spans replace the detector for their
  stream; activity spans and their complement give the same cuts.
- Trimming: lead and trail context change each piece's extent and never
  the cut times.
- Off is unchanged: no `--segment.*` option gives byte-identical output
  for every family; `--segment.detect=none` with no spans and a recording under the ceiling
  also.
- Per family on a recording built from clips joined by known silences:
  cuts fall inside the silences, the transcript is the concatenation of
  the clips' transcripts, token times are monotonic and each piece's are
  offset by its start.

## Open decisions, gathered

1. The energy detector's algorithm and threshold (port the evaluation
   recipe's pause finder, or a noise-floor or absolute rule).
2. Cost of the model source on a phone, and whether any system needs it
   by default.
3. Whether per-piece trimming is offered without a model.
4. Span file format on the command line; sidecar or one file; RTTM.
5. Text joiner for unspaced scripts; normalization per piece or once.
6. Parallel driver: sort pieces across recordings or keep them together.
7. LM carry: state export in `scorer.h` or token replay; whether
   sentence-final punctuation resets; the default threshold.
8. Whether decoder or predictor context carries at all.
9. Whether this reaches the bindings before a phone application asks.

Decided (graehl, 2026-12-11): inside the runtime and for every family;
source order supplied spans, then a configured voice-activity model, then
energy; silence or activity spans accepted; supplied spans replace the
detector for their stream (by default, pending objection); lead and trail
context trim pieces and never locate cuts; pieces first, windows within.
