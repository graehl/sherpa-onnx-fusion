# Chunked encoding of long utterances

> An offline recognizer can encode an utterance longer than a set length
> in overlapping windows, batched like utterances, and blend the windows'
> outputs per output frame before one search over the whole utterance.
> For a model whose attention decoder cannot follow joined windows, it
> cuts the utterance into pieces at quiet audio instead and searches each
> piece. It can also pad every encoder input to one of a few lengths so
> that an accelerator sees few distinct shapes.

Topic: `chunked-encoding`

## Scope and status

`--encoder.window.seconds` takes effect for every offline family the
fork's search runs on, and for Moonshine. What it does depends on the
decoder:

| family | with `--encoder.window.seconds` | weights | notes |
|---|---|---|---|
| CTC: zipformer, NeMo, WeNet, w2v-BERT, Dolphin, MedASR, FireRed CTC, TeleSpeech, TDNN | overlapping windows, scores blended, one search | `center`, `cut`; `blend=log\|prob` | |
| omnilingual CTC | the same, windows scheduled in samples | `center`, `cut` | waveform input; window starts are multiples of the front end's 320-sample stride |
| zipformer transducer, NeMo RNN-T and TDT | overlapping windows, encoder states blended, one search | `center`, `cut` | |
| ONNX Whisper | pieces, one search per piece | `cut` only | any encoder export with a variable-length decoder; see [Whisper](#whisper) |
| Canary | pieces cut at quiet audio, one search per piece | `cut` only | see [pieces](#pieces-for-attention-decoders) |
| Cohere Transcribe | pieces, one search per piece | `cut` only | CPU and `--provider=cuda` |
| omnilingual LLM | pieces, one search per piece | `cut` only | waveform input |
| Moonshine (both generations) | pieces, one search per piece | `cut` only | waveform input; upstream's greedy search |
| LiteRT `.tflite` w2v-BERT CTC | windows itself with the same scheduler and blend | `center`, `cut` | see [LiteRT](#litert-models) |

Every other family (FireRed AED, Qwen3-ASR, Fun-ASR-Nano, Paraformer,
SenseVoice, and the QNN, RKNN, Ascend and similar accelerator
recognizers) does not run its encoder through the shared stream encoder.
There any `--encoder.*` option is an error when the model loads, naming
the recognizer, so an option is never silently ignored. Nothing about
those models prevents windows or pieces; they are not wired
([split encode for all models](../gaps/sketches/split-encode-all-models.md)).

The generic encoder (the shared path for the models other than LiteRT)
is off by default: with no `--encoder.*` option set, every utterance
is encoded whole, as upstream does. With windows on, an utterance no
longer than the window is still encoded whole. With no padding options,
in a call holding only such utterances it gets exactly the output it gets
with the option off;
in a call that also holds a windowed one it is padded to the window
length instead of to the longest utterance, which can change its
transcript for an export whose results depend on the batch
([batch changes transcripts](../gaps/offline-batch-changes-transcripts.md)).

The options are on the C++ configuration and the command-line programs
only, like the fork's other options.

## Whisper

With `--encoder.window.seconds=20 --encoder.window.weight=cut`, a
recording longer than the window is cut into
[pieces](#pieces-for-attention-decoders). Each piece is encoded from
position zero, followed by its own silent tail
(`--whisper-tail-paddings`, 3 s for a multilingual model, less when the
piece nearly fills the encoder's context), and searched on its own. The
pieces' text, tokens, token timestamps and timestamp segments are joined
with each piece's times moved to where it starts in the recording. With
language detection, the first piece's language is used for the rest.
Segment timestamp tokens cover 30 s of one search, so with pieces they
cover the whole recording.

A recording no longer than the window is encoded as before: its actual
length plus the tail, up to the window length. The offline parallel
driver can encode ahead and hand the results to its search threads.
Whisper has no encoder padding mask, so inputs of different padded
lengths run separately.

The stock encoder export works; the `position_offset` input that
`scripts/whisper/export-onnx.py --global-positions` and
`scripts/whisper/add_global_positions.py` add is accepted and given
zero. The window must fit the encoder's position table (30 s), and the
decoder's cross-attention time dimension must be dynamic. Fixed QNN and
Ascend model pairs, whose decoder expects the compiled cross-attention
length, are not windowed. The
[LiteRT Whisper encoder](litert-backend.md#whisper) has fixed mel and
batch dimensions and supplies the same cross-attention keys and values
to the ONNX decoder; pieces on it have not been run.

Until 2026-12-11 Whisper encoded overlapping windows at their absolute
positions, joined each decoder layer's keys and values and ran one
search. That search did not get through a recording of several windows.
On a 74 s English recording of ten utterances it returned 8 to 32 of 161
words at 10 and 20 s windows, `cut` or `center`, stopping after the
first utterance or repeating one, and an earlier Korean check skipped
speech the same way. Pieces return 161 words with 2 edits on that
recording (§ Evidence). Absolute encoder positions are not enough for
this decoder to follow a join.

## Pieces for attention decoders

Canary, Cohere Transcribe, Whisper, Moonshine and the omnilingual LLM
model cannot use joined windows. Their decoders find their place in the audio
from what the encoder leaves in its states, and that is relative to the
start and end of the encoder call. Measured on 47 to 86 s recordings
(2026-12-11, § Evidence): one search over joined windows reads the first
window and then skips to the end of the recording, dropping everything
between; and a search over the part of one window that a cut join keeps
does not find its end and repeats text. Whisper fails the same way even
when its encoder is given each window's absolute position
([Whisper](#whisper)).

So for these families `--encoder.window.seconds` gives pieces:

- The window schedule is computed as for any model (`seconds`,
  `overlap`, `slack`). Then the recording is cut once in each overlap of
  neighbouring windows, at the middle of its quietest 0.2 s (lowest mean
  filterbank energy, or sample energy for a waveform model), on the
  model's output grid. With no quieter stretch the cut is the middle of
  the overlap. A piece is never longer than `seconds`; `overlap` is the
  least width of the stretch in which each cut is looked for. Set it
  wide: `--encoder.window.overlap=8` with 20 s windows brought pieces to
  within half a point of separately decoded clips, where the default 3
  lost 1 to 7 points (§ Evidence).
- Each piece is encoded as an utterance of its own: normalized as one
  (`normalize=utterance` still normalizes over the recording first), and
  for a fixed-length encoder continued with the recording's quiet frames
  like a short utterance. No audio is encoded twice.
- The decoder searches each piece separately, with its fusion scorers,
  and the pieces' tokens are concatenated before the text is made.

A piece with no signal is not searched, for the families that test a
clip for signal before searching it (Canary, Cohere Transcribe): the
test is applied to the piece's own features, and a silent piece adds no
text. With `--speech-token-bounds`, each piece gets the share of the
recording's token bounds that its length is of the recording, taking the
speech to be spread evenly.

With `--provider=cuda`, Cohere Transcribe's keys and values come back to
the host to be cut and kept, and each piece's go to the device once when
it is searched; with no `--encoder.*` option they stay on the device as
before.

`--encoder.window.weight` must be `cut`: the default `center` is an
error when the model loads, because nothing is blended. The
`center-power`, `context-frames`, `context-fraction` and `blend` options
do not apply.

What it costs: a piece's first and last words have no acoustic context
across the cut, a cut in a recording with no pause in the overlap splits
a word, and an external language model starts each piece from its start
state. Cutting at silences supplied by the caller or found by a
detector, and carrying language-model state across a cut, are sketched in
[silence-split recognition](../gaps/sketches/silence-split-recognition.md).

## What it is for

- **Memory and time on long audio.** These encoders attend over the whole
  utterance, so their cost grows faster than its length. Windows bound
  the sequence length of every call.
- **Bounded, few shapes for accelerators.** A GPU or NPU run through ONNX
  Runtime pays when the input length changes (new kernels or a
  recompiled graph), and a fixed-shape LiteRT graph cannot take any other
  length at all.

What it costs: overlap is computed twice, and each window sees only its
own context, so the result approximates the whole-utterance encoding;
it is not equal to it. Stateful streaming models are a different case:
they have a trained chunk-and-cache protocol and do not use this.

## Options

| option | default | meaning |
|---|---|---|
| `--encoder.window.seconds` | 0 | window length; 0 encodes every utterance whole |
| `--encoder.window.overlap` | 3 | overlap used to space windows before grid alignment and slack adjustment, seconds; for a family that takes pieces, the least width of the stretch in which each cut is looked for |
| `--encoder.window.slack` | 1 | how far an interior window may move to put its edges in quiet audio; 0 keeps windows evenly spaced |
| `--encoder.window.normalize` | `window` | `window` or `utterance`: the frames over which a feature normalization that uses its input's statistics is computed |
| `--encoder.window.weight` | `center` | `center` averages the windows covering a frame, each weighted by 1 + the frame's distance from that window's nearer edge; `cut` takes the frame from the window in which it is farthest from an edge. A family that takes pieces accepts only `cut`, which there cuts the audio before it is encoded |
| `--encoder.window.center-power` | 1 | exponent of the center weight: 0 gives exactly uniform averaging, 0.5 flatter weights, 1 linear weights, 2 sharper weights; finite and nonnegative |
| `--encoder.window.context-frames` | 0 | zero-weight output frames per interior window edge; context only, still encoded. Placement keeps neighbours overlapping by at least both windows' context frames plus the front end's four-frame edge loss, adding windows when it must |
| `--encoder.window.context-fraction` | 0 | zero-weight fraction per interior edge of each window's valid output frames, rounded down; at least 0 and less than 0.5 |
| `--encoder.window.blend` | `log` | CTC only: `log` averages log probabilities and renormalizes; `prob` averages probabilities |
| `--encoder.lengths` | empty | comma-separated seconds: pad every encoder input to the shortest of these that holds it |
| `--encoder.pad-to` | 0 | pad an input that `--encoder.lengths` does not hold to a multiple of this many seconds |
| `--litert-window` | empty | `W:O:S`, LiteRT only, kept for earlier runs: overrides window seconds, overlap and slack |

`--encoder.lengths` and `--encoder.pad-to` need an encoder that masks
padding past the longest input of a batch; they are an error, when the
model loads, for one that takes no padded batch
(`SupportBatchProcessing` false), for the zipformer CTC and transducer
exports, which size their mask by the longest of the lengths and fail
in ONNX Runtime when padded further, and for TDNN, which reports every
padded frame as valid. The NeMo TDT export and a w2v-BERT export that
takes `input_lengths` were checked: padded to 120 and 30 s they ran, the
w2v-BERT transcript unchanged. They apply to whole utterances as well
as to windows, so they are useful without windows. With either, the
window becomes the shortest allowed length that holds
`--encoder.window.seconds`, so that every full window runs at one shape;
the last window, which alignment can leave up to one output frame
short, is padded to it. An input longer than every listed length falls
to `--encoder.pad-to`, else runs at its own length.

Example: 20 s windows, with every call at 10 or 20 s or a multiple of 5 s:

```text
--encoder.window.seconds=20 --encoder.lengths=10,20 --encoder.pad-to=5
```

The center controls require `weight=center`; only one of `context-frames`
and `context-fraction` may be nonzero. Frame counts refer to encoder output
frames, not audio samples, input features or decoded text tokens. Both
generic and LiteRT windows use the same controls. Defaults preserve the
original weighting.

At an interior window edge, the specified context receives exactly zero
weight. At the recording's outer edges it is retained because no neighboring
window can supply those frames; a single window retains everything. On the
remaining region, the weight is `(1 + distance to nearer retained edge)`
raised to `center-power`. Thus power 0 is uniform over retained frames,
and does not restore excluded context. The fraction is per edge, not the
total discarded fraction. Large finite powers are evaluated with scaling
to avoid overflowing the weights.

If the realized windows leave any output frame with no positive weight,
joining fails rather than silently restoring context-only frames. Increase
overlap or reduce the context margin. Slack movement and encoder front-end
edge loss can reduce usable overlap, so a nominal overlap of twice the
context margin does not by itself guarantee coverage.

## Where windows go and how they are joined

Window starts are multiples of the model's subsampling factor, so that
output frame `j` of a window starting at input frame `s` is output frame
`s / factor + j` of the utterance. The schedule takes as few windows as
keep neighbours overlapping by at least `overlap`, spaced evenly, the
first at the start and the last ending at the end. With `slack`, each
interior window then moves by up to that much to the aligned start
whose two edge frames are quietest (lowest summed filterbank values),
keeping half the minimum overlap with each neighbour. For the generic
encoder, alignment and movement also preserve at least four output
frames of overlap to cover the permitted front-end edge loss.

All windows of the utterances in one call, and the whole utterances
that need none, go to the encoder in one padded batch when the model
takes one, else one call each. Windows of one length need almost no
padding. Then each output frame is joined from the windows that cover
it, by `weight` and `blend`, and the search runs once over the joined
utterance, so timestamps are on the utterance's own frame grid. Every
output frame must be covered. For the generic encoder, an overlap shorter
than four output frames is an error when the model loads.

What is joined depends on the family. A CTC model's output is a score
per token; with `blend=log` the windows' log probabilities are
averaged and renormalized, which after the softmax is the same as
averaging logits. A transducer's encoder output is hidden states,
averaged as they are; the joiner projects them linearly first, so this
is close to averaging the joiner's encoder term. `blend=prob` is an
error for a transducer.

## Choices that are open

The generic encoder's settings have not been compared on a test set.
The defaults reproduce the scheme the LiteRT backend first used;
the Lao comparison below covers that backend on one model. Each of
these choices remains open across model families:

- **Normalization scope.** It matters only for a model that normalizes
  features with statistics of its own input: w2v-BERT's per-utterance
  mean and variance, NeMo's `per_feature`. Per window, each window looks
  like an utterance of its own, as at training; per utterance, the
  statistics are steadier and the same in every window, so windows
  agree better where they overlap. Fixed-statistics normalizations
  (Dolphin, FireRed) and zipformer's none are unaffected.
- **Blend space.** `log` gives a renormalized geometric mean of the
  windows' distributions, which favours tokens every window finds
  likely; `prob` gives the arithmetic mean, a mixture, which keeps a
  token one confident window found.
- **Weight.** `center` smooths the seam; `cut` makes each frame one
  window's own output and never mixes hidden states.
- **Overlap and slack.** More overlap gives each frame more context at
  more compute; slack moves seams into pauses.

## LiteRT models

A `.tflite` model has a fixed set of lengths, one per signature, and
windows itself: an utterance runs in the shortest length that holds it,
a longer one in windows of the shortest length of at least
`--encoder.window.seconds` (0: its longest), with the shared scheduler
and blend and `--encoder.window.normalize`, `weight` and `blend`.
`--litert-window W:O:S` overrides the window, overlap and slack; the
padding options do not apply. The recorded LiteRT runs (the LiteRT
sketch's Pixel 11 timings with 5 and 10 s graphs, and its x86 check of a
20 s utterance in 10 s windows) used `--litert-window=10:3:1` before the
other options existed; that, or `--encoder.window.seconds=10` with the
default overlap, slack, normalize, weight and blend, runs them as they
ran.

## Encoding apart from the search

Chunked encoding sits in the step that runs the encoder ahead of the
search, `OfflineRecognizer::EncodeStreams`, which the batched masked
encoding of w2v-BERT and omnilingual exports and
`sherpa-onnx-offline-parallel --decode-threads` already used for CTC.
The zipformer and NeMo transducers have that step too, so for every
family above the model threads only encode and the search threads only
search, with windows or without; transcripts are the same either way.
`DecodeStreams` alone also works: it encodes what is not yet encoded,
and with no `--encoder.*` option set and nothing encoded ahead it takes
upstream's own path (`OfflineStreamEncoder::Active`). Canary, Cohere
Transcribe, Moonshine and the omnilingual LLM model have the encode step
too; their search is one utterance at a time.

## For developers

The facility is two pieces, neither depending on a runtime:

- `offline-encoder-window.{h,cc}`: the options (`OfflineEncoderConfig`,
  `OfflineEncoderWindowConfig`), the schedule (`EvenWindowStarts`, in
  whatever input unit the caller uses) and the join (`WindowBlend`).
  LiteRT uses these directly, in its input rows.
- `offline-stream-encoder.{h,cc}`: `OfflineStreamEncoder` encodes a set
  of `OfflineStream`s, whole or in windows, batched as the model allows
  and padded to the allowed lengths, and keeps each stream's valid
  output frames on it; `TakeEncoderOutputs` re-pads those into the
  batch tensor a decoder takes.

A model family plugs in with an `OfflineEncoderAdapter`: a function that
runs its encoder on a padded batch and returns time-major output with
valid lengths, its feature normalization, subsampling factor, padding
value, whether it takes a batch, and whether its output is scores or
hidden states. The CTC, zipformer-transducer and NeMo-transducer
recognizers each build one in a few lines (`InitEncoder`); a new family
with a separable encoder needs the same and nothing else here.

A recognizer that encodes this way overrides
`OfflineRecognizerImpl::HonorsEncoderOptions`; `OfflineRecognizer`
rejects `--encoder.*` at load for one that does not.

A waveform model sets `fixed_feat_dim = 1`: its stream's frames are
samples, the frame shift given to `OfflineStreamEncoder` is one sample,
and the subsampling factor is the front end's stride in samples
(omnilingual CTC and LLM 320, Moonshine 384). Quiet audio is then taken
from the mean square of each output frame's samples, not from a feature
sum.

A family whose decoder needs pieces sets `search_per_window`. The
stream's `EncoderOutputBatch` then holds the pieces' outputs one after
another and `Pieces(item)` gives each one's output frames and the
input frames (or samples) of the recording it came from; the recognizer
loops over them, searching each and concatenating tokens. An output
that was not cut is one piece, so the loop is the only path. A model
that wants silence after its audio (Whisper) gives the adapter
`piece_tail`, since `input_extent` applies to a recording that is not
cut. `ScaleSpeechTokenBounds` gives a piece its share of token bounds.

An encoder that emits each decoder layer's cross-attention keys and
values (Whisper, Cohere Transcribe) keeps them on the stream as rows
through `offline-cross-attention-rows.{h,cc}`
(`PackCrossAttentionRows`, `UnpackCrossAttentionRows`).

Normalization is the adapter's `normalize`: a CTC model's
`NormalizeFeatures`. NeMo's `per_feature` is otherwise done by the
stream over the whole utterance; with windows on, the recognizer calls
`MoveStreamNormalizationToEncoder`, which turns it off in the stream
(`FeatureExtractorConfig::nemo_normalize_in_stream`) and puts it first in
the adapter's `normalize`, so that both scopes apply to it and window
placement sees the same unnormalized features under either. The
normalize type itself must stay set: it also selects NeMo's log guard
in the filterbank, and clearing it changed transcripts.

A window's output frame count is checked against the subsampling
factor (within four output frames, for front-end edge loss); a model
whose `SubsamplingFactor` is wrong fails loudly instead of misaligning
the join.

A w2v-BERT ONNX export with strided adapter layers must set
`subsampling_factor` metadata to its total stride from 10 ms filterbank
frames, including the factor of two from feature stacking. Without that
metadata, the runtime assumes two. The value controls window alignment
and timestamps; an export with one adapter of stride two needs four.

## Evidence

`offline-encoder-window-test.cc` checks the schedule's coverage and
alignment, each blend mode's arithmetic, and, through real
`OfflineStream`s with a stand-in encoder that is local in time, that
windows reproduce the whole-utterance output with and without batching,
that normalization scope changes the output only for long utterances,
and that inputs reach the encoder at the allowed lengths.

A smoke run (2026-11-16, two threads, one call per model holding a
5.9 s LibriSpeech test-other utterance and two concatenations of 46 and
92 s): windows of 200 s, longer than everything, gave transcripts
identical to the option off for all three public models below. With
20 s windows the 92 s file's words differed from whole-utterance
decoding in 4 to 5 places of about 200, and peak memory and time fell:

| model | peak memory, whole → 20 s windows | time |
|---|---|---|
| zipformer CTC (en, int8) | 7.1 → 1.9 GB | 9.0 → 3.2 s |
| zipformer transducer (small en, int8) | 6.2 → 1.6 GB | 8.2 → 2.9 s |
| Parakeet TDT 110M (int8) | 2.4 → 1.5 GB | 9.2 → 4.5 s |

Two long files say nothing about which setting is more accurate; that
needs a test set of long recordings.

For LiteRT, on an x86 host with portable 10 and 20 s graphs of a
w2v-BERT CTC model and the same three files, the binary before the
shared facility and the one after gave byte-identical results by
default and with `--litert-window=10:3:1`, and
`--encoder.window.seconds=10` gave the same bytes as that alias.

### Pieces on joined test clips (2026-12-11)

For each of three families that take pieces, 24 recordings of 62 to
109 s, each made of eight consecutive, different clips of the FLEURS
test split joined end to end with nothing between them (192 clips, 31
to 35 minutes a language). Greedy search, int8 ONNX, CPU, 20 s windows
with `weight=cut`. Word error rate against the joined references after
lowercasing and removing punctuation, with no other normalization, so
the level is not comparable to a published score; "clips" decodes the
same 192 clips one at a time and is what a perfect cut would give.

| model | language | reference words | clips | pieces, overlap 3 | pieces, overlap 8 | whole |
|---|---|---:|---:|---:|---:|---:|
| Canary 1B v2 | Bulgarian | 3,963 | 9.7 | 16.2 | 10.2 | 53.6 |
| Cohere Transcribe nano | Greek | 4,544 | 8.5 | 9.6 | 8.6 | 61.6 |
| Whisper Turbo, stock encoder | Russian | 3,530 | 10.2 | 17.4 | 9.9 | 69.5 |

With an 8 s overlap the pieces are within half a point of the clips
decoded alone. With 3 s the cut often finds no pause, and a piece that
ends inside a sentence can send the decoder into a repeated phrase:
the worst recording has 216 word edits for Canary and 141 for Whisper
at overlap 3, against 33 and 61 at overlap 8, and three Whisper
recordings at overlap 3 have more than 100 word edits each. Decoded whole,
Whisper reads only its first 30 s and the other two drop most of the
recording.

On the GPU (`--provider=cuda`), Cohere Transcribe gave the same text as
on the CPU for the Greek sample and the 69 s Greek recording below with
pieces (greedy; beam 4 and the parallel driver also returned all 120
words), and with no `--encoder.*` option the same text as the binary
before the change.

A recording of one English sentence, 45 s of digital silence and the
sentence again came back from Canary and Cohere Transcribe as one
sentence before silent pieces were skipped and as both after; Whisper
returned both with "you you" between them until its silent pieces were
skipped too.

### Every family on one long recording (2026-12-11)

A check that nothing is dropped or doubled, not a quality comparison:
one recording per row, greedy search unless noted, int8 ONNX on CPU.
The English recording is ten consecutive LibriSpeech test-other
utterances joined with 0.6 s of digital silence (73.7 s, 161 reference
words); the others are one 7 to 14 s sample joined to itself six times
the same way, scored against six times the model's transcript of the
sample. Word edits, after lowercasing and removing punctuation:

| model | recording | words | whole | 20 s `cut` | 20 s `center` | 10 s `cut` | 10 s `center` |
|---|---|---:|---:|---:|---:|---:|---:|
| omnilingual CTC 1B (Hindi) | 57.7 s | 144 | 24 | 25 | 21 | 17 | 18 |
| the same, character LM fused, beam 8 | 57.7 s | 138 | 0 | 2 | 3 | 2 | 0 |
| w2v-BERT CTC (Albanian) | 46.8 s | 78 | 42 | 33 | 32 | 17 | 18 |
| Parakeet TDT | English, 73.7 s | 161 | 2 | 2 | 2 | 2 | 2 |
| Parakeet TDT | Russian, 50.5 s | 102 | – | 0 | 0 | 0 | 0 |
| Canary 1B v2 | English | 161 | 38 | 0 | error | 1 | error |
| Canary 1B v2 | Bulgarian, 86.2 s | 204 | 108 | 19 | error | 8 | error |
| Cohere Transcribe nano | English | 161 | 26 | 3 | error | 3 | error |
| the same, beam 4 | English | 161 | 26 | 3 | error | 3 | error |
| Cohere Transcribe nano | Greek, 69.2 s | 120 | 60 | 18 | error | 2 | error |
| omnilingual LLM 1B | English | 161 | – | 0 | error | – | error |
| Moonshine tiny | English | 161 | 92 | 11 | error | 15 | error |
| Moonshine tiny, second generation | English | 161 | 456 | 13 | error | 19 | error |
| Whisper Turbo, stock or `position_offset` encoder | English | 161 | 96 | 2 | error | 4 | error |

Overlap 3 s, slack 1 s; a dash is an arm not run (the omnilingual LLM
model returned nothing for the whole recording). "error" is the load-time refusal of a weight
other than `cut`. Whole-recording decoding of the attention models
drops or invents text at these lengths, which is why their pieces score
better than whole; it is not a claim about short clips. The CTC rows'
errors are the models' own on audio joined this way: the whole
recording scores no better.

Before pieces, the same binary's single search over joined 20 s `cut`
windows gave 114 edits for Cohere (47 words returned), 117 for Canary,
138 for the omnilingual LLM model and 116 for Moonshine tiny: the first window's text, then the recording's last words.
Searching the kept part of each window separately instead repeated
text without end.

The Greek and Bulgarian rows at 20 s show the cost of a cut with no
pause to fall in: the 3 s overlap missed the 0.6 s silences, the cut
fell inside a sentence, and the decoder dropped the fragment before it.
With `--encoder.window.overlap=8` the same recordings gave 0 edits
(Cohere, Greek), 5 (Canary, Bulgarian; 3 with its token LM fused at
beam 3) and 2 (Cohere, English). For these families a wide overlap is
the setting to start from, as the joined test clips above confirm.

The Whisper row's whole-recording figure is its first 30 s: one
encoder call holds no more.

On each family's short sample, the binary before these changes and the
one after gave identical output with no `--encoder.*` option (16 model
and clip pairs), and 20 s windows gave the same output as none.
`sherpa-onnx-offline-parallel --decode-threads=2` gave the Cohere
transcripts of the Greek recording and sample with pieces encoded ahead
of the search.

### English long-talk window comparison

On eight reconstructed TED-LIUM validation talks (2026-11-17; 93.8 minutes,
17,427 reference words, 3.1–21.6 minutes per talk), greedy decoding with
the public English zipformer CTC and small zipformer transducer gave:

| Window | CTC WER % | CTC RTF | Transducer WER % | Transducer RTF |
|---|---:|---:|---:|---:|
| 20 s | 10.72 | 0.0021 | 11.17 | 0.0038 |
| 15 s | 10.70 | 0.0019 | 11.33 | 0.0035 |
| 10 s | 10.81 | 0.0019 | 11.42 | 0.0036 |

All windows use 3 s overlap, 1 s slack and the default center blend;
each talk has one search after joining its windows. Runs used float32
ONNX graphs, CUDA on an RTX PRO 6000 Blackwell, two CPU threads and one
talk per recognizer call. RTF excludes model loading but includes
first-call execution costs: each call used a fresh process. These are
single-pass diagnostic timings on a shared host, not warmed serving
throughput. The current encoder batches all windows of a talk together;
this does not establish the performance of a bounded serving packer.

Whole-recording CTC encoding failed on the fifth talk (15.1 minutes),
requesting a single 65.9 GB attention buffer. On the same four shorter
talks where whole-recording encoding completed for both models
(19.9 minutes, 3,971 words), the comparison is:

| Encoding | CTC WER % | Transducer WER % |
|---|---:|---:|
| Whole recording | 15.13 | 15.87 |
| 20 s windows | 13.57 | 13.77 |
| 15 s windows | 13.62 | 13.52 |
| 10 s windows | 13.85 | 13.75 |

Windowing improved WER on that subset; shorter context need not be a
quality sacrifice for these exports. Across all eight talks the CTC
scores are close, while the transducer's point estimates favor 20 s.
This supports trying 20 s first, not a significance or equivalence
claim from eight speakers. The source set joins transcribed segments
within each talk, omitting untranscribed gaps; it is not a test of
untouched meeting audio or diarization. Plain word-edit scoring and
the pinned inputs are described in the
[comparison recipe](../repro/README.md#long-recording-encoder-windows).

### Overlap versus silence-favoring hard splits

On the same eight reconstructed TED-LIUM validation talks (93.8 minutes,
17,427 reference words), silence-favoring hard splits gave the following
comparison with the overlapping windows above. Models, scoring and CUDA
execution settings match; all 48 talk/model/length pairs have matching talk IDs,
references and audio durations.

| Length cap | CTC overlap WER % | CTC split WER % | CTC split RTF | Transducer overlap WER % | Transducer split WER % | Transducer split RTF |
|---|---:|---:|---:|---:|---:|---:|
| 20 s | 10.72 | 10.95 | 0.0017 | 11.17 | 11.53 | 0.0021 |
| 15 s | 10.70 | 11.18 | 0.0017 | 11.33 | 11.58 | 0.0020 |
| 10 s | 10.81 | 11.51 | 0.0018 | 11.42 | 11.77 | 0.0021 |

The split baseline searches the 3 s before each length cap on a 20 ms
grid, cutting at the center of the quietest 200 ms region by mean-square
audio energy. It preserves every sample exactly once, choosing the quietest
region even when no silence exists. All pieces of a talk are encoded in one
batch, decoded independently, and their transcripts concatenated in order.
The recipe uses `--segmentation=silence-split --windows=20,15,10`.

Overlap has lower WER in all six comparisons, by 0.23–0.70 percentage
points. This compares overlap, center blending and one continuous search
against independent searches after hard cuts; it does not isolate the
benefit of center weighting, silence anchoring or retaining search state.
Uniform averaging and context-only margins have not been evaluated here.
No significance test is reported for this eight-talk comparison.

Split RTF excludes model loading and the preparation of piece WAV files.
The overlap RTFs are in the preceding table. Host load was about 1–2
during splitting runs and 14–16 during overlapping runs, so the timing
difference does not establish their relative throughput under equal load.

### Lao quality and real-time factor

Measurements from 2026-11-15/16 on 405 FLEURS Lao test clips, using the
same private 600M w2v-BERT CTC student. ER2 is the promoted Lao
character-based error metric used for this evaluation, not plain WER;
lower is better. The model and scoring recipe are not published here,
so these figures are deployment evidence, not a public reproduction
recipe. The fused
decode uses a character 8-gram, beam 32, LM weight 0.3 and bonus 1.
These are batch-1 results from the standalone phone driver, not a
quality evaluation of the fork's generic encoder.

| Encoding path | Greedy ER2 | With 8-gram ER2 | Warm fixture RTF, with 8-gram | Test-pass RTF, with 8-gram |
|---|---:|---:|---:|---:|
| Phone ONNX CPU, int8, 20 s pause pieces | 14.89 | 12.34 | — | — |
| Pixel 11 LiteRT TPU, bf16, 20 s pause pieces | 14.43 | 12.07 | 0.091 | 0.106 |
| Pixel 11 LiteRT TPU, bf16, overlapping 10 s windows | 14.52 | 12.01 | 0.062 | 0.075 |
| Pixel 11 LiteRT TPU, bf16, overlapping 5 s windows | 15.20 | 12.39 | 0.051 | 0.062 |
| Pixel 11 LiteRT TPU, int8 feed-forward layers, 10 s windows | — | 12.11 | 0.085 | 0.092 |
| Pixel 11 LiteRT TPU, int8 feed-forward layers, 5 s windows | 15.23 | 12.47 | — | — |
| Host PyTorch bf16, whole clips | — | 11.93 | — | — |

RTF is decode seconds divided by audio seconds, including features,
encoding and search. Warm fixture timing uses 2/5/10/20/30 s Lao clips
(67 s total), one warm-up and the median of three runs, USB powered,
after at least 60 s idle and with skin temperature at most 28 °C.
Test-pass timing has no warm-up per clip. Dashes mean no matching
timing is supplied here; the CPU quality row was run on an S22+, so it
does not provide a same-device speed comparison with the Pixel 11.

The pause-piece baseline cuts at pauses with a 20 s target and searches
each piece separately. It uses 5, 10 and 20 s graphs, choosing the
shortest that holds each piece. The 10 s windows use 5 and 10 s graphs,
3 s overlap and 1 s slack; the 5 s windows use a 5 s graph, 2 s overlap
and 1 s slack. Both normalize per window and blend with center weights.

The bf16 TPU 20 s pause-piece row scores 0.27 points below int8 ONNX
with the LM (paired
bootstrap, 10,000 resamples; 95% interval for TPU minus ONNX:
−0.44 to −0.11; Holm-adjusted p = 0.002). Precision and execution paths
differ, so this does not isolate a runtime effect. Against 20 s pieces,
10 s windows change ER2 by −0.06 (95% interval −0.21 to +0.09), while
5 s windows change it by +0.31 (+0.00 to +0.62); neither window
comparison is significant after the recorded multiple-comparison
correction. These data do not establish equivalence.

Batch 2 has executed fully on the Pixel TPU, but a matched batch-1
versus batch-2 quality comparison remains unmeasured. It needs identical
features, physical lengths, windows, stitching and decoding on both
widths, with a float ONNX reference. The table does not measure a
batching penalty or the isolated benefit of silence anchoring.

The int8 TPU rows quantize weights and activations in the feed-forward
layers (about two thirds of the weights), calibrated on 32 FLEURS Lao
validation clips; the rest stays bf16. This is mixed precision, not a
fully int8 encoder. At 10 s it changes ER2 by +0.10 against bf16
(95% interval −0.04 to +0.23) and is slower. At 5 s it changes ER2 by
+0.08 (−0.06 to +0.22); the table-free encoder call takes 0.090 s
against 0.110 s for table-free bf16, but that is not an end-to-end RTF.
Table-free graphs compute the position term rather than storing its
table. The 5 s encoder speedup does not imply an end-to-end speedup at
10 s. Weight-only
int8 was also tried: its 5 s encoder call took 0.603 s, slower than
bf16, because weights were dequantized on each call.

## Not done

- Broader long-recording WER coverage, including untouched meetings and
  more model families; the eight-talk comparison above is exploratory,
  and pieces are scored only on joined read clips of one language per
  family (Canary, Cohere Transcribe, Whisper), not at all for Moonshine
  or the omnilingual LLM model beyond one recording.
- A piece that ends inside a sentence can start a repetition loop in
  the decoder (Canary, Whisper). A wide overlap makes it rare; nothing
  detects or stops one.
- Whisper token timestamps across pieces: the int8 Turbo export tested
  has no attention outputs, so only segment timestamps were checked
  (they run to the end of a 74 s recording).
- Whisper and Canary pieces with `--provider=cuda` have not been run;
  Whisper's keys and values take the same host path as Cohere's.
- Pieces on a fixed-length LiteRT encoder (Canary, Whisper and the
  omnilingual LLM model on a Tensor TPU) have not been run on a device since they
  replaced joined windows; each piece is continued to the graph's length
  like a short utterance.
- Windows or pieces for the families listed as not wired in § Scope.
- Cuts at silences from the caller or a detector, pieces for the
  families that blend, and a blend's seam on silence:
  [silence-split recognition](../gaps/sketches/silence-split-recognition.md),
  [seam on silence](../gaps/sketches/window-seam-on-silence.md).
- Starting the search on finished windows before the whole utterance is
  encoded: [hybrid chunked streaming](../gaps/sketches/hybrid-chunked-streaming.md).
