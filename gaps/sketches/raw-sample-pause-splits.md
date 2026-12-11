---
slug: raw-sample-pause-splits
noticed: 2026-12-10
where: offline-recognizer-ctc-impl.h (omnilingual path), offline-recognizer-omnilingual-asr-llm-impl.h, OfflineStreamEncoder (fixed_feat_dim)
---

# Pause splits for models whose input is raw samples

**Contributing-model:** fable-5.2

## Intended outcome

User-directed (graehl, 2026-12-10): a model that takes the waveform
itself (omnilingual CTC, shipped for nine languages in `~/pub/asr`, and
the omnilingual LLM) can still have a long recording cut at silence and
each piece recognized, whether or not overlapping windows are made to
work for it. Nothing about a cut at a pause needs filterbank features.

Overlapping windows now work for these models (2026-12-11,
[chunked encoding](../../topics/chunked-encoding.md)): the shared window
encoder schedules them in samples on the front end's stride and finds
quiet edges from sample energy. This sketch is the other regime,
independent pieces, and does not depend on windows.

## Approach

This is [pause pieces inside the recognizer](long-audio-regime-presets.md)
(§ 1 there) with one difference: the pause detector reads samples.

- **Loudness from samples.** Root-mean-square energy per 20 ms hop,
  unvoiced where below a fraction of the recording's 95th percentile,
  as `detect_pauses` in `~/draft` `scripts/asr_pause_sweep.py` does.
  `OfflineStream::FrameRmsDbfs` already holds that level for every
  stream. A filterbank model can use the same detector, so one
  implementation serves both. This energy detector is the default
  silence source; a configured voice-activity model or spans supplied by
  the caller take precedence
  ([silence-split recognition](silence-split-recognition.md), which
  also has the join and the composition rules). Whether this recipe's
  threshold rule is the one to port is open there.
- **Cuts on the model's output grid.** The convolutional front end has a
  fixed stride (320 samples, 20 ms, for the wav2vec-style extractor);
  put each cut on a multiple of it so piece frame times add up to the
  recording's.
- **Minimum piece length.** The front end needs a minimum number of
  samples (the CTC path already refuses to batch a stream too short for
  it). A cut that would leave a shorter piece is not made.
- **Normalization scope.** If the model normalizes the waveform over
  its input, each piece is normalized as an utterance of its own, which
  is what it saw in training. Whether recording-wide statistics do
  better is the same open choice as `--encoder.window.normalize`.
- **Fixed-length accelerator graphs.** A piece is padded to the
  shortest compiled length that holds it. Pause cuts do not land on
  those lengths, so some compute is spent on padding; the bracket
  `[min-seconds, max-seconds]` should be chosen with the compiled
  lengths in view, `max-seconds` at one of them.
- **Join.** Text with a space; token times offset by the piece's start.

## Unresolved

- Whether padding a raw-sample piece is safe: an encoder with no length
  mask takes padded zeros for audio. The fixed-length path's
  continuation with the recording's own quiet audio
  (`continue_short_input`) is the existing answer and should be reused.
- It lands as part of the general `--segment.*` options, above the
  per-family recognizers (graehl, 2026-12-11), not as a narrow fix for
  the omnilingual models. Not started.
