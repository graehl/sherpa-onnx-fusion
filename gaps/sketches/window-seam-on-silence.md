# Put silence at the seam between stitched windows, not at window edges

Status: sketch, not started (2026-12-11).

## What happens today

`EvenWindowStarts` (`sherpa-onnx/csrc/offline-encoder-window.h`) spaces windows
evenly and then lets each interior window move by up to
`--encoder.window.slack` seconds to the start whose two edge units have the
lowest filterbank energy. So silence is sought at the window's first and last
input frames.

## What is wanted (graehl, 2026-12-11)

The frames near a window edge are the ones the blend discounts or drops. What
reaches the output from each window is its kept portion: with `weight=cut`,
everything up to the midpoint of each overlap; with `weight=center`, the
region where its weight dominates. The boundary between two windows' kept
portions, the seam, is where a word can be split between two encodings. The
seam is the place to put on silence.

## Sketch

- For each pair of neighbouring windows, choose the seam within the overlap
  at the quietest output frame instead of the midpoint, for `weight=cut`.
- For `weight=center`, centre the cross-fade on that frame.
- Window starts then need no slack of their own, or slack chooses starts so
  that a quiet frame falls inside the overlap.
- Compare on the long-audio sets against today's edge alignment at equal
  window and overlap; record rows with `stitch_settings` naming the seam rule.

## Open

Whether loudness per input unit is fine-grained enough to find a seam inside a
1 to 3 s overlap, and what to do when the overlap has no quiet frame.
