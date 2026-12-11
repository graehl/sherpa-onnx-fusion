// sherpa-onnx/csrc/offline-stream-encoder.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_OFFLINE_STREAM_ENCODER_H_
#define SHERPA_ONNX_CSRC_OFFLINE_STREAM_ENCODER_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "onnxruntime_cxx_api.h"  // NOLINT
#include "sherpa-onnx/csrc/encoder-output.h"
#include "sherpa-onnx/csrc/features.h"
#include "sherpa-onnx/csrc/offline-encoder-window.h"
#include "sherpa-onnx/csrc/offline-stream.h"

namespace sherpa_onnx {

// What a model family supplies so that OfflineStreamEncoder can run its
// encoder ahead of the search.
struct OfflineEncoderAdapter {
  // Runs the encoder on features (N, T, C), zero or more of them padded,
  // with their lengths, int64 (N). Returns its output (N, T', D), time
  // major, and the valid frames of each, int64 (N).
  std::function<std::vector<Ort::Value>(Ort::Value features,
                                        Ort::Value lengths)>
      encode;
  // Normalizes (num_frames, dim) features in place before they are encoded;
  // empty for none.
  std::function<void(float *features, int32_t num_frames, int32_t dim)>
      normalize;
  // Input frames per output frame.
  int32_t subsampling_factor = 1;
  // false: the encoder takes one utterance per call.
  bool batch = true;
  // false: a batch must not be padded past its longest input, as for an
  // export that sizes its mask by the longest of the lengths (zipformer) or
  // reports padded frames as valid (TDNN); --encoder.lengths and
  // --encoder.pad-to are then an error.
  bool pads_past_longest = true;
  // The feature value that pads a batch.
  float padding_value = 0;
  // What the output holds, for blending windows.
  WindowBlend::Rows rows = WindowBlend::Rows::kHidden;
  // true for an attention decoder that tracks where it is in the audio from
  // what the encoder left in its states, which is relative to the start and
  // end of each encoder call: a search over joined windows skips from the
  // first seam to the end of the recording, and a search over part of one
  // window's frames does not find the end and repeats itself. Such a model
  // gets pieces instead of windows: the recording is cut once in each
  // overlap of the window schedule, at its quietest 0.2 s (QuietestSeam),
  // every piece is encoded as an utterance of its own (normalized, and for
  // a fixed-length encoder continued, like one), and the stream's output
  // lists the pieces' frames (EncoderOutputBatch::Pieces), each of which
  // the decoder searches on its own. No audio is encoded twice. Requires
  // --encoder.window.weight=cut.
  bool search_per_window = false;
  // For search_per_window: frames of padding_value to put after a piece of
  // `frames` frames, once it is normalized; empty for none. A piece gets
  // what input_extent gives a whole utterance, which is not applied to a
  // recording that is cut.
  std::function<int32_t(int32_t frames)> piece_tail;
  OrtAllocator *allocator = nullptr;
  // Some attention models need normalized silence after the recording.
  // Returns (audio frames to keep, total frames including that silence).
  std::function<std::pair<int32_t, int32_t>(int32_t)> input_extent;
  // Unmasked attention must not see extra silence just because another
  // item is longer. Batch only items of the same padded input length.
  bool batch_equal_lengths = false;
  int32_t fixed_input_frames = 0;
  // For a fixed-length encoder without a length mask, whose attention takes
  // padding for audio: an utterance shorter than fixed_input_frames is
  // continued to that length with frames drawn from its own quietest ones,
  // as a recording followed by its room tone. The continuation is normalized
  // with the utterance and every output frame is valid.
  bool continue_short_input = false;
  // As encode, with each item's absolute start on the encoder output grid.
  std::function<std::vector<Ort::Value>(Ort::Value, Ort::Value,
                                        std::vector<int64_t>)>
      encode_at;
  int32_t max_batch_size = 0;  // 0 for an unrestricted batch
  // When > 0, overrides stream->FeatureDim(). 1 means the stream's frames
  // are waveform samples (its FeatureDim() is then the sample count): window
  // placement takes quiet audio from sample energy, not from a feature sum.
  int32_t fixed_feat_dim = 0;
};

// Runs an offline model's encoder for streams and keeps each stream's
// valid output frames on the stream (OfflineStream::SetEncoderOutput), for
// a later search. Streams are batched as the model allows. An utterance
// longer than --encoder.window.seconds is encoded in overlapping windows,
// which are batched like utterances, and their outputs are blended
// (topics/chunked-encoding.md).
class OfflineStreamEncoder {
 public:
  // `frame_shift_ms` is the features' frame shift. With --encoder.lengths or
  // --encoder.pad-to, the window is the shortest allowed length that holds
  // --encoder.window.seconds.
  OfflineStreamEncoder(OfflineEncoderAdapter adapter,
                       const OfflineEncoderConfig &config,
                       float frame_shift_ms);

  // Whether a long utterance is encoded in windows.
  bool Windowed() const { return schedule_.window > 0; }

  // Whether an --encoder option changes how streams are encoded (windows or
  // allowed lengths). Then a recognizer's DecodeStreams must encode through
  // Encode, not its own whole-batch path.
  bool Active() const { return Windowed() || pad_to_ > 0 || !lengths_.empty(); }

  // Encodes each of the n streams that holds no encoder output.
  void Encode(OfflineStream **ss, int32_t n) const;

 private:
  // The length an input of num_frames is padded to.
  int32_t PaddedLength(int32_t num_frames) const;

  OfflineEncoderAdapter adapter_;
  OfflineEncoderWindowConfig config_;
  // In feature frames.
  WindowSchedule schedule_;
  std::vector<int32_t> lengths_;  // ascending
  int32_t pad_to_ = 0;            // 0: no rounding
  // Output frames on each side of a cut between pieces whose loudness
  // places it.
  int32_t seam_half_width_ = 1;
};

// With windows on, takes a normalization the stream would compute over the
// whole utterance (NeMo's per_feature, set in feat_config) out of the stream
// (FeatureExtractorConfig::nemo_normalize_in_stream) and puts it first in
// adapter->normalize, so that it runs per window or per utterance as
// --encoder.window.normalize says, and window placement always sees the same
// unnormalized features. A recognizer calls it on its own feature config
// before creating streams; every stream must then be encoded through
// OfflineStreamEncoder, which Active() guarantees.
void MoveStreamNormalizationToEncoder(const OfflineEncoderConfig &config,
                                      FeatureExtractorConfig *feat_config,
                                      OfflineEncoderAdapter *adapter);

// Continues features of `dim` values a frame to total_frames with frames
// drawn from the quietest twentieth of them (by summed feature value), in a
// fixed pseudo-random order: stationary noise at the recording's own floor.
// Features that are empty or already that long are left as they are.
void ContinueWithQuietFrames(std::vector<float> *features, int32_t dim,
                             int32_t total_frames);

// Whether any of the n streams holds an encoder output.
bool AnyHasEncoderOutput(OfflineStream **ss, int32_t n);

// The n streams' encoder outputs as one search input: values (n, T, D) and
// the streams' frame counts, int64 (n). When the streams hold consecutive
// items of one batch, in order, values is a view of that batch and nothing
// is copied; otherwise the items are copied into one zero-padded tensor,
// which lets a search batch be chosen apart from the encoder's. "batches"
// keeps what values may view alive; keep the whole struct until the search
// that reads it returns.
struct TakenEncoderOutputs {
  Ort::Value values{nullptr};
  Ort::Value lengths{nullptr};
  std::vector<std::shared_ptr<const EncoderOutputBatch>> batches;
};

// Moves the encoder output each of the n streams holds into a search input.
TakenEncoderOutputs TakeEncoderOutputs(OfflineStream **ss, int32_t n,
                                       OrtAllocator *allocator);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_STREAM_ENCODER_H_
