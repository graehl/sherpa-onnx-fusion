// sherpa-onnx/csrc/offline-stream-encoder.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/offline-stream-encoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <tuple>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/math.h"

namespace sherpa_onnx {

namespace {

// Output frames a window's output count may differ from its input length
// over the subsampling factor, for frames a front end loses at its edges.
constexpr int32_t kEdgeMarginFrames = 4;

// One encoder input: an utterance, or one window of it.
struct Segment {
  int32_t stream;  // index into the streams being encoded
  int32_t start;   // first feature frame in the utterance
  std::vector<float> features;
  int32_t num_frames;
  // For a piece, the utterance's feature frame it ends at; num_frames can
  // count frames added after it.
  int32_t end = 0;
};

// Per feature frame, the sum of its (log filterbank) features: low means
// quiet.
std::vector<float> FeatureLoudness(const std::vector<float> &f,
                                   int32_t feat_dim) {
  std::vector<float> loudness(f.size() / feat_dim);
  for (size_t t = 0; t != loudness.size(); ++t) {
    const float *row = f.data() + t * feat_dim;
    loudness[t] = std::accumulate(row, row + feat_dim, 0.0f);
  }
  return loudness;
}

// Per waveform sample, the mean square of the `grid` samples of its output
// frame: a single sample's value says nothing about how quiet the audio is.
std::vector<float> SampleLoudness(const std::vector<float> &samples,
                                  int32_t grid) {
  std::vector<float> loudness(samples.size());
  for (size_t begin = 0; begin < samples.size(); begin += grid) {
    const size_t end = std::min(samples.size(), begin + grid);
    double energy = 0;
    for (size_t i = begin; i != end; ++i) {
      energy += static_cast<double>(samples[i]) * samples[i];
    }
    std::fill(loudness.begin() + begin, loudness.begin() + end,
              static_cast<float>(energy / (end - begin)));
  }
  return loudness;
}

// The mean of each output frame's `grid` input units.
std::vector<float> PerOutputFrame(const std::vector<float> &loudness,
                                  int32_t grid) {
  std::vector<float> frames((loudness.size() + grid - 1) / grid);
  for (size_t j = 0; j != frames.size(); ++j) {
    const size_t begin = j * grid;
    const size_t end = std::min(loudness.size(), begin + grid);
    frames[j] = std::accumulate(loudness.begin() + begin,
                                loudness.begin() + end, 0.0f) /
                (end - begin);
  }
  return frames;
}

}  // namespace

void MoveStreamNormalizationToEncoder(const OfflineEncoderConfig &config,
                                      FeatureExtractorConfig *feat_config,
                                      OfflineEncoderAdapter *adapter) {
  if (!config.window.Enabled() || feat_config->nemo_normalize_type.empty()) {
    return;
  }
  if (feat_config->nemo_normalize_type != "per_feature") {
    SHERPA_ONNX_LOGE("Only normalize_type=per_feature is implemented. Given %s",
                     feat_config->nemo_normalize_type.c_str());
    SHERPA_ONNX_EXIT(-1);
  }
  // The type also selects NeMo's log guard in the filterbank, so it stays.
  feat_config->nemo_normalize_in_stream = false;
  auto model = std::move(adapter->normalize);
  adapter->normalize = [model](float *f, int32_t num_frames, int32_t dim) {
    NemoNormalizePerFeature(f, num_frames, dim);
    if (model) model(f, num_frames, dim);
  };
}

OfflineStreamEncoder::OfflineStreamEncoder(OfflineEncoderAdapter adapter,
                                           const OfflineEncoderConfig &config,
                                           float frame_shift_ms)
    : adapter_(std::move(adapter)), config_(config.window) {
  const float frame_seconds = frame_shift_ms / 1000.0f;
  auto frames = [frame_seconds](float seconds) {
    return std::max(1,
                    static_cast<int32_t>(std::lround(seconds / frame_seconds)));
  };
  std::vector<float> lengths;
  config.ParseLengths(&lengths);  // Validate has checked it
  for (float seconds : lengths) lengths_.push_back(frames(seconds));
  if (config.pad_to > 0) pad_to_ = frames(config.pad_to);
  if ((!lengths_.empty() || pad_to_ > 0) &&
      ((!adapter_.batch && !adapter_.batch_equal_lengths) ||
       !adapter_.pads_past_longest)) {
    SHERPA_ONNX_LOGE(
        "--encoder.lengths and --encoder.pad-to need a model whose encoder "
        "masks padding past the longest input of a batch; this one %s",
        adapter_.batch ? "cannot be padded past its longest input"
                       : "takes one unpadded utterance per call");
    SHERPA_ONNX_EXIT(-1);
  }
  if (!config_.Enabled()) return;
  if (adapter_.rows == WindowBlend::Rows::kHidden && config_.blend == "prob") {
    SHERPA_ONNX_LOGE(
        "--encoder.window.blend=prob needs a CTC model: this model's encoder "
        "output is not a distribution");
    SHERPA_ONNX_EXIT(-1);
  }
  if (adapter_.search_per_window && config_.weight != "cut") {
    SHERPA_ONNX_LOGE(
        "--encoder.window.weight=%s does not apply to this model: its decoder "
        "loses its place in encoder windows that are blended or joined. Set "
        "--encoder.window.weight=cut: the recording is cut at the quietest "
        "0.2 s of each overlap into pieces of at most "
        "--encoder.window.seconds, each piece is encoded and searched on its "
        "own, and the transcripts are joined.",
        config_.weight.c_str());
    SHERPA_ONNX_EXIT(-1);
  }
  schedule_ = ScheduleInUnits(config_, frame_seconds);
  // A cut between pieces is placed by the quietest 0.2 s.
  seam_half_width_ =
      std::max(1, static_cast<int32_t>(std::lround(
                      0.1f / (frame_seconds * adapter_.subsampling_factor))));
  if (!adapter_.fixed_input_frames)
    schedule_.window = PaddedLength(schedule_.window);
  if (schedule_.window - schedule_.min_overlap < adapter_.subsampling_factor) {
    SHERPA_ONNX_LOGE(
        "--encoder.window.overlap leaves less than one output frame between "
        "window starts");
    SHERPA_ONNX_EXIT(-1);
  }
  // A front end loses output frames at a window's edges; the frame check in
  // Encode allows four, so an overlap shorter than that could leave frames
  // uncovered at some utterance lengths and stop the program mid-run.
  const int32_t least = kEdgeMarginFrames * adapter_.subsampling_factor;
  if (schedule_.min_overlap < least) {
    SHERPA_ONNX_LOGE(
        "--encoder.window.overlap must be at least %d feature frames (%.2f s) "
        "for this model, four output frames",
        least, least * frame_seconds);
    SHERPA_ONNX_EXIT(-1);
  }
}

int32_t OfflineStreamEncoder::PaddedLength(int32_t num_frames) const {
  if (adapter_.fixed_input_frames > 0) return adapter_.fixed_input_frames;
  auto fits = std::lower_bound(lengths_.begin(), lengths_.end(), num_frames);
  if (fits != lengths_.end()) return *fits;
  if (pad_to_ > 0) return (num_frames + pad_to_ - 1) / pad_to_ * pad_to_;
  return num_frames;
}

void OfflineStreamEncoder::Encode(OfflineStream **ss, int32_t n) const {
  std::vector<OfflineStream *> todo;
  for (int32_t i = 0; i != n; ++i) {
    if (!ss[i]->HasEncoderOutput()) todo.push_back(ss[i]);
  }
  if (todo.empty()) return;

  const int32_t feat_dim = adapter_.fixed_feat_dim > 0
                               ? adapter_.fixed_feat_dim
                               : todo[0]->FeatureDim();
  const int32_t grid = adapter_.subsampling_factor;
  const bool per_utterance = config_.normalize == "utterance";
  auto Normalize = [this](float *f, int32_t num_frames, int32_t dim) {
    if (adapter_.normalize) adapter_.normalize(f, num_frames, dim);
  };
  std::vector<Segment> segments;
  for (int32_t i = 0; i != static_cast<int32_t>(todo.size()); ++i) {
    std::vector<float> f = todo[i]->GetFrames();
    int32_t audio_frames = f.size() / feat_dim;
    int32_t num_frames = audio_frames;
    const bool pieces = adapter_.search_per_window && Windowed() &&
                        audio_frames > schedule_.window;
    if (adapter_.input_extent && !pieces) {
      std::tie(audio_frames, num_frames) = adapter_.input_extent(audio_frames);
      f.resize(static_cast<size_t>(audio_frames) * feat_dim);
      f.resize(static_cast<size_t>(num_frames) * feat_dim,
               adapter_.padding_value);
    }
    if (adapter_.continue_short_input && audio_frames > 0 &&
        num_frames < adapter_.fixed_input_frames) {
      ContinueWithQuietFrames(&f, feat_dim, adapter_.fixed_input_frames);
      audio_frames = num_frames = adapter_.fixed_input_frames;
    }
    std::vector<int32_t> starts = {0};
    if (Windowed() && num_frames > schedule_.window) {
      const std::vector<float> loudness = adapter_.fixed_feat_dim == 1
                                              ? SampleLoudness(f, grid)
                                              : FeatureLoudness(f, feat_dim);
      // Neighbours must share the front end's edge loss and both windows'
      // context-only frames, or some output frame is kept by neither.
      const int32_t context = std::max(
          config_.context_frames,
          static_cast<int32_t>(schedule_.window / grid *
                               static_cast<double>(config_.context_fraction)));
      starts =
          EvenWindowStarts(num_frames, schedule_.window, schedule_, loudness,
                           grid, (kEdgeMarginFrames + 2 * context) * grid);
      if (adapter_.search_per_window && starts.size() > 1) {
        // Pieces, not windows: one cut in each overlap, where the audio is
        // quietest, so that no audio is encoded twice and each piece is an
        // utterance of its own to the encoder and to the decoder.
        const std::vector<float> frame_loudness =
            PerOutputFrame(loudness, grid);
        if (per_utterance && audio_frames) {
          Normalize(f.data(), audio_frames, feat_dim);
        }
        int32_t begin = 0;
        for (size_t k = 0; k != starts.size(); ++k) {
          int32_t end = num_frames;
          if (k + 1 != starts.size()) {
            // Within the overlap, and past the previous cut.
            const int32_t lo =
                std::max(starts[k + 1] + grid - 1, begin + grid) / grid;
            const int32_t hi = (starts[k] + schedule_.window) / grid;
            if (lo > hi) {
              SHERPA_ONNX_LOGE(
                  "--encoder.window.overlap leaves no room for a cut between "
                  "pieces; it must be under half of --encoder.window.seconds");
              SHERPA_ONNX_EXIT(-1);
            }
            end = grid * QuietestSeam(frame_loudness, lo, hi, seam_half_width_);
          }
          const float *from = f.data() + static_cast<size_t>(begin) * feat_dim;
          Segment s{
              i, begin,
              std::vector<float>(
                  from, from + static_cast<size_t>(end - begin) * feat_dim),
              end - begin, end};
          const int32_t speech = std::min(end, audio_frames) - begin;
          if (!per_utterance && speech > 0) {
            Normalize(s.features.data(), speech, feat_dim);
          }
          if (adapter_.piece_tail) {
            s.num_frames += adapter_.piece_tail(s.num_frames);
            s.features.resize(static_cast<size_t>(s.num_frames) * feat_dim,
                              adapter_.padding_value);
          }
          if (adapter_.continue_short_input &&
              s.num_frames < adapter_.fixed_input_frames) {
            ContinueWithQuietFrames(&s.features, feat_dim,
                                    adapter_.fixed_input_frames);
            s.num_frames = adapter_.fixed_input_frames;
          }
          segments.push_back(std::move(s));
          begin = end;
        }
        continue;
      }
    }
    if (starts.size() == 1) {
      if (audio_frames) Normalize(f.data(), audio_frames, feat_dim);
      segments.push_back({i, 0, std::move(f), num_frames});
      continue;
    }
    if (per_utterance && audio_frames)
      Normalize(f.data(), audio_frames, feat_dim);
    for (int32_t start : starts) {
      const int32_t frames = std::min(schedule_.window, num_frames - start);
      const float *begin = f.data() + static_cast<size_t>(start) * feat_dim;
      Segment s{i, start,
                std::vector<float>(
                    begin, begin + static_cast<size_t>(frames) * feat_dim),
                frames};
      int32_t speech = std::min(frames, audio_frames - start);
      if (!per_utterance && speech > 0)
        Normalize(s.features.data(), speech, feat_dim);
      segments.push_back(std::move(s));
    }
  }

  // Each segment's encoder call and its item in that call.
  auto memory_info =
      Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
  std::vector<std::shared_ptr<const EncoderOutputBatch>> outputs;
  std::vector<std::pair<int32_t, int32_t>> where(segments.size());
  // Runs segments [first, end) in one call, padded to the allowed length
  // that holds their longest.
  auto run = [&](size_t first, size_t end) {
    int32_t max_frames = 0;
    std::vector<int64_t> lengths;
    for (size_t k = first; k != end; ++k) {
      max_frames = std::max(max_frames, segments[k].num_frames);
      lengths.push_back(segments[k].num_frames);
    }
    max_frames = PaddedLength(max_frames);
    const auto batch = static_cast<int64_t>(end - first);
    std::array<int64_t, 3> shape = {batch, max_frames, feat_dim};
    Ort::Value x{nullptr};
    if (batch == 1 && max_frames == segments[first].num_frames) {
      x = Ort::Value::CreateTensor(memory_info, segments[first].features.data(),
                                   segments[first].features.size(),
                                   shape.data(), shape.size());
    } else {
      x = Ort::Value::CreateTensor<float>(adapter_.allocator, shape.data(),
                                          shape.size());
      float *p = x.GetTensorMutableData<float>();
      const size_t stride = static_cast<size_t>(max_frames) * feat_dim;
      std::fill(p, p + batch * stride, adapter_.padding_value);
      for (size_t k = first; k != end; ++k, p += stride) {
        if (segments[k].num_frames > max_frames) {
          SHERPA_ONNX_LOGE(
              "Encoder input (%d frames) exceeds fixed encoder length (%d); "
              "truncating. Set --encoder.window.seconds for longer audio.",
              segments[k].num_frames, max_frames);
          lengths[k - first] = max_frames;
        }
        const size_t copy_elems = std::min(segments[k].features.size(), stride);
        std::copy_n(segments[k].features.data(), copy_elems, p);
      }
    }
    std::array<int64_t, 1> length_shape = {batch};
    Ort::Value x_length =
        Ort::Value::CreateTensor(memory_info, lengths.data(), lengths.size(),
                                 length_shape.data(), length_shape.size());
    for (size_t k = first; k != end; ++k) {
      where[k] = {static_cast<int32_t>(outputs.size()),
                  static_cast<int32_t>(k - first)};
    }
    std::vector<Ort::Value> out;
    if (adapter_.encode_at) {
      std::vector<int64_t> starts;
      for (size_t k = first; k != end; ++k)
        starts.push_back(segments[k].start / grid);
      out = adapter_.encode_at(std::move(x), std::move(x_length),
                               std::move(starts));
    } else {
      out = adapter_.encode(std::move(x), std::move(x_length));
    }
    outputs.push_back(
        std::make_shared<EncoderOutputBatch>(std::move(out[0]), out[1]));
  };
  if (adapter_.batch_equal_lengths || adapter_.batch) {
    for (size_t first = 0; first < segments.size();) {
      size_t end = first + 1;
      const size_t max_batch =
          adapter_.max_batch_size > 0
              ? static_cast<size_t>(adapter_.max_batch_size)
              : segments.size();
      while (adapter_.batch && end < segments.size() &&
             end - first < max_batch &&
             (!adapter_.batch_equal_lengths ||
              PaddedLength(segments[end].num_frames) ==
                  PaddedLength(segments[first].num_frames))) {
        ++end;
      }
      run(first, end);
      first = end;
    }
  } else {
    for (size_t k = 0; k != segments.size(); ++k) run(k, k + 1);
  }

  for (size_t first = 0; first != segments.size();) {
    size_t end = first + 1;
    while (end != segments.size() &&
           segments[end].stream == segments[first].stream) {
      ++end;
    }
    OfflineStream *stream = todo[segments[first].stream];
    const int32_t dim = outputs[where[first].first]->Dim();
    if (end == first + 1) {
      // A whole utterance: the stream shares its call's output.
      stream->SetEncoderOutput(outputs[where[first].first],
                               where[first].second);
      first = end;
      continue;
    }
    int32_t total = 0;
    for (size_t k = first; k != end; ++k) {
      const int32_t frames = outputs[where[k].first]->Frames(where[k].second);
      // A window's output must be on the grid its start is aligned to; the
      // margin allows for frames a convolutional front end loses at edges.
      if (std::abs(frames * grid - segments[k].num_frames) >
          kEdgeMarginFrames * grid) {
        SHERPA_ONNX_LOGE(
            "An encoder window of %d frames gave %d output frames, which does "
            "not match the model's subsampling factor %d",
            segments[k].num_frames, frames, grid);
        SHERPA_ONNX_EXIT(-1);
      }
      total = std::max(total, segments[k].start / grid + frames);
    }
    if (adapter_.search_per_window) {
      // The pieces' outputs one after another, with where each ends.
      std::vector<float> values;
      std::vector<int32_t> piece_ends, piece_input_ends;
      for (size_t k = first; k != end; ++k) {
        piece_input_ends.push_back(segments[k].end);
        const EncoderOutputBatch &out = *outputs[where[k].first];
        const float *rows = out.Row(where[k].second);
        const int32_t frames = out.Frames(where[k].second);
        values.insert(values.end(), rows,
                      rows + static_cast<size_t>(frames) * dim);
        piece_ends.push_back(static_cast<int32_t>(values.size() / dim));
      }
      const int32_t joined = piece_ends.back();
      stream->SetEncoderOutput(
          std::make_shared<EncoderOutputBatch>(std::move(values), joined, dim,
                                               std::move(piece_ends),
                                               std::move(piece_input_ends)),
          0);
      first = end;
      continue;
    }
    WindowBlend blend(total, dim, adapter_.rows, config_);
    for (size_t k = first; k != end; ++k) {
      const EncoderOutputBatch &out = *outputs[where[k].first];
      blend.Add(out.Row(where[k].second), out.Frames(where[k].second),
                segments[k].start / grid);
    }
    std::vector<float> values(static_cast<size_t>(total) * dim);
    if (!blend.Finish(values.data())) {
      SHERPA_ONNX_LOGE(
          "Encoder windows leave an output frame uncovered; increase "
          "--encoder.window.overlap");
      SHERPA_ONNX_EXIT(-1);
    }
    stream->SetEncoderOutput(
        std::make_shared<EncoderOutputBatch>(std::move(values), total, dim), 0);
    first = end;
  }
}

void ContinueWithQuietFrames(std::vector<float> *features, int32_t dim,
                             int32_t total_frames) {
  const auto frames = static_cast<int32_t>(features->size() / dim);
  if (frames == 0 || frames >= total_frames) return;
  std::vector<float> loudness(frames);
  for (int32_t t = 0; t != frames; ++t) {
    const float *row = features->data() + static_cast<size_t>(t) * dim;
    loudness[t] = std::accumulate(row, row + dim, 0.0f);
  }
  std::vector<int32_t> quiet(frames);
  std::iota(quiet.begin(), quiet.end(), 0);
  const int32_t keep = std::max(1, frames / 20);
  std::partial_sort(
      quiet.begin(), quiet.begin() + keep, quiet.end(),
      [&](int32_t a, int32_t b) {
        return loudness[a] != loudness[b] ? loudness[a] < loudness[b] : a < b;
      });
  features->resize(static_cast<size_t>(total_frames) * dim);
  // A linear congruential sequence, so that a recording always continues
  // the same way on every platform.
  uint32_t state = 1;
  for (int32_t t = frames; t != total_frames; ++t) {
    state = state * 1664525u + 1013904223u;
    const float *from = features->data() +
                        static_cast<size_t>(quiet[(state >> 8) % keep]) * dim;
    std::copy(from, from + dim,
              features->data() + static_cast<size_t>(t) * dim);
  }
}

bool AnyHasEncoderOutput(OfflineStream **ss, int32_t n) {
  return std::any_of(ss, ss + n,
                     [](OfflineStream *s) { return s->HasEncoderOutput(); });
}

TakenEncoderOutputs TakeEncoderOutputs(OfflineStream **ss, int32_t n,
                                       OrtAllocator *allocator) {
  TakenEncoderOutputs ans;
  std::vector<std::shared_ptr<const EncoderOutputBatch>> batch(n);
  std::vector<int32_t> item(n);
  std::vector<int64_t> lengths(n);
  bool one_run = n > 0;  // consecutive items of one batch, in order
  for (int32_t i = 0; i != n; ++i) {
    batch[i] = ss[i]->TakeEncoderOutput(&item[i]);
    lengths[i] = batch[i]->Frames(item[i]);
    one_run = one_run && batch[i] == batch[0] && item[i] == item[0] + i;
  }

  std::array<int64_t, 1> length_shape = {n};
  ans.lengths = Ort::Value::CreateTensor<int64_t>(
      allocator, length_shape.data(), length_shape.size());
  std::copy(lengths.begin(), lengths.end(),
            ans.lengths.GetTensorMutableData<int64_t>());
  if (n == 0) return ans;

  const int64_t dim = batch[0]->Dim();
  if (one_run) {
    // A view of the batch's own rows: the decoders read only each item's
    // valid frames.
    const EncoderOutputBatch &b = *batch[0];
    std::array<int64_t, 3> shape = {n, b.MaxFrames(), dim};
    auto memory_info =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    ans.values = Ort::Value::CreateTensor(
        memory_info, const_cast<float *>(b.Row(item[0])),
        static_cast<size_t>(n) * b.MaxFrames() * dim, shape.data(),
        shape.size());
    ans.batches.push_back(std::move(batch[0]));
    return ans;
  }

  const int64_t max_frames = *std::max_element(lengths.begin(), lengths.end());
  std::array<int64_t, 3> shape = {n, max_frames, dim};
  ans.values =
      Ort::Value::CreateTensor<float>(allocator, shape.data(), shape.size());
  float *p = ans.values.GetTensorMutableData<float>();
  const size_t stride = static_cast<size_t>(max_frames) * dim;
  std::fill(p, p + n * stride, 0.0f);
  for (int32_t i = 0; i != n; ++i) {
    const float *row = batch[i]->Row(item[i]);
    std::copy(row, row + lengths[i] * dim, p + i * stride);
  }
  return ans;
}

}  // namespace sherpa_onnx
