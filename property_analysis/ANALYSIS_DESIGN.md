# Camera-Capture Property Robustness Analysis — Design

## 1. What this does, and what it explicitly does not do

Given an original synthetic video and its camera-captured counterpart
(possibly shifted by a few frames -- see section 6's Temporal Frame
Matcher preprocessing stage), `analyze.py` extracts a large battery of
image/video statistics -- grouped into the 16 categories of
`build_out/property_list.md` -- for both videos, and computes similarity
between the two wherever that's meaningful. The output is one JSON file
per video pair, plus a companion frame-mapping file describing how the two
videos were aligned.

This is **not** a watermarking system and it does **not** rank, score, or
decide which properties are "better." It only extracts and compares. Any
ranking/scoring is left to whatever consumes this JSON later.

## 2. Why the codebase is shaped the way it is

Sixteen categories, most with several sub-statistics, is a lot of surface
area. The whole design is one answer to a single question: **how do you add
the 17th category, or change how the 3rd one works, without having to
understand or touch the other fifteen?** Concretely:

- `core.py` defines two tiny plugin base classes (`FeatureExtractor` for
  "runs once per video", `PairFeatureExtractor` for the one category --
  robustness maps -- that's inherently a joint original/captured
  computation) and a registry populated by a `@register_extractor` /
  `@register_pair_extractor` decorator. A new category is a new file under
  `extractors/`, imported once from `extractors/__init__.py`. Nothing in
  `pipeline.py` changes.
- `stats_utils.py` holds every numeric primitive (entropy, skewness,
  kurtosis, MAD, percentiles, a full `basic_stats` battery, vectorized
  per-row histogram/entropy/MAD/contrast, a generic `reduce_stats`, Pearson
  correlation, cosine similarity, box-counting fractal dimension, strided
  patch extraction). Every extractor is built out of these instead of
  reimplementing them, which is the main defense against "no duplicated
  logic" across sixteen independently-authored modules.
- `aggregation.py` and `comparison.py` are both pure, generic tree
  recursions with no category-specific code at all (see section 4 and 5).
- `pipeline.py` wires frame reading, the registry, aggregation, and
  comparison together, and is the only place that knows about all of them
  simultaneously.

## 3. The frame model, and why almost everything works on grayscale

Every extractor receives a `Frame` (`core.py`) with both `color_bgr` and a
`gray` float64 view (BT.601 luma, range `[0, 255]`). Every category except
`pixel_statistics`'s "is this a color or grayscale clip" question operates
on `gray` -- gradients, frequency transforms, texture, blur, noise, etc. all
need one consistent scalar field to work on, and using color would mean
either tripling every computation (per-channel) for categories where the
spec doesn't ask for that, or picking one channel arbitrarily. Luma is the
standard basis for this whole family of measurements in the image-quality
literature, so that's what's used throughout.

## 4. Per-frame -> per-video: why nothing this framework outputs is "one
   value per frame, times hundreds of frames"

A category extractor's `process_frame` runs once per frame and can return
whatever tree of numbers is natural for that statistic. Storing that raw,
per-frame, across a few hundred frames and sixteen categories would produce
an enormous, unreadable JSON file. Instead:

- **Across frames**: `aggregation.aggregate_over_frames` collapses a list of
  structurally-identical per-frame trees into one tree of the same shape,
  where every leaf becomes `{mean, std, min, max}` computed elementwise over
  the frame axis (via `stats_utils.reduce_stats`). A category that also has
  something to say only once the whole sequence is known (temporal FFT, most
  obviously) implements `finalize()`, called once after every frame -- its
  output is already video-level and isn't touched by the frame-aggregation
  step.
- **Within a frame**: several categories naturally produce "one number per
  sub-thing" where there are far too many sub-things to store individually
  -- 32,400 8x8 patches on a 1080p frame, dozens of DCT blocks, several
  wavelet bands, an 8-filter Gabor bank. These are reduced with the *exact
  same* `stats_utils.reduce_stats` primitive, just applied across patches
  (or blocks, or filters) instead of across frames. "Collapse many samples
  of a statistic into a compact descriptor" is implemented exactly once and
  reused at both granularities -- see `extractors/patch_stats.py`.

The result: every leaf value that actually reaches the JSON output is a
scalar, a short fixed-length array (e.g. a 32-bin histogram, a 64-entry
zigzag DCT profile), or a `{mean, std, min, max}` descriptor of a much
larger population -- never a raw per-pixel or per-frame dump.

## 5. Comparing original vs. captured: one generic tree walk, not sixteen

Because original and captured are each run through their own instance of
the *same* extractor class, their aggregated trees are always structurally
identical. `comparison.merge_with_comparison` (in `comparison.py`) walks both
trees in parallel and, at every leaf, replaces the pair of values with
`{"original": ..., "captured": ..., "comparison": {...}}`. The comparison
sub-object is computed generically from the leaf's shape:

- **scalar leaves** get `absolute_difference` and `relative_difference`.
- **array leaves** (histograms, spectra, zigzag profiles, ...) additionally
  get `rmse`, `normalized_rmse`, `pearson_correlation`, and
  `cosine_similarity`.

No category-specific comparison code exists anywhere. This is also why
`robustness_maps` (category 16) is handled differently: a "robustness map"
*is* already a comparison (it's computed jointly from both frames), so it's
attached to the output directly rather than being run through this
wrapping, which would have compared a comparison against nothing.

Ratios that are undefined (division by ~0) are serialized as JSON `null`
rather than `Infinity`/`NaN` literals -- not every JSON consumer accepts
those, even though Python's `json` module will happily emit them.

## 6. Alignment: the Temporal Frame Matcher preprocessing stage

Originally the videos were documented as already frame-aligned 1:1, with
the code designed so real alignment could be added later without a
rewrite (`build_out/property_list.md`). `build_out/temp_align.md` is that
"later": the captured video may be shifted by a few frames (recording
latency), so a real alignment preprocessing stage now runs before any
feature extraction, by default.

`core.FrameAligner` is the abstract seam: `align(original_path,
captured_path) -> AlignmentResult`, computed once, up front. Feature
extraction only ever consumes `AlignmentResult.pairs` -- an ordered list of
`(original_index, captured_index)` -- so it has no idea whether they came
from assuming index equality or a full similarity search. Two
implementations live in `alignment.py`:

- **`IdentityAligner`** -- frame *i* maps to frame *i*, no pixel
  comparison. The fast path for videos already known to be aligned.
- **`TemporalFrameMatcher`** -- the actual Temporal Frame Matcher: for
  every original frame *i*, searches captured frames in
  `[i - window, i + window]` (default window: 2) and picks the one with
  the highest weighted score, `score = w_ssim * SSIM + w_ncc * NCC`
  (default weights 0.5/0.5 -- chosen because they reproduce
  `temp_align.md`'s own worked examples exactly). This is
  `AnalysisPipeline`'s **default** aligner now; pass `IdentityAligner()`
  explicitly to opt back into the fast, no-search path.

Similarity metrics are their own tiny plugin registry (`SimilarityMetric`,
`@register_metric`), exactly like the sixteen statistics extractors --
"allow additional similarity metrics to be added later" is a new subclass
in `alignment.py`, not a change to `TemporalFrameMatcher` or the pipeline.
SSIM and NCC are both computed on a downscaled grayscale proxy (default
320px wide, `DEFAULT_MATCHING_WIDTH`): alignment only needs to *rank*
candidates, not describe them, so it doesn't need full resolution, and
staying cheap matters given feature extraction alone is already ~8-11s/frame
(section 8) -- alignment adds roughly 0.05-0.1s/frame on top of that,
confirmed by direct measurement, not estimated.

**Streaming, not "decode the whole video twice into memory":**
`TemporalFrameMatcher` reads the original video forward exactly once and
keeps only a small sliding buffer of decoded (and downscaled) captured
frames -- at most `2*window + 1` at a time -- evicting each one once no
future original frame's window can still need it. It does *not* share any
decoding work with the extraction stage that runs afterward (full
resolution, a completely separate pass); that's an accepted, documented
cost of keeping alignment a genuinely independent module (section 9) that
extraction knows nothing about, not an oversight.

**The non-monotonic-mapping problem, and why it needed a real fix (not a
footnote):** unlike `IdentityAligner`, `TemporalFrameMatcher`'s matched
`captured_index` is **not** guaranteed to increase alongside
`original_index` -- it can repeat (two original frames both best-matched
to the same captured frame) or move backward (see the boundary of the
search window, or near-static content where adjacent frames are almost
indistinguishable). `VideoFrameReader.read_at` only supports strictly
forward reads, which was fine when the only aligner was `IdentityAligner`
but breaks the moment a real search produces this. `core.BufferedFrameReader`
wraps the captured-side reader to serve any already-reachable index,
in any order, via a small cache -- populated by decoding forward as
needed, and evicted only once a precomputed suffix-min (over the exact
sequence of captured indices still to be requested) proves nothing
upcoming needs it. Both the serial path and each parallel worker
(`_process_chunk`) use this; verified correct (byte-identical serial vs.
parallel output, including alignment statistics and the frame mapping
itself) on a clip with real motion and a deliberately introduced,
known frame offset.

**Reporting:** `result["temporal_alignment"]` holds the aligner's
`strategy` name and the summary statistics `temp_align.md` asks for
(`percent_offset_0/plus_1/minus_1/plus_2/minus_2`, `offset_histogram`,
`average_offset`, `median_offset`, `maximum_offset`, `max_absolute_offset`
-- the latter added alongside the literal "maximum offset" since a signed
max is easy to misread as "how far out of sync did it get" when it isn't,
`standard_deviation_offset`) -- computed over the **full** video,
independent of `--frame-stride`/`--max-frames` (those only subsample what
feature extraction does afterward; alignment quality is a whole-video
question). The full per-frame mapping (matching `temp_align.md`'s
`{"frame_mapping": [...]}` schema exactly: `original`, `captured`,
`offset`, plus every metric's score and the weighted `score`) is written
to its own file by `analyze.py` (`--frame-mapping-output`, default derived
from `--output`) rather than embedded in the main report, per
`temp_align.md`'s own framing of it as a separate deliverable.

A future aligner (feature matching, perceptual hashing, learned
embeddings, cross-correlation drift estimation, full DTW) is a new
`FrameAligner` subclass in (or alongside) `alignment.py`; nothing else in
this codebase needs to change.

## 7. Deliberate approximations (and why)

A few named techniques in the spec have no viable, honest implementation in
this environment (no internet access, no ability to install packages beyond
the apt-installed numpy/scipy/opencv/scikit-image/PyWavelets stack). Rather
than silently faking them or skipping them, each is implemented as a
clearly-documented, legitimate approximation, in the relevant module's
docstring:

- **Steerable Pyramid, Contourlet, Shearlet, Curvelet** (category 15,
  `extractors/alt_transforms_stats.py`): true implementations require
  CurveLab, ContourletSY (MATLAB-only), or pyshearlab (unmaintained, not
  installable offline). Each is approximated with a legitimate, related
  construction -- oriented filter banks over a Gaussian/Laplacian pyramid,
  sheared Gaussian-derivative kernels, and a polar frequency-tiling scheme
  respectively -- documented per-transform in that module.
- **MTF estimate** (category 11, `extractors/quality_stats.py`): the
  rigorous approach is the ISO 12233 slanted-edge method; what's implemented
  is a simplified function of estimated edge spread width. A real
  slanted-edge MTF estimator would be a natural follow-up, and this
  project's `slanted_edges` test clips are exactly the content it would be
  validated against.
- **"Local histogram stability"** (category 1) and **"local importance" /
  "attention map"** (category 14) are underspecified in the source spec (it
  doesn't define what "local" or "attention map" concretely means
  numerically). Each extractor's docstring states the concrete
  interpretation chosen and why.

Every other named technique (FFT, block DCT, DWT via `db2`, wavelet
packets, LBP/GLCM/Haralick/Gabor/Laws/fractal-dimension/LPQ, Radon,
Fourier-Mellin, log-polar, optical flow, saliency, ...) is a real,
library-backed or directly-implemented computation, not an approximation.

## 8. Performance, and parallelizing across frames

At full resolution (1080p) and every category enabled, this is genuinely
slow -- roughly 8-11s per frame per video side, dominated by texture
(GLCM/Gabor/LPQ), gradient, and the alternative-transforms category. That's
fine for the few-second synthetic test clips this framework targets; it is
not fine for minutes of full-length footage at every single frame (see
`--frame-stride`/`--max-frames` on `analyze.py` for subsampling instead).

`AnalysisPipeline(workers=N)` splits the aligned frame-pair sequence into
`N` contiguous chunks and processes each in its own worker process
(`concurrent.futures.ProcessPoolExecutor`). This is safe because every
category except `temporal` is embarrassingly parallel across frames --
`process_frame`/`process_pair` for frame *i* never depends on any frame but
*i* (and, for `temporal` specifically, *i-1*). Two things make this work
without every extractor needing to know about it:

- **The `temporal` category's frame-to-frame comparisons** (needs frame
  *i-1*): each worker chunk (other than the first) is handed one "warm-up"
  pair -- the last pair of the *previous* chunk -- purely to seed
  `previous_original`/`previous_captured` for its first iteration. That
  warm-up pair's own result isn't recorded; it already belongs to the
  previous chunk.
- **The `temporal` category's `finalize()`** (needs the *whole* video's
  brightness signal for the temporal FFT): no single worker sees the whole
  video, so `finalize()` can't just be called per-chunk. `FeatureExtractor`
  exposes two extra hooks for exactly this --
  `sequence_state()` (whatever ordered per-frame data `finalize()` needs;
  default `[]`) and `finalize_from_sequence(sequence)` (compute `finalize()`'s
  output from an explicit, externally-supplied sequence; default: ignore it
  and call `finalize()`). Every worker's `sequence_state()` is concatenated
  in chronological chunk order, and a single fresh instance finalizes once
  from that merged sequence. Every category except `temporal` uses the
  defaults and is unaffected -- this is why parallelism doesn't require
  touching the other fifteen categories.

`VideoFrameReader.seek()` (OpenCV frame-index seeking, not guaranteed
byte-exact for every codec/container the way the forward-only `read_at`
used elsewhere is) lets each worker jump straight to its chunk's start
instead of grab-looping from frame 0.

Serial (`workers=1`, the default) and parallel execution are verified to
produce numerically identical output (checked leaf-by-leaf across all
~100k values in a test run, including with `--frame-stride` combined with
multiple workers) -- parallelism only changes wall-clock time, never the
result. Measured speedup on a 12-thread (2P+8E hybrid) machine was ~2.4x
with 4 workers on a 4-frame sample; expect worse-than-linear scaling in
general on hybrid CPUs, and diminishing returns as chunk size shrinks
(each worker pays a fixed process-startup cost, so splitting a handful of
frames across many workers is not worth it -- this matters most for long
videos with many frames per worker).

## 9. Adding a new extractor

1. Create `extractors/my_new_thing.py`.
2. Subclass `FeatureExtractor` (or `PairFeatureExtractor` if it's inherently
   a joint original/captured computation), set a unique `category` string,
   implement `process_frame` (and `finalize` if it needs whole-sequence
   data), decorate the class with `@register_extractor`
   (`@register_pair_extractor` for pair extractors).
3. Build every statistic out of `stats_utils` primitives where possible.
4. Make sure `process_frame` returns the same set of keys and array shapes
   on every call for a given video -- `aggregation.py` assumes this.
5. If `finalize()` needs whole-sequence data (like `temporal` does), split
   it into `sequence_state()`/`finalize_from_sequence()` (see section 8) so
   it stays correct under `workers>1`, not just `workers=1`.
6. Add `from . import my_new_thing` to `extractors/__init__.py`.

`pipeline.py`, `aggregation.py`, and `comparison.py` never need to change.
