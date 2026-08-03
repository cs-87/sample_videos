# Robustness Ranking — Design

## 1. What this is, and its relationship to property_analysis

Given a folder of `property_analysis/analyze.py` result JSON files (one
per original/captured video pair), this project ranks every measured
statistic ("feature") by how robustly it survives camera capture, across
however many different videos/content types are in that folder.

It is a **second, independent project** (`build_out/rank.md`): it depends
only on the JSON *schema* `analyze.py` produces (documented in
`ranking/feature_model.py`), not on any of that project's code. If
property_analysis's output format ever changes, `feature_model.py` is the
one file that needs to change here — nothing else in this project knows
what the source JSON looks like.

This project does not compute anything from raw video — it only reads
already-computed original/captured statistics and reasons about how they
behave *across* many videos. property_analysis answers "how different was
X between this original and this capture"; this project answers "does X
behave the same way regardless of content, or is it only trustworthy
sometimes."

## 2. Why "do not simply use mean absolute difference"

A feature that's always off by 2% is more useful (as a robustness signal,
or as a watermark carrier) than one that's off by 0.5% on some videos and
20% on others, even if their *average* error is similar — the second
feature's error is unpredictable, so you can't tell, on any given new
video, whether it will be reliable. rank.md's own example makes this
explicit. A single mean-absolute-difference number can't distinguish
these two cases; a robustness score needs at least two axes: how small is
the typical error (**fidelity**), and how *consistent* is that error
across different content (**consistency**). See `scoring.py`.

## 3. Feature discovery: two leaf shapes, one walker

property_analysis's JSON is extremely regular by construction (see its own
ANALYSIS_DESIGN.md): every category's leaves are one of exactly two
shapes, distinguished purely by dict key set — no per-category
special-casing needed beyond that:

- `{"original": ..., "captured": ..., "comparison": {...}}` — every
  category except `robustness_maps`. A real original value and a real
  captured value.
- `{"mean": ..., "std": ..., "min": ..., "max": ...}` with a **scalar**
  value — `robustness_maps`' own already-comparison-like fields
  (`mean_absolute_difference`, `max_absolute_difference`,
  `spatial_correlation`): there's no separate "original" to compare
  against, the value already *is* a similarity/error measure (`kind =
  DIRECT` in `feature_model.py`, vs. `kind = COMPARISON` for the first
  shape). The same shape with a **2D-array** value
  (`original_map`/`captured_map`/`difference_map`) is routed to the
  robustness atlas (section 7) instead of per-feature ranking, since
  averaging *is* the atlas.

`feature_model.discover_features` walks every loaded video's JSON once and
builds one `FeatureRecord` per unique `(category, path)`, accumulating one
`FeatureObservation` per video that had data for it.

## 4. Automatic feature-type detection, and type-appropriate metrics

Feature type is inferred from the **shape and name** of the stored value,
not hardcoded per category (`feature_model._infer_comparison_feature_type`):

| Stored value | Inferred type |
|---|---|
| scalar | `SCALAR` |
| 1D list, key contains "histogram" | `HISTOGRAM` |
| 1D list, category is `temporal` | `TEMPORAL_SEQUENCE` |
| 1D list, key contains "per_coefficient", length is a perfect square | `COEFFICIENT_MATRIX` (reshaped back to its natural 2D grid) |
| 1D list, otherwise | `VECTOR` |
| nested list (2D) | `SPATIAL_MAP` (robustness_maps only, routed to the atlas) |

Metrics are their own plugin registry (`ranking/metrics/`, mirroring
property_analysis's own extractor-plugin pattern): every `FeatureMetric`
declares which `FeatureType`s it applies to, and `metrics_for(feature_type)`
returns exactly those — "automatically determine appropriate comparison
metrics for different feature types" (rank.md) is this dispatch, and a new
metric or feature type is a new file, not a change here.

- **Every** comparison-kind feature reuses property_analysis's own
  precomputed `comparison` fields (`relative_difference`, and for
  vector-shaped values also `normalized_rmse`, `pearson_correlation`,
  `cosine_similarity`) as one more input signal, rather than recomputing
  them — avoiding duplicated logic against property_analysis's own
  `comparison.py`.
- **VECTOR / HISTOGRAM / TEMPORAL_SEQUENCE / COEFFICIENT_MATRIX** add
  **Spearman rank correlation** (robust to monotonic-but-nonlinear drift
  that Pearson understates).
- **HISTOGRAM** additionally gets four real distribution-distance
  measures generic vector metrics don't capture: chi-square distance,
  Jensen-Shannon distance, Bhattacharyya distance, 1D Earth Mover's
  distance (`metrics/histogram_metrics.py`).
- **COEFFICIENT_MATRIX** additionally gets structural similarity (SSIM) on
  the value reshaped back to its natural 2D grid — sees whether the
  low-vs-high-frequency coefficient *pattern* survived, not just whether
  the flattened numbers correlate (`metrics/matrix_metrics.py`).
- **SCALAR** features get one thing no per-video metric can: a
  **cross-video** correlation (Pearson + Spearman) between the sequence of
  original values and the sequence of captured values, one pair per video
  — "does captured track original predictably across diverse content,"
  computed once per feature in `aggregation.cross_video_scalar_correlation`,
  not per video.

## 5. Cross-video aggregation: median/MAD, not mean/std, by default

For each feature, every per-video metric value becomes one sample in a
`MetricSeries`. `aggregation.summarize` reduces that series, across
videos, into: mean, **median**, std, **MAD** (scaled by 1.4826 to be a
normal-consistent robust std estimate), CV (`std/|mean|`), **robust CV**
(`MAD/|median|`), min/max, and a t-distribution confidence interval on the
mean (not a normal approximation — correct, wider coverage for small video
counts, no hardcoded "need N ≥ 30" assumption).

**This is where "outlier resistance" (rank.md item #10) actually happens.**
Rather than a separate bolt-on "outlier score," median and MAD are used as
the *primary* central-tendency/spread measures feeding the ranking — one
anomalous video's number doesn't get to dominate a median the way it would
a mean. Mean/std/CI are still computed and reported (for transparency, and
because a confidence interval is inherently mean-based), just not used as
the primary robustness signal.

## 6. The 0-100 score: percentile rank, not fixed thresholds

rank.md explicitly asks to "avoid hardcoded thresholds" and "design a
statistically meaningful robustness score." There is no universal constant
for "a relative_difference of 0.02 is good" — it depends entirely on what
range of errors this specific analysis run actually produced, and on the
metric (an 0.02 relative_difference and an 0.02 chi-square distance mean
completely different things). So every raw signal is converted to a
**percentile rank** (0 = worst-in-this-run, 1 = best-in-this-run) *within
its own metric name's distribution across every feature in this run*,
before anything is combined (`scoring._percentile_rank_oriented`, via
`scipy.stats.rankdata`). This is the concrete mechanism that satisfies
"avoid hardcoded thresholds": the score adapts automatically to whatever
data is actually present.

Two dimensions, each an average of that feature's available percentile
ranks:
- **Fidelity** — rank of each metric's robust central tendency (median),
  oriented by that metric's own declared polarity (lower error / higher
  correlation = better). Cross-video scalar correlations fold in here too.
- **Consistency** — rank of each metric's robust CV, **always**
  lower-is-better regardless of the underlying metric's own polarity
  (variability is always bad, whichever direction the metric itself
  points). This is the dimension that directly implements rank.md's "2%
  every time beats 0.5%-to-20%" example — verified against that exact
  scenario: a constant-2%-error feature has CV≈0 (best possible
  consistency rank) and a lower median error, so it outranks a
  wildly-swinging feature on *both* axes regardless of the fidelity/
  consistency weight split.

`robustness_score = 100 * (0.5 * fidelity + 0.5 * consistency)` — equal
weighting (`FIDELITY_WEIGHT`/`CONSISTENCY_WEIGHT`, named constants, not
buried), chosen because there's no ground-truth dataset to tune weights
against, and the rank.md example holds regardless of the exact split
(verified above), so an untuned 50/50 default is the honest choice rather
than a specific ratio dressed up as principled.

**Confidence** (reported separately, since rank.md asks for it as its own
column) is 0-100 from how tight each metric's confidence interval is
relative to its own natural scale (1.0 for a correlation-like metric
bounded in [-1, 1]; the metric's own mean magnitude for an error-like one,
falling back to 1.0 if that mean is ~0 so a near-perfect feature doesn't
divide by zero) — narrower CI relative to scale ⇒ higher confidence,
adapting to sample count automatically rather than a hardcoded "need N
videos" rule.

## 7. Category grouping and the robustness atlas

`categories.py` is a plain dict mapping property_analysis's 16 raw
categories (plus `robustness_maps`' 8 map-kinds, individually) onto
rank.md's 10 report groups (Pixel, Gradient, FFT, DCT, Wavelet, Texture,
Blur, Noise, Temporal, Transforms) — adding a new raw category later is
one dict entry; an unmapped one falls into "Other" rather than erroring.

The **robustness atlas** (rank.md item #10) is a literal elementwise mean,
across every video, of each robustness-map kind's spatial difference grid
(`atlas.build_atlas`) — "average all robustness maps from all videos to
identify which image regions consistently survive camera capture." The
FFT atlas map is a built-in sanity check worth knowing about: its averaged
difference map should show a low-difference region at the spectrum
*center* (low spatial frequencies survive blur/compression far better than
high ones) — confirmed visually on the real 6-video fixture set this
project was validated against.

## 8. The watermark recommendation

rank.md requires the report to answer "if I were designing a watermark
today, where and in which transform domain should I embed information,"
with quantitative evidence. `report.build_watermark_recommendation`:

1. Restricts the "which domain" question to the report groups that are
   actually embeddable transform domains (DCT, Wavelet, FFT, Transforms —
   not Pixel/Texture/Blur/Noise/Temporal, which describe image *quality*,
   not a domain you embed coefficients into), ranks them by mean
   robustness score, and names the single highest-scoring *individual
   feature* within the winning domain as the concrete "where."
2. Ranks robustness-map kinds by their atlas's mean difference, and
   describes the most-robust cell's location in the frame (`atlas.
   describe_region`: a geometric top/bottom/left/right/center label from
   dividing the frame into thirds — a structural convention, not a tuned
   statistical cutoff) as the concrete spatial "where."
3. States both, in one narrative, with the exact scores/medians/consistency
   percentages/video counts behind each claim attached — never an
   unsupported assertion.

## 9. Visualizations

`visualize.py` renders, from the already-computed report/atlas data (no
statistics computed in this module — it only draws):
boxplot of robustness score by category, an overall score histogram, a
category-level correlation heatmap (Spearman correlation of each report
group's feature-score distribution against every other group's — a
practical proxy, at category granularity, for "do these categories tend
to degrade together," see that function's docstring for exactly what it
does and doesn't measure), a PCA scatter (SVD-based, no scikit-learn
dependency, over each feature's `[fidelity, consistency, confidence,
robustness_score]` — a uniform 4D space available for every feature
regardless of its underlying metric count/type, unlike raw per-metric
values which differ between e.g. a scalar and a histogram feature), and
the robustness atlas heatmap grid.

## 10. Adding a new feature category or metric

- **New property_analysis extractor category**: nothing to do here unless
  it needs a specific report-group home — add one line to
  `categories.RAW_CATEGORY_TO_REPORT_GROUP` (or it lands in "Other" and is
  still ranked, just not pre-classified). Its features are discovered
  automatically as long as its leaves follow the `{original, captured,
  comparison}` convention every property_analysis extractor already uses.
- **New similarity/robustness metric**: new `FeatureMetric` subclass in
  `ranking/metrics/`, declaring `applies_to` and `polarity`, decorated
  with `@register_metric`, imported once from `metrics/__init__.py`.
  `aggregation.py`/`scoring.py` pick it up automatically.
