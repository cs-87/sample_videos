"""Turns one feature's per-video observations into cross-video statistics
-- the actual "variance across all videos" / "stability across different
content" / "coefficient of variation" signals rank.md asks for.

Every per-video "how similar were original and captured this time" number
(whether reused from property_analysis's own precomputed ``comparison``
field, or newly computed here via the ``metrics`` registry) becomes one
``MetricSeries`` sample per video. ``summarize`` then reduces that series,
across videos, into robust central-tendency/spread statistics --
deliberately median/MAD-based rather than mean/std-based by default, since
that *is* how "outlier resistance" (rank.md's item #10) is achieved here:
one anomalous video's score doesn't get to dominate a robust median the
way it would a plain mean. Mean/std are still reported alongside (for
transparency + the confidence-interval calculation, which is a
mean-based construct by definition), just not used as the primary
robustness signal.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from scipy import stats as scipy_stats

from .feature_model import FeatureKind, FeatureRecord, FeatureType, Polarity
from .metrics import metrics_for

#: 1.4826 makes MAD a consistent estimator of the standard deviation for
#: normally-distributed data -- the standard scaling constant, not a tuned
#: parameter.
_MAD_TO_STD = 1.4826
_EPS = 1e-12

_PRECOMPUTED_FIELDS = {
    "relative_difference": Polarity.LOWER_IS_BETTER,
    "normalized_rmse": Polarity.LOWER_IS_BETTER,
    "pearson_correlation": Polarity.HIGHER_IS_BETTER,
    "cosine_similarity": Polarity.HIGHER_IS_BETTER,
}


@dataclass
class MetricSeries:
    polarity: Polarity
    samples: Dict[str, float]


@dataclass
class MetricSummary:
    polarity: Polarity
    n_videos: int
    mean: float
    median: float
    std: float
    mad: float
    cv: Optional[float]
    robust_cv: Optional[float]
    minimum: float
    maximum: float
    ci_low: float
    ci_high: float


@dataclass
class FeatureStats:
    record: FeatureRecord
    metric_summaries: Dict[str, MetricSummary]
    cross_video_correlations: Dict[str, float]

    @property
    def n_videos(self) -> int:
        """Total distinct videos with *any* observation for this feature
        (individual metrics may have fewer valid samples, e.g. a
        correlation that's undefined for one constant-valued video).
        """
        return len(self.record.observations)


def build_metric_series(record: FeatureRecord) -> Dict[str, MetricSeries]:
    series: Dict[str, MetricSeries] = {}

    if record.kind == FeatureKind.DIRECT:
        samples: Dict[str, float] = {}
        polarity = Polarity.LOWER_IS_BETTER
        for video_id, obs in record.observations.items():
            if obs.direct_value is None:
                continue
            samples[video_id] = float(obs.direct_value)
            if obs.direct_polarity is not None:
                polarity = obs.direct_polarity
        if samples:
            series["direct_value"] = MetricSeries(polarity=polarity, samples=samples)
        return series

    for field_name, polarity in _PRECOMPUTED_FIELDS.items():
        samples = {}
        for video_id, obs in record.observations.items():
            value = obs.precomputed_comparison.get(field_name)
            if value is None:
                continue
            samples[video_id] = float(value)
        if samples:
            series[field_name] = MetricSeries(polarity=polarity, samples=samples)

    for metric in metrics_for(record.feature_type):
        samples = {}
        for video_id, obs in record.observations.items():
            value = metric.compute(obs.original, obs.captured)
            if value is None:
                continue
            samples[video_id] = float(value)
        if samples:
            series[metric.name] = MetricSeries(polarity=metric.polarity, samples=samples)

    return series


def cross_video_scalar_correlation(record: FeatureRecord) -> Dict[str, float]:
    """For SCALAR comparison features only: correlate the *sequence* of
    original values against captured values across videos (one pair per
    video) -- "does captured track original predictably across diverse
    content", distinct from every other per-video metric above (which
    compares one video's two values/arrays against each other, not one
    feature's behavior across videos).
    """
    if record.feature_type != FeatureType.SCALAR or record.kind != FeatureKind.COMPARISON:
        return {}

    originals, captureds = [], []
    for obs in record.observations.values():
        if obs.original is None or obs.captured is None:
            continue
        originals.append(float(obs.original))
        captureds.append(float(obs.captured))

    # A correlation coefficient is only meaningful with several points and
    # non-degenerate (non-constant) inputs -- this is a mathematical
    # requirement of the statistic itself, not a tunable quality bar.
    if len(originals) < 3:
        return {}
    o_arr, c_arr = np.asarray(originals), np.asarray(captureds)
    if np.allclose(o_arr, o_arr[0]) or np.allclose(c_arr, c_arr[0]):
        return {}

    result: Dict[str, float] = {}
    pearson = float(np.corrcoef(o_arr, c_arr)[0, 1])
    if np.isfinite(pearson):
        result["cross_video_pearson_correlation"] = pearson
    spearman = float(scipy_stats.spearmanr(o_arr, c_arr).statistic)
    if np.isfinite(spearman):
        result["cross_video_spearman_correlation"] = spearman
    return result


def summarize(series: MetricSeries, confidence_level: float = 0.95) -> Optional[MetricSummary]:
    values = np.array(list(series.samples.values()), dtype=np.float64)
    n = values.size
    if n == 0:
        return None

    mean = float(values.mean())
    median = float(np.median(values))
    std = float(values.std(ddof=1)) if n > 1 else 0.0
    mad = float(np.median(np.abs(values - median)) * _MAD_TO_STD)

    cv = float(std / abs(mean)) if abs(mean) > _EPS else None
    robust_cv = float(mad / abs(median)) if abs(median) > _EPS else None

    if n > 1 and std > 0:
        # t-distribution, not normal: correct (wider, honest) coverage for
        # small N instead of assuming enough samples for a normal
        # approximation -- no hardcoded "need N >= 30" rule.
        sem = std / np.sqrt(n)
        ci_low, ci_high = scipy_stats.t.interval(confidence_level, df=n - 1, loc=mean, scale=sem)
    else:
        ci_low = ci_high = mean

    return MetricSummary(
        polarity=series.polarity,
        n_videos=n,
        mean=mean, median=median, std=std, mad=mad,
        cv=cv, robust_cv=robust_cv,
        minimum=float(values.min()), maximum=float(values.max()),
        ci_low=float(ci_low), ci_high=float(ci_high),
    )


def build_feature_stats(record: FeatureRecord) -> FeatureStats:
    series = build_metric_series(record)
    summaries = {name: summarize(s) for name, s in series.items()}
    summaries = {name: summary for name, summary in summaries.items() if summary is not None}
    correlations = cross_video_scalar_correlation(record)
    return FeatureStats(record=record, metric_summaries=summaries, cross_video_correlations=correlations)
