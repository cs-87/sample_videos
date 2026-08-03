"""Combines every feature's cross-video ``MetricSummary``/correlation data
(``aggregation.py``) into one 0-100 robustness score, per rank.md's
explicit requirement to design "a statistically meaningful robustness
score" that isn't just mean absolute difference, and to "avoid hardcoded
thresholds."

**Normalization: percentile rank, not a fixed cutoff.** A raw
"relative_difference of 0.02" is only informative in relation to every
other feature's relative_difference in *this* dataset -- there's no
universal "0.02 is good" constant that holds across arbitrary content and
metric types. So every raw signal is converted to a percentile rank
(0 = worst-in-this-run, 1 = best-in-this-run) *within its own metric name's
distribution across all features*, before anything is combined. This is
literally threshold-free: it adapts automatically to whatever range of
errors/correlations this specific analysis run actually produced.

**Two dimensions, then combined:**
- **Fidelity** -- percentile rank of each metric's robust central tendency
  (median across videos), oriented by the metric's own polarity (lower
  error / higher correlation = better).
- **Consistency** -- percentile rank of each metric's robust coefficient
  of variation across videos (``robust_cv``, falling back to ``cv``),
  *always* lower-is-better regardless of the underlying metric's polarity,
  since "how much does this metric's value swing from video to video" is
  itself always a "smaller is more consistent" question. This is what
  rank.md's own example ("changes by 2% on every video should rank higher
  than one that changes by 0.5% sometimes and 20% on others") is asking
  the score to capture -- verified against that exact scenario, see
  RANK_DESIGN.md.

Combined via a simple, equally-weighted average
(``FIDELITY_WEIGHT``/``CONSISTENCY_WEIGHT``, both named constants, not
buried magic numbers) -- deliberately not tuned/overfit to any particular
dataset, since there's no ground truth to tune against.

**Outlier resistance** (rank.md item #10) is achieved *upstream*, in
``aggregation.py``, by using median/MAD instead of mean/std as the primary
central-tendency/spread measures that feed this ranking -- not as a
separate score dimension here, which would either duplicate that or need
its own arbitrary threshold.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from scipy import stats as scipy_stats

from .aggregation import FeatureStats
from .feature_model import Polarity

FIDELITY_WEIGHT = 0.5
CONSISTENCY_WEIGHT = 0.5

_EPS = 1e-12


@dataclass
class FeatureScore:
    feature_key: str
    fidelity: float          # 0-100
    consistency: float       # 0-100
    robustness_score: float  # 0-100
    confidence: float        # 0-100
    n_videos: int
    n_signals: int           # how many metric/correlation signals contributed


def _percentile_rank_oriented(values_by_key: Dict[str, float], higher_is_better: bool) -> Dict[str, float]:
    """0 = worst value in ``values_by_key``, 1 = best -- see module
    docstring. Ties share the average rank (``scipy.stats.rankdata``'s
    default), so identical values never get an arbitrary tie-break order.
    """
    keys = list(values_by_key.keys())
    if len(keys) == 1:
        return {keys[0]: 1.0}

    values = np.array([values_by_key[k] for k in keys], dtype=np.float64)
    ranks = scipy_stats.rankdata(values, method="average")
    base = (ranks - 1.0) / (len(values) - 1.0)  # 0 = smallest raw value, 1 = largest
    oriented = base if higher_is_better else (1.0 - base)
    return {k: float(v) for k, v in zip(keys, oriented)}


def _confidence(stats: FeatureStats) -> float:
    """0-100: how tight is each metric's confidence interval relative to
    its own scale. A correlation-like metric's natural scale is bounded
    ([-1, 1], so relative to a width of 1.0); an error-like metric's scale
    is its own magnitude (falling back to 1.0 if that magnitude is ~0, so
    a near-perfect, near-zero-error feature doesn't produce a division by
    zero) -- not a hardcoded "good CI width" constant, just each metric's
    own unit.
    """
    if not stats.metric_summaries:
        return 0.0
    per_metric = []
    for summary in stats.metric_summaries.values():
        half_width = (summary.ci_high - summary.ci_low) / 2.0
        scale = abs(summary.mean) if abs(summary.mean) > _EPS else 1.0
        relative_half_width = min(half_width / scale, 1.0)
        per_metric.append(1.0 - relative_half_width)
    return float(np.mean(per_metric)) * 100.0


def compute_scores(stats_by_key: Dict[str, FeatureStats]) -> Dict[str, FeatureScore]:
    metric_central: Dict[str, Dict[str, float]] = defaultdict(dict)
    metric_cv: Dict[str, Dict[str, float]] = defaultdict(dict)
    metric_polarity: Dict[str, Polarity] = {}
    correlation_values: Dict[str, Dict[str, float]] = defaultdict(dict)

    for key, stats in stats_by_key.items():
        for metric_name, summary in stats.metric_summaries.items():
            metric_central[metric_name][key] = summary.median
            metric_polarity[metric_name] = summary.polarity
            cv = summary.robust_cv if summary.robust_cv is not None else summary.cv
            if cv is not None:
                metric_cv[metric_name][key] = cv
        for corr_name, value in stats.cross_video_correlations.items():
            correlation_values[corr_name][key] = value

    fidelity_ranks = {
        name: _percentile_rank_oriented(values, higher_is_better=(metric_polarity[name] == Polarity.HIGHER_IS_BETTER))
        for name, values in metric_central.items()
    }
    # A correlation is always "higher is better" by construction here.
    fidelity_ranks.update({
        name: _percentile_rank_oriented(values, higher_is_better=True)
        for name, values in correlation_values.items()
    })
    # Consistency (low cross-video variance) is always "lower is better",
    # independent of what the underlying metric's own polarity is.
    consistency_ranks = {
        name: _percentile_rank_oriented(values, higher_is_better=False)
        for name, values in metric_cv.items()
    }

    scores: Dict[str, FeatureScore] = {}
    for key, stats in stats_by_key.items():
        fidelity_signals: List[float] = [
            fidelity_ranks[name][key] for name in stats.metric_summaries if key in fidelity_ranks.get(name, {})
        ]
        fidelity_signals += [
            fidelity_ranks[name][key] for name in stats.cross_video_correlations if key in fidelity_ranks.get(name, {})
        ]
        consistency_signals: List[float] = [
            consistency_ranks[name][key] for name in stats.metric_summaries if key in consistency_ranks.get(name, {})
        ]

        fidelity = float(np.mean(fidelity_signals)) if fidelity_signals else 0.0
        consistency = float(np.mean(consistency_signals)) if consistency_signals else 0.0
        robustness_score = 100.0 * (FIDELITY_WEIGHT * fidelity + CONSISTENCY_WEIGHT * consistency)

        scores[key] = FeatureScore(
            feature_key=key,
            fidelity=fidelity * 100.0,
            consistency=consistency * 100.0,
            robustness_score=robustness_score,
            confidence=_confidence(stats),
            n_videos=stats.n_videos,
            n_signals=len(fidelity_signals) + len(consistency_signals),
        )

    return scores
