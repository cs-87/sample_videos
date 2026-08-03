"""Distribution-comparison metrics for HISTOGRAM features -- every
extractor category's ``histogram``/``*_histogram`` fields are already
normalized probability-mass arrays (property_analysis's
``stats_utils.histogram``), which is exactly the input these classic
distribution-distance measures expect. Generic vector metrics (Pearson,
cosine, Spearman) don't capture distribution-shape differences the way
these do -- that's the point of giving histograms their own metric set.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance

from ..feature_model import FeatureType, Polarity
from .core import FeatureMetric, register_metric

_EPS = 1e-12


def _as_normalized(values) -> Optional[np.ndarray]:
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0 or np.any(arr < 0):
        return None
    total = arr.sum()
    if total <= 0:
        return None
    return arr / total


@register_metric
class ChiSquareDistanceMetric(FeatureMetric):
    """Pearson's chi-square distance between two histograms:
    ``0.5 * sum((p - q)^2 / (p + q))``. 0 for identical distributions,
    unbounded above; sensitive to differences concentrated in a few bins.
    """
    name = "histogram_chi_square_distance"
    applies_to = (FeatureType.HISTOGRAM,)
    polarity = Polarity.LOWER_IS_BETTER

    def compute(self, original, captured) -> Optional[float]:
        p, q = _as_normalized(original), _as_normalized(captured)
        if p is None or q is None or p.shape != q.shape:
            return None
        denom = p + q
        terms = np.where(denom > _EPS, np.square(p - q) / np.where(denom > _EPS, denom, 1.0), 0.0)
        return float(0.5 * terms.sum())


@register_metric
class JensenShannonDistanceMetric(FeatureMetric):
    """Jensen-Shannon distance (sqrt of JS divergence, base 2): symmetric,
    bounded in [0, 1]. 0 for identical distributions.
    """
    name = "histogram_jensen_shannon_distance"
    applies_to = (FeatureType.HISTOGRAM,)
    polarity = Polarity.LOWER_IS_BETTER

    def compute(self, original, captured) -> Optional[float]:
        p, q = _as_normalized(original), _as_normalized(captured)
        if p is None or q is None or p.shape != q.shape:
            return None
        value = float(jensenshannon(p, q, base=2))
        return value if np.isfinite(value) else None


@register_metric
class BhattacharyyaDistanceMetric(FeatureMetric):
    """Bhattacharyya distance: ``-ln(sum(sqrt(p * q)))``. 0 for identical
    distributions, unbounded above (like chi-square, but weights the
    overlap of the two distributions' *shapes* rather than per-bin
    squared differences).
    """
    name = "histogram_bhattacharyya_distance"
    applies_to = (FeatureType.HISTOGRAM,)
    polarity = Polarity.LOWER_IS_BETTER

    def compute(self, original, captured) -> Optional[float]:
        p, q = _as_normalized(original), _as_normalized(captured)
        if p is None or q is None or p.shape != q.shape:
            return None
        bc = float(np.sum(np.sqrt(p * q)))
        bc = min(max(bc, _EPS), 1.0)
        return float(-np.log(bc))


@register_metric
class HistogramEarthMoversDistanceMetric(FeatureMetric):
    """1D Earth Mover's / Wasserstein distance, treating bin index as
    position -- captures "the mass shifted to a nearby bin" gracefully,
    unlike per-bin measures (chi-square/Bhattacharyya) which penalize a
    one-bin shift as harshly as a scattered redistribution.
    """
    name = "histogram_earth_movers_distance"
    applies_to = (FeatureType.HISTOGRAM,)
    polarity = Polarity.LOWER_IS_BETTER

    def compute(self, original, captured) -> Optional[float]:
        p, q = _as_normalized(original), _as_normalized(captured)
        if p is None or q is None or p.shape != q.shape:
            return None
        positions = np.arange(p.size, dtype=np.float64)
        return float(wasserstein_distance(positions, positions, u_weights=p, v_weights=q))
