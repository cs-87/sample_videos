"""Metrics for VECTOR / HISTOGRAM / TEMPORAL_SEQUENCE / COEFFICIENT_MATRIX
features -- anything stored as a 1D numeric array. property_analysis
already computes Pearson correlation and cosine similarity per video (in
its own ``comparison`` field, reused directly rather than recomputed --
see ``aggregation.py``); Spearman is the one standard vector-similarity
measure it doesn't compute, so it's added here.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import stats as scipy_stats

from ..feature_model import FeatureType, Polarity
from .core import FeatureMetric, register_metric


@register_metric
class SpearmanCorrelationMetric(FeatureMetric):
    """Rank correlation: robust to monotonic-but-nonlinear drift between
    original and captured values that Pearson (linear) can understate.
    """
    name = "spearman_correlation"
    applies_to = (FeatureType.VECTOR, FeatureType.HISTOGRAM, FeatureType.TEMPORAL_SEQUENCE, FeatureType.COEFFICIENT_MATRIX)
    polarity = Polarity.HIGHER_IS_BETTER

    def compute(self, original, captured) -> Optional[float]:
        a = np.asarray(original, dtype=np.float64).ravel()
        b = np.asarray(captured, dtype=np.float64).ravel()
        if a.size < 2 or a.size != b.size or np.allclose(a, a[0]) or np.allclose(b, b[0]):
            return None
        result = scipy_stats.spearmanr(a, b)
        value = float(result.statistic)
        return value if np.isfinite(value) else None
