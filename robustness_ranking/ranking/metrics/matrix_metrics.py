"""Structural-consistency metric for COEFFICIENT_MATRIX features --
property_analysis stores block-transform coefficient grids (DCT/DWT+DCT's
``energy_per_coefficient``/``variance_per_coefficient``) as a flat,
row-major length-N array where N is a perfect square (see
``feature_model._infer_comparison_feature_type``); reshaping back to its
natural 2D layout lets a *spatial-structure-aware* metric (SSIM, same
technique used throughout property_analysis itself for image content) see
whether the low-vs-high-frequency coefficient *pattern* survived, not just
whether the flattened values correlate.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from skimage.metrics import structural_similarity

from ..feature_model import FeatureType, Polarity
from .core import FeatureMetric, register_metric


@register_metric
class CoefficientGridStructuralSimilarityMetric(FeatureMetric):
    name = "coefficient_grid_structural_similarity"
    applies_to = (FeatureType.COEFFICIENT_MATRIX,)
    polarity = Polarity.HIGHER_IS_BETTER

    def compute(self, original, captured) -> Optional[float]:
        a = np.asarray(original, dtype=np.float64).ravel()
        b = np.asarray(captured, dtype=np.float64).ravel()
        if a.size != b.size or a.size == 0:
            return None
        side = int(round(a.size ** 0.5))
        if side * side != a.size or side < 2:
            return None
        grid_a, grid_b = a.reshape(side, side), b.reshape(side, side)
        data_range = float(max(grid_a.max(), grid_b.max()) - min(grid_a.min(), grid_b.min()))
        if data_range <= 0:
            return 1.0 if np.allclose(grid_a, grid_b) else None
        value = structural_similarity(grid_a, grid_b, data_range=data_range)
        return float(value) if np.isfinite(value) else None
