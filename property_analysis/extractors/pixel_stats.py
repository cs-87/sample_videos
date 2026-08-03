"""Category 1: Pixel statistics (property_list.md section 1).

Operates on the frame's grayscale/luma view, matching every other category
in this framework (see ANALYSIS_DESIGN.md for why luma is the common basis).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .. import stats_utils
from ..core import FrameContext, FeatureExtractor, register_extractor

#: Grid used for "local histogram stability". The spec doesn't define what
#: "local" means here; this framework treats it as a *spatial* homogeneity
#: measure -- how well each region's histogram matches the frame's global
#: histogram -- which is a distinct question from the per-patch statistics
#: computed in category 2 (different grid, different purpose: distribution
#: shape agreement, not per-region moments).
_STABILITY_GRID: Tuple[int, int] = (4, 4)


@register_extractor
class PixelStatisticsExtractor(FeatureExtractor):
    category = "pixel_statistics"

    def process_frame(self, ctx: FrameContext) -> Dict[str, object]:
        gray = ctx.frame.gray
        result = stats_utils.basic_stats(gray)
        result["local_histogram_stability"] = _local_histogram_stability(gray)
        return result


def _local_histogram_stability(gray: np.ndarray, grid: Tuple[int, int] = _STABILITY_GRID) -> Dict[str, float]:
    global_hist = stats_utils.histogram(gray)
    correlations: List[float] = []

    h, w = gray.shape
    grid_rows, grid_cols = grid
    block_h, block_w = h // grid_rows, w // grid_cols
    if block_h == 0 or block_w == 0:
        return {"mean_correlation_to_global": 0.0, "std_correlation_to_global": 0.0}

    for r in range(grid_rows):
        for c in range(grid_cols):
            block = gray[r * block_h:(r + 1) * block_h, c * block_w:(c + 1) * block_w]
            block_hist = stats_utils.histogram(block)
            correlations.append(stats_utils.pearson_correlation(global_hist, block_hist))

    return {
        "mean_correlation_to_global": float(np.mean(correlations)),
        "std_correlation_to_global": float(np.std(correlations)),
    }
