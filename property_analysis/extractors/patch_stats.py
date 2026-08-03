"""Category 2: Local patch statistics (property_list.md section 2).

For each patch size, every non-overlapping patch in the frame gets its own
mean/variance/std/entropy/median/MAD/contrast/dynamic-range/histogram/
energy -- computed fully vectorized (no per-patch Python loop, see
``stats_utils.batched_*``) since a size-8 patch grid on a 1080p frame is
32,400 patches. Storing every one of those per frame would dwarf the rest
of the output, so they're reduced (mean/std/min/max across patches, the
same primitive ``aggregation.py`` uses across frames) into one compact
per-frame descriptor per patch size.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from .. import stats_utils
from ..core import FrameContext, FeatureExtractor, register_extractor

PATCH_SIZES = (8, 16, 32, 64, 128)


@register_extractor
class PatchStatisticsExtractor(FeatureExtractor):
    category = "local_patch_statistics"

    def process_frame(self, ctx: FrameContext) -> Dict[str, object]:
        gray = ctx.frame.gray
        return {
            f"patch_{size}": _patch_size_stats(gray, size)
            for size in PATCH_SIZES
        }


def _patch_size_stats(gray: np.ndarray, patch_size: int) -> Dict[str, object]:
    patches = stats_utils.as_patches(gray, patch_size)
    n = patches.shape[0]
    if n == 0:
        empty = stats_utils.reduce_stats(np.zeros((0,)))
        empty_hist = stats_utils.reduce_stats(np.zeros((0, stats_utils.DEFAULT_HIST_BINS)))
        keys = ("mean", "variance", "std", "median", "mad", "contrast", "dynamic_range", "energy")
        return {**{k: empty for k in keys}, "histogram": empty_hist, "patch_count": 0}

    flat = patches.reshape(n, -1)
    pmax, pmin = flat.max(axis=1), flat.min(axis=1)
    median = np.median(flat, axis=1)

    per_patch = {
        "mean": flat.mean(axis=1),
        "variance": flat.var(axis=1),
        "std": flat.std(axis=1),
        "median": median,
        "mad": stats_utils.batched_mad(flat),
        "contrast": stats_utils.batched_michelson_contrast(flat),
        "dynamic_range": pmax - pmin,
        "energy": np.mean(np.square(flat), axis=1),
        "histogram": stats_utils.batched_histograms(flat),
    }
    # entropy is derived from the same per-patch histograms computed above,
    # rather than recomputed, so the two stay consistent by construction.
    per_patch["entropy"] = -np.where(
        per_patch["histogram"] > 0,
        per_patch["histogram"] * np.log2(np.where(per_patch["histogram"] > 0, per_patch["histogram"], 1.0)),
        0.0,
    ).sum(axis=1)

    reduced = {name: stats_utils.reduce_stats(values) for name, values in per_patch.items()}
    reduced["patch_count"] = int(n)
    return reduced
