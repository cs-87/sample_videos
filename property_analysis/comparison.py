"""Generic original-vs-captured comparison.

Every category's aggregated result is a tree of dicts bottoming out in
scalars or fixed-shape numeric arrays (see ``aggregation.py``). Because
original and captured are run through the *same* extractor class, their
trees are always structurally identical -- which means one recursive
function can compute "similarity" for all sixteen categories without any
category-specific code. This is what the spec's "for every statistic
compute similarity ... do not rank anything" turns into: a pure, generic
tree walk.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np

from . import stats_utils


def _relative_difference(abs_diff: float, denom: float) -> "float | None":
    """abs_diff / denom, or None when that ratio is undefined/unbounded
    (denom ~ 0) -- kept out of the JSON as an explicit null rather than a
    literal Infinity/NaN, which not every JSON consumer accepts."""
    if denom > 1e-12:
        return float(abs_diff / denom)
    return 0.0 if abs_diff < 1e-12 else None


def _compare_scalar(original: float, captured: float) -> dict:
    abs_diff = abs(captured - original)
    return {
        "absolute_difference": float(abs_diff),
        "relative_difference": _relative_difference(abs_diff, abs(original)),
    }


def _compare_array(original: np.ndarray, captured: np.ndarray) -> dict:
    original = np.asarray(original, dtype=np.float64).ravel()
    captured = np.asarray(captured, dtype=np.float64).ravel()
    if original.shape != captured.shape or original.size == 0:
        return {
            "absolute_difference": None,
            "relative_difference": None,
            "rmse": None,
            "normalized_rmse": None,
            "pearson_correlation": None,
            "cosine_similarity": None,
        }

    diff = captured - original
    abs_diff = np.abs(diff)
    mean_abs_diff = float(abs_diff.mean())
    mse = float(np.mean(diff ** 2))
    rmse_val = float(np.sqrt(mse))
    value_range = float(original.max() - original.min())

    return {
        "absolute_difference": mean_abs_diff,
        "relative_difference": _relative_difference(mean_abs_diff, float(np.abs(original).mean())),
        "rmse": rmse_val,
        "normalized_rmse": _relative_difference(rmse_val, value_range),
        "pearson_correlation": stats_utils.pearson_correlation(original, captured),
        "cosine_similarity": stats_utils.cosine_similarity(original, captured),
    }


def compare_value(original, captured) -> dict:
    """Dispatch a single leaf value to scalar- or array-shaped comparison."""
    if isinstance(original, (list, np.ndarray)) or isinstance(captured, (list, np.ndarray)):
        return _compare_array(original, captured)
    if original is None or captured is None:
        return {"absolute_difference": None, "relative_difference": None}
    return _compare_scalar(float(original), float(captured))


def merge_with_comparison(original_tree, captured_tree) -> dict:
    """Recursively rebuild ``original_tree``/``captured_tree`` (assumed
    structurally identical -- both came from the same extractor) into one
    tree where every leaf becomes
    ``{"original": ..., "captured": ..., "comparison": {...}}``.
    """
    if isinstance(original_tree, Mapping) and isinstance(captured_tree, Mapping):
        keys = original_tree.keys() | captured_tree.keys()
        return {
            key: merge_with_comparison(original_tree.get(key), captured_tree.get(key))
            for key in keys
        }
    return {
        "original": original_tree,
        "captured": captured_tree,
        "comparison": compare_value(original_tree, captured_tree),
    }
