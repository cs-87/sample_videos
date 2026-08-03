"""Low-level, side-effect-free numeric helpers shared by every extractor.

Every extractor in ``extractors/`` is built out of these primitives instead
of re-implementing entropy/skewness/histogram/reduction math locally. This
is the main defense against "no duplicated logic": if the definition of
histogram entropy ever needs to change, it changes in exactly one place.

All functions accept and return plain ``numpy`` types; nothing here knows
about video, frames, or the JSON schema (see ``core.py`` / ``pipeline.py``
for that layer).
"""
from __future__ import annotations

from typing import Dict, Iterable, Mapping, Sequence

import numpy as np
from scipy import stats as _scipy_stats

#: Default histogram bin count used everywhere a "histogram" statistic is
#: requested by the spec. Kept modest (32, not 256) so per-frame histograms
#: stay cheap to store and the JSON output stays human-readable.
DEFAULT_HIST_BINS = 32

#: Default percentile set used everywhere a "percentiles" statistic is
#: requested by the spec.
DEFAULT_PERCENTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)


def histogram(
    values: np.ndarray,
    bins: int = DEFAULT_HIST_BINS,
    value_range: tuple = (0.0, 255.0),
) -> np.ndarray:
    """Normalized (probability-mass) histogram over ``value_range``."""
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.size == 0:
        return np.zeros(bins, dtype=np.float64)
    counts, _ = np.histogram(values, bins=bins, range=value_range)
    total = counts.sum()
    if total == 0:
        return counts.astype(np.float64)
    return counts.astype(np.float64) / total


def histogram_entropy(hist: np.ndarray) -> float:
    """Shannon entropy, in bits, of an already-normalized histogram."""
    hist = np.asarray(hist, dtype=np.float64)
    nonzero = hist[hist > 0]
    if nonzero.size == 0:
        return 0.0
    return float(-np.sum(nonzero * np.log2(nonzero)))


def entropy_of_values(values: np.ndarray, bins: int = DEFAULT_HIST_BINS, value_range: tuple = (0.0, 255.0)) -> float:
    """Convenience: histogram + entropy in one call."""
    return histogram_entropy(histogram(values, bins=bins, value_range=value_range))


def skewness(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.size < 2 or np.allclose(values, values[0]):
        return 0.0
    return float(_scipy_stats.skew(values, bias=True))


def kurtosis(values: np.ndarray) -> float:
    """Excess (Fisher) kurtosis: 0.0 for a Gaussian."""
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.size < 2 or np.allclose(values, values[0]):
        return 0.0
    return float(_scipy_stats.kurtosis(values, bias=True, fisher=True))


def mad(values: np.ndarray) -> float:
    """Median absolute deviation."""
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.size == 0:
        return 0.0
    return float(np.median(np.abs(values - np.median(values))))


def rms(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(values))))


def energy(values: np.ndarray) -> float:
    """Mean squared value -- a scale-normalized "energy"."""
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.size == 0:
        return 0.0
    return float(np.mean(np.square(values)))


def michelson_contrast(values: np.ndarray) -> float:
    """(max - min) / (max + min); distinct from std and from dynamic range."""
    values = np.asarray(values, dtype=np.float64)
    vmax, vmin = float(values.max(initial=-np.inf)) if values.size else 0.0, \
        float(values.min(initial=np.inf)) if values.size else 0.0
    denom = vmax + vmin
    if values.size == 0 or denom == 0:
        return 0.0
    return (vmax - vmin) / denom


def percentiles(values: np.ndarray, qs: Sequence[float] = DEFAULT_PERCENTILES) -> Dict[str, float]:
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.size == 0:
        return {f"p{q}": 0.0 for q in qs}
    computed = np.percentile(values, qs)
    return {f"p{q}": float(v) for q, v in zip(qs, computed)}


def basic_stats(
    values: np.ndarray,
    bins: int = DEFAULT_HIST_BINS,
    value_range: tuple = (0.0, 255.0),
) -> Dict[str, object]:
    """The full "pixel statistics" battery (spec section 1), reused verbatim
    by every other category that needs "distribution of some scalar field"
    (patch values, gradient magnitudes, DCT coefficients, DWT bands, ...).
    """
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.size == 0:
        hist = np.zeros(bins, dtype=np.float64)
        return {
            "mean": 0.0, "median": 0.0, "variance": 0.0, "std": 0.0, "rms": 0.0,
            "min": 0.0, "max": 0.0, "dynamic_range": 0.0,
            "percentiles": percentiles(values),
            "histogram": hist.tolist(),
            "histogram_entropy": 0.0, "histogram_skewness": 0.0, "histogram_kurtosis": 0.0,
        }
    hist = histogram(values, bins=bins, value_range=value_range)
    vmin, vmax = float(values.min()), float(values.max())
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "variance": float(values.var()),
        "std": float(values.std()),
        "rms": rms(values),
        "min": vmin,
        "max": vmax,
        "dynamic_range": vmax - vmin,
        "percentiles": percentiles(values),
        "histogram": hist.tolist(),
        "histogram_entropy": histogram_entropy(hist),
        "histogram_skewness": skewness(values),
        "histogram_kurtosis": kurtosis(values),
    }


def batched_histograms(
    rows: np.ndarray,
    bins: int = DEFAULT_HIST_BINS,
    value_range: tuple = (0.0, 255.0),
) -> np.ndarray:
    """Normalized histogram of every row of ``rows`` (shape ``(n, k)``),
    fully vectorized. Used wherever a statistic needs "the histogram of
    every block/patch" (category 2's per-patch histograms, category 6's
    per-DCT-block histograms, ...) without an n-times-slower Python loop.
    """
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim == 1:
        rows = rows[np.newaxis, :]
    n, _k = rows.shape
    if n == 0:
        return np.zeros((0, bins), dtype=np.float64)
    lo, hi = value_range
    bin_width = (hi - lo) / bins
    idx = np.clip(((rows - lo) / bin_width).astype(np.int64), 0, bins - 1)
    row_offset = (np.arange(n) * bins)[:, np.newaxis]
    flat_idx = (idx + row_offset).ravel()
    counts = np.bincount(flat_idx, minlength=n * bins).reshape(n, bins).astype(np.float64)
    totals = counts.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1.0
    return counts / totals


def batched_entropy(
    rows: np.ndarray,
    bins: int = DEFAULT_HIST_BINS,
    value_range: tuple = (0.0, 255.0),
) -> np.ndarray:
    """Shannon entropy (bits) of every row of ``rows``, vectorized."""
    hist = batched_histograms(rows, bins=bins, value_range=value_range)
    safe = np.where(hist > 0, hist, 1.0)
    terms = np.where(hist > 0, hist * np.log2(safe), 0.0)
    return -terms.sum(axis=1)


def batched_mad(rows: np.ndarray) -> np.ndarray:
    """Median absolute deviation of every row of ``rows``, vectorized."""
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim == 1:
        rows = rows[np.newaxis, :]
    median = np.median(rows, axis=1, keepdims=True)
    return np.median(np.abs(rows - median), axis=1)


def batched_michelson_contrast(rows: np.ndarray) -> np.ndarray:
    """Michelson contrast, (max - min) / (max + min), of every row of
    ``rows``, vectorized."""
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim == 1:
        rows = rows[np.newaxis, :]
    rmax, rmin = rows.max(axis=1), rows.min(axis=1)
    denom = rmax + rmin
    return np.divide(rmax - rmin, denom, out=np.zeros_like(denom), where=denom != 0)


def reduce_stats(values: Iterable[float], axis: int = 0) -> Dict[str, object]:
    """Collapse a batch of same-shaped numeric values (patches within a
    frame, or frames within a video -- the same reduction is used for both,
    see ANALYSIS_DESIGN.md) into {mean, std, min, max}.

    Every element of ``values`` must be a scalar or a fixed-shape array/list;
    they are stacked along a new leading axis and reduced elementwise, so a
    batch of length-32 histograms reduces to four length-32 arrays.
    """
    stacked = values if isinstance(values, np.ndarray) else np.asarray(list(values), dtype=np.float64)
    stacked = stacked.astype(np.float64, copy=False)
    if stacked.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": _to_native(stacked.mean(axis=axis)),
        "std": _to_native(stacked.std(axis=axis)),
        "min": _to_native(stacked.min(axis=axis)),
        "max": _to_native(stacked.max(axis=axis)),
    }


def _to_native(value: np.ndarray):
    if np.ndim(value) == 0:
        return float(value)
    return value.tolist()


def pearson_correlation(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size < 2 or a.size != b.size or np.allclose(a, a[0]) or np.allclose(b, b[0]):
        return 0.0
    corr = np.corrcoef(a, b)[0, 1]
    return float(corr) if np.isfinite(corr) else 0.0


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size != b.size or a.size == 0:
        return 0.0
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def fractal_dimension_box_counting(binary_image: np.ndarray) -> float:
    """Minkowski-Bouligand (box-counting) fractal dimension of a boolean
    image, via the slope of log(box count) vs log(1 / box size).
    """
    image = np.asarray(binary_image, dtype=bool)
    if image.ndim != 2 or not image.any():
        return 0.0

    h, w = image.shape
    max_size = int(2 ** np.floor(np.log2(min(h, w))))
    if max_size < 2:
        return 0.0
    sizes = [max_size // (2 ** k) for k in range(int(np.log2(max_size)))]
    sizes = [s for s in sizes if s >= 1]

    counts = []
    for size in sizes:
        h_trim, w_trim = (h // size) * size, (w // size) * size
        if h_trim == 0 or w_trim == 0:
            counts.append(0)
            continue
        trimmed = image[:h_trim, :w_trim]
        blocks = trimmed.reshape(h_trim // size, size, w_trim // size, size)
        occupied = blocks.any(axis=(1, 3))
        counts.append(int(occupied.sum()))

    sizes_arr = np.array(sizes, dtype=np.float64)
    counts_arr = np.array(counts, dtype=np.float64)
    valid = counts_arr > 0
    if valid.sum() < 2:
        return 0.0
    log_inv_size = np.log(1.0 / sizes_arr[valid])
    log_counts = np.log(counts_arr[valid])
    slope, _intercept = np.polyfit(log_inv_size, log_counts, 1)
    return float(slope)


def as_patches(image: np.ndarray, patch_size: int) -> np.ndarray:
    """Non-overlapping square patches of ``image`` as a
    ``(n_patches, patch_size, patch_size)`` array, via a strided view (no
    copy), dropping any partial patch at the bottom/right edge.
    """
    h, w = image.shape
    h_trim, w_trim = (h // patch_size) * patch_size, (w // patch_size) * patch_size
    if h_trim == 0 or w_trim == 0:
        return np.empty((0, patch_size, patch_size), dtype=image.dtype)
    trimmed = image[:h_trim, :w_trim]
    n_rows, n_cols = h_trim // patch_size, w_trim // patch_size
    strided = trimmed.reshape(n_rows, patch_size, n_cols, patch_size).swapaxes(1, 2)
    return strided.reshape(n_rows * n_cols, patch_size, patch_size)
