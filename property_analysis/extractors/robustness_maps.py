"""Category 16: Robustness maps (property_list.md section 16).

Unlike every other category, a "robustness map" *is* a comparison -- there
is no meaningful "robustness map of just the original video" to run
through the generic original/captured/comparison wrapping in
``comparison.py``. So this is the one category built on
``PairFeatureExtractor`` (see ``core.py``), receiving both frames directly.

The spec asks for maps "for every pixel and every patch". A native
per-pixel map for a 1080p frame is ~2 million numbers -- nowhere near
"human readable" JSON, and one per frame would dwarf every other category
combined. Every map here is therefore area-averaged down to a fixed,
small analysis grid (``_GRID``) before being stored. That grid is what
gets aggregated across frames (mean/std/min/max per cell, same as
everywhere else), so the final output is one compact spatial map per map
kind, per video pair -- not one per frame.
"""
from __future__ import annotations

from typing import Dict

import cv2
import numpy as np
import pywt

from .. import stats_utils
from ..core import FrameContext, PairFeatureExtractor, register_pair_extractor

#: (width, height) fed to cv2.resize -- the fixed grid every map is
#: downsampled to before storage.
_GRID = (32, 18)

_LOCAL_WINDOW = 9


@register_pair_extractor
class RobustnessMapsExtractor(PairFeatureExtractor):
    category = "robustness_maps"

    def process_pair(self, original_ctx: FrameContext, captured_ctx: FrameContext) -> Dict[str, object]:
        gray_o, gray_c = original_ctx.frame.gray, captured_ctx.frame.gray
        return {
            "intensity": _map_stats(gray_o, gray_c),
            "gradient": _map_stats(_gradient_magnitude(gray_o), _gradient_magnitude(gray_c)),
            "fft": _map_stats(_log_magnitude_spectrum(gray_o), _log_magnitude_spectrum(gray_c)),
            "dct": _map_stats(_block_dct_energy(gray_o), _block_dct_energy(gray_c)),
            "dwt": _map_stats(_dwt_ll_band(gray_o), _dwt_ll_band(gray_c)),
            "texture": _map_stats(_local_variance(gray_o), _local_variance(gray_c)),
            "blur": _map_stats(_local_sharpness(gray_o), _local_sharpness(gray_c)),
            "noise": _map_stats(_high_frequency_energy(gray_o), _high_frequency_energy(gray_c)),
        }


def _to_grid(field: np.ndarray) -> np.ndarray:
    return cv2.resize(field.astype(np.float32), _GRID, interpolation=cv2.INTER_AREA).astype(np.float64)


def _map_stats(field_o: np.ndarray, field_c: np.ndarray) -> Dict[str, object]:
    grid_o, grid_c = _to_grid(field_o), _to_grid(field_c)
    diff = np.abs(grid_c - grid_o)
    return {
        "original_map": grid_o.tolist(),
        "captured_map": grid_c.tolist(),
        "difference_map": diff.tolist(),
        "mean_absolute_difference": float(diff.mean()),
        "max_absolute_difference": float(diff.max()),
        "spatial_correlation": stats_utils.pearson_correlation(grid_o.ravel(), grid_c.ravel()),
    }


def _gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _log_magnitude_spectrum(gray: np.ndarray) -> np.ndarray:
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    return np.log1p(np.abs(spectrum))


def _block_dct_energy(gray: np.ndarray, block_size: int = 8) -> np.ndarray:
    from scipy.fft import dctn

    patches = stats_utils.as_patches(gray, block_size)
    h, w = gray.shape
    n_rows, n_cols = h // block_size, w // block_size
    if patches.shape[0] == 0:
        return np.zeros((max(n_rows, 1), max(n_cols, 1)))
    coeffs = dctn(patches, axes=(1, 2), norm="ortho")
    coeffs[:, 0, 0] = 0.0  # exclude DC: this is an *energy* map, not a brightness map
    energy = np.mean(np.square(coeffs), axis=(1, 2))
    return energy.reshape(n_rows, n_cols)


def _dwt_ll_band(gray: np.ndarray) -> np.ndarray:
    ll, _ = pywt.dwt2(gray, "db2")
    return ll


def _local_variance(gray: np.ndarray, window: int = _LOCAL_WINDOW) -> np.ndarray:
    mean = cv2.boxFilter(gray, ddepth=-1, ksize=(window, window))
    mean_sq = cv2.boxFilter(np.square(gray), ddepth=-1, ksize=(window, window))
    return np.clip(mean_sq - np.square(mean), a_min=0.0, a_max=None)


def _local_sharpness(gray: np.ndarray, window: int = _LOCAL_WINDOW) -> np.ndarray:
    laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    mean = cv2.boxFilter(laplacian, ddepth=-1, ksize=(window, window))
    mean_sq = cv2.boxFilter(np.square(laplacian), ddepth=-1, ksize=(window, window))
    return np.clip(mean_sq - np.square(mean), a_min=0.0, a_max=None)


def _high_frequency_energy(gray: np.ndarray, window: int = _LOCAL_WINDOW) -> np.ndarray:
    residual = gray - cv2.GaussianBlur(gray, (7, 7), 0)
    return cv2.boxFilter(np.square(residual), ddepth=-1, ksize=(window, window))
