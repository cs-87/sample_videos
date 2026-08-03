"""Categories 5 (FFT) and 6 (DCT): frequency-domain content of a frame
(property_list.md sections 5-6).

Both categories answer the same underlying question -- "how is energy
distributed across frequency?" -- via two different transforms, so they
share the "partition energy into a small number of frequency bands,
normalized to sum to 1" idea and live in one module.

``FFTStatisticsExtractor`` (category "fft") takes a single whole-frame 2D
DFT and bins every spectrum bin's power by its radius/angle relative to the
(``fftshift``-centered) zero-frequency bin. ``DCTStatisticsExtractor``
(category "dct") instead means *block* DCT (JPEG-style, 8x8,
``scipy.fft.dctn`` with ``norm="ortho"`` -- the same technique
``robustness_maps._block_dct_energy`` uses, though this category pools
coefficients across every block into per-coefficient distributions rather
than keeping a spatial map, since it cares about the frame's overall
spectral makeup, not where in the frame it comes from).

Frequency-band conventions (the spec doesn't define these further, so both
are pinned here for reproducibility):

- FFT bands are defined on the spectrum *radius* (distance from the
  zero-frequency bin), normalized by the maximum corner radius: low
  (< 1/8), middle ([1/8, 1/2)), high (>= 1/2).
- DCT bands use the standard 8x8-block convention on coefficient indices
  ``(i, j)``: low ``i + j < 3``, mid ``3 <= i + j < 6``, high ``i + j >= 6``
  (the DC term falls in "low").
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy.fft import dctn

from .. import stats_utils
from ..core import FrameContext, FeatureExtractor, register_extractor

_RADIAL_BINS = 16
_ANGULAR_BINS = 16
_DCT_BLOCK_SIZE = 8
_DCT_N_COEFFS = _DCT_BLOCK_SIZE * _DCT_BLOCK_SIZE


def _frequency_grid(shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray, float]:
    """Radius and angle (in the ``fftshift``-ed layout) of every bin of a
    spectrum of the given shape, relative to the zero-frequency bin at
    ``(h // 2, w // 2)``, plus the maximum (corner) radius. Depends only on
    shape, so it's simply recomputed per frame rather than cached --
    correctness over micro-optimization.
    """
    h, w = shape
    cy, cx = h // 2, w // 2
    yy, xx = np.meshgrid(np.arange(h) - cy, np.arange(w) - cx, indexing="ij")
    radius = np.sqrt(yy.astype(np.float64) ** 2 + xx.astype(np.float64) ** 2)
    angle = np.arctan2(yy, xx)
    max_radius = float(radius.max()) if radius.size else 0.0
    return radius, angle, max_radius


def _binned_energy_profile(field: np.ndarray, weights: np.ndarray, bins: int, lo: float, hi: float) -> np.ndarray:
    """Normalized (sums to 1) histogram of ``weights`` binned by ``field``
    over ``[lo, hi]``, fully vectorized via integer bin indices.
    """
    span = hi - lo
    if span <= 0:
        return np.zeros(bins, dtype=np.float64)
    idx = np.clip(((field - lo) / span * bins).astype(np.int64), 0, bins - 1)
    sums = np.bincount(idx.ravel(), weights=weights.ravel(), minlength=bins).astype(np.float64)
    total = sums.sum()
    return sums / total if total > 0 else sums


def _band_energy_fractions(norm_radius: np.ndarray, power: np.ndarray, total_power: float) -> Tuple[float, float, float]:
    if total_power <= 0:
        return 0.0, 0.0, 0.0
    low = float(power[norm_radius < 1.0 / 8.0].sum() / total_power)
    middle = float(power[(norm_radius >= 1.0 / 8.0) & (norm_radius < 0.5)].sum() / total_power)
    high = float(power[norm_radius >= 0.5].sum() / total_power)
    return low, middle, high


def _rolloff(radial_profile: np.ndarray) -> float:
    total = float(radial_profile.sum())
    if total <= 0:
        return 0.0
    reached = np.flatnonzero(np.cumsum(radial_profile) >= 0.85 * total)
    if reached.size == 0:
        return 1.0
    return float((reached[0] + 1) / radial_profile.size)


@register_extractor
class FFTStatisticsExtractor(FeatureExtractor):
    category = "fft"

    def process_frame(self, ctx: FrameContext) -> Dict[str, object]:
        gray = ctx.frame.gray
        spectrum = np.fft.fftshift(np.fft.fft2(gray))
        magnitude = np.abs(spectrum)
        phase = np.angle(spectrum)
        power = magnitude ** 2

        radius, angle, max_radius = _frequency_grid(gray.shape)
        radial_profile = _binned_energy_profile(radius, power, _RADIAL_BINS, 0.0, max_radius)
        angular_profile = _binned_energy_profile(angle, power, _ANGULAR_BINS, -np.pi, np.pi)

        total_power = float(power.sum())
        norm_radius = radius / max_radius if max_radius > 0 else np.zeros_like(radius)
        low, middle, high = _band_energy_fractions(norm_radius, power, total_power)
        centroid = float((norm_radius * power).sum() / total_power) if total_power > 0 else 0.0

        eps = 1e-12
        flatness = float(np.exp(np.mean(np.log(power + eps))) / (float(power.mean()) + eps))

        prob = power / total_power if total_power > 0 else np.zeros_like(power)
        spectral_entropy = stats_utils.histogram_entropy(prob.ravel())

        mag_min, mag_max = float(magnitude.min()), float(magnitude.max())
        power_min, power_max = float(power.min()), float(power.max())

        return {
            "fft_magnitude": stats_utils.basic_stats(magnitude, value_range=(mag_min, mag_max)),
            "fft_phase": stats_utils.basic_stats(phase, value_range=(-np.pi, np.pi)),
            "power_spectrum_summary": stats_utils.basic_stats(power, value_range=(power_min, power_max)),
            "radial_energy_profile": radial_profile.tolist(),
            "angular_energy_profile": angular_profile.tolist(),
            "low_frequency_energy": low,
            "middle_frequency_energy": middle,
            "high_frequency_energy": high,
            "spectral_centroid": centroid,
            "entropy": spectral_entropy,
            "flatness": flatness,
            "rolloff": _rolloff(radial_profile),
        }


def _zigzag_order(n: int) -> Tuple[int, ...]:
    """Row-major flat indices of an ``n x n`` grid in standard JPEG zigzag
    scan order, generated (rather than transcribed by hand) by walking each
    anti-diagonal, alternating direction so the scan is continuous: even
    diagonals are traversed bottom-to-top, odd diagonals top-to-bottom.
    """
    diagonals: List[List[int]] = [[] for _ in range(2 * n - 1)]
    for i in range(n):
        for j in range(n):
            flat = i * n + j
            if (i + j) % 2 == 0:
                diagonals[i + j].insert(0, flat)
            else:
                diagonals[i + j].append(flat)
    return tuple(flat for diagonal in diagonals for flat in diagonal)


_ZIGZAG_ORDER: Tuple[int, ...] = _zigzag_order(_DCT_BLOCK_SIZE)


@register_extractor
class DCTStatisticsExtractor(FeatureExtractor):
    category = "dct"

    def process_frame(self, ctx: FrameContext) -> Dict[str, object]:
        gray = ctx.frame.gray
        patches = stats_utils.as_patches(gray, _DCT_BLOCK_SIZE)
        n = patches.shape[0]

        if n == 0:
            zeros = [0.0] * _DCT_N_COEFFS
            return {
                "dc": stats_utils.reduce_stats(np.zeros(0)),
                "ac": stats_utils.basic_stats(np.zeros(0)),
                "energy_per_coefficient": list(zeros),
                "variance_per_coefficient": list(zeros),
                "zigzag_profile": list(zeros),
                "low_frequency_energy": 0.0,
                "mid_frequency_energy": 0.0,
                "high_frequency_energy": 0.0,
            }

        coeffs = dctn(patches, axes=(1, 2), norm="ortho")

        dc_values = coeffs[:, 0, 0]
        ac_mask = np.ones((_DCT_BLOCK_SIZE, _DCT_BLOCK_SIZE), dtype=bool)
        ac_mask[0, 0] = False
        ac_values = coeffs[:, ac_mask].ravel()
        # DCT coefficients are not pixel-intensity-scaled (0-255): they can be
        # negative and range well beyond it, so -- as for the FFT category's
        # magnitude/power -- the histogram range is the data's own min/max
        # rather than ``basic_stats``'s [0, 255] default.
        ac_range = (float(ac_values.min()), float(ac_values.max()))

        energy_grid = np.mean(np.square(coeffs), axis=0)
        variance_grid = np.var(coeffs, axis=0)
        energy_flat = energy_grid.ravel()

        band_i, band_j = np.meshgrid(np.arange(_DCT_BLOCK_SIZE), np.arange(_DCT_BLOCK_SIZE), indexing="ij")
        band_sum = band_i + band_j
        low_e = float(energy_grid[band_sum < 3].sum())
        mid_e = float(energy_grid[(band_sum >= 3) & (band_sum < 6)].sum())
        high_e = float(energy_grid[band_sum >= 6].sum())
        band_total = low_e + mid_e + high_e
        if band_total > 0:
            low_e, mid_e, high_e = low_e / band_total, mid_e / band_total, high_e / band_total
        else:
            low_e, mid_e, high_e = 0.0, 0.0, 0.0

        return {
            "dc": stats_utils.reduce_stats(dc_values),
            "ac": stats_utils.basic_stats(ac_values, value_range=ac_range),
            "energy_per_coefficient": energy_flat.tolist(),
            "variance_per_coefficient": variance_grid.ravel().tolist(),
            "zigzag_profile": [float(energy_flat[idx]) for idx in _ZIGZAG_ORDER],
            "low_frequency_energy": low_e,
            "mid_frequency_energy": mid_e,
            "high_frequency_energy": high_e,
        }
