"""Categories 11 and 12: Blur and Noise (property_list.md sections 11-12).

Both categories are "image degradation" measures built on the same two
primitives: a high-pass/derivative view of the frame (Laplacian, Sobel,
Canny) to see how much fine detail survives, and a local-window mean/
variance map (via ``cv2.boxFilter``) to see how that detail/noise is
distributed spatially rather than only globally. They live together in one
module for that shared machinery, mirroring how ``gradient_stats.py``
groups categories 3-4.

``BlurExtractor`` (category "blur") reports six sharpness/blur metrics
(Laplacian variance, Tenengrad, Brenner, SMD, an FFT high-frequency-energy
fraction) plus two edge-spread-based metrics, ``edge_width`` and
``mtf_estimate``. ``edge_width`` is a vectorized approximation of the
classic edge-spread-function width: for every Canny-detected edge pixel, a
+/-5 pixel horizontal window around it is checked for the pixel distance
between the first sample crossing 10% and the first crossing 90% of that
window's local min-max range, and the mean over all edges is reported.
``mtf_estimate = 1 / (1 + edge_width)`` is a simplified stand-in for true
MTF estimation -- the rigorous approach (ISO 12233 slanted-edge analysis,
fitting the edge normal direction and correcting for its angle) is
substantially more involved and would be the natural next step for the
``slanted_edges`` test clips this framework targets, where edges are
deliberately not axis-aligned and a horizontal-only profile is at its
weakest.

``NoiseExtractor`` (category "noise") reports two groups from the spec:
"Estimate" (``gaussian_variance``, ``poisson``, ``shot``, ``read_noise``)
and "Measure" (``psd``, ``variance``, ``snr``, ``local_noise``).
``gaussian_variance`` uses Immerkaer's fast noise estimator (the
``[[1,-2,1],[-2,4,-2],[1,-2,1]]`` high-pass kernel with its closed-form
``sqrt(pi/2)/6`` scaling constant). ``poisson``/``shot``/``read_noise`` all
come from one shared linear fit of local variance against local mean
(``local_variance ~= k * local_mean + b`` over a 7x7 sliding window,
least-squares over every pixel): ``poisson`` is the fitted slope ``k``
(how strongly noise scales with signal, the hallmark of Poisson/shot
noise), ``shot`` is the mean *residual* variance the linear fit doesn't
explain, and ``read_noise`` is the fitted intercept ``b`` clipped to
non-negative (the noise floor extrapolated to zero signal). All divisions
and square roots throughout this module are guarded against zero/negative
inputs (a near-constant frame drives local variance and gradient energy
to ~0), returning 0.0 rather than NaN/inf so every output stays a plain,
JSON-safe float.
"""
from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np

from .. import stats_utils
from ..core import FrameContext, FeatureExtractor, register_extractor

#: Window size for every local mean/variance map in this module (Poisson
#: fit, local-noise map). Matches ``robustness_maps.py``'s local-variance
#: window scale.
_LOCAL_WINDOW = 7

#: +/- pixel span of the horizontal profile examined around each Canny
#: edge pixel for ``edge_width``.
_EDGE_HALF_WINDOW = 5

#: Immerkaer's high-pass kernel for fast Gaussian noise-sigma estimation.
_NOISE_ESTIMATION_KERNEL = np.array(
    [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float64
)

_EPS = 1e-6


@register_extractor
class BlurExtractor(FeatureExtractor):
    category = "blur"

    def process_frame(self, ctx: FrameContext) -> Dict[str, object]:
        gray = ctx.frame.gray
        edge_width = _edge_width(gray)
        return {
            "laplacian_variance": float(cv2.Laplacian(gray, cv2.CV_64F, ksize=3).var()),
            "tenengrad": _tenengrad(gray),
            "brenner": _brenner(gray),
            "smd": _smd(gray),
            "fft_blur": _fft_blur(gray),
            "edge_width": edge_width,
            "mtf_estimate": 1.0 / (1.0 + edge_width),
        }


@register_extractor
class NoiseExtractor(FeatureExtractor):
    category = "noise"

    def process_frame(self, ctx: FrameContext) -> Dict[str, object]:
        gray = ctx.frame.gray
        gaussian_variance = _gaussian_variance(gray)
        k, b, local_mean, local_variance = _poisson_fit(gray)

        return {
            "gaussian_variance": gaussian_variance,
            "poisson": k,
            "shot": float(np.mean(np.clip(local_variance - k * local_mean, 0.0, None))),
            "read_noise": max(b, 0.0),
            "psd": _psd_stats(gray),
            "variance": float(gray.var()),
            "snr": float(gray.mean() / (np.sqrt(max(gaussian_variance, 0.0)) + _EPS)),
            "local_noise": _local_noise_stats(gray),
        }


def _tenengrad(gray: np.ndarray) -> float:
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(np.square(gx) + np.square(gy)))


def _brenner(gray: np.ndarray) -> float:
    if gray.shape[1] < 3 or gray.size == 0:
        return 0.0
    return float(np.sum(np.square(gray[:, 2:] - gray[:, :-2]))) / gray.size


def _smd(gray: np.ndarray) -> float:
    vertical = float(np.mean(np.abs(gray[1:, :] - gray[:-1, :]))) if gray.shape[0] >= 2 else 0.0
    horizontal = float(np.mean(np.abs(gray[:, 1:] - gray[:, :-1]))) if gray.shape[1] >= 2 else 0.0
    return vertical + horizontal


def _fft_blur(gray: np.ndarray) -> float:
    h, w = gray.shape
    if h == 0 or w == 0:
        return 0.0
    magnitude = np.abs(np.fft.fftshift(np.fft.fft2(gray)))
    power = np.square(magnitude)
    total_power = float(power.sum())
    if total_power <= 0.0:
        return 0.0
    yy, xx = np.indices((h, w))
    radius = np.hypot(yy - h / 2.0, xx - w / 2.0)
    median_radius = float(np.median(radius))
    high_freq_power = float(power[radius > median_radius].sum())
    return high_freq_power / total_power


def _edge_width(gray: np.ndarray, half_window: int = _EDGE_HALF_WINDOW) -> float:
    """Mean 10%-90% intensity-crossing distance in a horizontal window
    around every Canny edge pixel -- a vectorized approximation of the
    edge-spread-function width used for MTF estimation (see module
    docstring for its limitations).
    """
    h, w = gray.shape
    if h == 0 or w == 0:
        return 0.0
    edges = cv2.Canny(np.clip(gray, 0.0, 255.0).astype(np.uint8), 50, 150)
    ys, xs = np.nonzero(edges)
    if ys.size == 0:
        return 0.0

    padded = np.pad(gray, ((0, 0), (half_window, half_window)), mode="edge")
    offsets = np.arange(-half_window, half_window + 1)
    window_idx = xs[:, None] + half_window + offsets[None, :]
    windows = padded[ys[:, None], window_idx]

    wmin = windows.min(axis=1)
    wmax = windows.max(axis=1)
    span = wmax - wmin
    valid = span > _EPS
    if not np.any(valid):
        return 0.0
    windows, wmin, span = windows[valid], wmin[valid], span[valid]

    lo_thresh = wmin + 0.1 * span
    hi_thresh = wmin + 0.9 * span
    below_mask = windows <= lo_thresh[:, None]
    above_mask = windows >= hi_thresh[:, None]
    has_both = np.any(below_mask, axis=1) & np.any(above_mask, axis=1)
    if not np.any(has_both):
        return 0.0

    n_cols = windows.shape[1]
    col_idx = np.arange(n_cols)
    first_below = np.where(below_mask, col_idx, n_cols).min(axis=1)
    first_above = np.where(above_mask, col_idx, n_cols).min(axis=1)

    widths = np.abs(first_above[has_both] - first_below[has_both]).astype(np.float64)
    return float(np.mean(widths))


def _local_mean_variance(gray: np.ndarray, window: int = _LOCAL_WINDOW) -> Tuple[np.ndarray, np.ndarray]:
    mean = cv2.boxFilter(gray, ddepth=-1, ksize=(window, window))
    mean_sq = cv2.boxFilter(np.square(gray), ddepth=-1, ksize=(window, window))
    variance = np.clip(mean_sq - np.square(mean), 0.0, None)
    return mean, variance


def _gaussian_variance(gray: np.ndarray) -> float:
    if gray.size == 0:
        return 0.0
    response = cv2.filter2D(gray, cv2.CV_64F, _NOISE_ESTIMATION_KERNEL)
    sigma = np.sqrt(np.pi / 2.0) * float(np.mean(np.abs(response))) / 6.0
    return float(sigma ** 2)


def _poisson_fit(gray: np.ndarray) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Least-squares fit of ``local_variance ~= k * local_mean + b`` over
    every pixel's 7x7 neighborhood -- the shared basis for ``poisson``,
    ``shot``, and ``read_noise`` (see module docstring).
    """
    local_mean, local_variance = _local_mean_variance(gray)
    mean_flat = local_mean.ravel()
    variance_flat = local_variance.ravel()
    if mean_flat.size == 0:
        return 0.0, 0.0, local_mean, local_variance

    denom = float(np.sum(np.square(mean_flat)))
    k = float(np.sum(mean_flat * variance_flat) / denom) if denom > _EPS else 0.0
    b = float(np.mean(variance_flat) - k * np.mean(mean_flat))
    return k, b, local_mean, local_variance


def _psd_stats(gray: np.ndarray) -> Dict[str, object]:
    power = np.square(np.abs(np.fft.fft2(gray)))
    pmax = float(power.max()) if power.size else 0.0
    value_range = (0.0, pmax if pmax > 0.0 else 1.0)
    return stats_utils.basic_stats(power, value_range=value_range)


def _local_noise_stats(gray: np.ndarray, window: int = _LOCAL_WINDOW) -> Dict[str, object]:
    residual = gray - cv2.GaussianBlur(gray, (5, 5), 0)
    mean = cv2.boxFilter(residual, ddepth=-1, ksize=(window, window))
    mean_sq = cv2.boxFilter(np.square(residual), ddepth=-1, ksize=(window, window))
    local_variance = np.clip(mean_sq - np.square(mean), 0.0, None)
    local_std = np.sqrt(local_variance)
    return stats_utils.reduce_stats(local_std.ravel())
