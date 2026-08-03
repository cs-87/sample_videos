"""Categories 3 and 4: Gradient and Second derivative (property_list.md
sections 3-4).

Both categories run a battery of derivative operators over
``ctx.frame.gray`` and summarize each operator's response map with the same
shared primitives (``stats_utils.basic_stats`` / ``reduce_stats``), so they
live together in one module.

``GradientExtractor`` (category "gradient") runs four first-derivative
operators -- Sobel, Scharr, Prewitt, Roberts -- through one shared helper,
``_operator_stats``, called once per operator instead of duplicating the
magnitude/orientation/edge-density/edge-continuity/histogram logic four
times. OpenCV has no built-in Prewitt or Roberts operator, so those two are
implemented as plain 3x3 / 2x2 convolution kernels via ``cv2.filter2D``
(Roberts' 2x2 cross kernels have no well-defined "center"; OpenCV's default
anchor for an even-sized kernel falls on its bottom-right element, which is
the conventional way to realize the Roberts cross via ``filter2D``). Edge
density/continuity use Otsu's method on the magnitude map (rescaled to
uint8, since OTSU requires an 8-bit single-channel input) rather than a
fixed threshold, since gradient magnitude has no natural fixed scale across
operators or frame content.

``SecondDerivativeExtractor`` (category "second_derivative") reports the
Laplacian, the Hessian components, and the Hessian's eigenvalues. The
per-pixel eigenvalues of the 2x2 Hessian ``[[Ixx, Ixy], [Ixy, Iyy]]`` have a
closed form (``trace/2 +/- sqrt((trace/2)**2 - det)``), which is computed
fully vectorized over the whole map -- no per-pixel loop or
``np.linalg.eigh`` call -- and then reduced into curvature/ridge/valley
response maps that are each just a different combination of the same two
eigenvalue maps.
"""
from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np

from .. import stats_utils
from ..core import FrameContext, FeatureExtractor, register_extractor

_EDGE_ORIENTATION_BINS = 16

_PREWITT_KERNEL_X = np.array([[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]], dtype=np.float64)
_PREWITT_KERNEL_Y = np.array([[-1.0, -1.0, -1.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float64)
_ROBERTS_KERNEL_X = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64)
_ROBERTS_KERNEL_Y = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)


@register_extractor
class GradientExtractor(FeatureExtractor):
    category = "gradient"

    def process_frame(self, ctx: FrameContext) -> Dict[str, object]:
        gray = ctx.frame.gray
        sobel_gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        scharr_gx = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
        scharr_gy = cv2.Scharr(gray, cv2.CV_64F, 0, 1)
        prewitt_gx = cv2.filter2D(gray, cv2.CV_64F, _PREWITT_KERNEL_X)
        prewitt_gy = cv2.filter2D(gray, cv2.CV_64F, _PREWITT_KERNEL_Y)
        roberts_gx = cv2.filter2D(gray, cv2.CV_64F, _ROBERTS_KERNEL_X)
        roberts_gy = cv2.filter2D(gray, cv2.CV_64F, _ROBERTS_KERNEL_Y)

        return {
            "sobel": _operator_stats(sobel_gx, sobel_gy),
            "scharr": _operator_stats(scharr_gx, scharr_gy),
            "prewitt": _operator_stats(prewitt_gx, prewitt_gy),
            "roberts": _operator_stats(roberts_gx, roberts_gy),
        }


@register_extractor
class SecondDerivativeExtractor(FeatureExtractor):
    category = "second_derivative"

    def process_frame(self, ctx: FrameContext) -> Dict[str, object]:
        gray = ctx.frame.gray
        laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
        laplacian_range = (float(laplacian.min()), float(laplacian.max()))

        ixx = cv2.Sobel(gray, cv2.CV_64F, 2, 0, ksize=3)
        iyy = cv2.Sobel(gray, cv2.CV_64F, 0, 2, ksize=3)
        ixy = cv2.Sobel(gray, cv2.CV_64F, 1, 1, ksize=3)

        lambda1, lambda2 = _hessian_eigenvalues(ixx, iyy, ixy)
        curvature = (lambda1 + lambda2) / 2.0
        ridge = np.maximum(np.maximum(lambda1, lambda2), 0.0)
        valley = np.maximum(-np.minimum(lambda1, lambda2), 0.0)

        return {
            "laplacian": stats_utils.basic_stats(laplacian, value_range=laplacian_range),
            "laplacian_variance": float(laplacian.var()),
            "hessian": {
                "ixx": stats_utils.basic_stats(ixx),
                "iyy": stats_utils.basic_stats(iyy),
                "ixy": stats_utils.basic_stats(ixy),
            },
            "hessian_eigenvalues": {
                "lambda1": stats_utils.reduce_stats(lambda1.ravel()),
                "lambda2": stats_utils.reduce_stats(lambda2.ravel()),
            },
            "curvature": stats_utils.reduce_stats(curvature.ravel()),
            "ridge_response": stats_utils.reduce_stats(ridge.ravel()),
            "valley_response": stats_utils.reduce_stats(valley.ravel()),
        }


def _operator_stats(gx: np.ndarray, gy: np.ndarray) -> Dict[str, object]:
    """Magnitude/orientation/edge battery shared by all four gradient
    operators in ``GradientExtractor``.
    """
    magnitude = np.sqrt(np.square(gx) + np.square(gy))
    orientation = np.arctan2(gy, gx)

    mag_max = float(magnitude.max()) if magnitude.size else 0.0
    binary = _otsu_edge_mask(magnitude, mag_max)
    edge_density = float(np.mean(binary > 0)) if binary.size else 0.0
    edge_continuity = _edge_continuity(binary)

    edge_orientation_histogram = _edge_orientation_histogram(orientation, magnitude)
    edge_strength_histogram = stats_utils.histogram(
        magnitude, value_range=(0.0, mag_max if mag_max > 0 else 1.0)
    )

    return {
        "magnitude": stats_utils.basic_stats(magnitude),
        "orientation": stats_utils.basic_stats(orientation, value_range=(-np.pi, np.pi)),
        "edge_density": edge_density,
        "edge_continuity": edge_continuity,
        "edge_orientation_histogram": edge_orientation_histogram.tolist(),
        "edge_strength_histogram": edge_strength_histogram.tolist(),
    }


def _otsu_edge_mask(magnitude: np.ndarray, mag_max: float) -> np.ndarray:
    if magnitude.size == 0 or mag_max <= 0:
        return np.zeros(magnitude.shape, dtype=np.uint8)
    scaled = (magnitude / mag_max * 255.0).astype(np.uint8)
    _, binary = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def _edge_continuity(binary: np.ndarray) -> float:
    if binary.size == 0 or not np.any(binary):
        return 0.0
    num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return 0.0
    sizes = stats[1:, cv2.CC_STAT_AREA]
    diagonal = float(np.hypot(*binary.shape))
    if diagonal == 0:
        return 0.0
    return float(sizes.mean() / diagonal)


def _edge_orientation_histogram(orientation: np.ndarray, magnitude: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(
        orientation, bins=_EDGE_ORIENTATION_BINS, range=(-np.pi, np.pi), weights=magnitude
    )
    total = counts.sum()
    if total <= 0:
        return np.zeros(_EDGE_ORIENTATION_BINS, dtype=np.float64)
    return counts.astype(np.float64) / total


def _hessian_eigenvalues(ixx: np.ndarray, iyy: np.ndarray, ixy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    trace = ixx + iyy
    det = ixx * iyy - np.square(ixy)
    half_trace = trace / 2.0
    discriminant = np.sqrt(np.maximum(np.square(half_trace) - det, 0.0))
    lambda1 = half_trace + discriminant
    lambda2 = half_trace - discriminant
    return lambda1, lambda2
