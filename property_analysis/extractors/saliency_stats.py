"""Category 14: Saliency (property_list.md section 14).

Like every other category, saliency is computed on ``ctx.frame.gray`` (never
color), converted to ``uint8`` locally since both saliency paths below
require it -- ``ctx.frame.gray`` itself is never mutated.

Saliency map: this environment's OpenCV build was checked directly
(``hasattr(cv2, "saliency")``) and ``cv2.saliency.StaticSaliencySpectralResidual_create()``
is present and runs cleanly on a test frame, so it is used as the primary
path -- it is the canonical, tested implementation of spectral-residual
saliency (Hou & Zhang 2007), and reusing it avoids maintaining a parallel
FFT implementation for the common case. It is wrapped in a try/except and,
if it is ever missing or raises (older/minimal opencv builds without the
``saliency`` module compiled in), this module falls back to a manual
spectral-residual computation built directly from ``numpy.fft`` plus
``cv2.blur``/``cv2.GaussianBlur``, which needs nothing beyond the OpenCV
core build already used everywhere in this framework. Either path yields a
per-pixel map normalized to [0, 1]; it is never stored in full (far too
large for the JSON schema), only summarized below.

``attention_map`` reduces the map to a saliency-weighted centroid (x, y) --
"where" attention concentrates -- plus the saliency-weighted RMS distance of
every pixel from that centroid -- "how tightly" it concentrates there (small
spread: one dominant salient region; large spread: saliency spread across
the frame). The spread is normalized by the frame diagonal so it stays a
bounded, resolution-independent number like everything else in this
framework.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from .. import stats_utils
from ..core import FrameContext, FeatureExtractor, register_extractor

#: Coarse grid for "local importance" -- how unevenly saliency is
#: distributed across the frame. Deliberately coarse (unlike category 2's
#: patch grids): this is a spatial-concentration question, not a per-region
#: moment battery, so 64 cells is plenty and keeps the loop trivial (mirrors
#: the grid-loop pattern in pixel_stats.py's local histogram stability).
_LOCAL_IMPORTANCE_GRID: Tuple[int, int] = (8, 8)


def _cv2_saliency_map(gray_u8: np.ndarray) -> Optional[np.ndarray]:
    try:
        detector = cv2.saliency.StaticSaliencySpectralResidual_create()
        ok, sal = detector.computeSaliency(gray_u8)
        if not ok or sal is None:
            return None
        return sal.astype(np.float64)
    except Exception:
        return None


def _manual_spectral_residual_saliency(gray: np.ndarray) -> np.ndarray:
    f = np.fft.fft2(gray)
    log_amplitude = np.log(np.abs(f) + 1e-8)
    phase = np.angle(f)
    smoothed = cv2.blur(log_amplitude.astype(np.float32), (3, 3)).astype(np.float64)
    spectral_residual = log_amplitude - smoothed
    saliency = np.abs(np.fft.ifft2(np.exp(spectral_residual + 1j * phase))) ** 2
    return cv2.GaussianBlur(saliency.astype(np.float32), (5, 5), sigmaX=2.5).astype(np.float64)


def _normalize(saliency: np.ndarray) -> np.ndarray:
    saliency = np.asarray(saliency, dtype=np.float64)
    max_val = float(saliency.max()) if saliency.size else 0.0
    if max_val <= 0.0:
        return np.zeros_like(saliency)
    return saliency / max_val


def _compute_saliency_map(gray: np.ndarray) -> np.ndarray:
    gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)
    sal = _cv2_saliency_map(gray_u8)
    if sal is None:
        sal = _manual_spectral_residual_saliency(gray)
    return _normalize(sal)


def _local_importance(saliency_map: np.ndarray, grid: Tuple[int, int] = _LOCAL_IMPORTANCE_GRID) -> Dict[str, object]:
    h, w = saliency_map.shape
    grid_rows, grid_cols = grid
    block_h, block_w = h // grid_rows, w // grid_cols
    if block_h == 0 or block_w == 0:
        return stats_utils.reduce_stats(np.zeros((0,)))

    cell_means = []
    for r in range(grid_rows):
        for c in range(grid_cols):
            block = saliency_map[r * block_h:(r + 1) * block_h, c * block_w:(c + 1) * block_w]
            cell_means.append(float(block.mean()))
    return stats_utils.reduce_stats(cell_means)


def _attention_map(saliency_map: np.ndarray) -> Dict[str, float]:
    h, w = saliency_map.shape
    total = float(saliency_map.sum())
    if h == 0 or w == 0 or total <= 0.0:
        return {"centroid_x": 0.0, "centroid_y": 0.0, "spread": 0.0}

    ys, xs = np.mgrid[0:h, 0:w]
    x_centroid = float((xs * saliency_map).sum() / total)
    y_centroid = float((ys * saliency_map).sum() / total)
    spread = float(np.sqrt(
        (saliency_map * ((xs - x_centroid) ** 2 + (ys - y_centroid) ** 2)).sum() / total
    ))
    diagonal = float(np.sqrt(w ** 2 + h ** 2))
    return {
        "centroid_x": x_centroid / w,
        "centroid_y": y_centroid / h,
        "spread": spread / diagonal if diagonal > 0.0 else 0.0,
    }


@register_extractor
class SaliencyExtractor(FeatureExtractor):
    category = "saliency"

    def process_frame(self, ctx: FrameContext) -> Dict[str, object]:
        saliency_map = _compute_saliency_map(ctx.frame.gray)
        return {
            "saliency_map": stats_utils.basic_stats(saliency_map, value_range=(0.0, 1.0)),
            "local_importance": _local_importance(saliency_map),
            "attention_map": _attention_map(saliency_map),
        }
