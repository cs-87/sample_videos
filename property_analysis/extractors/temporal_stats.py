"""Category 13: Temporal (property_list.md section 13).

Every per-frame statistic here needs the previous frame
(``FrameContext.previous``), and "temporal FFT" needs the *whole* sequence
-- which is why this extractor buffers a running per-frame brightness
signal in ``process_frame`` and only turns it into a spectrum in
``finalize()``. ``finalize()`` exists on every extractor for exactly this:
whole-video math that can't be produced frame-by-frame without holding the
entire video in memory. The buffering is exposed via ``sequence_state()``
rather than kept purely internal, so a parallel pipeline that splits the
video across worker processes can concatenate every worker's partial
signal, in chronological order, before computing the spectrum once (see
``finalize_from_sequence`` and ``core.FeatureExtractor``).

The first frame has no predecessor. Rather than omit keys on frame 0 (which
would break ``aggregation.aggregate_over_frames``'s assumption that every
frame's tree has the same shape), it returns the same keys with neutral
values (zero motion/change, perfectly "consistent" flow).
"""
from __future__ import annotations

from typing import Dict, List

import cv2
import numpy as np

from .. import stats_utils
from ..core import FrameContext, FeatureExtractor, register_extractor

_ZERO_FRAME_RESULT: Dict[str, float] = {
    "frame_mean_stability": 0.0,
    "frame_variance_stability": 0.0,
    "motion_magnitude": 0.0,
    "motion_direction": 0.0,
    "optical_flow_consistency": 1.0,
    "temporal_entropy": 0.0,
    "temporal_gradient": 0.0,
}


@register_extractor
class TemporalExtractor(FeatureExtractor):
    category = "temporal"

    def __init__(self) -> None:
        self._mean_signal: List[float] = []

    def process_frame(self, ctx: FrameContext) -> Dict[str, object]:
        gray = ctx.frame.gray
        self._mean_signal.append(float(gray.mean()))

        if ctx.previous is None:
            return dict(_ZERO_FRAME_RESULT)

        prev_gray = ctx.previous.gray
        diff = gray - prev_gray

        flow = cv2.calcOpticalFlowFarneback(
            prev_gray.astype(np.uint8), gray.astype(np.uint8),
            None, pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        fx, fy = flow[..., 0], flow[..., 1]
        magnitude, angle = cv2.cartToPolar(fx, fy)
        angle_flat, magnitude_flat = angle.ravel(), magnitude.ravel()

        return {
            "frame_mean_stability": abs(float(gray.mean()) - float(prev_gray.mean())),
            "frame_variance_stability": abs(float(gray.var()) - float(prev_gray.var())),
            "motion_magnitude": float(magnitude.mean()),
            "motion_direction": _circular_mean(angle_flat, magnitude_flat),
            "optical_flow_consistency": _circular_consistency(angle_flat, magnitude_flat),
            "temporal_entropy": stats_utils.entropy_of_values(diff, value_range=(-255.0, 255.0)),
            "temporal_gradient": float(np.abs(diff).mean()),
        }

    def sequence_state(self) -> List[float]:
        return self._mean_signal

    def finalize_from_sequence(self, sequence: List[float]) -> Dict[str, object]:
        signal = np.asarray(sequence, dtype=np.float64)
        if signal.size < 2:
            return {"temporal_fft": {"magnitude": [], "dominant_frequency_bin": 0, "spectral_entropy": 0.0}}

        detrended = signal - signal.mean()
        spectrum = np.abs(np.fft.rfft(detrended))
        dominant_bin = int(np.argmax(spectrum[1:]) + 1) if spectrum.size > 1 else 0
        spectrum_sum = spectrum.sum()
        normalized = spectrum / spectrum_sum if spectrum_sum > 0 else spectrum
        spectral_entropy = stats_utils.histogram_entropy(normalized) if spectrum_sum > 0 else 0.0

        return {
            "temporal_fft": {
                "magnitude": spectrum.tolist(),
                "dominant_frequency_bin": dominant_bin,
                "spectral_entropy": float(spectral_entropy),
            }
        }

    def finalize(self) -> Dict[str, object]:
        return self.finalize_from_sequence(self._mean_signal)


def _circular_mean(angles: np.ndarray, weights: np.ndarray) -> float:
    total_weight = weights.sum()
    if total_weight <= 1e-9:
        return 0.0
    sin_sum = float(np.sum(weights * np.sin(angles)))
    cos_sum = float(np.sum(weights * np.cos(angles)))
    return float(np.arctan2(sin_sum, cos_sum))


def _circular_consistency(angles: np.ndarray, weights: np.ndarray) -> float:
    """1.0 = every motion vector points the same way; 0.0 = directions
    cancel out (e.g. uniformly random)."""
    total_weight = weights.sum()
    if total_weight <= 1e-9:
        return 1.0
    sin_sum = float(np.sum(weights * np.sin(angles)))
    cos_sum = float(np.sum(weights * np.cos(angles)))
    resultant_length = np.sqrt(sin_sum ** 2 + cos_sum ** 2) / total_weight
    return float(resultant_length)
