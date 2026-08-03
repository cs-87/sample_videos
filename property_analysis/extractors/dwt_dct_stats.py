"""Category 8: DWT followed by DCT (property_list.md section 8).

"Use level-2 LL. Apply block DCT. Compute same statistics as DCT [category
6]." Level-2's LL band is exactly ``pywt.wavedec2(gray, "db2", level=2)[0]``
-- the approximation coefficients after two levels of decomposition -- so,
unlike ``dwt_stats.py``, no redundant multi-level calls are needed here:
only level 2 is asked for.

Why the block-DCT battery is duplicated here instead of imported
------------------------------------------------------------------
This is genuinely the same battery of statistics as category 6's DCT
extractor (``frequency_stats.py``), just applied to a smaller, wavelet
-derived input instead of the raw frame. That module is owned by a
different, concurrently-developed plugin and may not exist yet or may
change shape independently of this one. Importing across sibling plugin
modules would couple two independently-owned files for the sake of avoiding
~15 lines of code; duplicating this one self-contained helper is the
pragmatic choice. This is not a violation of the framework's "no duplicated
logic" rule -- that rule is about not reinventing shared numeric primitives
(entropy, histograms, percentiles, ...), which this helper still gets from
``stats_utils`` rather than recomputing by hand.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pywt
from scipy.fft import dctn

from .. import stats_utils
from ..core import FrameContext, FeatureExtractor, register_extractor

WAVELET = "db2"
DWT_LEVEL = 2
BLOCK_SIZE = 8


def _zigzag_order(n: int) -> List[Tuple[int, int]]:
    """Standard JPEG zigzag traversal order of an ``n x n`` grid: along each
    anti-diagonal ``i + j == s``, direction alternates (even ``s`` runs
    top-right to bottom-left, odd ``s`` runs bottom-left to top-right).
    """
    order: List[Tuple[int, int]] = []
    for s in range(2 * n - 1):
        lo, hi = max(0, s - n + 1), min(s, n - 1)
        rows = range(hi, lo - 1, -1) if s % 2 == 0 else range(lo, hi + 1)
        order.extend((i, s - i) for i in rows)
    return order


_ZIGZAG_8 = _zigzag_order(BLOCK_SIZE)


@register_extractor
class DwtThenDctExtractor(FeatureExtractor):
    category = "dwt_then_dct"

    def process_frame(self, ctx: FrameContext) -> Dict[str, object]:
        gray = ctx.frame.gray
        ll2 = pywt.wavedec2(gray, WAVELET, level=DWT_LEVEL)[0]
        return _block_dct_battery(ll2)


def _block_dct_battery(image: np.ndarray) -> Dict[str, object]:
    """Block-DCT statistics battery: block size 8x8, ``scipy.fft.dctn`` with
    ``norm="ortho"``, standard JPEG zigzag order, standard ``i + j``
    frequency-band thresholds (``< 3`` low, ``< 6`` mid, ``>= 6`` high).
    """
    n = BLOCK_SIZE
    patches = stats_utils.as_patches(image, n)
    n_blocks = patches.shape[0]

    if n_blocks == 0:
        empty = stats_utils.basic_stats(np.zeros((0,)))
        zeros_grid = np.zeros((n, n), dtype=np.float64).tolist()
        return {
            "dc": empty,
            "ac": empty,
            "energy_per_coefficient": zeros_grid,
            "variance_per_coefficient": zeros_grid,
            "zigzag_profile": np.zeros(n * n, dtype=np.float64).tolist(),
            "low_frequency_energy": 0.0,
            "mid_frequency_energy": 0.0,
            "high_frequency_energy": 0.0,
        }

    coeffs = dctn(patches, axes=(1, 2), norm="ortho")

    dc_values = coeffs[:, 0, 0]
    mask = np.ones((n, n), dtype=bool)
    mask[0, 0] = False
    ac_values = coeffs[:, mask]

    dc_vmin, dc_vmax = float(dc_values.min()), float(dc_values.max())
    if dc_vmin == dc_vmax:
        dc_vmax = dc_vmin + 1e-9
    ac_vmin, ac_vmax = float(ac_values.min()), float(ac_values.max())
    if ac_vmin == ac_vmax:
        ac_vmax = ac_vmin + 1e-9

    dc_stats = stats_utils.basic_stats(dc_values, value_range=(dc_vmin, dc_vmax))
    ac_stats = stats_utils.basic_stats(ac_values, value_range=(ac_vmin, ac_vmax))

    energy_per_coefficient = np.mean(np.square(coeffs), axis=0)
    variance_per_coefficient = np.var(coeffs, axis=0)

    zigzag_profile = [float(energy_per_coefficient[i, j]) for i, j in _ZIGZAG_8]

    freq_i, freq_j = np.indices((n, n))
    band_order = freq_i + freq_j
    low_mask = band_order < 3
    mid_mask = (band_order >= 3) & (band_order < 6)
    high_mask = band_order >= 6

    low_energy = float(energy_per_coefficient[low_mask].sum())
    mid_energy = float(energy_per_coefficient[mid_mask].sum())
    high_energy = float(energy_per_coefficient[high_mask].sum())
    total = low_energy + mid_energy + high_energy
    if total > 0:
        low_energy, mid_energy, high_energy = (
            low_energy / total, mid_energy / total, high_energy / total,
        )

    return {
        "dc": dc_stats,
        "ac": ac_stats,
        "energy_per_coefficient": energy_per_coefficient.tolist(),
        "variance_per_coefficient": variance_per_coefficient.tolist(),
        "zigzag_profile": zigzag_profile,
        "low_frequency_energy": low_energy,
        "mid_frequency_energy": mid_energy,
        "high_frequency_energy": high_energy,
    }
