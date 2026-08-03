"""Category 7: Discrete Wavelet Transform statistics (property_list.md
section 7).

Wavelet ``db2``, levels 1-4, every level's LL/LH/HL/HH band summarized with
mean/variance/energy/entropy/histogram/skewness/kurtosis/correlation.

Why LL is computed via separate calls per level
------------------------------------------------
``pywt.wavedec2(gray, "db2", level=4)`` returns
``[cA_4, (cH_4, cV_4, cD_4), (cH_3, cV_3, cD_3), (cH_2, cV_2, cD_2),
(cH_1, cV_1, cD_1)]``: exactly one approximation (LL) band -- the coarsest,
level-4 one -- and one detail triple (LH/HL/HH, i.e. cH/cV/cD) per level.
That's how a standard multilevel DWT works: LL only exists as an
intermediate signal that gets *further* decomposed into the next level's
four bands, so "level 2's own LL" is not a sub-array sitting anywhere in a
single ``level=4`` call's output -- it was consumed on the way to producing
level 3 and 4.

The spec nonetheless asks for "every level and every band including LL", so
to report something meaningful for levels 1-3's LL we recompute it directly:
``pywt.wavedec2(gray, "db2", level=k)[0]`` gives exactly "the approximation
coefficients after k levels of decomposition", i.e. level ``k``'s own LL
band, for any ``k``. Calling ``wavedec2`` once per level (four calls total,
one of which duplicates work already done to get the H/V/D bands) is
redundant but simple, obviously correct, and cheap relative to a single
frame's decode/analysis cost -- clarity over micro-optimizing away the
redundant work.

Correlation is against the LL band of the *same* level (for LL itself this
is a self-correlation of 1.0, which is expected and not special-cased away).
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pywt

from .. import stats_utils
from ..core import FrameContext, FeatureExtractor, register_extractor

WAVELET = "db2"
LEVELS = (1, 2, 3, 4)
BANDS = ("LL", "LH", "HL", "HH")


@register_extractor
class DwtStatisticsExtractor(FeatureExtractor):
    category = "dwt"

    def process_frame(self, ctx: FrameContext) -> Dict[str, object]:
        gray = ctx.frame.gray
        max_level = max(LEVELS)
        coeffs = pywt.wavedec2(gray, WAVELET, level=max_level)

        result: Dict[str, object] = {}
        for level in LEVELS:
            detail_index = max_level + 1 - level
            cH, cV, cD = coeffs[detail_index]
            ll = pywt.wavedec2(gray, WAVELET, level=level)[0]

            bands = {"LL": ll, "LH": cH, "HL": cV, "HH": cD}
            result[f"level_{level}"] = {
                name: _band_stats(band, ll) for name, band in bands.items()
            }
        return result


def _band_stats(band: np.ndarray, ll_band: np.ndarray) -> Dict[str, object]:
    """Summarize one DWT band. ``basic_stats`` supplies mean/variance/
    histogram/histogram_entropy plus (as ``histogram_skewness`` and
    ``histogram_kurtosis``) the spec's "skewness"/"kurtosis" bullets, so
    those are not recomputed here. ``energy`` and ``correlation`` (against
    ``ll_band``, the same level's LL band) are the only additions.
    """
    vmin, vmax = float(band.min()), float(band.max())
    if vmin == vmax:
        vmax = vmin + 1e-9
    stats = stats_utils.basic_stats(band, value_range=(vmin, vmax))
    stats["energy"] = stats_utils.energy(band)
    stats["correlation"] = stats_utils.pearson_correlation(band, ll_band)
    return stats
