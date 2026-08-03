"""Maps the 16 raw extraction categories (property_analysis/extractors/)
onto the 10 report-level groupings rank.md asks for: Pixel, Gradient, FFT,
DCT, Wavelet, Texture, Blur, Noise, Temporal, Transforms.

This mapping is a plain dict specifically so a new raw category is a
one-line addition here, not a code change anywhere else ("design the
project so new feature categories can easily be added" -- rank.md). A raw
category with no entry falls into "Other" rather than raising, so an
unmapped future category still gets ranked, just not pre-classified.

``robustness_maps`` is unique: it isn't one statistics category but eight
(one per map kind: intensity, gradient, fft, dct, dwt, texture, blur,
noise -- see property_analysis's ``extractors/robustness_maps.py``), each
of which naturally belongs with the *matching* report group rather than
its own "Robustness Maps" bucket. ``ROBUSTNESS_MAP_KIND_TO_REPORT_GROUP``
handles that one-to-many case; everything else is a straight category name
lookup.
"""
from __future__ import annotations

from typing import Dict

REPORT_GROUPS = (
    "Pixel", "Gradient", "FFT", "DCT", "Wavelet",
    "Texture", "Blur", "Noise", "Temporal", "Transforms", "Other",
)

RAW_CATEGORY_TO_REPORT_GROUP: Dict[str, str] = {
    "pixel_statistics": "Pixel",
    "local_patch_statistics": "Pixel",
    "saliency": "Pixel",
    "gradient": "Gradient",
    "second_derivative": "Gradient",
    "fft": "FFT",
    "dct": "DCT",
    "dwt": "Wavelet",
    "dwt_then_dct": "Wavelet",
    "wavelet_packet": "Wavelet",
    "texture": "Texture",
    "blur": "Blur",
    "noise": "Noise",
    "temporal": "Temporal",
    "alternative_transforms": "Transforms",
    # robustness_maps is handled per map-kind, see below -- listed here
    # only so a lookup miss is unambiguous rather than accidental.
}

#: robustness_maps' per-map-kind scalar fields (mean_absolute_difference,
#: max_absolute_difference, spatial_correlation) join whichever report
#: group already covers that *kind* of signal, since a map named "dct" is
#: describing DCT-domain survival just as much as the "dct" category is.
ROBUSTNESS_MAP_KIND_TO_REPORT_GROUP: Dict[str, str] = {
    "intensity": "Pixel",
    "gradient": "Gradient",
    "fft": "FFT",
    "dct": "DCT",
    "dwt": "Wavelet",
    "texture": "Texture",
    "blur": "Blur",
    "noise": "Noise",
}


def report_group_for_category(raw_category: str) -> str:
    return RAW_CATEGORY_TO_REPORT_GROUP.get(raw_category, "Other")


def report_group_for_robustness_map_kind(map_kind: str) -> str:
    return ROBUSTNESS_MAP_KIND_TO_REPORT_GROUP.get(map_kind, "Other")
