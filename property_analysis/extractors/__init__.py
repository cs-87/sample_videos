"""Importing this package registers every extractor (via the
``@register_extractor`` / ``@register_pair_extractor`` decorators in
``core.py``) by import side effect. ``pipeline.py`` only ever needs to
import this package -- it never needs to know the individual module names
below. Adding a new category is exactly: create the module, add one import
line here.
"""
from . import (
    pixel_stats,             # category 1:  pixel_statistics
    patch_stats,              # category 2:  local_patch_statistics
    gradient_stats,           # categories 3-4: gradient, second_derivative
    frequency_stats,          # categories 5-6: fft, dct
    dwt_stats,                # category 7:  dwt
    dwt_dct_stats,            # category 8:  dwt_then_dct
    wavelet_packet_stats,     # category 9:  wavelet_packet
    texture_stats,            # category 10: texture
    quality_stats,            # categories 11-12: blur, noise
    temporal_stats,           # category 13: temporal
    saliency_stats,           # category 14: saliency
    alt_transforms_stats,     # category 15: alternative_transforms
    robustness_maps,          # category 16: robustness_maps
)

__all__ = [
    "pixel_stats",
    "patch_stats",
    "gradient_stats",
    "frequency_stats",
    "dwt_stats",
    "dwt_dct_stats",
    "wavelet_packet_stats",
    "texture_stats",
    "quality_stats",
    "temporal_stats",
    "saliency_stats",
    "alt_transforms_stats",
    "robustness_maps",
]
