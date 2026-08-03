"""The Robustness Atlas (rank.md item #10): "Average all robustness maps
from all videos to identify which image regions consistently survive
camera capture." -- literally an elementwise mean, across every video, of
each robustness-map kind's (intensity/gradient/fft/dct/dwt/texture/blur/
noise) spatial difference grid, using the raw per-video grids
``feature_model.discover_features`` routed here instead of into per-feature
ranking (see that module's docstring for why).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from .feature_model import AtlasRawData


@dataclass
class AtlasMapKind:
    map_kind: str
    original_map: np.ndarray
    captured_map: np.ndarray
    difference_map: np.ndarray
    n_videos: int
    best_cell: Tuple[int, int]   # (row, col) of the lowest average difference -- most robust region
    worst_cell: Tuple[int, int]  # highest average difference -- least robust region


def build_atlas(atlas_raw: AtlasRawData) -> Dict[str, AtlasMapKind]:
    result: Dict[str, AtlasMapKind] = {}
    for map_kind, fields in atlas_raw.items():
        grids: Dict[str, np.ndarray] = {}
        n_videos = 0
        for field_name in ("original_map", "captured_map", "difference_map"):
            per_video = fields.get(field_name, {})
            if not per_video:
                continue
            arrays = [np.asarray(grid, dtype=np.float64) for grid in per_video.values()]
            n_videos = max(n_videos, len(arrays))
            grids[field_name] = np.mean(np.stack(arrays, axis=0), axis=0)

        if "difference_map" not in grids:
            continue
        diff = grids["difference_map"]
        best_idx = np.unravel_index(np.argmin(diff), diff.shape)
        worst_idx = np.unravel_index(np.argmax(diff), diff.shape)

        result[map_kind] = AtlasMapKind(
            map_kind=map_kind,
            original_map=grids.get("original_map", np.zeros_like(diff)),
            captured_map=grids.get("captured_map", np.zeros_like(diff)),
            difference_map=diff,
            n_videos=n_videos,
            best_cell=(int(best_idx[0]), int(best_idx[1])),
            worst_cell=(int(worst_idx[0]), int(worst_idx[1])),
        )
    return result


def describe_region(cell: Tuple[int, int], shape: Tuple[int, int]) -> str:
    """A geometric (thirds-of-the-frame), not statistical, description --
    "top-left", "center", "bottom-right", etc. -- for the human-readable
    recommendation. Thresholds here are structural (dividing the frame
    into thirds) rather than a tuned statistical cutoff.
    """
    row, col = cell
    rows, cols = shape
    vertical = "top" if row < rows / 3 else ("bottom" if row >= 2 * rows / 3 else "middle")
    horizontal = "left" if col < cols / 3 else ("right" if col >= 2 * cols / 3 else "center")
    if vertical == "middle" and horizontal == "center":
        return "center"
    if vertical == "middle":
        return horizontal
    if horizontal == "center":
        return vertical
    return f"{vertical}-{horizontal}"
