"""Discovers every rankable "feature" (one recurring statistic, at one
JSON path, inside one category) across a folder of property_analysis
``analyze.py`` output files, and collects each feature's per-video
observations so ``aggregation.py``/``scoring.py`` can compare its behavior
*across* videos -- the whole point of this project (rank.md: "variance
across all videos", "stability across different content").

This module is the only place that understands property_analysis's JSON
shape. Everything downstream (metrics, aggregation, scoring, reporting)
works purely off ``FeatureRecord``/``FeatureObservation`` and has no idea
what the source JSON looked like -- so if property_analysis's schema ever
changes, this is the one file that needs to change with it.

Two structurally different leaf shapes exist in that JSON, and both are
recognized purely by their dict key set (no per-category special-casing
beyond that, so a new statistics category is handled automatically as long
as it follows one of these two conventions -- which every extractor does,
by construction, per property_analysis's own ``comparison.py``/
``aggregation.py`` design):

- ``{"original": ..., "captured": ..., "comparison": {...}}`` -- every
  category except ``robustness_maps``. There's a real original value and a
  real captured value to compare.
- ``{"mean": ..., "std": ..., "min": ..., "max": ...}`` with a *scalar*
  value -- ``robustness_maps``' own already-comparison-like fields
  (``mean_absolute_difference``, ``max_absolute_difference``,
  ``spatial_correlation``): there's no separate "original" to compare
  against, the value already *is* a similarity/error measure. Same leaf
  shape but with a *2D-array* value is a spatial map
  (``original_map``/``captured_map``/``difference_map``) -- those feed the
  robustness atlas (``atlas.py``), not per-feature ranking, since averaging
  them *is* the atlas.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from .categories import report_group_for_category, report_group_for_robustness_map_kind


class FeatureType(Enum):
    """Drives which metrics (see ``metrics/``) apply to a feature --
    "the program should automatically determine appropriate comparison
    metrics for different feature types" (rank.md).
    """
    SCALAR = "scalar"
    VECTOR = "vector"
    HISTOGRAM = "histogram"
    TEMPORAL_SEQUENCE = "temporal_sequence"
    COEFFICIENT_MATRIX = "coefficient_matrix"
    SPATIAL_MAP = "spatial_map"


class FeatureKind(Enum):
    """``COMPARISON``: has real original/captured values (every category
    except robustness_maps). ``DIRECT``: the stored value already *is* a
    comparison (robustness_maps' scalar fields) -- see module docstring.
    """
    COMPARISON = "comparison"
    DIRECT = "direct"


class Polarity(Enum):
    """For DIRECT features: is a *larger* value better (similarity-like,
    e.g. correlation) or a *smaller* value better (error-like, e.g. a
    difference)? Inferred from the field name (see ``_direct_polarity``)
    rather than a hardcoded per-field list, so a future DIRECT-producing
    category is handled automatically as long as it names fields the same
    way property_analysis already does (containing "correlation"/
    "similarity" vs. anything else).
    """
    LOWER_IS_BETTER = "lower_is_better"
    HIGHER_IS_BETTER = "higher_is_better"


@dataclass
class FeatureObservation:
    """One video's contribution to one feature."""
    original: Optional[Any] = None
    captured: Optional[Any] = None
    precomputed_comparison: Dict[str, Optional[float]] = field(default_factory=dict)
    direct_value: Optional[float] = None
    direct_polarity: Optional[Polarity] = None


@dataclass
class FeatureRecord:
    category: str
    path: str
    feature_type: FeatureType
    kind: FeatureKind
    report_group: str
    observations: Dict[str, FeatureObservation] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.category}::{self.path}"


#: map_kind -> array_field -> {video_id: 2D grid (list of lists)}
AtlasRawData = Dict[str, Dict[str, Dict[str, Any]]]


def discover_features(video_json_by_id: Dict[str, dict]) -> "tuple[Dict[str, FeatureRecord], AtlasRawData]":
    """``video_json_by_id`` maps a video identifier (e.g. the JSON's
    filename stem) to its loaded ``analyze.py`` output dict. Returns
    ``(features, atlas_raw)``.
    """
    features: Dict[str, FeatureRecord] = {}
    atlas_raw: AtlasRawData = {}

    for video_id, doc in video_json_by_id.items():
        categories = doc.get("categories", {})
        for category_name, category_node in categories.items():
            if category_name == "robustness_maps":
                _walk_robustness_maps(video_id, category_node, features, atlas_raw)
            else:
                _walk_comparison_tree(video_id, category_name, category_node, "", features)

    return features, atlas_raw


def _walk_comparison_tree(
    video_id: str, category: str, node: Any, path: str, out: Dict[str, FeatureRecord],
) -> None:
    if not isinstance(node, dict):
        return
    if set(node.keys()) == {"original", "captured", "comparison"}:
        _record_comparison_leaf(video_id, category, path, node, out)
        return
    for key, child in node.items():
        child_path = f"{path}.{key}" if path else key
        _walk_comparison_tree(video_id, category, child, child_path, out)


def _record_comparison_leaf(
    video_id: str, category: str, path: str, node: dict, out: Dict[str, FeatureRecord],
) -> None:
    original, captured = node.get("original"), node.get("captured")
    feature_type = _infer_comparison_feature_type(category, path, original)
    record_key = f"{category}::{path}"
    record = out.setdefault(record_key, FeatureRecord(
        category=category, path=path, feature_type=feature_type,
        kind=FeatureKind.COMPARISON, report_group=report_group_for_category(category),
    ))
    record.observations[video_id] = FeatureObservation(
        original=original, captured=captured,
        precomputed_comparison=node.get("comparison") or {},
    )


def _infer_comparison_feature_type(category: str, path: str, value: Any) -> FeatureType:
    last_key = path.rsplit(".", 1)[-1] if path else ""

    if isinstance(value, list):
        if value and isinstance(value[0], list):
            return FeatureType.SPATIAL_MAP
        if "histogram" in last_key:
            return FeatureType.HISTOGRAM
        if category == "temporal":
            return FeatureType.TEMPORAL_SEQUENCE
        if "per_coefficient" in last_key and _is_perfect_square(len(value)):
            return FeatureType.COEFFICIENT_MATRIX
        return FeatureType.VECTOR
    return FeatureType.SCALAR


def _is_perfect_square(n: int) -> bool:
    if n <= 0:
        return False
    root = int(round(n ** 0.5))
    return root * root == n


def _walk_robustness_maps(
    video_id: str, node: dict, out: Dict[str, FeatureRecord], atlas_raw: AtlasRawData,
) -> None:
    per_frame = node.get("per_frame", {}) if isinstance(node, dict) else {}
    for map_kind, fields in per_frame.items():
        if not isinstance(fields, dict):
            continue
        report_group = report_group_for_robustness_map_kind(map_kind)
        for field_name, reduced in fields.items():
            if not isinstance(reduced, dict) or "mean" not in reduced:
                continue
            mean_value = reduced["mean"]

            if field_name in ("original_map", "captured_map", "difference_map"):
                atlas_raw.setdefault(map_kind, {}).setdefault(field_name, {})[video_id] = mean_value
                continue

            path = f"per_frame.{map_kind}.{field_name}"
            record_key = f"robustness_maps::{path}"
            record = out.setdefault(record_key, FeatureRecord(
                category="robustness_maps", path=path, feature_type=FeatureType.SCALAR,
                kind=FeatureKind.DIRECT, report_group=report_group,
            ))
            record.observations[video_id] = FeatureObservation(
                direct_value=mean_value, direct_polarity=_direct_polarity(field_name),
            )


def _direct_polarity(field_name: str) -> Polarity:
    lowered = field_name.lower()
    if "correlation" in lowered or "similarity" in lowered:
        return Polarity.HIGHER_IS_BETTER
    return Polarity.LOWER_IS_BETTER
