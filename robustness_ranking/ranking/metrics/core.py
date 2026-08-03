"""The metric plugin interface and registry.

"The program should automatically determine appropriate comparison
metrics for different feature types" (rank.md) is implemented as: every
metric declares which ``FeatureType``s it applies to
(``FeatureMetric.applies_to``); ``metrics_for(feature_type)`` returns
exactly those. Adding a metric for a new or existing feature type is a new
``FeatureMetric`` subclass decorated with ``@register_metric`` -- nothing
elsewhere in this project changes, mirroring property_analysis's own
extractor-plugin pattern.

Every metric also declares its own ``polarity`` (does a *larger* raw value
mean more robust, or a *smaller* one?) rather than the codebase silently
assuming one convention -- reported values stay in their natural,
interpretable units (e.g. "Jensen-Shannon distance: 0.02", not an invented
"similarity" that's really `1 - distance`), and ``aggregation.py``/
``scoring.py`` read ``polarity`` to combine metrics of different
orientations consistently.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Type

from ..feature_model import FeatureType, Polarity


class FeatureMetric(ABC):
    name: str = ""
    applies_to: Tuple[FeatureType, ...] = ()
    polarity: Polarity = Polarity.HIGHER_IS_BETTER

    @abstractmethod
    def compute(self, original: Any, captured: Any) -> Optional[float]:
        """One video's score for this metric, or ``None`` if undefined for
        this particular pair (e.g. correlation of two constant arrays).
        """
        raise NotImplementedError


_REGISTRY: Dict[str, Type[FeatureMetric]] = {}


def register_metric(cls: Type[FeatureMetric]) -> Type[FeatureMetric]:
    if not cls.name:
        raise ValueError(f"{cls.__name__} must set a non-empty 'name'")
    if not cls.applies_to:
        raise ValueError(f"{cls.__name__} must declare at least one FeatureType in 'applies_to'")
    if cls.name in _REGISTRY:
        raise ValueError(f"duplicate metric name '{cls.name}'")
    _REGISTRY[cls.name] = cls
    return cls


def metrics_for(feature_type: FeatureType) -> List[FeatureMetric]:
    return [cls() for cls in _REGISTRY.values() if feature_type in cls.applies_to]


def all_metric_names() -> List[str]:
    return sorted(_REGISTRY)
