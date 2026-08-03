"""Importing this package registers every metric plugin by import side
effect (see ``core.register_metric``). ``aggregation.py`` only ever
imports ``metrics_for``/``all_metric_names`` from ``metrics.core`` -- it
never needs to know these module names; adding a metric is one new file
plus one import line here.
"""
from . import histogram_metrics, matrix_metrics, vector_metrics  # noqa: F401
from .core import FeatureMetric, all_metric_names, metrics_for, register_metric

__all__ = ["FeatureMetric", "register_metric", "metrics_for", "all_metric_names"]
