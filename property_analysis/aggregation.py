"""Collapse a per-frame stream of stat trees into one per-video tree.

A category extractor's ``process_frame`` runs once per frame and returns a
tree of scalars/arrays. Storing that raw, per-frame, for every one of a few
hundred frames across sixteen categories would make the output huge and not
remotely "human readable". Instead every leaf is reduced, across the frame
axis, to ``{mean, std, min, max}`` -- the same primitive used inside
``patch_stats`` to reduce across *patches* within a frame (see
``stats_utils.reduce_stats``), so "collapse many samples of a statistic
into a compact descriptor" is implemented exactly once and reused at both
granularities.
"""
from __future__ import annotations

from typing import Any, List, Mapping

from . import stats_utils


def aggregate_over_frames(per_frame_trees: List[Mapping[str, Any]]) -> dict:
    """``per_frame_trees`` is one dict per frame, all structurally identical
    (they came from the same extractor instance). Returns one tree of the
    same shape with every leaf replaced by its temporal {mean, std, min, max}.
    """
    if not per_frame_trees:
        return {}

    first = per_frame_trees[0]
    if isinstance(first, Mapping):
        keys = first.keys()
        return {
            key: aggregate_over_frames([frame.get(key) for frame in per_frame_trees])
            for key in keys
        }
    return stats_utils.reduce_stats(per_frame_trees)
