"""Temporal Frame Matcher: the alignment preprocessing stage that runs
before any feature extraction (see ``build_out/temp_align.md``).

Concrete ``FrameAligner`` implementations live here (the ABC and its
supporting dataclasses live in ``core.py``, alongside every other plugin
interface this codebase uses):

- ``IdentityAligner`` -- frame *i* of the original maps to frame *i* of the
  captured video. Cheap, no pixel comparison; correct when the two videos
  really are already frame-aligned.
- ``TemporalFrameMatcher`` -- for every original frame, searches a
  configurable window of nearby captured frames and picks the one with the
  highest weighted similarity score. This is the "may be shifted by a few
  frames due to recording latency" case.

Similarity metrics (``SSIMMetric``, ``NCCMetric``) are their own small
plugin registry, exactly like the sixteen statistics extractors: a new
metric ("Allow additional similarity metrics to be added later") is a new
``SimilarityMetric`` subclass decorated with ``@register_metric``, not a
change to ``TemporalFrameMatcher``.

Feature extraction never imports anything from this module directly -- it
only ever consumes ``AlignmentResult.pairs`` via ``core.FrameAligner``, so
none of the search logic, metric weighting, or windowing here is visible to
(or assumable by) any extractor.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from typing import Dict, List, Optional, Type

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from .core import AlignmentRecord, AlignmentResult, Frame, FrameAligner, VideoFrameReader

#: Default weighted-score recipe: score = 0.5*SSIM + 0.5*NCC. Reproduces
#: build_out/temp_align.md's own worked examples exactly (e.g.
#: ssim=0.997, ncc=0.995 -> score=0.996).
DEFAULT_METRIC_WEIGHTS: Dict[str, float] = {"ssim": 0.5, "ncc": 0.5}

#: Frames are downscaled to this width before scoring. Alignment only
#: needs to *rank* candidate frames, not describe them -- a low-res proxy
#: is standard practice for sync search and is a small fraction of the
#: cost of the (already expensive, see ANALYSIS_DESIGN.md section 8)
#: full-resolution feature-extraction stage that follows it.
DEFAULT_MATCHING_WIDTH = 320

#: Candidate captured frames searched per original frame: i-2 .. i+2.
DEFAULT_WINDOW = 2


class SimilarityMetric(ABC):
    """One named way to score how similar two (already resized, grayscale)
    frames are. Higher is more similar.
    """

    name: str = ""

    @abstractmethod
    def score(self, original_view: np.ndarray, candidate_view: np.ndarray) -> float:
        raise NotImplementedError


_METRIC_REGISTRY: Dict[str, Type[SimilarityMetric]] = {}


def register_metric(cls: Type[SimilarityMetric]) -> Type[SimilarityMetric]:
    if not cls.name:
        raise ValueError(f"{cls.__name__} must set a non-empty 'name'")
    if cls.name in _METRIC_REGISTRY:
        raise ValueError(f"duplicate similarity metric '{cls.name}'")
    _METRIC_REGISTRY[cls.name] = cls
    return cls


def registered_metrics() -> Dict[str, Type[SimilarityMetric]]:
    return dict(_METRIC_REGISTRY)


@register_metric
class SSIMMetric(SimilarityMetric):
    """Structural similarity (grayscale), per spec."""

    name = "ssim"

    def score(self, original_view: np.ndarray, candidate_view: np.ndarray) -> float:
        value = structural_similarity(original_view, candidate_view, data_range=255.0)
        return float(value)


@register_metric
class NCCMetric(SimilarityMetric):
    """Normalized cross-correlation: cosine similarity of the two
    mean-subtracted views. 1.0 for identical (up to a positive scale
    factor) frames, 0.0 for uncorrelated, negative for anti-correlated.
    """

    name = "ncc"

    def score(self, original_view: np.ndarray, candidate_view: np.ndarray) -> float:
        a = original_view.astype(np.float64) - original_view.mean()
        b = candidate_view.astype(np.float64) - candidate_view.mean()
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom < 1e-9:
            # Both (near-)constant frames: perfectly similar iff both sides
            # are (near-)constant, which is the case whenever we get here.
            return 1.0
        return float(np.dot(a.ravel(), b.ravel()) / denom)


class IdentityAligner(FrameAligner):
    """Frame *i* of the original maps to frame *i* of the captured video.
    Stops at whichever video has fewer frames. No pixel comparison, no
    search -- the fast path for videos already known to be frame-aligned.
    """

    def align(self, original_path: str, captured_path: str) -> AlignmentResult:
        with VideoFrameReader(original_path) as original_reader, \
                VideoFrameReader(captured_path) as captured_reader:
            n = min(original_reader.frame_count, captured_reader.frame_count)

        records = [AlignmentRecord(i, i, 0, {}) for i in range(n)]
        return AlignmentResult(
            strategy="IdentityAligner",
            pairs=[(i, i) for i in range(n)],
            frame_mapping=records,
            statistics=_compute_alignment_statistics(records),
        )


class TemporalFrameMatcher(FrameAligner):
    """For every original frame, searches captured frames in
    ``[i - window, i + window]`` and picks the one with the highest
    weighted similarity score (``sum(weight[metric] * metric.score(...))``).

    Streams both videos forward exactly once (consistent with
    ``VideoFrameReader``'s forward-only contract elsewhere in this
    codebase): the captured side is read into a small sliding buffer --
    at most ``2*window + 1`` decoded (and downscaled) frames at a time --
    rather than decoding the whole video, since the window needed for
    original frame *i* overlaps almost entirely with the window needed for
    frame *i+1*.
    """

    def __init__(
        self,
        window: int = DEFAULT_WINDOW,
        weights: Optional[Dict[str, float]] = None,
        matching_width: int = DEFAULT_MATCHING_WIDTH,
    ):
        self.window = max(0, window)
        self.weights = dict(weights) if weights is not None else dict(DEFAULT_METRIC_WEIGHTS)
        self.matching_width = matching_width

        available = registered_metrics()
        unknown = set(self.weights) - set(available)
        if unknown:
            raise ValueError(
                f"unknown similarity metric(s) in weights: {sorted(unknown)}; "
                f"registered metrics are {sorted(available)}"
            )
        self._metrics: Dict[str, SimilarityMetric] = {
            name: available[name]() for name in self.weights if self.weights[name] != 0
        }

    def align(self, original_path: str, captured_path: str) -> AlignmentResult:
        with VideoFrameReader(original_path) as original_reader, \
                VideoFrameReader(captured_path) as captured_reader:
            original_count = original_reader.frame_count
            captured_count = captured_reader.frame_count

            buffer: Dict[int, np.ndarray] = {}
            next_to_decode = 0

            def ensure_buffered(up_to_index: int) -> None:
                nonlocal next_to_decode
                while next_to_decode <= up_to_index and next_to_decode < captured_count:
                    frame = captured_reader.read_at(next_to_decode)
                    if frame is None:
                        break
                    buffer[next_to_decode] = self._matching_view(frame)
                    next_to_decode += 1

            records: List[AlignmentRecord] = []
            for i in range(original_count):
                original_frame = original_reader.read_at(i)
                if original_frame is None:
                    break
                original_view = self._matching_view(original_frame)

                lo = max(0, i - self.window)
                hi = min(captured_count - 1, i + self.window)
                if hi < lo:
                    continue
                ensure_buffered(hi)

                best_score = None
                best_index = None
                best_component_scores: Dict[str, float] = {}
                for candidate_index in range(lo, hi + 1):
                    candidate_view = buffer.get(candidate_index)
                    if candidate_view is None:
                        continue
                    component_scores = {
                        name: metric.score(original_view, candidate_view)
                        for name, metric in self._metrics.items()
                    }
                    weighted = sum(self.weights[name] * value for name, value in component_scores.items())
                    if best_score is None or weighted > best_score:
                        best_score = weighted
                        best_index = candidate_index
                        best_component_scores = component_scores

                if best_index is None:
                    continue

                records.append(AlignmentRecord(
                    original_index=i,
                    captured_index=best_index,
                    offset=best_index - i,
                    scores={**best_component_scores, "score": float(best_score)},
                ))

                # Anything indexed before this no longer falls in any future
                # frame's window (the window only ever shifts forward).
                evict_before = i + 1 - self.window
                for stale_index in [idx for idx in buffer if idx < evict_before]:
                    del buffer[stale_index]

        return AlignmentResult(
            strategy="TemporalFrameMatcher",
            pairs=[(r.original_index, r.captured_index) for r in records],
            frame_mapping=records,
            statistics=_compute_alignment_statistics(records),
        )

    def _matching_view(self, frame: Frame) -> np.ndarray:
        gray = frame.gray
        height, width = gray.shape
        if width <= self.matching_width:
            return gray
        scale = self.matching_width / width
        new_size = (self.matching_width, max(1, int(round(height * scale))))
        return cv2.resize(gray.astype(np.float32), new_size, interpolation=cv2.INTER_AREA)


def _compute_alignment_statistics(records: List[AlignmentRecord]) -> Dict[str, object]:
    """The alignment-quality statistics build_out/temp_align.md asks to be
    included in the final report: how much of the video needed a
    correction, and how large that correction was.
    """
    if not records:
        return {
            "frames_matched": 0,
            "percent_offset_0": 0.0,
            "percent_offset_plus_1": 0.0,
            "percent_offset_minus_1": 0.0,
            "percent_offset_plus_2": 0.0,
            "percent_offset_minus_2": 0.0,
            "offset_histogram": {},
            "average_offset": 0.0,
            "median_offset": 0.0,
            "maximum_offset": 0.0,
            "max_absolute_offset": 0.0,
            "standard_deviation_offset": 0.0,
        }

    offsets = np.array([r.offset for r in records], dtype=np.float64)
    n = float(offsets.size)

    def percent_at(value: int) -> float:
        return float(100.0 * np.sum(offsets == value) / n)

    histogram = Counter(int(o) for o in offsets)
    return {
        "frames_matched": int(offsets.size),
        "percent_offset_0": percent_at(0),
        "percent_offset_plus_1": percent_at(1),
        "percent_offset_minus_1": percent_at(-1),
        "percent_offset_plus_2": percent_at(2),
        "percent_offset_minus_2": percent_at(-2),
        "offset_histogram": {str(offset): count for offset, count in sorted(histogram.items())},
        "average_offset": float(offsets.mean()),
        "median_offset": float(np.median(offsets)),
        "maximum_offset": float(offsets.max()),
        "max_absolute_offset": float(np.abs(offsets).max()),
        "standard_deviation_offset": float(offsets.std()),
    }
