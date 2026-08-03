"""Orchestrates one original/captured video pair through the alignment
preprocessing stage and every registered extractor, and assembles the final
JSON-able result.

This module contains no statistics itself -- it only wires together
``core`` (frame reading + the plugin interface), ``alignment`` (the
Temporal Frame Matcher preprocessing stage that runs first), ``aggregation``
(per-frame -> per-video), and ``comparison`` (original vs. captured). Adding
a new extractor never requires touching this file; it is discovered
automatically through the registry once its module is imported by
``extractors/__init__``. Likewise, feature extraction here only ever
consumes ``AlignmentResult.pairs`` -- it has no idea whether they came from
assuming index equality or a full similarity search (see ``alignment.py``).

Two execution paths share all of that assembly logic:

- **Serial** (``workers=1``, the default): one process, one pass over the
  video, exactly as before.
- **Parallel** (``workers>1``): the aligned frame-pair sequence is split
  into contiguous chunks, one per worker process (see ``_process_chunk``).
  Every category except ``temporal`` is embarrassingly parallel across
  frames -- ``process_frame``/``process_pair`` for frame *i* never depends
  on any frame but *i* and (for ``temporal`` specifically) *i-1*, which is
  why each worker is handed one "warm-up" frame from the end of the
  previous chunk purely to seed that dependency. ``temporal``'s
  ``finalize()`` (temporal FFT) is the one thing that genuinely needs the
  *whole* video's signal in order; that's what ``sequence_state()`` /
  ``finalize_from_sequence()`` (see ``core.FeatureExtractor``) exist for --
  each worker exposes its chunk's partial signal, the main process
  concatenates them in chronological order, and finalizes once on a fresh
  instance. No extractor other than ``temporal`` needs to think about any
  of this; the default ``sequence_state``/``finalize_from_sequence`` make
  every other category parallel-safe for free.
"""
from __future__ import annotations

import datetime
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import aggregation, comparison, extractors  # noqa: F401  (populates the registry)
from .alignment import TemporalFrameMatcher
from .core import (
    AlignmentResult,
    BufferedFrameReader,
    FrameAligner,
    FrameContext,
    VideoFrameReader,
    registered_frame_extractors,
    registered_pair_extractors,
)

#: (pair_number, original_index, captured_index)
_SelectedPair = Tuple[int, int, int]


class AnalysisPipeline:
    """Runs the alignment preprocessing stage, then every registered
    extractor, over an (original, captured) video pair, producing one
    JSON-serializable result dict plus the full frame mapping.
    """

    def __init__(
        self,
        aligner: Optional[FrameAligner] = None,
        frame_stride: int = 1,
        max_frames: Optional[int] = None,
        workers: int = 1,
    ):
        #: Defaults to the Temporal Frame Matcher (SSIM+NCC windowed
        #: search) rather than assuming index equality -- per
        #: build_out/temp_align.md, the captured video may be shifted by a
        #: few frames, and that shouldn't be assumed away by default. Pass
        #: ``alignment.IdentityAligner()`` explicitly for the fast path
        #: when the two videos are already known to be frame-aligned.
        self.aligner = aligner or TemporalFrameMatcher()
        self.frame_stride = max(1, frame_stride)
        self.max_frames = max_frames
        self.workers = max(1, workers)

    def run(self, original_path: str, captured_path: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Returns ``(result, frame_mapping)``: ``result`` is the full
        category-by-category report (including alignment statistics under
        ``result["temporal_alignment"]``); ``frame_mapping`` is the
        per-original-frame alignment record list -- meant to be written to
        its own "frame mapping file" alongside ``result`` (see
        ``analyze.py``), not embedded in ``result`` itself.
        """
        alignment_result = self.aligner.align(original_path, captured_path)
        if self.workers == 1:
            result = self._run_serial(original_path, captured_path, alignment_result)
        else:
            result = self._run_parallel(original_path, captured_path, alignment_result)

        frame_mapping = to_json_safe([record.to_dict() for record in alignment_result.frame_mapping])
        return result, frame_mapping

    # ------------------------------------------------------------------
    # Serial path
    # ------------------------------------------------------------------

    def _run_serial(
        self, original_path: str, captured_path: str, alignment_result: AlignmentResult,
    ) -> Dict[str, Any]:
        frame_extractor_classes = registered_frame_extractors()
        pair_extractor_classes = registered_pair_extractors()

        selected: List[Tuple[int, int]] = []
        for pair_number, (orig_idx, cap_idx) in enumerate(alignment_result.pairs):
            if pair_number % self.frame_stride != 0:
                continue
            if self.max_frames is not None and len(selected) >= self.max_frames:
                break
            selected.append((orig_idx, cap_idx))

        # The captured index a windowed aligner (TemporalFrameMatcher) picks
        # can repeat or move backward even though orig_idx always advances
        # (see BufferedFrameReader) -- this suffix-min is how the buffer
        # knows it's safe to evict a cached captured frame at each step.
        cap_suffix_min = _suffix_min([cap_idx for _, cap_idx in selected])

        with VideoFrameReader(original_path) as original_reader, \
                VideoFrameReader(captured_path) as captured_reader:
            captured_buffer = BufferedFrameReader(captured_reader)

            original_instances = {name: cls() for name, cls in frame_extractor_classes.items()}
            captured_instances = {name: cls() for name, cls in frame_extractor_classes.items()}
            pair_instances = {name: cls() for name, cls in pair_extractor_classes.items()}

            per_frame_original: Dict[str, List[dict]] = {name: [] for name in frame_extractor_classes}
            per_frame_captured: Dict[str, List[dict]] = {name: [] for name in frame_extractor_classes}
            per_frame_pairs: Dict[str, List[dict]] = {name: [] for name in pair_extractor_classes}

            previous_original = None
            previous_captured = None
            n_pairs_seen = 0

            for k, (orig_idx, cap_idx) in enumerate(selected):
                original_frame = original_reader.read_at(orig_idx)
                captured_frame = captured_buffer.get(cap_idx)
                if original_frame is None or captured_frame is None:
                    break

                original_ctx = FrameContext(
                    frame=original_frame, previous=previous_original,
                    fps=original_reader.fps, frame_count=original_reader.frame_count,
                )
                captured_ctx = FrameContext(
                    frame=captured_frame, previous=previous_captured,
                    fps=captured_reader.fps, frame_count=captured_reader.frame_count,
                )

                for name, extractor in original_instances.items():
                    per_frame_original[name].append(extractor.process_frame(original_ctx))
                for name, extractor in captured_instances.items():
                    per_frame_captured[name].append(extractor.process_frame(captured_ctx))
                for name, extractor in pair_instances.items():
                    per_frame_pairs[name].append(extractor.process_pair(original_ctx, captured_ctx))

                previous_original, previous_captured = original_frame, captured_frame
                n_pairs_seen += 1

                next_min_needed = cap_suffix_min[k + 1] if k + 1 < len(selected) else cap_idx + 1
                captured_buffer.evict_before(next_min_needed)

            categories = _finalize_categories(
                frame_extractor_classes, pair_extractor_classes,
                per_frame_original, per_frame_captured, per_frame_pairs,
                sequence_state_original={name: ext.sequence_state() for name, ext in original_instances.items()},
                sequence_state_captured={name: ext.sequence_state() for name, ext in captured_instances.items()},
                sequence_state_pairs={name: ext.sequence_state() for name, ext in pair_instances.items()},
            )

            return to_json_safe(_assemble_result(
                alignment_result, self.frame_stride, n_pairs_seen,
                original_path, captured_path,
                _video_metadata(original_reader), _video_metadata(captured_reader),
                categories,
            ))

    # ------------------------------------------------------------------
    # Parallel path
    # ------------------------------------------------------------------

    def _run_parallel(
        self, original_path: str, captured_path: str, alignment_result: AlignmentResult,
    ) -> Dict[str, Any]:
        frame_extractor_classes = registered_frame_extractors()
        pair_extractor_classes = registered_pair_extractors()

        with VideoFrameReader(original_path) as probe_original, \
                VideoFrameReader(captured_path) as probe_captured:
            original_meta = _video_metadata(probe_original)
            captured_meta = _video_metadata(probe_captured)

        selected: List[_SelectedPair] = []
        for pair_number, (orig_idx, cap_idx) in enumerate(alignment_result.pairs):
            if pair_number % self.frame_stride != 0:
                continue
            if self.max_frames is not None and len(selected) >= self.max_frames:
                break
            selected.append((pair_number, orig_idx, cap_idx))

        if not selected:
            categories = _finalize_categories(
                frame_extractor_classes, pair_extractor_classes,
                {name: [] for name in frame_extractor_classes},
                {name: [] for name in frame_extractor_classes},
                {name: [] for name in pair_extractor_classes},
                sequence_state_original={name: [] for name in frame_extractor_classes},
                sequence_state_captured={name: [] for name in frame_extractor_classes},
                sequence_state_pairs={name: [] for name in pair_extractor_classes},
            )
            return to_json_safe(_assemble_result(
                alignment_result, self.frame_stride, 0,
                original_path, captured_path, original_meta, captured_meta, categories,
            ))

        n_workers = max(1, min(self.workers, len(selected)))
        chunks = _split_into_chunks(selected, n_workers)

        warmups: List[Optional[Tuple[int, int]]] = [None]
        for i in range(1, len(chunks)):
            _prev_pair_number, prev_orig_idx, prev_cap_idx = chunks[i - 1][-1]
            warmups.append((prev_orig_idx, prev_cap_idx))

        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            chunk_results = list(executor.map(
                _process_chunk,
                [original_path] * len(chunks),
                [captured_path] * len(chunks),
                chunks,
                warmups,
            ))

        per_frame_original = {name: [] for name in frame_extractor_classes}
        per_frame_captured = {name: [] for name in frame_extractor_classes}
        per_frame_pairs = {name: [] for name in pair_extractor_classes}
        sequence_state_original = {name: [] for name in frame_extractor_classes}
        sequence_state_captured = {name: [] for name in frame_extractor_classes}
        sequence_state_pairs = {name: [] for name in pair_extractor_classes}

        n_pairs_seen = 0
        for chunk_result in chunk_results:
            n_pairs_seen += chunk_result["n_processed"]
            for name in frame_extractor_classes:
                per_frame_original[name].extend(chunk_result["per_frame_original"][name])
                per_frame_captured[name].extend(chunk_result["per_frame_captured"][name])
                sequence_state_original[name].extend(chunk_result["sequence_state_original"][name])
                sequence_state_captured[name].extend(chunk_result["sequence_state_captured"][name])
            for name in pair_extractor_classes:
                per_frame_pairs[name].extend(chunk_result["per_frame_pairs"][name])
                sequence_state_pairs[name].extend(chunk_result["sequence_state_pairs"][name])

        categories = _finalize_categories(
            frame_extractor_classes, pair_extractor_classes,
            per_frame_original, per_frame_captured, per_frame_pairs,
            sequence_state_original, sequence_state_captured, sequence_state_pairs,
        )

        return to_json_safe(_assemble_result(
            alignment_result, self.frame_stride, n_pairs_seen,
            original_path, captured_path, original_meta, captured_meta, categories,
        ))


def _suffix_min(values: List[int]) -> List[int]:
    """``result[k] == min(values[k:])``. Used to know when a cached
    captured frame is safe to evict: at step *k*, nothing from step *k+1*
    onward will ever request an index below ``result[k + 1]``, which is
    exactly true whenever a windowed aligner's matched captured index
    isn't strictly increasing (see ``BufferedFrameReader``).
    """
    result = [0] * len(values)
    running: Optional[int] = None
    for i in range(len(values) - 1, -1, -1):
        running = values[i] if running is None else min(running, values[i])
        result[i] = running
    return result


def _split_into_chunks(items: List[_SelectedPair], n_chunks: int) -> List[List[_SelectedPair]]:
    """Split ``items`` into ``n_chunks`` contiguous, near-equal-sized
    pieces, preserving order -- chunk *i* immediately precedes chunk
    *i+1* in the original sequence. That order guarantee is what makes a
    worker's single "warm-up" predecessor frame well-defined, and what
    makes concatenating every worker's ``sequence_state()`` output a
    correct way to reassemble the full chronological signal.
    """
    n_chunks = max(1, min(n_chunks, len(items)))
    base, remainder = divmod(len(items), n_chunks)
    chunks = []
    start = 0
    for i in range(n_chunks):
        size = base + (1 if i < remainder else 0)
        if size:
            chunks.append(items[start:start + size])
        start += size
    return chunks


def _process_chunk(
    original_path: str,
    captured_path: str,
    chunk_pairs: List[_SelectedPair],
    warmup_pair: Optional[Tuple[int, int]],
) -> Dict[str, Any]:
    """Runs in a worker process: processes one contiguous chunk of aligned
    frame pairs through every registered extractor, using fresh extractor
    instances local to this chunk. ``warmup_pair`` (the last pair of the
    *previous* chunk, or ``None`` for the very first chunk) is decoded
    purely to seed ``previous_original``/``previous_captured`` for
    ``temporal``'s frame-to-frame comparison -- its own per-frame result
    isn't recorded here, since it belongs to the previous chunk.

    Only plain dicts/lists of numbers cross the process boundary in either
    direction -- no raw frame arrays -- to keep IPC cheap.
    """
    # OpenCV defaults to using every logical core for its own internal
    # parallelism (cv2.getNumThreads()). That's correct for one process,
    # but fatal for throughput here: with N worker *processes* each also
    # spawning up to N internal OpenCV threads, the machine oversubscribes
    # by up to N^2 threads and thrashes instead of speeding up. Each worker
    # pins itself to one OpenCV thread so process-level parallelism is the
    # only parallelism in play.
    cv2.setNumThreads(1)

    frame_extractor_classes = registered_frame_extractors()
    pair_extractor_classes = registered_pair_extractors()

    original_instances = {name: cls() for name, cls in frame_extractor_classes.items()}
    captured_instances = {name: cls() for name, cls in frame_extractor_classes.items()}
    pair_instances = {name: cls() for name, cls in pair_extractor_classes.items()}

    per_frame_original: Dict[str, List[dict]] = {name: [] for name in frame_extractor_classes}
    per_frame_captured: Dict[str, List[dict]] = {name: [] for name in frame_extractor_classes}
    per_frame_pairs: Dict[str, List[dict]] = {name: [] for name in pair_extractor_classes}

    # The captured index a windowed aligner picks can repeat or move
    # backward across this chunk even though orig_idx always advances (see
    # BufferedFrameReader in core.py) -- so the captured stream must be
    # seeked to the *minimum* index this chunk (including its warm-up pair)
    # will ever ask for, not just the first pair's index, and eviction is
    # driven by a suffix-min the same way ``_run_serial`` does it.
    chunk_cap_indices = [cap_idx for _, _, cap_idx in chunk_pairs]
    needed_cap_indices = list(chunk_cap_indices)
    if warmup_pair is not None:
        needed_cap_indices.append(warmup_pair[1])
    min_cap_needed = min(needed_cap_indices)
    cap_suffix_min = _suffix_min(chunk_cap_indices)

    n_processed = 0
    with VideoFrameReader(original_path) as original_reader, \
            VideoFrameReader(captured_path) as captured_reader:
        captured_reader.seek(min_cap_needed)
        captured_buffer = BufferedFrameReader(captured_reader)

        if warmup_pair is not None:
            warm_orig_idx, warm_cap_idx = warmup_pair
            original_reader.seek(warm_orig_idx)
            previous_original = original_reader.read_at(warm_orig_idx)
            previous_captured = captured_buffer.get(warm_cap_idx)
        else:
            original_reader.seek(chunk_pairs[0][1])
            previous_original = None
            previous_captured = None

        for k, (_pair_number, orig_idx, cap_idx) in enumerate(chunk_pairs):
            original_frame = original_reader.read_at(orig_idx)
            captured_frame = captured_buffer.get(cap_idx)
            if original_frame is None or captured_frame is None:
                break

            original_ctx = FrameContext(
                frame=original_frame, previous=previous_original,
                fps=original_reader.fps, frame_count=original_reader.frame_count,
            )
            captured_ctx = FrameContext(
                frame=captured_frame, previous=previous_captured,
                fps=captured_reader.fps, frame_count=captured_reader.frame_count,
            )

            for name, extractor in original_instances.items():
                per_frame_original[name].append(extractor.process_frame(original_ctx))
            for name, extractor in captured_instances.items():
                per_frame_captured[name].append(extractor.process_frame(captured_ctx))
            for name, extractor in pair_instances.items():
                per_frame_pairs[name].append(extractor.process_pair(original_ctx, captured_ctx))

            previous_original, previous_captured = original_frame, captured_frame
            n_processed += 1

            next_min_needed = cap_suffix_min[k + 1] if k + 1 < len(chunk_pairs) else cap_idx + 1
            captured_buffer.evict_before(next_min_needed)

    return {
        "n_processed": n_processed,
        "per_frame_original": per_frame_original,
        "per_frame_captured": per_frame_captured,
        "per_frame_pairs": per_frame_pairs,
        "sequence_state_original": {name: ext.sequence_state() for name, ext in original_instances.items()},
        "sequence_state_captured": {name: ext.sequence_state() for name, ext in captured_instances.items()},
        "sequence_state_pairs": {name: ext.sequence_state() for name, ext in pair_instances.items()},
    }


def _finalize_categories(
    frame_extractor_classes,
    pair_extractor_classes,
    per_frame_original: Dict[str, List[dict]],
    per_frame_captured: Dict[str, List[dict]],
    per_frame_pairs: Dict[str, List[dict]],
    sequence_state_original: Dict[str, list],
    sequence_state_captured: Dict[str, list],
    sequence_state_pairs: Dict[str, list],
) -> Dict[str, Any]:
    """Shared by both the serial and parallel paths: given the fully
    collected (already in chronological order) per-frame results and
    sequence state for every category, finalize each on a fresh instance
    and assemble the ``categories`` dict. A fresh instance is used even in
    the serial path (rather than reusing the instance that ran
    ``process_frame``) so both paths go through the exact same
    ``finalize_from_sequence`` call -- one assembly code path, not two.
    """
    categories: Dict[str, Any] = {}

    for name, cls in frame_extractor_classes.items():
        original_finalize = cls().finalize_from_sequence(sequence_state_original[name])
        captured_finalize = cls().finalize_from_sequence(sequence_state_captured[name])
        original_tree = _build_category_tree(per_frame_original[name], original_finalize)
        captured_tree = _build_category_tree(per_frame_captured[name], captured_finalize)
        categories[name] = comparison.merge_with_comparison(original_tree, captured_tree)

    for name, cls in pair_extractor_classes.items():
        pair_finalize = cls().finalize_from_sequence(sequence_state_pairs[name])
        categories[name] = _build_category_tree(per_frame_pairs[name], pair_finalize)

    return categories


def _assemble_result(
    alignment_result: AlignmentResult,
    frame_stride: int,
    n_pairs_seen: int,
    original_path: str,
    captured_path: str,
    original_meta: dict,
    captured_meta: dict,
    categories: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "schema_version": 1,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "original_path": str(Path(original_path).resolve()),
        "captured_path": str(Path(captured_path).resolve()),
        "temporal_alignment": {
            "strategy": alignment_result.strategy,
            "note": (
                "Alignment runs once, over the whole video, before any "
                "feature extraction or frame-stride subsampling -- these "
                "statistics describe the full original<->captured mapping, "
                "not just the (possibly strided/limited) frames actually "
                "analyzed below. The full per-frame mapping is written to "
                "its own frame-mapping file, not embedded here."
            ),
            "statistics": alignment_result.statistics,
        },
        "frames_analyzed": n_pairs_seen,
        "frame_stride": frame_stride,
        "original_video": original_meta,
        "captured_video": captured_meta,
        "categories": categories,
    }


def _build_category_tree(per_frame_trees: List[dict], video_level: dict) -> dict:
    return {
        "per_frame": aggregation.aggregate_over_frames(per_frame_trees),
        "video_level": video_level,
    }


def _video_metadata(reader: VideoFrameReader) -> dict:
    return {
        "fps": reader.fps,
        "frame_count": reader.frame_count,
        "width": reader.width,
        "height": reader.height,
    }


def to_json_safe(value: Any) -> Any:
    """Recursively convert numpy scalars/arrays (which extractors are free
    to produce -- they shouldn't have to think about JSON) into plain
    Python types accepted by ``json.dump``.
    """
    if isinstance(value, dict):
        return {str(k): to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_json_safe(value.tolist())
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_result(result: Dict[str, Any], output_path: str) -> None:
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2, sort_keys=False)
        f.write("\n")
