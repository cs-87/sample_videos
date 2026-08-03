"""Core abstractions: frames, the extractor plugin interface, the registry,
and the alignment hook.

This module intentionally knows nothing about *which* statistics are being
computed (see ``extractors/``), how per-frame results get aggregated into a
per-video summary (see ``aggregation.py``), how original-vs-captured
similarity is computed (see ``comparison.py``), or how frames get matched up
across the two videos in the first place (see ``alignment.py``). Its only
job is the plumbing that every extractor and every aligner plugs into.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Type

import cv2
import numpy as np


@dataclass(frozen=True)
class Frame:
    """One decoded video frame, in the two forms nearly every extractor
    needs: the original color frame and its grayscale/luma view.

    ``gray`` is float64 in [0, 255] (not uint8) so downstream math -- FFT,
    gradients, DCT, wavelet transforms -- never has to think about integer
    overflow or re-casting.
    """
    index: int
    color_bgr: np.ndarray
    gray: np.ndarray

    @classmethod
    def from_bgr(cls, index: int, color_bgr: np.ndarray) -> "Frame":
        gray = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
        return cls(index=index, color_bgr=color_bgr, gray=gray)


@dataclass(frozen=True)
class FrameContext:
    """Everything a single-video extractor gets for one frame: the current
    frame, the previous one (``None`` on the first frame -- needed by the
    temporal category), and video-level metadata that doesn't change frame
    to frame.
    """
    frame: Frame
    previous: Optional[Frame]
    fps: float
    frame_count: int


class FeatureExtractor(ABC):
    """Base class for every category that analyzes one video at a time
    (original and captured are each run through their own instance, so
    stateful extractors -- e.g. temporal -- never leak state between the
    two sides).

    Plugging in a new extractor is exactly: subclass this, implement
    ``category``/``process_frame``, register it, and add the module to
    ``extractors/__init__.py``. Nothing else in the pipeline changes.
    """

    #: JSON key this extractor's output is grouped under. Must be unique.
    category: str = ""

    def process_frame(self, ctx: FrameContext) -> Dict[str, object]:
        """Return this frame's contribution to the category's stats. Called
        once per frame, per video. May return ``{}`` if this extractor only
        has something to say once the whole sequence is seen (temporal).
        """
        return {}

    def finalize(self) -> Dict[str, object]:
        """Called once after every frame has been passed to
        ``process_frame``. For whole-sequence statistics that can't be
        computed frame-by-frame (temporal FFT, motion consistency, ...).
        Default: nothing extra to add.
        """
        return {}

    def sequence_state(self) -> List[object]:
        """Whatever ordered, per-frame data this extractor's ``finalize()``
        needs from the *entire* video (e.g. a running per-frame brightness
        signal), exposed so a parallel pipeline -- which splits the video
        across worker processes, each seeing only a contiguous chunk of
        frames -- can concatenate every worker's partial state, in
        chronological order, before finalizing once. Default: nothing
        (this extractor's ``finalize()`` doesn't depend on frame order or
        history at all, which is true for every category except
        ``temporal``).
        """
        return []

    def finalize_from_sequence(self, sequence: List[object]) -> Dict[str, object]:
        """Compute ``finalize()``'s output from an explicit, already-merged
        sequence -- the concatenation, across every worker/chunk, of each
        worker's own ``sequence_state()``, in chronological order -- instead
        of this instance's own internal state.

        The serial pipeline never calls this: it just calls ``finalize()``
        on the one instance that saw every frame. The parallel pipeline
        always calls this instead of ``finalize()``, on a fresh instance,
        since no single worker instance sees the whole video. Default:
        ignore ``sequence`` and fall back to ``finalize()`` -- correct for
        every extractor that doesn't override ``sequence_state()``, since
        there's nothing to merge.
        """
        return self.finalize()


class PairFeatureExtractor(ABC):
    """Base class for categories that are *inherently* a joint comparison
    (robustness maps): unlike every other category, there is no meaningful
    "run this on one video" result, so it gets its own base class and its
    own hook in the pipeline rather than being forced through the generic
    original/captured/comparison wrapping in ``comparison.py``.
    """

    category: str = ""

    def process_pair(self, original_ctx: FrameContext, captured_ctx: FrameContext) -> Dict[str, object]:
        return {}

    def finalize(self) -> Dict[str, object]:
        return {}

    def sequence_state(self) -> List[object]:
        """See ``FeatureExtractor.sequence_state`` -- same contract, for
        the one category (robustness maps) built on this base class
        instead. No current pair extractor needs whole-sequence state, but
        the hook exists so one could without a pipeline change."""
        return []

    def finalize_from_sequence(self, sequence: List[object]) -> Dict[str, object]:
        """See ``FeatureExtractor.finalize_from_sequence``."""
        return self.finalize()


_FRAME_EXTRACTOR_REGISTRY: Dict[str, Type[FeatureExtractor]] = {}
_PAIR_EXTRACTOR_REGISTRY: Dict[str, Type[PairFeatureExtractor]] = {}


def register_extractor(cls: Type[FeatureExtractor]) -> Type[FeatureExtractor]:
    """Class decorator: makes a ``FeatureExtractor`` subclass discoverable
    by the pipeline. Importing ``extractors`` (which imports every submodule)
    is what actually populates the registry.
    """
    if not cls.category:
        raise ValueError(f"{cls.__name__} must set a non-empty 'category'")
    if cls.category in _FRAME_EXTRACTOR_REGISTRY:
        raise ValueError(f"duplicate extractor category '{cls.category}'")
    _FRAME_EXTRACTOR_REGISTRY[cls.category] = cls
    return cls


def register_pair_extractor(cls: Type[PairFeatureExtractor]) -> Type[PairFeatureExtractor]:
    if not cls.category:
        raise ValueError(f"{cls.__name__} must set a non-empty 'category'")
    if cls.category in _PAIR_EXTRACTOR_REGISTRY:
        raise ValueError(f"duplicate pair-extractor category '{cls.category}'")
    _PAIR_EXTRACTOR_REGISTRY[cls.category] = cls
    return cls


def registered_frame_extractors() -> Dict[str, Type[FeatureExtractor]]:
    return dict(_FRAME_EXTRACTOR_REGISTRY)


def registered_pair_extractors() -> Dict[str, Type[PairFeatureExtractor]]:
    return dict(_PAIR_EXTRACTOR_REGISTRY)


@dataclass(frozen=True)
class AlignmentRecord:
    """One original frame's outcome from the alignment preprocessing stage:
    which captured frame it was matched to, by how much, and whatever
    similarity scores decided that (empty for an aligner, like
    ``IdentityAligner``, that doesn't compute any).
    """
    original_index: int
    captured_index: int
    offset: int
    scores: Dict[str, float]

    def to_dict(self) -> Dict[str, object]:
        """Matches the frame-mapping file's documented schema exactly:
        flat ``original``/``captured``/``offset`` plus whatever named
        scores this record carries (e.g. ``ssim``, ``ncc``, ``score``).
        """
        return {
            "original": self.original_index,
            "captured": self.captured_index,
            "offset": self.offset,
            **self.scores,
        }


@dataclass(frozen=True)
class AlignmentResult:
    """Everything the alignment preprocessing stage hands to the rest of
    the pipeline. ``pairs`` is the only thing feature extraction ever
    touches -- a plain ordered list of (original_index, captured_index) --
    so extraction has no idea whether it came from assuming index equality
    or a full similarity-search aligner. ``frame_mapping`` and
    ``statistics`` exist purely for reporting.
    """
    strategy: str
    pairs: List[Tuple[int, int]]
    frame_mapping: List[AlignmentRecord]
    statistics: Dict[str, object]


class FrameAligner(ABC):
    """Computes the full mapping between original and captured frame
    indices, once, before any feature extraction runs -- the "Temporal
    Frame Matcher" preprocessing stage.

    Concrete aligners live in ``alignment.py`` (``IdentityAligner``, which
    assumes index equality, and ``TemporalFrameMatcher``, which searches a
    configurable window for the best-similarity match per original frame).
    Everything downstream only ever sees ``AlignmentResult.pairs`` -- it has
    no idea which aligner produced them, which is the point: a new aligner
    (feature matching, perceptual hashing, learned embeddings, ...) is a new
    subclass here, not a change to the pipeline or any extractor.
    """

    @abstractmethod
    def align(self, original_path: str, captured_path: str) -> AlignmentResult:
        """Compute the full original<->captured frame mapping. Opens and
        streams both videos itself (however it needs to -- e.g. a
        similarity search needs decoded pixels, index equality doesn't);
        the extraction pipeline never reads a frame for this purpose.
        """
        raise NotImplementedError


class VideoFrameReader:
    """Thin streaming wrapper around ``cv2.VideoCapture``: never loads more
    than one frame into memory at a time, and knows how to skip forward to
    an arbitrary frame index (used by aligners that need an offset).
    """

    def __init__(self, path: str):
        self.path = path
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {path}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS)) or 30.0
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._next_index = 0

    def seek(self, index: int) -> None:
        """Jump directly to frame ``index`` instead of grabbing every
        intermediate frame -- used by a parallel worker that starts
        partway through the video, so it doesn't have to grab-loop through
        every preceding frame just to reach its assigned chunk. Uses
        OpenCV's own frame-index seeking, which is not guaranteed
        byte-exact for every container/codec (unlike the forward-only,
        grab-based ``read_at`` used for in-order reads) but is accurate
        enough to seed a chunk's starting position.
        """
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, float(index))
        self._next_index = index

    @property
    def next_index(self) -> int:
        """The index that will be decoded on the next ``read_at`` call
        with no intermediate grabbing -- i.e. how far into the stream this
        reader has progressed. Used by ``BufferedFrameReader`` to know how
        far it needs to decode forward to reach a requested index.
        """
        return self._next_index

    def read_at(self, index: int) -> Optional[Frame]:
        """Read the frame at ``index``, seeking forward if needed. Indices
        must be requested in non-decreasing order -- true for
        ``IdentityAligner``'s output by construction, but *not* guaranteed
        for a windowed similarity search's output (see
        ``alignment.TemporalFrameMatcher``: the matched captured index can
        repeat or move slightly backward even though the driving original
        index always advances). Callers that need to serve a possibly
        non-monotonic index sequence should wrap this reader in a
        ``BufferedFrameReader`` instead of calling ``read_at`` directly.
        """
        if index < self._next_index:
            raise ValueError("VideoFrameReader only supports forward reads")
        while self._next_index < index:
            self.cap.grab()
            self._next_index += 1
        ok, bgr = self.cap.read()
        self._next_index += 1
        if not ok:
            return None
        return Frame.from_bgr(index, bgr)

    def release(self) -> None:
        self.cap.release()

    def __enter__(self) -> "VideoFrameReader":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


class BufferedFrameReader:
    """Serves frames by index from a ``VideoFrameReader`` even when
    requested indices aren't strictly increasing, as long as they stay
    within a bounded lookback of what's already been decoded.

    This is what makes a possibly non-monotonic original<->captured
    mapping safe to read: ``TemporalFrameMatcher``'s windowed search can
    legitimately match original frame *i+1* to an *earlier* (or the same)
    captured index than original frame *i* was matched to, even though the
    stream of original indices itself always advances. The underlying
    ``VideoFrameReader`` only ever decodes forward (same as it would
    without this wrapper); this class just remembers what it's already
    decoded so a caller can ask for any of those indices again, in any
    order, and evicts entries only once a caller says (via
    ``evict_before``) that nothing upcoming still needs them.
    """

    def __init__(self, reader: VideoFrameReader):
        self._reader = reader
        self._cache: Dict[int, Frame] = {}

    def get(self, index: int) -> Optional[Frame]:
        if index in self._cache:
            return self._cache[index]
        if index < self._reader.next_index:
            raise ValueError(
                f"frame {index} was already decoded and evicted -- the caller "
                f"evicted more aggressively than this index sequence's actual "
                f"non-monotonicity allows"
            )
        while self._reader.next_index <= index:
            frame = self._reader.read_at(self._reader.next_index)
            if frame is None:
                return None
            self._cache[frame.index] = frame
        return self._cache.get(index)

    def evict_before(self, min_index_still_needed: int) -> None:
        """Drop any cached frame whose index is no longer requestable --
        the caller asserts (usually via a precomputed suffix-min over the
        remaining requested indices) that nothing from here on needs it.
        """
        for stale_index in [idx for idx in self._cache if idx < min_index_still_needed]:
            del self._cache[stale_index]
