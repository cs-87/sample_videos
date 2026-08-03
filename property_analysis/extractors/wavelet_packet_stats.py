"""Category 9: Wavelet packet statistics (property_list.md section 9).

Unlike a plain DWT, a wavelet packet decomposition also splits the detail
(LH/HL/HH) bands recursively, so its node count grows as 4^level. Depth is
fixed at ``maxlevel=3`` (64 nodes for a 2D packet tree): deep enough to be a
meaningfully different, finer-grained decomposition than category 7's DWT,
shallow enough that going further on a full-resolution frame would produce
an unwieldy number of nodes (4^4 = 256, 4^5 = 1024, ...) for diminishing
analytical value.

Node paths at a fixed ``wavelet``/``maxlevel`` are determined purely by the
decomposition structure, not by frame content, so ``wp.get_level(3,
order="natural")`` always yields the same ordered set of path strings for
any input of a given shape -- which is what makes "same keys every frame"
hold by construction. Different videos may have different frame
resolutions, but the pipeline only ever compares frames from within the
same video's stream (see ``core.FrameContext`` / ``pipeline.py``), so
within one video every frame shares a resolution and hence a node-path set.

Why correlation is against the first level-3 node, not the root
------------------------------------------------------------------
The root node's data (``wp.data`` -- the original image) is a different
shape than any level-3 node's coefficient array, so it can't be correlated
against directly via ``stats_utils.pearson_correlation`` (which requires
equal-length flattened inputs). All level-3 nodes, by contrast, share
exactly the same shape as each other. So each node is correlated against a
single fixed reference node -- the first one returned by ``get_level(3,
"natural")`` -- giving a stable, well-defined "correlation to a common
per-frame reference" for every node, including the reference node itself
(self-correlation of 1.0, not special-cased away).
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pywt

from .. import stats_utils
from ..core import FrameContext, FeatureExtractor, register_extractor

WAVELET = "db2"
MODE = "symmetric"
MAX_LEVEL = 3


@register_extractor
class WaveletPacketStatisticsExtractor(FeatureExtractor):
    category = "wavelet_packet"

    def process_frame(self, ctx: FrameContext) -> Dict[str, object]:
        gray = ctx.frame.gray
        wp = pywt.WaveletPacket2D(data=gray, wavelet=WAVELET, mode=MODE, maxlevel=MAX_LEVEL)
        nodes = wp.get_level(MAX_LEVEL, order="natural")

        reference = nodes[0].data
        return {
            "nodes": {node.path: _node_stats(node.data, reference) for node in nodes}
        }


def _node_stats(data: np.ndarray, reference: np.ndarray) -> Dict[str, float]:
    squared = np.square(data).ravel()
    total = squared.sum()
    probabilities = squared / total if total > 0 else np.zeros_like(squared)

    return {
        "energy": float(np.mean(np.square(data))),
        "entropy": stats_utils.histogram_entropy(probabilities),
        "variance": float(data.var()),
        "correlation": stats_utils.pearson_correlation(data, reference),
    }
