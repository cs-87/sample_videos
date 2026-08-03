#!/usr/bin/env python3
"""Extract a large battery of image/video-property statistics from an
original synthetic video and its camera-captured counterpart, and write the
result (grouped by category, original vs. captured vs. comparison) as one
human-readable JSON file.

This is purely an analysis framework -- it does not rank, score, or judge
anything; it extracts. See build_out/property_list.md for the full spec and
property_analysis/ANALYSIS_DESIGN.md for the design rationale.

Usage:
    python3 analyze.py \\
        --original original.mp4 \\
        --captured captured.mp4 \\
        --output result.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from property_analysis.alignment import DEFAULT_METRIC_WEIGHTS, DEFAULT_WINDOW, IdentityAligner, TemporalFrameMatcher
from property_analysis.pipeline import AnalysisPipeline, write_result


def _build_aligner(args: argparse.Namespace):
    if args.alignment == "identity":
        return IdentityAligner()
    weights = dict(DEFAULT_METRIC_WEIGHTS)
    if args.alignment_weights:
        weights = {}
        for item in args.alignment_weights.split(","):
            name, _, value = item.partition("=")
            weights[name.strip()] = float(value)
    return TemporalFrameMatcher(window=args.alignment_window, weights=weights)


def _default_frame_mapping_path(output_path: str) -> str:
    out = Path(output_path)
    return str(out.with_suffix(f".frame_mapping{out.suffix or '.json'}"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--original", required=True, help="path to the original synthetic video")
    ap.add_argument("--captured", required=True, help="path to the camera-captured video")
    ap.add_argument("--output", required=True, help="path to write the result JSON to")
    ap.add_argument(
        "--frame-stride", type=int, default=1,
        help="analyze every Nth aligned frame pair instead of every one (default: 1, every frame)",
    )
    ap.add_argument(
        "--max-frames", type=int, default=None,
        help="stop after analyzing this many aligned frame pairs (default: no limit)",
    )
    ap.add_argument(
        "--workers", type=int, default=1,
        help=(
            "number of worker processes to split the video across (default: 1, "
            f"serial). Frame-level extraction parallelizes cleanly; try "
            f"{os.cpu_count() or 4} (this machine's CPU count) for a large speedup "
            "on multi-core machines. See ANALYSIS_DESIGN.md for what this does and "
            "does not parallelize."
        ),
    )
    ap.add_argument(
        "--alignment", choices=["temporal", "identity"], default="temporal",
        help=(
            "'temporal' (default): Temporal Frame Matcher -- for every original "
            "frame, searches a window of nearby captured frames (see "
            "--alignment-window) and picks the best SSIM+NCC match, in case the "
            "captured video is shifted by a few frames. 'identity': assume frame "
            "i <-> frame i with no search (fast, only correct if already aligned)."
        ),
    )
    ap.add_argument(
        "--alignment-window", type=int, default=DEFAULT_WINDOW,
        help=f"search +/- this many captured frames around each original frame (default: {DEFAULT_WINDOW})",
    )
    ap.add_argument(
        "--alignment-weights", default=None,
        help=(
            "comma-separated metric=weight pairs for the alignment score, e.g. "
            "'ssim=0.7,ncc=0.3' (default: 'ssim=0.5,ncc=0.5'). Only used with "
            "--alignment temporal."
        ),
    )
    ap.add_argument(
        "--frame-mapping-output", default=None,
        help=(
            "path to write the frame-mapping file to (default: derived from "
            "--output, e.g. result.json -> result.frame_mapping.json)"
        ),
    )
    args = ap.parse_args()

    pipeline = AnalysisPipeline(
        aligner=_build_aligner(args),
        frame_stride=args.frame_stride, max_frames=args.max_frames, workers=args.workers,
    )

    start = time.monotonic()
    print(f"Analyzing:\n  original: {args.original}\n  captured: {args.captured}", file=sys.stderr)
    try:
        result, frame_mapping = pipeline.run(args.original, args.captured)
    except FileNotFoundError as exc:
        sys.exit(str(exc))

    write_result(result, args.output)

    frame_mapping_path = args.frame_mapping_output or _default_frame_mapping_path(args.output)
    with open(frame_mapping_path, "w") as f:
        json.dump({"frame_mapping": frame_mapping}, f, indent=2)
        f.write("\n")

    elapsed = time.monotonic() - start
    alignment_stats = result["temporal_alignment"]["statistics"]
    print(
        f"Wrote {args.output} "
        f"({result['frames_analyzed']} frame pairs, {len(result['categories'])} categories, "
        f"{elapsed:.1f}s)",
        file=sys.stderr,
    )
    print(f"Wrote {frame_mapping_path} ({alignment_stats['frames_matched']} frames)", file=sys.stderr)
    print(
        f"Alignment ({result['temporal_alignment']['strategy']}): "
        f"{alignment_stats['percent_offset_0']:.1f}% offset 0, "
        f"mean offset {alignment_stats['average_offset']:.2f}, "
        f"max |offset| {alignment_stats['max_absolute_offset']:.0f}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
