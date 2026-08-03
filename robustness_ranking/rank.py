#!/usr/bin/env python3
"""Rank every measured image/video property by how robustly it survives
camera capture, across a folder of property_analysis ``analyze.py``
result JSON files (one per original/captured video pair).

An independent project from property_analysis: it depends only on the
JSON *schema* that project produces, not on its code. See
build_out/rank.md for the full spec and RANK_DESIGN.md for the design
rationale (in particular, why the robustness score is percentile-rank
based rather than a fixed-threshold formula).

Usage:
    python3 rank.py --input-dir /path/to/analyze_json_outputs --output-dir ./report
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from ranking.aggregation import build_feature_stats
from ranking.atlas import build_atlas
from ranking.feature_model import discover_features
from ranking.loader import load_video_results
from ranking.report import build_ranking, build_watermark_recommendation
from ranking.scoring import compute_scores
from ranking.visualize import generate_all


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", required=True, help="folder of analyze.py result JSON files")
    ap.add_argument("--output-dir", required=True, help="folder to write the report + plots to")
    ap.add_argument("--no-plots", action="store_true", help="skip generating PNG visualizations")
    args = ap.parse_args()

    start = time.monotonic()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading result JSON files from {args.input_dir} ...", file=sys.stderr)
    try:
        video_results = load_video_results(args.input_dir)
    except (NotADirectoryError, ValueError) as exc:
        sys.exit(str(exc))
    print(f"  {len(video_results)} video(s): {', '.join(sorted(video_results))}", file=sys.stderr)

    print("Discovering features ...", file=sys.stderr)
    features, atlas_raw = discover_features(video_results)
    print(f"  {len(features)} distinct feature(s) found", file=sys.stderr)

    print("Aggregating cross-video statistics ...", file=sys.stderr)
    stats_by_key = {key: build_feature_stats(record) for key, record in features.items()}

    print("Scoring ...", file=sys.stderr)
    scores_by_key = compute_scores(stats_by_key)

    print("Building ranking + report ...", file=sys.stderr)
    ranking = build_ranking(stats_by_key, scores_by_key)
    atlas = build_atlas(atlas_raw)
    recommendation = build_watermark_recommendation(ranking, atlas)

    report: Dict[str, Any] = {
        "schema_version": 1,
        "n_videos": len(video_results),
        "video_ids": sorted(video_results),
        "n_features": len(features),
        "overall_ranking": ranking["overall_ranking"],
        "ranking_by_category": ranking["ranking_by_category"],
        "category_summary": ranking["category_summary"],
        "most_stable_features": ranking["most_stable_features"],
        "least_stable_features": ranking["least_stable_features"],
        "robustness_atlas": {
            map_kind: {
                "n_videos": entry.n_videos,
                "mean_difference": float(entry.difference_map.mean()),
                "difference_map": entry.difference_map.tolist(),
                "best_cell": list(entry.best_cell),
                "worst_cell": list(entry.worst_cell),
            }
            for map_kind, entry in atlas.items()
        },
        "watermark_recommendation": recommendation,
    }

    report_path = output_dir / "robustness_report.json"
    with open(report_path, "w") as f:
        json.dump(_json_safe(report), f, indent=2)
        f.write("\n")
    print(f"Wrote {report_path}", file=sys.stderr)

    if not args.no_plots:
        print("Generating visualizations ...", file=sys.stderr)
        plot_paths = generate_all(ranking, atlas, str(output_dir / "plots"))
        for name, path in plot_paths.items():
            print(f"  {name}: {path}", file=sys.stderr)

    elapsed = time.monotonic() - start
    print(f"\nDone in {elapsed:.1f}s.", file=sys.stderr)
    print(f"\n{recommendation['narrative']}\n", file=sys.stderr)


if __name__ == "__main__":
    main()
