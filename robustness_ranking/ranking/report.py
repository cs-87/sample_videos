"""Assembles the final report: overall ranking, ranking by category
(report group), and the watermark-placement recommendation rank.md asks
the report to answer -- grounded in the same scores and atlas data shown
elsewhere in the report, not a separate hand-wavy conclusion.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .aggregation import FeatureStats, MetricSummary
from .atlas import AtlasMapKind, describe_region
from .categories import REPORT_GROUPS
from .scoring import FeatureScore

#: Report groups considered actual embeddable transform domains for the
#: watermark recommendation -- Pixel/Texture/Blur/Noise/Temporal describe
#: image *quality*, not a domain you transform into and embed coefficients
#: in, the way DCT/Wavelet/FFT/Transforms are.
_TRANSFORM_DOMAIN_GROUPS = ("DCT", "Wavelet", "FFT", "Transforms")

#: Preferred metric to display as each feature's headline number, in
#: order of preference -- the first one present on that feature is used.
_PRIMARY_METRIC_PREFERENCE = (
    "direct_value", "relative_difference", "normalized_rmse",
    "histogram_jensen_shannon_distance", "spearman_correlation", "pearson_correlation", "cosine_similarity",
)


def _pick_primary_metric(stats: FeatureStats) -> Tuple[Optional[str], Optional[MetricSummary]]:
    for name in _PRIMARY_METRIC_PREFERENCE:
        if name in stats.metric_summaries:
            return name, stats.metric_summaries[name]
    if stats.metric_summaries:
        name = next(iter(stats.metric_summaries))
        return name, stats.metric_summaries[name]
    return None, None


def _feature_row(stats: FeatureStats, score: FeatureScore) -> Dict[str, Any]:
    primary_name, primary_summary = _pick_primary_metric(stats)
    primary_cv = None
    if primary_summary is not None:
        primary_cv = primary_summary.robust_cv if primary_summary.robust_cv is not None else primary_summary.cv
    return {
        "key": stats.record.key,
        "category": stats.record.category,
        "path": stats.record.path,
        "report_group": stats.record.report_group,
        "feature_type": stats.record.feature_type.value,
        "kind": stats.record.kind.value,
        "robustness_score": round(score.robustness_score, 3),
        "fidelity": round(score.fidelity, 3),
        "consistency": round(score.consistency, 3),
        "confidence": round(score.confidence, 3),
        "n_videos": score.n_videos,
        "n_signals": score.n_signals,
        "primary_metric": primary_name,
        "primary_metric_median": None if primary_summary is None else round(primary_summary.median, 6),
        "primary_metric_cv": None if primary_cv is None else round(primary_cv, 6),
        "primary_metric_std": None if primary_summary is None else round(primary_summary.std, 6),
        "primary_metric_ci": None if primary_summary is None else [
            round(primary_summary.ci_low, 6), round(primary_summary.ci_high, 6),
        ],
    }


def build_ranking(
    stats_by_key: Dict[str, FeatureStats], scores_by_key: Dict[str, FeatureScore],
) -> Dict[str, Any]:
    rows = [_feature_row(stats_by_key[key], score) for key, score in scores_by_key.items()]
    rows.sort(key=lambda r: r["robustness_score"], reverse=True)
    for i, row in enumerate(rows, start=1):
        row["overall_rank"] = i

    by_group: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        by_group[row["report_group"]].append(row)
    for group_rows in by_group.values():
        group_rows.sort(key=lambda r: r["robustness_score"], reverse=True)
        for i, row in enumerate(group_rows, start=1):
            row["rank_in_group"] = i

    group_summaries = []
    for group in REPORT_GROUPS:
        items = by_group.get(group, [])
        if not items:
            continue
        scores_arr = np.array([r["robustness_score"] for r in items])
        group_summaries.append({
            "report_group": group,
            "n_features": len(items),
            "mean_robustness_score": round(float(scores_arr.mean()), 3),
            "median_robustness_score": round(float(np.median(scores_arr)), 3),
            "std_robustness_score": round(float(scores_arr.std()), 3),
            "most_robust_feature": items[0]["key"],
            "least_robust_feature": items[-1]["key"],
        })
    group_summaries.sort(key=lambda g: g["mean_robustness_score"], reverse=True)

    n = len(rows)
    most_stable = rows[: min(20, n)]
    least_stable = list(reversed(rows[max(0, n - 20):]))

    return {
        "overall_ranking": rows,
        "ranking_by_category": {g["report_group"]: by_group[g["report_group"]] for g in group_summaries},
        "category_summary": group_summaries,
        "most_stable_features": most_stable,
        "least_stable_features": least_stable,
    }


def build_watermark_recommendation(
    ranking: Dict[str, Any], atlas: Dict[str, AtlasMapKind],
) -> Dict[str, Any]:
    """Answers rank.md's required question directly: where, and in which
    transform domain, would a watermark most likely survive capture --
    with the specific scores/maps behind each claim attached, not asserted
    on its own.
    """
    group_summaries = {g["report_group"]: g for g in ranking["category_summary"]}
    domain_candidates = [group_summaries[g] for g in _TRANSFORM_DOMAIN_GROUPS if g in group_summaries]
    domain_candidates.sort(key=lambda g: g["mean_robustness_score"], reverse=True)

    best_domain = domain_candidates[0] if domain_candidates else None
    best_domain_top_feature = None
    if best_domain is not None:
        group_rows = ranking["ranking_by_category"].get(best_domain["report_group"], [])
        best_domain_top_feature = group_rows[0] if group_rows else None

    atlas_ranking = []
    for map_kind, atlas_entry in atlas.items():
        atlas_ranking.append({
            "map_kind": map_kind,
            "mean_difference": float(atlas_entry.difference_map.mean()),
            "best_region": describe_region(atlas_entry.best_cell, atlas_entry.difference_map.shape),
            "best_cell_difference": float(atlas_entry.difference_map[atlas_entry.best_cell]),
            "worst_region": describe_region(atlas_entry.worst_cell, atlas_entry.difference_map.shape),
            "worst_cell_difference": float(atlas_entry.difference_map[atlas_entry.worst_cell]),
            "n_videos": atlas_entry.n_videos,
        })
    atlas_ranking.sort(key=lambda a: a["mean_difference"])
    best_atlas_entry = atlas_ranking[0] if atlas_ranking else None

    narrative_parts = []
    if best_domain is not None and best_domain_top_feature is not None:
        narrative_parts.append(
            f"Embed in the {best_domain['report_group']} domain: it has the highest mean robustness "
            f"score among transform-domain categories ({best_domain['mean_robustness_score']:.1f}/100 "
            f"across {best_domain['n_features']} measured features), and specifically "
            f"'{best_domain_top_feature['path']}' scored highest within it "
            f"({best_domain_top_feature['robustness_score']:.1f}/100, "
            f"{best_domain_top_feature['primary_metric']} median "
            f"{best_domain_top_feature['primary_metric_median']}, "
            f"consistency {best_domain_top_feature['consistency']:.1f}/100 across "
            f"{best_domain_top_feature['n_videos']} videos)."
        )
    if best_atlas_entry is not None:
        narrative_parts.append(
            f"Spatially, the {best_atlas_entry['map_kind']} robustness map's "
            f"{best_atlas_entry['best_region']} region survived capture most consistently "
            f"(lowest averaged difference, {best_atlas_entry['best_cell_difference']:.4g}, "
            f"vs. {best_atlas_entry['worst_region']} at {best_atlas_entry['worst_cell_difference']:.4g}, "
            f"averaged across {best_atlas_entry['n_videos']} videos) -- prefer embedding there over "
            f"the frame edges/corners if the chosen domain allows spatial control."
        )
    if not narrative_parts:
        narrative_parts.append(
            "Not enough transform-domain features or robustness-map data were present in this "
            "input set to produce a grounded recommendation -- see category_summary and atlas_ranking."
        )

    return {
        "narrative": " ".join(narrative_parts),
        "domain_ranking": domain_candidates,
        "best_domain_top_feature": best_domain_top_feature,
        "atlas_ranking": atlas_ranking,
    }
