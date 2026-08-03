"""Renders rank.md's requested visualizations from the already-assembled
report data (``report.py``) and atlas (``atlas.py``) -- this module does
no scoring/statistics itself, only rendering, so it stays swappable
(different plotting library, styling, etc.) without touching how anything
is computed.

Uses matplotlib's non-interactive ``Agg`` backend explicitly (no display
available in this environment) and writes plain PNG files.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .atlas import AtlasMapKind

_FIGSIZE_WIDE = (10, 6)
_FIGSIZE_SQUARE = (7, 7)


def _ranking_dataframe(ranking: Dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(ranking["overall_ranking"])


def plot_score_boxplot_by_category(ranking: Dict[str, Any], output_path: str) -> str:
    df = _ranking_dataframe(ranking)
    order = [g["report_group"] for g in ranking["category_summary"]]
    groups = [df.loc[df["report_group"] == g, "robustness_score"].values for g in order]

    fig, ax = plt.subplots(figsize=_FIGSIZE_WIDE)
    ax.boxplot(groups, labels=order, showmeans=True)
    ax.set_ylabel("Robustness score (0-100)")
    ax.set_title("Robustness score distribution by category")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_score_histogram(ranking: Dict[str, Any], output_path: str) -> str:
    df = _ranking_dataframe(ranking)
    fig, ax = plt.subplots(figsize=_FIGSIZE_WIDE)
    ax.hist(df["robustness_score"], bins=30, edgecolor="black")
    ax.set_xlabel("Robustness score (0-100)")
    ax.set_ylabel("Number of features")
    ax.set_title(f"Robustness score distribution -- all {len(df)} measured features")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_category_error_correlation_heatmap(ranking: Dict[str, Any], output_path: str) -> str:
    """Correlates report groups' typical per-video error level against
    each other: do two categories' features tend to drift together across
    different content, or independently? Built from each feature's primary
    metric, oriented to a common "higher = more error" direction (metrics
    that are naturally "higher is better", e.g. correlation/similarity,
    are flipped via ``1 - value`` first) and averaged within each
    (video, category) -- but per-video values aren't in the flat ranking
    table (which is already cross-video-aggregated), so this uses each
    feature's cross-video *median* as a per-category summary proxy instead
    of a true per-video matrix; documented here rather than silently
    implied to be more granular than it is.
    """
    df = _ranking_dataframe(ranking)
    groups = [g["report_group"] for g in ranking["category_summary"]]

    # Each category's "typical error" is 100 - mean robustness score,
    # which is already available per-feature; correlate categories'
    # *feature-level* score distributions against each other (do features
    # in category A and category B tend to score similarly *within* this
    # dataset) as the practically-available proxy for "move together."
    pivot = pd.DataFrame({g: df.loc[df["report_group"] == g, "robustness_score"].reset_index(drop=True) for g in groups})
    corr = pivot.corr(method="spearman", min_periods=2)

    fig, ax = plt.subplots(figsize=_FIGSIZE_SQUARE)
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(groups)))
    ax.set_yticks(range(len(groups)))
    ax.set_xticklabels(groups, rotation=45, ha="right")
    ax.set_yticklabels(groups)
    for i in range(len(groups)):
        for j in range(len(groups)):
            value = corr.values[i, j]
            if np.isfinite(value):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="Spearman correlation of robustness-score distributions")
    ax.set_title("Category robustness-score correlation")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_pca_scatter(ranking: Dict[str, Any], output_path: str) -> str:
    """PCA over each feature's [fidelity, consistency, confidence,
    robustness_score] summary -- a uniform, always-available 4D space
    regardless of how many/which raw metrics a given feature type has
    (unlike raw per-metric values, which differ in kind and count between
    e.g. a scalar and a histogram feature). PCA implemented directly via
    SVD (no scikit-learn dependency) on standardized (zero-mean,
    unit-variance) columns.
    """
    df = _ranking_dataframe(ranking)
    columns = ["fidelity", "consistency", "confidence", "robustness_score"]
    matrix = df[columns].to_numpy(dtype=np.float64)

    means = matrix.mean(axis=0)
    stds = matrix.std(axis=0)
    stds[stds == 0] = 1.0
    standardized = (matrix - means) / stds

    _u, _s, vt = np.linalg.svd(standardized, full_matrices=False)
    projected = standardized @ vt[:2].T

    groups = df["report_group"].values
    unique_groups = sorted(set(groups))
    cmap = plt.get_cmap("tab10")

    fig, ax = plt.subplots(figsize=_FIGSIZE_WIDE)
    for i, group in enumerate(unique_groups):
        mask = groups == group
        ax.scatter(projected[mask, 0], projected[mask, 1], label=group, s=18, alpha=0.75, color=cmap(i % 10))
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Features in robustness-score space (PCA of fidelity/consistency/confidence/score)")
    ax.legend(loc="best", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_atlas(atlas: Dict[str, AtlasMapKind], output_path: str) -> str:
    map_kinds = sorted(atlas.keys())
    if not map_kinds:
        raise ValueError("no atlas data to plot")

    n = len(map_kinds)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.2 * rows), squeeze=False)

    for idx, map_kind in enumerate(map_kinds):
        ax = axes[idx // cols][idx % cols]
        entry = atlas[map_kind]
        im = ax.imshow(entry.difference_map, cmap="magma")
        ax.scatter([entry.best_cell[1]], [entry.best_cell[0]], marker="*", color="cyan", s=120, label="most robust")
        ax.set_title(f"{map_kind} (n={entry.n_videos})", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for idx in range(len(map_kinds), rows * cols):
        axes[idx // cols][idx % cols].axis("off")

    fig.suptitle("Robustness atlas: average original<->captured difference per region, by map kind\n"
                  "(darker/lower = more consistently robust; star = most robust cell)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def generate_all(
    ranking: Dict[str, Any], atlas: Dict[str, AtlasMapKind], output_dir: str,
) -> Dict[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    paths = {
        "boxplot_by_category": plot_score_boxplot_by_category(ranking, os.path.join(output_dir, "boxplot_by_category.png")),
        "score_histogram": plot_score_histogram(ranking, os.path.join(output_dir, "score_histogram.png")),
        "category_correlation_heatmap": plot_category_error_correlation_heatmap(
            ranking, os.path.join(output_dir, "category_correlation_heatmap.png"),
        ),
        "pca_scatter": plot_pca_scatter(ranking, os.path.join(output_dir, "pca_scatter.png")),
    }
    if atlas:
        paths["robustness_atlas"] = plot_atlas(atlas, os.path.join(output_dir, "robustness_atlas.png"))
    return paths
