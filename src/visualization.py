"""All figures and tables for the MoM paper.

Figures
-------
1. Incremental oracle curve (models added greedily)
2. Complementarity heatmap (models × models)
3. Venn diagram of top 3–4 models' success sets
4. UMAP of task embeddings coloured by cluster
5. Per-cluster model accuracy heatmap
6. Routing performance bar chart (MoM vs all baselines)
7. Performance vs k (sensitivity curve)
8. Code-specific vs generic embedding routing comparison
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")  # non-interactive backend

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils import FIGURES_DIR, clean_model_name, load_config

logger = logging.getLogger(__name__)

# ── Defaults ──────────────────────────────────────────────────────────────
_DEFAULT_DPI = 300
_DEFAULT_FMT = "pdf"


def _is_interactive() -> bool:
    """Detect if running inside a Jupyter/Colab notebook."""
    try:
        from IPython import get_ipython
        shell = get_ipython().__class__.__name__
        return shell in ("ZMQInteractiveShell", "Shell")  # Jupyter / Colab
    except (ImportError, AttributeError):
        return False


def _savefig(fig: plt.Figure, name: str, cfg: dict | None = None) -> Path:
    """Save figure to the paper/figures/ directory."""
    c = cfg or load_config()
    vis = c.get("visualization", {})
    dpi = vis.get("dpi", _DEFAULT_DPI)
    fmt = vis.get("format", _DEFAULT_FMT)
    out_dir = FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.{fmt}"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    if not _is_interactive():
        plt.close(fig)
    logger.info("Saved figure → %s", path)
    return path


# ═══════════════════════════════════════════════════════════════════════════
# Fig 1 — Incremental oracle curve
# ═══════════════════════════════════════════════════════════════════════════
def fig_incremental_oracle(
    models: list[str],
    accuracies: list[float],
    gains: list[float],
    aliases: dict[str, str] | None = None,
    cfg: dict | None = None,
) -> Path:
    """Bar + cumulative line showing greedy oracle build-up."""
    labels = [clean_model_name(m, aliases) for m in models]
    x = np.arange(len(labels))

    fig, ax1 = plt.subplots(figsize=(10, 5))

    # Bars: marginal gain
    bars = ax1.bar(x, [g * 100 for g in gains], color="steelblue", alpha=0.7, label="Marginal gain")
    ax1.set_ylabel("Marginal gain (pp)", color="steelblue")
    ax1.tick_params(axis="y", labelcolor="steelblue")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)

    # Line: cumulative oracle
    ax2 = ax1.twinx()
    ax2.plot(x, [a * 100 for a in accuracies], "o-", color="darkred", linewidth=2, label="Cumulative oracle")
    ax2.set_ylabel("Cumulative accuracy (%)", color="darkred")
    ax2.tick_params(axis="y", labelcolor="darkred")

    ax1.set_xlabel("Model added (greedy order)")
    ax1.set_title("Incremental Oracle: Greedy Model Addition")
    fig.tight_layout()
    return _savefig(fig, "fig1_incremental_oracle", cfg)


# ═══════════════════════════════════════════════════════════════════════════
# Fig 2 — Complementarity heatmap
# ═══════════════════════════════════════════════════════════════════════════
def fig_complementarity_heatmap(
    jaccard: pd.DataFrame,
    aliases: dict[str, str] | None = None,
    cfg: dict | None = None,
) -> Path:
    """Heatmap of Jaccard distance between model success sets."""
    labels = [clean_model_name(m, aliases) for m in jaccard.index]

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        jaccard.values,
        xticklabels=labels,
        yticklabels=labels,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        ax=ax,
        vmin=0,
        vmax=1,
        square=True,
    )
    ax.set_title("Pairwise Jaccard Distance (Higher = More Complementary)")
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    fig.tight_layout()
    return _savefig(fig, "fig2_complementarity_heatmap", cfg)


# ═══════════════════════════════════════════════════════════════════════════
# Fig 3 — Venn diagram of top models
# ═══════════════════════════════════════════════════════════════════════════
def fig_venn(
    matrix: pd.DataFrame,
    top_n: int = 3,
    aliases: dict[str, str] | None = None,
    cfg: dict | None = None,
) -> Path:
    """Venn diagram of success sets for the top-N models."""
    from matplotlib_venn import venn2, venn3

    # Pick top models by accuracy
    accs = matrix.sum(axis=0).sort_values(ascending=False)
    top = list(accs.index[:top_n])
    sets = [set(matrix.index[matrix[m] == 1]) for m in top]
    labels = [clean_model_name(m, aliases) for m in top]

    fig, ax = plt.subplots(figsize=(8, 6))
    if top_n == 2:
        venn2(sets, set_labels=labels, ax=ax)
    elif top_n >= 3:
        venn3(sets[:3], set_labels=labels[:3], ax=ax)
    ax.set_title(f"Success Set Overlap — Top {top_n} Models")
    fig.tight_layout()
    return _savefig(fig, "fig3_venn", cfg)


# ═══════════════════════════════════════════════════════════════════════════
# Fig 4 — UMAP of embeddings coloured by cluster
# ═══════════════════════════════════════════════════════════════════════════
def fig_umap_clusters(
    embeddings: np.ndarray,
    labels: np.ndarray,
    cfg: dict | None = None,
) -> Path:
    """2-D UMAP projection of task embeddings coloured by cluster label."""
    import umap

    vis = (cfg or load_config()).get("visualization", {}).get("umap", {})
    reducer = umap.UMAP(
        n_neighbors=vis.get("n_neighbors", 15),
        min_dist=vis.get("min_dist", 0.1),
        metric=vis.get("metric", "cosine"),
        random_state=42,
    )
    proj = reducer.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        proj[:, 0],
        proj[:, 1],
        c=labels,
        cmap="tab10",
        s=15,
        alpha=0.7,
    )
    plt.colorbar(scatter, ax=ax, label="Cluster")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_title("Task Embedding Space (UMAP) — Coloured by Cluster")
    fig.tight_layout()
    return _savefig(fig, "fig4_umap_clusters", cfg)


# ═══════════════════════════════════════════════════════════════════════════
# Fig 5 — Per-cluster model accuracy heatmap
# ═══════════════════════════════════════════════════════════════════════════
def fig_cluster_profiles(
    profiles: pd.DataFrame,
    aliases: dict[str, str] | None = None,
    cfg: dict | None = None,
) -> Path:
    """Heatmap of model accuracy per cluster.

    ``profiles`` has columns: cluster, size, <model1>, <model2>, …
    """
    model_cols = [c for c in profiles.columns if c not in ("cluster", "size")]
    data = profiles.set_index("cluster")[model_cols]
    labels = [clean_model_name(m, aliases) for m in model_cols]

    fig, ax = plt.subplots(figsize=(12, max(4, len(data) * 0.6)))
    sns.heatmap(
        data.values,
        xticklabels=labels,
        yticklabels=[f"C{int(c)} (n={int(profiles.loc[profiles['cluster']==c, 'size'].values[0])})"
                      for c in data.index],
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        ax=ax,
        vmin=0,
        vmax=1,
    )
    ax.set_title("Per-Cluster Model Accuracy")
    plt.xticks(rotation=45, ha="right", fontsize=7)
    fig.tight_layout()
    return _savefig(fig, "fig5_cluster_profiles", cfg)


# ═══════════════════════════════════════════════════════════════════════════
# Fig 6 — Routing performance bar chart
# ═══════════════════════════════════════════════════════════════════════════
def fig_routing_comparison(
    results_df: pd.DataFrame,
    cfg: dict | None = None,
) -> Path:
    """Grouped bar chart of routing accuracy ± std for all strategies.

    ``results_df`` has columns: strategy, accuracy, std, ci_lower, ci_upper.
    """
    df = results_df.sort_values("accuracy", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(8, max(4, len(df) * 0.45)))
    y = np.arange(len(df))
    xerr = np.array([
        df["accuracy"] - df["ci_lower"],
        df["ci_upper"] - df["accuracy"],
    ])

    colors = []
    for s in df["strategy"]:
        if "Oracle" in s:
            colors.append("#2ecc71")
        elif "MoM" in s and ("codebert" in s.lower() or "unixcoder" in s.lower()):
            colors.append("#e74c3c")
        elif "MoM" in s:
            colors.append("#3498db")
        else:
            colors.append("#95a5a6")

    ax.barh(y, df["accuracy"] * 100, xerr=xerr * 100, color=colors, height=0.6,
            capsize=3, edgecolor="white", linewidth=0.5)

    ax.set_yticks(y)
    ax.set_yticklabels(df["strategy"], fontsize=8)
    ax.set_xlabel("Accuracy (%)")
    ax.set_title("Routing Strategy Comparison (5-Fold CV)")
    ax.axvline(x=df.loc[df["strategy"] == "Always-Best", "accuracy"].values[0] * 100
               if "Always-Best" in df["strategy"].values else 0,
               color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    fig.tight_layout()
    return _savefig(fig, "fig6_routing_comparison", cfg)


# ═══════════════════════════════════════════════════════════════════════════
# Fig 7 — Performance vs k (sensitivity)
# ═══════════════════════════════════════════════════════════════════════════
def fig_k_sensitivity(
    k_results: dict[int, float],
    k_stds: dict[int, float] | None = None,
    cfg: dict | None = None,
) -> Path:
    """Line plot of routing accuracy vs number of clusters k."""
    ks = sorted(k_results.keys())
    accs = [k_results[k] * 100 for k in ks]
    stds = [k_stds.get(k, 0) * 100 for k in ks] if k_stds else None

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ks, accs, "o-", color="steelblue", linewidth=2, markersize=8)
    if stds:
        ax.fill_between(
            ks,
            [a - s for a, s in zip(accs, stds)],
            [a + s for a, s in zip(accs, stds)],
            alpha=0.2,
            color="steelblue",
        )
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Routing accuracy (%)")
    ax.set_title("Sensitivity to Number of Clusters")
    ax.set_xticks(ks)
    fig.tight_layout()
    return _savefig(fig, "fig7_k_sensitivity", cfg)


# ═══════════════════════════════════════════════════════════════════════════
# Fig 8 — Code-specific vs generic embedding
# ═══════════════════════════════════════════════════════════════════════════
def fig_embedding_comparison(
    emb_results: dict[str, float],
    emb_stds: dict[str, float] | None = None,
    cfg: dict | None = None,
) -> Path:
    """Bar chart comparing routing accuracy across embedding models."""
    names = list(emb_results.keys())
    accs = [emb_results[n] * 100 for n in names]
    stds = [emb_stds.get(n, 0) * 100 for n in names] if emb_stds else None

    colors = []
    for n in names:
        if "minilm" in n.lower() or "generic" in n.lower():
            colors.append("#3498db")
        elif "tfidf" in n.lower() or "tf-idf" in n.lower():
            colors.append("#95a5a6")
        else:
            colors.append("#e74c3c")

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(names))
    ax.bar(x, accs, yerr=stds, color=colors, capsize=5, edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Routing accuracy (%)")
    ax.set_title("Embedding Model Impact on Routing (K-Means, k=10)")
    fig.tight_layout()
    return _savefig(fig, "fig8_embedding_comparison", cfg)


# ═══════════════════════════════════════════════════════════════════════════
# Table helpers
# ═══════════════════════════════════════════════════════════════════════════
def table_model_accuracies(
    model_accs: dict[str, float],
    oracle_acc: float,
    aliases: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Table 1: per-model accuracy + oracle."""
    rows = [
        {"Model": clean_model_name(m, aliases), "Accuracy (%)": f"{acc * 100:.1f}"}
        for m, acc in sorted(model_accs.items(), key=lambda x: x[1], reverse=True)
    ]
    rows.append({"Model": "Oracle (any model)", "Accuracy (%)": f"{oracle_acc * 100:.1f}"})
    return pd.DataFrame(rows)


def table_routing_results(results_df: pd.DataFrame) -> pd.DataFrame:
    """Table 3: formatted routing comparison table."""
    df = results_df.copy()
    df["Accuracy"] = df["accuracy"].apply(lambda x: f"{x*100:.1f}")
    df["Std"] = df["std"].apply(lambda x: f"{x*100:.1f}")
    df["95% CI"] = df.apply(
        lambda r: f"[{r['ci_lower']*100:.1f}, {r['ci_upper']*100:.1f}]", axis=1
    )
    df["p-value"] = df["mcnemar_p"].apply(lambda x: f"{x:.4f}" if x < 0.05 else f"{x:.3f}")
    df["Cohen's h"] = df["cohens_h"].apply(lambda x: f"{x:.3f}")
    return df[["strategy", "Accuracy", "Std", "95% CI", "p-value", "Cohen's h"]]


# ═══════════════════════════════════════════════════════════════════════════
# UMAP by repo (sanity check)
# ═══════════════════════════════════════════════════════════════════════════
def fig_umap_by_repo(
    embeddings: np.ndarray,
    repos: pd.Series,
    cfg: dict | None = None,
) -> Path:
    """UMAP coloured by repository (embedding quality check)."""
    import umap

    vis = (cfg or load_config()).get("visualization", {}).get("umap", {})
    reducer = umap.UMAP(
        n_neighbors=vis.get("n_neighbors", 15),
        min_dist=vis.get("min_dist", 0.1),
        metric=vis.get("metric", "cosine"),
        random_state=42,
    )
    proj = reducer.fit_transform(embeddings)

    # Map repos to integers for colouring
    unique_repos = sorted(repos.unique())
    repo_to_int = {r: i for i, r in enumerate(unique_repos)}
    colours = [repo_to_int[r] for r in repos]

    fig, ax = plt.subplots(figsize=(10, 7))
    scatter = ax.scatter(proj[:, 0], proj[:, 1], c=colours, cmap="tab20", s=15, alpha=0.7)
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_title("Task Embedding Space — Coloured by Repository")

    # Legend for top 10 repos
    from matplotlib.lines import Line2D
    top_repos = repos.value_counts().head(10).index
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=plt.cm.tab20(repo_to_int[r] / len(unique_repos)),
               markersize=8, label=r)
        for r in top_repos if r in repo_to_int
    ]
    ax.legend(handles=handles, loc="best", fontsize=6, ncol=2)
    fig.tight_layout()
    return _savefig(fig, "fig_umap_by_repo", cfg)
