"""Master experiment runner — reproduces all MoM paper results.

Usage
-----
    uv run python -m experiments.run_all          # full pipeline
    uv run python -m experiments.run_all --phase 1  # single phase
    uv run mom-run                                 # via entry point
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ── Ensure project root is on sys.path ────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import (
    FIGURES_DIR,
    RESULTS_DIR,
    ensure_dirs,
    load_config,
    set_seed,
    setup_logging,
)

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Phase 1 — Data loading
# ═══════════════════════════════════════════════════════════════════════════
def phase1_data(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate the results matrix + instance metadata."""
    from src.data_loader import load_data, validate_matrix

    logger.info("=" * 60)
    logger.info("PHASE 1: Data loading")
    logger.info("=" * 60)

    matrix, instances = load_data(clone=True, use_cache=True, config=cfg)
    validate_matrix(matrix)

    logger.info(
        "Matrix shape: %d instances × %d models", matrix.shape[0], matrix.shape[1]
    )
    return matrix, instances


# ═══════════════════════════════════════════════════════════════════════════
# Phase 2 — Embeddings
# ═══════════════════════════════════════════════════════════════════════════
def phase2_embeddings(
    instances: pd.DataFrame, cfg: dict
) -> dict[str, np.ndarray]:
    """Compute all embeddings (neural + TF-IDF)."""
    from src.embeddings import compute_all_embeddings

    logger.info("=" * 60)
    logger.info("PHASE 2: Embeddings")
    logger.info("=" * 60)

    text_field = cfg.get("embeddings", {}).get("text_field", "problem_statement")
    texts = instances[text_field].fillna("").tolist()

    all_emb = compute_all_embeddings(texts, config=cfg)
    for name, emb in all_emb.items():
        logger.info("  %-40s shape=%s", name, emb.shape)

    return all_emb


# ═══════════════════════════════════════════════════════════════════════════
# Phase 3 — Oracle & complementarity analysis
# ═══════════════════════════════════════════════════════════════════════════
def phase3_oracle(
    matrix: pd.DataFrame, instances: pd.DataFrame, cfg: dict
) -> dict:
    """Run oracle analysis, complementarity, and per-repo breakdown."""
    from src.oracle import (
        complementarity_analysis,
        oracle_analysis,
        per_repo_oracle,
    )

    logger.info("=" * 60)
    logger.info("PHASE 3: Oracle & complementarity analysis")
    logger.info("=" * 60)

    oracle_res = oracle_analysis(matrix)
    comp_res = complementarity_analysis(matrix)
    repo_oracle = per_repo_oracle(matrix, instances)

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    oracle_summary = {
        "n_instances": oracle_res.n_instances,
        "n_models": oracle_res.n_models,
        "best_single_model": oracle_res.best_single_model,
        "best_single_accuracy": oracle_res.best_single_accuracy,
        "oracle_accuracy": oracle_res.oracle_accuracy,
        "oracle_gap_pp": oracle_res.oracle_gap * 100,
        "oracle_gap_relative": oracle_res.oracle_gap_relative,
        "failure_floor": oracle_res.failure_floor,
        "model_accuracies": oracle_res.model_accuracies,
        "incremental_models": oracle_res.incremental_models,
        "incremental_accuracies": oracle_res.incremental_accuracies,
    }
    with open(RESULTS_DIR / "oracle_summary.json", "w") as f:
        json.dump(oracle_summary, f, indent=2)

    comp_res.jaccard_distance.to_csv(RESULTS_DIR / "jaccard_distance.csv")
    comp_res.pairwise_oracle.to_csv(RESULTS_DIR / "pairwise_oracle.csv")
    comp_res.exclusive_A_not_B.to_csv(RESULTS_DIR / "exclusive_counts.csv")
    repo_oracle.to_csv(RESULTS_DIR / "per_repo_oracle.csv", index=False)

    logger.info("Oracle results saved to %s", RESULTS_DIR)
    return {
        "oracle": oracle_res,
        "complementarity": comp_res,
        "repo_oracle": repo_oracle,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Phase 4 — Clustering
# ═══════════════════════════════════════════════════════════════════════════
def phase4_clustering(
    all_emb: dict[str, np.ndarray], cfg: dict
) -> dict:
    """Run clustering grid + stability analysis on the best embedding."""
    from src.clustering import (
        run_clustering_grid,
        select_best_clustering,
        stability_analysis,
    )

    logger.info("=" * 60)
    logger.info("PHASE 4: Clustering")
    logger.info("=" * 60)

    seed = cfg.get("random_seed", 42)
    clust_cfg = cfg.get("clustering", {})

    # Run grid on each embedding
    all_results: dict[str, list] = {}
    for emb_name, emb_arr in all_emb.items():
        logger.info("Clustering with embedding: %s", emb_name)
        results = run_clustering_grid(emb_arr, config=cfg, seed=seed)
        all_results[emb_name] = results

    # Find global best
    best_emb, best_res = "", None
    best_sil = -1
    for emb_name, results in all_results.items():
        top = select_best_clustering(results)
        if top.silhouette > best_sil:
            best_sil = top.silhouette
            best_res = top
            best_emb = emb_name

    logger.info(
        "Global best: %s + %s k=%d (sil=%.3f)",
        best_emb, best_res.algorithm, best_res.k, best_res.silhouette,
    )

    # Stability on best configuration
    stab = stability_analysis(
        all_emb[best_emb],
        best_res.algorithm,
        best_res.k,
        n_runs=clust_cfg.get("stability", {}).get("n_runs", 10),
        base_seed=seed,
        hdbscan_cfg=clust_cfg.get("hdbscan"),
    )
    logger.info("Stability (ARI): %.3f ± %.3f", stab.mean_ari, stab.std_ari)

    # Save
    clustering_summary = {
        "best_embedding": best_emb,
        "best_algorithm": best_res.algorithm,
        "best_k": best_res.k,
        "best_silhouette": best_res.silhouette,
        "stability_ari_mean": stab.mean_ari,
        "stability_ari_std": stab.std_ari,
    }
    # Save grid results
    rows = []
    for emb_name, results in all_results.items():
        for r in results:
            rows.append({
                "embedding": emb_name,
                "algorithm": r.algorithm,
                "k": r.k,
                "silhouette": r.silhouette,
                "calinski_harabasz": r.calinski_harabasz,
                "davies_bouldin": r.davies_bouldin,
            })
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "clustering_grid.csv", index=False)

    with open(RESULTS_DIR / "clustering_summary.json", "w") as f:
        json.dump(clustering_summary, f, indent=2)

    return {
        "all_results": all_results,
        "best_embedding": best_emb,
        "best_clustering": best_res,
        "stability": stab,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Phase 5 — Routing evaluation
# ═══════════════════════════════════════════════════════════════════════════
def phase5_routing(
    matrix: pd.DataFrame,
    instances: pd.DataFrame,
    all_emb: dict[str, np.ndarray],
    cfg: dict,
) -> dict:
    """Run cross-validated routing evaluation for all strategies."""
    from src.evaluation import (
        build_comparison_table,
        evaluate_all_strategies,
    )

    logger.info("=" * 60)
    logger.info("PHASE 5: Routing evaluation (cross-validation)")
    logger.info("=" * 60)

    cv_results = evaluate_all_strategies(matrix, all_emb, instances, config=cfg)

    # Build comparison table
    comp_table = build_comparison_table(cv_results, reference="Always-Best", config=cfg)
    comp_table.to_csv(RESULTS_DIR / "routing_comparison.csv", index=False)

    # Log summary
    logger.info("\n%s", comp_table.to_string(index=False))

    # Save per-strategy results
    strategy_summary = {}
    for name, cv in cv_results.items():
        strategy_summary[name] = {
            "mean_accuracy": cv.mean_accuracy,
            "std_accuracy": cv.std_accuracy,
            "fold_accuracies": cv.fold_accuracies,
        }
    with open(RESULTS_DIR / "routing_results.json", "w") as f:
        json.dump(strategy_summary, f, indent=2)

    return {"cv_results": cv_results, "comparison_table": comp_table}


# ═══════════════════════════════════════════════════════════════════════════
# Phase 6 — Visualizations
# ═══════════════════════════════════════════════════════════════════════════
def phase6_visualizations(
    matrix: pd.DataFrame,
    instances: pd.DataFrame,
    all_emb: dict[str, np.ndarray],
    oracle_data: dict,
    clustering_data: dict,
    routing_data: dict,
    cfg: dict,
) -> None:
    """Generate all paper figures."""
    from src.routing import ClusterRouter
    from src.visualization import (
        fig_complementarity_heatmap,
        fig_embedding_comparison,
        fig_incremental_oracle,
        fig_k_sensitivity,
        fig_routing_comparison,
        fig_umap_by_repo,
        fig_umap_clusters,
        fig_venn,
        fig_cluster_profiles,
    )

    logger.info("=" * 60)
    logger.info("PHASE 6: Visualizations")
    logger.info("=" * 60)

    aliases = cfg.get("data", {}).get("model_aliases", {})
    oracle_res = oracle_data["oracle"]
    comp_res = oracle_data["complementarity"]

    # Fig 1 — Incremental oracle
    fig_incremental_oracle(
        oracle_res.incremental_models,
        oracle_res.incremental_accuracies,
        oracle_res.incremental_gains,
        aliases=aliases,
        cfg=cfg,
    )

    # Fig 2 — Complementarity heatmap
    fig_complementarity_heatmap(comp_res.jaccard_distance, aliases=aliases, cfg=cfg)

    # Fig 3 — Venn diagram
    fig_venn(matrix, top_n=3, aliases=aliases, cfg=cfg)

    # Fig 4 — UMAP by cluster
    best_emb_name = clustering_data["best_embedding"]
    best_clust = clustering_data["best_clustering"]
    fig_umap_clusters(all_emb[best_emb_name], best_clust.labels, cfg=cfg)

    # Fig 5 — Per-cluster profiles
    router = ClusterRouter(k=best_clust.k, algorithm=best_clust.algorithm, seed=42)
    router.fit(all_emb[best_emb_name], matrix)
    profiles = router.get_cluster_profiles(matrix, best_clust.labels)
    fig_cluster_profiles(profiles, aliases=aliases, cfg=cfg)
    profiles.to_csv(RESULTS_DIR / "cluster_profiles.csv", index=False)

    # Fig 6 — Routing comparison
    comp_table = routing_data["comparison_table"]
    fig_routing_comparison(comp_table, cfg=cfg)

    # Fig 7 — k sensitivity
    cv_results = routing_data["cv_results"]
    k_values = cfg.get("clustering", {}).get("k_values", [10])
    # Extract results for best embedding with kmeans at different k
    k_accs, k_stds = {}, {}
    for name, cv in cv_results.items():
        for k in k_values:
            if f"k={k})" in name and best_emb_name in name:
                k_accs[k] = cv.mean_accuracy
                k_stds[k] = cv.std_accuracy
    if k_accs:
        fig_k_sensitivity(k_accs, k_stds, cfg=cfg)

    # Fig 8 — Embedding comparison
    emb_accs, emb_std = {}, {}
    from src.embeddings import embedding_label
    for name, cv in cv_results.items():
        if "k=10)" in name and "kmeans" in name:
            for emb_name in all_emb.keys():
                if emb_name in name:
                    label = embedding_label(emb_name, cfg)
                    emb_accs[label] = cv.mean_accuracy
                    emb_std[label] = cv.std_accuracy
    if emb_accs:
        fig_embedding_comparison(emb_accs, emb_std, cfg=cfg)

    # Bonus: UMAP by repo
    repos = instances.set_index("instance_id")["repo"].reindex(matrix.index)
    fig_umap_by_repo(all_emb[best_emb_name], repos, cfg=cfg)

    logger.info("All figures saved to %s", FIGURES_DIR)


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════
def main() -> None:
    parser = argparse.ArgumentParser(description="MoM Paper — Run all experiments")
    parser.add_argument(
        "--phase",
        type=int,
        default=0,
        help="Run only this phase (1-6). 0 = all.",
    )
    parser.add_argument("--config", type=str, default=None, help="Config YAML path")
    parser.add_argument("--no-cache", action="store_true", help="Force recompute")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(Path(args.config) if args.config else None)
    set_seed(cfg.get("random_seed", 42))
    ensure_dirs()

    t0 = time.time()
    logger.info("MoM Paper — Experiment Pipeline")
    logger.info("Seed: %d", cfg.get("random_seed", 42))

    # Initialise state so each phase can load dependencies lazily
    matrix = instances = all_emb = oracle_data = clustering_data = routing_data = None

    def _ensure_data():
        nonlocal matrix, instances
        if matrix is None:
            matrix, instances = phase1_data(cfg)

    def _ensure_embeddings():
        nonlocal all_emb
        _ensure_data()
        if all_emb is None:
            all_emb = phase2_embeddings(instances, cfg)

    def _ensure_oracle():
        nonlocal oracle_data
        _ensure_data()
        if oracle_data is None:
            oracle_data = phase3_oracle(matrix, instances, cfg)

    def _ensure_clustering():
        nonlocal clustering_data
        _ensure_embeddings()
        if clustering_data is None:
            clustering_data = phase4_clustering(all_emb, cfg)

    def _ensure_routing():
        nonlocal routing_data
        _ensure_data()
        _ensure_embeddings()
        if routing_data is None:
            routing_data = phase5_routing(matrix, instances, all_emb, cfg)

    # Phase 1
    if args.phase in (0, 1):
        _ensure_data()
    if args.phase == 1:
        return

    # Phase 2
    if args.phase in (0, 2):
        _ensure_embeddings()
    if args.phase == 2:
        return

    # Phase 3
    if args.phase in (0, 3):
        _ensure_oracle()
    if args.phase == 3:
        return

    # Phase 4
    if args.phase in (0, 4):
        _ensure_clustering()
    if args.phase == 4:
        return

    # Phase 5
    if args.phase in (0, 5):
        _ensure_routing()
    if args.phase == 5:
        return

    # Phase 6
    if args.phase in (0, 6):
        _ensure_oracle()
        _ensure_clustering()
        _ensure_routing()
        phase6_visualizations(
            matrix, instances, all_emb, oracle_data, clustering_data, routing_data, cfg,
        )

    elapsed = time.time() - t0
    logger.info("=" * 60)
    logger.info("All phases complete in %.1f seconds", elapsed)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
