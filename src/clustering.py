"""Clustering algorithms with evaluation and stability analysis.

Algorithms
----------
* K-Means  (sklearn)
* GMM      (sklearn GaussianMixture)
* HDBSCAN  (hdbscan library)

Evaluation metrics: Silhouette, Calinski-Harabasz, Davies-Bouldin.
Stability is measured via Adjusted Rand Index over multiple random seeds.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

from src.utils import load_config

logger = logging.getLogger(__name__)


@dataclass
class ClusteringResult:
    """Single clustering run output."""

    algorithm: str
    k: int  # requested k (for HDBSCAN, the discovered k)
    labels: np.ndarray
    silhouette: float
    calinski_harabasz: float
    davies_bouldin: float
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class StabilityResult:
    """Stability of a clustering configuration across multiple seeds."""

    algorithm: str
    k: int
    mean_ari: float
    std_ari: float
    n_runs: int
    individual_ari: list[float] = field(default_factory=list)


# ═══════════════════════════════════════════════════════════════════════════
# Clustering algorithms
# ═══════════════════════════════════════════════════════════════════════════
def cluster_kmeans(X: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    """Run K-Means and return cluster labels."""
    km = KMeans(n_clusters=k, random_state=seed, n_init=10, max_iter=300)
    return km.fit_predict(X)


def cluster_gmm(X: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    """Run Gaussian Mixture Model and return cluster labels."""
    gmm = GaussianMixture(
        n_components=k,
        covariance_type="full",
        random_state=seed,
        n_init=3,
        max_iter=200,
    )
    return gmm.fit_predict(X)


def cluster_hdbscan(
    X: np.ndarray,
    min_cluster_size: int = 10,
    min_samples: int = 5,
) -> np.ndarray:
    """Run HDBSCAN and return cluster labels (noise = -1)."""
    import hdbscan

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
    )
    return clusterer.fit_predict(X)


# ═══════════════════════════════════════════════════════════════════════════
# Evaluation
# ═══════════════════════════════════════════════════════════════════════════
def evaluate_clustering(X: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Compute internal clustering quality metrics.

    Returns NaN for metrics that require ≥2 non-noise clusters.
    """
    unique = set(labels)
    unique.discard(-1)  # remove noise label

    if len(unique) < 2:
        return {
            "silhouette": float("nan"),
            "calinski_harabasz": float("nan"),
            "davies_bouldin": float("nan"),
        }

    # For metrics that don't handle noise, mask out noise points
    mask = labels >= 0
    X_clean = X[mask]
    labels_clean = labels[mask]

    return {
        "silhouette": silhouette_score(X_clean, labels_clean),
        "calinski_harabasz": calinski_harabasz_score(X_clean, labels_clean),
        "davies_bouldin": davies_bouldin_score(X_clean, labels_clean),
    }


def run_single_clustering(
    X: np.ndarray,
    algorithm: str,
    k: int,
    seed: int = 42,
    hdbscan_cfg: dict | None = None,
) -> ClusteringResult:
    """Run one clustering algorithm and evaluate it.

    Parameters
    ----------
    X : np.ndarray (n, d)
        Embedding matrix.
    algorithm : str
        ``"kmeans"``, ``"gmm"``, or ``"hdbscan"``.
    k : int
        Number of clusters (ignored for HDBSCAN).
    seed : int
        Random seed.
    hdbscan_cfg : dict, optional
        ``min_cluster_size`` / ``min_samples`` for HDBSCAN.
    """
    hcfg = hdbscan_cfg or {}

    if algorithm == "kmeans":
        labels = cluster_kmeans(X, k, seed)
    elif algorithm == "gmm":
        labels = cluster_gmm(X, k, seed)
    elif algorithm == "hdbscan":
        labels = cluster_hdbscan(
            X,
            min_cluster_size=hcfg.get("min_cluster_size", 10),
            min_samples=hcfg.get("min_samples", 5),
        )
        k = len(set(labels) - {-1})
    else:
        raise ValueError(f"Unknown algorithm: {algorithm!r}")

    metrics = evaluate_clustering(X, labels)

    return ClusteringResult(
        algorithm=algorithm,
        k=k,
        labels=labels,
        silhouette=metrics["silhouette"],
        calinski_harabasz=metrics["calinski_harabasz"],
        davies_bouldin=metrics["davies_bouldin"],
        params={"seed": seed, **(hcfg if algorithm == "hdbscan" else {})},
    )


# ═══════════════════════════════════════════════════════════════════════════
# Stability analysis
# ═══════════════════════════════════════════════════════════════════════════
def stability_analysis(
    X: np.ndarray,
    algorithm: str,
    k: int,
    n_runs: int = 10,
    base_seed: int = 42,
    hdbscan_cfg: dict | None = None,
) -> StabilityResult:
    """Assess clustering stability via pairwise ARI across random seeds.

    For deterministic algorithms (HDBSCAN), ARI will be 1.0 across all runs.
    """
    all_labels: list[np.ndarray] = []
    for i in range(n_runs):
        res = run_single_clustering(X, algorithm, k, seed=base_seed + i, hdbscan_cfg=hdbscan_cfg)
        all_labels.append(res.labels)

    # Pairwise ARI
    ari_values: list[float] = []
    for i in range(n_runs):
        for j in range(i + 1, n_runs):
            ari_values.append(adjusted_rand_score(all_labels[i], all_labels[j]))

    return StabilityResult(
        algorithm=algorithm,
        k=k,
        mean_ari=float(np.mean(ari_values)) if ari_values else 1.0,
        std_ari=float(np.std(ari_values)) if ari_values else 0.0,
        n_runs=n_runs,
        individual_ari=ari_values,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Grid search over all configurations
# ═══════════════════════════════════════════════════════════════════════════
def run_clustering_grid(
    X: np.ndarray,
    config: dict | None = None,
    seed: int = 42,
) -> list[ClusteringResult]:
    """Run all algorithm × k combinations from the config.

    Returns a list of :class:`ClusteringResult` sorted by silhouette (descending).
    """
    cfg = config or load_config()
    clust_cfg = cfg.get("clustering", {})

    algorithms = clust_cfg.get("algorithms", ["kmeans"])
    k_values = clust_cfg.get("k_values", [10])
    hdbscan_cfg = clust_cfg.get("hdbscan", {})

    results: list[ClusteringResult] = []
    for algo in algorithms:
        if algo == "hdbscan":
            # HDBSCAN doesn't use k — run once
            res = run_single_clustering(X, algo, k=0, seed=seed, hdbscan_cfg=hdbscan_cfg)
            results.append(res)
            logger.info(
                "  %-10s k=%-3d  sil=%.3f  CH=%.1f  DB=%.3f",
                res.algorithm,
                res.k,
                res.silhouette,
                res.calinski_harabasz,
                res.davies_bouldin,
            )
        else:
            for k in k_values:
                res = run_single_clustering(X, algo, k, seed=seed)
                results.append(res)
                logger.info(
                    "  %-10s k=%-3d  sil=%.3f  CH=%.1f  DB=%.3f",
                    res.algorithm,
                    res.k,
                    res.silhouette,
                    res.calinski_harabasz,
                    res.davies_bouldin,
                )

    # Sort by silhouette (higher = better), NaN last
    results.sort(key=lambda r: r.silhouette if not np.isnan(r.silhouette) else -1, reverse=True)
    return results


def select_best_clustering(results: list[ClusteringResult]) -> ClusteringResult:
    """Select the best clustering by silhouette score."""
    valid = [r for r in results if not np.isnan(r.silhouette)]
    if not valid:
        raise ValueError("No valid clustering results")
    best = max(valid, key=lambda r: r.silhouette)
    logger.info(
        "Best clustering: %s k=%d (silhouette=%.3f)",
        best.algorithm,
        best.k,
        best.silhouette,
    )
    return best
