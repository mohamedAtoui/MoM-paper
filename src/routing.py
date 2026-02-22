"""MoM routing logic and all baseline strategies.

The core MoM router works as:
  embed problem statement → assign to nearest cluster → route to
  the cluster's best-performing model (determined on training data).

Baselines
---------
* **Always-best** — always pick the single best model overall.
* **Random** — pick a model uniformly at random.
* **Frequency-weighted** — sample proportional to overall accuracy.
* **Repo-based** — route to best model per repository.
* **Oracle** — perfect routing (upper bound).
* **UniRoute-style** — generic embedding (MiniLM) + K-Means routing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min

from src.utils import load_config

logger = logging.getLogger(__name__)


@dataclass
class RoutingResult:
    """Output of a routing strategy on a test set."""

    strategy: str
    predictions: np.ndarray   # model index per instance
    model_names: list[str]    # mapping index → name
    params: dict[str, Any] = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════════════════
# Cluster-based router (MoM / UniRoute-style)
# ═══════════════════════════════════════════════════════════════════════════
class ClusterRouter:
    """Train on labelled data, then route new instances to the per-cluster
    best model using nearest-centroid assignment.

    Parameters
    ----------
    k : int
        Number of clusters.
    algorithm : str
        ``"kmeans"`` or ``"gmm"``.
    seed : int
        Random state for clustering.
    """

    def __init__(self, k: int = 10, algorithm: str = "kmeans", seed: int = 42):
        self.k = k
        self.algorithm = algorithm
        self.seed = seed
        self.centroids_: np.ndarray | None = None
        self.cluster_best_model_: np.ndarray | None = None
        self.model_names_: list[str] = []
        self._fitted = False

    def fit(
        self,
        X_train: np.ndarray,
        y_train: pd.DataFrame,
    ) -> "ClusterRouter":
        """Fit the router on training data.

        Parameters
        ----------
        X_train : np.ndarray (n_train, d)
            Embedding vectors for training instances.
        y_train : pd.DataFrame (n_train, n_models)
            Binary pass/fail matrix for training instances.
        """
        self.model_names_ = list(y_train.columns)

        # 1. Cluster training embeddings
        if self.algorithm == "kmeans":
            km = KMeans(n_clusters=self.k, random_state=self.seed, n_init=10)
            labels = km.fit_predict(X_train)
            self.centroids_ = km.cluster_centers_
        elif self.algorithm == "gmm":
            from sklearn.mixture import GaussianMixture

            gmm = GaussianMixture(
                n_components=self.k,
                random_state=self.seed,
                n_init=3,
            )
            labels = gmm.fit_predict(X_train)
            # Compute centroids as cluster means
            self.centroids_ = np.array(
                [X_train[labels == c].mean(axis=0) for c in range(self.k)]
            )
        else:
            raise ValueError(f"Unsupported algorithm for routing: {self.algorithm}")

        # 2. Per-cluster best model (majority vote on training labels)
        y_vals = y_train.values  # (n_train, n_models)
        self.cluster_best_model_ = np.zeros(self.k, dtype=int)
        for c in range(self.k):
            mask = labels == c
            if mask.sum() == 0:
                # Empty cluster → fall back to overall best
                self.cluster_best_model_[c] = int(y_vals.sum(axis=0).argmax())
            else:
                self.cluster_best_model_[c] = int(y_vals[mask].sum(axis=0).argmax())

        self._fitted = True
        return self

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Assign test instances to clusters and return per-instance model indices."""
        assert self._fitted, "Call fit() first"
        # Nearest centroid
        cluster_ids, _ = pairwise_distances_argmin_min(X_test, self.centroids_)
        return self.cluster_best_model_[cluster_ids]

    def predict_names(self, X_test: np.ndarray) -> list[str]:
        """Return predicted model *names* instead of indices."""
        indices = self.predict(X_test)
        return [self.model_names_[i] for i in indices]

    def get_cluster_profiles(self, y_train: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
        """Return a DataFrame of per-cluster accuracy for every model."""
        profiles = []
        for c in range(self.k):
            mask = labels == c
            if mask.sum() == 0:
                continue
            row = y_train.values[mask].mean(axis=0)
            profiles.append({"cluster": c, "size": int(mask.sum()), **dict(zip(y_train.columns, row))})
        return pd.DataFrame(profiles)


# ═══════════════════════════════════════════════════════════════════════════
# Baseline strategies
# ═══════════════════════════════════════════════════════════════════════════
def always_best(y_train: pd.DataFrame, n_test: int) -> RoutingResult:
    """Always route to the single best model (by training accuracy)."""
    best_idx = int(y_train.sum(axis=0).values.argmax())
    return RoutingResult(
        strategy="always_best",
        predictions=np.full(n_test, best_idx, dtype=int),
        model_names=list(y_train.columns),
    )


def random_routing(
    n_models: int,
    n_test: int,
    model_names: list[str],
    seed: int = 42,
) -> RoutingResult:
    """Route uniformly at random."""
    rng = np.random.RandomState(seed)
    return RoutingResult(
        strategy="random",
        predictions=rng.randint(0, n_models, size=n_test),
        model_names=model_names,
    )


def frequency_weighted(
    y_train: pd.DataFrame,
    n_test: int,
    seed: int = 42,
) -> RoutingResult:
    """Sample a model for each instance proportional to training accuracy."""
    acc = y_train.sum(axis=0).values.astype(float)
    probs = acc / acc.sum()
    rng = np.random.RandomState(seed)
    return RoutingResult(
        strategy="frequency_weighted",
        predictions=rng.choice(len(probs), size=n_test, p=probs),
        model_names=list(y_train.columns),
    )


def repo_based(
    y_train: pd.DataFrame,
    instances_train: pd.DataFrame,
    instances_test: pd.DataFrame,
    y_test_index: pd.Index,
) -> RoutingResult:
    """Route each test instance to the model with highest training accuracy
    on that repository.  Falls back to overall best if repo unseen.
    """
    model_names = list(y_train.columns)
    # Per-repo best model on training data
    repo_best: dict[str, int] = {}
    for repo, group in instances_train.groupby("repo"):
        sub = y_train.loc[y_train.index.intersection(group["instance_id"])]
        if not sub.empty:
            repo_best[repo] = int(sub.sum(axis=0).values.argmax())

    overall_best = int(y_train.sum(axis=0).values.argmax())

    # Map test instances
    test_repos = instances_test.set_index("instance_id")["repo"]
    preds = []
    for iid in y_test_index:
        repo = test_repos.get(iid, None)
        preds.append(repo_best.get(repo, overall_best))

    return RoutingResult(
        strategy="repo_based",
        predictions=np.array(preds, dtype=int),
        model_names=model_names,
    )


def oracle_routing(y_test: pd.DataFrame) -> RoutingResult:
    """Perfect routing — always pick the model that actually solves the instance."""
    model_names = list(y_test.columns)
    # For each instance, pick any model that solves it (argmax picks first)
    preds = y_test.values.argmax(axis=1)
    return RoutingResult(
        strategy="oracle",
        predictions=preds,
        model_names=model_names,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Accuracy computation
# ═══════════════════════════════════════════════════════════════════════════
def compute_accuracy(
    routing_result: RoutingResult,
    y_test: pd.DataFrame,
) -> float:
    """Compute the fraction of test instances correctly solved by the routed model."""
    y_vals = y_test.values  # (n_test, n_models)
    preds = routing_result.predictions
    # For each instance, check if the predicted model actually solved it
    correct = np.array([y_vals[i, preds[i]] for i in range(len(preds))])
    return float(correct.mean())


def compute_accuracy_vector(
    routing_result: RoutingResult,
    y_test: pd.DataFrame,
) -> np.ndarray:
    """Return per-instance binary correctness (for statistical tests)."""
    y_vals = y_test.values
    preds = routing_result.predictions
    return np.array([y_vals[i, preds[i]] for i in range(len(preds))], dtype=int)
