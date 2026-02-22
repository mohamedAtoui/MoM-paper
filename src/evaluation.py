"""Cross-validation framework and statistical testing for routing evaluation.

Implements 5-fold CV with bootstrap confidence intervals, McNemar's test,
and Cohen's h effect size.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold

from src.routing import (
    ClusterRouter,
    RoutingResult,
    always_best,
    compute_accuracy,
    compute_accuracy_vector,
    frequency_weighted,
    oracle_routing,
    random_routing,
    repo_based,
)
from src.utils import load_config

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Result containers
# ═══════════════════════════════════════════════════════════════════════════
@dataclass
class FoldResult:
    """Results from a single CV fold."""

    fold: int
    strategy: str
    accuracy: float
    per_instance: np.ndarray  # binary correctness vector
    n_test: int


@dataclass
class CVResult:
    """Aggregated cross-validation results for one strategy."""

    strategy: str
    mean_accuracy: float
    std_accuracy: float
    fold_accuracies: list[float]
    all_per_instance: np.ndarray  # concatenated correctness across folds
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class ComparisonResult:
    """Statistical comparison between two strategies."""

    strategy_a: str
    strategy_b: str
    acc_a: float
    acc_b: float
    difference: float
    ci_lower: float
    ci_upper: float
    mcnemar_pvalue: float
    cohens_h: float


# ═══════════════════════════════════════════════════════════════════════════
# Cross-validation
# ═══════════════════════════════════════════════════════════════════════════
def run_cv(
    matrix: pd.DataFrame,
    embeddings: np.ndarray,
    instances: pd.DataFrame,
    strategy_name: str,
    strategy_fn: Callable,
    n_folds: int = 5,
    seed: int = 42,
) -> CVResult:
    """Run K-fold cross-validation for a single routing strategy.

    Parameters
    ----------
    matrix : pd.DataFrame
        Binary results matrix (instance_id × models).
    embeddings : np.ndarray
        Embedding matrix aligned with matrix rows.
    instances : pd.DataFrame
        Instance metadata (must contain instance_id, repo).
    strategy_name : str
        Display name for logging.
    strategy_fn : callable
        ``fn(X_train, y_train, X_test, y_test, instances_train, instances_test,
             fold_seed) -> RoutingResult``
    n_folds : int
        Number of CV folds.
    seed : int
        Random state for fold splitting.

    Returns
    -------
    CVResult
    """
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    instance_ids = np.array(matrix.index)
    instances_indexed = instances.set_index("instance_id", drop=False)

    fold_results: list[FoldResult] = []

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(instance_ids)):
        train_ids = instance_ids[train_idx]
        test_ids = instance_ids[test_idx]

        y_train = matrix.loc[train_ids]
        y_test = matrix.loc[test_ids]
        X_train = embeddings[train_idx]
        X_test = embeddings[test_idx]

        inst_train = instances_indexed.loc[instances_indexed.index.intersection(train_ids)]
        inst_test = instances_indexed.loc[instances_indexed.index.intersection(test_ids)]

        # Run strategy
        routing_res = strategy_fn(
            X_train, y_train, X_test, y_test, inst_train, inst_test,
            fold_seed=seed + fold_idx,
        )

        acc = compute_accuracy(routing_res, y_test)
        per_inst = compute_accuracy_vector(routing_res, y_test)

        fold_results.append(
            FoldResult(
                fold=fold_idx,
                strategy=strategy_name,
                accuracy=acc,
                per_instance=per_inst,
                n_test=len(test_ids),
            )
        )
        logger.info("  Fold %d/%d  %s  acc=%.3f", fold_idx + 1, n_folds, strategy_name, acc)

    accs = [fr.accuracy for fr in fold_results]
    all_per_instance = np.concatenate([fr.per_instance for fr in fold_results])

    return CVResult(
        strategy=strategy_name,
        mean_accuracy=float(np.mean(accs)),
        std_accuracy=float(np.std(accs)),
        fold_accuracies=accs,
        all_per_instance=all_per_instance,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Strategy wrappers (match the signature expected by run_cv)
# ═══════════════════════════════════════════════════════════════════════════
def make_cluster_strategy(
    k: int,
    algorithm: str = "kmeans",
) -> Callable:
    """Return a strategy function for cluster-based routing."""
    def strategy(X_train, y_train, X_test, y_test, inst_train, inst_test, fold_seed):
        router = ClusterRouter(k=k, algorithm=algorithm, seed=fold_seed)
        router.fit(X_train, y_train)
        preds = router.predict(X_test)
        return RoutingResult(
            strategy=f"cluster_{algorithm}_k{k}",
            predictions=preds,
            model_names=list(y_train.columns),
        )
    return strategy


def make_always_best_strategy() -> Callable:
    def strategy(X_train, y_train, X_test, y_test, inst_train, inst_test, fold_seed):
        return always_best(y_train, len(X_test))
    return strategy


def make_random_strategy() -> Callable:
    def strategy(X_train, y_train, X_test, y_test, inst_train, inst_test, fold_seed):
        return random_routing(y_train.shape[1], len(X_test), list(y_train.columns), seed=fold_seed)
    return strategy


def make_frequency_weighted_strategy() -> Callable:
    def strategy(X_train, y_train, X_test, y_test, inst_train, inst_test, fold_seed):
        return frequency_weighted(y_train, len(X_test), seed=fold_seed)
    return strategy


def make_repo_strategy() -> Callable:
    def strategy(X_train, y_train, X_test, y_test, inst_train, inst_test, fold_seed):
        return repo_based(y_train, inst_train, inst_test, y_test.index)
    return strategy


def make_oracle_strategy() -> Callable:
    def strategy(X_train, y_train, X_test, y_test, inst_train, inst_test, fold_seed):
        return oracle_routing(y_test)
    return strategy


# ═══════════════════════════════════════════════════════════════════════════
# Full evaluation with all strategies
# ═══════════════════════════════════════════════════════════════════════════
def evaluate_all_strategies(
    matrix: pd.DataFrame,
    all_embeddings: dict[str, np.ndarray],
    instances: pd.DataFrame,
    config: dict | None = None,
) -> dict[str, CVResult]:
    """Run CV for every (embedding × strategy) combination.

    Parameters
    ----------
    matrix : pd.DataFrame
        Binary results matrix.
    all_embeddings : dict
        Mapping of embedding_model_name → np.ndarray.
    instances : pd.DataFrame
        Instance metadata.
    config : dict, optional
        Configuration.

    Returns
    -------
    dict mapping strategy display name → CVResult.
    """
    cfg = config or load_config()
    routing_cfg = cfg.get("routing", {})
    clust_cfg = cfg.get("clustering", {})
    n_folds = routing_cfg.get("cv_folds", 5)
    seed = cfg.get("random_seed", 42)
    k_values = clust_cfg.get("k_values", [10])

    results: dict[str, CVResult] = {}

    # ── Embedding-independent baselines ───────────────────────────────
    # Use the first available embedding just for fold splitting alignment
    first_emb_name = next(iter(all_embeddings))
    first_emb = all_embeddings[first_emb_name]

    for name, fn in [
        ("Always-Best", make_always_best_strategy()),
        ("Random", make_random_strategy()),
        ("Freq-Weighted", make_frequency_weighted_strategy()),
        ("Repo-Based", make_repo_strategy()),
        ("Oracle", make_oracle_strategy()),
    ]:
        logger.info("Running baseline: %s", name)
        results[name] = run_cv(matrix, first_emb, instances, name, fn, n_folds, seed)

    # ── Cluster-based strategies (per embedding) ─────────────────────
    for emb_name, emb_arr in all_embeddings.items():
        for algo in ["kmeans"]:  # primary algorithm
            for k in k_values:
                label = f"MoM ({emb_name}, {algo}, k={k})"
                logger.info("Running: %s", label)
                fn = make_cluster_strategy(k=k, algorithm=algo)
                results[label] = run_cv(
                    matrix, emb_arr, instances, label, fn, n_folds, seed,
                )

    return results


# ═══════════════════════════════════════════════════════════════════════════
# Statistical tests
# ═══════════════════════════════════════════════════════════════════════════
def mcnemar_test(vec_a: np.ndarray, vec_b: np.ndarray, correction: bool = True) -> float:
    """McNemar's test p-value for paired binary outcomes."""
    # b = A correct, B wrong;  c = A wrong, B correct
    b = int(((vec_a == 1) & (vec_b == 0)).sum())
    c = int(((vec_a == 0) & (vec_b == 1)).sum())

    if b + c == 0:
        return 1.0

    if correction:
        stat = (abs(b - c) - 1) ** 2 / (b + c)
    else:
        stat = (b - c) ** 2 / (b + c)

    return float(1 - stats.chi2.cdf(stat, df=1))


def bootstrap_ci(
    vec: np.ndarray,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Bootstrap confidence interval for mean accuracy."""
    rng = np.random.RandomState(seed)
    means = []
    for _ in range(n_resamples):
        sample = rng.choice(vec, size=len(vec), replace=True)
        means.append(sample.mean())
    alpha = (1 - confidence) / 2
    return (
        float(np.percentile(means, alpha * 100)),
        float(np.percentile(means, (1 - alpha) * 100)),
    )


def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h for difference between two proportions."""
    return 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))


def compare_strategies(
    result_a: CVResult,
    result_b: CVResult,
    config: dict | None = None,
) -> ComparisonResult:
    """Full statistical comparison between two CV results."""
    cfg = config or load_config()
    stat_cfg = cfg.get("statistics", {})
    n_boot = stat_cfg.get("bootstrap_n_resamples", 1000)
    conf = stat_cfg.get("confidence_level", 0.95)
    correction = stat_cfg.get("mcnemar_correction", True)

    diff_vec = result_a.all_per_instance - result_b.all_per_instance
    ci = bootstrap_ci(diff_vec, n_resamples=n_boot, confidence=conf)

    return ComparisonResult(
        strategy_a=result_a.strategy,
        strategy_b=result_b.strategy,
        acc_a=result_a.mean_accuracy,
        acc_b=result_b.mean_accuracy,
        difference=result_a.mean_accuracy - result_b.mean_accuracy,
        ci_lower=ci[0],
        ci_upper=ci[1],
        mcnemar_pvalue=mcnemar_test(
            result_a.all_per_instance, result_b.all_per_instance, correction,
        ),
        cohens_h=cohens_h(result_a.mean_accuracy, result_b.mean_accuracy),
    )


def build_comparison_table(
    results: dict[str, CVResult],
    reference: str = "Always-Best",
    config: dict | None = None,
) -> pd.DataFrame:
    """Compare every strategy against a reference (default: Always-Best).

    Returns a DataFrame with columns: strategy, accuracy, std, ci_lower,
    ci_upper, diff, mcnemar_p, cohens_h.
    """
    cfg = config or load_config()
    stat_cfg = cfg.get("statistics", {})
    n_boot = stat_cfg.get("bootstrap_n_resamples", 1000)
    conf = stat_cfg.get("confidence_level", 0.95)

    ref = results[reference]
    rows = []
    for name, cv in sorted(results.items(), key=lambda x: x[1].mean_accuracy, reverse=True):
        ci = bootstrap_ci(cv.all_per_instance, n_resamples=n_boot, confidence=conf)
        comp = compare_strategies(cv, ref, config=cfg) if name != reference else None
        rows.append(
            {
                "strategy": name,
                "accuracy": cv.mean_accuracy,
                "std": cv.std_accuracy,
                "ci_lower": ci[0],
                "ci_upper": ci[1],
                "diff_vs_ref": comp.difference if comp else 0.0,
                "mcnemar_p": comp.mcnemar_pvalue if comp else 1.0,
                "cohens_h": comp.cohens_h if comp else 0.0,
            }
        )

    return pd.DataFrame(rows)
