"""Oracle analysis and complementarity metrics for model ensembles.

This module is the PRIMARY CONTRIBUTION of the paper.  It quantifies
how much performance headroom exists beyond the best single model
and how orthogonal different models' strengths are.

Key metrics
-----------
* **Global oracle** — fraction of instances solved by *any* model.
* **Oracle gap** — oracle accuracy minus best single-model accuracy.
* **Incremental oracle** — greedy curve of marginal gain as models are added.
* **Pairwise oracle / Jaccard** — overlap and exclusivity between model pairs.
* **Per-repo oracle** — oracle gap broken down by repository.
* **Failure floor** — instances no model solves.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Data classes for structured results
# ═══════════════════════════════════════════════════════════════════════════
@dataclass
class OracleResults:
    """Container for all oracle analysis outputs."""

    n_instances: int
    n_models: int
    model_accuracies: dict[str, float]
    best_single_model: str
    best_single_accuracy: float
    oracle_accuracy: float
    oracle_gap: float
    oracle_gap_relative: float  # gap / best_single
    failure_floor: int  # instances NO model solves
    failure_floor_ids: list[str] = field(default_factory=list)

    # Incremental oracle (greedy ordering)
    incremental_models: list[str] = field(default_factory=list)
    incremental_accuracies: list[float] = field(default_factory=list)
    incremental_gains: list[float] = field(default_factory=list)


@dataclass
class ComplementarityResults:
    """Container for pairwise complementarity analysis."""

    models: list[str]
    pairwise_oracle: pd.DataFrame  # models × models, oracle acc of pair
    jaccard_distance: pd.DataFrame  # models × models, 1 - J
    exclusive_A_not_B: pd.DataFrame  # A solves, B fails
    exclusive_B_not_A: pd.DataFrame  # B solves, A fails
    overlap_count: pd.DataFrame  # both solve


# ═══════════════════════════════════════════════════════════════════════════
# Oracle analysis
# ═══════════════════════════════════════════════════════════════════════════
def oracle_analysis(matrix: pd.DataFrame) -> OracleResults:
    """Run the full oracle analysis on a binary results matrix.

    Parameters
    ----------
    matrix : pd.DataFrame
        Rows = instances, columns = models, values ∈ {0, 1}.
    """
    n_instances, n_models = matrix.shape
    model_names = list(matrix.columns)

    # Per-model accuracy
    model_acc = (matrix.sum(axis=0) / n_instances).to_dict()
    best_model = max(model_acc, key=model_acc.get)
    best_acc = model_acc[best_model]

    # Oracle: 1 if ANY model solves the instance
    oracle_vec = matrix.max(axis=1)
    oracle_count = int(oracle_vec.sum())
    oracle_acc = oracle_count / n_instances

    # Gap
    gap = oracle_acc - best_acc
    gap_rel = gap / best_acc if best_acc > 0 else float("inf")

    # Failure floor
    failure_mask = oracle_vec == 0
    failure_floor = int(failure_mask.sum())
    failure_ids = list(matrix.index[failure_mask])

    # Incremental oracle (greedy)
    inc_models, inc_accs, inc_gains = _incremental_oracle(matrix)

    results = OracleResults(
        n_instances=n_instances,
        n_models=n_models,
        model_accuracies=model_acc,
        best_single_model=best_model,
        best_single_accuracy=best_acc,
        oracle_accuracy=oracle_acc,
        oracle_gap=gap,
        oracle_gap_relative=gap_rel,
        failure_floor=failure_floor,
        failure_floor_ids=failure_ids,
        incremental_models=inc_models,
        incremental_accuracies=inc_accs,
        incremental_gains=inc_gains,
    )

    logger.info(
        "Oracle: %.1f%% (gap=%.1f pp over best single %s at %.1f%%)",
        oracle_acc * 100,
        gap * 100,
        best_model,
        best_acc * 100,
    )
    logger.info("Failure floor: %d / %d instances unsolved by any model", failure_floor, n_instances)
    return results


def _incremental_oracle(matrix: pd.DataFrame) -> tuple[list[str], list[float], list[float]]:
    """Greedily add models by marginal gain to build the oracle curve."""
    n = matrix.shape[0]
    remaining = set(matrix.columns)
    covered = np.zeros(n, dtype=bool)

    models: list[str] = []
    accuracies: list[float] = []
    gains: list[float] = []

    while remaining:
        # Pick model that resolves the most *new* instances
        best_name, best_new = "", 0
        for m in remaining:
            new_solved = int(((matrix[m].values == 1) & ~covered).sum())
            if new_solved > best_new:
                best_new = new_solved
                best_name = m

        if best_new == 0:
            # Remaining models add nothing — append them for completeness
            for m in sorted(remaining):
                models.append(m)
                accuracies.append(accuracies[-1] if accuracies else 0.0)
                gains.append(0.0)
            break

        covered = covered | (matrix[best_name].values == 1)
        acc = covered.sum() / n

        models.append(best_name)
        accuracies.append(acc)
        gains.append(best_new / n)
        remaining.discard(best_name)

    return models, accuracies, gains


# ═══════════════════════════════════════════════════════════════════════════
# Complementarity analysis
# ═══════════════════════════════════════════════════════════════════════════
def complementarity_analysis(matrix: pd.DataFrame) -> ComplementarityResults:
    """Compute pairwise complementarity metrics between all models.

    Returns a :class:`ComplementarityResults` with several model × model
    DataFrames.
    """
    models = list(matrix.columns)
    n = len(models)

    pw_oracle = pd.DataFrame(0.0, index=models, columns=models)
    jaccard = pd.DataFrame(0.0, index=models, columns=models)
    excl_ab = pd.DataFrame(0, index=models, columns=models, dtype=int)
    excl_ba = pd.DataFrame(0, index=models, columns=models, dtype=int)
    overlap = pd.DataFrame(0, index=models, columns=models, dtype=int)

    n_inst = matrix.shape[0]

    for i, j in itertools.combinations(range(n), 2):
        a, b = models[i], models[j]
        va = matrix[a].values.astype(bool)
        vb = matrix[b].values.astype(bool)

        both = (va & vb).sum()
        only_a = (va & ~vb).sum()
        only_b = (~va & vb).sum()
        union = (va | vb).sum()
        oracle_ab = union / n_inst

        # Jaccard distance
        j_dist = 1.0 - (both / union) if union > 0 else 0.0

        # Symmetric fill
        pw_oracle.loc[a, b] = pw_oracle.loc[b, a] = oracle_ab
        jaccard.loc[a, b] = jaccard.loc[b, a] = j_dist
        excl_ab.loc[a, b] = int(only_a)
        excl_ab.loc[b, a] = int(only_b)
        excl_ba.loc[a, b] = int(only_b)
        excl_ba.loc[b, a] = int(only_a)
        overlap.loc[a, b] = overlap.loc[b, a] = int(both)

    # Diagonal = self
    for m in models:
        s = int(matrix[m].sum())
        pw_oracle.loc[m, m] = s / n_inst
        jaccard.loc[m, m] = 0.0
        overlap.loc[m, m] = s

    logger.info("Complementarity analysis complete for %d model pairs", n * (n - 1) // 2)

    return ComplementarityResults(
        models=models,
        pairwise_oracle=pw_oracle,
        jaccard_distance=jaccard,
        exclusive_A_not_B=excl_ab,
        exclusive_B_not_A=excl_ba,
        overlap_count=overlap,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Per-repo oracle
# ═══════════════════════════════════════════════════════════════════════════
def per_repo_oracle(
    matrix: pd.DataFrame,
    instances: pd.DataFrame,
) -> pd.DataFrame:
    """Compute oracle gap per repository.

    Returns
    -------
    pd.DataFrame with columns: repo, n_instances, best_single, oracle, gap.
    """
    # Merge repo info onto the matrix index
    repo_map = instances.set_index("instance_id")["repo"]

    rows: list[dict] = []
    for repo, ids in repo_map.groupby(repo_map):
        sub = matrix.loc[matrix.index.intersection(ids.index)]
        if sub.empty:
            continue
        n = len(sub)
        best = sub.sum(axis=0).max() / n
        orac = (sub.max(axis=1) == 1).sum() / n
        rows.append(
            {
                "repo": repo,
                "n_instances": n,
                "best_single": best,
                "oracle": orac,
                "gap": orac - best,
            }
        )

    df = pd.DataFrame(rows).sort_values("gap", ascending=False).reset_index(drop=True)
    logger.info("Per-repo oracle computed for %d repositories", len(df))
    return df
