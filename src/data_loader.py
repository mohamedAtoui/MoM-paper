"""Load SWE-bench Verified data and per-model results into a unified matrix.

Data sources
------------
* **Problem statements & metadata** — HuggingFace ``princeton-nlp/SWE-bench_Verified``
* **Per-model pass/fail results** — ``swe-bench/experiments`` GitHub repository
  (cloned to ``data/raw/experiments/``).

The main entry point is :func:`load_data`, which returns:
1. A binary results matrix  (instances x models, values 0/1)
2. An instances DataFrame    (instance_id, repo, problem_statement, …)
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.utils import PROCESSED_DIR, RAW_DIR, load_config

logger = logging.getLogger(__name__)

EXPERIMENTS_REPO = "https://github.com/swe-bench/experiments.git"
EXPERIMENTS_DIR = RAW_DIR / "experiments"
VERIFIED_DIR = EXPERIMENTS_DIR / "evaluation" / "verified"

MATRIX_CACHE = PROCESSED_DIR / "results_matrix.csv"
INSTANCES_CACHE = PROCESSED_DIR / "instances.parquet"


# ── Download / clone ──────────────────────────────────────────────────────
def clone_experiments_repo(shallow: bool = True) -> Path:
    """Clone the swe-bench/experiments repo into *data/raw/experiments/*.

    Uses ``--depth 1`` by default to minimise download size.
    Skips the clone if the directory already exists.
    """
    if EXPERIMENTS_DIR.exists():
        logger.info("Experiments repo already present at %s", EXPERIMENTS_DIR)
        return EXPERIMENTS_DIR

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cmd: list[str] = ["git", "clone"]
    if shallow:
        cmd += ["--depth", "1"]
    cmd += [EXPERIMENTS_REPO, str(EXPERIMENTS_DIR)]

    logger.info("Cloning experiments repo (this may take a few minutes)…")
    subprocess.run(cmd, check=True)
    logger.info("Clone complete → %s", EXPERIMENTS_DIR)
    return EXPERIMENTS_DIR


# ── Discovery ─────────────────────────────────────────────────────────────
def discover_models(
    verified_dir: Path | None = None,
    include: list[str] | None = None,
) -> dict[str, Path]:
    """Find all model run directories that contain a ``results.json``.

    Parameters
    ----------
    verified_dir : Path, optional
        Override for the evaluation/verified directory.
    include : list[str], optional
        If non-empty, keep only these directory names.

    Returns
    -------
    dict mapping ``run_dir_name`` → ``Path`` to its ``results.json``.
    """
    vdir = verified_dir or VERIFIED_DIR
    if not vdir.exists():
        raise FileNotFoundError(
            f"Verified evaluation directory not found: {vdir}\n"
            "Run clone_experiments_repo() first or place data in data/raw/experiments/"
        )

    models: dict[str, Path] = {}
    for entry in sorted(vdir.iterdir()):
        if not entry.is_dir():
            continue
        if include and entry.name not in include:
            continue

        # results.json can sit directly or under a results/ subdirectory
        candidates = [
            entry / "results" / "results.json",
            entry / "results.json",
        ]
        for candidate in candidates:
            if candidate.exists():
                models[entry.name] = candidate
                break

    logger.info("Discovered %d model runs with results", len(models))
    return models


# ── Parsing ───────────────────────────────────────────────────────────────
def parse_results(results_path: Path) -> set[str]:
    """Extract the set of *resolved* instance IDs from a results file.

    Handles several known formats produced by different SWE-bench harnesses.
    """
    with open(results_path) as f:
        data: Any = json.load(f)

    # Format 1: {"resolved": ["id1", …], …}
    if isinstance(data, dict) and "resolved" in data:
        resolved = data["resolved"]
        if isinstance(resolved, list):
            return set(resolved)
        if isinstance(resolved, dict):
            return set(resolved.keys())

    # Format 2: {"resolved_ids": ["id1", …]}
    if isinstance(data, dict) and "resolved_ids" in data:
        return set(data["resolved_ids"])

    # Format 3: per-instance dict  {"id1": {"resolved": true}, …}
    if isinstance(data, dict):
        resolved_set: set[str] = set()
        for instance_id, value in data.items():
            if instance_id.startswith("_"):
                continue  # skip metadata keys
            if isinstance(value, dict) and value.get("resolved", False):
                resolved_set.add(instance_id)
            elif value is True or value == "resolved":
                resolved_set.add(instance_id)
        if resolved_set:
            return resolved_set

    raise ValueError(f"Unrecognised results format in {results_path}")


# ── HuggingFace dataset ──────────────────────────────────────────────────
def load_swebench_instances(dataset_name: str | None = None) -> pd.DataFrame:
    """Load SWE-bench Verified from HuggingFace and return a tidy DataFrame.

    Columns kept: instance_id, repo, problem_statement, base_commit, version,
    created_at, FAIL_TO_PASS, PASS_TO_PASS.
    """
    from datasets import load_dataset

    ds_name = dataset_name or "princeton-nlp/SWE-bench_Verified"
    logger.info("Loading %s from HuggingFace…", ds_name)
    ds = load_dataset(ds_name, split="test")
    df = ds.to_pandas()
    logger.info("Loaded %d instances from %s", len(df), ds_name)
    return df


# ── Matrix construction ──────────────────────────────────────────────────
def build_results_matrix(
    model_resolved: dict[str, set[str]],
    instance_ids: list[str],
) -> pd.DataFrame:
    """Build binary pass/fail matrix (instances × models).

    Parameters
    ----------
    model_resolved : dict
        Mapping of model name → set of resolved instance IDs.
    instance_ids : list
        Ordered list of all instance IDs (rows).

    Returns
    -------
    pd.DataFrame with ``instance_id`` as index, model names as columns, 0/1 values.
    """
    columns = sorted(model_resolved.keys())
    matrix = pd.DataFrame(0, index=instance_ids, columns=columns, dtype=np.int8)
    matrix.index.name = "instance_id"

    for model_name, resolved_ids in model_resolved.items():
        overlap = resolved_ids & set(instance_ids)
        if overlap:
            matrix.loc[list(overlap), model_name] = 1

    # Summary log
    for col in columns:
        n = int(matrix[col].sum())
        logger.info("  %-50s  resolved %d / %d", col, n, len(instance_ids))

    return matrix


# ── Public API ────────────────────────────────────────────────────────────
def load_data(
    clone: bool = True,
    use_cache: bool = True,
    config: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the results matrix and instance metadata.

    Parameters
    ----------
    clone : bool
        Whether to clone the experiments repo if not already present.
    use_cache : bool
        Whether to use cached processed data if available.
    config : dict, optional
        Merged config dict (from ``load_config()``).

    Returns
    -------
    results_matrix : pd.DataFrame
        Binary matrix (instance_id × model), values 0/1.
    instances : pd.DataFrame
        Full SWE-bench Verified metadata.
    """
    cfg = config or load_config()
    data_cfg = cfg.get("data", {})

    # ── Try cache ─────────────────────────────────────────────────────
    if use_cache and MATRIX_CACHE.exists() and INSTANCES_CACHE.exists():
        logger.info("Loading cached data from %s", PROCESSED_DIR)
        matrix = pd.read_csv(MATRIX_CACHE, index_col="instance_id")
        instances = pd.read_parquet(INSTANCES_CACHE)
        return matrix, instances

    # ── Fresh load ────────────────────────────────────────────────────
    # 1. Instance metadata from HuggingFace
    instances = load_swebench_instances(data_cfg.get("hf_dataset"))
    instance_ids: list[str] = instances["instance_id"].tolist()

    # 2. Per-model results from experiments repo
    if clone:
        clone_experiments_repo()

    include = data_cfg.get("include_models") or []
    model_dirs = discover_models(include=include if include else None)

    model_resolved: dict[str, set[str]] = {}
    for name, path in tqdm(model_dirs.items(), desc="Parsing model results"):
        try:
            model_resolved[name] = parse_results(path)
        except (ValueError, json.JSONDecodeError) as exc:
            logger.warning("Skipping %s: %s", name, exc)

    if not model_resolved:
        raise RuntimeError(
            "No model results could be parsed. Check data/raw/experiments/"
        )

    # 3. Build matrix
    matrix = build_results_matrix(model_resolved, instance_ids)

    # 4. Cache
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(MATRIX_CACHE)
    instances.to_parquet(INSTANCES_CACHE, index=False)
    logger.info("Cached processed data to %s", PROCESSED_DIR)

    return matrix, instances


# ── Validation helpers ────────────────────────────────────────────────────
def validate_matrix(matrix: pd.DataFrame) -> None:
    """Run basic sanity checks on the results matrix."""
    assert matrix.dtypes.apply(lambda d: np.issubdtype(d, np.integer)).all(), (
        "Matrix should contain only integer values"
    )
    assert matrix.isin([0, 1]).all().all(), "Matrix values must be 0 or 1"
    assert matrix.shape[0] > 0, "Matrix has no instances"
    assert matrix.shape[1] > 0, "Matrix has no models"

    n_models = matrix.shape[1]
    n_instances = matrix.shape[0]
    best = matrix.sum().max()
    oracle = (matrix.max(axis=1) == 1).sum()

    logger.info(
        "Matrix validated: %d instances × %d models | best single=%d | oracle=%d",
        n_instances,
        n_models,
        best,
        oracle,
    )
