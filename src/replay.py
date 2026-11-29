"""Nested, identity-checked replay evaluation using saved agent outcomes.

No model inference is performed. Outer test labels are read only for scoring.
Embedding and cluster-count selection use inner training/validation folds.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from src.routing import ClusterRouter


def _splits(indices, groups, folds, seed, grouped):
    if grouped:
        if len(set(groups[indices])) < folds:
            raise ValueError("too few repositories for the requested grouped folds")
        splitter = GroupKFold(n_splits=folds)
        return list(splitter.split(indices, groups=groups[indices]))
    return list(KFold(n_splits=folds, shuffle=True, random_state=seed).split(indices))


def validate_inputs(matrix, features, ids, repositories):
    if matrix.empty or matrix.index.has_duplicates or matrix.columns.has_duplicates:
        raise ValueError("outcomes require unique nonempty instance/model IDs")
    if matrix.isna().any().any() or not matrix.isin([0, 1]).all().all():
        raise ValueError("outcomes must be complete binary values")
    if list(ids) != matrix.index.tolist() or len(repositories) != len(matrix):
        raise ValueError("feature IDs and repository metadata must align exactly")
    if not features:
        raise ValueError("at least one embedding is required")
    for array in features.values():
        if array.ndim != 2 or len(array) != len(matrix) or not np.isfinite(array).all():
            raise ValueError("embeddings must be finite matrices aligned with outcome IDs")


def run_nested(matrix, features, repositories, *, k_values=(3, 5, 10), outer_folds=5,
               inner_folds=3, seed=42, grouped=False):
    groups = np.asarray(repositories)
    validate_inputs(matrix, features, matrix.index.tolist(), groups)
    if not k_values or any(type(k) is not int or k < 1 for k in k_values):
        raise ValueError("cluster counts must be positive integers")
    ids, values = np.array(matrix.index), matrix.to_numpy()
    indices = np.arange(len(matrix))
    predictions, selections, split_records = [], [], []
    for fold, (train, test) in enumerate(_splits(indices, groups, outer_folds, seed, grouped)):
        inner = _splits(train, groups, inner_folds, seed + fold, grouped)
        candidates = []
        for name in sorted(features):
            for k in sorted(set(k_values)):
                hits, count = 0, 0
                if any(k > len(local_train) for local_train, _ in inner):
                    continue
                for local_train, local_validation in inner:
                    fitting, validation = train[local_train], train[local_validation]
                    router = ClusterRouter(k=k, seed=seed + fold)
                    router.fit(features[name][fitting], matrix.iloc[fitting])
                    choice = router.predict(features[name][validation])
                    hits += int(values[validation, choice].sum())
                    count += len(validation)
                candidates.append({"embedding": name, "k": k, "validation_hits": hits,
                                   "validation_n": count, "validation_accuracy": hits / count})
        if not candidates:
            raise ValueError("no feasible configuration in inner training folds")
        # Deterministic tie-break: sorted embedding, then smallest k.
        selected = max(candidates, key=lambda candidate: candidate["validation_accuracy"])
        name, k = selected["embedding"], selected["k"]
        router = ClusterRouter(k=k, seed=seed + fold)
        router.fit(features[name][train], matrix.iloc[train])
        chosen = router.predict(features[name][test])
        best_single = int(values[train].sum(axis=0).argmax())
        for position, row in enumerate(test):
            predictions.append({"instance_id": ids[row], "repo": groups[row], "fold": fold,
                                "selected_agent": matrix.columns[chosen[position]],
                                "correct": int(values[row, chosen[position]]),
                                "best_single_agent": matrix.columns[best_single],
                                "best_single_correct": int(values[row, best_single]),
                                "oracle_correct": int(values[row].max())})
        selections.append({"fold": fold, "selected": selected, "candidates": candidates})
        split_records.append({"fold": fold, "train_ids": ids[train].tolist(),
                              "test_ids": ids[test].tolist(),
                              "inner": [{"train_ids": ids[train[a]].tolist(),
                                         "validation_ids": ids[train[b]].tolist()}
                                        for a, b in inner]})
    # .loc may inherit the selector index's name (including None) in pandas.
    # Export a stable identifier column regardless of the caller's index metadata.
    frame = (pd.DataFrame(predictions).set_index("instance_id")
             .loc[matrix.index].rename_axis("instance_id").reset_index())
    summary = {"evaluation": "saved-agent outcome replay; no fresh patch execution",
               "split": "repository-held-out" if grouped else "instance-held-out",
               "n_instances": len(frame), "n_agents": len(matrix.columns),
               "router_accuracy": float(frame.correct.mean()),
               "train_selected_single_accuracy": float(frame.best_single_correct.mean()),
               "observed_oracle_accuracy": float(frame.oracle_correct.mean()),
               "seed": seed, "outer_folds": outer_folds, "inner_folds": inner_folds,
               "k_values": list(k_values)}
    return frame, selections, split_records, summary


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grouped", action="store_true")
    args = parser.parse_args()
    matrix = pd.read_csv(args.input / "outcomes.csv", index_col="instance_id")
    metadata = pd.read_csv(args.input / "instances.csv")
    if metadata.instance_id.tolist() != matrix.index.tolist():
        raise ValueError("metadata IDs must match outcome order")
    with np.load(args.input / "embeddings.npz", allow_pickle=False) as archive:
        ids = archive["instance_ids"].tolist()
        features = {name: archive[name] for name in archive.files if name != "instance_ids"}
    validate_inputs(matrix, features, ids, metadata.repo.tolist())
    frame, selections, splits, summary = run_nested(matrix, features, metadata.repo.tolist(), grouped=args.grouped)
    args.out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out / "per-instance.csv", index=False)
    hashes = {name: hashlib.sha256((args.input / name).read_bytes()).hexdigest()
              for name in ("outcomes.csv", "instances.csv", "embeddings.npz")}
    summary["input_sha256"] = hashes
    for name, data in (("summary", summary), ("selection", selections), ("splits", splits)):
        (args.out / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
