import numpy as np
import pandas as pd
import pytest
from src.replay import run_nested, validate_inputs


def fixture():
    ids = [f"issue-{i}" for i in range(24)]
    matrix = pd.DataFrame({"agent-a": [i % 2 for i in range(24)],
                           "agent-b": [1 - i % 2 for i in range(24)]}, index=ids)
    return matrix, {"fixture": np.arange(48).reshape(24, 2)}, [f"repo-{i // 4}" for i in range(24)]


@pytest.mark.parametrize("index_name", [None, "instance_id", "legacy_issue_key"])
def test_nested_repository_splits_and_denominators(index_name):
    matrix, features, repos = fixture()
    matrix.index.name = index_name
    frame, selections, splits, summary = run_nested(matrix, features, repos,
        k_values=(1, 2), outer_folds=3, inner_folds=2, grouped=True)
    mapping = dict(zip(matrix.index, repos))
    assert frame.columns.tolist() == [
        "instance_id", "repo", "fold", "selected_agent", "correct",
        "best_single_agent", "best_single_correct", "oracle_correct",
    ]
    assert frame.instance_id.tolist() == matrix.index.tolist()
    assert len(frame) == 24 and frame.instance_id.is_unique
    assert summary["n_instances"] == 24
    assert len(selections) == 3
    for fold in splits:
        assert {mapping[i] for i in fold["train_ids"]}.isdisjoint(mapping[i] for i in fold["test_ids"])
        for inner in fold["inner"]:
            assert set(inner["train_ids"]).issubset(fold["train_ids"])
            assert set(inner["validation_ids"]).issubset(fold["train_ids"])
            assert {mapping[i] for i in inner["train_ids"]}.isdisjoint(mapping[i] for i in inner["validation_ids"])


def test_feature_identity_and_binary_validation():
    matrix, features, repos = fixture()
    with pytest.raises(ValueError, match="align"):
        validate_inputs(matrix, features, list(reversed(matrix.index)), repos)
    matrix.iloc[0, 0] = 2
    with pytest.raises(ValueError, match="binary"):
        validate_inputs(matrix, features, matrix.index.tolist(), repos)


def test_invalid_grid_rejected():
    matrix, features, repos = fixture()
    with pytest.raises(ValueError, match="positive"):
        run_nested(matrix, features, repos, k_values=(0,))
