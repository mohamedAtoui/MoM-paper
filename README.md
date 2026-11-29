# MoM: routing from saved coding-agent outcomes

A research prototype for selecting a coding agent from a task embedding.
It clusters training tasks, assigns each cluster its best agent using saved
pass/fail labels, and routes held-out tasks to the nearest cluster.

This is a **label-informed router evaluated by replay**. It does not execute new
patches, and its results compare complete historical agent systems with different
tools, prompts, and budgets—not isolated language models.

## Reproduce the published replay

Python 3.10–3.12. The replay needs no GPU, model download, or paid service.

```bash
python -m venv .venv
. .venv/bin/activate
pip install numpy pandas scipy scikit-learn pyyaml pytest
python -m pytest -q
python -m src.replay --input artifacts/replay-input --out /tmp/mom-instance
python -m src.replay --input artifacts/replay-input --out /tmp/mom-repository --grouped
```

| Cached replay, 500 tasks / 21 agents | Router | Training-selected single agent |
|---|---:|---:|
| Instance-held-out, nested 5×3 folds | 79.2% | 77.4% |
| Repository-held-out, nested 5×3 folds | 78.2% | 77.2% |

The observed oracle resolves 89.8% of these saved rows. These are descriptive
results from one fixed split seed, not a significance or superiority claim.
[Per-task outcomes, splits, and selections](artifacts/) are committed.

## Selection without test-label tuning

Each outer fold holds tasks aside for evaluation. Three inner folds select the
embedding and cluster count using only the outer training data. Grouped mode
keeps entire repositories apart in both inner and outer folds.

The grid uses MiniLM, CodeBERT, and UniXcoder cached embeddings with k = 3, 5, 10.
All routes and configurations are exported. The older notebook's broad grid is
exploratory; use `src.replay` for the documented nested comparison.

## Provenance and limits

The saved outcome matrix and neural embeddings were recovered from the local
project cache. Metadata order matches outcome IDs. Exact dataset and embedding
model revisions and original encoded-text hashes were not recorded. The feature
ID sidecar documents the recovered order; it cannot prove historical encoding
alignment independently. See [provenance](artifacts/replay-input/provenance.json).

The cached upstream experiments checkout is recorded. Agent runs differ in
scaffolding and inference budgets. Missing resolutions are represented as zero
by the historical loader. Fresh patch execution and a fully pinned dataset/model
reconstruction remain future work.

## Structure

- `src/replay.py` — identity checks, nested selection, grouped evaluation, exports.
- `src/` — original loading, embedding, clustering, routing, and analysis modules.
- `artifacts/` — cached replay inputs and actual regenerated results.
- `experiments/` — original exploratory notebook and configuration.
- `paper/` — research draft; [protocol notes](docs/replay.md) explain interpretation.
