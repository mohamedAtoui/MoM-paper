# Saved-agent replay protocol

## Inputs and identity

`outcomes.csv` is the cached 500 × 21 binary matrix. `instances.csv` contains the
matching task IDs and repository groups. `embeddings.npz` stores three cached
neural feature arrays plus the ordered ID sidecar. The CLI fails on mismatching
IDs, duplicate tasks or agents, nonbinary/missing outcomes, or nonfinite features.
Input hashes are embedded in each summary.

The original embeddings were indexed only by row position. Their recovered
metadata order matches the matrix exactly, but their original encoded-text hashes
and encoder commits are unavailable. New feature generation should persist IDs,
text hashes, exact model revision, tokenisation settings, and dataset revision
alongside the array. Cached TF-IDF is excluded: its vocabulary was fit on the full
dataset, so a proper fold-local TF-IDF baseline must be fitted inside each fold.

## Selection and evaluation

The fixed protocol uses seed 42, five outer folds, three inner folds, three
encoders, and cluster counts 3/5/10. Candidate scoring pools inner validation hits
and denominators. Ties choose the lexicographically first encoder and smaller k.
The chosen router is refit on the complete outer training partition; outer test
outcomes are used only to score the final route.

Instance-held-out uses shuffled KFold. Repository-held-out uses GroupKFold in both
levels. Group splits have no repository overlap. Each test task is predicted once,
and aggregate accuracy uses the full per-task denominator rather than an unweighted
mean of unequal group-fold accuracies.

The single-agent comparator is chosen by outer-training accuracy. The oracle is
the observed union of the saved outcomes and is only an upper bound for this fixed
agent pool. It has access to evaluation outcomes and is not a deployable router.

## Published artifacts

Each run saves `summary.json`, `selection.json`, `splits.json`, and
`per-instance.csv`. These contain every outer/inner task split, candidate score,
selected configuration, selected agent, and observed correctness. No new patch
execution occurs. Do not interpret agent names as a controlled model-only study.

The reported positive differences are small and exploratory. Confirm across
additional split seeds and a pinned external task set before claiming an
improvement. Repository-level uncertainty and heterogeneous agent budgets require
care when designing significance tests.

## Older pipeline

`experiments/run_all.py` and its notebook remain available for exploration. They
perform grid comparisons and produce figures but do not implement this nested
selection boundary. Their original paper claims about unsupervised routing,
no labels, and code-specific superiority were unsupported and have been replaced
in the current draft. The router uses labels to select an agent per cluster.
