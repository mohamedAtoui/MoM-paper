# MoM (Mixture of Models) — Execution Plan

## Context

**Problem:** No single LLM dominates all coding tasks. Per-instance SWE-bench results show models have complementary strengths — tasks one model fails are often solved by others.

**What we're building:** A complete arxiv-ready paper + codebase that (1) provides the first systematic study of LLM complementarity on real-world software engineering tasks, and (2) demonstrates that unsupervised, training-free routing recovers a substantial fraction of the oracle gap.

**Competitive landscape (critical):**
- **UniRoute (ICLR 2025 Workshop)** — clusters tasks, routes to best model per cluster. Same core mechanism as MoM. BUT: only tested on general QA benchmarks, uses generic text encoder, no coding evaluation.
- **Routesplain (Nov 2025)** — concept-based routing for software tasks. BUT: uses synthetic benchmarks (BigCodeBench), requires manual concept labels, no oracle gap analysis.
- **LLMRouterBench (Jan 2026)** — found "leading routing methods yield similar outcomes." Warns of performance collapse.
- **RouteLLM (ICLR 2025)** — preference-based routing, cost-focused, not coding-specific.

**Our positioning:** MoM is NOT "another router." It is an **empirical study of model complementarity on real-world coding tasks** that also demonstrates practical routing. The core contributions are the analysis + the finding that code-specific embeddings matter for routing — not the routing mechanism itself (which UniRoute established).

**Key differentiators from all prior work:**
1. First routing evaluation on SWE-bench Verified (real GitHub issues)
2. First complementarity analysis across 10+ models on coding tasks
3. Code-specific embeddings vs generic encoders (ablation showing they matter)
4. Training-free, unsupervised — no labels needed (unlike Routesplain)
5. Oracle gap quantification on real-world SE tasks (neither UniRoute nor Routesplain does this)

---

## Phase 1: Project Setup & Data Pipeline

### 1.1 Repository structure
```
MoM-paper/
├── data/
│   ├── raw/                    # SWE-bench experiments repo data (gitignored)
│   ├── processed/              # Cleaned per-instance pass/fail matrix
│   └── embeddings/             # Cached embeddings
├── src/
│   ├── data_loader.py          # Load SWE-bench experiments format → unified matrix
│   ├── embeddings.py           # Compute/cache embeddings (multiple models)
│   ├── clustering.py           # K-means, HDBSCAN, GMM with eval metrics
│   ├── routing.py              # MoM routing logic + all baselines (incl. UniRoute-style)
│   ├── oracle.py               # Oracle analysis + complementarity
│   ├── evaluation.py           # Cross-validation framework + statistics
│   ├── visualization.py        # All figures (UMAP, heatmaps, bar charts)
│   └── utils.py                # Shared utilities
├── experiments/
│   ├── run_all.py              # Master script to reproduce all results
│   ├── config.yaml             # All hyperparameters
│   └── results/                # Saved experiment outputs
├── paper/
│   ├── main.tex                # Main paper
│   ├── references.bib          # Bibliography
│   └── figures/                # Generated figures (PDF/PNG)
├── pyproject.toml              # uv-managed dependencies
└── README.md
```

### 1.1a Torch compatibility note
- macOS x86_64 lacks wheels for torch ≥2.3. Pin `torch==2.2.2` or use PyTorch CPU index.
- Pin Python `>=3.10,<3.13` to avoid llvmlite/umap issues on 3.14.

### 1.2 Data loading (`src/data_loader.py`)
- Parse SWE-bench experiments repo format (prediction logs per model)
- Build unified matrix: rows = instances (~500), columns = models (10+)
- Values: 1 (resolved), 0 (failed)
- Also extract: instance_id, repo, problem_statement, base_commit
- Cache as `data/processed/results_matrix.csv` + `instances.jsonl`

---

## Phase 2: Embeddings

### 2.1 Compute embeddings (`src/embeddings.py`)
Three tiers (ablation is a KEY contribution to show code-specific matters):
- **Generic:** `all-MiniLM-L6-v2` (384d) — represents UniRoute's approach
- **Code-specific:** `microsoft/codebert-base` (768d)
- **Code-specific (advanced):** `microsoft/unixcoder-base` (768d)
- **Baseline:** TF-IDF on problem_statement text

Input: `problem_statement` field from each SWE-bench instance.
Cache to `data/embeddings/{model_name}.npy`.

### 2.2 Embedding quality check
- UMAP visualization colored by repo (sanity check)
- Pairwise cosine similarity distributions per embedding model
- Compare cluster separation quality (silhouette) across embeddings

---

## Phase 3: Core Experiments

### 3.1 Oracle analysis — PRIMARY CONTRIBUTION (`src/oracle.py`)

This is the paper's strongest unique contribution. No routing paper does this on SWE-bench.

- **Global oracle:** union of all models' successes / total instances
- **Best single model:** max accuracy across models
- **Oracle gap:** oracle - best_single (target: ≥10%)
- **Pairwise oracle:** for every pair (A,B), oracle(A,B) — shows marginal value of each model
- **Incremental oracle:** greedily add models by marginal gain — shows diminishing returns curve
- **Per-repo oracle:** oracle gap broken down by repository
- **Failure floor:** instances NO model solves (true difficulty ceiling)

### 3.2 Complementarity matrix — PRIMARY CONTRIBUTION (`src/oracle.py`)

- **Exclusive success counts:** for pair (A,B), count |A solves & B fails| and vice versa
- **Jaccard distance:** 1 - |A∩B| / |A∪B| for each model pair
- **Complementarity heatmap:** visualize orthogonal strengths
- **Venn diagrams:** for top 3-4 models showing overlap/exclusivity
- **Per-repo complementarity:** does complementarity vary by project?

### 3.3 Clustering (`src/clustering.py`)
- Algorithms: K-means, HDBSCAN, GMM
- k values: 3, 5, 10, 15, 20 (not 50 — insufficient samples)
- Evaluation metrics:
  - Silhouette score, Calinski-Harabasz index, Davies-Bouldin index
- **Stability analysis:** 10 runs with different seeds, report Adjusted Rand Index
- Select best (algorithm, k) by silhouette + interpretability

### 3.4 Routing evaluation (`src/routing.py`, `src/evaluation.py`)

**5-fold cross-validation (prevents data leakage):**
```
For each fold:
  1. Split: 400 train / 100 test
  2. On train: embed → cluster → compute per-cluster best model
  3. On test: embed → assign to nearest cluster → route to cluster's best model
  4. Record: accuracy on test fold
Report: mean ± std across 5 folds
```

**Baselines (comprehensive):**
| Baseline | Description | Why include |
|----------|-------------|-------------|
| Always-best | Always pick single best model | Lower bound for routing value |
| Random | Uniform random model selection | Sanity check |
| Oracle | Perfect routing | Upper bound |
| Frequency-weighted | Sample model proportional to overall accuracy | Naive probabilistic |
| Repo-based | Best model per repository | Metadata-only baseline |
| UniRoute-style | Generic embedding (MiniLM) + K-means | Direct comparison to UniRoute |

**MoM variants:**
- MoM with CodeBERT/UniXcoder (code-specific — our main claim)
- MoM-KMeans, MoM-HDBSCAN, MoM-GMM
- MoM at different k values

**Key comparison:** MoM (code-specific embedding) vs UniRoute-style (generic embedding) — this is the experiment that proves code-specific embeddings matter for code task routing.

### 3.5 Ablation studies
| Ablation | What varies | What's fixed | Purpose |
|----------|------------|--------------|---------|
| Embedding model | MiniLM vs CodeBERT vs UniXcoder vs TF-IDF | K-means, k=10 | Core claim: code embeddings > generic |
| Clustering algo | K-means vs HDBSCAN vs GMM | Best embedding, k=10 | Sensitivity |
| Number of clusters | k = 3, 5, 10, 15, 20 | Best embedding + algo | Sweet spot |
| Metadata only | Repo + language features | No embeddings | Is embedding needed at all? |

### 3.6 Statistical testing
- McNemar's test for pairwise routing comparisons
- Bootstrap 95% CIs (1000 resamples)
- Effect size (Cohen's h for proportions)
- Report: absolute improvement, CI, p-value, effect size per comparison

### 3.7 Cluster interpretability analysis
- For each cluster: show 3-5 representative issue titles
- Compute: average issue length, repo distribution, language distribution per cluster
- Compare to Routesplain's manual concepts — do unsupervised clusters align with intuitive categories?
- UMAP visualization colored by cluster with example annotations

### 3.8 Error analysis
- Which instances does MoM route to the WRONG model?
- Pattern: are errors from bad cluster assignment or bad per-cluster model estimate?
- Qualitative examples (3-5 representative failures + successes)

---

## Phase 4: Visualizations (`src/visualization.py`)

| Figure | Description | Section |
|--------|-------------|---------|
| Fig 1 | Incremental oracle curve (models added greedily) | Introduction/Oracle |
| Fig 2 | Complementarity heatmap (models × models) | Oracle analysis |
| Fig 3 | Venn diagram of top 3-4 models' success sets | Oracle analysis |
| Fig 4 | UMAP of task embeddings (CodeBERT) colored by cluster | Clustering |
| Fig 5 | Per-cluster model accuracy heatmap | Routing |
| Fig 6 | Routing performance comparison bar chart (MoM vs all baselines) | Results |
| Fig 7 | Performance vs k (sensitivity curve) | Ablation |
| Fig 8 | Code-specific vs generic embedding routing (key result) | Ablation |

| Table | Content |
|-------|---------|
| Table 1 | Per-model SWE-bench accuracy + oracle |
| Table 2 | Complementarity: exclusive success counts per model pair |
| Table 3 | Routing results: MoM vs baselines (mean ± std, CI, p-value) |
| Table 4 | Ablation: embedding × clustering × k |
| Table 5 | Cluster interpretability: examples + statistics per cluster |

---

## Phase 5: Paper Writing (`paper/`)

### Reframed structure (8-10 pages)

**Title:** "Mixture of Models: Complementarity-Driven LLM Routing for Software Engineering Tasks"

1. **Abstract** — Refine existing draft with actual numbers
2. **Introduction** (1.5p)
   - Open with: "No single model dominates SWE-bench" + oracle gap number
   - Motivate: complementarity is real and exploitable
   - Contributions: (1) first complementarity study on real coding tasks, (2) code-specific embeddings improve routing, (3) training-free routing recovers X% of oracle gap
3. **Related Work** (1p)
   - LLM routing: RouteLLM, UniRoute, GraphRouter, EmbedLLM, FrugalGPT
   - Code-specific: Routesplain, Wisdom & Delusion of Ensembles
   - Benchmark: SWE-bench
   - Position: "UniRoute established task-clustering for routing; we specialize to coding with code-aware embeddings and provide the first empirical complementarity study on SWE-bench"
4. **Method** (2p)
   - Pipeline: embed → cluster → profile → route
   - Cross-validation design
   - Baselines including UniRoute-style
5. **Experimental Setup** (1p)
   - SWE-bench Verified, 10+ models, metrics, statistical tests
6. **Results** (2.5p)
   - RQ1: Oracle gap + complementarity (Figs 1-3, Tables 1-2)
   - RQ2: Cluster interpretability (Fig 4, Table 5)
   - RQ3: Routing performance (Fig 6, Table 3)
   - RQ4: Code-specific vs generic embeddings (Fig 8, key ablation)
   - RQ5: Sensitivity analysis (Fig 7, Table 4)
   - Error analysis
7. **Discussion** (0.5p)
   - Limitations: 500 instances, memorization concerns (cite SWE-bench Illusion), clusters not as interpretable as Routesplain concepts
   - Practical implications: when to route vs use single model
8. **Conclusion** (0.5p)

### Key references (must cite)
- UniRoute (ICLR 2025 Workshop) — directly comparable, task clustering
- RouteLLM (ICLR 2025) — preference-based routing
- Routesplain (2025) — code-specific, supervised concepts
- EmbedLLM (ICLR 2025) — model embeddings for routing
- GraphRouter (ICLR 2025) — graph-based routing
- LLMRouterBench (2026) — benchmark showing routing convergence
- FrugalGPT (2023) — cascading LLMs
- LLM-Blender (ACL 2023) — ensemble approach
- Wisdom & Delusion of Ensembles (2025) — code model complementarity
- SWE-bench (ICLR 2024) — benchmark
- SWE-bench Illusion (2025) — memorization (limitations)

---

## Phase 6: Implementation Order

| Step | Task | Est. | Dependencies |
|------|------|------|--------------|
| 1 | Project setup + `requirements.txt` | 30min | None |
| 2 | `data_loader.py` — load & validate data | 2h | Step 1 |
| 3 | `oracle.py` — oracle + complementarity analysis | 3h | Step 2 |
| 4 | `embeddings.py` — compute all embeddings | 2h | Step 2 |
| 5 | `clustering.py` — clustering + stability | 3h | Step 4 |
| 6 | `routing.py` + `evaluation.py` — routing with CV | 4h | Steps 3, 5 |
| 7 | `visualization.py` — all figures | 3h | Steps 3, 5, 6 |
| 8 | `run_all.py` + `config.yaml` | 1h | Steps 2-7 |
| 9 | Paper LaTeX — write full paper | 8h | Steps 7, 8 |
| 10 | Final polish — abstract, figures, bib | 2h | Step 9 |

---

## Verification Plan

1. **Data integrity:** Loaded matrix matches known aggregate leaderboard scores
2. **Oracle sanity:** Oracle ≥ best single model (always)
3. **CV correctness:** Assert test fold instances never in train fold
4. **Baseline sanity:** Random ≈ average model accuracy (±2%)
5. **UniRoute comparison:** MoM with MiniLM ≈ UniRoute approach (sanity)
6. **Reproducibility:** `run_all.py` with seed=42 produces identical outputs
7. **Figure quality:** All figures 300+ DPI, readable at column width
8. **Paper:** `pdflatex main.tex` compiles clean, no orphan references

---

## Key Design Decisions

- **Name:** MoM (Mixture of Models)
- **Positioning:** Empirical complementarity study + code-specific routing, NOT "another routing paper"
- **CV:** 5-fold to prevent leakage and maximize power on ~500 instances
- **k range:** 3-20 only (not 50)
- **Statistics:** McNemar's test + bootstrap CIs
- **Critical experiment:** Code-specific (CodeBERT/UniXcoder) vs generic (MiniLM) embedding routing — this is the experiment that differentiates from UniRoute
- **Baselines must include:** UniRoute-style (generic embedding + K-means) and repo-based (metadata-only)
- **Acknowledge honestly:** routing mechanism is not novel (UniRoute), our contribution is the coding-specific application, complementarity analysis, and code-embedding ablation
