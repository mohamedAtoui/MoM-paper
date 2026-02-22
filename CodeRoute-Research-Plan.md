# CodeRoute: LLM Routing for Coding Tasks

## Overview

**Goal**: Route coding tasks to the best-performing LLM using unsupervised clustering.

**Key Insight**: No single model dominates on coding tasks—models have complementary strengths that routing can exploit.

**Timeline**: 3-6 months | **Benchmark**: SWE-bench Verified

---

## Contributions

1. **Oracle gap analysis** — Quantify theoretical ceiling for routing
2. **Complementarity proof** — Show models have orthogonal strengths
3. **Unsupervised task discovery** — Clusters emerge from embeddings (no manual labels)
4. **Real-world evaluation** — Actual GitHub issues, not synthetic benchmarks

---

## Research Questions

| RQ | Question |
|----|----------|
| 1 | How complementary are LLM capabilities? |
| 2 | Can clustering discover meaningful task types? |
| 3 | How close can routing get to oracle performance? |
| 4 | What factors drive model specialization? |

---

## Method

```
Issue Text → Embedding → Clustering → Per-cluster Model Accuracy → Route to Best Model
```

- **Embedding**: Sentence transformers (all-MiniLM-L6-v2, CodeBERT)
- **Clustering**: K-means, HDBSCAN, GMM (vary k = 5, 10, 20, 50)
- **Routing**: Assign task to cluster, select best model for that cluster

---

## Experiments

| # | Experiment | Goal |
|---|------------|------|
| 1 | Oracle Analysis | Upper bound = union of all models' successes |
| 2 | Complementarity Matrix | Heatmap of pairwise model differences |
| 3 | Cluster Interpretability | Analyze what each cluster represents |
| 4 | Routing Performance | Compare CodeRoute vs baselines |
| 5 | Ablations | Embedding, clustering algorithm, k values |
| 6 | Error Analysis | Why routing fails |

**Baselines**: Always-best, Random, Oracle

---

## Models (10+)

- **Frontier**: Claude Opus 4.5, Sonnet 4.5, GPT-4o, Gemini 3 Pro
- **Mid-tier**: Claude Haiku, GPT-4o-mini, Gemini Flash
- **Open-source**: DeepSeek Coder, CodeLlama, Qwen2-Coder

---

## vs. Prior Work

| | Routesplain | CodeRoute |
|--|-------------|-----------|
| Method | Supervised concepts | Unsupervised clustering |
| Benchmark | Synthetic | Real-world (SWE-bench) |
| Unique | — | Oracle analysis, complementarity |

---

## Paper Structure (10 pages)

1. Introduction (1p)
2. Background (1p)
3. Method (2p)
4. Setup (1p)
5. Results (3p)
6. Discussion + Related Work + Conclusion (2p)

**Key Figures**: Complementarity heatmap, Oracle gap bar chart, UMAP clusters, Performance vs k

---

## Success Criteria

- Oracle gap ≥ 10%
- CodeRoute recovers ≥ 50% of gap
- Clusters are interpretable

---

## Venues

ICSE, FSE, EMNLP, NeurIPS, ICLR

---

*Nordlys Labs | January 2026*


## Abstract:


No single large language model is the best at everything. Analysis of per-task results on software engineering benchmarks reveals that models have         
complementary strengths, tasks that one model fails are often solved by others, and vice versa. The ceiling for a system that selects the optimal model   
per-task is significantly higher than any individual model's performance. We present a Mixture of Models (MoM) framework that dynamically selects the      
optimal LLM for each coding task rather than routing all requests to a single model. MoM operates in three stages: semantic clustering of problems,        
learning per-cluster model performance, and inference-time routing. Problem descriptions are embedded into dense vector representations where problems with
similar underlying structure cluster together, even if they use different surface-level terminology. Using evaluation data, we profile each model's       
success rate within each cluster, revealing significant performance variance, each model has distinct strengths and weaknesses that manifest consistently 
within semantic clusters. At inference time, a new problem is embedded, assigned to its nearest cluster, and routed to the model with the highest          
historical success rate for that cluster. We evaluate MoM on SWE-bench Verified, a benchmark of real-world GitHub issues, and demonstrate that lightweight,
training-free routing recovers a substantial fraction of the oracle performance gap, exceeding single-model baselines. Our analysis further provides an   
oracle gap quantification, a complementarity proof across frontier models, and evidence that unsupervised clustering discovers interpretable task          
categories without manual labeling.                                                                                                                        
                                    