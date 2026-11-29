# Recommender Systems: Offline Evaluation Pipeline (Parts 1, 2 & 3)

Offline evaluation pipeline for the Recommender Systems course project on the MovieLens 1M dataset (1,000,209 explicit ratings on a 1–5 scale across 6,040 users and 3,706 movies; 4.47% matrix density / 95.53% sparsity).

## Team (Group 18)
- **Raj Pawar (154816580)** — Matrix transformations, similarity/neighborhood logic, Part 3 MMR pipeline & evaluation, GitHub repository deployment, and **Presentation Speaker 1 (Slides 3–4: problem, MMR pipeline, 18-genre setup & metrics)**
- **Suraj Nagdevani (1547889743)** — Temporal split pipeline, dataset profiling, metric modules (`Precision@10`, `Recall@10`, `NDCG@10`, `Coverage@10`), and **Presentation Speaker 2 (Slides 5–6: Pareto frontier & cross-model results)**
- **Himanshu Mahajan (154812678)** — Baselines, evaluation logger (`results.csv` / `part3_results.csv`), report/method documentation, and **Presentation Speaker 3 (Slides 7–9: operating point λ=0.70, slice cost & Gini anomaly)**

## Part 3 Track: Track A — Diversity and Popularity Bias

## Evaluation Protocol
- **Split:** Global temporal 80% / 10% / 10% train / validation / test split (no random split to prevent temporal leakage)
- **Relevance Threshold:** Explicit ratings `r >= 4` treated as positive ground truth
- **Ranking & Filtering:** Full-catalog ranking over unseen items without user/item filtering thresholds; Part 3 re-ranks top-`M` (`M = 150`) candidate items at cutoff `K = 10`

## What Was Implemented

### Part 1 — Data, Protocol & Baselines
- Dataset characterization and long-tail distribution analysis on MovieLens 1M
- Popularity baselines (Most Popular — all-time frequency and positive-only)
- Neighborhood/baseline evaluation and standardized result logging (`RecSys_Part_1.py`)

### Part 2 — Models, Disaggregated Slices & Sparsity Ablation
- **Models (`RecSys_Part-2.py`):**
  - **BPR-MF (Self-Implemented):** Bayesian Personalized Ranking matrix factorization (`d=64`, `lr=0.015`, `reg=0.01`)
  - **User-KNN:** User-based collaborative filtering (`k=50`, cosine similarity)
  - **Content-Based Profile:** Item content profile using movie genres and release year (cosine similarity)
- **Disaggregated Analysis:** User-activity and item-popularity/long-tail slice evaluation (highlighting cold-start / long-tail sparsity effects)
- **Sparsity Ablation:** Training interaction subsampling across 100%, 50%, and 20% regimes comparing BPR-MF and User-KNN

### Part 3 — MMR Re-Ranking & Multi-Objective Trade-Offs (Track A)
- **Post-Processing MMR Pipeline (`RecSys_Part-3.py`):**
  - Candidate pool of top-150 unseen items per user with per-user min-max score normalization to `[0, 1]`
  - Greedy Maximal Marginal Relevance (MMR) top-10 selection using 18-genre binary vectors and pairwise cosine distance (`1 - cos(g_i, g_j)`) across `lambda in {1.0, 0.85, 0.70, 0.50, 0.30, 0.10, 0.0}`
  - Evaluated on both **User-KNN (k=50, Cosine)** and **BPR-MF (d=64, Self-Impl)** across accuracy (`Precision@10`, `Recall@10`, `NDCG@10`), diversity (`ILD@10`), catalog exposure (`Coverage@10`, `Gini@10`), and genre alignment (`Calibration KL@10`)
- **Operating Point & Diagnostics:**
  - Selected `lambda = 0.70` as the Pareto trade-off operating point (for `User-KNN`, `NDCG@10` moves `0.2074 -> 0.2027` while `ILD@10` increases `0.6764 -> 0.7629` and `Calibration KL@10` improves `0.8601 -> 0.6702`)
  - Disaggregated low- vs. high-activity user slice evaluation at `lambda = 0.70` and analysis of persistent aggregate `Gini@10` concentration under pure diversity (`lambda = 0.00`)

## Repository Contents
- `RecSys_Part_1.py` — Part 1 data split, baselines, and evaluation script
- `RecSys_Part-2.py` — Part 2 models (BPR-MF, User-KNN, Content-Based Profile), slice evaluation, and sparsity ablation
- `RecSys_Part-3.py` — Part 3 Track A MMR re-ranking sweep, beyond-accuracy/calibration metrics, user-activity slices, and Pareto frontier plotting
- `results.csv` — 10-column evaluation results log (`group_id`, `part`, `model_name`, `variant_notes`, `k`, `similarity`, `precision_at_10`, `recall_at_10`, `ndcg_at_10`, `coverage`)
- `part3_results.csv` — 14-column Part 3 evaluation & slice log (`group_id`, `part`, `track`, `base_model`, `reranker`, `lambda`, `candidate_pool`, `precision_at_10`, `recall_at_10`, `ndcg_at_10`, `ild_at_10`, `coverage_at_10`, `gini_at_10`, `calibration_kl_at_10`)
- `part3_pareto_frontier.png` — Accuracy–diversity trade-off visualization across `lambda` values
- `Part 3 Presentation — Track A Diversity & Popularity Bias.pptx` — Group 18 Part 3 presentation deck
- `Recommender Systems - Part 2 Cumulative Report.pdf` — Cumulative report for Parts 1 & 2 with Part 3 Track A declared
- `requirements.txt` — Python dependencies

## Running the Pipeline
Execute from the repository root passing the MovieLens 1M directory path (no hardcoded local paths):

```bash
python RecSys_Part-2.py --data-dir /path/to/ml-1m
python RecSys_Part-3.py --data-dir /path/to/ml-1m
