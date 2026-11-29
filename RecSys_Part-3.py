import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# 1. Data Loading & Global Temporal Split (80% Train / 10% Val / 10% Test)
# ---------------------------------------------------------------------------

MOVIELENS_18_GENRES = [
    "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical",
    "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"
]


def load_movielens_1m(data_dir: str):
    ratings_path = os.path.join(data_dir, "ratings.dat")
    movies_path = os.path.join(data_dir, "movies.dat")

    ratings = pd.read_csv(
        ratings_path,
        sep="::",
        engine="python",
        names=["user_raw", "item_raw", "rating", "timestamp"],
        encoding="latin-1",
    )
    movies = pd.read_csv(
        movies_path,
        sep="::",
        engine="python",
        names=["item_raw", "title", "genres"],
        encoding="latin-1",
    )

    ratings = ratings.sort_values("timestamp").reset_index(drop=True)
    n_total = len(ratings)
    train_end = int(0.8 * n_total)
    val_end = int(0.9 * n_total)

    train_df = ratings.iloc[:train_end].copy()
    val_df = ratings.iloc[train_end:val_end].copy()
    test_df = ratings.iloc[val_end:].copy()

    # Map users & items from train (and include any unseen items from movies.dat)
    unique_users = np.sort(train_df["user_raw"].unique())
    unique_items = np.sort(movies["item_raw"].unique())

    user_to_idx = {u: i for i, u in enumerate(unique_users)}
    item_to_idx = {it: i for i, it in enumerate(unique_items)}

    for df in (train_df, val_df, test_df):
        df["u_idx"] = df["user_raw"].map(user_to_idx)
        df["i_idx"] = df["item_raw"].map(item_to_idx)
        df.dropna(subset=["u_idx", "i_idx"], inplace=True)
        df["u_idx"] = df["u_idx"].astype(int)
        df["i_idx"] = df["i_idx"].astype(int)

    movies["i_idx"] = movies["item_raw"].map(item_to_idx)
    movies.dropna(subset=["i_idx"], inplace=True)
    movies["i_idx"] = movies["i_idx"].astype(int)

    return train_df, val_df, test_df, movies, len(unique_users), len(unique_items)


def build_genre_representation(movies_df: pd.DataFrame, n_items: int):
    """
    Returns:
      G_bin:  (n_items, 18) binary multi-hot matrix
      G_norm: (n_items, 18) L2-normalized matrix for cosine similarity/distance
    """
    genre_to_col = {g: idx for idx, g in enumerate(MOVIELENS_18_GENRES)}
    G_bin = np.zeros((n_items, len(MOVIELENS_18_GENRES)), dtype=np.float32)

    for row in movies_df.itertuples():
        for g in str(row.genres).split("|"):
            if g in genre_to_col:
                G_bin[row.i_idx, genre_to_col[g]] = 1.0

    norms = np.linalg.norm(G_bin, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0, 1.0, norms)
    G_norm = G_bin / safe_norms
    return G_bin, G_norm


# ---------------------------------------------------------------------------
# 2. Base Models: User-KNN (k=50, Cosine) & BPR-MF (d=64)
# ---------------------------------------------------------------------------

def score_user_knn_all(train_df: pd.DataFrame, n_users: int, n_items: int, k: int = 50):
    """Computes full user-item score matrix using cosine user-KNN over training interactions."""
    R = csr_matrix(
        (train_df["rating"].values.astype(np.float32), (train_df["u_idx"].values, train_df["i_idx"].values)),
        shape=(n_users, n_items),
    )
    sim = cosine_similarity(R, dense_output=True)
    np.fill_diagonal(sim, 0.0)

    # Keep top-k positive/most similar neighbors per user
    scores = np.zeros((n_users, n_items), dtype=np.float32)
    R_dense = R.toarray()
    for u in range(n_users):
        neighbor_idx = np.argsort(-sim[u])[:k]
        w = np.maximum(sim[u, neighbor_idx], 0.0)
        denom = w.sum()
        if denom > 0:
            scores[u] = (w @ R_dense[neighbor_idx]) / denom
    return scores


def train_bpr_mf(
    train_df: pd.DataFrame,
    n_users: int,
    n_items: int,
    d: int = 64,
    lr: float = 0.015,
    reg: float = 0.01,
    n_epochs: int = 15,
    n_samples_per_epoch: int = 200_000,
    seed: int = 42,
):
    """Self-implemented BPR-MF returning full user-item prediction scores (U @ V.T)."""
    rng = np.random.default_rng(seed)
    U = rng.normal(0.0, 0.05, size=(n_users, d)).astype(np.float32)
    V = rng.normal(0.0, 0.05, size=(n_items, d)).astype(np.float32)

    pos_df = train_df[train_df["rating"] >= 4.0]
    user_pos_items = [
        grp["i_idx"].unique() for _, grp in pos_df.groupby("u_idx")
    ]
    active_users = np.array([u for u, items in enumerate(user_pos_items) if len(items) > 0], dtype=int)

    for _ in range(n_epochs):
        sampled_u = rng.choice(active_users, size=n_samples_per_epoch, replace=True)
        for u in sampled_u:
            pos_list = user_pos_items[u]
            i = int(pos_list[rng.integers(0, len(pos_list))])
            j = int(rng.integers(0, n_items))
            if j == i:
                j = (j + 1) % n_items

            x_uij = float(np.dot(U[u], V[i]) - np.dot(U[u], V[j]))
            # sigmoid(-x_uij) = 1 / (1 + exp(x_uij))
            grad_coeff = 1.0 / (1.0 + np.exp(np.clip(x_uij, -30.0, 30.0)))

            u_vec = U[u]
            v_i = V[i]
            v_j = V[j]

            U[u] = u_vec + lr * (grad_coeff * (v_i - v_j) - reg * u_vec)
            V[i] = v_i + lr * (grad_coeff * u_vec - reg * v_i)
            V[j] = v_j + lr * (-grad_coeff * u_vec - reg * v_j)

    return U @ V.T


# ---------------------------------------------------------------------------
# 3. MMR Re-Ranker (Track A: Diversity & Popularity Bias)
# ---------------------------------------------------------------------------

def mmr_rerank_all_users(
    base_scores: np.ndarray,
    train_seen_matrix: np.ndarray,
    G_norm: np.ndarray,
    lam: float,
    top_k: int = 10,
    candidate_pool_size: int = 150,
):
    """
    Re-ranks unseen candidate items per user using Maximal Marginal Relevance (MMR):
      MMR(i) = lam * rel_norm(u, i) - (1 - lam) * max_{j in S_u} cos_sim(g_i, g_j)
    where cos_sim(g_i, g_j) = g_i_norm . g_j_norm and cosine distance = 1 - cos_sim.
    """
    n_users, _ = base_scores.shape
    recs = np.zeros((n_users, top_k), dtype=int)

    for u in range(n_users):
        scores_u = base_scores[u].copy()
        scores_u[train_seen_matrix[u]] = -np.inf

        pool_size = min(candidate_pool_size, len(scores_u))
        cand_items = np.argpartition(-scores_u, pool_size - 1)[:pool_size]
        cand_items = cand_items[np.argsort(-scores_u[cand_items])]
        cand_scores = scores_u[cand_items]

        if np.isclose(lam, 1.0):
            recs[u] = cand_items[:top_k]
            continue

        s_min, s_max = float(cand_scores.min()), float(cand_scores.max())
        if np.isfinite(s_max - s_min) and (s_max - s_min) > 1e-12:
            rel = (cand_scores - s_min) / (s_max - s_min)
        else:
            rel = np.ones_like(cand_scores, dtype=np.float32)

        G_cand = G_norm[cand_items]
        cos_sim_mat = G_cand @ G_cand.T  # (M, M) in [0, 1] for non-negative genre vectors

        selected = [int(np.argmax(rel))]
        available = np.ones(len(cand_items), dtype=bool)
        available[selected[0]] = False

        while len(selected) < top_k and np.any(available):
            max_sim = cos_sim_mat[:, selected].max(axis=1)
            mmr_val = lam * rel - (1.0 - lam) * max_sim
            mmr_val[~available] = -np.inf
            nxt = int(np.argmax(mmr_val))
            selected.append(nxt)
            available[nxt] = False

        recs[u] = cand_items[selected]

    return recs


# ---------------------------------------------------------------------------
# 4. Accuracy & Beyond-Accuracy Metrics at K=10
# ---------------------------------------------------------------------------

def compute_all_metrics(
    recs: np.ndarray,
    eval_users: np.ndarray,
    user_pos_test: dict,
    G_bin: np.ndarray,
    G_norm: np.ndarray,
    user_hist_genre_dist: dict,
    k: int = 10,
    smooth_alpha: float = 0.01,
):
    n_items = G_bin.shape[0]
    precisions, recalls, ndcgs, ilds, cal_kls = [], [], [], [], []
    item_exposure = np.zeros(n_items, dtype=np.float64)

    discounts = 1.0 / np.log2(np.arange(2, k + 2))

    for u in eval_users:
        rec_u = recs[u, :k]
        for it in rec_u:
            item_exposure[it] += 1.0

        # Intra-List Diversity (ILD@K) using cosine distance = 1 - cos_sim over 18-genre vectors
        G_u = G_norm[rec_u]
        sim_u = G_u @ G_u.T
        dist_u = 1.0 - sim_u
        triu_idx = np.triu_indices(len(rec_u), k=1)
        if len(triu_idx[0]) > 0:
            ilds.append(float(np.mean(dist_u[triu_idx])))

        # Calibration Error (KL divergence between user historical genre dist p and rec genre dist q)
        if u in user_hist_genre_dist:
            p = user_hist_genre_dist[u]
            rec_genre_counts = G_bin[rec_u].sum(axis=0)
            total_g = rec_genre_counts.sum()
            if total_g > 0:
                q_raw = rec_genre_counts / total_g
            else:
                q_raw = np.full(len(p), 1.0 / len(p), dtype=np.float64)
            q_smooth = (1.0 - smooth_alpha) * q_raw + smooth_alpha * p
            mask = p > 0
            kl = float(np.sum(p[mask] * np.log(p[mask] / np.maximum(q_smooth[mask], 1e-12))))
            cal_kls.append(kl)

        # Accuracy metrics against relevant test items (rating >= 4)
        rel_set = user_pos_test.get(u, set())
        if len(rel_set) > 0:
            hits = np.array([1.0 if it in rel_set else 0.0 for it in rec_u], dtype=np.float64)
            precisions.append(float(hits.sum() / k))
            recalls.append(float(hits.sum() / len(rel_set)))

            dcg = float(np.sum(hits * discounts))
            ideal_hits = np.ones(min(len(rel_set), k), dtype=np.float64)
            idcg = float(np.sum(ideal_hits * discounts[: len(ideal_hits)]))
            ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    # Catalogue Coverage@K
    coverage = float(np.sum(item_exposure > 0) / n_items)

    # Gini Index@K across all catalog items
    sorted_exp = np.sort(item_exposure)
    n = len(sorted_exp)
    total_exp = sorted_exp.sum()
    if total_exp > 0:
        idx_weights = (2.0 * np.arange(1, n + 1) - n - 1.0)
        gini = float(np.sum(idx_weights * sorted_exp) / (n * total_exp))
    else:
        gini = 0.0

    return {
        "precision_at_10": float(np.mean(precisions)) if precisions else 0.0,
        "recall_at_10": float(np.mean(recalls)) if recalls else 0.0,
        "ndcg_at_10": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "ild_at_10": float(np.mean(ilds)) if ilds else 0.0,
        "coverage_at_10": coverage,
        "gini_at_10": gini,
        "calibration_kl_at_10": float(np.mean(cal_kls)) if cal_kls else 0.0,
    }


# ---------------------------------------------------------------------------
# 5. Main Execution, Slice Check & Plotting
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Part 3 Track A (MMR Diversity) Evaluation")
    parser.add_argument("--data-dir", type=str, required=True, help="Path to ml-1m directory")
    parser.add_argument("--output-csv", type=str, default="part3_results.csv", help="Output CSV path")
    parser.add_argument("--plot-path", type=str, default="part3_pareto_frontier.png", help="Plot output path")
    parser.add_argument("--lambdas", type=float, nargs="+", default=[1.0, 0.85, 0.70, 0.50, 0.30, 0.10, 0.0])
    parser.add_argument("--candidate-pool", type=int, default=150)
    args = parser.parse_args()

    train_df, _, test_df, movies_df, n_users, n_items = load_movielens_1m(args.data_dir)
    G_bin, G_norm = build_genre_representation(movies_df, n_items)

    train_seen = np.zeros((n_users, n_items), dtype=bool)
    train_seen[train_df["u_idx"].values, train_df["i_idx"].values] = True

    # Historical positive genre distribution per user from train (rating >= 4)
    pos_train = train_df[train_df["rating"] >= 4.0]
    user_hist_genre_dist = {}
    for u, grp in pos_train.groupby("u_idx"):
        g_counts = G_bin[grp["i_idx"].values].sum(axis=0)
        if g_counts.sum() > 0:
            user_hist_genre_dist[int(u)] = g_counts / g_counts.sum()

    # Relevant test items per user (rating >= 4)
    pos_test = test_df[test_df["rating"] >= 4.0]
    user_pos_test = {
        int(u): set(grp["i_idx"].values) for u, grp in pos_test.groupby("u_idx")
    }
    eval_users = np.array(sorted(user_pos_test.keys()), dtype=int)

    # User activity slices (median split on training interactions)
    user_counts = train_df.groupby("u_idx").size().reindex(range(n_users), fill_value=0)
    med_u = user_counts[eval_users].median()
    low_act_users = eval_users[user_counts[eval_users].values <= med_u]
    high_act_users = eval_users[user_counts[eval_users].values > med_u]

    print("Computing base scores for User-KNN (k=50) and BPR-MF (d=64)...")
    base_models = {
        "User-KNN (k=50, Cosine)": score_user_knn_all(train_df, n_users, n_items, k=50),
        "BPR-MF (d=64, Self-Impl)": train_bpr_mf(train_df, n_users, n_items, d=64),
    }

    rows = []
    frontier_data = {}

    for model_label, base_scores in base_models.items():
        model_sweep = []
        for lam in args.lambdas:
            recs = mmr_rerank_all_users(
                base_scores=base_scores,
                train_seen_matrix=train_seen,
                G_norm=G_norm,
                lam=float(lam),
                top_k=10,
                candidate_pool_size=args.candidate_pool,
            )
            metrics = compute_all_metrics(
                recs=recs,
                eval_users=eval_users,
                user_pos_test=user_pos_test,
                G_bin=G_bin,
                G_norm=G_norm,
                user_hist_genre_dist=user_hist_genre_dist,
                k=10,
            )
            row = {
                "group_id": 18,
                "part": "Part 3",
                "track": "Track A",
                "base_model": model_label,
                "reranker": "MMR",
                "lambda": float(lam),
                "candidate_pool": args.candidate_pool,
                **metrics,
            }
            rows.append(row)
            model_sweep.append(row)

            # Log user-activity slices at lambda=0.70 (or closest value)
            if np.isclose(lam, 0.70):
                for slice_name, u_slice in [("Low-Activity Users", low_act_users), ("High-Activity Users", high_act_users)]:
                    s_metrics = compute_all_metrics(
                        recs=recs,
                        eval_users=u_slice,
                        user_pos_test=user_pos_test,
                        G_bin=G_bin,
                        G_norm=G_norm,
                        user_hist_genre_dist=user_hist_genre_dist,
                        k=10,
                    )
                    rows.append({
                        "group_id": 18,
                        "part": "Part 3",
                        "track": "Track A",
                        "base_model": model_label,
                        "reranker": f"MMR [Slice: {slice_name}]",
                        "lambda": float(lam),
                        "candidate_pool": args.candidate_pool,
                        **s_metrics,
                    })

        frontier_data[model_label] = pd.DataFrame(model_sweep)

    results_df = pd.DataFrame(rows)
    results_df.to_csv(args.output_csv, index=False)
    print(f"Saved results to {args.output_csv}")
    print(results_df[results_df["reranker"] == "MMR"].to_string(index=False))

    # Plot Accuracy-Diversity Pareto Frontier (NDCG@10 vs ILD@10 & Gini@10)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for label, df_m in frontier_data.items():
        axes[0].plot(df_m["ild_at_10"], df_m["ndcg_at_10"], marker="o", label=label)
        for _, r in df_m.iterrows():
            axes[0].annotate(f"λ={r['lambda']:.2f}", (r["ild_at_10"], r["ndcg_at_10"]), fontsize=8, xytext=(4, 4), textcoords="offset points")

        axes[1].plot(df_m["gini_at_10"], df_m["ndcg_at_10"], marker="s", label=label)
        for _, r in df_m.iterrows():
            axes[1].annotate(f"λ={r['lambda']:.2f}", (r["gini_at_10"], r["ndcg_at_10"]), fontsize=8, xytext=(4, 4), textcoords="offset points")

    axes[0].set_title("NDCG@10 vs. Intra-List Diversity (ILD@10)")
    axes[0].set_xlabel("ILD@10 (Cosine Distance, 18 Genres)")
    axes[0].set_ylabel("NDCG@10")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("NDCG@10 vs. Exposure Inequality (Gini@10)")
    axes[1].set_xlabel("Gini@10 (Lower = More Balanced Exposure)")
    axes[1].set_ylabel("NDCG@10")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(args.plot_path, dpi=200)
    print(f"Saved Pareto plot to {args.plot_path}")


if __name__ == "__main__":
    main()