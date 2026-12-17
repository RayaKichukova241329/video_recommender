"""Evaluation metrics. Every model is scored by these same functions.

recs     : dict  user_id -> list of recommended video_ids, best first
test_rel : DataFrame with columns user_id, video_id, rel (1 or 2), from data.test_relevance
"""
import numpy as np
import pandas as pd


def _relevant_per_user(test_rel: pd.DataFrame) -> dict:
    """user_id -> {video_id: rel}"""
    return {u: dict(zip(g.video_id, g.rel)) for u, g in test_rel.groupby("user_id")}


def recall_at_k(recs: dict, test_rel: pd.DataFrame, k: int = 10) -> float:
    """Per user: (# relevant videos in the top-k) / (# relevant videos). Averaged over users.
    Recall uses yes/no relevance: any rel >= 1 counts."""
    scores = []
    for user, rel in _relevant_per_user(test_rel).items():
        top = recs.get(user, [])[:k]
        hits = sum(1 for v in top if v in rel)
        scores.append(hits / len(rel))
    return float(np.mean(scores))


def ndcg_at_k(recs: dict, test_rel: pd.DataFrame, k: int = 10) -> float:
    """Graded NDCG (Aggarwal 7.5.3): gain = 2^rel - 1, discount = log2(position + 1).
    NDCG = DCG / ideal DCG. Averaged over users."""
    scores = []
    for user, rel in _relevant_per_user(test_rel).items():
        top = recs.get(user, [])[:k]
        dcg = sum((2 ** rel.get(v, 0) - 1) / np.log2(pos + 2) for pos, v in enumerate(top))
        ideal = sorted(rel.values(), reverse=True)[:k]
        idcg = sum((2 ** r - 1) / np.log2(pos + 2) for pos, r in enumerate(ideal))
        scores.append(dcg / idcg)
    return float(np.mean(scores))


def coverage(recs: dict, n_videos: int) -> float:
    """Share of the whole catalogue that appears in at least one recommendation list."""
    shown = {v for lst in recs.values() for v in lst}
    return len(shown) / n_videos


def diversity(recs: dict, videos: pd.DataFrame, k: int = 10) -> float:
    """1 - intra-list similarity, with similarity = 'same category' (1) or not (0).
    Per list: share of video pairs with DIFFERENT categories. Averaged over lists."""
    cat = dict(zip(videos.video_id, videos.category))
    scores = []
    for lst in recs.values():
        cats = [cat[v] for v in lst[:k]]
        n = len(cats)
        if n < 2:
            continue
        pairs = n * (n - 1) / 2
        same = sum(cats[i] == cats[j] for i in range(n) for j in range(i + 1, n))
        scores.append(1 - same / pairs)
    return float(np.mean(scores))


def novelty(recs: dict, train: pd.DataFrame, k: int = 10) -> float:
    """Mean of -log2(popularity), popularity = share of training users who interacted
    with the video. Higher = less well-known videos are recommended."""
    n_users = train.user_id.nunique()
    pop = train.groupby("video_id").user_id.nunique() / n_users
    vals = [-np.log2(pop.get(v, 1 / n_users)) for lst in recs.values() for v in lst[:k]]
    return float(np.mean(vals))


def evaluate(recs: dict, test_rel: pd.DataFrame, videos: pd.DataFrame,
             train: pd.DataFrame, k: int = 10) -> dict:
    """All metrics at once, for the users that are evaluated (users in test_rel)."""
    users = set(test_rel.user_id)
    recs = {u: recs.get(u, []) for u in users}
    return {
        f"Recall@{k}": round(recall_at_k(recs, test_rel, k), 4),
        f"NDCG@{k}": round(ndcg_at_k(recs, test_rel, k), 4),
        "Coverage": round(coverage(recs, len(videos)), 4),
        "Diversity": round(diversity(recs, videos, k), 4),
        "Novelty": round(novelty(recs, train, k), 2),
    }

# ---------------------------------------------------------------------------
# Uncertainty: bootstrap over users
# ---------------------------------------------------------------------------
def per_user_scores(recs: dict, test_rel: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """Recall@k and NDCG@k for every evaluated user separately (index = user_id)."""
    rows = {}
    for user, rel in _relevant_per_user(test_rel).items():
        top = recs.get(user, [])[:k]
        hits = sum(1 for v in top if v in rel)
        dcg = sum((2 ** rel.get(v, 0) - 1) / np.log2(pos + 2) for pos, v in enumerate(top))
        ideal = sorted(rel.values(), reverse=True)[:k]
        idcg = sum((2 ** r - 1) / np.log2(pos + 2) for pos, r in enumerate(ideal))
        rows[user] = {f"Recall@{k}": hits / len(rel), f"NDCG@{k}": dcg / idcg}
    return pd.DataFrame.from_dict(rows, orient="index")


def bootstrap(per_user: dict, metric: str = "NDCG@10", n_boot: int = 1000,
              seed: int = 42, baseline: str | None = None) -> pd.DataFrame:
    """Resample the test users with replacement n_boot times and recompute the mean.
    per_user : model name -> per_user_scores(...) DataFrame (same users for every model)
    Returns the mean and a 95% interval per model. If `baseline` is given, also the
    95% interval of (model - baseline), computed on the SAME resampled users."""
    rng = np.random.default_rng(seed)
    users = next(iter(per_user.values())).index.to_numpy()
    samples = [rng.choice(len(users), size=len(users), replace=True) for _ in range(n_boot)]
    out = {}
    for name, df in per_user.items():
        vals = df.loc[users, metric].to_numpy()
        boots = np.array([vals[idx].mean() for idx in samples])
        row = {"mean": vals.mean(), "low (2.5%)": np.percentile(boots, 2.5),
               "high (97.5%)": np.percentile(boots, 97.5)}
        if baseline is not None and name != baseline:
            base = per_user[baseline].loc[users, metric].to_numpy()
            diffs = np.array([(vals[idx] - base[idx]).mean() for idx in samples])
            row["diff vs " + baseline + " low"] = np.percentile(diffs, 2.5)
            row["diff vs " + baseline + " high"] = np.percentile(diffs, 97.5)
        out[name] = row
    return pd.DataFrame(out).T.round(4)