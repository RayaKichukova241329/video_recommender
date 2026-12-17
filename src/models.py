"""Recommendation models. Every model returns: dict user_id -> list of k video_ids, best first."""
import numpy as np
import pandas as pd

from src.data import relevance


def seen_videos(train: pd.DataFrame) -> dict:
    """user_id -> set of videos the user already interacted with (D3: never recommend these)."""
    return train.groupby("user_id")["video_id"].apply(set).to_dict()


def popularity_scores(train: pd.DataFrame, since: str | None = None,
                      relevant_only: bool = False) -> pd.Series:
    """Popularity per video, highest first.
    since         : only count interactions on/after this date (e.g. "2025-10-01" = trending in October)
    relevant_only : count distinct users who found the video relevant (D1 rule)
                    instead of all interactions
    """
    df = train
    if since is not None:
        df = df[df["interaction_timestamp"] >= pd.Timestamp(since)]
    if relevant_only:
        df = df[relevance(df) >= 1]
        scores = df.groupby("video_id")["user_id"].nunique()
    else:
        scores = df.groupby("video_id").size()
    return scores.sort_index().sort_values(ascending=False, kind="mergesort")


def recommend_popular(users, train: pd.DataFrame, k: int = 10, **pop_kwargs) -> dict:
    """Same popularity ranking for everyone, minus the videos each user has already seen."""
    ranking = list(popularity_scores(train, **pop_kwargs).index)
    seen = seen_videos(train)
    recs = {}
    for u in users:
        s = seen.get(u, set())
        recs[u] = [v for v in ranking if v not in s][:k]
    return recs


def recommend_random(users, train: pd.DataFrame, videos: pd.DataFrame,
                     k: int = 10, seed: int = 42) -> dict:
    """Random unseen videos per user: the 'no intelligence at all' reference point."""
    rng = np.random.default_rng(seed)
    all_videos = videos["video_id"].to_numpy()
    seen = seen_videos(train)
    recs = {}
    for u in users:
        s = seen.get(u, set())
        candidates = [v for v in all_videos if v not in s]
        recs[u] = list(rng.choice(candidates, size=k, replace=False))
    return recs

# ---------------------------------------------------------------------------
# ALS retrieval (D5: confidence weights)
# ---------------------------------------------------------------------------
import scipy.sparse as sp
from implicit.als import AlternatingLeastSquares

W_LIKE, W_SHARE, W_COMMENT = 2.0, 1.5, 1.0


def pair_weights(train: pd.DataFrame) -> pd.DataFrame:
    """D5: one row per (user, video) pair with the summed interaction score.
    Per interaction: completion_rate (0 for a skip) + 2*liked + 1.5*shared + 1*commented.
    Summing over interactions makes rewatches count more. Skip-only pairs (score 0) are dropped."""
    skip = train["interaction_type"].eq("skip")
    score = (np.where(skip, 0.0, train["completion_rate"])
             + W_LIKE * train["liked"] + W_SHARE * train["shared"] + W_COMMENT * train["commented"])
    pairs = (train.assign(score=score)
                  .groupby(["user_id", "video_id"], as_index=False)["score"].sum())
    return pairs[pairs["score"] > 0].reset_index(drop=True)


class ALSRetriever:
    """Candidate generation with implicit ALS (Hu, Koren & Volinsky 2008).
    Confidence of a pair = 1 + alpha * pair score; unseen pairs have confidence 1 and preference 0."""

    def __init__(self, factors=32, alpha=5.0, regularization=0.05, iterations=20, seed=42):
        self.model = AlternatingLeastSquares(factors=factors, alpha=alpha,
                                             regularization=regularization,
                                             iterations=iterations, random_state=seed,
                                             num_threads=1)

    def fit(self, train: pd.DataFrame, videos: pd.DataFrame):
        pairs = pair_weights(train)
        self.users = sorted(train["user_id"].unique())
        self.videos = sorted(videos["video_id"])
        self.uix = {u: i for i, u in enumerate(self.users)}
        vix = {v: i for i, v in enumerate(self.videos)}
        matrix = sp.csr_matrix(
            (pairs["score"].to_numpy(np.float32),
             (pairs["user_id"].map(self.uix), pairs["video_id"].map(vix))),
            shape=(len(self.users), len(self.videos)))
        self.model.fit(matrix, show_progress=False)
        self.seen = seen_videos(train)
        self.popular = list(popularity_scores(train).index)  # fallback for cold-start users
        return self

    def scores(self, user) -> pd.Series:
        """ALS score (user embedding · video embedding) for every video."""
        s = self.model.item_factors @ self.model.user_factors[self.uix[user]]
        return pd.Series(s, index=self.videos)

    def candidates(self, users, n: int = 100) -> dict:
        """Top-n unseen videos per user. Cold-start users get the popularity list."""
        out = {}
        for u in users:
            seen = self.seen.get(u, set())
            if u in self.uix:
                ranked = self.scores(u).sort_values(ascending=False, kind="mergesort").index
            else:
                ranked = self.popular
            out[u] = [v for v in ranked if v not in seen][:n]
        return out

# ---------------------------------------------------------------------------
# Reordering (D7): category cap
# ---------------------------------------------------------------------------
def reorder_category_cap(ranked: dict, videos: pd.DataFrame, cap: int, k: int = 10) -> dict:
    """Walk down each user's ranked list and take a video only if its category has fewer
    than `cap` videos in the list so far. If the list runs out before k, fill up with the
    skipped videos in their original order (so every user always gets k videos)."""
    cat = dict(zip(videos.video_id, videos.category))
    out = {}
    for u, lst in ranked.items():
        picked, skipped, counts = [], [], {}
        for v in lst:
            if len(picked) == k:
                break
            c = cat[v]
            if counts.get(c, 0) < cap:
                picked.append(v)
                counts[c] = counts.get(c, 0) + 1
            else:
                skipped.append(v)
        picked += skipped[: k - len(picked)]
        out[u] = picked
    return out

# ---------------------------------------------------------------------------
# Comparison model 1 (D8): item-based kNN (Sarwar et al. 2001) - memory-based CF
# ---------------------------------------------------------------------------
from sklearn.metrics.pairwise import cosine_similarity


class ItemKNN:
    """Two videos are similar if the same users engaged with both (cosine similarity of
    their columns in the user x video table). A video's score for a user = sum over the
    videos she engaged with of (her pair score x similarity), using only each video's
    `neighbours` most similar videos. Nothing is learned: it is direct computation."""

    def __init__(self, neighbours: int = 50):
        self.neighbours = neighbours

    def fit(self, train: pd.DataFrame, videos: pd.DataFrame):
        pairs = pair_weights(train)                      # same input as ALS (D5), for a fair comparison
        self.users = sorted(train["user_id"].unique())
        self.videos = sorted(videos["video_id"])
        self.uix = {u: i for i, u in enumerate(self.users)}
        vix = {v: i for i, v in enumerate(self.videos)}
        self.matrix = sp.csr_matrix(
            (pairs["score"].to_numpy(np.float32),
             (pairs["user_id"].map(self.uix), pairs["video_id"].map(vix))),
            shape=(len(self.users), len(self.videos)))
        sim = cosine_similarity(self.matrix.T, dense_output=True)   # video x video
        np.fill_diagonal(sim, 0.0)
        if self.neighbours < sim.shape[0]:               # keep only the top neighbours per video
            cutoff = -np.sort(-sim, axis=1)[:, self.neighbours - 1][:, None]
            sim[sim < cutoff] = 0.0
        self.sim = sim
        self.seen = seen_videos(train)
        self.popular = list(popularity_scores(train).index)
        return self

    def scores(self, user) -> pd.Series:
        """kNN score for every video: the user's pair scores x the (pruned) similarity matrix."""
        s = np.asarray(self.matrix[self.uix[user]] @ self.sim).ravel()
        return pd.Series(s, index=self.videos)

    def recommend(self, users, k: int = 10) -> dict:
        out = {}
        for u in users:
            seen = self.seen.get(u, set())
            if u in self.uix:
                ranked = self.scores(u).sort_values(ascending=False, kind="mergesort").index
            else:
                ranked = self.popular
            out[u] = [v for v in ranked if v not in seen][:k]
        return out

    def candidates(self, users, n: int = 100) -> dict:
        """Same interface as ALSRetriever, so kNN can be used as the retrieval stage."""
        return self.recommend(users, k=n)

# ---------------------------------------------------------------------------
# Comparison model 2: BPR (Rendle et al. 2009) - same model shape as ALS, pairwise objective
# ---------------------------------------------------------------------------
from implicit.bpr import BayesianPersonalizedRanking


class BPRRetriever(ALSRetriever):
    """Same embeddings + dot product as ALS, but trained on pairs: for a user, a video she
    engaged with should score higher than a randomly sampled one she did not.
    Note: implicit's BPR only uses WHICH pairs are filled, not the confidence values."""

    def __init__(self, factors=32, learning_rate=0.01, regularization=0.01,
                 iterations=100, seed=42):
        self.model = BayesianPersonalizedRanking(factors=factors, learning_rate=learning_rate,
                                                 regularization=regularization,
                                                 iterations=iterations, random_state=seed,
                                                 num_threads=1)