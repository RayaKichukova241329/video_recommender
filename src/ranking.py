"""Ranking stage (D6): features per (user, candidate video) + a learned logistic regression."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import relevance

FEATURES = ["retrieval_score", "cat_preferred", "cat_share", "recent_cat_share", "creator_share",
            "hashtag_overlap", "cat_skip_rate", "popularity", "video_engage_rate", "length_diff"]


def build_features(history: pd.DataFrame, cands: dict, retriever, users: pd.DataFrame,
                   videos: pd.DataFrame, recent_days: int = 30) -> pd.DataFrame:
    """One row per (user, candidate). Every feature is computed from `history` only
    (interactions before the cut), so nothing from the evaluation period leaks in."""
    vid = videos.set_index("video_id")
    h = history.merge(videos[["video_id", "category", "creator_id", "hashtags", "video_length"]],
                      on="video_id", how="left")
    h["rel"] = relevance(h)
    pos = h[h["rel"] >= 1]                                   # engaged interactions (D1 rule)
    recent_cut = history["interaction_timestamp"].max() - pd.Timedelta(days=recent_days)
    pos_recent = pos[pos["interaction_timestamp"] >= recent_cut]

    def share(df, col):
        counts = df.groupby(["user_id", col]).size()
        return (counts / counts.groupby(level=0).transform("sum")).to_dict()

    cat_share, recent_share = share(pos, "category"), share(pos_recent, "category")
    creator_share = share(pos, "creator_id")
    skip = h.assign(is_skip=h["interaction_type"].eq("skip"))
    skip_rate = skip.groupby(["user_id", "category"])["is_skip"].mean().to_dict()
    user_tags = (pos.assign(tag=pos["hashtags"].str.split("|")).explode("tag")
                    .groupby("user_id")["tag"].apply(set).to_dict())
    user_len = pos.groupby("user_id")["video_length"].median().to_dict()
    preferred = {u: set(p.split("|")) for u, p in zip(users.user_id, users.preferred_categories)}
    n_inter = history.groupby("video_id").size()
    n_rel = pos.groupby("video_id").size().reindex(n_inter.index, fill_value=0)
    engage = ((n_rel + 1) / (n_inter + 2)).to_dict()        # +1/+2 smoothing: few views -> close to 0.5
    mean_len = videos["video_length"].median()

    rows = []
    for u, vids in cands.items():
        ret_s = retriever.scores(u) if u in retriever.uix else None
        tags_u = user_tags.get(u, set())
        for v in vids:
            cat, creator = vid.at[v, "category"], vid.at[v, "creator_id"]
            tags_v = set(vid.at[v, "hashtags"].split("|"))
            rows.append({
                "user_id": u, "video_id": v,
                "retrieval_score": ret_s[v] if ret_s is not None else 0.0,
                "cat_preferred": int(cat in preferred.get(u, set())),
                "cat_share": cat_share.get((u, cat), 0.0),
                "recent_cat_share": recent_share.get((u, cat), 0.0),
                "creator_share": creator_share.get((u, creator), 0.0),
                "hashtag_overlap": len(tags_v & tags_u) / len(tags_v),
                "cat_skip_rate": skip_rate.get((u, cat), 0.0),
                "popularity": np.log1p(n_inter.get(v, 0)),
                "video_engage_rate": engage.get(v, 0.5),
                "length_diff": abs(vid.at[v, "video_length"] - user_len.get(u, mean_len)),
            })
    return pd.DataFrame(rows)


class Ranker:
    """Standardise the features, then logistic regression: P(candidate is relevant)."""

    def __init__(self):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

    def fit(self, feats: pd.DataFrame, labels: pd.Series):
        self.model.fit(feats[FEATURES], labels)
        return self

    def weights(self) -> pd.Series:
        """Learned weight per (standardised) feature: sign = direction, size = importance."""
        coef = self.model.named_steps["logisticregression"].coef_[0]
        return pd.Series(coef, index=FEATURES).sort_values(key=abs, ascending=False)

    def rank(self, feats: pd.DataFrame, k: int = 10) -> dict:
        """Sort each user's candidates by predicted probability; return top-k per user."""
        f = feats.assign(p=self.model.predict_proba(feats[FEATURES])[:, 1])
        f = f.sort_values(["user_id", "p", "video_id"], ascending=[True, False, True])
        return f.groupby("user_id")["video_id"].apply(lambda s: list(s[:k])).to_dict()


def label(feats: pd.DataFrame, rel: pd.DataFrame) -> pd.Series:
    """1 if the candidate turned out relevant in the evaluation period, else 0."""
    key = set(zip(rel.user_id, rel.video_id))
    return pd.Series([int((u, v) in key) for u, v in zip(feats.user_id, feats.video_id)],
                     index=feats.index)