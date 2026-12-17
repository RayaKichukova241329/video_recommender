"""Data loading, temporal split and test relevance labels (decisions D1 and D2)."""
import pandas as pd

DATA_DIR = "../data"
CUT_DATE = "2025-11-01"  # D2: train = before this date, test = on/after it


def load_data(data_dir: str = DATA_DIR):
    """Load the three CSV files."""
    users = pd.read_csv(f"{data_dir}/users.csv")
    videos = pd.read_csv(f"{data_dir}/videos.csv")
    inter = pd.read_csv(f"{data_dir}/interactions.csv",
                        parse_dates=["interaction_timestamp"])
    return users, videos, inter


def temporal_split(inter: pd.DataFrame, cut_date: str = CUT_DATE):
    """Everything before cut_date is train, everything from cut_date on is test."""
    cut = pd.Timestamp(cut_date)
    train = inter[inter["interaction_timestamp"] < cut].copy()
    test = inter[inter["interaction_timestamp"] >= cut].copy()
    return train, test


def relevance(inter: pd.DataFrame) -> pd.Series:
    """D1: graded relevance per interaction row.
    2 = liked, shared or commented
    1 = completion_rate >= 0.8 and not a skip (no reaction)
    0 = everything else
    """
    reaction = (inter["liked"] | inter["shared"] | inter["commented"]).astype(bool)
    completed = (inter["completion_rate"] >= 0.8) & (inter["interaction_type"] != "skip")
    rel = pd.Series(0, index=inter.index)
    rel[completed] = 1
    rel[reaction] = 2
    return rel


def test_relevance(test: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """One row per (user, video) pair in the test period, with the highest
    relevance reached by any of its interactions (D1). Only pairs with relevance >= 1.
    D3 (option c): pairs the user already interacted with in train are removed,
    because the system never recommends already-seen videos."""
    t = test.assign(rel=relevance(test))
    pairs = t.groupby(["user_id", "video_id"], as_index=False)["rel"].max()
    pairs = pairs[pairs["rel"] >= 1]
    seen = train[["user_id", "video_id"]].drop_duplicates()
    pairs = pairs.merge(seen, on=["user_id", "video_id"], how="left", indicator=True)
    pairs = pairs[pairs["_merge"] == "left_only"].drop(columns="_merge")
    return pairs.reset_index(drop=True)