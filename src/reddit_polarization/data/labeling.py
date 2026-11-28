"""
data/labeling.py — subreddit → ideology label, then user-level aggregation.
"""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Literal
import pandas as pd
import yaml

logger = logging.getLogger(__name__)
IdeologyLabel = Literal["left","right","general","non_political","mixed","unknown"]

def load_subreddit_map(yaml_path: str | Path) -> dict[str, str]:
    with open(yaml_path) as f:
        raw = yaml.safe_load(f)
    mapping = {}
    for label, subs in raw.items():
        for s in subs:
            mapping[s.lower()] = label
    logger.info("Loaded %d subreddit labels", len(mapping))
    return mapping

def label_comments(
    df: pd.DataFrame,
    subreddit_map: dict[str, str],
    *,
    subreddit_col: str = "subreddit",
    out_col: str = "sub_ideology",
) -> pd.DataFrame:
    df = df.copy()
    df[out_col] = df[subreddit_col].str.lower().map(subreddit_map).fillna("unknown")
    logger.info("Comment ideology:\n%s", df[out_col].value_counts().to_string())
    return df

def compute_user_ideology(
    df: pd.DataFrame,
    *,
    author_col: str = "author",
    ideology_col: str = "sub_ideology",
    threshold: float = 0.60,
) -> pd.DataFrame:
    counts = (
        df.groupby([author_col, ideology_col])
        .size().unstack(fill_value=0)
    )
    for col in ["left","right","general","non_political","unknown"]:
        if col not in counts.columns:
            counts[col] = 0

    counts = counts.rename(columns={
        "left":          "left_comments",
        "right":         "right_comments",
        "general":       "general_comments",
        "non_political": "non_political_comments",
        "unknown":       "unknown_comments",
    })
    pol_cols = ["left_comments","right_comments","general_comments"]
    counts["total_political"] = counts[pol_cols].sum(axis=1)
    total_all = counts[pol_cols + ["non_political_comments"]].sum(axis=1)
    counts["political_share"] = counts["total_political"] / total_all.replace(0,1)
    counts["dominant"]        = counts[pol_cols].idxmax(axis=1).str.replace("_comments","")
    dom_share = counts[pol_cols].max(axis=1) / counts["total_political"].replace(0,1)

    def _label(row):
        if row["total_political"] == 0: return "non_political"
        if dom_share[row.name] >= threshold: return row["dominant"]
        return "mixed"

    counts["user_label"] = counts.apply(_label, axis=1)
    logger.info("User labels:\n%s", counts["user_label"].value_counts().to_string())
    return counts.reset_index()