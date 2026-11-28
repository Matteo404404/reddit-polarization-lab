"""
data/filters.py — slice DataFrame by subreddit, time, activity.
"""
from __future__ import annotations
import logging
from typing import Iterable
import pandas as pd

logger = logging.getLogger(__name__)

_BOT_EXACT = {"AutoModerator", "[deleted]", "[removed]", "reddit"}
_BOT_SUFFIXES = ("bot", "_bot")

def remove_bots(df: pd.DataFrame, *, author_col: str = "author") -> pd.DataFrame:
    mask = df[author_col].isin(_BOT_EXACT) | \
           df[author_col].str.lower().str.endswith(_BOT_SUFFIXES)
    out = df[~mask].copy()
    logger.info("remove_bots: removed %d rows", mask.sum())
    return out

def select_subreddits(df: pd.DataFrame, subreddits: Iterable[str]) -> pd.DataFrame:
    subs = {s.lower() for s in subreddits}
    mask = df["subreddit"].str.lower().isin(subs)
    out  = df[mask].copy()
    logger.info("select_subreddits: %d → %d rows", len(df), len(out))
    return out

def time_window(
    df: pd.DataFrame, start: str, end: str, *, ts_col: str = "created_utc"
) -> pd.DataFrame:
    s = pd.Timestamp(start, tz="UTC")
    e = pd.Timestamp(end,   tz="UTC")
    col = pd.to_datetime(df[ts_col], utc=True)
    out = df[(col >= s) & (col <= e)].copy()
    logger.info("time_window %s→%s: %d → %d rows", s.date(), e.date(), len(df), len(out))
    return out

def min_activity(df: pd.DataFrame, min_comments: int = 5,
                 *, author_col: str = "author") -> pd.DataFrame:
    counts  = df[author_col].value_counts()
    active  = counts[counts >= min_comments].index
    out     = df[df[author_col].isin(active)].copy()
    logger.info("min_activity (>=%d): %d → %d rows", min_comments, len(df), len(out))
    return out

def apply_all(
    df: pd.DataFrame,
    *,
    subreddits: Iterable[str] | None = None,
    start: str | None = None,
    end:   str | None = None,
    min_comments: int = 5,
    drop_bots: bool = True,
) -> pd.DataFrame:
    if drop_bots:          df = remove_bots(df)
    if subreddits:         df = select_subreddits(df, subreddits)
    if start and end:      df = time_window(df, start, end)
    df = min_activity(df, min_comments)
    return df