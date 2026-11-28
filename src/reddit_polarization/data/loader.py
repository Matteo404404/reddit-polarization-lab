"""
data/loader.py
Supporta sia il formato classico Pushshift (un CSV con commenti)
sia il formato a 3 CSV separati (submissions, user_relations, users).
"""
from __future__ import annotations
import logging
from pathlib import Path
import pandas as pd

logger = logging.getLogger(__name__)


# ── Formato classico (un file) ───────────────────────────────────────────────

def load_raw(path: str | Path, *, nrows: int | None = None) -> pd.DataFrame:
    path = Path(path)
    suffix = "".join(path.suffixes).lower()
    if ".csv" in suffix:
        df = pd.read_csv(path, nrows=nrows, low_memory=False)
    elif suffix in (".jsonl", ".ndjson"):
        df = pd.read_json(path, lines=True, nrows=nrows)
    elif suffix == ".json":
        with open(path) as f:
            first = f.read(1)
        df = pd.read_json(path, lines=(first != "["), nrows=nrows)
    else:
        raise ValueError(f"Unsupported format: {suffix}")

    if "created_utc" in df.columns:
        if pd.api.types.is_integer_dtype(df["created_utc"]):
            df["created_utc"] = pd.to_datetime(df["created_utc"], unit="s", utc=True)
        else:
            df["created_utc"] = pd.to_datetime(df["created_utc"], utc=True, errors="coerce")

    logger.info("Loaded %d rows from %s", len(df), path.name)
    return df


def load_or_cache(
    raw_path: str | Path,
    cache_path: str | Path,
    *,
    force_reload: bool = False,
    **kwargs,
) -> pd.DataFrame:
    cache_path = Path(cache_path)
    if cache_path.exists() and not force_reload:
        logger.info("Reading cache: %s", cache_path)
        return pd.read_parquet(cache_path)
    df = load_raw(raw_path, **kwargs)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    logger.info("Cache written → %s", cache_path)
    return df


# ── Formato a 3 CSV (questo dataset) ────────────────────────────────────────

def load_three_csv(
    raw_dir: str | Path,
    *,
    submissions_file: str = "submissions.csv",
    relations_file:   str = "user_relations.csv",
    users_file:       str = "users.csv",
) -> dict[str, pd.DataFrame]:
    """
    Carica i 3 CSV separati e restituisce un dict:
      {
        "submissions":     DataFrame (post_id, author, subreddit, score, ...),
        "user_relations":  DataFrame (source_author, target_author,
                                      sentiment_sum, interaction_count),
        "users":           DataFrame (username, ...),
      }
    """
    raw_dir = Path(raw_dir)
    dfs = {}

    for key, fname in [
        ("submissions",    submissions_file),
        ("user_relations", relations_file),
        ("users",          users_file),
    ]:
        p = raw_dir / fname
        if p.exists():
            dfs[key] = pd.read_csv(p, low_memory=False)
            logger.info("Loaded %s: %d rows", fname, len(dfs[key]))
        else:
            logger.warning("File not found: %s", p)
            dfs[key] = pd.DataFrame()

    return dfs


def build_activity_table(
    dfs: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Costruisce una tabella "activity" nel formato standard del progetto:
      author, subreddit, sub_ideology (aggiunto dopo labeling)
    
    Si basa su submissions: ogni post = un autore attivo in un subreddit.
    Usata per calcolare le user ideology labels.
    """
    sub = dfs["submissions"]

    # Colonne minime richieste
    if "author" not in sub.columns or "subreddit" not in sub.columns:
        raise ValueError(
            "submissions.csv deve avere almeno 'author' e 'subreddit'."
            f" Trovate: {list(sub.columns)}"
        )

    activity = sub[["author", "subreddit"]].copy()
    if "score" in sub.columns:
        activity["score"] = sub["score"]

    # Rimuovi bot / account cancellati
    bad = {"[deleted]", "[removed]", "AutoModerator"}
    activity = activity[~activity["author"].isin(bad)]
    activity = activity[~activity["author"].str.lower().str.endswith("bot")]

    logger.info(
        "activity table: %d rows, %d unique authors, %d unique subs",
        len(activity), activity["author"].nunique(), activity["subreddit"].nunique(),
    )
    return activity.reset_index(drop=True)