"""Statistics of a paper split: the split summary and the appendix statistics (ports of
`EvalDataSplit.get_eval_data_split_summary` and `get_appendix_statistics`, same JSON layout and values).

Counts follow the paper: an interaction with a review text counts as a review, one of at least
min_profile_review_len characters as a profile review (for every user, evaluated or not).
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from llms_for_md.protocol import Split, SplitConfig, review_texts
from llms_for_md.sources import SourceTables


def summarize_distribution(values: Iterable[float], *, clip_percentile: float = 99.0, n_bins: int = 60
                           ) -> dict[str, Any]:
    """Moments, percentiles and a histogram clipped at `clip_percentile` (samples above it counted as n_overflow)."""
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "sum": 0.0, "mean": None, "std": None, "min": None, "max": None, "percentiles": {},
                "histogram": {"bin_edges": [], "counts": [], "clip_percentile": clip_percentile, "n_overflow": 0}}
    percentiles = {f"p{int(p)}": float(np.percentile(arr, p)) for p in (1, 5, 25, 50, 75, 95, 99)}
    lo = float(arr.min())
    upper = float(np.percentile(arr, clip_percentile))
    if upper <= lo:
        upper = lo + 1.0
    counts, edges = np.histogram(arr, bins=n_bins, range=(lo, upper))
    return {"n": int(arr.size), "sum": float(arr.sum()), "mean": float(arr.mean()), "std": float(arr.std()),
            "min": lo, "max": float(arr.max()), "percentiles": percentiles,
            "histogram": {"bin_edges": [float(e) for e in edges], "counts": [int(c) for c in counts],
                          "clip_percentile": clip_percentile, "n_overflow": int((arr > upper).sum())}}


def _rows(frame: pd.DataFrame, users: pd.Index) -> pd.DataFrame:
    """The rows of `users`, users in the order of `users`, each user's rows in frame order."""
    rows = frame[frame["user_id"].isin(users)]
    position = pd.Index(users).get_indexer(rows["user_id"])
    return rows.iloc[np.argsort(position, kind="stable")]


class _Stats:
    """Per-row arrays of a set of users' interactions (rows grouped by user, users in the given order)."""

    def __init__(self, source: SourceTables, frame: pd.DataFrame, users: pd.Index, min_len: int) -> None:
        rows = _rows(frame, users)
        self.n_users = len(users)
        self.user_codes = pd.Index(users).get_indexer(rows["user_id"])
        self.items = rows["item_id"].to_numpy(dtype=object)
        texts = review_texts(rows, source.fields.text)
        self.has_review = np.fromiter((t is not None for t in texts), dtype=bool, count=len(texts))
        self.reviews = texts[self.has_review]
        self.chars = np.fromiter((len(t) for t in self.reviews), dtype=np.int64, count=len(self.reviews))
        self.min_len = min_len
        self.long = self.chars >= min_len

    def counts(self) -> dict[str, int]:
        n_total, n_profile = len(self.items), int(self.long.sum())
        return {"users": self.n_users, "items": len(pd.unique(self.items)), "interactions_profile": n_profile,
                "interactions_eval": n_total - n_profile, "interactions_total": n_total,
                "reviews_profile": n_profile, "reviews_total": len(self.reviews)}

    def detailed(self) -> dict[str, Any]:
        n_users, n_total, n_profile = self.n_users, len(self.items), int(self.long.sum())
        items, degree = np.unique(self.items, return_inverse=True) if n_total else (np.arange(0), np.arange(0))
        degree_counts = np.bincount(degree, minlength=len(items))
        first_seen = np.unique(degree, return_index=True)[1] if n_total else np.arange(0)
        per_item = degree_counts[np.argsort(first_seen, kind="stable")]  # in order of first appearance
        words = np.fromiter((len(t.split()) for t in self.reviews), dtype=np.int64, count=len(self.reviews))
        review_users = self.user_codes[self.has_review]
        n_items = len(items)
        return {
            "users": n_users, "items": n_items, "interactions_total": n_total, "interactions_profile": n_profile,
            "interactions_eval": n_total - n_profile, "reviews_total": len(self.reviews), "reviews_profile": n_profile,
            "reviews_min_len_total": n_profile, "min_profile_review_len": self.min_len,
            "density": n_total / (n_users * n_items) if (n_users and n_items) else 0.0,
            "interactions_per_user": summarize_distribution(np.bincount(self.user_codes, minlength=n_users)),
            "reviews_per_user": summarize_distribution(np.bincount(review_users, minlength=n_users)),
            "reviews_min_len_per_user": summarize_distribution(
                np.bincount(review_users[self.long], minlength=n_users)),
            "interactions_per_item": summarize_distribution(per_item),
            "review_length_chars": summarize_distribution(self.chars),
            "review_length_words": summarize_distribution(words),
            "review_length_chars_min_len": summarize_distribution(self.chars[self.long]),
            "review_length_words_min_len": summarize_distribution(words[self.long]),
        }


def _fraction(part: int, total: int) -> float:
    return part / total if total > 0 else 0.0


def split_summary(source: SourceTables, split: Split, *, pool: pd.Index | None = None) -> dict[str, Any]:
    """The paper's split summary: counts of the dataset and of each split (`pool`: e.g. a `train_cap`, default all
    pool users)."""
    pool = split.pool if pool is None else pool
    every = pd.unique(split.interactions["user_id"])
    stats = {name: _Stats(source, split.interactions, users, split.config.min_profile_review_len).counts()
             for name, users in (("dataset", every), ("train", pool), ("validation", split.train),
                                 ("test", split.test))}
    splits = ("train", "validation", "test")

    def shares(key: str) -> dict[str, Any]:
        total = sum(stats[k][key] for k in splits)
        return {"total": total, **{k: {"count": stats[k][key], "fraction": _fraction(stats[k][key], total)}
                                   for k in splits}}

    return {"dataset": stats["dataset"],
            "eval_split": {"criteria": _criteria(split.config), "users": shares("users"),
                           "interactions": shares("interactions_total"), "splits": {k: stats[k] for k in splits}}}


def _criteria(config: SplitConfig) -> dict[str, Any]:
    return {"test_frac": config.test_frac, "validation_frac": config.validation_frac,
            "min_profile_reviews": config.min_profile_reviews,
            "min_profile_review_len": config.min_profile_review_len,
            "min_eval_nonreview_ratings": config.min_eval_nonreview_ratings}


def appendix_statistics(source: SourceTables, split: Split, *, pool: pd.Index | None = None,
                        include_dataset: bool = False) -> dict[str, Any]:
    """The paper appendix statistics: per split, and per profile/eval view of train and test, the counts and the
    distributions of interactions per user and item and of review lengths (`include_dataset`: also over all
    users)."""
    pool = split.pool if pool is None else pool
    config = split.config
    min_len = config.min_profile_review_len

    def detailed(frame: pd.DataFrame, users: pd.Index) -> dict[str, Any]:
        return _Stats(source, frame, users, min_len).detailed()

    statistics: dict[str, Any] = {
        "criteria": {**_criteria(config), "seed": config.seed},
        "splits": {"train": detailed(split.interactions, pool), "validation": detailed(split.interactions, split.train),
                   "test": detailed(split.interactions, split.test)},
        "profile_eval": {name: {"profile": detailed(split.profile, users), "eval": detailed(split.eval, users)}
                         for name, users in (("validation", split.train), ("test", split.test))},
    }
    if include_dataset:
        statistics["dataset"] = detailed(split.interactions, pd.Index(pd.unique(split.interactions["user_id"])))
    return statistics
