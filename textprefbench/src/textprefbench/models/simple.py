"""Random, popularity and tag-overlap scores. Each returns float64 scores aligned with the candidate rows."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from textprefbench.errors import InputError, check_seed
from textprefbench.models.matrix import check_columns, positions, tag_list

if TYPE_CHECKING:
    from textprefbench.data import Benchmark


def random_scores(candidates: pd.DataFrame, seed: int | None = None) -> np.ndarray:
    """None: all zeros (every order tied; the metrics take the exact expectation, the benchmark's random row).
    An int: `RandomState(seed).random(n)` over the rows in order (the paper's one generator across users)."""
    check_columns(candidates, ("user_id", "item_id"), "candidates")
    if seed is None:
        return np.zeros(len(candidates))
    return np.random.RandomState(check_seed(seed)).random(len(candidates))


def item_counts(pairs: pd.DataFrame) -> pd.Series:
    """item_id -> number of distinct users with the item (int64, items sorted)."""
    check_columns(pairs, ("user_id", "item_id"), "pairs")
    counts = pairs[["user_id", "item_id"]].drop_duplicates().groupby("item_id", sort=True).size()
    return counts.astype(np.int64).rename("count")


def popularity_scores(candidates: pd.DataFrame, counts: pd.Series) -> np.ndarray:
    """The item's count in `counts` (a Series or dict item_id -> count, e.g. `items.rating_count` or
    `item_counts`); 0 for an item not in `counts`."""
    check_columns(candidates, ("user_id", "item_id"), "candidates")
    series = pd.Series(counts)  # a Series, or a dict item_id -> count
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    if np.isnan(values).any():
        raise InputError("counts has missing or non-numeric values: pass one number per item")
    found = positions(pd.Index(series.index), candidates.item_id, "item", allow_unknown=True)
    return np.append(values, 0.0)[found]  # an unknown item (position -1) takes the appended 0, also for empty counts


def benchmark_popularity(bench: Benchmark, dataset: str, candidates: pd.DataFrame) -> np.ndarray:
    """`popularity_scores` with the items' rating_count of `bench` (ratings by pool users)."""
    items = bench.items(dataset)
    return popularity_scores(candidates, pd.Series(items.rating_count.to_numpy(), index=items.item_id))


def tag_overlap_scores(candidates: pd.DataFrame, user_tags: pd.Series, item_tags: pd.Series) -> np.ndarray:
    """Number of distinct tags the user (`user_tags`: user_id -> list) and the item (`item_tags`: item_id -> list)
    share, compared as exact strings. A candidate user or item without a tag row is an InputError."""
    check_columns(candidates, ("user_id", "item_id"), "candidates")
    users = positions(pd.Index(user_tags.index), candidates.user_id, "user")
    items = positions(pd.Index(item_tags.index), candidates.item_id, "item")
    user_sets = [frozenset(tag_list(tags)) for tags in user_tags.to_numpy()]
    item_sets = [frozenset(tag_list(tags)) for tags in item_tags.to_numpy()]
    return np.fromiter((len(user_sets[u] & item_sets[i]) for u, i in zip(users, items)), dtype=float,
                       count=len(candidates))
