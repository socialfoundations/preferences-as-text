"""The training-negatives sampler of the tag MLP, for the benchmark and the paper: popularity-weighted draws without
replacement. (The candidate draw of the paper's protocol keeps its own sampler: it defines the candidate sets.)
A change to the draws of the same seed raises `tune.REVISIONS["mlp"]`.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, get_args

import numpy as np
import pandas as pd

from textprefbench import datasets
from textprefbench.errors import InputError, check_int, check_number, check_seed, counted
from textprefbench.models.matrix import check_columns, positions

if TYPE_CHECKING:
    from textprefbench.data import Benchmark

TEMPERATURE = 1.2  # of the benchmark's MLP and the paper's popularity_weighted strategy
EPS = 1e-10
Sampling = Literal["popularity", "random"]
SAMPLINGS: tuple[str, ...] = get_args(Sampling)


def popularity_weights(counts: np.ndarray, temperature: float = TEMPERATURE) -> np.ndarray:
    """`(counts + EPS) ** (1 / temperature)` as float64; `temperature=inf` gives equal weights (uniform draws)."""
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float, np.number)) or not temperature > 0:
        raise InputError(f"temperature must be a positive number (inf: uniform), not {temperature!r}")
    counts = np.asarray(counts, dtype=float)
    if counts.ndim != 1 or not np.isfinite(counts).all() or (counts < 0).any():
        raise InputError("counts must be a 1-d array of finite numbers >= 0, one per item")
    return (counts + EPS) ** (1.0 / temperature)


def sample_negatives(rng: np.random.RandomState, weights: np.ndarray, n: int, exclude: np.ndarray) -> np.ndarray:
    """Positions of `min(n, nonzero weights)` items drawn without replacement, with probability proportional to
    `weights` (finite, >= 0) after setting the positions `exclude` (integers in range) to 0; equal weights draw
    uniformly over the remaining positions without `p`. No draw (and no RNG call) when nothing can be drawn."""
    n = check_int(n, "n")
    p = np.array(weights, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or (p < 0).any():
        raise InputError("weights must be a 1-d array of finite numbers >= 0, one per item")
    exclude = np.asarray(exclude)
    if exclude.size and (exclude.dtype.kind not in "iu" or exclude.min() < 0 or exclude.max() >= len(p)):
        raise InputError(f"exclude must hold item positions from 0 to {len(p) - 1} (an unknown item has no "
                         "position: drop it first)")
    p[exclude.astype(np.intp)] = 0.0
    eligible = np.flatnonzero(p)
    n = min(n, len(eligible))
    if n == 0:
        return np.zeros(0, dtype=np.intp)
    if (p[eligible] == p[eligible[0]]).all():  # as the paper's sampler drew uniformly (random or all-zero counts)
        return eligible[rng.choice(len(eligible), size=n, replace=False)]
    return rng.choice(len(p), size=n, replace=False, p=p / p.sum())


def training_pairs(positives: pd.DataFrame, excluded: pd.DataFrame, items: pd.Index, weights: np.ndarray, *,
                   negatives_per_positive: float, users: Sequence[str], rng: np.random.RandomState,
                   shuffle: bool = False) -> pd.DataFrame:
    """user_id, item_id, label (int8): per user of `users`, its positives labelled 1, then `ceil(negatives_per_positive
    * n_positives)` negatives labelled 0 from `sample_negatives` (`weights` aligned with `items`; the user's positives
    and `excluded` items left out). `shuffle`: each user's pairs shuffled by `rng`, as the paper's sampler did (it
    keeps `rng` in step). Every user needs a positive and must be in `users`; an unknown item is an InputError."""
    check_columns(positives, ("user_id", "item_id"), "positives")
    check_columns(excluded, ("user_id", "item_id"), "excluded")
    ratio = check_number(negatives_per_positive, "negatives_per_positive")
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (len(items),):
        raise InputError(f"weights has shape {weights.shape}; it needs one weight per item ({len(items)})")
    order = pd.Index(np.asarray(users, dtype=object), dtype=object)
    if not order.is_unique:
        raise InputError("users lists a user twice: pass each user once")
    by_user = _items_by_user(positives, order, items, "positives")
    blocked = _items_by_user(pd.concat([positives[["user_id", "item_id"]], excluded[["user_id", "item_id"]]]),
                             order, items, "excluded", other_users=True)
    item_ids = np.asarray(items, dtype=object)
    user_col, item_col, label_col = [], [], []
    for k, user in enumerate(order):
        mine = by_user[k]
        if not len(mine):
            raise InputError(f"user {k} of users (from 0) has no positive training item: drop it from users")
        drawn = sample_negatives(rng, weights, math.ceil(ratio * len(mine)), blocked[k])
        rows = np.concatenate([mine, drawn])
        labels = np.repeat(np.array([1, 0], dtype=np.int8), [len(mine), len(drawn)])
        if shuffle:
            perm = np.arange(len(rows))
            rng.shuffle(perm)
            rows, labels = rows[perm], labels[perm]
        user_col.append(np.full(len(rows), user, dtype=object))
        item_col.append(item_ids[rows])
        label_col.append(labels)
    if not user_col:
        return pd.DataFrame({"user_id": pd.Series([], dtype=object), "item_id": pd.Series([], dtype=object),
                             "label": pd.Series([], dtype=np.int8)})
    return pd.DataFrame({"user_id": np.concatenate(user_col), "item_id": np.concatenate(item_col),
                         "label": np.concatenate(label_col)})


def benchmark_training_pairs(bench: Benchmark, dataset: str, split: str, negatives_per_positive: float,
                             seed: int = 0, *, sampling: Sampling = "popularity", negatives_from: str = "items",
                             heldout_positives: bool = False, exclude_from_negatives: str = "candidates",
                             shuffle_pairs: bool = False) -> pd.DataFrame:
    """The benchmark MLP's training pairs for evaluating `split` (HF categorical_mlp.training_pairs): one
    RandomState(seed) over the users of `datasets.training_splits(split)` in `user_order`; positives the history (and
    the positive train candidates when evaluating test; test labels are never read); history and candidates never
    negatives, drawn by popularity or uniformly (`sampling="random"`) from the items table.

    Options of a dataset directory built from source data, which holds the tables they read: `negatives_from`
    "catalogue" draws from the catalogue table, weighted by its `popularity`; `heldout_positives` adds each split's
    held-out interactions (`heldout/<split>`) to the items never drawn as negatives and, when evaluating test, makes
    the train users' held-out interactions positives (in place of their positive candidates).

    Options of any dataset: `exclude_from_negatives="interactions"` leaves out only the user's interactions (its
    positives, and its held-out interactions with `heldout_positives`), so that a negative may be one of its
    candidates; `shuffle_pairs` shuffles each user's pairs with the draw's generator (`training_pairs`), which changes
    the next users' draws. Both together give the paper sampler's draws, popularity-weighted or uniform, up to the
    first user whose pool runs out (that sampler took the whole pool in order, without a draw) or whose items left all
    have one nonzero count (it drew those with `p`); the later users' draws differ too."""
    datasets.check_split(split)
    if sampling not in SAMPLINGS:
        raise InputError(f"unknown sampling {sampling!r}: use {' or '.join(SAMPLINGS)}")
    if exclude_from_negatives not in EXCLUSIONS:
        raise InputError(f"unknown exclude_from_negatives {exclude_from_negatives!r}: use {' or '.join(EXCLUSIONS)}")
    item_index, counts = negative_pool(bench, dataset, negatives_from)
    weights = popularity_weights(counts, TEMPERATURE if sampling == "popularity" else math.inf)
    rng = np.random.RandomState(check_seed(seed))
    frames = []
    for source in datasets.training_splits(split):
        use_labels = source == "train" and split == "test"
        history = bench.history(dataset, source)[["user_id", "item_id"]]
        heldout = _heldout(bench, dataset, source) if heldout_positives else history.iloc[:0]
        if use_labels:
            candidates = bench.candidates(dataset, source)
            added = heldout if heldout_positives else candidates.loc[candidates.label == 1, ["user_id", "item_id"]]
            positives = pd.concat([history, added]).drop_duplicates(ignore_index=True)
        else:
            candidates = bench.table(dataset, "candidates", source, columns=["user_id", "item_id"])
            positives = history
        never = [history, heldout]  # and the positives (training_pairs)
        if exclude_from_negatives == "candidates":
            never.append(candidates[["user_id", "item_id"]])
        frames.append(training_pairs(positives, pd.concat(never), item_index, weights,
                                     negatives_per_positive=negatives_per_positive,
                                     users=bench.user_order(dataset, source), rng=rng, shuffle=shuffle_pairs))
    return pd.concat(frames, ignore_index=True)


NEGATIVE_POOLS = ("items", "catalogue")  # where benchmark_training_pairs draws negatives from
EXCLUSIONS = ("candidates", "interactions")  # what benchmark_training_pairs never draws as a negative


def negative_pool(bench: Benchmark, dataset: str, negatives_from: str = "items") -> tuple[pd.Index, np.ndarray]:
    """(item ids, popularity counts) of the items negatives are drawn from: the items table and its rating_count, or
    the catalogue table of a dataset directory and its popularity."""
    if negatives_from not in NEGATIVE_POOLS:
        raise InputError(f"unknown negatives_from {negatives_from!r}: use {' or '.join(NEGATIVE_POOLS)}")
    if negatives_from == "items":
        items = bench.items(dataset)
        return pd.Index(items.item_id.to_numpy(dtype=object), dtype=object), items.rating_count.to_numpy(dtype=float)
    _require(bench, dataset, "catalogue", "items", "--negatives-from catalogue")
    catalogue = bench.table(dataset, "catalogue", "items", columns=["item_id", "popularity"])
    index = pd.Index(catalogue.item_id.to_numpy(dtype=object), dtype=object)
    if not index.is_unique or index.isna().any():
        raise InputError(f"the catalogue table of {dataset} lists an item twice or without id: rebuild it")
    return index, catalogue.popularity.to_numpy(dtype=float)


def _heldout(bench: Benchmark, dataset: str, split: str) -> pd.DataFrame:
    """user_id, item_id of the heldout table of `split` (InputError naming the option without it)."""
    _require(bench, dataset, "heldout", split, "--heldout-positives")
    return bench.table(dataset, "heldout", split, columns=["user_id", "item_id"])


def _require(bench: Benchmark, dataset: str, table: str, split: str, option: str) -> None:
    """InputError naming `option` when `bench` has no `table` of `split` for `dataset`."""
    if datasets.table_path(dataset, table, split) not in bench.manifest["files"]:
        raise InputError(f"{option} reads the {table} table ({split}), which {bench.root} has not for {dataset}: pass "
                         "a dataset directory built from source data, or leave the option out")


def _items_by_user(pairs: pd.DataFrame, users: pd.Index, items: pd.Index, what: str, *,
                   other_users: bool = False) -> list[np.ndarray]:
    """Per user of `users`, the item positions of its rows of `pairs`, in row order; rows of other users are an
    InputError, or left out with `other_users`."""
    codes = positions(users, pairs.user_id, "user", allow_unknown=True)
    if not other_users and (codes < 0).any():
        raise InputError(f"{what}: {counted(int((codes < 0).sum()), 'row')} for users not in users (the first: row "
                         f"{int(np.flatnonzero(codes < 0)[0])})")
    pairs, codes = pairs[codes >= 0], codes[codes >= 0]
    cols = positions(items, pairs.item_id, "item")
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(len(users) + 1))
    return [cols[order[bounds[k]:bounds[k + 1]]] for k in range(len(users))]
