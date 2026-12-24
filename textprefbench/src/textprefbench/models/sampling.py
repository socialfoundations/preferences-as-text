"""The training-negatives sampler of the tag MLP: popularity-weighted draws without replacement.

One sampler for the benchmark and the paper: weights `(count + eps) ** (1 / temperature)` over the catalogue, the
user's excluded items set to 0, `min(n, nonzero weights)` items drawn by `rng.choice(..., replace=False, p=...)`.
(The candidate draw of the paper's protocol keeps its own sampler: it defines the candidate sets.)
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


def popularity_weights(counts: np.ndarray, temperature: float = TEMPERATURE, eps: float = EPS) -> np.ndarray:
    """`(counts + eps) ** (1 / temperature)` as float64; `temperature=inf` gives equal weights (uniform draws)."""
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float, np.number)) or not temperature > 0:
        raise InputError(f"temperature must be a positive number (inf: uniform), not {temperature!r}")
    counts = np.asarray(counts, dtype=float)
    if counts.ndim != 1 or not np.isfinite(counts).all() or (counts < 0).any():
        raise InputError("counts must be a 1-d array of finite numbers >= 0, one per item")
    return (counts + eps) ** (1.0 / temperature)


def sample_negatives(rng: np.random.RandomState, weights: np.ndarray, n: int, exclude: np.ndarray) -> np.ndarray:
    """Positions of `min(n, nonzero weights)` items drawn without replacement, with probability proportional to
    `weights` (finite, >= 0) after setting the positions `exclude` (integers in range) to 0. No draw (and no RNG
    call) when nothing can be drawn."""
    n = check_int(n, "n")
    p = np.array(weights, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or (p < 0).any():
        raise InputError("weights must be a 1-d array of finite numbers >= 0, one per item")
    exclude = np.asarray(exclude)
    if exclude.size and (exclude.dtype.kind not in "iu" or exclude.min() < 0 or exclude.max() >= len(p)):
        raise InputError(f"exclude must hold item positions from 0 to {len(p) - 1} (an unknown item has no "
                         "position: drop it first)")
    p[exclude.astype(np.intp)] = 0.0
    n = min(n, int(np.count_nonzero(p)))
    if n == 0:
        return np.zeros(0, dtype=np.intp)
    return rng.choice(len(p), size=n, replace=False, p=p / p.sum())


def training_pairs(positives: pd.DataFrame, excluded: pd.DataFrame, items: pd.Index, weights: np.ndarray, *,
                   negatives_per_positive: float, users: Sequence[str], rng: np.random.RandomState,
                   shuffle: bool = False) -> pd.DataFrame:
    """user_id, item_id, label (int8): per user in `users` order, its positives (in `positives` order) labelled 1,
    then `ceil(negatives_per_positive * n_positives)` negatives labelled 0, drawn by `sample_negatives` from `items`
    (`weights` aligned with it) without the user's positives and `excluded` items. With `shuffle`, each user's pairs
    are then shuffled by `rng.shuffle`, as the paper's sampler did (which also keeps `rng` in step with its draws).

    Every user of `users` needs a positive, and every user of `positives` must be in `users`; `excluded` rows of
    other users are ignored. An unknown item is an InputError.
    """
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
                             seed: int = 0, *, sampling: Sampling = "popularity") -> pd.DataFrame:
    """The benchmark MLP's training pairs for evaluating `split` (HF categorical_mlp.training_pairs).

    One RandomState(seed); users of `datasets.training_splits(split)`, each split in `user_order`. Positives: the
    user's history, plus the train candidates labelled 1 when evaluating test. Never drawn as negatives: the user's
    history and candidates. Test labels are never read. Negatives by popularity (`popularity_weights` of
    items.rating_count, TEMPERATURE) or uniformly (`sampling="random"`, the paper's other strategy), with the same
    generator and order. The paper's test-split pairs differ (docs/study.md, "Differences from the paper").
    """
    datasets.check_split(split)
    if sampling not in SAMPLINGS:
        raise InputError(f"unknown sampling {sampling!r}: use {' or '.join(SAMPLINGS)}")
    items = bench.items(dataset)
    item_index = pd.Index(items.item_id.to_numpy(dtype=object), dtype=object)
    weights = popularity_weights(items.rating_count.to_numpy(dtype=float),
                                 TEMPERATURE if sampling == "popularity" else math.inf)
    rng = np.random.RandomState(check_seed(seed))
    frames = []
    for source in datasets.training_splits(split):
        use_labels = source == "train" and split == "test"
        history = bench.history(dataset, source)[["user_id", "item_id"]]
        if use_labels:
            candidates = bench.candidates(dataset, source)
            positives = pd.concat([history, candidates.loc[candidates.label == 1, ["user_id", "item_id"]]])
        else:
            candidates = bench.table(dataset, "candidates", source, columns=["user_id", "item_id"])
            positives = history
        frames.append(training_pairs(positives, pd.concat([history, candidates[["user_id", "item_id"]]]),
                                     item_index, weights, negatives_per_positive=negatives_per_positive,
                                     users=bench.user_order(dataset, source), rng=rng))
    return pd.concat(frames, ignore_index=True)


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
