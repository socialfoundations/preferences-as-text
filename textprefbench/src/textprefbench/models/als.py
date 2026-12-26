"""Implicit-feedback ALS (the `implicit` library, CPU; [baselines] extra) on a 0/1 user-item matrix: fit, fold-in
of new users, scores, the shipped weights. The paper's collaborative-filtering model and the benchmark's `als` rows.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from textprefbench import datasets, identity
from textprefbench.errors import (
    InputError,
    IntegrityError,
    check_int,
    check_number,
    check_seed,
    require,
)
from textprefbench.models.matrix import check_columns, index, positions, threadpool_limits, unary_matrix

if TYPE_CHECKING:
    from textprefbench.data import Benchmark

WEIGHTS_FACTORS = 100  # columns of the shipped weights
WEIGHTS_SETTINGS = {"factors": WEIGHTS_FACTORS, "regularization": 0.01, "iterations": 15, "seed": 0}
WEIGHTS_ALPHAS = (1, 40)
MATRIX_ORDERS = ("appearance", "sorted")  # of pool_model's rows and columns: first appearance, or sorted ids
CAP_USERS = ("draw", "table")  # which pool users a capped fit trains on: cap_pool's draw, or a train_caps table


@dataclass
class ALSModel:
    """User and item factors (float32), with the ids of their rows; `settings` holds at least factors,
    regularization and alpha (what a fold-in needs)."""

    users: pd.Index
    items: pd.Index
    user_factors: np.ndarray
    item_factors: np.ndarray
    settings: dict


def fit(pairs: pd.DataFrame, *, users: pd.Index | None = None, items: pd.Index | None = None, factors: int = 100,
        regularization: float = 0.01, alpha: float = 1.0, iterations: int = 15, seed: int = 0,
        threads: int = 0) -> ALSModel:
    """Fit ALS on the (user_id, item_id) rows of `pairs` (`threads` 0: all cores). BLAS runs on one thread here and
    in `fold_in`, since OpenBLAS's results depend on its thread count (Y^T Y with AVX2 kernels; the CG step from about
    200 factors), so the factors depend on the CPU's kernels (AVX2 or AVX-512) only. The row and column order sets
    the random initialisation: `users` and `items` default to the order of first appearance in `pairs` (the
    benchmark's clicks_1m); the paper passes sorted ones. A pair outside them is an InputError."""
    check_columns(pairs, ("user_id", "item_id"), "pairs")
    if not len(pairs):
        raise InputError("pairs is empty: ALS needs interactions to fit")
    users = pd.Index(pd.unique(pairs.user_id.to_numpy(dtype=object)) if users is None else users, dtype=object)
    items = pd.Index(pd.unique(pairs.item_id.to_numpy(dtype=object)) if items is None else items, dtype=object)
    settings = {"factors": check_int(factors, "factors", minimum=1),
                "regularization": check_number(regularization, "regularization", positive=False),
                "alpha": check_number(alpha, "alpha"), "iterations": check_int(iterations, "iterations", minimum=1),
                "seed": check_seed(seed)}
    matrix = unary_matrix(pairs, users, items)
    threads = check_int(threads, "threads")
    als = require("implicit.als", "baselines")
    with threadpool_limits(1, "blas"):  # implicit runs its own threads; it warns about a BLAS thread pool
        model = als.AlternatingLeastSquares(factors=settings["factors"], regularization=settings["regularization"],
                                            alpha=settings["alpha"], iterations=settings["iterations"],
                                            random_state=settings["seed"], num_threads=threads, use_gpu=False,
                                            calculate_training_loss=False)
        model.fit(matrix, show_progress=False)
    return ALSModel(users=users, items=items, user_factors=np.asarray(model.user_factors),
                    item_factors=np.asarray(model.item_factors), settings=settings)


def fold_in(model: ALSModel, history: pd.DataFrame, *, threads: int = 0) -> ALSModel:
    """A copy of `model` with factors for the users of `history` (user_id, item_id), the item factors fixed: the
    solve of implicit's `partial_fit_users` in one batch (`threads` 0: all cores). Unknown items are left out (a user
    without a known item gets zero factors); known users are replaced in place, new ones appended in order."""
    check_columns(history, ("user_id", "item_id"), "history")
    missing = [key for key in ("factors", "regularization", "alpha") if key not in model.settings]
    if missing:
        raise InputError(f"model.settings lacks {', '.join(missing)}: a fold-in needs factors, regularization and "
                         "alpha")
    threads = check_int(threads, "threads")
    folded = pd.Index(pd.unique(history.user_id.to_numpy(dtype=object)), dtype=object)
    matrix = unary_matrix(history, folded, model.items, drop_unknown=True)
    with threadpool_limits(1, "blas"):
        factors = np.asarray(_solver(model, threads).recalculate_user(np.arange(len(folded)), matrix), dtype=np.float32)
    factors[np.diff(matrix.indptr) == 0] = 0.0
    where = positions(model.users, folded, "user", allow_unknown=True)
    new = where < 0
    user_factors = np.concatenate([model.user_factors, factors[new]]).astype(np.float32, copy=False)
    user_factors[where[~new]] = factors[~new]
    users = model.users.append(pd.Index(folded[new], dtype=object))
    return ALSModel(users=users, items=model.items, user_factors=user_factors, item_factors=model.item_factors,
                    settings=dict(model.settings))


def score(model: ALSModel, candidates: pd.DataFrame) -> np.ndarray:
    """Dot product of the user and item factors per candidate row (float32 arithmetic, returned as float64); 0 for
    an item without factors. A user without factors is an InputError (fold it in first)."""
    check_columns(candidates, ("user_id", "item_id"), "candidates")
    users = positions(model.users, candidates.user_id, "user")
    items = positions(model.items, candidates.item_id, "item", allow_unknown=True)
    scores = np.einsum("nd,nd->n", np.asarray(model.user_factors)[users],
                       np.asarray(model.item_factors)[np.maximum(items, 0)])
    return np.where(items >= 0, scores.astype(np.float64), 0.0)


def cap_pool(pool: pd.DataFrame, max_interactions: int, seed: int = 0) -> pd.DataFrame:
    """Whole users of `pool`, in `RandomState(seed).permutation` order of the sorted user ids, until their rows
    reach `max_interactions` (the user that reaches it included); all of `pool` when it has fewer rows. Rows keep
    the file order."""
    check_columns(pool, ("user_id", "item_id"), "pool")
    max_interactions = check_int(max_interactions, "max_interactions", minimum=1)
    if max_interactions >= len(pool):
        return pool.reset_index(drop=True)
    per_user = pool.groupby("user_id", sort=True).size()
    order = np.random.RandomState(check_seed(seed)).permutation(len(per_user))
    n_users = int(np.searchsorted(np.cumsum(per_user.to_numpy()[order]), max_interactions)) + 1
    return pool[pool.user_id.isin(per_user.index[order[:n_users]])].reset_index(drop=True)


def pool_model(pool: pd.DataFrame, *, factors: int, regularization: float, alpha: float, iterations: int,
               max_interactions: int | None, seed: int = 0, threads: int = 0, users: pd.Index | None = None,
               matrix_order: str = "appearance") -> tuple[ALSModel, int]:
    """(an items-only model, its number of training rows): ALS fitted on the (user_id, item_id) rows of `pool`,
    capped to whole users by `cap_pool` (None: the whole pool), or the rows of the pool users `users` when given
    (then `max_interactions` is not applied); users and items in order of first appearance (the benchmark's
    clicks_1m), or sorted with `matrix_order="sorted"` (the order sets the random initialisation). A fold-in needs
    only the item factors: the pool users' factors are not kept."""
    check_columns(pool, ("user_id", "item_id"), "pool")
    if matrix_order not in MATRIX_ORDERS:
        raise InputError(f"unknown matrix_order {matrix_order!r}: use {' or '.join(MATRIX_ORDERS)}")
    pairs = pool[["user_id", "item_id"]]
    if users is not None:
        if missing := len(pd.Index(users).difference(pd.Index(pairs.user_id.unique()))):  # counted: source ids
            raise InputError(f"{missing} of the {len(users)} train users are not pool users: pass users of this pool")
        pairs = pairs[pairs.user_id.isin(users)].reset_index(drop=True)
    elif max_interactions is not None:
        pairs = cap_pool(pairs, max_interactions, seed=seed)
    order = {"users": index(pairs.user_id), "items": index(pairs.item_id)} if matrix_order == "sorted" else {}
    model = fit(pairs, factors=factors, regularization=regularization, alpha=alpha, iterations=iterations, seed=seed,
                threads=threads, **order)
    return ALSModel(users=pd.Index([], dtype=object), items=model.items,
                    user_factors=np.empty((0, model.settings["factors"]), dtype=np.float32),
                    item_factors=model.item_factors, settings=model.settings), len(pairs)


def fold_in_scores(model: ALSModel, history: pd.DataFrame, candidates: pd.DataFrame, *,
                   threads: int = 0) -> np.ndarray:
    """Scores of the candidate rows (user_id, item_id) after folding in the candidate users' `history` rows (the
    other users' rows are left out); 0 for a user without a history item the model knows, and for an item without
    factors."""
    check_columns(history, ("user_id", "item_id"), "history")
    check_columns(candidates, ("user_id", "item_id"), "candidates")
    folded = fold_in(model, history[history.user_id.isin(candidates.user_id.unique())], threads=threads)
    known = candidates.user_id.isin(folded.users).to_numpy()
    scores = np.zeros(len(candidates))
    if known.any():
        scores[known] = score(folded, candidates[known])
    return scores


_pool_models: dict[tuple, tuple[ALSModel, int]] = {}  # the last pool model of the process (`benchmark_scores`)


def benchmark_scores(bench: Benchmark, dataset: str, split: str, candidates: pd.DataFrame, *, threads: int = 0,
                     cap_users: str = "draw", **settings) -> tuple[np.ndarray, int]:
    """(scores of `candidates`, the pool rows fitted): `pool_model` on the pool of `bench` (a link output's
    interactions/pool) with `settings`, then the split's history (the users' profile items) folded in with
    `fold_in_scores`. `cap_users` "table": a capped fit trains on the pool users of the dataset directory's
    `train_caps/n_train_interactions-<cap>` table instead of `cap_pool`'s draw. The pool model of the last call is
    kept, so the two splits of a dataset share one fit."""
    if cap_users not in CAP_USERS:
        raise InputError(f"unknown cap_users {cap_users!r}: use {' or '.join(CAP_USERS)}")
    key = (*bench.key(), dataset, identity.canonical_json({**settings, "cap_users": cap_users}), threads)
    if key not in _pool_models:
        users = cap_table_users(bench, dataset, settings.get("max_interactions")) if cap_users == "table" else None
        _pool_models.clear()
        _pool_models[key] = pool_model(bench.pool(dataset), threads=threads, users=users, **settings)
    model, n_interactions = _pool_models[key]
    history = bench.history(dataset, split)[["user_id", "item_id"]]
    return fold_in_scores(model, history, candidates, threads=threads), n_interactions


def cap_table(max_interactions: int | None) -> str:
    """The split name of the train_caps table of a cap: "n_train_interactions-<cap>"."""
    if max_interactions is None:
        raise InputError("--cap-users table needs a training cap (--max-interactions N): the train_caps tables are "
                         "per cap")
    return f"n_train_interactions-{check_int(max_interactions, 'max_interactions', minimum=1)}"


def cap_table_users(bench: Benchmark, dataset: str, max_interactions: int | None) -> pd.Index:
    """The pool users of the train_caps table of `max_interactions` (InputError without it)."""
    split = cap_table(max_interactions)
    if datasets.table_path(dataset, "train_caps", split) not in bench.manifest["files"]:
        raise InputError(f"--cap-users table reads train_caps/{split}, which {bench.root} has not for {dataset}: pass "
                         "a dataset directory built from source data with that cap, or leave the option out")
    users = bench.table(dataset, "train_caps", split, columns=["user_id"]).user_id
    if not users.is_unique or users.isna().any():
        raise InputError(f"train_caps/{split} of {dataset} lists a user twice or without id: rebuild it")
    return pd.Index(users.to_numpy(dtype=object), dtype=object)


def load_weights(bench: Benchmark, dataset: str, alpha: int) -> ALSModel:
    """The shipped factors `weights/<ds>/als-{1,40}.npz`: user rows = test then train profiles, item rows = the
    items table (the benchmark's als and als_alpha40 rows)."""
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.number)) or alpha not in WEIGHTS_ALPHAS:
        raise InputError(f"alpha must be one of {', '.join(map(str, WEIGHTS_ALPHAS))} for the shipped weights, not "
                         f"{alpha!r}")
    alpha = int(alpha)  # 1.0 and np.int64(40) name the files als-1 and als-40
    users = pd.Index(np.concatenate([bench.profiles(dataset, split).user_id.to_numpy(dtype=object)
                                     for split in datasets.SPLITS]), dtype=object)
    items = pd.Index(bench.items(dataset).item_id.to_numpy(dtype=object), dtype=object)
    rel = f"weights/{dataset}/als-{alpha}.npz"
    with np.load(bench.file(rel), allow_pickle=False) as arrays:
        user_factors, item_factors = arrays["users"], arrays["items"]
    if (user_factors.shape != (len(users), WEIGHTS_FACTORS) or item_factors.shape != (len(items), WEIGHTS_FACTORS)
            or not users.is_unique):
        raise IntegrityError(f"{rel} does not match the profiles and items tables of {dataset}: download the "
                             "benchmark again")
    return ALSModel(users=users, items=items, user_factors=user_factors, item_factors=item_factors,
                    settings=dict(WEIGHTS_SETTINGS, alpha=float(alpha)))


def _solver(model: ALSModel, threads: int):
    """An implicit CPU model holding the item factors, for `recalculate_user`."""
    cpu = require("implicit.cpu.als", "baselines")
    item_factors = np.ascontiguousarray(model.item_factors, dtype=np.float32)
    if item_factors.ndim != 2 or item_factors.shape != (len(model.items), int(model.settings["factors"])):
        raise InputError(f"item_factors has shape {item_factors.shape}, expected ({len(model.items)}, "
                         f"{model.settings['factors']})")
    solver = cpu.AlternatingLeastSquares(factors=int(model.settings["factors"]),
                                         regularization=float(model.settings["regularization"]),
                                         alpha=float(model.settings["alpha"]), num_threads=threads)
    solver.item_factors = item_factors
    return solver
