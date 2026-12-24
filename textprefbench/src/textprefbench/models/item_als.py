"""Item-based implicit ALS on pooled item co-occurrences and profile edges ([baselines] extra).

The first block of rows represents items, one column per benchmark item: for each item pair shared by at least
MIN_SUPPORT pool users, its off-diagonal entries are the number of those users. The second block holds the train and
test profile rows, one entry per profile item. Both blocks are learned jointly; a score is the dot product of the
profile's and the item's factors. It has no reference row: the benchmark reports it only.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from textprefbench import datasets
from textprefbench.errors import (
    InputError,
    IntegrityError,
    check_int,
    check_number,
    check_seed,
    require,
)
from textprefbench.models.matrix import check_columns, positions, threadpool_limits

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix

    from textprefbench.data import Benchmark

MIN_SUPPORT = 5  # pool users per co-occurring pair


def build_matrix(items: pd.Index, cooccurrences: pd.DataFrame,
                 history: pd.DataFrame) -> tuple[csr_matrix, pd.Index]:
    """[C + C^T ; binary history] as float32 CSR, and the profile users of the second block (sorted).

    `cooccurrences`: item_id < other_item_id (in `items` order), n_users >= MIN_SUPPORT, each pair once; `history`:
    user_id, item_id, each pair once.
    """
    sparse = require("scipy.sparse", "baselines")
    check_columns(cooccurrences, ("item_id", "other_item_id", "n_users"), "cooccurrences")
    check_columns(history, ("user_id", "item_id"), "history")
    left = positions(items, cooccurrences.item_id, "item")
    right = positions(items, cooccurrences.other_item_id, "item")
    counts = cooccurrences.n_users.to_numpy(dtype=np.float32)
    if (left >= right).any() or (counts < MIN_SUPPORT).any():
        raise InputError(f"cooccurrences: expected distinct, ordered item pairs supported by at least {MIN_SUPPORT} "
                         "users")
    upper = sparse.csr_matrix((counts, (left, right)), shape=(len(items), len(items)))
    if upper.nnz != len(cooccurrences):
        raise InputError("cooccurrences lists an item pair twice: pass each pair once")
    users = pd.Index(history.user_id.unique()).sort_values()
    rows = positions(users, history.user_id, "user")
    cols = positions(items, history.item_id, "item")
    edges = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(users), len(items)))
    if edges.nnz != len(history):
        raise InputError("history lists a profile item twice for one user: pass each pair once")
    return sparse.vstack((upper + upper.T, edges), format="csr"), users


def fit_score(bench: Benchmark, dataset: str, *, alpha: float = 1.0, factors: int = 100, iterations: int = 15,
              regularization: float = 0.01, seed: int = 0, threads: int = 3) -> dict[str, np.ndarray]:
    """Fit on one dataset and score the candidates of both splits: split -> float64 scores in candidate file order.
    `threads`: threads of implicit; BLAS runs on one thread."""
    settings = {"factors": check_int(factors, "factors", minimum=1),
                "iterations": check_int(iterations, "iterations", minimum=1),
                "regularization": check_number(regularization, "regularization", positive=False),
                "alpha": check_number(alpha, "alpha"), "random_state": check_seed(seed),
                "num_threads": check_int(threads, "threads")}
    items = pd.Index(bench.items(dataset).item_id).sort_values()
    history = pd.concat([bench.history(dataset, split)[["user_id", "item_id"]] for split in datasets.SPLITS])
    matrix, users = build_matrix(items, bench.cooccurrences(dataset), history)
    del history
    als = require("implicit.als", "baselines")
    with threadpool_limits(1, "blas"):  # implicit runs its own threads
        model = als.AlternatingLeastSquares(**settings, use_gpu=False)
        model.fit(matrix, show_progress=False)
    scores = {}
    for split in datasets.SPLITS:
        candidates = bench.candidates(dataset, split)
        rows = len(items) + positions(users, candidates.user_id, "user")
        cols = positions(items, candidates.item_id, "item")
        values = np.einsum("nd,nd->n", model.user_factors[rows], model.item_factors[cols])
        if not np.isfinite(values).all():
            raise IntegrityError(f"item ALS gave non-finite scores on {dataset} {split}: lower alpha or check the "
                                 "inputs")
        scores[split] = values.astype(np.float64)
    return scores
