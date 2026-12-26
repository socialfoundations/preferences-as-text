"""The tag MLP of the benchmark (`categorical_mlp`) and the paper ([baselines] extra): scikit-learn's MLPClassifier
on the pair features [u * v, |u - v|], early stopping, balanced classes. Fits reproduce only with one thread and the
same BLAS (the reduction order changes the floating-point results). A change to the fits of the same settings
raises `tune.REVISIONS["mlp"]`.
"""
from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from textprefbench import datasets
from textprefbench.errors import InputError, check_int, check_number, check_seed, require
from textprefbench.models import tag_features
from textprefbench.models.matrix import positions, threadpool_limits
from textprefbench.models.sampling import Sampling, benchmark_training_pairs, negative_pool

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix
    from sklearn.neural_network import MLPClassifier

    from textprefbench.data import Benchmark
    from textprefbench.llm.profiles import ProfileSet
    from textprefbench.tags import TagSet

# L2 penalty and negatives per positive, selected on validation NDCG@10 in the paper.
PAPER_SETTINGS: Mapping[str, tuple[float, float]] = MappingProxyType({
    "amazon_movies_tv": (0.001, 5),
    "amazon_toys_games": (0.0001, 10),
    "amazon_digital_music": (0.01, 20),
    "goodreads_fantasy_paranormal": (0.01, 10),
    "goodreads_history_biography": (0.0001, 5),
    "goodreads_mystery_thriller_crime": (0.0001, 5),
})


def fit(X: csr_matrix, y: np.ndarray, *, hidden: tuple[int, ...] = (128,), alpha: float = 1e-4,
        learning_rate_init: float = 1e-3, max_iter: int = 500, validation_fraction: float = 0.1,
        seed: int = 0, threads: int = 1) -> MLPClassifier:
    """Fit an MLPClassifier (early stopping) on features `X` and 0/1 labels `y`, with balanced sample weights
    len(y) / (2 * count of the label), float64. Runs inside `threadpool_limits(threads)`."""
    neural = require("sklearn.neural_network", "baselines")
    y = np.asarray(y)
    if y.ndim != 1 or len(y) != X.shape[0] or not np.isin(y, (0, 1)).all():
        raise InputError(f"y must hold one label 0 or 1 per row of X ({X.shape[0]} rows)")
    counts = np.bincount(y.astype(np.intp), minlength=2)
    if (counts == 0).any():
        raise InputError("y needs both labels 0 and 1 to fit the MLP")
    hidden = tuple(check_int(size, "hidden layer size", minimum=1) for size in hidden)
    model = neural.MLPClassifier(hidden_layer_sizes=hidden, alpha=check_number(alpha, "alpha", positive=False),
                                 learning_rate_init=check_number(learning_rate_init, "learning_rate_init"),
                                 max_iter=check_int(max_iter, "max_iter", minimum=1), early_stopping=True,
                                 validation_fraction=check_number(validation_fraction, "validation_fraction"),
                                 random_state=check_seed(seed))
    weights = (len(y) / (2.0 * counts))[y.astype(np.intp)]
    with threadpool_limits(check_int(threads, "threads", minimum=1)):
        model.fit(X, y, sample_weight=weights)
    return model


def predict(model: MLPClassifier, X: csr_matrix, *, threads: int = 1) -> np.ndarray:
    """P(label 1) per row of `X`, float64, inside `threadpool_limits(threads)`."""
    with threadpool_limits(check_int(threads, "threads", minimum=1)):
        return model.predict_proba(X)[:, 1].astype(np.float64)


def check_pool_tags(bench: Benchmark, dataset: str, split: str, negatives_from: str, tagged: pd.Index) -> None:
    """InputError unless the items with tags of `split`, `tagged`, include every item negatives are drawn from (the
    item tags tag the items table: only a catalogue pool can have untagged items)."""
    if negatives_from == "items":
        return
    drawn = negative_pool(bench, dataset, negatives_from)[0]
    if untagged := int((~drawn.isin(tagged)).sum()):
        raise InputError(f"--negatives-from {negatives_from} draws negatives from {len(drawn)} items of {dataset}, "
                         f"{untagged} of which the item tags of {split} do not tag: derive tags of those items "
                         f"with `textprefbench tags --items {negatives_from}` and pass --tags")


def benchmark_mlp(bench: Benchmark, dataset: str, split: str = "test", *, alpha: float | None = None,
                  negatives_per_positive: float | None = None, hidden: tuple[int, ...] = (128,),
                  seed: int = 0, sampling: Sampling = "popularity", profiles: ProfileSet | None = None,
                  tags: TagSet | None = None, allow_missing: bool = False, negatives_from: str = "items",
                  heldout_positives: bool = False, exclude_from_negatives: str = "candidates",
                  shuffle_pairs: bool = False) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """(candidates in file order, float64 scores aligned with them, fit settings) of the MLP fitted on
    `sampling.benchmark_training_pairs` (HF categorical_mlp.fit_and_score; its four options pass through), one
    thread. `alpha` and `negatives_per_positive` default to PAPER_SETTINGS; the settings name `sampling` only when it
    is "random", and the options only when not their default. Features:
    `tag_features.benchmark_features`, whose item tags must tag every item negatives are drawn from. Predictions run
    in `user_order` batches, as the reference run."""
    datasets.check_split(split)
    paper = PAPER_SETTINGS.get(dataset)
    if paper is None and (alpha is None or negatives_per_positive is None):
        raise InputError(f"{dataset} has no tuned settings: pass alpha and negatives_per_positive")
    alpha = paper[0] if alpha is None else alpha
    negatives_per_positive = paper[1] if negatives_per_positive is None else negatives_per_positive
    hidden = tuple(hidden)
    space, users, items = tag_features.benchmark_features(bench, dataset, split, profiles=profiles, tags=tags,
                                                          allow_missing=allow_missing)
    check_pool_tags(bench, dataset, split, negatives_from, items.ids)
    pairs = benchmark_training_pairs(bench, dataset, split, negatives_per_positive, seed, sampling=sampling,
                                     negatives_from=negatives_from, heldout_positives=heldout_positives,
                                     exclude_from_negatives=exclude_from_negatives, shuffle_pairs=shuffle_pairs)
    y = pairs.label.to_numpy()
    with threadpool_limits(1):
        model = fit(tag_features.pair_features(users, items, pairs), y, hidden=hidden, alpha=alpha, seed=seed)
        candidates = bench.candidates(dataset, split)
        position = positions(pd.Index(bench.user_order(dataset, split), dtype=object), candidates.user_id, "user")
        order = np.argsort(position, kind="stable")
        ordered = predict(model, tag_features.pair_features(users, items, candidates.iloc[order]))
    scores = np.empty_like(ordered)
    scores[order] = ordered
    settings = {"split": split, "alpha": alpha, "negatives_per_positive": negatives_per_positive,
                "hidden": list(hidden), "seed": seed, "n_pairs": len(y), "n_positive": int(y.sum()),
                "n_tags": len(space.tags), "epochs": int(model.n_iter_)}
    if sampling != "popularity":  # the published rows (HF categorical_mlp) have no sampling key
        settings = {**settings, "sampling": sampling}
    options = {"negatives_from": (negatives_from, "items"), "heldout_positives": (heldout_positives, False),
               "exclude_from_negatives": (exclude_from_negatives, "candidates"),
               "shuffle_pairs": (shuffle_pairs, False)}
    settings.update({name: value for name, (value, default) in options.items() if value != default})
    return candidates, scores, settings
