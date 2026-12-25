"""The paper's models on a dataset directory of `llms_for_md.protocol.build_dataset`.

`MODELS` maps the job files' model names to functions that score a split's candidate rows (in their order) and
describe the fit for eval_stats.json; a name containing "/" (`azure/gpt-5`, `bifrost/<model>`) is an API LLM, scored
by `run_llm` through the package's runner and stored under a run folder (resumable). Every model reads the
dataset directory only: training users = the pool (`interactions/pool`), or `params["train_users"]` for the
paper's train caps (`llms_for_md.protocol.train_cap`). `run(..., n_eval_users=N)` scores the paper's subsample of the
evaluated users (`eval_candidates`).

Two transforms stay paper-side because eval_stats.json and the golden test depend on them: popularity as float32
log1p per-user min-max (`paper_popularity`), and CF scores as the user row times the item factors, per-user min-max
when outside [0, 1] (`paper_cf_scores`).
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from textprefbench import datasets
from textprefbench.errors import InputError, check_int, check_number, check_seed, counted
from textprefbench.models import als, matrix, mlp, simple, tag_features

if TYPE_CHECKING:
    from textprefbench.data import Benchmark
    from textprefbench.llm.backends import Backend

logger = logging.getLogger(__name__)
PAPER_SEED = 123            # the seed of every paper job (split and models)
PAPER_SPLITS = {"train": "validation", "test": "test"}   # dataset split -> the paper's name of it
ALS_MODEL = "AlternatingLeastSquares"
DEFAULT_ATTEMPTS = 2        # requests per pair of an LLM run: the paper's first try plus one retry of an invalid answer
# classifier_details.class_name of LLM results: the paper's (Goodreads/Amazon)UserItemInteractionLLMClassifier results
# end with it, and the figures and tables find the Text row by it
LLM_CLASS_NAME = "UserItemInteractionLLMClassifier"


@dataclass(frozen=True)
class Scored:
    """`scores`: one per candidate row, in order (the dtype of the paper's model: float32 for popularity, CF and the
    MLP, float64 for random scores; LLM scores are float64, float32 at the tag). `details`: eval_stats.json
    "classifier_details". `data_details`: what the model adds to "data_details" (the training users of a train cap,
    the eval-user subsample). `stats`: more top-level eval_stats.json keys (`api_stats` of an API LLM).
    `candidates`: the scored rows (`run` sets it)."""
    scores: np.ndarray
    details: dict
    data_details: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
    candidates: pd.DataFrame | None = None


# ── parameters ──────────────────────────────────────────────────────────────

def _params(model_name: str, params: Mapping | None, defaults: Mapping) -> dict:
    """`params` over `defaults`; a key without a default is an InputError naming the accepted ones."""
    if params is None:
        params = {}
    if not isinstance(params, Mapping):
        raise InputError(f"params of {model_name} must be a mapping of parameter names to values")
    if unknown := sorted(map(str, set(params) - set(defaults))):
        raise InputError(f"{model_name} takes no parameter {', '.join(unknown)}: use "
                         f"{', '.join(sorted(defaults)) or 'none'}")
    return {**defaults, **params}


# ── training data ───────────────────────────────────────────────────────────

def training_pool(bench: Benchmark, dataset: str, train_users: Collection[str] | None = None
                  ) -> tuple[pd.DataFrame, dict]:
    """(the training users' interactions, the data_details of a cap): all pool rows (user_id, item_id, rating), or
    those of `train_users` (pool users; the paper's train caps), with n_train_users_actual and
    n_train_interactions_actual."""
    pool = bench.pool(dataset)
    if train_users is None:
        return pool, {}
    if isinstance(train_users, str) or not isinstance(train_users, Collection):
        raise InputError("train_users must be a collection of pool user ids, e.g. protocol.train_cap(...)")
    wanted = pd.Index(list(train_users), dtype=object)
    if not wanted.is_unique:
        raise InputError("train_users lists a user twice: pass each pool user once")
    if missing := len(wanted.difference(pd.Index(pool.user_id.unique(), dtype=object))):  # counted: source ids
        raise InputError(f"{counted(missing, 'train user')} of train_users not in the pool of {dataset}: pass the pool "
                         "users of protocol.train_cap for this dataset")
    rows = pool[pool.user_id.isin(wanted)].reset_index(drop=True)
    return rows, {"n_train_interactions_actual": len(rows), "n_train_users_actual": len(wanted)}


def eval_candidates(bench: Benchmark, dataset: str, split: str, *, n_eval_users: int | None = None,
                    seed: int = PAPER_SEED) -> pd.DataFrame:
    """The candidate rows (user_id, item_id, label int8) a paper run scores, checked as `Benchmark.candidates`
    except that the profiles may cover other users (the paper's baselines never read them; see the models).

    `n_eval_users` None: every row, in file order. Else the paper's subsample (`sample_eval_points_by_user_id` of
    the old scripts): the users sorted by id, `RandomState(seed).choice(n_users, n_eval_users, replace=False)`, the
    chosen positions sorted; rows in that (sorted id) order, each user's rows in file order. With more users asked
    for than the split has, every row in file order (the paper's warning case)."""
    frame = bench.candidates(dataset, split, check_profiles=False)
    if n_eval_users is None:
        return frame
    wanted, seed = check_int(n_eval_users, "n_eval_users", minimum=1), check_seed(seed)
    users = sorted(map(str, frame.user_id.unique()))
    if wanted > len(users):
        logger.warning("%s (%s): %d eval users asked for, %d available; using all of them", dataset, split, wanted,
                       len(users))
        return frame
    chosen = np.sort(np.random.RandomState(seed).choice(len(users), size=wanted, replace=False))
    rank = pd.Series(np.arange(wanted), index=pd.Index([users[k] for k in chosen], dtype=object))
    rows = frame[frame.user_id.astype(str).isin(rank.index)]
    order = np.argsort(rank[rows.user_id.astype(str)].to_numpy(), kind="stable")
    return rows.iloc[order].reset_index(drop=True)


def rated(rows: pd.DataFrame) -> pd.DataFrame:
    """The rows with a positive rating: the nonzero cells of the paper's user-item matrix."""
    return rows[pd.to_numeric(rows.rating, errors="coerce").gt(0).to_numpy(dtype=bool, na_value=False)]


def read_pairs(path: Path | str) -> pd.DataFrame:
    """A training-pairs file (Parquet or CSV: user_id, item_id, label 0/1), ids as strings, in file order."""
    path = Path(path)
    if not path.is_file():
        raise InputError(f"training pairs {path} not found: write them with scripts/generate_train_tabular_pairs.py")
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path)
    else:
        frame = pd.read_csv(path, dtype={"user_id": str, "item_id": str})
    if missing := [c for c in ("user_id", "item_id", "label") if c not in frame.columns]:
        raise InputError(f"{path} lacks the columns {', '.join(missing)}: it needs user_id, item_id, label")
    frame = frame[["user_id", "item_id", "label"]]
    if frame[["user_id", "item_id"]].isna().to_numpy().any() or not frame.label.isin([0, 1]).all():
        raise InputError(f"{path}: every row needs a user_id, an item_id and a label 0 or 1")
    return pd.DataFrame({"user_id": frame.user_id.astype(str).to_numpy(dtype=object),
                         "item_id": frame.item_id.astype(str).to_numpy(dtype=object),
                         "label": frame.label.to_numpy(dtype=np.int8)})


def validate_train_pairs_for_split(train_pairs: Path | str | None, split: str) -> None:
    """The leak guard of the categorical MLP: training pairs never come from an eval-points file, and a train-split
    (validation) run trains on profile-only pairs, so the held-out validation interactions it is scored on are not
    training positives (that inflates validation NDCG@10 and corrupts model selection)."""
    if train_pairs is None:
        return
    name = Path(train_pairs).name
    if name.startswith("eval-points"):
        raise InputError(f"training data leak: train_pairs {name!r} is an eval-points file; use a training-pairs "
                         "file (val_pairs_*_profile-only for validation, val_test_pairs_* for test)")
    if split == "train" and "profile-only" not in name:
        raise InputError(f"validation training data leak: train_pairs {name!r} holds held-out validation "
                         "interactions as positives; use val_pairs_<strategy>_<ratio>_profile-only")
    if split == "test" and not name.startswith("val_test_pairs"):
        logger.warning("Test run trains on %r rather than a val_test_pairs_* file; this is not a leak, but the "
                       "selected test model is expected to train on all validation-user interactions plus test-user "
                       "profile interactions (val_test_pairs_*).", name)


def check_pairs_against_candidates(pairs: pd.DataFrame, candidates: pd.DataFrame, where: str) -> None:
    """The content check of the leak guard (the file-name rules of `validate_train_pairs_for_split` are a hint):
    no training positive may be a positive candidate of the evaluated split. Negatives may coincide with candidates
    (the paper's samplers allowed it unless asked to exclude them)."""
    positives = pairs.loc[pairs.label == 1, ["user_id", "item_id"]]
    hits = positives.merge(candidates.loc[candidates.label == 1, ["user_id", "item_id"]].astype(str),
                           on=["user_id", "item_id"])
    if len(hits):
        raise InputError(f"training data leak: {len(hits)} positives of {where} are positive candidates of the "
                         f"evaluated split (the first: item {hits.item_id.iloc[0]!r}); train on profile-only pairs "
                         "for validation and on val_test_pairs_* for test")


# ── paper transforms ────────────────────────────────────────────────────────

def user_rows(users: np.ndarray | pd.Series) -> list[np.ndarray]:
    """Row positions of each user (in row order), users in order of first appearance."""
    codes, uniques = pd.factorize(np.asarray(users, dtype=object))
    if not len(uniques):
        return []
    order = np.argsort(codes, kind="stable")
    return np.split(order, np.cumsum(np.bincount(codes, minlength=len(uniques)))[:-1])


def paper_popularity(counts: np.ndarray, users: np.ndarray) -> np.ndarray:
    """The paper's popularity scores (`PopularityClassifier`): float32 log1p of each row's count, min-max scaled per
    user (`users`: the user of each row), zeros for a user whose counts are all equal."""
    counts = np.asarray(counts)
    if counts.ndim != 1 or len(counts) != len(users):
        raise InputError("counts and users must be 1-D and of one length (one per candidate row)")
    logs = np.log1p(counts.astype(np.float32))
    scores = np.zeros_like(logs)
    for rows in user_rows(users):
        values = logs[rows]
        low, high = values.min(), values.max()
        if high != low:
            scores[rows] = (values - low) / (high - low)
    return scores


def paper_cf_scores(model: als.ALSModel, candidates: pd.DataFrame) -> np.ndarray:
    """The paper's CF scores (`CollaborativeFilteringClassifier`), float32: per user, its factor row times the item
    factors (one matrix-vector product, as the paper) gathered at the candidates; 0 for an item without factors and
    for every item of a user without factors; min-max scaled per user only when outside [0, 1] (zeros if constant).
    BLAS runs on one thread."""
    matrix.check_columns(candidates, ("user_id", "item_id"), "candidates")
    users = model.users.get_indexer(candidates.user_id.to_numpy(dtype=object))
    items = model.items.get_indexer(candidates.item_id.to_numpy(dtype=object))
    scores = np.zeros(len(candidates), dtype=np.float32)
    with matrix.threadpool_limits(1, "blas"):  # as the fit: OpenBLAS's sums depend on its thread count
        for rows in user_rows(candidates.user_id):
            if users[rows[0]] < 0:
                continue
            row = model.user_factors[users[rows[0]]] @ model.item_factors.T
            known = items[rows] >= 0
            values = np.zeros(len(rows), dtype=np.float32)
            values[known] = row[items[rows][known]]
            low, high = values.min(), values.max()
            if low < 0 or high > 1:
                values = np.zeros_like(values) if high == low else (values - low) / (high - low)
            scores[rows] = values
    return scores


# ── models ──────────────────────────────────────────────────────────────────

def _candidates(bench: Benchmark, dataset: str, split: str, candidates: pd.DataFrame | None) -> pd.DataFrame:
    """The rows to score: `candidates` (from `run`), else every candidate row of the split (`eval_candidates`)."""
    return eval_candidates(bench, dataset, split) if candidates is None else candidates


def random_baseline(bench: Benchmark, dataset: str, split: str, params: Mapping | None = None, *,
                    candidates: pd.DataFrame | None = None) -> Scored:
    """`RandomState(seed).random` over the candidate rows in order (the paper's one generator across users)."""
    values = _params("random_baseline", params, {"seed": PAPER_SEED})
    seed = check_seed(values["seed"])
    candidates = _candidates(bench, dataset, split, candidates)
    return Scored(simple.random_scores(candidates, seed), {"class_name": "RandomClassifier", "seed": seed})


def review_count_baseline(bench: Benchmark, dataset: str, split: str, params: Mapping | None = None, *,
                          candidates: pd.DataFrame | None = None) -> Scored:
    """Popularity: the number of training users who rated the item, as `paper_popularity`."""
    values = _params("review_count_baseline", params, {"train_users": None})
    rows, data = training_pool(bench, dataset, values["train_users"])
    candidates = _candidates(bench, dataset, split, candidates)
    counts = simple.popularity_scores(candidates, simple.item_counts(rated(rows)))
    details = {"class_name": "PopularityClassifier", "popularity_type": "count", "oracle": False,
               "interactions_matrix_shape": [rows.user_id.nunique(), rows.item_id.nunique()]}
    return Scored(paper_popularity(counts, candidates.user_id.to_numpy(dtype=object)), details, data)


CF_DEFAULTS = MappingProxyType({"factors": 100, "regularization": 0.01, "iterations": 15, "alpha": 1.0,
                                "seed": PAPER_SEED, "train_users": None, "threads": 0})


def fit_paper_cf(bench: Benchmark, dataset: str, split: str, params: Mapping | None = None
                 ) -> tuple[als.ALSModel, dict, dict]:
    """(ALS fitted on the training users and folded in for the split's users, model_kwargs, data_details: those of
    `training_pool` and n_profile_interactions_actual, the split's profile interactions, rated or not).

    As the paper: users and items of the matrix in sorted id order, items = every item of the training users, a
    cell 1 where the user rated the item; every user of the split (of profile_interactions, in split order, also
    with an eval-user subsample) folded in from the rated profile items the model knows, zero factors for a user
    without one (the user still counts in the matrix shape).

    Differences: the paper stored a training user's unrated or repeated interactions as explicit cells (0 for
    unrated), which implicit treats differently from an absent cell (confidence 0 against the default weight 1);
    here they are absent cells (`models.als` takes unary pairs). The pools of the paper's six datasets have
    neither, so this changes nothing there.

    Scores match the paper's to 1e-6 only on a CPU with the OpenBLAS kernels of the paper's run and where its BLAS
    thread count did not matter; the fit and the scores run BLAS on one thread (docs/paper_reproduction.md,
    "Differences from the tag"). `threads` (implicit's) never changes the scores."""
    values = _params("collaborative_filtering_baseline", params, CF_DEFAULTS)
    rows, data = training_pool(bench, dataset, values["train_users"])
    kwargs: dict[str, Any] = {
        "factors": check_int(values["factors"], "factors", minimum=1),
        "regularization": check_number(values["regularization"], "regularization", positive=False),
        "iterations": check_int(values["iterations"], "iterations", minimum=1),
        "alpha": check_number(values["alpha"], "alpha"),
        "random_state": check_seed(values["seed"])}
    threads = check_int(values["threads"], "threads")
    model = als.fit(rated(rows), users=matrix.index(rows.user_id), items=matrix.index(rows.item_id),
                    factors=kwargs["factors"], regularization=kwargs["regularization"], alpha=kwargs["alpha"],
                    iterations=kwargs["iterations"], seed=kwargs["random_state"], threads=threads)
    profile = bench.profile_interactions(dataset, split)
    data = {**data, "n_profile_interactions_actual": len(profile)}
    users = pd.Index(pd.unique(profile.user_id.to_numpy(dtype=object)), dtype=object)
    model = als.fold_in(model, rated(profile)[["user_id", "item_id"]], threads=threads)
    if len(without := users.difference(model.users, sort=False)):   # no rated profile item: zero factors
        model = als.ALSModel(users=model.users.append(without), items=model.items, settings=model.settings,
                             user_factors=np.concatenate([model.user_factors, np.zeros(
                                 (len(without), model.user_factors.shape[1]), dtype=np.float32)]),
                             item_factors=model.item_factors)
    return model, kwargs, data


def collaborative_filtering_baseline(bench: Benchmark, dataset: str, split: str, params: Mapping | None = None, *,
                                     candidates: pd.DataFrame | None = None) -> Scored:
    """Implicit ALS (`fit_paper_cf`) scored by `paper_cf_scores`."""
    candidates = _candidates(bench, dataset, split, candidates)
    model, kwargs, data = fit_paper_cf(bench, dataset, split, params)
    details = {"class_name": "CollaborativeFilteringClassifier", "model_name": ALS_MODEL, "model_kwargs": kwargs,
               "seed": kwargs["random_state"],
               "interactions_matrix_shape": [len(model.users), len(model.items)]}
    return Scored(paper_cf_scores(model, candidates), details, data)


MLP_DEFAULTS = MappingProxyType({"train_pairs": None, "scoring_function": "interaction_mlp",
                                 "hidden_layer_sizes": (64,), "learning_rate_init": 0.001, "alpha": 0.0001,
                                 "max_iter": 500, "seed": PAPER_SEED, "threads": 1})


def with_zero_rows(encoded: tag_features.Encoded, ids: pd.Series | np.ndarray) -> tag_features.Encoded:
    """`encoded` with a zero row for each id of `ids` it has no row for: the paper's feature vector of a user
    without a profile or an item without tags (`get_user_features` / `get_item_features`)."""
    from scipy import sparse

    wanted = pd.Index(pd.unique(np.asarray(ids, dtype=object)), dtype=object)
    missing = wanted.difference(encoded.ids, sort=False)
    if not len(missing):
        return encoded
    zeros = sparse.csr_matrix((len(missing), encoded.matrix.shape[1]), dtype=np.float32)
    return tag_features.Encoded(ids=encoded.ids.append(missing),
                                matrix=sparse.vstack([encoded.matrix, zeros], format="csr"))


def _zero_rows(encoded: tag_features.Encoded) -> pd.Index:
    """The ids whose feature row is all zero (no profile or item tags, or an empty tag list)."""
    return encoded.ids[np.asarray(encoded.matrix.getnnz(axis=1)) == 0]


def supervised_tabular_baseline(bench: Benchmark, dataset: str, split: str, params: Mapping | None = None, *,
                                candidates: pd.DataFrame | None = None) -> Scored:
    """The categorical MLP: binary tag features of the profiles (train, and test for split test) and of the items
    (the split's tag vocabulary), [u * v, |u - v|] into scikit-learn's MLPClassifier with balanced weights and
    early stopping, fitted on `train_pairs` (scripts/generate_train_tabular_pairs.py). As the paper, a user without
    a profile and an item without tags get zero features (`with_zero_rows`), in the training pairs and the
    candidates; a training positive that is a positive candidate of the split is refused (a leak)."""
    values = _params("supervised_tabular_baseline", params, MLP_DEFAULTS)
    if values["scoring_function"] != "interaction_mlp":
        raise InputError(f"scoring_function {values['scoring_function']!r} is not ported: use interaction_mlp "
                         "(the other scorers live at the tag paper-reproduction)")
    if values["train_pairs"] is None:
        raise InputError("supervised_tabular_baseline needs train_pairs, a file of "
                         "scripts/generate_train_tabular_pairs.py")
    validate_train_pairs_for_split(values["train_pairs"], split)
    hidden = values["hidden_layer_sizes"]
    if isinstance(hidden, (str, bytes)) or not isinstance(hidden, Sequence):
        raise InputError(f"hidden_layer_sizes must be a list of layer sizes, not {hidden!r}")
    hidden = tuple(check_int(size, "hidden layer size", minimum=1) for size in hidden)
    seed, threads = check_seed(values["seed"]), check_int(values["threads"], "threads", minimum=1)
    pairs = read_pairs(values["train_pairs"])
    check_pairs_against_candidates(pairs, eval_candidates(bench, dataset, split), str(values["train_pairs"]))
    candidates = _candidates(bench, dataset, split, candidates)
    space, profiled, tagged = tag_features.benchmark_features(bench, dataset, split)
    users = with_zero_rows(profiled, np.concatenate([pairs.user_id.to_numpy(dtype=object),
                                                     candidates.user_id.to_numpy(dtype=object)]))
    items = with_zero_rows(tagged, np.concatenate([pairs.item_id.to_numpy(dtype=object),
                                                   candidates.item_id.to_numpy(dtype=object)]))
    untagged = _zero_rows(items)  # no row in item_tags, or an empty tag list
    if any(zero := (len(_zero_rows(users)), len(untagged))):
        logger.warning("%s (%s): %d users without a profile or tags and %d items without tags get zero features "
                       "(%d of the %d training pairs; the paper's item tags cover the catalogue)", dataset, split,
                       *zero, int(pairs.item_id.isin(untagged).sum()), len(pairs))
    labels = pairs.label.to_numpy()
    train = tag_features.pair_features(users, items, pairs)
    model = mlp.fit(train, labels, hidden=hidden,
                    alpha=check_number(values["alpha"], "alpha", positive=False),
                    learning_rate_init=check_number(values["learning_rate_init"], "learning_rate_init"),
                    max_iter=check_int(values["max_iter"], "max_iter", minimum=1), seed=seed, threads=threads)
    scores = mlp.predict(model, tag_features.pair_features(users, items, candidates), threads=threads)
    accuracy = float(np.mean((mlp.predict(model, train, threads=threads) > 0.5) == labels))
    details = {"class_name": "SupervisedTabularClassifier", "scoring_function": "interaction_mlp",
               "class_weight": "balanced", "feature_encoding": "binary", "hidden_layer_sizes": list(hidden),
               "learning_rate_init": float(values["learning_rate_init"]), "alpha": float(values["alpha"]),
               "max_iter": int(values["max_iter"]), "seed": seed, "train_pairs": str(values["train_pairs"]),
               "vocabulary_size": len(space.tags), "n_items": len(tagged.ids) - len(_zero_rows(tagged)),
               "n_users": len(profiled.ids) - len(_zero_rows(profiled)),
               "training_stats": {"scoring_function": "interaction_mlp", "n_samples": len(labels),
                                  "n_features": int(train.shape[1]), "n_positive": int(labels.sum()),
                                  "n_negative": int(len(labels) - labels.sum()),
                                  "train_accuracy": round(accuracy, 4), "epochs": int(model.n_iter_)}}
    return Scored(scores.astype(np.float32), details)


MODELS: Mapping[str, Callable[..., Scored]] = MappingProxyType({
    "random_baseline": random_baseline,
    "review_count_baseline": review_count_baseline,
    "collaborative_filtering_baseline": collaborative_filtering_baseline,
    "supervised_tabular_baseline": supervised_tabular_baseline,
})


def is_llm(model_name: str) -> bool:
    """Whether `model_name` is an API LLM (a provider-qualified name such as azure/gpt-5 or bifrost/<model>)."""
    return isinstance(model_name, str) and "/" in model_name


def run(model_name: str, bench: Benchmark, dataset: str, split: str, params: Mapping | None = None, *,
        out: Path | None = None, n_eval_users: int | None = None, eval_seed: int = PAPER_SEED,
        steal_lock: bool = False) -> Scored:
    """Score the candidates of `split` with `model_name` (MODELS, or an API LLM stored under `out`).

    `n_eval_users`: score only the paper's subsample of the split's users (`eval_candidates` with `eval_seed`, the
    job's seed), in its order; data_details then records n_eval_users and eval_users_seed. The returned Scored
    holds the scored rows (`candidates`). `steal_lock`: an API LLM takes over the run folder's lock (`run_llm`)."""
    if split not in datasets.SPLITS:
        raise InputError(f"unknown split {split!r}: use train (the paper's validation users) or test")
    if is_llm(model_name) and out is None:
        raise InputError(f"{model_name} is an API LLM: pass a run folder (out) for its answers")
    if not is_llm(model_name) and model_name not in MODELS:
        import difflib

        close = difflib.get_close_matches(str(model_name), MODELS, n=1)
        hint = f"did you mean {close[0]}?" if close else (f"use one of {', '.join(MODELS)} or an API LLM: "
                                                          "openai/<model>, azure/<deployment> or bifrost/<model>")
        raise InputError(f"unknown model {model_name!r}: {hint}")
    candidates = eval_candidates(bench, dataset, split, n_eval_users=n_eval_users, seed=eval_seed)
    if is_llm(model_name):
        scored = run_llm(model_name, bench, dataset, split, out, params, candidates=candidates, steal_lock=steal_lock)
    elif steal_lock:
        raise InputError(f"steal_lock is for the run folders of API LLMs, not for {model_name}")
    else:
        scored = MODELS[model_name](bench, dataset, split, params, candidates=candidates)
    data = dict(scored.data_details)
    if n_eval_users is not None:
        data |= {"n_eval_users": int(n_eval_users), "eval_users_seed": int(eval_seed)}
    return replace(scored, data_details=data, candidates=candidates)


def score(model_name: str, bench: Benchmark, dataset: str, split: str, params: Mapping | None = None, *,
          out: Path | None = None, n_eval_users: int | None = None, eval_seed: int = PAPER_SEED) -> np.ndarray:
    """The scores of `run`, one per scored candidate row, in order."""
    return run(model_name, bench, dataset, split, params, out=out, n_eval_users=n_eval_users,
               eval_seed=eval_seed).scores


# ── API LLMs ────────────────────────────────────────────────────────────────

LLM_DEFAULTS = MappingProxyType({"attempts": DEFAULT_ATTEMPTS, "seed": PAPER_SEED, "temperature": None,
                                 "max_api_rpm": 500, "max_api_tpm": 2_000_000, "workers": 16, "timeout_s": 600,
                                 "max_requests": None, "set": ()})


def request_overrides(extra: Sequence[str], *, seed: int | None, temperature: float | None) -> list[str]:
    """The settings overrides `extra` with request.seed first and request.temperature last (None: left out)."""
    overrides = list(extra)
    if seed is not None:
        overrides.insert(0, f"request.seed={seed}")
    if temperature is not None:
        overrides.append(f"request.temperature={temperature}")
    return overrides


# How run_llm's messages name the client limits: the --param keys of scripts/run_eval.py (LLM_DEFAULTS).
LLM_FLAGS = MappingProxyType({"max_rpm": "--param max_api_rpm", "max_tpm": "--param max_api_tpm",
                              "workers": "--param workers", "timeout_s": "--param timeout_s",
                              "max_requests": "--param max_requests"})


def api_backend(model_name: str, settings, *, max_rpm: int, max_tpm: int, workers: int, timeout_s: float,
                max_requests: int | None, flags: Mapping[str, str] | None = None) -> Backend:
    """The package's ChatAPIBackend for `model_name` with the gateway routing of `llms_for_md.llm_providers`;
    `flags`: how its messages name the limits, the options of the calling command (ChatAPIBackend). They name the
    gateway's root by its variable, from which `llm_providers` takes it."""
    from textprefbench.llm.api import ChatAPIBackend

    from llms_for_md import llm_providers

    flags = {"base_url": f"${llm_providers.BIFROST_API_BASE_ENV_VAR}", **(flags or {})}
    return ChatAPIBackend(llm_providers.to_litellm_model_name(model_name), settings,
                          **llm_providers.get_backend_options(model_name), max_rpm=max_rpm, max_tpm=max_tpm,
                          workers=workers, timeout_s=timeout_s, max_requests=max_requests, flags=flags)


def api_plan(model_name: str, settings) -> dict:
    """The planned session (`runner.planned_session`) of `api_backend(model_name, ...)`: the LiteLLM model it sends,
    which the run folder's sessions save next to the gateway's API root."""
    from textprefbench.llm import runner

    from llms_for_md import llm_providers

    return runner.planned_session("api", llm_providers.to_litellm_model_name(model_name), settings)


def run_llm(model_name: str, bench: Benchmark, dataset: str, split: str, out: Path, params: Mapping | None = None,
            *, candidates: pd.DataFrame | None = None, backend_factory: Callable[[], Backend] | None = None,
            steal_lock: bool = False) -> Scored:
    """Score the candidates with an API LLM through `textprefbench.llm` (scoring prompt of the source, the
    dataset's profiles and item texts, whole reply as the answer); answers are stored under `out` and a rerun
    resumes. A pair without a score after all attempts gets 0.5 (float64 scores). One `out` per set of scored
    users: a folder with answers for users outside `candidates` is refused.

    `params`: LLM_DEFAULTS (request seed and temperature, client limits, `set` overrides). `backend_factory`: the
    backend to use instead of ChatAPIBackend (tests). `steal_lock`: take over the lock of a job that is gone but ran
    on another host (a job stopped by SIGKILL, or restarted elsewhere; the lock of a process of this host that is
    gone is taken over anyway).

    The defaults send the paper's requests: `seed` = PAPER_SEED (the job's seed, which the paper's LLMClassifier put
    into every request; None sends the model file's seed, or none) and 2 `attempts` per pair (the first request and
    the paper's one retry of an invalid answer, max_retries_invalid_answers=1). A `request.seed` in `set` wins over
    `seed`; `temperature` wins over `set`. A transport failure (no response, 5xx, rate limit) uses no attempt: the
    backend sends the request once more (the paper's client resent it up to 3 times).

    `stats["api_stats"]` (eval_stats.json): num_api_calls (stored requests, resumed sessions included) and the
    token totals the provider reported (total_prompt_tokens, total_completion_tokens, total_reasoning_tokens);
    total_cost is None, as the run store keeps no prices (price the token totals)."""
    from textprefbench.llm import results, runner
    from textprefbench.llm import settings as llm_settings
    from textprefbench.llm import store, tasks

    values = _params(model_name, params, LLM_DEFAULTS)
    if isinstance(values["set"], str) or not all(isinstance(item, str) for item in values["set"]):
        raise InputError("set must be a list of KEY=VALUE settings overrides, e.g. [\"request.seed=0\"]")
    seed, temperature = values["seed"], values["temperature"]
    overrides = request_overrides(
        values["set"], seed=None if seed is None else check_seed(seed),
        temperature=None if temperature is None else check_number(temperature, "temperature", positive=False))
    attempts = check_int(values["attempts"], "attempts", minimum=1)
    settings = llm_settings.load(model_name, "api", overrides=overrides)
    candidates = _candidates(bench, dataset, split, candidates)
    keys = list(zip(candidates.user_id.tolist(), candidates.item_id.tolist()))
    task = tasks.score_task(bench, dataset, split, max_users=None, shard=(0, 1), linked=True, own_profiles=None,
                            pairs=keys)  # the dataset directory's own profiles and item text
    description = runner.description(bench, dataset, split, model=model_name, backend="api", settings=settings,
                                     max_users=None, shard=(0, 1), attempts=attempts, linked=True)
    folder = store.RunFolder(Path(out), description, api_plan(model_name, settings), keys, task, bench=bench)
    if backend_factory is None:
        client: dict[str, Any] = {
            "max_rpm": check_int(values["max_api_rpm"], "max_api_rpm", minimum=1),
            "max_tpm": check_int(values["max_api_tpm"], "max_api_tpm", minimum=1),
            "workers": check_int(values["workers"], "workers", minimum=1),
            "timeout_s": check_number(values["timeout_s"], "timeout_s"),
            "max_requests": (None if values["max_requests"] is None
                             else check_int(values["max_requests"], "max_requests", minimum=1))}

        def backend_factory() -> Backend:   # the gateway client is made only when some pair is still open
            return api_backend(model_name, settings, **client, flags=LLM_FLAGS)
    runner.run([(task, folder)], backend_factory, settings, steal_lock=steal_lock)
    answers, allowed = results.load_answers(Path(out) / dataset / split, bench=bench)
    scores = results.final_scores(candidates, answers, allowed)
    details = {"class_name": LLM_CLASS_NAME, "model_name": model_name, "settings": llm_settings.describe(settings),
               "attempts": allowed, "max_api_rpm": values["max_api_rpm"], "max_api_tpm": values["max_api_tpm"],
               "run_dir": Path(out).as_posix(), "unscored_pairs": int(scores.isna().sum()),
               "requests": len(answers)}
    api_stats = {"total_cost": None,   # the keys of the paper's api_stats (llm_api_client), cost unknown here
                 "total_prompt_tokens": _tokens(answers, "prompt_tokens"),
                 "total_completion_tokens": _tokens(answers, "output_tokens"),
                 "total_reasoning_tokens": _tokens(answers, "reasoning_tokens"), "num_api_calls": len(answers)}
    return Scored(scores.fillna(results.UNSCORED).to_numpy(dtype=np.float64), details,
                  stats={"api_stats": api_stats})


def _tokens(answers: pd.DataFrame, column: str) -> int:
    return int(answers[column].dropna().sum())
