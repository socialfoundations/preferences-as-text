"""The paper's evaluation protocol on DataFrames: user split, candidate draw, train caps, item texts, profiler inputs
and dataset directories.

A port of `UserInteractionsEvalDataSplit` (eval_data/eval_data_split.py at the tag paper-reproduction). It makes the
same random draws, in the same order, on the same input order, so the split membership and the candidate sets are
bit-identical to the paper's for one `numpy.random.RandomState(seed)`:

1. `split_users`: one permutation of all users; each user is checked in that order (duplicate items removed, keeping
   the latest; when non-review ratings fall short, review texts are discarded at random) and the valid ones fill the
   test split, then the train split.
2. `draw_candidates` (the generator just after step 1): a permutation of the split's users; per user its positives
   (a sample of its eval interactions), its negatives (popularity-weighted, without replacement, from the catalogue
   minus the user's items) and a shuffle of the pairs.
3. `train_cap` (CF ablations): the cap is drawn right after step 1, from a fresh generator that replays it.

Names: **pool** = users never evaluated (the paper's train users), **train** = the paper's validation users, **test**
= its test users. Nothing is changed in place; the generator is passed explicitly.
"""
from __future__ import annotations

import logging
import math
import numbers
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from textprefbench import datasets
from textprefbench.errors import InputError
from textprefbench.text import render

from llms_for_md.sources import SourceTables

logger = logging.getLogger(__name__)

WHICH = ("train", "test")
EPSILON = 1e-8          # popularity-weighted negatives: weights (w + EPSILON) ** (1 / max(T, EPSILON))
MAX_ITEM_REVIEWS = 5    # community reviews shown with an item (the paper's item_max_reviews)
MIN_ITEM_REVIEW = 10    # an item's community review needs more than this many characters (stripped)
CAP_ARGUMENTS = ("n_train_users", "n_train_interactions")  # the train_cap arguments


@dataclass(frozen=True)
class SplitConfig:
    """The arguments of the paper's split; defaults are the values of the paper's job files, except that the
    Goodreads mystery_thriller_crime jobs left n_test_users and n_validation_users unset (None)."""
    test_frac: float = 0.01
    validation_frac: float = 0.01
    n_test_users: int | None = 1000
    n_validation_users: int | None = 1000
    min_profile_reviews: int = 5
    min_profile_review_len: int = 500
    min_eval_nonreview_ratings: int = 10
    seed: int = 123

    def __post_init__(self) -> None:
        for name in ("test_frac", "validation_frac"):
            value = getattr(self, name)
            if not (_is_real(value) and 0.0 <= float(value) <= 1.0):
                raise InputError(f"{name} must be a fraction in [0, 1], not {value!r}")
        if self.test_frac + self.validation_frac > 1.0:
            raise InputError("test_frac + validation_frac must be at most 1")
        for name in ("n_test_users", "n_validation_users", "min_profile_reviews", "min_profile_review_len",
                     "min_eval_nonreview_ratings", "seed"):
            value = getattr(self, name)
            if not (value is None and name.startswith("n_")) and not _is_count(value):
                raise InputError(f"{name} must be a non-negative integer{' or None' * name.startswith('n_')}, "
                                 f"not {value!r}")


@dataclass(frozen=True)
class CandidateConfig:
    """The candidate draw of the paper: `n_positives` eval interactions per user and negatives up to `prevalence`
    positives, drawn with weights popularity ** (1 / `temperature`); at most `n_users` users (None: all).

    `n_positives` None (the default) means the split's `min_eval_nonreview_ratings`, as in the paper; another value
    departs from the paper's candidate sets."""
    n_users: int | None = 1000
    n_positives: int | None = None
    prevalence: float = 0.2
    temperature: float = 1.2

    def __post_init__(self) -> None:
        if not (self.n_users is None or _is_count(self.n_users)):
            raise InputError(f"n_users must be a non-negative integer or None, not {self.n_users!r}")
        if not (self.n_positives is None or _is_count(self.n_positives)):
            raise InputError(f"n_positives must be a non-negative integer or None, not {self.n_positives!r}")
        if not (_is_real(self.prevalence) and 0.0 < self.prevalence <= 1.0):
            raise InputError(f"prevalence must be in (0, 1], not {self.prevalence!r}")
        if not (_is_real(self.temperature) and self.temperature > 0.0):
            raise InputError(f"temperature must be positive, not {self.temperature!r}")


@dataclass(frozen=True, eq=False)
class Split:
    """The user split. `pool`, `train`, `test`: user ids in source order. `interactions`: every user's interactions
    as the split leaves them (duplicates of the checked users removed, discarded review texts cleared), users in
    source order, each user's rows by date. `profile` and `eval`: those rows of the train and test users, split into
    profile reviews (text of at least min_profile_review_len characters) and the rest. `config`: the configuration
    the split was made with."""
    pool: pd.Index
    train: pd.Index
    test: pd.Index
    profile: pd.DataFrame
    eval: pd.DataFrame
    interactions: pd.DataFrame
    config: SplitConfig

    def users(self, which: str) -> pd.Index:
        """The users of split `which` ("train" or "test")."""
        return self.test if _which(which) == "test" else self.train


def _is_count(value) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool) and int(value) >= 0


def _is_real(value) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _id_collection(value, name: str, ids: str = "user") -> None:
    """Refuse one string where a collection of ids is expected."""
    if isinstance(value, str):
        raise InputError(f"{name} must be a collection of {ids} ids, not one string")


def _which(which: str) -> str:
    if which not in WHICH:
        raise InputError(f"unknown split {which!r}: use train (the paper's validation users) or test")
    return which


def _date_keys(dates: pd.Series) -> np.ndarray:
    """Dates as int64 nanoseconds (UTC for zoned dates); missing dates sort first."""
    values = pd.to_datetime(dates)
    if isinstance(values.dtype, pd.DatetimeTZDtype):
        values = values.dt.tz_convert("UTC").dt.tz_localize(None)
    return values.to_numpy(dtype="datetime64[ns]").view("int64")


def review_texts(frame: pd.DataFrame, column: str) -> np.ndarray:
    """Review texts as an object array; missing values (None, NaN, pd.NA) become None."""
    values = frame[column].to_numpy(dtype=object)
    return np.array([v if isinstance(v, str) else None for v in values], dtype=object)


def _profile_mask(texts: np.ndarray, min_len: int) -> np.ndarray:
    return np.fromiter((t is not None and len(t) >= min_len for t in texts), dtype=bool, count=len(texts))


def _dedup_order(items: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """The rows (positions into one user's chronological rows) the paper keeps of a user with repeated items, in its
    order: the last row of each item, by date, ties by the item's first appearance."""
    _, first = np.unique(items, return_index=True)
    _, from_end = np.unique(items[::-1], return_index=True)
    last = len(items) - 1 - from_end  # the last row of each item (same unique order as `first`)
    kept = last[np.argsort(first, kind="stable")]  # items in order of first appearance
    return kept[np.argsort(dates[kept], kind="stable")]


@dataclass(frozen=True, eq=False)
class _Rows:
    """All interactions by user (in order of first appearance), each user's rows by date, with per-row arrays."""
    frame: pd.DataFrame
    users: pd.Index
    codes: np.ndarray       # user of each row
    bounds: np.ndarray      # rows of user u: bounds[u]:bounds[u + 1]
    dates: np.ndarray
    items: np.ndarray
    review_ids: np.ndarray
    review: np.ndarray      # a profile review: text of at least min_profile_review_len characters
    rated: np.ndarray       # rating > 0
    repeats: frozenset      # users with a repeated item

    @classmethod
    def of(cls, source: SourceTables, min_len: int) -> _Rows:
        frame = source.interactions
        codes, users = pd.factorize(frame["user_id"], sort=False)
        dates = _date_keys(frame[source.fields.date])
        order = np.lexsort((dates, codes))  # by user, then date; stable
        frame = frame.iloc[order].reset_index(drop=True)
        codes = codes[order]
        bounds = np.concatenate([[0], np.cumsum(np.bincount(codes, minlength=len(users)))])
        repeated = frame.duplicated(["user_id", "item_id"], keep=False).to_numpy()
        return cls(frame=frame, users=users, codes=codes, bounds=bounds, dates=dates[order],
                   items=frame["item_id"].to_numpy(dtype=object), review_ids=frame["review_id"].to_numpy(dtype=object),
                   review=_profile_mask(review_texts(frame, source.fields.text), min_len),
                   rated=pd.to_numeric(frame["rating"], errors="coerce").gt(0).to_numpy(dtype=bool, na_value=False),
                   repeats=frozenset(np.unique(codes[repeated]).tolist()))

    def of_user(self, user: int) -> np.ndarray:
        """The user's row positions as the paper's check leaves them (repeated items: the dedup order)."""
        positions = np.arange(self.bounds[user], self.bounds[user + 1])
        if user in self.repeats:
            positions = positions[_dedup_order(self.items[positions], self.dates[positions])]
        return positions


def _check(rows: _Rows, positions: np.ndarray, config: SplitConfig, rng: np.random.RandomState
           ) -> tuple[bool, np.ndarray]:
    """`_check_or_make_valid_eval_user(update_user_inplace=True)` of the paper on one user's rows: whether the user
    can be evaluated, and the rows whose review text it discards."""
    reviews, ratings = rows.review[positions], rows.rated[positions]
    none = positions[:0]
    if (reviews & ~ratings).any():
        raise InputError("a review long enough for a profile has no rating: the paper protocol needs every profile "
                         "review rated (drop unrated interactions from the source)")
    n_reviews, n_ratings = int(reviews.sum()), int(ratings.sum())
    n_nonreview = n_ratings - n_reviews
    if n_reviews < config.min_profile_reviews:
        return False, none
    if n_ratings < config.min_eval_nonreview_ratings + config.min_profile_reviews:
        return False, none
    if n_nonreview >= config.min_eval_nonreview_ratings:
        return True, none
    shortfall = config.min_eval_nonreview_ratings - n_nonreview
    candidates = np.asarray(sorted(positions[reviews & ratings], key=rows.review_ids.__getitem__), dtype=np.int64)
    discarded = candidates[rng.choice(len(candidates), size=shortfall, replace=False)]
    # the paper checks again without discarding: true by construction
    return n_reviews - shortfall >= config.min_profile_reviews, discarded


def _targets(n_users: int, config: SplitConfig) -> tuple[int, int]:
    n_test, n_train = int(n_users * config.test_frac), int(n_users * config.validation_frac)
    if config.n_test_users is not None:
        n_test = min(n_test, config.n_test_users)
    if config.n_validation_users is not None:
        n_train = min(n_train, config.n_validation_users)
    return n_test, n_train


def _apply(rows: _Rows, kept: Mapping[int, np.ndarray], discarded: list[np.ndarray], fields) -> pd.DataFrame:
    """The interactions after the checks: duplicates of checked users removed (their rows in the dedup order) and
    the discarded review texts cleared."""
    frame = rows.frame.copy()
    cleared = np.concatenate([np.arange(0), *discarded])
    if len(cleared):
        for column in fields.discard:
            if column in frame.columns:
                frame[column] = frame[column].astype(object)
                frame.iloc[cleared, frame.columns.get_loc(column)] = None
    rank = np.arange(len(frame)) - rows.bounds[rows.codes]  # position in the user's rows
    keep = np.ones(len(frame), dtype=bool)
    for user, positions in kept.items():
        keep[rows.bounds[user]:rows.bounds[user + 1]] = False
        keep[positions] = True
        rank[positions] = np.arange(len(positions))
    final = np.flatnonzero(keep)
    final = final[np.lexsort((rank[final], rows.codes[final]))]
    return frame.iloc[final].reset_index(drop=True)


def split_users(source: SourceTables, config: SplitConfig, rng: np.random.RandomState) -> Split:
    """Split the users of `source` into pool, train and test (the paper's train, validation and test users).

    `rng` is advanced exactly as the paper's split advanced its generator (`RandomState(config.seed)` reproduces
    the paper); `draw_candidates` continues from it."""
    rows = _Rows.of(source, config.min_profile_review_len)
    n_users = len(rows.users)
    n_test, n_train = _targets(n_users, config)
    kept: dict[int, np.ndarray] = {}  # checked users with repeated items -> their rows in the dedup order
    discarded: list[np.ndarray] = []
    test: list[int] = []
    train: list[int] = []
    for user in rng.permutation(n_users).tolist():
        if len(test) >= n_test and len(train) >= n_train:
            break
        positions = rows.of_user(user)
        if user in rows.repeats:
            kept[user] = positions
        valid, cleared = _check(rows, positions, config, rng)
        discarded.append(cleared)
        if valid and len(test) < n_test:
            test.append(user)
        elif valid and len(train) < n_train:
            train.append(user)
    if len(test) < n_test or len(train) < n_train:
        logger.error("Did not reach target sizes: test %d/%d, val %d/%d.", len(test), n_test, len(train), n_train)
    interactions = _apply(rows, kept, discarded, source.fields)
    role = np.zeros(n_users, dtype=np.int8)  # 0 pool, 1 train, 2 test
    role[np.asarray(train, dtype=np.int64)] = 1
    role[np.asarray(test, dtype=np.int64)] = 2
    index = {k: pd.Index(rows.users[role == k], name="user_id", dtype=object) for k in (0, 1, 2)}
    evaluated = role[pd.Index(rows.users).get_indexer(interactions["user_id"])] > 0
    profile = _profile_mask(review_texts(interactions, source.fields.text), config.min_profile_review_len)
    split = Split(pool=index[0], train=index[1], test=index[2],
                  profile=interactions[evaluated & profile].reset_index(drop=True),
                  eval=interactions[evaluated & ~profile].reset_index(drop=True),
                  interactions=interactions, config=config)
    logger.info("Split %d users into %d pool, %d train (paper: validation) and %d test users.",
                n_users, len(split.pool), len(split.train), len(split.test))
    return split


def _positions(frame: pd.DataFrame) -> dict:
    """user_id -> row positions of `frame`, in row order."""
    return frame.groupby("user_id", sort=False).indices


def _popularity_weighted(candidates: np.ndarray, popularity: np.ndarray, n: int, temperature: float,
                         rng: np.random.RandomState) -> np.ndarray:
    """The paper split's negative sampler (`_sample_items_popularity_weighted`), on catalogue positions."""
    if n <= 0 or len(candidates) == 0:
        return candidates[:0]
    if len(candidates) < n:
        logger.error("Not enough negative items available; requested %s but only %s available. Using all negatives.",
                     n, len(candidates))
        return candidates
    weights = popularity[candidates]
    if np.sum(weights) == 0:
        probabilities = np.ones_like(weights) / len(candidates)
    else:
        effective = np.exp(np.log(weights + EPSILON) / max(temperature, EPSILON))
        probabilities = effective / np.sum(effective)
    return candidates[rng.choice(len(candidates), size=n, replace=False, p=probabilities)]


def draw_candidates(source: SourceTables, split: Split, which: str, config: CandidateConfig,
                    rng: np.random.RandomState, *, with_profiles: Collection[str] | None = None) -> pd.DataFrame:
    """The candidate sets of split `which`: columns user_id, item_id, label (int8), one block per user.

    Users come in the order of the paper's shuffle, pairs in the order of its pair shuffle. `rng` must be in the
    state `split_users` left (the paper drew each split's candidates in a fresh process), or the state `train_cap`
    left when the paper's eval points were written by a capped job. `with_profiles`: only these users, dropped
    before the shuffle as the paper dropped users without a profile. The negatives are drawn from the whole
    catalogue with the source's catalogue popularity (`SourceTables.popularity`), the paper's weights."""
    users = list(split.users(which))
    n_positives = split.config.min_eval_nonreview_ratings if config.n_positives is None else config.n_positives
    if with_profiles is not None:
        _id_collection(with_profiles, "with_profiles")
        profiled = set(with_profiles)
        n_all = len(users)
        users = [u for u in users if u in profiled]
        if len(users) < n_all:
            logger.warning("Some users do not have text profiles set; these will be disregarded "
                           "(users with profiles = %d/%d).", len(users), n_all)
    order = rng.permutation(len(users))
    if config.n_users is not None:
        if config.n_users > len(order):
            logger.warning("Requested %d users, but only %d available. Using all available users.",
                           config.n_users, len(order))
        else:
            order = order[:config.n_users]
    catalogue = pd.Index(source.items["item_id"])
    popularity = source.popularity()
    item_ids = source.items["item_id"].to_numpy(dtype=object)
    chosen_users = [users[k] for k in order]
    evaluated = split.eval[split.eval["user_id"].isin(chosen_users)]
    own = split.interactions[split.interactions["user_id"].isin(chosen_users)]
    eval_rows, user_rows = _positions(evaluated), _positions(own)
    eval_items = evaluated["item_id"].to_numpy(dtype=object)
    own_items = catalogue.get_indexer(own["item_id"])
    out_users, out_items, out_labels = [], [], []
    for user in chosen_users:
        positives = eval_items[eval_rows.get(user, np.arange(0))]
        chosen = positives[rng.choice(len(positives), size=min(n_positives, len(positives)), replace=False)]
        n_pos = len(chosen)
        total = max(n_pos, math.ceil(n_pos / max(config.prevalence, np.finfo(float).eps)) if n_pos > 0 else 0)
        allowed = np.ones(len(catalogue), dtype=bool)
        allowed[own_items[user_rows[user]]] = False
        negatives = item_ids[_popularity_weighted(np.flatnonzero(allowed), popularity, max(total - n_pos, 0),
                                                  config.temperature, rng)]
        items = list(chosen) + list(negatives)
        labels = [1] * n_pos + [0] * len(negatives)
        if items:
            shuffled = list(range(len(items)))
            rng.shuffle(shuffled)
            items = [items[i] for i in shuffled]
            labels = [labels[i] for i in shuffled]
        out_users += [user] * len(items)
        out_items += items
        out_labels += labels
    return pd.DataFrame({"user_id": pd.Series(out_users, dtype=object), "item_id": pd.Series(out_items, dtype=object),
                         "label": np.asarray(out_labels, dtype=np.int8)})


def cap_table(kind: str, value: int) -> str:
    """The name of the train_caps table of a cap (`kind` one of CAP_ARGUMENTS), e.g. n_train_interactions-60."""
    return f"{kind}-{value}"


def train_cap(source: SourceTables, split: Split, config: SplitConfig, *, n_train_users: int | None = None,
              n_train_interactions: int | None = None, rng: np.random.RandomState | None = None) -> pd.Index:
    """The pool users a CF ablation trains on, in source order (the paper's `n_train_users` /
    `n_train_interactions`).

    `n_train_users`: a uniform sample of that many pool users. `n_train_interactions`: pool users in random order
    until their interactions reach the target (the last one included). The draw comes right after the split: from
    `rng` if given (the generator `split_users` just used, which then continues), else from a fresh
    `RandomState(config.seed)` that replays the split.

    The paper drew the cap in the same process as the candidates, just before them, and its capped and uncapped
    jobs shared the eval points of a split: the candidate sets are those of the job that wrote the eval points
    first. When that job was capped, `draw_candidates` must continue from the `rng` this function advanced (the
    validation candidates of the paper's golden test were drawn so, after the cap of 150 interactions)."""
    if n_train_users is not None and n_train_interactions is not None:
        raise InputError("n_train_users and n_train_interactions are mutually exclusive; set at most one of them.")
    for name, value in (("n_train_users", n_train_users), ("n_train_interactions", n_train_interactions)):
        if value is not None and not _is_count(value):
            raise InputError(f"{name} must be a non-negative integer or None, not {value!r}")
    if rng is None:
        rng = np.random.RandomState(config.seed)
        replay = split_users(source, config, rng)
        if not (replay.pool.equals(split.pool) and replay.test.equals(split.test)
                and replay.train.equals(split.train)):
            raise InputError("the split was not made from this source and config: pass the ones it was made with")
    pool = split.pool
    if n_train_users is not None:
        if n_train_users >= len(pool):
            logger.warning("n_train_users=%d >= available train users=%d; training on the full train set.",
                           n_train_users, len(pool))
            return pool
        positions = rng.choice(len(pool), size=n_train_users, replace=False)
        return pool[np.sort(positions)]
    if n_train_interactions is None:
        return pool
    counts = split.interactions["user_id"].value_counts(sort=False).reindex(pool).to_numpy()
    shuffled = rng.permutation(len(pool))
    cumulative = np.cumsum(counts[shuffled])
    reached = np.flatnonzero(cumulative >= n_train_interactions)
    if len(reached) == 0:
        logger.warning("n_train_interactions=%d > available train interactions=%d across %d users; training on the "
                       "full train set.", n_train_interactions, int(cumulative[-1]) if len(pool) else 0, len(pool))
        return pool
    return pool[np.sort(shuffled[:reached[0] + 1])]


def _rendered(source: SourceTables, item_ids: Collection[str]) -> dict[str, render.RenderedItem]:
    """item_id -> the rendered item, for the catalogue items among `item_ids`."""
    wanted = source.items[source.items["item_id"].isin(list(item_ids))]
    out = {}
    for record in wanted.to_dict("records"):
        context = {}
        if source.source == "goodreads":
            context = {"authors": source.authors, "genre_counts": record.get("genres") or {}}
        out[record["item_id"]] = render.render_item(source.source, record, **context)
    return out


def item_texts(source: SourceTables, split: Split, *, items: Collection[str] | None = None) -> pd.Series:
    """The text of each catalogue item (or of `items`), in catalogue order: `textprefbench.text.render.item_text`
    with up to MAX_ITEM_REVIEWS community reviews, the paper's choice (most votes first) among the reviews of more
    than MIN_ITEM_REVIEW characters by users outside the train and test splits."""
    _id_collection(items, "items", "item")
    catalogue = source.items["item_id"]
    wanted = (catalogue if items is None else catalogue[catalogue.isin(list(items))]).tolist()
    fields = source.fields
    reviews = source.interactions
    texts = review_texts(reviews, fields.text)
    linked = np.fromiter((t is not None and len(t.strip()) > MIN_ITEM_REVIEW for t in texts), dtype=bool,
                         count=len(texts))
    reviews = reviews[linked & reviews["item_id"].isin(wanted).to_numpy()]
    excluded = split.train.append(split.test)
    shown = render.select_reviews(reviews, source=source.source, max_reviews=len(reviews), exclude_users=excluded)
    shown = shown.groupby("item_id", sort=False).head(MAX_ITEM_REVIEWS)
    by_item: dict[str, list[str]] = {}
    for record in shown.to_dict("records"):
        by_item.setdefault(record["item_id"], []).append(render.render_review(source.source, record))
    rendered = _rendered(source, wanted)
    return pd.Series([render.item_text(rendered[i], by_item.get(i, ())) for i in wanted],
                     index=pd.Index(wanted, name="item_id", dtype=object), name="text_full", dtype=object)


def profile_users(split: Split, which: str, n: int | None, seed: int) -> pd.Index:
    """The users of split `which` the paper wrote profiles for (`maybe_subsample_users` of the profile scripts):
    `RandomState(seed).choice(users, n, replace=False)`, i.e. the first `n` of a permutation of the split's users,
    in that order; all users, in split order, when `n` is None or not below their number. The paper used the split
    seed and n = its `n_eval_users` (1000, set only for Goodreads mystery_thriller_crime, the one split with more
    users than that). The draw is independent of the candidate draw."""
    users = split.users(which)
    if n is not None and not _is_count(n):
        raise InputError(f"n must be a non-negative integer or None, not {n!r}")
    if not _is_count(seed):
        raise InputError(f"seed must be a non-negative integer, not {seed!r}")
    if n is None or n >= len(users):
        return users
    return users[np.random.RandomState(seed).permutation(len(users))[:n]]


def profiler_inputs(source: SourceTables, split: Split, which: str, *, users: Collection[str] | None = None
                    ) -> pd.Series:
    """The profiler input of each user of split `which` (or of those among `users`), index user_id, in split
    order: the user's profile reviews, oldest first, rendered by `textprefbench.text.render.profiler_input`."""
    _id_collection(users, "users")
    chosen = split.users(which)
    if users is not None:
        chosen = chosen[chosen.isin(list(users))]
    rows = split.profile[split.profile["user_id"].isin(chosen)]
    rendered = _rendered(source, set(rows["item_id"]))
    entries: dict[str, list] = {}
    for record in rows.to_dict("records"):
        item = rendered[record["item_id"]]
        fields = {"text_concise": item.concise, "categories": item.metadata["categories"],
                  "creators": item.metadata["creators"], "main_category": item.metadata.get("main_category")}
        entries.setdefault(record["user_id"], []).append((fields, record))
    return pd.Series([render.profiler_input(source.source, entries.get(u, [])) for u in chosen],
                     index=pd.Index(chosen, name="user_id", dtype=object), name="profiler_input", dtype=object)


def _check_dataset_arguments(source: SourceTables, dataset: str, n_profile_users: int | None,
                             with_profiles: Mapping[str, Collection[str]] | None,
                             drawn_after_cap: Mapping[str, Mapping[str, int]] | None) -> None:
    """Refuse the arguments of `build_dataset` / `dataset_tables` that do not fit (before any split work)."""
    if source.source != datasets.source_of(dataset):
        raise InputError(f"dataset {dataset!r} is not a {source.source} dataset: name it {source.source}_<name>")
    if n_profile_users is not None and not _is_count(n_profile_users):
        raise InputError(f"n_profile_users must be a non-negative integer or None, not {n_profile_users!r}")
    for name, value in (("with_profiles", with_profiles), ("drawn_after_cap", drawn_after_cap)):
        if value is not None and not isinstance(value, Mapping):
            raise InputError(f"{name} must map split names (train, test) to values, not {type(value).__name__}")
        if unknown := sorted(map(str, set(value or {}) - set(WHICH))):
            raise InputError(f"{name} names unknown splits {', '.join(unknown)}: use train (the paper's validation "
                             f"users) or test")
    for which, cap in (drawn_after_cap or {}).items():
        if not isinstance(cap, Mapping) or (unknown := sorted(map(str, set(cap) - set(CAP_ARGUMENTS)))):
            raise InputError(f"drawn_after_cap[{which!r}] must map {' or '.join(CAP_ARGUMENTS)} to a count"
                             + (f", not {', '.join(unknown)}" if isinstance(cap, Mapping) else ""))


def build_dataset(source: SourceTables, dataset: str, out: Path, *, split_config: SplitConfig = SplitConfig(),
                  candidate_config: CandidateConfig = CandidateConfig(), n_profile_users: int | None = 1000,
                  with_profiles: Mapping[str, Collection[str]] | None = None,
                  drawn_after_cap: Mapping[str, Mapping[str, int]] | None = None,
                  catalogue_texts: bool = False) -> Path:
    """Write a dataset directory of the paper protocol (`textprefbench.datasets.write_dataset`): the split of
    `split_config` from `RandomState(split_config.seed)`, then `dataset_tables`; returns `out`."""
    _check_dataset_arguments(source, dataset, n_profile_users, with_profiles, drawn_after_cap)
    rng = np.random.RandomState(split_config.seed)
    split = split_users(source, split_config, rng)
    tables = dataset_tables(source, split, rng.get_state(), dataset, candidate_config=candidate_config,
                            n_profile_users=n_profile_users, with_profiles=with_profiles,
                            drawn_after_cap=drawn_after_cap, catalogue_texts=catalogue_texts)
    return datasets.write_dataset(Path(out), dataset, tables)


def dataset_tables(source: SourceTables, split: Split, state: tuple | dict, dataset: str, *,
                   candidate_config: CandidateConfig = CandidateConfig(), n_profile_users: int | None = 1000,
                   with_profiles: Mapping[str, Collection[str]] | None = None,
                   drawn_after_cap: Mapping[str, Mapping[str, int]] | None = None,
                   catalogue_texts: bool = False) -> dict[tuple[str, str], pd.DataFrame]:
    """The tables of a dataset directory of the paper protocol, {(table, part): frame}, from `split` and the
    generator state just after it (`state`, of `RandomState.get_state`); each split's draws start from it.

    Tables, as in the benchmark: candidates, history (profile items) and profile_interactions (user_id, position,
    item_id, rating) of train and test, for the users with candidates (all the split's users unless `n_users` or
    `with_profiles` leaves some out), in split order; profiler_inputs of the users the paper profiled
    (`profile_users` with `n_profile_users` and the split seed), in split order, the same with or without
    `with_profiles`; interactions/pool (user_id, item_id, rating), all interactions of the pool users; items: the
    candidate and history items, in catalogue order, with rating_count = the number of pool users who rated the item
    (the benchmark's popularity); item_text of the same items, and their item_metadata (item_id, text_concise: the
    concise text the Amazon item tags embed). Paper only: catalogue/items (item_id, popularity), every catalogue item
    with the source's catalogue popularity (counted over all the source's users), the weights of the paper's
    negative samplers. Ids are the source's. Profiles are written later by the profile step.

    `with_profiles`: per split ("train", "test"), the users to draw candidates for (`draw_candidates`); a split left
    out has no profile filter. `drawn_after_cap`: per split, the `train_cap` arguments of the capped job that wrote
    the paper's eval points of that split, whose cap draw came before the candidates (e.g.
    {"train": {"n_train_interactions": 150}}); the pool is never capped here. `catalogue_texts`: item_text and
    item_metadata hold every catalogue item (in catalogue order) instead of the items of the items table, so the tag
    step can tag the whole catalogue as the paper did (the MLP's training pairs draw from it)."""
    _check_dataset_arguments(source, dataset, n_profile_users, with_profiles, drawn_after_cap)
    tables: dict[tuple[str, str], pd.DataFrame] = {}
    for which in WHICH:
        draw = np.random.RandomState()
        draw.set_state(state)
        if cap := (drawn_after_cap or {}).get(which):
            train_cap(source, split, split.config, **cap, rng=draw)
        profiled = None if with_profiles is None else with_profiles.get(which)
        tables["candidates", which] = draw_candidates(source, split, which, candidate_config, draw,
                                                      with_profiles=profiled)
        drawn = pd.unique(tables["candidates", which]["user_id"])
        rows = split.profile[split.profile["user_id"].isin(drawn)]
        tables["history", which] = rows[["user_id", "item_id"]]
        tables["profile_interactions", which] = pd.DataFrame({
            "user_id": rows["user_id"], "position": rows.groupby("user_id", sort=False).cumcount().astype(np.int32),
            "item_id": rows["item_id"], "rating": rows["rating"].astype(np.float32)})
        profiling = profile_users(split, which, n_profile_users, split.config.seed)
        tables["profiler_inputs", which] = profiler_inputs(source, split, which, users=profiling).reset_index()
    pool = split.interactions[split.interactions["user_id"].isin(split.pool)]
    tables["interactions", "pool"] = pd.DataFrame({"user_id": pool["user_id"], "item_id": pool["item_id"],
                                                   "rating": pool["rating"].astype(np.float32)})
    used = pd.concat([tables[table, w]["item_id"] for table in ("candidates", "history") for w in WHICH])
    catalogue = source.items["item_id"]
    item_ids = catalogue[catalogue.isin(used)]
    tables["items", "items"] = pd.DataFrame({"item_id": item_ids, "rating_count": pool_rating_counts(pool, item_ids)})
    text_ids = catalogue if catalogue_texts else item_ids
    tables["item_text", "items"] = item_texts(source, split, items=None if catalogue_texts else item_ids).reset_index()
    rendered = _rendered(source, text_ids)
    tables["item_metadata", "items"] = pd.DataFrame({"item_id": text_ids,
                                                     "text_concise": [rendered[i].concise for i in text_ids]})
    tables["catalogue", "items"] = pd.DataFrame({"item_id": catalogue,
                                                 "popularity": source.popularity().astype(np.int64)})
    return {key: _typed(frame) for key, frame in tables.items()}


def pool_rating_counts(pool: pd.DataFrame, item_ids: pd.Series) -> np.ndarray:
    """The number of distinct users in `pool` who rated (rating > 0) each of `item_ids` (int32, aligned). A user who
    rated an item twice counts once (the pool keeps the repeated items of the users the split did not check), as in
    the paper's item popularity (nonzero entries of the item's column in the user-item matrix)."""
    rated = pool.loc[pd.to_numeric(pool["rating"], errors="coerce").gt(0).to_numpy(dtype=bool, na_value=False),
                     ["user_id", "item_id"]]
    counts = rated.drop_duplicates()["item_id"].value_counts(sort=False)
    return counts.reindex(pd.Index(item_ids, dtype=object), fill_value=0).to_numpy(dtype=np.int32)


def _typed(frame: pd.DataFrame) -> pd.DataFrame:
    """The frame with a fresh index and its text columns as strings (typed also when the frame is empty)."""
    text = [c for c in ("user_id", "item_id", "text_full", "text_concise", "profiler_input") if c in frame.columns]
    return frame.reset_index(drop=True).astype(dict.fromkeys(text, "string"))
