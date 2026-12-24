"""Per-user AUC, NDCG@k, MRR, precision@k and recall@k; evaluate a predictions table; summarise with 95% intervals.

Each metric is computed per user over that user's candidates (a higher score ranks earlier) and averaged over users
with equal weight. Every user needs at least one positive and one negative candidate.

Tied scores are handled in one of three modes (`ties`):

- `average` (default): every metric is its expected value over all orderings of the tied items, each equally likely,
  so the result does not depend on the row order. AUC, NDCG@k and MRR are bit-identical to the benchmark's
  `evaluate.py`. Precision@k and recall@k use the expected number of positives in the top k (a tie group that
  straddles rank k contributes its share), divided by k (also when a user has fewer than k candidates) or by the
  number of positives.
- `numpy-2.3.5`: the paper's tables. Items are ranked with `paper_argsort`, which replays the tie order of NumPy 2.3.5
  (AVX2) with any NumPy on any CPU: NDCG on `paper_argsort(-s)`, precision@k and recall@k on `paper_argsort(s)[-k:]`
  (precision divides by the number of items taken, min(k, n)), MRR on `paper_argsort(s)[::-1]`.
- `numpy-2.3.5-negated`: the paper's per-user metric files: `paper_argsort(-s)` for NDCG, precision@k (divided by k),
  recall@k and MRR.

AUC is the Mann-Whitney value with average ranks for ties in every mode (the paper's notebook used scikit-learn's
`roc_auc_score`, which can differ in the last bit for users with ties). The `numpy-2.3.5` modes depend on the
candidates' row order; scores are cast to float64 first.
"""
from __future__ import annotations

import functools
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import pandas as pd

from textprefbench.errors import InputError

TieMode = Literal["average", "numpy-2.3.5", "numpy-2.3.5-negated"]
TIE_MODES: tuple[str, ...] = get_args(TieMode)
DEFAULT_METRICS = ("auc", "ndcg@10", "mrr")
KEYS = ["user_id", "item_id"]
_CUTOFF = re.compile(r"(ndcg|precision|recall)@([1-9][0-9]*)")
_DEGENERATE = "every user needs at least one positive and one negative candidate"

Spec = tuple[str, str, int]  # (name, kind, k); k = 0 for auc and mrr


# ── the paper's tie order ───────────────────────────────────────────────────

PAPER_MAX_ITEMS = 256  # the longest list whose NumPy 2.3.5 (AVX2) order paper_argsort replays
# The dtypes NumPy 2.3.5 argsorts with its AVX2 bitonic network; it sorts the others with its own introsort.
_PAPER_DTYPES = frozenset(np.dtype(name) for name in ("float32", "float64", "int32", "int64", "uint32", "uint64"))


@functools.lru_cache(maxsize=None)
def _paper_comparisons(n: int) -> tuple[tuple[int, int], ...]:
    """The compare-exchange pairs (i, j), i < j, with which NumPy 2.3.5 (AVX2) sorts an n-item list (n <= 256).

    Its argsort sorts such a list with a bitonic network over the next power of two of lanes; missing lanes act as
    +infinity, so they never move and their pairs are left out. Each merge of adjacent sorted blocks compares
    mirrored elements first, then pairs at decreasing distances."""
    pairs = []
    width = 2
    while width // 2 < n:
        distance = width // 2
        while distance:
            mask = width - 1 if distance == width // 2 else distance
            pairs += [(i, i ^ mask) for i in range(n) if i < i ^ mask < n]
            distance //= 2
        width *= 2
    return tuple(pairs)


def paper_argsort(scores: np.ndarray) -> np.ndarray:
    """Ascending argsort in the tie order of NumPy 2.3.5 (AVX2), with any NumPy on any CPU, for finite lists of up to
    256 32- or 64-bit numbers (float32, float64, int32, int64, uint32 or uint64).

    The paper's metrics depend on the input order when scores tie. Tied lists replay the same compare-exchange
    sequence, swapping only strict inversions; lists without ties have one order. Other inputs (longer lists, a list
    with an infinite or NaN score, or another dtype such as bool, int8, int16 or float16, which NumPy 2.3.5 sorts
    without that network) return `np.argsort(scores)`, whose tie order depends on the NumPy version and the CPU.
    Cast such scores to float64 first for the paper's order, as the paper did.
    """
    scores = np.asarray(scores)
    if (scores.ndim != 1 or not 1 < len(scores) <= PAPER_MAX_ITEMS or scores.dtype not in _PAPER_DTYPES
            or not np.isfinite(scores).all()):
        return np.argsort(scores)
    values = scores.tolist()
    if len(set(values)) == len(values):
        return np.argsort(scores)
    order = list(range(len(values)))
    for i, j in _paper_comparisons(len(values)):
        if values[order[i]] > values[order[j]]:
            order[i], order[j] = order[j], order[i]
    return np.asarray(order, dtype=np.intp)


# ── one user ────────────────────────────────────────────────────────────────

def _specs(metrics: Sequence[str] | str) -> tuple[Spec, ...]:
    try:
        names = (metrics,) if isinstance(metrics, str) else tuple(metrics)
    except TypeError:
        raise InputError(f"metrics must be a metric name or a sequence of names, not {metrics!r}") from None
    if not names:
        raise InputError("metrics cannot be empty: name at least one, e.g. auc, ndcg@10 or mrr")
    if bad := [name for name in names if not isinstance(name, str)]:
        raise InputError(f"metric names must be strings, not {bad[0]!r}: e.g. auc, ndcg@10 or mrr")
    if len(set(names)) < len(names):
        raise InputError(f"a metric is named twice in {', '.join(map(str, names))}: name each once")
    specs = []
    for name in names:
        if name in ("auc", "mrr"):
            specs.append((name, name, 0))
        elif match := _CUTOFF.fullmatch(name):
            specs.append((name, match[1], int(match[2])))
        else:
            raise InputError(f"unknown metric {name!r}: use auc, mrr, ndcg@k, precision@k or recall@k (k >= 1)")
    return tuple(specs)


def _check_ties(ties: str) -> None:
    if ties not in TIE_MODES:
        raise InputError(f"unknown ties {ties!r}: use {', '.join(TIE_MODES)}")


def _tie_groups(scores: np.ndarray) -> np.ndarray:
    """Start index of each group of equal scores, plus the end; scores must be sorted in descending order.
    Neighbours are compared with ==, so two equal infinite scores are tied (their difference would be NaN)."""
    return np.concatenate(([0], np.flatnonzero(scores[1:] != scores[:-1]) + 1, [len(scores)]))


@functools.lru_cache(maxsize=256)
def _discount(n: int, k: int) -> np.ndarray:
    """NDCG discounts of ranks 1..n, zero after rank k, as in `evaluate.py` (read only)."""
    discount = np.zeros(n)
    discount[:k] = 1.0 / np.log2(np.arange(2, min(k, n) + 2))
    discount.flags.writeable = False
    return discount


Group = tuple[int, int, int]  # (start, end, positives) of a tie group, in rank order


def _mrr(groups: list[Group]) -> float:
    """Expected reciprocal rank of the first positive, which lies in the first group that has one."""
    start, end, pos = next(group for group in groups if group[2])
    size = end - start
    neg = size - pos
    mrr, p_none_before = 0.0, 1.0      # probability that the group's first j items are all negatives
    for j in range(neg + 1):
        p_first_here = p_none_before * pos / (size - j)
        mrr += p_first_here / (start + j + 1)
        p_none_before *= (neg - j) / (size - j)
    return mrr


def _ndcg(groups: list[Group], n: int, n_pos: int, k: int) -> float:
    """Every item of a group gets the mean discount of the group's positions."""
    discount = _discount(n, k)
    dcg = 0.0
    for start, end, pos in groups:
        if start >= k:
            break
        if pos:
            dcg += pos * discount[start:end].mean()
    return float(dcg / discount[:n_pos].sum())


def _hits(groups: list[Group], k: int) -> float:
    """Expected positives in the top k: a group straddling rank k contributes its share."""
    hits = 0.0
    for start, end, pos in groups:
        if start >= k:
            break
        if pos:
            hits += pos * (min(end, k) - start) / (end - start)
    return hits


def _average(labels: np.ndarray, scores: np.ndarray, specs: tuple[Spec, ...]) -> list[float]:
    """Tie-averaged metrics of one user; float labels and scores in canonical order, `lexsort((labels, -scores))`.

    AUC, NDCG and MRR repeat the arithmetic of `evaluate.py:user_metrics`, so the values are bit-identical: AUC sums
    multiples of 0.5 (exact in any order), NDCG adds the same terms in the same order (it skips terms that are 0.0),
    MRR runs the same loop.
    """
    n, n_pos = len(labels), int(labels.sum())
    n_neg = n - n_pos
    bounds = _tie_groups(scores)
    starts, ends = bounds[:-1], bounds[1:]
    pos = np.add.reduceat(labels, starts)
    neg = (ends - starts) - pos
    groups = list(zip(starts.tolist(), ends.tolist(), pos.astype(int).tolist()))
    values = []
    for _, kind, k in specs:
        if kind == "auc":
            # A positive beats every negative ranked below it and half of the negatives tied with it.
            concordant = float(np.sum(pos * (n_neg - (np.cumsum(neg) - neg) - neg) + 0.5 * pos * neg))
            values.append(concordant / (n_pos * n_neg))
        elif kind == "mrr":
            values.append(_mrr(groups))
        elif kind == "ndcg":
            values.append(_ndcg(groups, n, n_pos, k))
        else:
            values.append(_hits(groups, k) / (k if kind == "precision" else n_pos))
    return values


def _ndcg_paper(ranked: np.ndarray, labels: np.ndarray, k: int) -> float:
    """NDCG@k of labels in a given rank order: gain 2^label - 1, discount log2(rank + 1), as the paper computed it
    (`_ndcg_at_k` of llms_for_md/utils/user_wise_metrics.py at the tag `paper-reproduction`)."""
    ranked = ranked[:k]
    discounts = np.log2(np.arange(1, ranked.size + 1) + 1)
    dcg = float(np.sum((2 ** ranked - 1) / discounts))
    ideal = np.sort(labels)[::-1][:k]
    return dcg / float(np.sum((2 ** ideal - 1) / discounts[:ideal.size]))


def _replayed(labels: np.ndarray, scores: np.ndarray, specs: tuple[Spec, ...], negated: bool) -> list[float]:
    """Metrics of one user in a `numpy-2.3.5` mode; float labels and scores in row order."""
    descending = labels[paper_argsort(-scores)]
    top_first = descending if negated else labels[paper_argsort(scores)[::-1]]
    values = []
    for spec in specs:
        _, kind, k = spec
        if kind == "auc":
            order = np.lexsort((labels, -scores))
            values += _average(labels[order], scores[order], (spec,))
        elif kind == "ndcg":
            values.append(_ndcg_paper(descending, labels, k))
        elif kind == "mrr":
            values.append(1.0 / float(np.flatnonzero(top_first == 1)[0] + 1))
        else:
            top = top_first[:k]
            hits = float(top.sum())
            if kind == "recall":
                values.append(hits / float(labels.sum()))
            else:
                values.append(hits / (k if negated else top.size))
    return values


def _one_user(labels: np.ndarray, scores: np.ndarray, specs: tuple[Spec, ...], ties: str) -> list[float]:
    """Metrics of one user; for `average` the rows must be in canonical order."""
    if ties == "average":
        return _average(labels, scores, specs)
    return _replayed(labels, scores, specs, negated=ties == "numpy-2.3.5-negated")


def user_metrics(labels: np.ndarray, scores: np.ndarray, *, metrics: Sequence[str] = DEFAULT_METRICS,
                 ties: TieMode = "average") -> dict[str, float]:
    """{metric: value} of one user's candidates, in the order of `metrics`. Labels are 0/1; a higher score ranks
    earlier. The `numpy-2.3.5` modes take ties in the given row order."""
    specs = _specs(metrics)
    _check_ties(ties)
    labels, scores = np.asarray(labels), _floats(scores, "scores")
    if labels.ndim != 1 or labels.shape != scores.shape:
        raise InputError(f"labels and scores must be 1-D arrays of one length, not shapes {labels.shape} and "
                         f"{scores.shape}")
    if not np.isin(labels, (0, 1)).all():
        raise InputError("labels must be 0 or 1")
    if np.isnan(scores).any():
        raise InputError("scores cannot be NaN: give every candidate a score")
    labels = labels.astype(float)
    if labels.sum() in (0, len(labels)):
        raise InputError(_DEGENERATE)
    if ties == "average":
        order = np.lexsort((labels, -scores))   # canonical order: the result is the same for any row order
        labels, scores = labels[order], scores[order]
    return dict(zip((name for name, _, _ in specs), _one_user(labels, scores, specs, ties)))


# ── tables ──────────────────────────────────────────────────────────────────

def _floats(values, what: str) -> np.ndarray:
    try:
        if isinstance(values, (pd.Series, pd.Index)):
            return values.to_numpy(dtype=float, na_value=np.nan)
        return np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        raise InputError(f"{what} must be numbers") from None


def _columns(frame: pd.DataFrame, columns: Sequence[str], what: str) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise InputError(f"{what} must be a DataFrame with the columns {', '.join(columns)}")
    if missing := [column for column in columns if column not in frame.columns]:
        raise InputError(f"{what} need the columns {', '.join(columns)} (missing: {', '.join(missing)})")


def _join(candidates: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """The candidates' rows, in their order, with the score of each pair (NaN if it has none)."""
    try:
        return candidates[[*KEYS, "label"]].merge(predictions[[*KEYS, "score"]], on=KEYS, how="left")
    except (TypeError, ValueError):
        # pandas refuses to join some id types, e.g. strings with integers.
        types = "; ".join(f"{key} is {candidates[key].dtype} in candidates, {predictions[key].dtype} in predictions"
                          for key in KEYS if candidates[key].dtype != predictions[key].dtype)
        raise InputError(f"predictions cannot be joined to the candidates ({types or 'mismatched id types'}): "
                         f"give the ids one type in both (strings)") from None


def _scored(candidates: pd.DataFrame, scores: pd.DataFrame | np.ndarray) -> tuple[pd.Series, np.ndarray, np.ndarray]:
    """(user ids, float labels, float scores) in the candidates' row order; checked as in `evaluate.py`."""
    _columns(candidates, [*KEYS, "label"], "candidates")
    predictions = scores if isinstance(scores, pd.DataFrame) else None
    if predictions is not None:
        _columns(predictions, [*KEYS, "score"], "predictions")
    if candidates.empty:
        raise InputError("candidates cannot be empty")
    frames = [candidates] if predictions is None else [candidates, predictions]
    if any(frame[KEYS].isna().any().any() for frame in frames):
        raise InputError("user_id and item_id cannot be null")
    if any(frame.duplicated(KEYS).any() for frame in frames):
        raise InputError("duplicate (user_id, item_id) rows: give each candidate one row")
    if predictions is None:
        table, values = candidates, _floats(scores, "scores")
        if values.shape != (len(candidates),):
            raise InputError(f"scores must be a 1-D array with one value per candidate row ({len(candidates)}), "
                             f"not shape {values.shape}")
    else:
        table = _join(candidates, predictions)
        values = _floats(table["score"], "scores")
    if missing := int(np.isnan(values).sum()):
        raise InputError(f"{missing} candidate rows have no score (missing or NaN)")
    if predictions is not None and len(predictions) != len(candidates):
        raise InputError("predictions contain rows that are not candidates")
    if not table["label"].isin([0, 1]).all():
        raise InputError("labels must be 0 or 1")
    return table["user_id"], _floats(table["label"], "labels"), values


def per_user(candidates: pd.DataFrame, scores: pd.DataFrame | np.ndarray, *, metrics: Sequence[str] = DEFAULT_METRICS,
             ties: TieMode = "average", order: Literal["sorted", "input"] = "sorted") -> pd.DataFrame:
    """Per-user metrics: a DataFrame indexed by `user_id`, one column per metric in the order of `metrics`.

    `candidates` has user_id, item_id, label (0/1). `scores` is a DataFrame (user_id, item_id, score) joined on the
    pair, with exactly one row per candidate, or an array aligned with the candidates' rows. Users are sorted by id
    (`order="sorted"`) or come in order of first appearance in `candidates` (`order="input"`). The `numpy-2.3.5`
    modes take ties in the candidates' row order.
    """
    specs = _specs(metrics)
    _check_ties(ties)
    if order not in ("sorted", "input"):
        raise InputError(f"unknown order {order!r}: use sorted or input")
    users, labels, values = _scored(candidates, scores)
    codes, uniques = pd.factorize(users, sort=order == "sorted")
    counts = np.bincount(codes, minlength=len(uniques))
    positives = np.bincount(codes, weights=labels, minlength=len(uniques))
    if bad := np.flatnonzero((positives == 0) | (positives == counts)).tolist():
        raise InputError(f"{len(bad)} users (first: {uniques[bad[0]]}) lack a positive or a negative candidate: "
                         f"{_DEGENERATE}")
    if ties == "average":
        rows = np.lexsort((labels, -values, codes))   # each user's rows in canonical order
    else:
        rows = np.argsort(codes, kind="stable")       # each user's rows in the candidates' row order
    labels, values = labels[rows], values[rows]
    bounds = np.concatenate(([0], np.cumsum(counts))).tolist()
    table = [_one_user(labels[a:b], values[a:b], specs, ties) for a, b in zip(bounds[:-1], bounds[1:])]
    return pd.DataFrame(np.array(table, dtype=float), index=pd.Index(uniques, name="user_id"),
                        columns=[name for name, _, _ in specs])


def evaluate(candidates: pd.DataFrame, predictions: pd.DataFrame, *, metrics: Sequence[str] = DEFAULT_METRICS,
             ties: TieMode = "average", order: Literal["sorted", "input"] = "sorted") -> tuple[pd.DataFrame, dict]:
    """(per-user metrics, means), as the benchmark's `evaluate.evaluate`.

    Every candidate row needs exactly one row of `predictions` (user_id, item_id, score). The means are
    `np.sum(values) / n_users` per metric, plus "n_users". Ties as in `per_user`.
    """
    if not isinstance(predictions, pd.DataFrame):
        raise InputError("predictions must be a DataFrame with the columns user_id, item_id, score")
    table = per_user(candidates, predictions, metrics=metrics, ties=ties, order=order)
    means: dict = {name: float(np.sum(table[name].to_numpy()) / len(table)) for name in table.columns}
    means["n_users"] = len(table)
    return table, means


def confidence_interval(values: np.ndarray) -> tuple[float, float]:
    """Mean ± 1.96 standard errors (standard deviation with ddof=1) of per-user values; needs two values or more."""
    values = _floats(values, "values")
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise InputError("a confidence interval needs a 1-D array of at least two finite numbers")
    mean = float(values.mean())
    half = 1.96 * float(values.std(ddof=1)) / np.sqrt(len(values))
    return float(mean - half), float(mean + half)


def summarise(candidates: pd.DataFrame, scores: pd.DataFrame | np.ndarray, *, metrics: Sequence[str] = DEFAULT_METRICS,
              ties: TieMode = "average", interval: bool = True, digits: int = 6) -> dict:
    """{"n_users": n, metric: {"mean": m, "ci95": [low, high]}} rounded to `digits`, as in `reference_results.json`.

    `scores` as in `per_user`. There is no interval with `interval=False` or for a single user (no sample variance).
    Ties as in `per_user`.
    """
    table = per_user(candidates, scores, metrics=metrics, ties=ties)
    out: dict = {"n_users": len(table)}
    for name in table.columns:
        values = table[name].to_numpy()
        mean = float(values.mean())
        out[name] = {"mean": round(mean, digits)}
        if interval and len(values) > 1:
            # The benchmark's summarise rounds the interval ends as NumPy floats: kept, so results match bit for bit.
            out[name]["ci95"] = [float(round(np.float64(end), digits)) for end in confidence_interval(values)]
    return out


# The strings pandas reads as missing by default (`pandas.read_csv`, na_values): missing numbers in a CSV. Ids are
# missing only when empty: "NA", "null" or "nan" can be an id.
NA_STRINGS = ("", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>", "N/A",
              "NA", "NULL", "NaN", "None", "n/a", "nan", "null")


def read_csv(path: Path | str, numbers: str, *, text: bool = False) -> pd.DataFrame:
    """A CSV of user_id, item_id and the column `numbers` (others are kept): ids as text, missing only when empty;
    `numbers` missing for any of NA_STRINGS, and read as text with `text`."""
    return pd.read_csv(path, dtype={**{key: str for key in KEYS}, **({numbers: str} if text else {})},
                       keep_default_na=False, na_values={**{key: [""] for key in KEYS}, numbers: list(NA_STRINGS)})


def read_predictions(path: Path | str) -> pd.DataFrame:
    """A predictions file (user_id, item_id, score): Parquet, CSV or gzipped CSV. Ids are returned as strings (null
    ids stay null; in a CSV only an empty id is null, `read_csv`) and each CSV score is parsed to the nearest double
    (as `float_precision="round_trip"`), so close scores keep their order."""
    from pyarrow import ArrowException

    path = Path(path)
    if not path.is_file():
        raise InputError(f"{path}: no such predictions file")
    name = path.name.lower()
    parquet = name.endswith(".parquet")
    if not parquet and not name.endswith((".csv", ".csv.gz")):
        raise InputError(f"{path}: a predictions file ends in .parquet, .csv or .csv.gz")
    try:
        if parquet:
            frame = pd.read_parquet(path)
        else:
            # Scores are read as text and converted by Python's float(), which gives the round-trip value on every
            # version: pandas 2.x is not exact by default and pandas 3 deprecates float_precision.
            frame = read_csv(path, "score", text=True)
    except (ArrowException, ValueError, OSError, EOFError) as error:   # incl. pandas' ParserError, EmptyDataError
        raise InputError(f"{path}: not a readable predictions file ({type(error).__name__}: "
                         f"{str(error).splitlines()[0] if str(error) else 'no detail'})") from None
    _columns(frame, [*KEYS, "score"], f"predictions in {path}")
    for key in KEYS:
        if not pd.api.types.is_string_dtype(frame[key]):
            frame[key] = frame[key].map(str, na_action="ignore")
    if not parquet:
        frame["score"] = _floats(frame["score"].to_numpy(dtype=object, na_value=np.nan), f"scores in {path}")
    return frame
