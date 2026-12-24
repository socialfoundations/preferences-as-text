"""Id indexes, the unary interaction matrix, and the input checks shared by the models."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from textprefbench.errors import InputError, require

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix


def index(ids: Iterable[str]) -> pd.Index:
    """Sorted unique ids: the row and column order of the paper's interaction matrix."""
    values = np.asarray(list(ids), dtype=object)
    if pd.isna(values).any():
        raise InputError("an id is missing (None or NaN): drop those rows first")
    if not all(isinstance(value, str) for value in values.tolist()):
        raise InputError("ids must be strings: convert them first (e.g. .astype(str))")
    return pd.Index(sorted(set(values.tolist())), dtype=object)


def unary_matrix(pairs: pd.DataFrame, users: pd.Index, items: pd.Index, *, drop_unknown: bool = False) -> csr_matrix:
    """Users x items float32 CSR matrix with a 1 for every (user_id, item_id) row of `pairs` (repeated pairs count
    once), rows and columns in the order of `users` and `items`, column indices sorted.

    An id outside `users` or `items` is an InputError; with `drop_unknown` its row is left out.
    """
    sparse = require("scipy.sparse", "baselines")
    check_columns(pairs, ("user_id", "item_id"), "pairs")
    rows = positions(users, pairs.user_id, "user", allow_unknown=drop_unknown)
    cols = positions(items, pairs.item_id, "item", allow_unknown=drop_unknown)
    keep = (rows >= 0) & (cols >= 0)
    matrix = sparse.csr_matrix((np.ones(int(keep.sum()), dtype=np.float32), (rows[keep], cols[keep])),
                               shape=(len(users), len(items)), dtype=np.float32)
    matrix.sum_duplicates()  # canonical: sorted column indices, one entry per cell
    matrix.data[:] = 1.0  # a repeated pair is one interaction
    return matrix


def positions(ids: pd.Index, values: Sequence | pd.Series | np.ndarray, what: str, *,
              allow_unknown: bool = False) -> np.ndarray:
    """Positions of `values` in the unique index `ids`; an unknown value is an InputError, or -1 with
    `allow_unknown`."""
    if not ids.is_unique:
        raise InputError(f"the {what} ids are not unique: pass each {what} once")
    values = np.asarray(values, dtype=object)
    found = ids.get_indexer(values)
    if not allow_unknown and (unknown := found < 0).any():
        named = (f"{unknown.sum()} unknown users" if what == "user"  # user ids may be source ids: counted only
                 else f"unknown {what} {values[np.flatnonzero(unknown)[0]]!r}")
        raise InputError(f"{named}: not in the {what} index of the model or features")
    return found


def check_columns(frame: pd.DataFrame, names: Sequence[str], what: str) -> None:
    """InputError unless `frame` is a DataFrame with the columns `names` and no missing id."""
    if not isinstance(frame, pd.DataFrame):
        raise InputError(f"{what} must be a DataFrame with the columns {', '.join(names)}, not "
                         f"{type(frame).__name__}")
    if missing := [name for name in names if name not in frame.columns]:
        raise InputError(f"{what} lacks the column {missing[0]!r}: it needs {', '.join(names)}")
    ids = [name for name in names if name.endswith("_id")]
    if ids and frame[ids].isna().to_numpy().any():
        raise InputError(f"{what} has rows without {' or '.join(ids)}: drop them first")


def tag_list(values) -> list[str]:
    """A tag list as Python strs; None or NaN = no tags. InputError for a string or a non-string tag."""
    if values is None or (np.ndim(values) == 0 and not isinstance(values, str) and pd.isna(values)):
        return []
    if isinstance(values, str):
        raise InputError(f"tags must be lists of strings, not the string {values[:40]!r}")
    out = list(values)
    if not all(isinstance(tag, str) for tag in out):
        raise InputError("tags must be lists of strings")
    return out


def threadpool_limits(limits: int, user_api: str | None = None):
    """threadpoolctl.threadpool_limits, as a context manager ([baselines] extra)."""
    return require("threadpoolctl", "baselines").threadpool_limits(limits=limits, user_api=user_api)
