"""Binary tag features of users and items, and the MLP's pair features [u * v, |u - v|].

The columns are the sorted unique tags, so the features do not depend on the process (no set order reaches them).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from textprefbench import datasets
from textprefbench.errors import InputError, require
from textprefbench.models import simple
from textprefbench.models.matrix import check_columns, positions, tag_list
from textprefbench.tags import profiles_digest

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix

    from textprefbench.data import Benchmark
    from textprefbench.llm.profiles import ProfileSet
    from textprefbench.tags import TagSet


@dataclass(frozen=True)
class TagSpace:
    """`tags`: the feature names, sorted; `column`: tag -> column (a clustered tag -> its cluster's column)."""

    tags: tuple[str, ...]
    column: Mapping[str, int]

    @classmethod
    def build(cls, *tag_lists: pd.Series, clusters: Mapping[str, str] | None = None) -> TagSpace:
        """The tags of all lists (Series of lists of str; missing lists skipped). With `clusters` (tag -> cluster
        name), a listed tag shares its cluster's column; the other tags keep their own."""
        clusters = dict(clusters or {})
        if not all(isinstance(key, str) and isinstance(value, str) for key, value in clusters.items()):
            raise InputError("clusters must map tags (str) to cluster names (str)")
        seen = sorted({tag for values in tag_lists for tags in pd.Series(values).to_numpy() for tag in tag_list(tags)})
        named = {clusters[tag] for tag in seen if tag in clusters}
        if clashes := sorted(named & {tag for tag in seen if tag not in clusters}):
            raise InputError(f"cluster name {clashes[0]!r} is also a tag outside the clusters: rename the cluster")
        names = tuple(sorted({clusters.get(tag, tag) for tag in seen}))
        where = {name: k for k, name in enumerate(names)}
        return cls(tags=names, column=MappingProxyType({tag: where[clusters.get(tag, tag)] for tag in seen}))


@dataclass(frozen=True)
class Encoded:
    """One 0/1 float32 row per id (`ids` unique), one column per feature of a TagSpace."""

    ids: pd.Index
    matrix: csr_matrix


def encode(ids: pd.Series | pd.Index | Sequence[str], tags: pd.Series | Sequence, space: TagSpace) -> Encoded:
    """Rows for `ids` from the aligned tag lists `tags` (by position); tags outside `space` are ignored."""
    sparse = require("scipy.sparse", "baselines")
    ids = pd.Index(np.asarray(ids, dtype=object), dtype=object)
    lists = list(tags.to_numpy() if isinstance(tags, pd.Series) else tags)
    if len(lists) != len(ids):
        raise InputError(f"encode: {len(ids)} ids but {len(lists)} tag lists; pass one list per id")
    if ids.isna().any() or not ids.is_unique:
        raise InputError("encode: ids must be unique and not missing")
    cells = {(row, space.column[tag]) for row, values in enumerate(lists) for tag in tag_list(values)
             if tag in space.column}
    rows, cols = (np.array(sorted(cells), dtype=np.int64).reshape(-1, 2).T if cells
                  else (np.zeros(0, np.int64), np.zeros(0, np.int64)))
    matrix = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                               shape=(len(ids), len(space.tags)))
    return Encoded(ids=ids, matrix=matrix)


def pair_features(users: Encoded, items: Encoded, pairs: pd.DataFrame) -> csr_matrix:
    """[u * v, |u - v|] per (user_id, item_id) row of `pairs` (float32 CSR, 2 x features columns). A user or item
    without a row is an InputError."""
    sparse = require("scipy.sparse", "baselines")
    check_columns(pairs, ("user_id", "item_id"), "pairs")
    if users.matrix.shape[1] != items.matrix.shape[1]:
        raise InputError("pair_features: users and items were encoded with different tag spaces")
    u = users.matrix[positions(users.ids, pairs.user_id, "user")]
    v = items.matrix[positions(items.ids, pairs.item_id, "item")]
    return sparse.hstack([u.multiply(v), abs(u - v)], format="csr")


def user_tags(bench: Benchmark, dataset: str, split: str, *, profiles: ProfileSet | None = None,
              allow_missing: bool = False) -> pd.Series:
    """user_id -> tag list of every user of the split: the published profiles' tags, or those of own `profiles`,
    which must cover every user (`llm.profiles.check_users`; with `allow_missing`, a user without one gets [])."""
    if profiles is None:
        table = bench.profiles(dataset, split)
        return pd.Series(table.tags.to_numpy(), index=pd.Index(table.user_id.to_numpy(dtype=object)), name="tags")
    from textprefbench.llm.profiles import check_users

    missing = check_users(profiles, bench, dataset, split, allow_missing=allow_missing)
    table = bench.profiles(dataset, split, own=profiles)
    return pd.Series([*table.tags.tolist(), *([[]] * len(missing))], dtype=object, name="tags",
                     index=pd.Index([*table.user_id.tolist(), *missing], dtype=object))


def split_item_tags(bench: Benchmark, dataset: str, split: str, *, profiles: ProfileSet | None = None,
                    tags: TagSet | None = None) -> pd.Series:
    """item_id -> tags of the split's vocabulary: the published item tags, or own `tags`, which must have been
    derived from the split's profiles in use (own `profiles` or the published ones). Own profiles need own tags:
    their vocabulary differs from the published one."""
    check_item_tags(bench, dataset, split, profiles=profiles, tags=tags)
    return bench.item_tags(dataset, split, own=tags)


def benchmark_tag_overlap(bench: Benchmark, dataset: str, split: str, candidates: pd.DataFrame, *,
                          profiles: ProfileSet | None = None, tags: TagSet | None = None,
                          allow_missing: bool = False) -> np.ndarray:
    """`simple.tag_overlap_scores` of the split's users (`user_tags`) and the items' tags of the split's vocabulary
    (`split_item_tags`)."""
    return simple.tag_overlap_scores(candidates, user_tags(bench, dataset, split, profiles=profiles,
                                                           allow_missing=allow_missing),
                                     split_item_tags(bench, dataset, split, profiles=profiles, tags=tags))


def check_item_tags(bench: Benchmark, dataset: str, split: str, *, profiles: ProfileSet | None = None,
                    tags: TagSet | None = None) -> None:
    """The checks of `split_item_tags`: own profiles come with own tags, own tags were derived from the profiles in
    use, and both vocabularies of the tag set with the same settings."""
    if tags is None:
        if profiles is not None:
            raise InputError("own profiles need own item tags, from their vocabulary: derive them with "
                             "`textprefbench tags --profiles DIR --out DIR` and pass --tags DIR")
        return
    if tags.provenance(dataset, split).get("profiles") != profiles_digest(bench, dataset, split, profiles):
        what = f"own profiles in {profiles.root}" if profiles is not None else "the published profiles"
        raise InputError(f"the item tags of {dataset} ({split}) in {tags.root} were derived from other profiles than "
                         f"{what}: derive them again with `textprefbench tags`, or pass the profiles they came from")
    if differ := tags.mixed_settings(dataset):
        raise InputError(f"the two vocabularies of {dataset} in {tags.root} were derived with other settings "
                         f"({', '.join(differ)} differ): derive both with the same settings into a new --out")


def benchmark_features(bench: Benchmark, dataset: str, split: str, *, profiles: ProfileSet | None = None,
                       tags: TagSet | None = None, allow_missing: bool = False) -> tuple[TagSpace, Encoded, Encoded]:
    """The benchmark MLP's features for evaluating `split` (HF categorical_mlp.TagFeatures): users = profiles of
    train then test (split test) or train only (`user_tags`: published, or own `profiles`); items = item tags of the
    split's vocabulary (`split_item_tags`: published, or own `tags`); the space = their tags."""
    datasets.check_split(split)
    users = pd.concat([user_tags(bench, dataset, s, profiles=profiles, allow_missing=allow_missing)
                       for s in datasets.training_splits(split)])
    item_tags = split_item_tags(bench, dataset, split, profiles=profiles, tags=tags)
    space = TagSpace.build(users, item_tags)
    return space, encode(users.index, users, space), encode(item_tags.index, item_tags, space)
