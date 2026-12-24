"""Reviews of the profile users from the upstream files.

`profile_rows.parquet` records the upstream line of every profile review, in the full benchmark's row order (each
user's reviews oldest first, chronological ties included): review length alone would also select interactions held
out for scoring.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from textprefbench import datasets
from textprefbench.errors import IntegrityError
from textprefbench.link import keys
from textprefbench.sources import Sources, read_selected

if TYPE_CHECKING:
    import pyarrow as pa

    from textprefbench.data import Benchmark

ITEM_FIELD = {"amazon": "parent_asin", "goodreads": "book_id"}  # the source item id of an upstream record


class ProfileReview(NamedTuple):
    """One profile review: its split, source user id, position in the user's profile (from 0), public and source
    item ids, the upstream record, and its file and 1-based line."""
    split: str
    source_user_id: str
    position: int
    item_id: str
    source_item_id: str
    record: dict
    file: str
    line: int


def profile_records(bench: Benchmark, dataset: str, raw: Path, split: str | None = None) -> Iterator[ProfileReview]:
    """The profile reviews of `split` (both splits, train first, if None) in the full benchmark's
    row order. Each upstream file is read once, decoding only the selected lines."""
    source = datasets.source_of(dataset)
    rows = keys.profile_rows(bench, dataset, split)
    splits, files, lines = (rows.column(name).to_pylist() for name in ("split", "file", "line"))
    lookup = keys.item_lookup(bench, dataset)
    sources = Sources(bench)
    by_file: defaultdict[str, list[int]] = defaultdict(list)
    for k, name in enumerate(files):
        by_file[name].append(k)
    records: list[dict] = [{}] * len(files)
    for name, indices in sorted(by_file.items()):
        indices.sort(key=lines.__getitem__)
        selected = read_selected(sources.path(raw, name), [lines[k] for k in indices])
        for k, (_, record) in zip(indices, selected):
            records[k] = record
    previous, position = None, 0
    for k, record in enumerate(records):
        try:
            user, source_item = str(record["user_id"]), str(record[ITEM_FIELD[source]])
        except KeyError as error:
            raise IntegrityError(f"line {lines[k]:,} of {files[k]} has no {error} field: check the file with "
                                 "--recheck") from None
        position = position + 1 if (splits[k], user) == previous else 0
        previous = splits[k], user
        if (item := lookup.get(keys.source_key(source_item))) is None:
            raise IntegrityError(f"line {lines[k]:,} of {files[k]} reviews an item outside {dataset}: download the "
                                 "linking part again")
        yield ProfileReview(splits[k], user, position, item, source_item, record, files[k], lines[k])


def profile_reviews(bench: Benchmark, dataset: str, raw: Path, split: str | None = None) -> pa.Table:
    """The original profile reviews with their public ids: split, user_id (public), source_user_id, position,
    item_id, source_item_id, rating, review_title (Amazon only), review_text, source_file, source_line; in the full
    benchmark's row order, train first. IntegrityError unless each split's (user, item) pairs equal its public
    history."""
    import pyarrow as pa

    found = list(profile_records(bench, dataset, raw, split))
    parts = [split] if split else ["train", "test"]
    blocks = {part: [review for review in found if review.split == part] for part in parts}
    reviews = [review for part in parts for review in blocks[part]]  # train first, whatever the key's order
    users: list[str] = []
    for part in parts:
        block = blocks[part]
        public = bench.user_order(dataset, part)
        source_ids = list(dict.fromkeys(review.source_user_id for review in block))  # the full benchmark's row order
        if len(source_ids) != len(public):
            raise IntegrityError(f"{dataset} {part}: the linking keys select {len(source_ids)} profile users, the "
                                 f"profiles table has {len(public)}: download the benchmark again")
        row = {source_id: str(public[k]) for k, source_id in enumerate(source_ids)}
        mapped = [row[review.source_user_id] for review in block]
        pairs = sorted(zip(mapped, (review.item_id for review in block)), key=lambda pair: pair[0])  # stable
        history = bench.history(dataset, part)
        if pairs != list(zip(history.user_id.tolist(), history.item_id.tolist())):
            raise IntegrityError(f"{dataset} {part}: the linked reviews do not match the profile histories: check the "
                                 "upstream files with --recheck")
        users += mapped
    records = [review.record for review in reviews]
    return pa.table({
        "split": pa.array([review.split for review in reviews], pa.string()),
        "user_id": pa.array(users, pa.string()),
        "source_user_id": pa.array([review.source_user_id for review in reviews], pa.string()),
        "position": pa.array([review.position for review in reviews], pa.int32()),
        "item_id": pa.array([review.item_id for review in reviews], pa.string()),
        "source_item_id": pa.array([review.source_item_id for review in reviews], pa.string()),
        "rating": pa.array([record.get("rating") for record in records], pa.float32()),
        "review_title": pa.array([record.get("title") for record in records], pa.string()),
        "review_text": pa.array([record.get("review_text", record.get("text")) for record in records], pa.string()),
        "source_file": pa.array([review.file for review in reviews], pa.string()),
        "source_line": pa.array([review.line for review in reviews], pa.int32()),
    })
