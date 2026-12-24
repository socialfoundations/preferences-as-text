"""The renderer reproduces the released text: `text_full`, `text_concise` and `profiler_input` of the
private full rebuild V2, rendered from the upstream JSON Lines files.

Needs $TEXTPREFBENCH_V2, the benchmark download (its linking keys) and $TEXTPREFBENCH_RAW, a folder with the
uncompressed upstream files in `amazon/` and `goodreads/`. Reports counts only, never text or ids.

- TEXTPREFBENCH_RENDER_DATASETS: comma-separated datasets (default: all six).
- TEXTPREFBENCH_RENDER_LIMIT: read at most this many selected lines per item file, and render the profiler inputs of
  at most this many users per split (default: all). With a limit, each decoded review is checked inside its item's
  text; without one, every text must be equal as a whole. A full run of all six datasets reads ~130 GB: a cluster job.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from collections.abc import Iterator
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from textprefbench.datasets import DATASETS, source_of, table_path
from textprefbench.text import render

pytestmark = pytest.mark.private
GOODREADS_CONTEXT = ("goodreads_book_authors.jsonl", "goodreads_book_genres_initial.jsonl")


def _datasets() -> list[str]:
    names = os.environ.get("TEXTPREFBENCH_RENDER_DATASETS")
    return [name.strip() for name in names.split(",") if name.strip()] if names else list(DATASETS)


def _limit() -> int | None:
    value = os.environ.get("TEXTPREFBENCH_RENDER_LIMIT")
    return int(value) if value else None


def _encoded_lines(path: Path, encoded: np.ndarray) -> Iterator[tuple[int, dict]]:
    """(rank, record) of the lines of an item-lines index: gap from the previous line * 8 + review rank."""
    with path.open("rb", buffering=2**20) as handle:
        for index in encoded.tolist():
            gap, rank = divmod(index, 8)
            line = next(islice(handle, gap - 1, gap), None)
            found = gap >= 1 and line is not None
            assert found, f"bad line index for {path.name}"
            yield rank, json.loads(line)


def _selected_lines(path: Path, lines: list[int]) -> dict[int, dict]:
    """The records of the given one-based line numbers."""
    out, previous = {}, 0
    with path.open("rb", buffering=2**20) as handle:
        for number in sorted(set(lines)):
            line = next(islice(handle, number - previous - 1, number - previous), None)
            found = line is not None
            assert found, f"{path.name} ends before a selected line"
            out[number], previous = json.loads(line), number
    return out


def _item_lookup(bench: Path, dataset: str) -> dict[str, str]:
    ids = pq.read_table(bench / table_path(dataset, "items", "items"), columns=["item_id"])["item_id"].to_pylist()
    keys = (bench / "linking" / "keys" / dataset / "item_keys.bin").read_bytes()
    assert len(keys) == 16 * len(ids)
    return {keys[i:i + 16].hex(): item for i, item in zip(range(0, len(keys), 16), ids)}


def _key(source_id: str) -> str:
    return hashlib.sha256(source_id.encode()).hexdigest()[:32]


def _render_items(dataset: str, raw: Path, keys: Path, lookup: dict, limit: int | None
                  ) -> tuple[dict[str, render.RenderedItem], dict[str, dict[int, str]]]:
    """Items rendered from their metadata records (rank 0) and the community reviews of each item (rank > 0)."""
    source = source_of(dataset)
    id_field = "parent_asin" if source == "amazon" else "book_id"
    rendered: dict[str, render.RenderedItem] = {}
    reviews: defaultdict[str, dict[int, str]] = defaultdict(dict)
    with np.load(keys / "item-lines.npz", allow_pickle=False) as index:
        if source == "goodreads":
            authors = {r["author_id"]: r["name"] for _, r in _encoded_lines(raw / GOODREADS_CONTEXT[0],
                                                                            index[GOODREADS_CONTEXT[0]])}
            genres = {r["book_id"]: r["genres"] for _, r in _encoded_lines(raw / GOODREADS_CONTEXT[1],
                                                                           index[GOODREADS_CONTEXT[1]])}
        for name in sorted(set(index.files) - set(GOODREADS_CONTEXT)):
            for rank, record in _encoded_lines(raw / name, index[name][:limit]):
                item = lookup[_key(str(record[id_field]))]
                if rank:
                    reviews[item][rank] = render.render_review(source, record)
                elif source == "goodreads":
                    rendered[item] = render.render_book(record, authors, genres[record["book_id"]])
                else:
                    rendered[item] = render.render_product(record)
    return rendered, reviews


def _item_differences(rendered: dict, reviews: dict, v2_items: dict, texts: dict, limit: int | None) -> dict:
    bad: defaultdict[str, int] = defaultdict(int)
    for item, got in rendered.items():
        want = v2_items[item]
        bad["text_concise"] += got.concise != want["text_concise"]
        bad["metadata"] += any(value != want[name] for name, value in got.metadata.items())
        if limit is None:
            shown = reviews.get(item, {})
            bad["text_full"] += render.item_text(got, [shown[n] for n in range(1, len(shown) + 1)]) != texts[item]
        else:
            bad["text_full_parts"] += not (texts[item] + "\n").startswith(render.item_text(got) + "\n")
    for item, shown in reviews.items():
        for rank, review in shown.items():
            line = f"\n\t{rank}. {review}."
            bad["review"] += line + "\n" not in texts[item] and not texts[item].endswith(line + ";")
    return dict(bad)


def _profiler_differences(dataset: str, split: str, raw: Path, keys: Path, v2_root: Path, lookup: dict,
                          v2_items: dict, limit: int | None) -> tuple[int, int]:
    """(users, differences): each user's selected reviews in benchmark order (= V2 users order), with V2 item fields."""
    source = source_of(dataset)
    id_field = "parent_asin" if source == "amazon" else "book_id"
    rows = [row for row in pq.read_table(keys / "profile_rows.parquet").to_pylist() if row["split"] == split]
    users = pq.read_table(v2_root / table_path(dataset, "users", split)).to_pydict()
    lengths = [len(ids) for ids in users["profile_item_ids"]][:limit]
    complete = sum(lengths) == len(rows) if limit is None else sum(lengths) <= len(rows)
    assert complete, f"{dataset} {split}: profile rows and V2 users differ in number"
    rows = rows[:sum(lengths)]
    by_file = defaultdict(list)
    for row in rows:
        by_file[row["file"]].append(row["line"])
    records = {(name, n): record for name, lines in by_file.items()
               for n, record in _selected_lines(raw / name, lines).items()}
    table = pq.read_table(v2_root / table_path(dataset, "profiler_inputs", split)).to_pydict()
    same_users = table["user_id"] == users["user_id"]
    assert same_users, f"{dataset} {split}: V2 users and profiler inputs differ in order"
    start = n_bad = 0
    for user, expected, length in zip(table["user_id"], table["profiler_input"], lengths):
        entries = []
        for row in rows[start:start + length]:
            review = records[row["file"], row["line"]]
            same_user = review["user_id"] == user
            assert same_user, "profile rows out of V2 user order"
            entries.append((v2_items[lookup[_key(str(review[id_field]))]], review))
        start += length
        n_bad += render.profiler_input(source, entries) != expected
    return len(lengths), n_bad


@pytest.mark.parametrize("dataset", _datasets())
def test_text_full_concise_profiler_input_digests(dataset: str, benchmark_root: Path, v2_root: Path,
                                                  raw_root: Path) -> None:
    limit, raw = _limit(), raw_root / source_of(dataset)
    keys = benchmark_root / "linking" / "keys" / dataset
    lookup = _item_lookup(benchmark_root, dataset)
    v2_items = {row["item_id"]: row
                for row in pq.read_table(v2_root / table_path(dataset, "item_metadata", "items")).to_pylist()}
    texts = dict(zip(*pq.read_table(v2_root / table_path(dataset, "item_text", "items")).to_pydict().values()))

    rendered, reviews = _render_items(dataset, raw, keys, lookup, limit)
    complete = limit is not None or len(rendered) == len(v2_items)
    assert complete, f"{dataset}: not every item was rendered"
    bad = _item_differences(rendered, reviews, v2_items, texts, limit)
    print(f"{dataset}: {len(rendered):,} items, {sum(map(len, reviews.values())):,} reviews; differences {bad}")
    ok = bool(rendered) and not any(bad.values())  # plain booleans: a failure must not print text or ids
    assert ok, f"{dataset}: items or reviews differ from V2 ({bad})"

    counts = [_profiler_differences(dataset, split, raw, keys, v2_root, lookup, v2_items, limit)
              for split in ("train", "test")]
    n_users, n_bad = map(sum, zip(*counts))
    print(f"{dataset}: {n_users:,} profiler inputs; {n_bad:,} differ")
    ok = n_users > 0 and n_bad == 0
    assert ok, f"{dataset}: {n_bad:,} of {n_users:,} profiler inputs differ from V2"
