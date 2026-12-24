"""Item metadata and item text (with up to five community reviews) from the upstream files.

The lines come from `item-lines.npz`; rendering is `text.render`'s, which reproduces the release text (the full
benchmark's `item_metadata`, `text_full`) byte for byte.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

from textprefbench import datasets
from textprefbench.errors import IntegrityError
from textprefbench.link import keys
from textprefbench.link.reviews import ITEM_FIELD
from textprefbench.sources import Sources, read_lines
from textprefbench.text import render

if TYPE_CHECKING:
    import pyarrow as pa

    from textprefbench.data import Benchmark

AUTHORS, GENRES = "goodreads_book_authors.jsonl", "goodreads_book_genres_initial.jsonl"  # Goodreads context files


def metadata_schema() -> pa.Schema:
    """The columns of the full benchmark's item_metadata."""
    import pyarrow as pa

    strings = pa.list_(pa.field("element", pa.string()))
    return pa.schema([
        ("item_id", pa.string()), ("title", pa.string()), ("creators", strings), ("categories", strings),
        ("description", pa.string()), ("features", strings), ("price", pa.string()), ("main_category", pa.string()),
        ("publication_year", pa.int32()), ("publication_month", pa.int32()), ("num_pages", pa.int32()),
        ("text_concise", pa.string()),
    ])


def restore(bench: Benchmark, dataset: str, raw: Path) -> tuple[pa.Table, pa.Table, pa.Table]:
    """(item_metadata, item_text, item_source_ids) of the dataset's items, sorted by public item id;
    item_source_ids (item_id, source_item_id) covers these items only (a rebuild adds the pool-only ones)."""
    import pyarrow as pa

    source = datasets.source_of(dataset)
    lookup = keys.item_lookup(bench, dataset)
    lines = keys.item_lines(bench, dataset)
    sources = Sources(bench)

    def records(name: str):
        return read_lines(sources.path(raw, name), lines[name])

    context = {}
    try:
        if source == "goodreads":
            context = {"authors": {r["author_id"]: r["name"] for _, r in records(AUTHORS)},
                       "genres": {str(r["book_id"]): r["genres"] for _, r in records(GENRES)}}
        rendered, source_ids, reviews = _read(source, lookup, lines, records, context)
    except KeyError as error:
        raise IntegrityError(f"a selected line of the upstream files of {dataset} has no {error} field: download "
                             "the linking part again") from None
    if len(rendered) != len(lookup):
        raise IntegrityError(f"{dataset}: the upstream files give {len(rendered)} of {len(lookup)} items: download "
                             "the linking part again")
    order = sorted(rendered)
    fields, texts = [], []
    for item in order:
        shown = reviews.pop(source_ids[item], {})
        if sorted(shown) != list(range(1, len(shown) + 1)):
            raise IntegrityError(f"{dataset}: the community reviews of an item skip a rank: download the linking "
                                 "part again")
        entry = rendered.pop(item)
        fields.append(entry.metadata | {"item_id": item, "text_concise": entry.concise})
        texts.append(render.item_text(entry, [shown[n] for n in sorted(shown)]))
    if reviews:
        raise IntegrityError(f"{dataset}: community reviews of items outside the catalogue: download the linking "
                             "part again")
    return (pa.Table.from_pylist(fields, schema=metadata_schema()),
            pa.table({"item_id": pa.array(order, pa.string()), "text_full": pa.array(texts, pa.string())}),
            pa.table({"item_id": pa.array(order, pa.string()),
                      "source_item_id": pa.array([source_ids[item] for item in order], pa.string())}))


def _read(source: str, lookup: dict[str, str], lines: dict, records, context: dict
          ) -> tuple[dict, dict[str, str], defaultdict[str, dict[int, str]]]:
    """(public item -> RenderedItem, public item -> source id, source id -> {rank: rendered community review})."""
    rendered: dict[str, render.RenderedItem] = {}
    source_ids: dict[str, str] = {}
    reviews: defaultdict[str, dict[int, str]] = defaultdict(dict)
    for name in sorted(set(lines) - {AUTHORS, GENRES}):
        for rank, record in records(name):
            sid = str(record[ITEM_FIELD[source]])
            if rank:
                if rank in reviews[sid]:
                    raise IntegrityError(f"{name}: two community reviews of rank {rank} for one item: download the "
                                         "linking part again")
                reviews[sid][rank] = render.render_review(source, record)
                continue
            if (item := lookup.get(keys.source_key(sid))) is None or item in rendered:
                raise IntegrityError(f"{name}: a metadata line of an unknown or repeated item: download the linking "
                                     "part again")
            source_ids[item] = sid
            rendered[item] = _render(source, record, sid, context)
    return rendered, source_ids, reviews


def _render(source: str, record: dict, sid: str, context: dict):
    if source == "amazon":
        return render.render_product(record)
    if sid not in context["genres"]:
        raise IntegrityError(f"{GENRES} has no line for a book of the catalogue: download the linking part again")
    return render.render_book(record, context["authors"], context["genres"][sid])
