"""The shared fixtures of test_link.py and test_cli_link.py (registered in conftest.py): a synthetic download, its
fake upstream files, and the reference of its link outputs.

The expected tables of the full benchmark are built independently of link/: from the records the fake upstream files
were written from (the fake datasets of `fakes`), the public tables and the `text.render` functions. Their digests
become the reference in the fake download's linking/local/MANIFEST.json.in, as the package reference does for the
real download.
"""
import json
from types import SimpleNamespace

import fakes
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from textprefbench import data, datasets, fileio, identity, sources
from textprefbench.link import items, reviews, tables
from textprefbench.text import render

DATASETS = ("amazon_x", "goodreads_x")


def expected_tables(bench, linked, fake):
    """Table path -> the table a rebuild must give, for one fake dataset."""
    ds, link = fake.name, fake.link
    rel = lambda table, split: datasets.table_path(ds, table, split)  # noqa: E731
    selected = [(name, use, record) for name, use, record in link.records if use is not None]
    out = {rel(t, s): pq.read_table(linked / rel(t, s)) for t, s in
           [("users", "test"), ("users", "train"), ("profile_interactions", "test"),
            ("profile_interactions", "train")]}
    out[rel("item_tags", "items")] = pq.read_table(bench.root / rel("item_tags", "items"))
    # items: metadata, text with community reviews by rank
    authors = {r["author_id"]: r["name"] for name, _, r in selected if name == items.AUTHORS}
    genres = {r["book_id"]: r["genres"] for name, _, r in selected if name == items.GENRES}
    public_of = {sid: item for item, sid in link.items.items()}
    rendered, shown = {}, {}
    for name, use, record in selected:
        if use[0] != "items" or name in (items.AUTHORS, items.GENRES):
            continue
        sid = record["parent_asin" if link.amazon else "book_id"]
        if use[1]:
            shown.setdefault(sid, {})[use[1]] = render.render_review(fake.source, record)
        else:
            rendered[public_of[sid]] = (render.render_product(record) if link.amazon
                                        else render.render_book(record, authors, genres[sid]))
    order = sorted(rendered)
    metadata = [rendered[i].metadata | {"item_id": i, "text_concise": rendered[i].concise} for i in order]
    out[rel("item_metadata", "items")] = pa.Table.from_pylist(metadata, schema=items.metadata_schema())
    texts = [render.item_text(rendered[i], [v for _, v in sorted(shown.get(link.items[i], {}).items())])
             for i in order]
    out[rel("item_text", "items")] = pa.table({"item_id": order, "text_full": texts})
    fields = {row["item_id"]: row for row in metadata}
    reviewed = {(use[1], use[2], use[3]): record for _, use, record in selected if use[0] == "profile"}
    for split in datasets.SPLITS:
        users = [source_id for source_id, _, _, _ in link.users[split]]
        inputs = [render.profiler_input(fake.source, [(fields[item], reviewed[split, k, position])
                                                      for position, item in enumerate(profile_items)])
                  for k, (_, _, profile_items, _) in enumerate(link.users[split])]
        out[rel("profiler_inputs", split)] = pa.table({"user_id": users, "profiler_input": inputs})
        public = bench.user_order(ds, split)
        profile_table = pq.read_table(bench.root / rel("profiles", split))
        position = {user: k for k, user in enumerate(profile_table.column("user_id").to_pylist())}
        v2 = profile_table.take([position[user] for user in public])
        out[rel("profiles", split)] = v2.set_column(0, "user_id", pa.array(users))
        candidates = bench.candidates(ds, split)
        candidates["user_id"] = candidates.user_id.map(dict(zip(public, users)))
        out[rel("candidates", split)] = pa.Table.from_pandas(
            candidates.sort_values(["user_id", "item_id"], ignore_index=True), preserve_index=False)
    union = sorted(link.all_items.items())
    out[rel("item_source_ids", "items")] = pa.table({"item_id": [i for i, _ in union],
                                                     "source_item_id": [sid for _, sid in union]})
    pool = pd.read_parquet(linked / rel("interactions", "pool"))
    out[rel("interactions", "pool")] = pa.Table.from_pandas(pool, preserve_index=False)
    means = pool.assign(rating=pool.rating.astype(float)).groupby("item_id").rating.mean()
    public_items = bench.items(ds)
    public_items.insert(1, "rating_mean", public_items.item_id.map(means).astype(float))
    out[rel("items", "items")] = pa.Table.from_pandas(public_items, preserve_index=False)
    return out


def remove_item_only_files(bench, raw, dataset):
    """Delete from `raw` the upstream files that only `link items` reads (not the reviews): the profiler inputs
    reuse the items, so they must not need them."""
    listed = sources.Sources(bench)
    only_items = ({f.name for f in listed.files_for(dataset, "items")}
                  - {f.name for f in listed.files_for(dataset, "reviews")})
    assert only_items
    for name in only_items:
        (raw / datasets.source_of(dataset) / name).unlink()


def write_reference(root, entries):
    """Put `entries` (table path -> fields such as rows, digest, bytes, sha256) into the download's MANIFEST.json.in."""
    path = root / tables.MANIFEST_IN
    manifest_in = json.loads(path.read_text())
    for rel, fields in entries.items():
        manifest_in["files"][rel].update(fields)
    fileio.write_json_atomic(path, manifest_in)
    fakes.register_files(root, [tables.MANIFEST_IN])


@pytest.fixture(scope="module")
def linking(tmp_path_factory):
    base = tmp_path_factory.mktemp("link")
    root = fakes.make_dataset_dir(base / "bench", datasets=DATASETS, linked=True)
    raw = fakes.make_raw_sources(base / "raw", root)
    bench = data.Benchmark(root)
    specs = {fake.name: fake for fake in fakes._fakes(fakes._read_spec(root))}
    expected = {}
    for ds in DATASETS:
        expected |= expected_tables(bench, fakes.linked_dir(root), specs[ds])
    write_reference(root, {rel: {"rows": table.num_rows, "digest": identity.table_digest(table)}
                           for rel, table in expected.items()})
    return SimpleNamespace(root=root, raw=raw, expected=expected, fakes=specs)


@pytest.fixture(scope="module")
def review_digests(linking):
    """The derived references of the fake datasets' `link reviews` outputs, as the package reference has them."""
    bench = data.Benchmark(linking.root)
    out = {}
    for ds in DATASETS:
        for split in (None, *datasets.SPLITS):
            table = reviews.profile_reviews(bench, ds, linking.raw, split)
            out[f"{ds}/reviews/{split or 'both'}"] = {"rows": table.num_rows, "digest": identity.table_digest(table)}
    return out


def with_review_reference(monkeypatch, linking, review_digests):
    """A package reference for the fake download that adds the review digests (tables come from MANIFEST.json.in)."""
    sha256 = fileio.sha256_file(linking.root / tables.MANIFEST_IN)
    packaged = {"tables": {}, "derived": dict(review_digests)}
    monkeypatch.setattr(identity, "link_reference", lambda value: packaged if value == sha256 else None)
