"""The shared fixtures of test_link.py and test_cli_link.py (registered in conftest.py): a synthetic download, its
fake upstream files, and the reference of its link outputs.

The expected tables of the full benchmark are built independently of link/: from the records the fake upstream files
were written from (the fake datasets of `fakes`), the public tables and the `text.render` functions. Their digests
become the reference in the fake download's linking/local/MANIFEST.json.in, as the package reference does for the
real download.
"""
import json
import shutil
from pathlib import Path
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
    metadata, texts = fakes._item_tables(fake)  # item_metadata and item_text, rendered from the records
    order = list(fake.item_ids)
    assert order == sorted(order)
    out[rel("item_metadata", "items")] = pa.Table.from_pylist(metadata, schema=items.metadata_schema())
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
    """Delete from `raw` the upstream files only `link items` reads: the profiler inputs reuse the items."""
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


def places(linking, tmp_path, monkeypatch):
    """The folders of FOLDER_REFUSALS, made when a row asks for them."""
    def clone(git=True, head=True):
        clone = fakes.make_clone(tmp_path / "clone", ["/linked/", "/sources/"])  # whatever the package runs from
        if not git:
            monkeypatch.setenv("PATH", str(tmp_path / "no-git"))
        if not head:
            (clone / ".git" / "HEAD").unlink()  # git cannot tell: no fix in .gitignore
        return clone

    def folder(name, files):
        (tmp_path / name).mkdir()
        for file, text in files.items():
            (tmp_path / name / file).write_text(text)
        return tmp_path / name

    def hf_cache():
        from huggingface_hub import constants

        monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hf"))
        return tmp_path / "hf"

    def file(name):
        (tmp_path / name).write_text("x")
        return tmp_path / name

    return SimpleNamespace(tmp=tmp_path, root=linking.root, raw=linking.raw, clone=clone, folder=folder,
                           hf_cache=hf_cache, file=file)


needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
FOLDER_REFUSALS = [  # (setup: places -> (--raw, --out), message), refused by every link task before any work
    (lambda p: (p.raw, p.root / "out"), "--out .* is inside the benchmark download"),
    (lambda p: (p.raw, p.root.parent), "--out .* holds the benchmark download"),
    (lambda p: (p.tmp, p.tmp), "--raw and --out are the same folder"),
    (lambda p: (p.root / "raw", p.tmp / "out"), "--raw .* is inside the benchmark download"),
    (lambda p: (Path(tables.__file__).parent / "raw", p.tmp / "out"), "--raw .* is inside the textprefbench package"),
    (lambda p: (p.hf_cache() / "raw", p.tmp / "out"), "--raw .* is inside the Hugging Face cache"),
    pytest.param(lambda p: (p.raw, p.clone() / "other"), "--out .* is inside a clone of the textprefbench repository "
                 ".* not ignored by git: .* list it in .gitignore", marks=needs_git),
    pytest.param(lambda p: (p.clone() / "raw", p.tmp / "out"), "--raw .* is inside a clone of the textprefbench "
                 "repository", marks=needs_git),
    pytest.param(lambda p: (p.raw, p.clone(git=False) / "x"), r"ignored \(git not found\): choose a folder outside "
                 "it$", marks=needs_git),
    pytest.param(lambda p: (p.raw, p.clone(head=False) / "x"), r"git cannot check whether it is ignored \(.*\): "
                 "choose a folder outside it$", marks=needs_git),
    (lambda p: (p.raw, p.folder("busy", {"notes.txt": "x"})), "not empty and holds no LINKED.json"),
    (lambda p: (p.raw, p.folder("other", {tables.LINKED: json.dumps({"manifest_in_sha256": "0" * 64})})),
     "another benchmark revision"),
    (lambda p: (p.raw, p.file("file")), "is a file"),
]
