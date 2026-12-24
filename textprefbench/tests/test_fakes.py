import functools
import gzip
import hashlib
import json
import logging
import re
import shutil
import subprocess
import sys
import zlib

import fakes
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

import textprefbench
from textprefbench import fileio, testing

DATASETS = ("amazon_x", "goodreads_x")
KEY = {"amazon": "parent_asin", "goodreads": "book_id"}  # the item id field of the upstream records


def read(root, rel):
    return pd.read_parquet(root / rel)


def core(root, dataset, table, split):
    return read(root, f"data/core/{dataset}/{table}/{split}.parquet")


def public_order(root, dataset, split):
    users = core(root, dataset, "profiles", split).user_id.to_numpy()
    return users[np.load(root / f"linking/keys/{dataset}/user_order_{split}.npy")]


def item_lookup(bench, dataset):
    """Hex of each 16-byte key of item_keys.bin -> the public item id."""
    items = core(bench, dataset, "items", "items").item_id.tolist()
    keys = (bench / f"linking/keys/{dataset}/item_keys.bin").read_bytes()
    return {keys[16 * k:16 * k + 16].hex(): item for k, item in enumerate(items)}


# --- make_dataset_dir --------------------------------------------------------------------------------------------


def test_manifest_lists_every_file_with_its_digest(fake_benchmark):
    files = json.loads((fake_benchmark / "MANIFEST.json").read_text())["files"]
    on_disk = sorted(path.relative_to(fake_benchmark).as_posix() for path in fake_benchmark.rglob("*")
                     if path.is_file() and path.name != "MANIFEST.json"
                     and ".textprefbench" not in path.relative_to(fake_benchmark).parts)
    assert sorted(files) == on_disk
    for rel, entry in files.items():
        assert entry["sha256"] == fileio.sha256_file(fake_benchmark / rel)
        assert entry["bytes"] == (fake_benchmark / rel).stat().st_size
    masks = [rel for rel in on_disk if re.fullmatch(r"linking/keys/[a-z_]+/pool-\d+\.bin", rel)]
    assert len(masks) == 3  # amazon_x: its own and the shared category; goodreads_x: the interactions file
    # tables, user orders, weights, predictions, keys; sources.json, requirements.txt, MANIFEST.json.in
    assert len(on_disk) == len(DATASETS) * (10 + 2 + 2 + 4 + 5) + len(masks) + 3


def test_linking_part_without_raw_files(fake_benchmark):
    keys = fake_benchmark / "linking/keys/goodreads_x"
    items = core(fake_benchmark, "goodreads_x", "items", "items")
    assert (keys / "item_keys.bin").stat().st_size == 16 * len(items)
    order = np.load(keys / "item_order.npy")
    pool = read(fakes.linked_dir(fake_benchmark), "data/core/goodreads_x/interactions/pool.parquet")
    catalogue = set(pool.item_id) | set(items.item_id)
    assert order.dtype == np.uint32 and len(order) == len(catalogue) > len(items)  # pool-only items
    assert set(f"g{n:07d}" for n in order) == catalogue
    with np.load(keys / "item-lines.npz") as lines:
        assert sorted(lines.files) == ["goodreads_book_authors.jsonl", "goodreads_book_genres_initial.jsonl",
                                       "goodreads_books_x.jsonl", "goodreads_reviews_dedup.jsonl"]
        assert all(lines[name].dtype == np.uint32 and (lines[name] >= 8).all() for name in lines.files)
        assert (lines["goodreads_books_x.jsonl"] % 8 == 0).all() and len(lines["goodreads_books_x.jsonl"]) == 80
        assert set(lines["goodreads_reviews_dedup.jsonl"] % 8) <= {1, 2, 3}
    rows = pq.read_table(keys / "profile_rows.parquet")
    assert str(rows.schema) == "split: string\nfile: string\nline: int32"
    splits = rows["split"].to_pylist()
    assert splits == sorted(splits, key=["train", "test"].index) and set(rows["file"].to_pylist()) == {
        "goodreads_reviews_x.jsonl"}
    assert splits.count("test") == len(core(fake_benchmark, "goodreads_x", "history", "test"))
    sources = json.loads((fake_benchmark / "linking/sources.json").read_text())
    entry = sources["datasets"]["goodreads_x"]
    assert set(entry["reviews"]) <= set(entry["rebuild"]) and entry["rebuild"] == sorted(entry["rebuild"])
    assert set(sources["files"]) == {name for ds in sources["datasets"].values() for name in ds["rebuild"]}
    assert all(("hub_path" in spec) == (not name.startswith("goodreads_")) for name, spec in sources["files"].items())
    reference = json.loads((fake_benchmark / "linking/local/MANIFEST.json.in").read_text())["files"]
    assert len(reference) == 16 * len(DATASETS)
    assert reference["data/core/goodreads_x/interactions/pool.parquet"]["rows"] == len(pool)
    assert (fake_benchmark / "linking/requirements.txt").read_text().split() == list(fakes.LINK_PINS)


def test_linking_part_is_optional(tmp_path):
    root = fakes.make_dataset_dir(tmp_path, n_users=2, linking=False)
    assert sorted(path.name for path in (root / "linking/keys/amazon_x").iterdir()) == [
        "user_order_test.npy", "user_order_train.npy"]
    assert not (root / "linking/sources.json").exists()
    raw = fakes.make_raw_sources(tmp_path / "raw", root)  # the upstream files do not need the keys
    assert (raw / "goodreads/goodreads_reviews_x.jsonl").is_file()


def test_same_arguments_same_bytes(tmp_path):
    first = fakes.make_dataset_dir(tmp_path / "a", n_users=4, linked=True)
    second = fakes.make_dataset_dir(tmp_path / "b", n_users=4, linked=True)
    third = fakes.make_dataset_dir(tmp_path / "c", n_users=4, seed=1)
    assert (first / "MANIFEST.json").read_bytes() == (second / "MANIFEST.json").read_bytes()
    assert (first / "MANIFEST.json").read_bytes() != (third / "MANIFEST.json").read_bytes()
    one, two = fakes.linked_dir(first), fakes.linked_dir(second)
    linked = sorted(p.relative_to(one).as_posix() for p in one.rglob("*") if p.is_file())
    assert len(linked) == 2 * 9 + 1
    assert all(fileio.sha256_file(one / rel) == fileio.sha256_file(two / rel) for rel in linked)


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("split", ["test", "train"])
def test_tables_are_consistent(fake_benchmark, dataset, split):
    prefix = dataset[0]
    profiles = core(fake_benchmark, dataset, "profiles", split)
    candidates = core(fake_benchmark, dataset, "candidates", split)
    history = core(fake_benchmark, dataset, "history", split)
    items = read(fake_benchmark, f"data/core/{dataset}/items/items.parquet")
    assert len(profiles) == 12 and profiles.user_id.is_unique and profiles.user_id.is_monotonic_increasing
    assert all(re.fullmatch(r"u[0-9a-f]{24}", user) for user in profiles.user_id)
    assert all(re.fullmatch(prefix + r"[0-9]{7}", item) for item in items.item_id)
    assert items.item_id.is_monotonic_increasing and len(items) == 80
    assert candidates.label.dtype == np.int8 and set(candidates.label) == {0, 1}
    assert candidates.equals(candidates.sort_values(["user_id", "item_id"], ignore_index=True))
    assert not candidates.duplicated(["user_id", "item_id"]).any()
    per_user = candidates.groupby("user_id").label.agg(["size", "sum"])
    assert (per_user["size"] == 10).all() and (per_user["sum"] >= 1).all() and (per_user["sum"] < 10).all()
    assert set(per_user.index) == set(profiles.user_id) == set(history.user_id)
    assert not candidates.merge(history, on=["user_id", "item_id"]).shape[0]  # candidates are outside the history
    assert set(candidates.item_id) | set(history.item_id) <= set(items.item_id)
    vocabulary = set(np.concatenate(profiles.tags.to_numpy()))
    tags = read(fake_benchmark, f"data/core/{dataset}/item_tags/items.parquet")
    assert len(tags) == 2 * len(items) and set(tags.vocabulary) == {"test", "train"}
    item_vocabulary = set(np.concatenate(tags[tags.vocabulary == split].tags.to_numpy()))
    assert all(len(set(row)) == 5 for row in tags.tags)
    assert vocabulary <= item_vocabulary or vocabulary & item_vocabulary  # tag overlap is possible


@pytest.mark.parametrize("dataset", DATASETS)
def test_user_order_is_a_non_identity_permutation(fake_benchmark, dataset):
    for split in ("test", "train"):
        order = np.load(fake_benchmark / f"linking/keys/{dataset}/user_order_{split}.npy")
        assert order.dtype == np.uint16 and sorted(order) == list(range(12))
        assert not np.array_equal(order, np.arange(12))


@pytest.mark.parametrize("dataset", DATASETS)
def test_popularity_and_cooccurrences_come_from_the_pool(fake_benchmark, dataset):
    pool = read(fakes.linked_dir(fake_benchmark), f"data/core/{dataset}/interactions/pool.parquet")
    items = read(fake_benchmark, f"data/core/{dataset}/items/items.parquet")
    counts = pool.groupby("item_id").user_id.nunique().reindex(items.item_id, fill_value=0)
    assert items.rating_count.dtype == np.int32 and (items.rating_count.to_numpy() == counts.to_numpy()).all()
    pairs = read(fake_benchmark, f"data/core/{dataset}/cooccurrences/pool.parquet")
    assert len(pairs) > 0 and (pairs.n_users >= 5).all() and (pairs.item_id < pairs.other_item_id).all()
    assert pairs.equals(pairs.sort_values(["item_id", "other_item_id"], ignore_index=True))
    first = pairs.iloc[0]
    shared = (set(pool.user_id[pool.item_id == first.item_id]) & set(pool.user_id[pool.item_id == first.other_item_id]))
    assert len(shared) == first.n_users


@pytest.mark.parametrize("dataset", DATASETS)
def test_baselines_files(fake_benchmark, dataset):
    test = core(fake_benchmark, dataset, "candidates", "test")
    for alpha in (1, 40):
        weights = np.load(fake_benchmark / f"weights/{dataset}/als-{alpha}.npz")
        assert weights["users"].shape == (24, fakes.FACTORS) and weights["items"].shape == (80, fakes.FACTORS)
        assert weights["users"].dtype == weights["items"].dtype == np.float32
    sample = np.random.RandomState(0).permutation(public_order(fake_benchmark, dataset, "test"))[:100]
    for name in fakes.PREDICTIONS:
        predictions = read(fake_benchmark, f"predictions/{dataset}/{name}.parquet")
        assert list(predictions.columns) == ["user_id", "item_id", "score"]
        assert predictions.score.dtype == (np.float32 if name == "mlp" else np.float64)
        expected = test if name == "mlp" else test[test.user_id.isin(sample)]
        assert predictions[["user_id", "item_id"]].equals(expected[["user_id", "item_id"]].reset_index(drop=True))
        assert predictions.score.between(0, 1).all()


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("split", ["test", "train"])
def test_linked_rows_follow_the_user_order(fake_benchmark, dataset, split):
    linked = fakes.linked_dir(fake_benchmark)
    users = read(linked, f"data/core/{dataset}/users/{split}.parquet")
    interactions = read(linked, f"data/core/{dataset}/profile_interactions/{split}.parquet")
    inputs = read(linked, f"data/review_text/{dataset}/profiler_inputs/{split}.parquet")
    history = core(fake_benchmark, dataset, "history", split).groupby("user_id").item_id.apply(list)
    assert users.user_id.is_monotonic_increasing and users.user_id.is_unique
    assert (users.user_id == inputs.user_id).all()
    pattern = r"A[A-Z0-9]{27}" if dataset.startswith("amazon") else r"[0-9a-f]{32}"
    assert all(re.fullmatch(pattern, user) for user in users.user_id)
    for source_id, items, public in zip(users.user_id, users.profile_item_ids, public_order(fake_benchmark, dataset,
                                                                                            split)):
        rows = interactions[interactions.user_id == source_id]
        assert list(items) == list(rows.item_id) == history[public]
        assert list(rows.position) == list(range(len(rows)))
    assert interactions.position.dtype == np.int32 and interactions.rating.dtype == np.float32
    text = read(linked, f"data/review_text/{dataset}/item_text/items.parquet")
    assert text.item_id.equals(read(fake_benchmark, f"data/core/{dataset}/items/items.parquet").item_id)


# --- make_raw_sources -------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def raw_sources(fake_benchmark, tmp_path_factory):
    return fakes.make_raw_sources(tmp_path_factory.mktemp("raw"), fake_benchmark, archives=True)


def source_lines(raw, source, name):
    return (raw / source / name).read_bytes().splitlines()


def item_records(raw, source, dataset, bench):
    """(rank, record) of the selected lines of item-lines.npz, decoded as the linking code does."""
    selected = []
    with np.load(bench / f"linking/keys/{dataset}/item-lines.npz") as index:
        for name in index.files:
            lines, line = source_lines(raw, source, name), 0
            for value in index[name].tolist():
                line += value // 8
                selected.append((name, value % 8, json.loads(lines[line - 1])))
    return selected


def test_sources_json_describes_the_files(fake_benchmark, raw_sources):
    files = json.loads((fake_benchmark / "linking/sources.json").read_text())["files"]
    written = sorted(p.relative_to(raw_sources).as_posix() for p in raw_sources.rglob("*.jsonl"))
    assert written == sorted(f"{'goodreads' if n.startswith('goodreads_') else 'amazon'}/{n}" for n in files)
    for rel in written:
        data, spec = (raw_sources / rel).read_bytes(), files[rel.split("/")[1]]
        assert (len(data), hashlib.sha256(data).hexdigest()) == (spec["bytes"], spec["sha256"])
        archive = (raw_sources / rel).with_name(spec["url"].rsplit("/", 1)[1]).read_bytes()
        assert gzip.decompress(archive) == data and len(archive) == spec["gzip_bytes"]
        assert spec["url"].startswith(fakes.FAKE_URL)
    assert files["goodreads_books_x.jsonl"]["url"].endswith("/goodreads_books_x.json.gz")


@pytest.mark.parametrize("dataset", DATASETS)
def test_item_lines_select_each_item_once(fake_benchmark, raw_sources, dataset):
    source = dataset.split("_")[0]
    key = KEY[source]
    items = core(fake_benchmark, dataset, "items", "items").item_id.tolist()
    lookup = item_lookup(fake_benchmark, dataset)
    selected = item_records(raw_sources, source, dataset, fake_benchmark)
    main = [r for name, rank, r in selected if rank == 0 and name.startswith(("meta_", "goodreads_books_"))]
    assert sorted(lookup[hashlib.sha256(r[key].encode()).hexdigest()[:32]] for r in main) == items
    reviews = [(r[key], rank) for name, rank, r in selected if rank]
    assert len(set(reviews)) == len(reviews) and {sid for sid, _ in reviews} <= {r[key] for r in main}
    if source == "goodreads":
        genres = [r for name, _, r in selected if name == "goodreads_book_genres_initial.jsonl"]
        authors = {r["author_id"] for name, _, r in selected if name == "goodreads_book_authors.jsonl"}
        assert {r["book_id"] for r in genres} == {r["book_id"] for r in main}
        assert {a["author_id"] for r in main for a in r["authors"]} == authors


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("split", ["test", "train"])
def test_profile_rows_rebuild_users_and_histories(fake_benchmark, raw_sources, dataset, split):
    source = dataset.split("_")[0]
    key = KEY[source]
    lookup = item_lookup(fake_benchmark, dataset)
    rows = pq.read_table(fake_benchmark / f"linking/keys/{dataset}/profile_rows.parquet").to_pylist()
    records = [json.loads(source_lines(raw_sources, source, r["file"])[r["line"] - 1]) for r in rows
               if r["split"] == split]
    users = read(fakes.linked_dir(fake_benchmark), f"data/core/{dataset}/users/{split}.parquet")
    assert list(dict.fromkeys(r["user_id"] for r in records)) == users.user_id.tolist()
    linked = [item for row in users.profile_item_ids for item in row]
    assert [lookup[hashlib.sha256(r[key].encode()).hexdigest()[:32]] for r in records] == linked
    interactions = read(fakes.linked_dir(fake_benchmark),
                        f"data/core/{dataset}/profile_interactions/{split}.parquet")
    assert [float(r["rating"]) for r in records] == interactions.rating.tolist()
    membership = pd.DataFrame({"user_id": np.repeat(public_order(fake_benchmark, dataset, split),
                                                    users.profile_item_ids.map(len)), "item_id": linked})
    history = core(fake_benchmark, dataset, "history", split)
    assert membership.sort_values("user_id", kind="stable", ignore_index=True).equals(history)


@pytest.mark.parametrize("dataset", DATASETS)
def test_pool_bitmaps_select_the_pool(fake_benchmark, raw_sources, dataset):
    source = dataset.split("_")[0]
    keys = fake_benchmark / f"linking/keys/{dataset}"
    spec = json.loads((keys / "pool.json").read_text())
    rows = []
    for part in spec["files"]:
        lines = source_lines(raw_sources, source, part["name"])
        mask = np.unpackbits(np.frombuffer(zlib.decompress((keys / part["mask"]).read_bytes()), np.uint8))
        assert len(lines) == part["rows"] and mask.sum() == part["selected"] and not mask[part["rows"]:].any()
        rows += [json.loads(lines[k]) for k in np.flatnonzero(mask[:part["rows"]])]
    key = KEY[source]
    catalogue = {r[key] for name, rank, r in item_records(raw_sources, source, dataset, fake_benchmark)
                 if rank == 0 and name.startswith(("meta_", "goodreads_books_"))}
    union = sorted(catalogue | {r[key] for r in rows})  # the item order numbers this union, sorted as strings
    numbers = np.load(keys / "item_order.npy")
    assert len(union) == len(numbers) > len(catalogue)
    public = dict(zip(union, (f"{dataset[0]}{n:07d}" for n in numbers)))
    pool = read(fakes.linked_dir(fake_benchmark), f"data/core/{dataset}/interactions/pool.parquet")
    assert spec["dataset"] == dataset and spec["rows"] == len(rows) == len(pool)
    restored = pd.DataFrame({"user_id": [r["user_id"] for r in rows], "item_id": [public[r[key]] for r in rows],
                             "rating": np.array([r["rating"] for r in rows], np.float32)})
    assert restored.sort_values(["user_id", "item_id"], ignore_index=True).equals(pool)


def test_raw_sources_are_shared_and_deterministic(tmp_path):
    first = fakes.make_dataset_dir(tmp_path / "a", datasets=("amazon_x", "goodreads_x"), n_users=3)
    fakes.make_dataset_dir(first, datasets=("amazon_y", "goodreads_y"), n_users=3, seed=4, linked=True)
    both = fakes.make_dataset_dir(tmp_path / "b", datasets=("amazon_x", "goodreads_x"), n_users=3)
    assert (first / "linking/keys/amazon_x/item_keys.bin").read_bytes() == (
        both / "linking/keys/amazon_x/item_keys.bin").read_bytes()
    assert (first / "linking/keys/amazon_x/item-lines.npz").read_bytes() != (  # the shared files grew
        both / "linking/keys/amazon_x/item-lines.npz").read_bytes()
    sources = json.loads((first / "linking/sources.json").read_text())["datasets"]
    assert sorted(sources) == ["amazon_x", "amazon_y", "goodreads_x", "goodreads_y"]
    assert "Fake_Shared.jsonl" in set(sources["amazon_x"]["rebuild"]) & set(sources["amazon_y"]["rebuild"])
    assert set(sources["goodreads_x"]["rebuild"]) & set(sources["goodreads_y"]["rebuild"]) == {
        "goodreads_book_authors.jsonl", "goodreads_book_genres_initial.jsonl", "goodreads_reviews_dedup.jsonl"}
    files = json.loads((first / "MANIFEST.json").read_text())["files"]
    assert all(files[rel]["sha256"] == fileio.sha256_file(first / rel) for rel in files)
    one = fakes.make_raw_sources(tmp_path / "raw1", first)
    two = fakes.make_raw_sources(tmp_path / "raw2", first)
    names = sorted(p.relative_to(one).as_posix() for p in one.rglob("*"))
    assert names == sorted(p.relative_to(two).as_posix() for p in two.rglob("*"))
    assert all((one / n).read_bytes() == (two / n).read_bytes() for n in names if (one / n).is_file())
    marker = json.loads((fakes.linked_dir(first) / "LINKED.json").read_text())
    assert {rel.split("/")[2] for rel in marker["tables"]} == {"amazon_y", "goodreads_y"}


@pytest.mark.benchmark
def test_raw_sources_rebuild_with_the_benchmark_linking_code(benchmark_root, tmp_path):
    """The linking code of the real download, run in a subprocess on a fake download and its upstream files: its own
    checks (SHA-256, line indexes, pool bitmaps and counts, history membership) pass, and every table of the fake
    link output it also builds (item_metadata and item_text included; not the placeholder profiler_inputs) is equal
    to its own."""
    pytest.importorskip("duckdb")
    bench = fakes.make_dataset_dir(tmp_path / "bench", datasets=("amazon_x", "amazon_y", "goodreads_x"),
                                   n_users=4, n_items=40, linked=True)
    raw = fakes.make_raw_sources(tmp_path / "raw", bench)
    code = tmp_path / "code"
    shutil.copytree(benchmark_root / "linking", code / "linking", ignore=shutil.ignore_patterns("keys", "local"))
    shutil.copytree(bench / "linking/keys", code / "linking/keys", dirs_exist_ok=True)
    shutil.copytree(bench / "linking", code / "linking", ignore=shutil.ignore_patterns("keys"), dirs_exist_ok=True)
    shutil.copytree(bench / "data", code / "data")
    script = (
        "import sys\nfrom pathlib import Path\nimport duckdb, pyarrow.parquet as pq\n"
        "from linking import rebuild\n"
        "raw, out, linked = map(Path, sys.argv[1:4])\n"
        "saved = {}\n"
        "def save(out, dataset, table, split, data):\n"
        "    name = rebuild.path_for(dataset, table, split)\n"
        "    assert data.num_rows == rebuild.REFERENCE[name]['rows'], name\n"
        "    saved[name] = data\n"
        "rebuild.save, rebuild.verify = save, lambda *args, **kwargs: None\n"
        "pool = hasattr(duckdb.DuckDBPyConnection, 'fetch_record_batch')\n"
        "if not pool:\n"
        "    rebuild.restore_pool = lambda *args: None\n"
        "for dataset in sys.argv[4:]:\n"
        "    source = raw / dataset.split('_')[0]\n"
        "    rebuild.restore(dataset, source, out)\n"
        "    rebuild.reviews(dataset, source, out, None)\n"
        "for name, table in saved.items():\n"
        "    if (linked / name).exists() and ('review_text' not in name or '/item_text/' in name):\n"
        "        mine = pq.read_table(linked / name)\n"
        "        assert mine.cast(table.schema).equals(table), name\n"
        "print(len(saved), pool)\n")
    (tmp_path / "out").mkdir()
    result = subprocess.run([sys.executable, "-c", script, str(raw), str(tmp_path / "out"),
                             str(fakes.linked_dir(bench)), "amazon_x", "amazon_y", "goodreads_x"],
                            cwd=code, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-3000:]
    count, pool = result.stdout.split()[-2:]
    assert int(count) == 3 * (16 if pool == "True" else 13)


def test_linked_marker_lists_the_tables(fake_benchmark, fake_linked):
    assert fake_linked == fakes.linked_dir(fake_benchmark) == fake_benchmark.with_name("bench-linked")
    marker = json.loads((fake_linked / "LINKED.json").read_text())
    tables = sorted(path.relative_to(fake_linked).as_posix() for path in fake_linked.rglob("*.parquet"))
    assert marker["tables"] == tables and len(tables) == len(DATASETS) * 9
    assert marker["manifest_in_sha256"] == fileio.sha256_file(fake_benchmark / "linking/local/MANIFEST.json.in")
    assert marker["benchmark_revision"] is None and marker["version"] == textprefbench.__version__


def test_link_output_is_outside_the_download(tmp_path):
    root = fakes.make_dataset_dir(tmp_path / "bench", datasets=("amazon_x",), n_users=2, linked=True,
                                  baselines=False, linking=False, linked_out=tmp_path / "out")
    assert not fakes.linked_dir(root).exists() and (tmp_path / "out/LINKED.json").is_file()
    assert json.loads((tmp_path / "out/LINKED.json").read_text())["manifest_in_sha256"] is None  # no linking part
    assert not [path for path in root.rglob("*") if "users" in path.parts or path.name == "LINKED.json"]


def test_small_and_custom_directories(tmp_path):
    root = fakes.make_dataset_dir(tmp_path, datasets=("goodreads_only",), n_users=1, n_candidates=2, n_items=6,
                                  baselines=False)
    files = json.loads((root / "MANIFEST.json").read_text())["files"]
    assert not [rel for rel in files if rel.startswith(("weights", "predictions"))]
    candidates = core(root, "goodreads_only", "candidates", "test")
    assert sorted(candidates.label) == [0, 1]


# --- FakeEngine --------------------------------------------------------------------------------------------------


def chat(text):
    return [{"role": "system", "content": "be brief"}, {"role": "user", "content": text}]


def drain(engine):
    """The finished outputs, as the runner loop keeps them."""
    outputs = []
    while engine.llm_engine.has_unfinished_requests():
        outputs += [output for output in engine.llm_engine.step() if output.finished]
    return outputs


def test_engine_ids_order_and_attempt_numbers():
    seen = []

    def replies(messages, n):
        seen.append((messages[-1]["content"], n))
        return f"reply {n}", "stop"

    engine = fakes.FakeEngine(replies)
    ids = engine.enqueue_chat([chat("a"), chat("b")], "params", chat_template_kwargs={"enable_thinking": False},
                              use_tqdm=False)
    assert [request_id.partition("-") for request_id in ids] == [("0", "-", "1a2b3c4d"), ("1", "-", "1a2b3c4d")]
    outputs = drain(engine)
    assert [output.request_id for output in outputs] == ["1", "0"]  # last queued finishes first
    engine.enqueue_chat([chat("a")], "params")
    outputs += drain(engine)
    assert seen == [("b", 1), ("a", 1), ("a", 2)]
    assert [m[-1]["content"] for m in engine.asked] == ["b", "a", "a"]
    assert engine.submitted[0] == {"n": 2, "sampling": "params", "chat_template_kwargs": {"enable_thinking": False}}
    output = outputs[0]
    assert output.finished and output.outputs[0].text == "reply 1" and output.outputs[0].finish_reason == "stop"
    assert len(output.outputs[0].token_ids) == 2 and output.num_cached_tokens == 0
    assert output.prompt_token_ids == engine.get_tokenizer().apply_chat_template(chat("b"))["input_ids"]
    assert engine.llm_engine.step() == [] and not engine.llm_engine.has_unfinished_requests()


def test_engine_rejects_a_batch_with_a_long_prompt():
    engine = fakes.FakeEngine(lambda messages, n: ("x", "stop"), max_model_len=10)
    with pytest.raises(ValueError, match="longer than the maximum model length of 10"):
        engine.enqueue_chat([chat("short"), chat("word " * 20)], None)
    assert not engine.has_unfinished_requests() and engine.submitted == []


def test_engine_exception_leaves_step():
    def replies(messages, n):
        raise RuntimeError("GPU lost")

    engine = fakes.FakeEngine(replies)
    engine.enqueue_chat([chat("a")], None)
    [started] = engine.llm_engine.step()
    assert not started.finished
    with pytest.raises(RuntimeError, match="GPU lost"):
        engine.llm_engine.step()


def test_engine_steps_return_unfinished_and_several_outputs():
    engine = fakes.FakeEngine(lambda messages, n: (messages[-1]["content"].upper(), "stop"))
    engine.enqueue_chat([chat(text) for text in "abc"], None)
    steps = []
    while engine.llm_engine.has_unfinished_requests():
        steps.append([(output.request_id, output.finished, output.outputs[0].text)
                      for output in engine.llm_engine.step()])
        if len(steps) == 1:
            engine.enqueue_chat([chat("d")], None)  # the runner asks again while the engine runs
    assert steps == [[("2", False, ""), ("1", False, "")],
                     [("2", True, "C"), ("1", True, "B"), ("3", False, ""), ("0", False, "")],
                     [("3", True, "D"), ("0", True, "A")]]
    one = fakes.FakeEngine(lambda messages, n: ("x", "stop"), max_num_seqs=1)
    one.enqueue_chat([chat("a"), chat("b")], None)
    assert [[o.finished for o in one.step()] for _ in range(3)] == [[False], [True, False], [True]]
    assert not one.has_unfinished_requests() and one.step() == []


def test_engine_model_config_and_tokenizer():
    engine = fakes.FakeEngine(lambda messages, n: ("x", "stop"), max_model_len=99)
    assert engine.model_config.max_model_len == 99 and engine.model_config.hf_config._commit_hash is None
    engine.model_config.sampling_defaults["temperature"] = 0.6
    defaults = engine.model_config.get_diff_sampling_param()
    defaults["top_p"] = 1.0
    assert engine.model_config.get_diff_sampling_param() == {"temperature": 0.6}
    tokenizer = engine.get_tokenizer()
    assert len(tokenizer.encode("a b  c", add_special_tokens=False)) == 3
    assert len(tokenizer.encode("a b  c")) == 4
    empty = len(tokenizer.apply_chat_template([], tokenize=True, add_generation_prompt=True)["input_ids"])
    for messages in (chat("héllo wörld"), chat(""), [{"role": "user", "content": "x " * 50}]):
        tokens = len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)["input_ids"])
        assert tokens <= sum(len(m["content"].encode()) + 1 for m in messages) + empty  # the preflight bound


def test_tokenizer_returns_a_dict_as_transformers_5():
    # transformers 5 returns a BatchEncoding by default: len() counts its keys, so code must read input_ids
    tokenizer = fakes.FakeTokenizer()
    long = [{"role": "user", "content": "word " * 40}]
    encoding = tokenizer.apply_chat_template(long)
    assert sorted(encoding) == ["attention_mask", "input_ids"] and len(encoding) == 2
    assert len(encoding["input_ids"]) == 43 and encoding["attention_mask"] == [1] * 43
    engine = fakes.FakeEngine(lambda messages, n: ("x", "stop"), max_model_len=42)
    with pytest.raises(ValueError, match="length 43"):  # the engine counts tokens, not keys
        engine.enqueue_chat([long], None)


# --- FakeAPIClient -----------------------------------------------------------------------------------------------


def test_api_client_partial_kwargs_reach_the_call_only(caplog):
    received = []

    def replies(kwargs):
        received.append(kwargs)
        return testing.fake_completion("[[7]]", reasoning="because", cached_tokens=3, reasoning_tokens=2)

    client = testing.FakeAPIClient(replies)
    client.api_call = functools.partial(client.api_call, api_key="sk-secret", api_base="https://h/v1")
    request = {"model": "openai/m", "messages": chat("a"), "temperature": 1.0}
    with caplog.at_level(logging.DEBUG):
        [response] = client.make_requests([request], sanitize=False)
    assert received == [{**request, "api_key": "sk-secret", "api_base": "https://h/v1"}]
    assert "sk-secret" not in caplog.text and "openai/m" in caplog.text
    assert "sk-secret" not in json.dumps(client.requests) + json.dumps([h["request"] for h in client.history])
    assert client.calls == [{"n": 1, "max_workers": None, "sanitize": False, "timeout": None}]
    message = response.choices[0].message
    assert (message.content, message.reasoning_content, response.choices[0].finish_reason) == ("[[7]]", "because",
                                                                                               "stop")
    assert response.usage.prompt_tokens_details.cached_tokens == 3
    assert response.usage.completion_tokens_details.reasoning_tokens == 2
    assert response.model_dump()["choices"][0]["message"]["content"] == "[[7]]"
    [entry] = client.history
    assert set(entry) == {"request", "response", "content", "created_at"} and entry["content"] == "[[7]]"
    assert entry["response"] == response.model_dump() and json.dumps(entry)  # plain data, as the real client keeps
    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", entry["created_at"])
    client.history.clear()
    assert client.history == []


def test_api_client_failures_are_none(caplog):
    def replies(kwargs):
        if kwargs["messages"][-1]["content"] == "boom":
            raise ConnectionError("refused")
        return None if kwargs["messages"][-1]["content"] == "none" else testing.fake_completion("ok")

    client = testing.FakeAPIClient(replies)
    responses = client.make_requests([{"model": "m", "messages": chat(text)} for text in ("ok", "boom", "none")])
    assert [r is None for r in responses] == [False, True, True]
    assert "refused" in caplog.text
    assert [entry["response"] is None for entry in client.history] == [False, True, True]
    assert [entry["content"] for entry in client.history] == ["ok", None, None]


def test_fake_completion_without_reasoning():
    response = testing.fake_completion(None, finish_reason="length")
    assert not hasattr(response.choices[0].message, "reasoning_content")
    assert response.choices[0].message.content is None and response.choices[0].finish_reason == "length"
    assert response.usage.prompt_tokens_details is None and response.usage.completion_tokens_details is None
