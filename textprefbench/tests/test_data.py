"""Benchmark: checked reads, sampling, shards, linked tables and run inputs, on synthetic downloads."""
import json
import os
import re
import shutil
import time

import fakes
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from textprefbench import data, datasets, fileio, hub, identity
from textprefbench.errors import InputError, IntegrityError
from textprefbench.link.tables import MANIFEST_IN
from textprefbench.text import prompts

PROMPT = {("amazon", "score"): "sha256:as", ("goodreads", "score"): "sha256:gs",
          ("amazon", "profile"): "sha256:ap", ("goodreads", "profile"): "sha256:gp"}
LINKED_TABLES = (("users", "test"), ("users", "train"), ("profile_interactions", "test"),
                 ("profile_interactions", "train"), ("profiler_inputs", "test"), ("profiler_inputs", "train"),
                 ("item_text", "items"), ("interactions", "pool"))


@pytest.fixture
def prompt_digests(monkeypatch):
    monkeypatch.setattr(prompts, "prompts_sha256", lambda source, task: PROMPT[source, task])


@pytest.fixture
def bench(fake_benchmark):
    return data.Benchmark(fake_benchmark)


def referenced(root, *, sha256=False):
    """Give the fake download's MANIFEST.json.in a reference for every table of its link output: the table digest
    (or, with `sha256`, the file SHA-256 only), as the package reference does for the real download."""
    if not sha256:
        return data.Benchmark(root, linked=fakes.reference_link_output(root))
    linked = fakes.linked_dir(root)
    path = root / MANIFEST_IN
    manifest_in = json.loads(path.read_text())
    for dataset in ("amazon_x", "goodreads_x"):
        for table, split in LINKED_TABLES:
            rel = datasets.table_path(dataset, table, split)
            entry = manifest_in["files"][rel]
            entry.pop("digest", None)
            entry["sha256"] = fileio.sha256_file(linked / rel)
    fileio.write_json_atomic(path, manifest_in)
    fakes.register_files(root, [MANIFEST_IN])
    return data.Benchmark(root, linked=linked)


def rewrite(root, rel, frame):
    """Replace a table file with other content and record it in MANIFEST.json (a consistent but different copy)."""
    path = root / rel
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)
    fakes.register_files(root, [rel])


def hand_dir(tmp_path, order, *, labels=None, users=None):
    """A one-dataset directory with five users u0..u4 and two candidates each."""
    users = users or [f"u{k}" for k in range(5)]
    candidates = pd.DataFrame({"user_id": np.repeat(users, 2), "item_id": ["a1", "a2"] * len(users),
                               "label": labels if labels is not None else [1, 0] * len(users)})
    profiles = pd.DataFrame({"user_id": users, "profile_text": "p", "tags": [["t"]] * len(users),
                             "writer_model": "m"})
    tables = {("candidates", "test"): candidates, ("profiles", "test"): profiles}
    return datasets.write_dataset(tmp_path / "hand", "amazon_hand", tables, user_order={"test": np.array(order)})


# --- opening, files, tables ---------------------------------------------------------------------------------


def test_open_and_datasets(fake_benchmark, tmp_path):
    bench = data.Benchmark(fake_benchmark)
    assert bench.datasets == ("amazon_x", "goodreads_x") and bench.revision is None and bench.linked is None
    assert data.load(fake_benchmark).root == fake_benchmark.resolve()
    assert bench.manifest_sha256() == fileio.sha256_file(fake_benchmark / "MANIFEST.json")
    with pytest.raises(InputError, match="holds no MANIFEST.json"):
        data.Benchmark(tmp_path)
    (tmp_path / "MANIFEST.json").write_text("[1]")
    with pytest.raises(IntegrityError, match="is not a benchmark MANIFEST.json"):
        data.Benchmark(tmp_path)
    with pytest.raises(InputError, match="is not a folder"):
        data.Benchmark(fake_benchmark, linked=tmp_path / "none")
    with pytest.raises(InputError, match="did you mean amazon_x"):
        bench.items("amazon_xx")
    with pytest.raises(InputError, match="unknown split 'valid'"):
        bench.history("amazon_x", "valid")


def test_tables_and_types(bench):
    candidates = bench.candidates("amazon_x", "test")
    assert list(candidates.columns) == ["user_id", "item_id", "label"] and candidates.label.dtype == np.int8
    profiles = bench.profiles("amazon_x", "test")
    assert all(isinstance(tags, list) and all(isinstance(t, str) for t in tags) for tags in profiles.tags)
    tags = bench.item_tags("goodreads_x", "train")
    items = bench.items("goodreads_x")
    assert list(tags.index) == list(items.item_id) and isinstance(tags.iloc[0], list) and len(tags.iloc[0]) == 5
    assert set(bench.item_tags("goodreads_x", "test").index) == set(items.item_id)
    descriptions = bench.item_descriptions("amazon_x")
    assert descriptions.index.name == "item_id" and descriptions.name == "description"
    assert list(bench.cooccurrences("amazon_x").columns) == ["item_id", "other_item_id", "n_users"]
    assert list(bench.history("amazon_x", "train").columns) == ["user_id", "item_id"]
    with pytest.raises(InputError, match="unknown vocabulary"):
        bench.item_tags("amazon_x", "pool")


def test_tables_are_fresh_copies(bench):
    first = bench.profiles("amazon_x", "test")
    first.loc[0, "profile_text"] = "changed"
    first.tags.iloc[0].append("extra")
    second = bench.profiles("amazon_x", "test")
    assert second.loc[0, "profile_text"] != "changed" and "extra" not in second.tags.iloc[0]


def test_table_lru_is_bounded(bench):
    for split in datasets.SPLITS:
        for table in ("candidates", "profiles", "history"):
            for dataset in bench.datasets:
                bench.table(dataset, table, split)
    assert len(bench._tables) == data.CACHED_TABLES


def test_files_are_checked(fake_benchmark_copy):
    bench = data.Benchmark(fake_benchmark_copy)
    rel = datasets.table_path("amazon_x", "history", "test")
    path = fake_benchmark_copy / rel
    content = path.read_bytes()
    path.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))  # same size, other bytes
    with pytest.raises(IntegrityError, match=f"{rel} differs from MANIFEST.json: copy it again from where "):
        bench.history("amazon_x", "test")
    path.unlink()
    with pytest.raises(InputError, match=r"is missing from .*--include core"):
        bench.file(rel)
    (fake_benchmark_copy / "weights/amazon_x/als-1.npz").unlink()
    with pytest.raises(InputError, match="--include baselines"):
        bench.file("weights/amazon_x/als-1.npz")
    with pytest.raises(InputError, match="is not listed in"):
        bench.file("weights/amazon_x/als-2.npz")
    with pytest.raises(InputError, match="not a path inside"):
        bench.file("../MANIFEST.json")


def test_missing_table_names_the_step(tmp_path):
    root = hand_dir(tmp_path, [0, 1, 2, 3, 4])
    bench = data.Benchmark(root)
    with pytest.raises(InputError, match="no item_tags table for amazon_hand .*scripts/generate_item_tags.py"):
        bench.item_tags("amazon_hand", "test")
    with pytest.raises(InputError, match="no history table .*scripts/build_dataset.py"):
        bench.history("amazon_hand", "test")
    with pytest.raises(InputError, match="no column nothing"):
        bench.table("amazon_hand", "candidates", "test", columns=["nothing"])


def test_manifest_columns_are_checked(fake_benchmark_copy):
    manifest = json.loads((fake_benchmark_copy / "MANIFEST.json").read_text())
    rel = datasets.table_path("amazon_x", "items", "items")
    manifest["files"][rel]["columns"]["rating_count"] = "int64"
    fileio.write_json_atomic(fake_benchmark_copy / "MANIFEST.json", manifest)
    with pytest.raises(InputError, match="needs the columns rating_count int32"):
        data.Benchmark(fake_benchmark_copy).items("amazon_x")
    manifest["files"][rel]["columns"] = {"item_id": "string", "rating_count": "int32", "extra": "string"}
    fileio.write_json_atomic(fake_benchmark_copy / "MANIFEST.json", manifest)
    with pytest.raises(IntegrityError, match="MANIFEST.json lists extra, item_id, rating_count"):
        data.Benchmark(fake_benchmark_copy).items("amazon_x")


# --- candidates checks ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("change, message", [
    (lambda c: c.assign(label=np.where(np.arange(len(c)) == 0, 2, c.label)), "labels other than 0 and 1"),
    (lambda c: pd.concat([c, c.iloc[:1]], ignore_index=True), "lists a pair twice"),
    (lambda c: c.assign(label=np.where(c.user_id == c.user_id[0], 0, c.label)), "1 users lack a positive"),
    (lambda c: c.assign(item_id=c.item_id.where(np.arange(len(c)) != 1, None)), "missing values"),
    (lambda c: c[c.user_id != c.user_id[0]], "name different users"),
])
def test_candidates_are_validated(fake_benchmark_copy, change, message):
    bench = data.Benchmark(fake_benchmark_copy)
    rel = datasets.table_path("goodreads_x", "candidates", "test")
    rewrite(fake_benchmark_copy, rel, change(bench.candidates("goodreads_x", "test")))
    with pytest.raises(IntegrityError, match=message):
        data.Benchmark(fake_benchmark_copy).candidates("goodreads_x", "test")
    if message == "name different users":  # a reader that never uses the profiles may skip only this check
        assert len(data.Benchmark(fake_benchmark_copy).candidates("goodreads_x", "test", check_profiles=False))
    else:
        with pytest.raises(IntegrityError, match=message):
            data.Benchmark(fake_benchmark_copy).candidates("goodreads_x", "test", check_profiles=False)


def test_unique_keys_are_validated(fake_benchmark_copy):
    bench = data.Benchmark(fake_benchmark_copy)
    rel = datasets.table_path("amazon_x", "profiles", "train")
    profiles = bench.profiles("amazon_x", "train")
    for user_ids, message in ((profiles.user_id[0], "repeats 1 user_id value"),
                              (profiles.user_id.where(profiles.index != 1), "misses 1 user_id value")):
        rewrite(fake_benchmark_copy, rel, profiles.assign(user_id=user_ids))
        bench = data.Benchmark(fake_benchmark_copy)
        for read in (lambda: bench.profiles("amazon_x", "train"), lambda: bench.user_order("amazon_x", "train"),
                     lambda: bench.sample_users("amazon_x", "train", 3)):  # sampling and link outputs use user_order
            with pytest.raises(IntegrityError, match=f"{message}: download"):
                read()
    rel = datasets.table_path("amazon_x", "items", "items")
    items = bench.items("amazon_x")
    items.loc[:1, "item_id"] = None  # two missing keys: no value repeats, but no key is usable either
    rewrite(fake_benchmark_copy, rel, items)
    with pytest.raises(IntegrityError, match="misses 2 item_id values: download") as error:
        data.Benchmark(fake_benchmark_copy).items("amazon_x")
    assert not any(item in str(error.value) for item in items.item_id.dropna())


# --- sampling and shards --------------------------------------------------------------------------------------


def test_sampling_hand_computed(tmp_path):
    root = hand_dir(tmp_path, [3, 0, 4, 1, 2])
    bench = data.Benchmark(root)
    assert list(bench.user_order("amazon_hand", "test")) == ["u3", "u0", "u4", "u1", "u2"]
    # RandomState(0).permutation(5) is [2, 0, 1, 3, 4] (frozen by NumPy's stream policy).
    assert list(np.random.RandomState(0).permutation(5)) == [2, 0, 1, 3, 4]
    assert list(bench.sample_users("amazon_hand", "test", 3)) == ["u4", "u3", "u0"]
    assert list(bench.sample_users("amazon_hand", "test", None)) == ["u3", "u0", "u4", "u1", "u2"]
    assert list(bench.sample_users("amazon_hand", "test", 9)) == ["u4", "u3", "u0", "u1", "u2"]
    sample = bench.candidates("amazon_hand", "test", max_users=2)
    assert list(sample.user_id) == ["u3", "u3", "u4", "u4"]  # file order, not sampling order (u4, u3)
    assert sample.index.tolist() == [0, 1, 2, 3]
    assert bench.sample_users("amazon_hand", "test", 2).dtype == object


def test_sampling_matches_the_fake_and_uses_user_order(bench, fake_benchmark):
    for dataset in bench.datasets:
        for split in datasets.SPLITS:
            profiles = pd.read_parquet(fake_benchmark / datasets.table_path(dataset, "profiles", split))
            order = np.load(fake_benchmark / datasets.user_order_path(dataset, split))
            assert not np.array_equal(order, np.arange(len(order)))  # the fixture's order is not the identity
            users = profiles.user_id.to_numpy(dtype=object)[order]
            for n in (1, 5, None):
                expected = users if n is None else np.random.RandomState(0).permutation(users)[:n]
                assert list(bench.sample_users(dataset, split, n)) == list(expected)
            assert list(bench.sample_users(dataset, split, 4, seed=7)) == list(
                np.random.RandomState(7).permutation(users)[:4])


def test_sample_is_a_prefix(bench):
    full = bench.sample_users("goodreads_x", "test", 12)
    for n in range(1, 12):
        assert list(bench.sample_users("goodreads_x", "test", n)) == list(full[:n])


def test_sampling_arguments(bench, prompt_digests):
    for bad in (0, -1, 1.5, True, "3"):
        for task in ("score", "profile"):  # no identity is ever recorded for a sample that cannot be drawn
            with pytest.raises(InputError, match="max_users must be a positive integer"):
                bench.inputs("amazon_x", "test", task=task, max_users=bad)
        with pytest.raises(InputError, match="max_users must be a positive integer"):
            bench.sample_users("amazon_x", "test", bad)
        with pytest.raises(InputError, match="max_users must be a positive integer"):
            bench.candidates("amazon_x", "test", max_users=bad)
    assert bench.inputs("amazon_x", "test", max_users=np.int64(3)) == bench.inputs("amazon_x", "test", max_users=3)
    for bad in (None, -1, 2 ** 32, 1.0):
        with pytest.raises(InputError, match="seed must be an integer"):
            bench.sample_users("amazon_x", "test", 2, seed=bad)


def test_user_order_must_be_permutation(fake_benchmark_copy):
    rel = datasets.user_order_path("amazon_x", "test")
    for order in (np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], np.uint16), np.arange(11, dtype=np.uint16),
                  np.arange(12, dtype=np.uint16).reshape(3, 4), np.linspace(0, 11, 12)):
        np.save(fake_benchmark_copy / rel, order)
        fakes.register_files(fake_benchmark_copy, [rel])
        with pytest.raises(IntegrityError, match=f"{rel} is not a permutation of the 12 profile rows"):
            data.Benchmark(fake_benchmark_copy).sample_users("amazon_x", "test", 3)


def test_shards_factorize_order(tmp_path):
    root = hand_dir(tmp_path, [3, 0, 4, 1, 2])
    bench = data.Benchmark(root)
    pairs = bench.pairs("amazon_hand", "test", shards=2)
    assert list(pairs.columns) == ["user_id", "item_id", "shard"]
    assert list(pairs.shard) == [0, 0, 1, 1, 0, 0, 1, 1, 0, 0]  # n-th user in file order -> n % 2
    sampled = bench.pairs("amazon_hand", "test", max_users=3, shards=3)
    assert list(sampled.user_id) == ["u0", "u0", "u3", "u3", "u4", "u4"] and list(sampled.shard) == [0, 0, 1, 1, 2, 2]
    assert list(bench.pairs("amazon_hand", "test").shard) == [0] * 10


def test_too_many_shards(bench):
    message = r"amazon_x: 4 shards for 3 users; the shard count n can be at most the number of sampled users \(3\)"
    with pytest.raises(InputError, match=message):
        bench.pairs("amazon_x", "test", max_users=3, shards=4)
    for bad in (0, 1.0, True):
        with pytest.raises(InputError, match="shards must be a positive integer"):
            bench.pairs("amazon_x", "test", shards=bad)


# --- results files --------------------------------------------------------------------------------------------


def test_predictions_and_reference_results(bench):
    luna = bench.predictions("amazon_x", "luna")
    assert list(luna.columns) == ["user_id", "item_id", "score"]
    assert set(luna.user_id) == set(bench.sample_users("amazon_x", "test", 100))
    with pytest.raises(InputError, match="unknown prediction file 'gpt'"):
        bench.predictions("amazon_x", "gpt")
    with pytest.raises(InputError, match="reference_results.json is not listed"):
        bench.reference_results()


def test_reference_results(tmp_path):
    root = hand_dir(tmp_path, [0, 1, 2, 3, 4])
    for name, value in (("reference_results.json", {"random": {}}), ("matched_results.json", {"m": {}})):
        (root / name).write_text(json.dumps(value))
    fakes.register_files(root, ["reference_results.json", "matched_results.json"])
    bench = data.Benchmark(root)
    assert bench.reference_results() == {"random": {}} and bench.reference_results(matched=True) == {"m": {}}


# --- lazy fetch of a missing part -----------------------------------------------------------------------------


def test_missing_part_is_fetched_once(fake_benchmark, tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)  # a Benchmark made with it set never fetches
    commit = "1" * 40
    root = tmp_path / "hub" / hub.CACHE_FOLDER / "snapshots" / commit
    shutil.copytree(fake_benchmark, root, ignore=shutil.ignore_patterns("weights"))
    calls = []

    def fake_download(repo_id, filename, *, repo_type, revision, cache_dir, local_dir):
        assert local_dir is None
        calls.append((repo_id, filename, repo_type, revision, cache_dir))
        (root / filename).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(fake_benchmark / filename, root / filename)
        return str(root / filename)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    bench = data.Benchmark(root)
    assert bench.revision == commit
    path = bench.file("weights/amazon_x/als-40.npz")
    assert path == root / "weights/amazon_x/als-40.npz" and bench.file("weights/amazon_x/als-40.npz") == path
    assert calls == [(hub.REPO_ID, "weights/amazon_x/als-40.npz", "dataset", commit, tmp_path / "hub")]
    bench.offline = True
    with pytest.raises(InputError, match="is missing from"):
        bench.file("weights/amazon_x/als-1.npz")
    assert len(calls) == 1


# --- linked tables --------------------------------------------------------------------------------------------


def test_linked_reads(fake_benchmark_copy):
    bench = referenced(fake_benchmark_copy)
    for dataset in bench.datasets:
        text = bench.item_text(dataset)
        assert list(text.index) == list(bench.items(dataset).item_id) and text.name == "text_full"
        for split in datasets.SPLITS:
            inputs = bench.profiler_inputs(dataset, split)
            assert list(inputs.index) == list(bench.user_order(dataset, split))  # public ids, full-benchmark order
            interactions = bench.profile_interactions(dataset, split)
            assert list(interactions.columns) == ["user_id", "position", "item_id", "rating"]
            pairs = set(map(tuple, interactions[["user_id", "item_id"]].to_numpy()))
            assert pairs == set(map(tuple, bench.history(dataset, split).to_numpy()))
        assert list(bench.pool(dataset).columns) == ["user_id", "item_id", "rating"]


def test_linked_reads_by_file_sha256(fake_benchmark_copy):
    bench = referenced(fake_benchmark_copy, sha256=True)
    assert len(bench.item_text("goodreads_x")) == len(bench.items("goodreads_x"))
    rel = datasets.table_path("goodreads_x", "item_text", "items")
    path = bench.linked / rel
    table = pq.read_table(path)
    pq.write_table(table, path, compression="snappy")  # same content, other bytes: only the content check passes
    with pytest.raises(IntegrityError, match=f"{rel} under .* differs from the reference file SHA-256, .*: upgrade "
                                             "textprefbench, or, after `pip install -r .*/linking/requirements.txt`, "
                                             "rebuild it with `textprefbench link items goodreads_x --raw RAW "
                                             f"--out {re.escape(str(bench.linked))} --strict`$"):
        bench.item_text("goodreads_x")


def test_linked_check_is_memoised(fake_benchmark_copy, monkeypatch, prompt_digests):
    """inputs() checks the link output without reading the table, and a checked file is not hashed again."""
    bench = referenced(fake_benchmark_copy, sha256=True)
    hashed, read = [], []
    sha256_file, read_table = fileio.sha256_file, pq.read_table
    monkeypatch.setattr(fileio, "sha256_file", lambda path: hashed.append(path) or sha256_file(path))
    monkeypatch.setattr(pq, "read_table", lambda path, **kw: read.append(path) or read_table(path, **kw))
    rel = datasets.table_path("goodreads_x", "item_text", "items")
    os.utime(bench.linked / rel, (time.time() - 60,) * 2)  # settled: a file younger than fileio.SETTLED_S is not cached
    for _ in range(3):
        bench.inputs("goodreads_x", "test", linked_items=True)
    assert hashed.count(bench.linked / rel) == 1 and bench.linked / rel not in read
    assert len(bench.item_text("goodreads_x")) == len(bench.items("goodreads_x"))
    assert hashed.count(bench.linked / rel) == 1 and read.count(bench.linked / rel) == 1
    path = bench.linked / rel
    pq.write_table(pq.read_table(path), path, compression="snappy")  # a rewrite: checked again, and refused
    with pytest.raises(IntegrityError, match="differs from the reference file SHA-256"):
        bench.inputs("goodreads_x", "test", linked_items=True)


def test_linked_tables_are_content_checked(fake_benchmark_copy):
    bench = referenced(fake_benchmark_copy)
    rel = datasets.table_path("amazon_x", "item_text", "items")
    path = bench.linked / rel
    table = pq.read_table(path)
    pq.write_table(table, path, compression="snappy", row_group_size=7)  # other bytes, same content
    assert len(bench.item_text("amazon_x")) == table.num_rows
    pq.write_table(table.slice(1), path)
    with pytest.raises(IntegrityError, match="differs from the reference: rebuild it with `textprefbench link items "
                                             f"amazon_x --raw RAW --out {re.escape(str(bench.linked))}`"):
        bench.item_text("amazon_x")


def test_unreadable_linked_tables_are_integrity_errors(fake_benchmark_copy):
    """A truncated link output, or one with a column type the content digest does not support, names the rebuild."""
    bench = referenced(fake_benchmark_copy)
    rel = datasets.table_path("amazon_x", "item_text", "items")
    path = bench.linked / rel
    table = pq.read_table(path)
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    message = (f"{rel} under .* is not a readable table \\(ArrowInvalid: .*\\): rebuild it with `textprefbench link "
               f"items amazon_x --raw RAW --out {re.escape(str(bench.linked))}`")
    with pytest.raises(IntegrityError, match=message):
        bench.item_text("amazon_x")
    with pytest.raises(IntegrityError, match="is not a readable table"):
        bench.inputs("amazon_x", "test", linked_items=True)
    pq.write_table(table.append_column("count", pa.array(range(table.num_rows), pa.uint64())), path)
    with pytest.raises(IntegrityError, match="is not a readable table \\(TypeError: .*\\): rebuild it with") as raised:
        bench.item_text("amazon_x")
    assert "\n" not in str(raised.value)


def test_unknown_column_of_a_linked_table_is_an_input_error(fake_benchmark_copy):
    """A column name that the link output does not have is the caller's mistake, as for a dataset directory: no
    advice to rebuild a table that is fine."""
    bench = data.Benchmark(fake_benchmark_copy, linked=fakes.reference_link_output(fake_benchmark_copy))
    rel = datasets.table_path("amazon_x", "item_metadata", "items")
    with pytest.raises(InputError, match=f"^{rel} under .* has no column text_consise$"):
        bench.item_metadata("amazon_x", columns=["text_consise"])
    assert list(bench.item_metadata("amazon_x", columns=["text_concise"]).columns) == ["item_id", "text_concise"]


def test_linked_users_must_match(fake_benchmark_copy):
    bench = referenced(fake_benchmark_copy)
    rel = datasets.table_path("amazon_x", "profiler_inputs", "test")
    table = pq.read_table(bench.linked / rel)
    swapped = table.take([1, 0, *range(2, table.num_rows)])
    pq.write_table(swapped, bench.linked / rel)
    bench = data.Benchmark(fake_benchmark_copy, linked=fakes.reference_link_output(fake_benchmark_copy))
    match = "profiler_inputs of amazon_x \\(test\\) .* does not match its users"
    with pytest.raises(IntegrityError, match=match) as raised:
        bench.profiler_inputs("amazon_x", "test")
    assert_link_hint_parses(str(raised.value), "profiler-inputs", bench.linked)


def assert_link_hint_parses(message, task, out):
    """The `textprefbench link` command a message suggests is one the command line accepts."""
    import shlex

    from textprefbench import cli

    command = re.search(r"`(textprefbench link [^`]*)`", message).group(1).replace("RAW", "/raw")
    args = cli.build_parser("link").parse_args(shlex.split(command)[1:])
    assert (args.task, args.dataset, str(args.out)) == (task, "amazon_x", str(out))


def test_linked_errors(fake_benchmark_copy, fake_benchmark):
    plain = data.Benchmark(fake_benchmark)
    with pytest.raises(InputError, match="comes from a link output: run `textprefbench link items amazon_x --raw "
                                         "RAW --out DIR` and pass --linked DIR"):
        plain.item_text("amazon_x")
    with pytest.raises(InputError, match="link profiler-inputs"):
        plain.profiler_inputs("amazon_x", "test")
    with pytest.raises(InputError, match="link rebuild"):
        plain.pool("amazon_x")
    unreferenced = data.Benchmark(fake_benchmark, linked=fakes.linked_dir(fake_benchmark))
    with pytest.raises(InputError, match="no reference for data/review_text/amazon_x/item_text/items.parquet"):
        unreferenced.item_text("amazon_x")
    bench = referenced(fake_benchmark_copy)
    (bench.linked / datasets.table_path("amazon_x", "item_text", "items")).unlink()
    with pytest.raises(InputError, match="has no data/review_text/amazon_x/item_text/items.parquet"):
        bench.item_text("amazon_x")


def test_package_reference_is_preferred(fake_benchmark_copy, monkeypatch):
    bench = referenced(fake_benchmark_copy, sha256=True)
    sha = bench.manifest["files"][MANIFEST_IN]["sha256"]
    rel = datasets.table_path("amazon_x", "item_text", "items")
    reference = {"manifest_in_sha256": sha, "tables": {rel: {"rows": 80, "digest": "tpb-table-v1:" + "0" * 64}},
                 "derived": {}}
    monkeypatch.setattr(identity, "_resource", lambda name, real=identity._resource: reference
                        if name == "link_reference.json" else real(name))
    assert bench.link_reference("amazon_x", "item_text", "items") == {"rows": 80, "digest": reference["tables"][rel][
        "digest"], "sha256": None}
    with pytest.raises(IntegrityError, match="differs from the reference"):
        bench.item_text("amazon_x")
    assert bench.link_reference("goodreads_x", "item_text", "items")["digest"] is None  # from MANIFEST.json.in


def test_dataset_directory_tables(tmp_path):
    """A paper dataset directory holds its linked-type tables itself, with public ids."""
    root = hand_dir(tmp_path, [0, 1, 2, 3, 4])
    texts = pd.DataFrame({"item_id": ["a1", "a2"], "text_full": ["x", "y"]})
    inputs = pd.DataFrame({"user_id": [f"u{k}" for k in range(5)], "profiler_input": list("abcde")})
    datasets.write_dataset(root, "amazon_hand", {("item_text", "items"): texts, ("profiler_inputs", "test"): inputs})
    bench = data.Benchmark(root)
    assert bench.item_text("amazon_hand").to_dict() == {"a1": "x", "a2": "y"}
    assert bench.profiler_inputs("amazon_hand", "test").to_dict() == dict(zip(inputs.user_id, inputs.profiler_input))
    rel = datasets.table_path("amazon_hand", "item_text", "items")
    assert bench._linked("amazon_hand", "item_text", "items")[1] == "sha256:" + fileio.sha256_file(root / rel)


def test_tables_read_as_written_under_key_value_folders(tmp_path):
    """Folders named key=value (Hive partitions to pyarrow before 27) add no column to a table or a linked table."""
    root = fakes.make_dataset_dir(tmp_path / "k=5" / "model=small", datasets=["amazon_x"], linked=True)
    bench = data.Benchmark(root, linked=fakes.reference_link_output(root))
    assert list(bench.candidates("amazon_x", "test").columns) == ["user_id", "item_id", "label"]
    assert len(bench.item_text("amazon_x")) == len(bench.items("amazon_x"))
    assert datasets.read_parquet(root / datasets.table_path("amazon_x", "items", "items")).column_names == [
        "item_id", "rating_count"]


# --- inputs ---------------------------------------------------------------------------------------------------


class OwnProfiles:
    def digest(self, dataset, split):
        return "tpb-table-v1:" + "e" * 64

    def writer_model(self, dataset, split):
        return "org/writer"


def test_inputs(fake_benchmark_copy, prompt_digests):
    bench = referenced(fake_benchmark_copy)
    files = bench.manifest["files"]

    def sha(rel):
        return "sha256:" + files[rel]["sha256"]

    score = bench.inputs("amazon_x", "test")
    assert score == {"candidates": sha("data/core/amazon_x/candidates/test.parquet"), "user_order": None,
                     "public_users": identity.ids_digest(bench.user_order("amazon_x", "test")),
                     "profiles": sha("data/core/amazon_x/profiles/test.parquet"),
                     "items": sha("data/core/amazon_x/item_descriptions/items.parquet"), "prompt": "sha256:as"}
    assert list(score) == ["candidates", "user_order", "public_users", "profiles", "items", "prompt"]
    assert bench.inputs("amazon_x", "test", max_users=5)["user_order"] == sha(
        "linking/keys/amazon_x/user_order_test.npy")
    linked = bench.inputs("goodreads_x", "train", linked_items=True, own_profiles=OwnProfiles())
    assert linked["items"] == "linked:" + identity.table_digest(
        bench.linked / "data/review_text/goodreads_x/item_text/items.parquet")
    assert linked["profiles"] == "own:tpb-table-v1:" + "e" * 64 and linked["profiles_writer"] == "org/writer"
    assert linked["prompt"] == "sha256:gs"
    profile = bench.inputs("goodreads_x", "test", task="profile", max_users=2)
    assert profile == {"user_order": sha("linking/keys/goodreads_x/user_order_test.npy"),
                       "profiles": sha("data/core/goodreads_x/profiles/test.parquet"),
                       "profiler_inputs": "linked:" + identity.table_digest(
                           bench.linked / "data/review_text/goodreads_x/profiler_inputs/test.parquet"),
                       "prompt": "sha256:gp"}
    with pytest.raises(InputError, match="unknown task"):
        bench.inputs("amazon_x", "test", task="rank")
    with pytest.raises(InputError, match="takes neither linked items nor own profiles"):
        bench.inputs("amazon_x", "test", task="profile", linked_items=True)


def test_inputs_check_the_files(fake_benchmark_copy, prompt_digests):
    rel = datasets.table_path("amazon_x", "candidates", "test")
    path = fake_benchmark_copy / rel
    content = path.read_bytes()
    path.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
    with pytest.raises(IntegrityError, match=f"{rel} differs from MANIFEST.json"):
        data.Benchmark(fake_benchmark_copy).inputs("amazon_x", "test")


def test_open_uses_locate(fake_benchmark, monkeypatch):
    monkeypatch.setenv("TEXTPREFBENCH_DATA", str(fake_benchmark))
    bench = data.Benchmark.open(offline=True)
    assert bench.root == fake_benchmark.resolve() and bench.offline
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert data.Benchmark(fake_benchmark).offline and not data.Benchmark.open(offline=False).offline


def test_list_columns_alone():
    frame = data._to_pandas(pa.table({"tags": [["a"], [], None], "n": [1, 2, 3]}), ["tags"], "t.parquet")
    assert list(frame.columns) == ["tags"] and frame.tags.tolist() == [["a"], [], None]


def test_item_metadata_and_input_digests(fake_benchmark_copy, tmp_path):
    bench = data.Benchmark(fake_benchmark_copy, linked=fakes.reference_link_output(fake_benchmark_copy))
    meta = bench.item_metadata("amazon_x", ["text_concise"])
    assert list(meta.columns) == ["item_id", "text_concise"] and len(meta) == len(bench.items("amazon_x"))
    assert set(bench.item_metadata("amazon_x").columns) >= {"title", "creators", "categories", "text_concise"}
    rel = datasets.table_path("amazon_x", "item_metadata", "items")
    assert bench.input_digest("amazon_x", "item_metadata", "items") == "linked:" + identity.table_digest(
        bench.linked / rel)
    assert bench.input_digest("amazon_x", "candidates", "test") == "sha256:" + bench.manifest["files"][
        datasets.table_path("amazon_x", "candidates", "test")]["sha256"]
    assert bench.input_digest("amazon_x", "user_order", "train") == "sha256:" + bench.manifest["files"][
        datasets.user_order_path("amazon_x", "train")]["sha256"]
    with pytest.raises(InputError, match="comes from a link output: run `textprefbench link items amazon_x"):
        data.Benchmark(fake_benchmark_copy).item_metadata("amazon_x")
    pq.write_table(pq.read_table(bench.linked / rel).slice(1), bench.linked / rel)
    with pytest.raises(IntegrityError, match="differs from the reference: rebuild it with `textprefbench link items"):
        bench.item_metadata("amazon_x")
    # A paper dataset directory holds item_metadata itself.
    root = tmp_path / "dir"
    datasets.write_dataset(root, "amazon_hand", {("item_metadata", "items"): pd.DataFrame(
        {"item_id": ["a1", "a2"], "text_concise": ["Title: x", "Title: y"]})})
    hand = data.Benchmark(root)
    assert hand.item_metadata("amazon_hand").text_concise.tolist() == ["Title: x", "Title: y"]
    assert hand.input_digest("amazon_hand", "item_metadata", "items").startswith("sha256:")
    with pytest.raises(InputError, match="scripts/build_dataset.py"):
        hand.item_text("amazon_hand")
