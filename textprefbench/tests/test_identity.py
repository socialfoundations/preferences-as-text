"""Canonical JSON, the table digest tpb-table-v1, known manifests and the inputs of saved runs."""
import hashlib
import importlib.util
import json
import math
import os
import struct
import time
from pathlib import Path

import fakes
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from textprefbench import data, datasets, fileio, hub, identity
from textprefbench.errors import InputError
from textprefbench.text import prompts

FIXTURES = Path(__file__).parent / "fixtures" / "identity"
OPEN_WEIGHT_MANIFEST = "677b0c15bae8c976cc83db88ce29add6e69fe59fbd013998edd836d96e6bcd24"  # the open-weight runs'
PROMPT = {("amazon", "score"): "sha256:" + "a" * 64, ("goodreads", "score"): "sha256:" + "b" * 64,
          ("amazon", "profile"): "sha256:" + "c" * 64, ("goodreads", "profile"): "sha256:" + "d" * 64}


@pytest.fixture
def prompt_digests(monkeypatch):
    """Prompt digests stand in for text.prompts (they only need to be fixed strings here)."""
    monkeypatch.setattr(prompts, "PROMPTS_V1", {key: value for key, value in PROMPT.items() if key[1] == "score"},
                        raising=False)
    monkeypatch.setattr(prompts, "prompts_sha256", lambda source, task: PROMPT[source, task])


def legacy_run(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


# --- canonical JSON, inputs digest, differing ---------------------------------------------------------------


def test_canonical_json():
    assert identity.canonical_json({"b": [1, 2.5, None], "a": "é"}) == '{"a":"é","b":[1,2.5,null]}'.encode()
    assert identity.canonical_json({"a": 1, "b": 2}) == identity.canonical_json({"b": 2, "a": 1})
    with pytest.raises(ValueError):
        identity.canonical_json({"a": math.nan})


def test_inputs_digest_golden():
    inputs = {"candidates": "sha256:" + "1" * 64, "user_order": None, "profiles": "sha256:" + "2" * 64,
              "items": "linked:tpb-table-v1:" + "3" * 64, "prompt": "sha256:" + "4" * 64}
    # Pinned: changing the canonical form or the digest would make every saved run look different.
    expected = "617dfd8428dacdfb765f2f0b869c62e93f9ecc53f23bea3fac2094f83548aae3"
    assert identity.inputs_sha256(inputs) == expected
    assert identity.inputs_sha256(dict(reversed(inputs.items()))) == expected
    assert identity.inputs_sha256({"a": None, "b": "x"}) == hashlib.sha256(b'{"a":null,"b":"x"}').hexdigest()


def test_uses_user_order():
    """The user order is an input wherever it samples, orders, shards or maps users; not for a score run of all users
    nor a profile run of a dataset directory's profiler inputs in file order."""
    assert identity.uses_user_order("score", 5) and not identity.uses_user_order("score", None)
    assert identity.uses_user_order("profile", None) and identity.uses_user_order("profile", 5)
    assert identity.uses_user_order("profile", None, "profiler_inputs", linked=True)
    assert not identity.uses_user_order("profile", 5, "profiler_inputs")
    run = {"task": "profile", "max_users": None}
    assert identity.saved_uses_user_order(run, {"profiles": "sha256:p", "profiler_inputs": "sha256:x"})
    assert identity.saved_uses_user_order(run, {"profiles": None, "profiler_inputs": "linked:tpb-table-v1:x"})
    assert not identity.saved_uses_user_order(run, {"profiles": None, "profiler_inputs": "sha256:x"})
    assert not identity.saved_uses_user_order({}, {"profiles": "sha256:p"})


def test_differing():
    saved = {"candidates": "x", "user_order": None, "prompt": "p"}
    assert identity.differing(saved, {"candidates": "y", "prompt": "p"}) == ["candidates"]
    assert identity.differing(saved, {"candidates": "x", "user_order": "z"}) == ["prompt", "user_order"]
    assert identity.differing(saved, {"candidates": "y", "prompt": "q"}, identity.PAIR_INPUTS) == ["candidates"]
    assert identity.differing({}, {}) == []


# --- table digest -------------------------------------------------------------------------------------------


def sample_table() -> pa.Table:
    return pa.table({
        "user_id": pa.array(["u1", None, "", "ü😀", "u5", "u6", "u7"]),
        "count": pa.array([1, None, -3, 2 ** 40, 0, 7, 8], pa.int64()),
        "score": pa.array([0.5, None, math.nan, -0.0, 1e300, 2.0, 0.25], pa.float64()),
        "flag": pa.array([True, None, False, True, True, False, None]),
        "tags": pa.array([["a", "b"], None, [], ["c"], [None, "d"], ["e", "f", "g"], ["h"]], pa.list_(pa.string())),
    })


def written(table: pa.Table, path: Path, **options) -> Path:
    pq.write_table(table, path, **options)
    return path


def test_table_digest_invariance(tmp_path, monkeypatch):
    table = sample_table()
    reference = identity.table_digest(table)
    assert reference.startswith("tpb-table-v1:") and len(reference) == len("tpb-table-v1:") + 64
    variants = [
        pa.Table.from_batches(table.to_batches(max_chunksize=2)),  # chunking
        table.cast(pa.schema([("user_id", pa.large_string()), ("count", pa.int64()), ("score", pa.float64()),
                              ("flag", pa.bool_()), ("tags", pa.large_list(pa.field("item", pa.large_string())))])),
        table.set_column(0, "user_id", table.column("user_id").dictionary_encode()),
        table.replace_schema_metadata({b"pandas": b"{}"}),
    ]
    for variant in variants:
        assert identity.table_digest(variant) == reference
    for index, options in enumerate([{"compression": "zstd", "compression_level": 1, "row_group_size": 3},
                                     {"compression": "snappy", "row_group_size": 1},
                                     {"compression": "zstd", "compression_level": 9, "use_dictionary": False}]):
        assert identity.table_digest(written(table, tmp_path / f"t{index}.parquet", **options)) == reference
    # Integer and float width: the same values in narrower types.
    narrow = pa.table({"n": pa.array([1, -2, None], pa.int8()), "x": pa.array([0.5, None, 1.25], pa.float32())})
    wide = pa.table({"n": pa.array([1, -2, None], pa.int64()), "x": pa.array([0.5, None, 1.25], pa.float64())})
    assert identity.table_digest(narrow) == identity.table_digest(wide)
    # Every NaN bit pattern is one value.
    nan = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000001))[0]
    assert identity.table_digest(pa.table({"x": [math.nan]})) == identity.table_digest(pa.table({"x": [nan]}))
    # Blocks: regrouping row groups or batches into blocks gives the same digest at any block size.
    monkeypatch.setattr(identity, "BLOCK_ROWS", 3)
    small = identity.table_digest(table)
    assert small != reference  # the block size is part of the format
    assert identity.table_digest(written(table, tmp_path / "rg2.parquet", row_group_size=2)) == small
    assert identity.table_digest(pa.Table.from_batches(table.to_batches(max_chunksize=5))) == small


def test_table_digest_sensitivity():
    table = sample_table()
    reference = identity.table_digest(table)
    changed = [
        table.set_column(1, "count", pa.array([1, None, -3, 2 ** 40, 0, 7, 9], pa.int64())),  # one cell
        table.take([1, 0, 2, 3, 4, 5, 6]),  # two rows swapped
        table.set_column(0, "user_id", pa.array(["u1", "", "", "ü😀", "u5", "u6", "u7"])),  # null vs ""
        table.set_column(1, "count", pa.array([1, 0, -3, 2 ** 40, 0, 7, 8], pa.int64())),  # null vs 0
        table.rename_columns(["user", "count", "score", "flag", "tags"]),
        table.select(["count", "user_id", "score", "flag", "tags"]),
        table.set_column(4, "tags", pa.array([["a"], None, ["b"], ["c"], [None, "d"], ["e", "f", "g"], ["h"]])),
        table.set_column(4, "tags", pa.array([["ab"], None, [], ["c"], [None, "d"], ["e", "f", "g"], ["h"]])),
        table.set_column(1, "count", pa.array([1.0, None, -3, 2 ** 40, 0, 7, 8], pa.float64())),  # int vs float
        table.slice(0, 6),
    ]
    digests = {identity.table_digest(variant) for variant in changed}
    assert reference not in digests and len(digests) == len(changed)


def test_table_digest_golden():
    """The format is frozen: published reference digests depend on it."""
    table = pa.table({"item_id": ["a1", "a2"], "n": pa.array([3, None], pa.int32()), "tags": [["x"], []]})
    digest = hashlib.sha256(b"tpb-table-v1\0" + struct.pack("<QI", 2, 3))
    digest.update(struct.pack("<I", 7) + b"item_id" + struct.pack("<I", 6) + b"string")
    digest.update(b"\1\1" + struct.pack("<qq", 2, 2) + b"a1a2")
    digest.update(struct.pack("<I", 1) + b"n" + struct.pack("<I", 3) + b"int")
    digest.update(b"\1\0" + struct.pack("<qq", 3, 0))
    digest.update(struct.pack("<I", 4) + b"tags" + struct.pack("<I", 12) + b"list<string>")
    digest.update(b"\1\1" + struct.pack("<qq", 1, 0) + b"\1" + struct.pack("<q", 1) + b"x")
    assert identity.table_digest(table) == "tpb-table-v1:" + digest.hexdigest()


def test_table_digest_types_and_empty():
    for column in (pa.array([1], pa.uint64()), pa.array([0], pa.timestamp("s")), pa.array([{"a": 1}]),
                   pa.array([None], pa.null())):
        with pytest.raises(TypeError, match="unsupported column type"):
            identity.table_digest(pa.table({"c": column}))
    with pytest.raises(TypeError, match="unique"):
        identity.table_digest(pa.table([pa.array([1]), pa.array([2])], names=["a", "a"]))
    empty = pa.table({"a": pa.array([], pa.string())})
    assert identity.table_digest(empty) != identity.table_digest(pa.table({"a": pa.array([], pa.int64())}))
    lists = pa.list_(pa.string())
    assert identity.table_digest(pa.table({"t": pa.array([[], []], lists)})) != identity.table_digest(
        pa.table({"t": pa.array([[], None], lists)}))
    dictionaries = pa.chunked_array([pa.array(["x", "y"]).dictionary_encode(), pa.array(["z"]).dictionary_encode()])
    plain = pa.table({"c": ["x", "y", "z"]})
    assert identity.table_digest(pa.table({"c": dictionaries})) == identity.table_digest(plain)
    fixed = pa.table({"v": pa.array([[1, 2], None], pa.list_(pa.int8(), 2))})
    assert identity.table_digest(fixed) == identity.table_digest(pa.table({"v": pa.array([[1, 2], None])}))


def test_table_digest_file_is_memoised(tmp_path, monkeypatch):
    path = written(sample_table(), tmp_path / "t.parquet")
    os.utime(path, (time.time() - 60,) * 2)  # settled: its timestamp tells versions apart
    first = identity.table_digest(path)
    opened = []
    monkeypatch.setattr(pq, "ParquetFile", lambda *a, **k: opened.append(a))
    assert identity.table_digest(path) == first and not opened
    monkeypatch.undo()
    written(sample_table().slice(1), path)  # new content: new size or mtime
    assert identity.table_digest(path) != first


def test_table_digest_matches_written_pandas_table(tmp_path):
    """A table written by datasets.write_dataset (canonical types) has the digest of the DataFrame's values."""
    frame = pd.DataFrame({"item_id": ["a1", "a2"], "description": ["x", "y"]})
    datasets.write_dataset(tmp_path, "amazon_x", {("item_descriptions", "items"): frame})
    rel = datasets.table_path("amazon_x", "item_descriptions", "items")
    assert identity.table_digest(tmp_path / rel) == identity.table_digest(pa.Table.from_pandas(frame))


# --- known manifests ----------------------------------------------------------------------------------------


def test_known_manifests_resource():
    manifests = identity._resource("known_manifests.json")
    assert manifests["format"] == 1 and manifests["repo"] == hub.REPO_ID
    tested = [entry for entry in manifests["manifests"].values() if hub.TESTED_REVISION in entry["revisions"]]
    assert len(tested) == 1
    runs = identity.known_manifest(OPEN_WEIGHT_MANIFEST)
    assert runs is not None and runs["revision"] is None and runs["revisions"] == []  # never a commit
    commits = [commit for entry in manifests["manifests"].values() for commit in entry["revisions"]]
    assert len(commits) == len(set(commits))  # a commit holds one MANIFEST.json
    # Every known manifest names the run files of the tested revision; a difference would have to be listed here.
    expected_differences: dict[str, list[str]] = {}
    for sha256, entry in manifests["manifests"].items():
        assert len(sha256) == 64 and len(entry["files"]) == 6 * 7
        assert entry["revision"] == (entry["revisions"][0] if entry["revisions"] else None)
        assert identity.differing(entry["files"], tested[0]["files"]) == expected_differences.get(sha256, [])
    assert identity.known_manifest("0" * 64) is None
    identity.known_manifest(OPEN_WEIGHT_MANIFEST)["files"].clear()  # callers get copies
    assert identity.known_manifest(OPEN_WEIGHT_MANIFEST)["files"]


def test_link_reference_needs_matching_manifest_in():
    assert identity.link_reference(None) is None
    assert identity.link_reference("0" * 64) is None


# --- inputs of saved runs -----------------------------------------------------------------------------------


def test_new_runjson_inputs_are_used_as_saved(fake_benchmark):
    bench = data.Benchmark(fake_benchmark)
    inputs = {"candidates": "sha256:x", "user_order": None, "profiles": "sha256:y", "items": "sha256:z",
              "prompt": "sha256:p"}
    resolved = identity.resolve_inputs({"inputs": inputs, "dataset": "amazon_x", "split": "test"}, bench)
    assert resolved == inputs and resolved is not inputs


def test_current_manifest_shortcut(fake_benchmark, prompt_digests):
    bench = data.Benchmark(fake_benchmark)
    files = bench.manifest["files"]
    for max_users in (None, 5):
        run = {"dataset": "goodreads_x", "split": "train", "max_users": max_users, "items": "public descriptions",
               "benchmark_manifest_sha256": bench.manifest_sha256()}
        resolved = identity.resolve_inputs(run, bench)
        assert resolved == bench.inputs("goodreads_x", "train", max_users=max_users)
        assert resolved["candidates"] == "sha256:" + files["data/core/goodreads_x/candidates/train.parquet"]["sha256"]
        assert resolved["prompt"] == PROMPT["goodreads", "score"]
        # sampled from the download's profiles and user_order: the download's users, so the run resumes
        assert resolved["public_users"] == bench.input_digest("goodreads_x", "public_users", "train")
        assert resolved["public_users"] != identity.USERS_UNKNOWN


def test_results_only_commit_keeps_identity(fake_benchmark_copy, prompt_digests):
    before = data.Benchmark(fake_benchmark_copy)
    inputs = {split: before.inputs("amazon_x", split, max_users=3) for split in datasets.SPLITS}
    extra = fake_benchmark_copy / "predictions/amazon_x/new_model.parquet"
    extra.write_bytes((fake_benchmark_copy / "predictions/amazon_x/luna.parquet").read_bytes())
    datasets.register_files(fake_benchmark_copy, ["predictions/amazon_x/new_model.parquet"])
    after = data.Benchmark(fake_benchmark_copy)
    assert after.manifest_sha256() != before.manifest_sha256()
    assert {split: after.inputs("amazon_x", split, max_users=3) for split in datasets.SPLITS} == inputs


@pytest.mark.parametrize("name", ["legacy-run-scoring-2.json", "legacy-run-no-scoring.json"])
def test_legacy_runjson_fixtures(fake_benchmark, prompt_digests, name):
    """Open-weight runs of the leaderboard (prefs-bench 0.1 and 0.3; ids and paths replaced) resolve through the known
    manifest of the copy they ran with."""
    run = legacy_run(name)
    assert run["benchmark_manifest_sha256"] == OPEN_WEIGHT_MANIFEST and "inputs" not in run
    files = identity.known_manifest(OPEN_WEIGHT_MANIFEST)["files"]
    dataset, split = run["dataset"], run["split"]
    resolved = identity.resolve_inputs(run, data.Benchmark(fake_benchmark))
    assert resolved == {
        "candidates": "sha256:" + files[datasets.table_path(dataset, "candidates", split)],
        "user_order": None,  # these runs scored every user
        "public_users": identity.USERS_UNKNOWN,  # sampled from profile rows and a user_order the fake lacks
        "profiles": "sha256:" + files[datasets.table_path(dataset, "profiles", split)],
        "items": "sha256:" + files[datasets.table_path(dataset, "item_descriptions", "items")],
        "prompt": PROMPT["amazon", "score"]}
    with_users = identity.resolve_inputs(run | {"max_users": 10}, data.Benchmark(fake_benchmark))
    assert with_users["user_order"] == "sha256:" + files[datasets.user_order_path(dataset, split)]


def test_unknown_manifest_message(fake_benchmark, prompt_digests):
    run = legacy_run("legacy-run-scoring-2.json") | {"benchmark_manifest_sha256": "f" * 64}
    with pytest.raises(InputError, match=r"names benchmark manifest ffffffffffff, unknown to textprefbench .*: "
                                         r"upgrade the package, or pass --data with the copy it was run with"):
        identity.resolve_inputs(run, data.Benchmark(fake_benchmark))


def test_legacy_refusals(fake_benchmark, prompt_digests):
    bench = data.Benchmark(fake_benchmark)
    run = {"dataset": "amazon_x", "split": "test", "benchmark_manifest_sha256": bench.manifest_sha256()}
    for broken, message in [({"split": "valid"}, "dataset and split"),
                            ({"benchmark_manifest_sha256": None}, "no benchmark manifest"),
                            ({"items": "something else"}, "unknown items"),
                            ({"task": "profile"}, "task or profiles but no inputs")]:
        with pytest.raises(InputError, match=message):
            identity.resolve_inputs(run | broken, bench)
    with pytest.raises(InputError, match="has no data/core/amazon_x/candidates/test.parquet"):
        identity.resolve_inputs(run | {"benchmark_manifest_sha256": OPEN_WEIGHT_MANIFEST}, bench)


def test_legacy_linked_items_use_the_reference_digest(fake_benchmark_copy, prompt_digests, monkeypatch):
    bench = data.Benchmark(fake_benchmark_copy)
    run = {"dataset": "amazon_x", "split": "test", "items": "linked text and reviews",
           "benchmark_manifest_sha256": bench.manifest_sha256()}
    descriptions = identity.resolve_inputs(run | {"items": "public descriptions"}, bench)
    # no reference (the fake MANIFEST.json.in holds row counts only): the item text is unknown, the rest resolves
    resolved = identity.resolve_inputs(run, bench)
    assert resolved == descriptions | {"items": identity.LINKED_UNKNOWN}
    assert identity.LINKED_UNKNOWN not in bench.inputs("amazon_x", "test").values()
    digest = "tpb-table-v1:" + "9" * 64
    monkeypatch.setattr(data.Benchmark, "link_reference", lambda self, *a: {"rows": 1, "digest": digest,
                                                                            "sha256": None})
    assert identity.resolve_inputs(run, bench)["items"] == "linked:" + digest


def test_legacy_linked_items_by_file_sha256(fake_benchmark_copy, prompt_digests, monkeypatch):
    """With only the file SHA-256 as reference (the case of every Hub revision so far), the item text is known
    through a link output that matches it, and unknown otherwise; resolution never fails on it."""
    linked = fakes.linked_dir(fake_benchmark_copy)
    rel = datasets.table_path("amazon_x", "item_text", "items")
    sha256 = fileio.sha256_file(linked / rel)
    monkeypatch.setattr(data.Benchmark, "link_reference", lambda self, *a: {"rows": 1, "digest": None,
                                                                            "sha256": sha256})
    run = legacy_run("legacy-run-linked.json") | {"dataset": "amazon_x", "split": "test"}
    run["benchmark_manifest_sha256"] = data.Benchmark(fake_benchmark_copy).manifest_sha256()
    assert identity.resolve_inputs(run, data.Benchmark(fake_benchmark_copy))["items"] == identity.LINKED_UNKNOWN
    with_link = data.Benchmark(fake_benchmark_copy, linked=linked)
    resolved = identity.resolve_inputs(run, with_link)
    assert resolved["items"] == "linked:" + identity.table_digest(linked / rel)
    assert resolved == with_link.inputs("amazon_x", "test", max_users=run["max_users"], linked_items=True)
    pq.write_table(pq.read_table(linked / rel).slice(1), linked / rel)  # a link output that differs
    assert identity.resolve_inputs(run, data.Benchmark(fake_benchmark_copy, linked=linked))["items"] == (
        identity.LINKED_UNKNOWN)


def test_legacy_linked_fixture_resolves_pair_inputs(fake_benchmark, prompt_digests):
    """A linked open-weight run of the leaderboard (prefs-bench 0.3, a 10-user sample) resolves its pair inputs
    through the known manifest, though no reference digest of its item text exists."""
    run = legacy_run("legacy-run-linked.json")
    assert run["items"] == "linked text and reviews" and run["benchmark_manifest_sha256"] == OPEN_WEIGHT_MANIFEST
    files = identity.known_manifest(OPEN_WEIGHT_MANIFEST)["files"]
    dataset, split = run["dataset"], run["split"]
    resolved = identity.resolve_inputs(run, data.Benchmark(fake_benchmark))
    assert {name: resolved[name] for name in identity.PAIR_INPUTS} == {
        "candidates": "sha256:" + files[datasets.table_path(dataset, "candidates", split)],
        "user_order": "sha256:" + files[datasets.user_order_path(dataset, split)],
        "public_users": identity.USERS_UNKNOWN}
    assert resolved["items"] == identity.LINKED_UNKNOWN and resolved["prompt"] == PROMPT["goodreads", "score"]


def test_open_weight_files_equal_tested_revision_without_download():
    """The open-weight runs' copy and the tested revision share all run files, so they evaluate on today's download."""
    tested = next(entry for entry in identity._resource("known_manifests.json")["manifests"].values()
                  if hub.TESTED_REVISION in entry["revisions"])
    assert identity.known_manifest(OPEN_WEIGHT_MANIFEST)["files"] == tested["files"]
    assert all(rel.startswith(("data/core/", "linking/keys/")) for rel in tested["files"])


def _known_manifests_tool():
    path = Path(__file__).parents[1] / "tools" / "known_manifests.py"
    spec = importlib.util.spec_from_file_location("_tpb_tools_known_manifests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_known_manifests_tool_keeps_every_commit(monkeypatch):
    """A commit that leaves MANIFEST.json unchanged (results rows only) may be the tested revision."""
    tool = _known_manifests_tool()
    files = {datasets.table_path("amazon_x", "candidates", "test"): {"sha256": "1" * 64},
             "predictions/amazon_x/luna.parquet": {"sha256": "2" * 64}}
    first, second = (json.dumps({"files": files | {"README.md": {"sha256": str(n) * 64}}}).encode() for n in (3, 4))
    old, tested = "a" * 40, "b" * 40
    monkeypatch.setattr(hub, "TESTED_REVISION", tested)
    commits = [("0" * 40, "2026-01-01", None), (old, "2026-01-02", first), ("c" * 40, "2026-01-03", second),
               (tested, "2026-01-04", first)]
    built = tool.build(commits, {"f" * 64: {"revision": None, "date": None, "revisions": [], "files": {}},
                                 hashlib.sha256(first).hexdigest(): {"revision": None}})
    entry = built["manifests"][hashlib.sha256(first).hexdigest()]
    assert entry == {"revision": old, "date": "2026-01-02", "revisions": [old, tested],
                     "files": {datasets.table_path("amazon_x", "candidates", "test"): "1" * 64}}
    assert built["manifests"][hashlib.sha256(second).hexdigest()]["revisions"] == ["c" * 40]
    assert built["manifests"]["f" * 64]["revision"] is None and len(built["manifests"]) == 3
    with pytest.raises(SystemExit, match="is not a commit of"):
        tool.build(commits[:3] + [("d" * 40, "2026-01-05", second)], {})
