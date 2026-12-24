"""Run inputs on the real download: legacy leaderboard runs resolve to today's inputs; known manifests hold it."""
import collections
import glob
import json
import os
from pathlib import Path

import pytest

from textprefbench import data, datasets, identity
from textprefbench.text import prompts

pytestmark = pytest.mark.benchmark
FIXTURES = Path(__file__).parents[1] / "fixtures" / "identity"


@pytest.fixture
def prompt_digest(monkeypatch):
    """The legacy prompt digest and today's are the same constant here (text.prompts pins the real ones)."""
    monkeypatch.setattr(prompts, "PROMPTS_V1", {(source, "score"): f"sha256:{source}" for source in datasets.SOURCES},
                        raising=False)
    monkeypatch.setattr(prompts, "prompts_sha256", lambda source, task: f"sha256:{source}")


@pytest.mark.parametrize("name", ["legacy-run-scoring-2.json", "legacy-run-no-scoring.json"])
def test_legacy_runs_resolve_to_current_inputs(benchmark_root, prompt_digest, name):
    run = json.loads((FIXTURES / name).read_text())
    bench = data.Benchmark(benchmark_root)
    assert run["benchmark_manifest_sha256"] != bench.manifest_sha256()  # resolved through the known manifest
    for max_users in (None, 100):
        run["max_users"] = max_users
        assert identity.resolve_inputs(run, bench) == bench.inputs(run["dataset"], run["split"], max_users=max_users)


def test_legacy_linked_run_resolves_pair_inputs(benchmark_root, prompt_digest):
    """A leaderboard run on linked item text: its pairs and labels are today's (evaluate needs nothing else); its
    items are the reference digest if the package has one, else unknown (no resume)."""
    run = json.loads((FIXTURES / "legacy-run-linked.json").read_text())
    bench = data.Benchmark(benchmark_root)
    for max_users in (None, 10):
        run["max_users"] = max_users
        resolved = identity.resolve_inputs(run, bench)
        current = bench.inputs(run["dataset"], run["split"], max_users=max_users)
        assert identity.differing(resolved, current, identity.PAIR_INPUTS) == []
        assert resolved["profiles"] == current["profiles"] and resolved["prompt"] == current["prompt"]
        assert resolved["items"].startswith("linked:")


def test_run_store_resolves(benchmark_root, prompt_digest):
    """Every shard run.json of a run store (TEXTPREFBENCH_RUNS, e.g. the leaderboard's open-weight runs, with
    descriptions and linked runs) resolves, with the pair inputs of today's download."""
    store = os.environ.get("TEXTPREFBENCH_RUNS")
    if not store:
        pytest.skip("set TEXTPREFBENCH_RUNS to a folder of runs (*/<dataset>/<split>/part-*/run.json, any depth)")
    bench = data.Benchmark(benchmark_root)
    found = collections.Counter()
    for path in sorted(glob.glob(os.path.join(store, "**", "part-*-of-*", "run.json"), recursive=True)):
        run = json.loads(Path(path).read_text())
        resolved = identity.resolve_inputs(run, bench)
        current = bench.inputs(run["dataset"], run["split"], max_users=run.get("max_users"))
        assert identity.differing(resolved, current, identity.PAIR_INPUTS) == [], path
        found[run.get("items", "public descriptions")] += 1
    assert found, f"no run.json under {store}"


def test_known_manifests_hold_the_download(benchmark_root):
    bench = data.Benchmark(benchmark_root)
    known = identity.known_manifest(bench.manifest_sha256())
    if known is None:
        pytest.skip("the download is not a known revision (a newer Hub commit): refresh known_manifests.json")
    assert known["files"] == {rel: entry["sha256"] for rel, entry in bench.manifest["files"].items()
                              if rel in known["files"]}
    assert len(known["files"]) == 6 * 7
    if bench.revision is not None:
        assert bench.revision in known["revisions"]
