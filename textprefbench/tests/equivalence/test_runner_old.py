"""Evaluation of run folders against the vLLM runner prefs-bench 0.3.0 of the tag paper-reproduction (its
`results.evaluate`, run in a subprocess on the benchmark download): metrics with intervals, counts of pairs,
unscored pairs, requests, truncated requests and output tokens, and the exported predictions are equal.

Two kinds of run folder:
- a synthetic prefs-bench run (two datasets, two shards, sampled users; retried, truncated and never-scored pairs)
  written for the download's current MANIFEST.json, which prefs-bench requires;
- with TEXTPREFBENCH_RUNS (a folder of runs, e.g. the leaderboard's open-weight runs), every complete run under
  it: prefs-bench gets a copy whose run.json files name the current MANIFEST.json (their own one is a known earlier
  manifest with the same pair inputs, which `textprefbench` resolves); `textprefbench` reads the original.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
from pathlib import Path

import equivalence_cases as cases
import numpy as np
import pandas as pd
import pytest

from textprefbench import identity
from textprefbench.data import Benchmark
from textprefbench.llm import results

pytestmark = [pytest.mark.benchmark, pytest.mark.equivalence]
LEGACY_RUN = Path(__file__).parents[1] / "fixtures" / "identity" / "legacy-run-scoring-2.json"
DATASETS = ("amazon_movies_tv", "goodreads_history_biography")
COUNTS = ("n_pairs", "unscored_pairs", "requests", "truncated_requests", "mean_output_tokens")

OLD = r'''
import json, sys
from pathlib import Path
import pandas as pd
from prefs_bench.benchmark import Benchmark
from prefs_bench.results import evaluate
root, out, split, datasets, max_users, export = sys.argv[1:7]
found = evaluate(Benchmark(root), Path(out), split, json.loads(datasets), json.loads(max_users),
                 predictions=Path(export))
scores = {d: pd.read_parquet(Path(export) / f"{d}.parquet").to_dict(orient="list") for d in found}
print(json.dumps({"results": found, "scores": scores}))
'''


def old_evaluate(old_code: Path, root: Path, out: Path, split: str, datasets: list[str], max_users: int | None,
                 export: Path) -> dict:
    return cases.run_old(old_code, OLD, str(root), str(out), split, json.dumps(datasets), json.dumps(max_users),
                         str(export), cwd=export.parent, paths=("benchmark_runner",))


def new_evaluate(bench: Benchmark, out: Path, split: str, datasets: list[str], export: Path) -> dict:
    found = results.evaluate(bench, out, split, datasets, export=export)
    scores = {d: pd.read_parquet(export / f"{d}.parquet").to_dict(orient="list") for d in found}
    return json.loads(json.dumps({"results": found, "scores": scores}))


def same(new: dict, old: dict) -> None:
    """The prefs-bench values (n_users, auc, ndcg@10, mrr and the counts) and scores equal the new ones."""
    assert list(new["results"]) == list(old["results"])
    for dataset, row in old["results"].items():
        assert {"n_users", "auc", "ndcg@10", "mrr", *COUNTS} <= set(row), (dataset, sorted(row))
        ours = new["results"][dataset]
        assert {key: ours[key] for key in row} == row, dataset
    assert new["scores"] == old["scores"]


def write_synthetic_run(bench: Benchmark, out: Path, *, max_users: int, shards: int, attempts: int) -> None:
    """A prefs-bench run of DATASETS (test split): per pair, one scored attempt (scores k/10, many ties), a
    truncated attempt then a score, or `attempts` replies without a score (scored 0.5)."""
    legacy = json.loads(LEGACY_RUN.read_text())
    rng = np.random.RandomState(0)
    for dataset in DATASETS:
        pairs = bench.pairs(dataset, "test", max_users=max_users, shards=shards)
        for shard in range(shards):
            folder = out / dataset / "test" / f"part-{shard}-of-{shards}"
            folder.mkdir(parents=True)
            run = {**legacy, "dataset": dataset, "split": "test", "max_users": max_users, "shard": f"{shard}/{shards}",
                   "attempts": attempts, "benchmark_manifest_sha256": bench.manifest_sha256()}
            (folder / "run.json").write_text(json.dumps(run, indent=1) + "\n")
            rows = []
            for user, item in pairs.loc[pairs["shard"] == shard, ["user_id", "item_id"]].itertuples(index=False):
                kind = rng.randint(10)
                replies = ([(None, "length")] * attempts if kind == 0 else
                           [(None, "length"), (rng.randint(11) / 10, "stop")] if kind == 1 else
                           [(rng.randint(11) / 10, "stop")])
                rows += [{"user_id": user, "item_id": item, "attempt": k + 1, "score": score, "answer": "",
                          "finish_reason": reason, "output_tokens": int(rng.randint(1, 900))}
                         for k, (score, reason) in enumerate(replies)]
            (folder / "answers.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture(scope="module")
def bench(benchmark_root: Path) -> Benchmark:
    return Benchmark(benchmark_root)


def test_synthetic_run(bench: Benchmark, benchmark_root: Path, old_code: Path, tmp_path: Path):
    out = tmp_path / "run"
    write_synthetic_run(bench, out, max_users=30, shards=2, attempts=3)
    old = old_evaluate(old_code, benchmark_root, out, "test", list(DATASETS), 30, tmp_path / "old")
    new = new_evaluate(bench, out, "test", list(DATASETS), tmp_path / "new")
    same(new, old)
    assert all(row["unscored_pairs"] > 0 and row["truncated_requests"] > 0 for row in new["results"].values())


def test_synthetic_run_with_an_incomplete_dataset(bench: Benchmark, benchmark_root: Path, old_code: Path,
                                                  tmp_path: Path):
    """A dataset with a pair still open is left out by both; the other is evaluated the same."""
    out = tmp_path / "run"
    write_synthetic_run(bench, out, max_users=10, shards=2, attempts=2)
    answers = out / DATASETS[1] / "test" / "part-1-of-2" / "answers.jsonl"
    answers.write_text("".join(answers.read_text().splitlines(keepends=True)[:-1]))
    old = old_evaluate(old_code, benchmark_root, out, "test", list(DATASETS), 10, tmp_path / "old")
    new = new_evaluate(bench, out, "test", list(DATASETS), tmp_path / "new")
    same(new, old)
    assert list(new["results"]) == [DATASETS[0]]


def run_folders(store: Path) -> list[Path]:
    """The run folders (<out>) under `store` that hold shards (<out>/<dataset>/<split>/part-i-of-n), sorted."""
    parts = glob.glob(os.path.join(store, "**", "part-*-of-*", "run.json"), recursive=True)
    return sorted({Path(part).parents[3] for part in parts})


def copy_for_prefs_bench(out: Path, copy: Path, manifest: str) -> None:
    """run.json (naming `manifest`) and answers.jsonl of every shard of `out`, in the same layout under `copy`."""
    for run_json in sorted(out.glob("*/*/part-*-of-*/run.json")):
        target = copy / run_json.parent.relative_to(out)
        target.mkdir(parents=True)
        run = json.loads(run_json.read_text())
        (target / "run.json").write_text(json.dumps({**run, "benchmark_manifest_sha256": manifest}, indent=1))
        if (run_json.parent / "answers.jsonl").exists():
            shutil.copyfile(run_json.parent / "answers.jsonl", target / "answers.jsonl")


def test_run_store(bench: Benchmark, benchmark_root: Path, old_code: Path, tmp_path: Path):
    store = os.environ.get("TEXTPREFBENCH_RUNS")
    if not store:
        pytest.skip("set TEXTPREFBENCH_RUNS to a folder of runs (*/<dataset>/<split>/part-*/run.json, any depth)")
    checked = 0
    for k, out in enumerate(run_folders(Path(store))):
        for split in sorted({p.parent.name for p in out.glob("*/*/part-*-of-*")}):
            runs = [json.loads(p.read_text()) for p in sorted(out.glob(f"*/{split}/part-*-of-*/run.json"))]
            if any(identity.differing(identity.resolve_inputs(run, bench),
                                      bench.inputs(run["dataset"], split, max_users=run.get("max_users")),
                                      identity.PAIR_INPUTS) for run in runs):
                continue  # another benchmark's pairs: both refuse it
            sizes = {run.get("max_users") for run in runs}
            assert len(sizes) == 1, f"{out}: one run, one --max-users"
            datasets = sorted({run["dataset"] for run in runs})
            copy = tmp_path / f"copy{k}"
            copy_for_prefs_bench(out, copy, bench.manifest_sha256())
            work = tmp_path / f"{k}-{split}"
            work.mkdir()
            old = old_evaluate(old_code, benchmark_root, copy, split, datasets, sizes.pop(), work / "old")
            new = new_evaluate(bench, out, split, datasets, work / "new")
            same(new, old)
            checked += len(new["results"])
            shutil.rmtree(copy)
    assert checked, f"no complete dataset under {store}"
