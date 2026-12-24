"""The LLM layer on the real download (ported from the vLLM runner prefs-bench): published rows reproduced through a
run folder, shards, and the prompts of the benchmark's own script."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from textprefbench import data, datasets
from textprefbench.errors import InputError
from textprefbench.llm import results, runner, settings, store, tasks

pytestmark = pytest.mark.benchmark
USERS = 100  # the first 100 sampled test users (the leaderboard's GPT-6 rows)
HF_SCRIPTS = ("baselines/text_llm.py", "baselines/common.py", "evaluate.py")
# Runs baselines/text_llm.py of the download (loaded by file path, in a subprocess so that nothing is written into
# the download) with a recorder in place of its request, and prints the digest of the (system, user) messages it
# would send, in order. Network-free: `chat` is replaced before any call.
HF_SCRIPT = """
import contextlib, hashlib, importlib.util, io, json, sys, tempfile
from pathlib import Path
root, cases = Path(sys.argv[1]), json.loads(sys.argv[2])
sys.dont_write_bytecode = True
sys.path.insert(0, str(root / "baselines"))
spec = importlib.util.spec_from_file_location("_tpb_hf_text_llm", root / "baselines" / "text_llm.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
out = {}
with tempfile.TemporaryDirectory() as folder:
    for dataset, n in cases:
        digest = hashlib.sha256()
        def chat(url, model, system, prompt, **_):
            digest.update(json.dumps([system, prompt]).encode() + b"\\n")
            return "[[5]]"
        module.chat = chat
        with contextlib.redirect_stdout(io.StringIO()):
            module.main([dataset, "--run", "--base-url", "http://localhost/v1", "--model", "m", "--max-users", str(n),
                         "--out", str(Path(folder) / f"{dataset}.csv")])
        out[dataset] = digest.hexdigest()
print(json.dumps(out))
"""


@pytest.fixture(scope="module")
def bench(benchmark_root):
    return data.Benchmark(benchmark_root)


def test_published_rows_are_reproduced(bench, tmp_path):
    """The stored GPT-6 Luna Hub scores, saved as a run of the users that max_users=100 selects, evaluate to the
    published metrics."""
    try:
        published = bench.reference_results()["text_gpt-6-luna_hub"]["results"]
        luna = {dataset: bench.predictions(dataset, "luna_hub") for dataset in bench.datasets}
    except InputError as error:
        pytest.skip(f"the baselines part is not available: {error}")
    out, options = tmp_path / "luna", settings.load("openai/gpt-6-luna", "api")
    for dataset in bench.datasets:
        found = runner.description(bench, dataset, "test", model="openai/gpt-6-luna", backend="api",
                                   settings=options, max_users=USERS, shard=(0, 1), attempts=5)
        folder = out / dataset / "test" / store.part_name("0/1")
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(json.dumps({**found, "sessions": [{"model_path": "openai/gpt-6-luna"}]}))
        candidates = bench.candidates(dataset, "test", max_users=USERS)
        scores = candidates[["user_id", "item_id"]].merge(luna[dataset], on=["user_id", "item_id"], how="left")
        assert len(luna[dataset]) == len(candidates) and scores.score.notna().all()
        rows = scores.assign(attempt=1, answer="", finish_reason="stop")
        (folder / store.ANSWERS).write_text("".join(json.dumps(row) + "\n" for row in rows.to_dict("records")))
    evaluated = results.evaluate(bench, out, "test", bench.datasets)
    for dataset in bench.datasets:
        row = evaluated[dataset]
        assert {key: row[key] for key in ("n_users", "auc", "ndcg@10", "mrr")} == published[dataset]["test"]
        assert row["unscored_pairs"] == 0 and row["n_pairs"] == len(luna[dataset])


def test_shards_cover_every_pair_once_without_labels(bench):
    dataset = bench.datasets[0]
    whole = tasks.score_task(bench, dataset, "test", max_users=None, shard=(0, 1), linked=False, own_profiles=None)
    parts = [tasks.score_task(bench, dataset, "test", max_users=None, shard=(n, 3), linked=False,
                              own_profiles=None).keys() for n in range(3)]
    candidates = bench.candidates(dataset, "test")
    assert whole.keys() == list(zip(candidates.user_id, candidates.item_id))
    assert sorted(sum(parts, [])) == sorted(whole.keys()) and all(len(key) == 2 for key in whole.keys())


def test_prompts_equal_the_published_script(bench):
    """baselines/text_llm.py would send exactly the chats of the score task (a repeated prompt once, as its cache
    does), for the users of the leaderboard's GPT-6 rows of every dataset."""
    try:
        for rel in HF_SCRIPTS:
            bench.file(rel)
    except InputError as error:
        pytest.skip(f"the benchmark scripts are not available: {error}")
    cases = [(dataset, USERS) for dataset in datasets.DATASETS]
    found = subprocess.run([sys.executable, "-c", HF_SCRIPT, str(bench.root), json.dumps(cases)], check=True,
                           capture_output=True, text=True, timeout=1200)
    sent = json.loads(found.stdout.strip().splitlines()[-1])
    for dataset, n in cases:
        task = tasks.score_task(bench, dataset, "test", max_users=n, shard=(0, 1), linked=False, own_profiles=None)
        digest = hashlib.sha256()
        for system, user in dict.fromkeys((chat[0]["content"], chat[1]["content"])
                                          for chat in map(task.chat, task.keys())):
            digest.update(json.dumps([system, user]).encode() + b"\n")
        assert digest.hexdigest() == sent[dataset], dataset


def test_a_prefs_bench_run_resumes(bench, tmp_path):
    """A shard saved by prefs-bench 0.3 (a known benchmark manifest, no inputs) resumes with the same settings, and
    a new shard of the same dataset joins it; other settings are refused."""
    legacy = json.loads((Path(__file__).parents[1] / "fixtures/identity/legacy-run-scoring-2.json").read_text())
    dataset, model = legacy["dataset"], legacy["sessions"][0]["model_path"]
    out = tmp_path / "run"
    (out / dataset / "test" / "part-0-of-2").mkdir(parents=True)
    (out / dataset / "test" / "part-0-of-2" / "run.json").write_text(json.dumps(legacy))
    options = settings.load(model, "vllm")
    for index in (0, 1):
        task = tasks.score_task(bench, dataset, "test", max_users=None, shard=(index, 2), linked=False,
                                own_profiles=None)
        found = runner.description(bench, dataset, "test", model=model, backend="vllm", settings=options,
                                   max_users=None, shard=(index, 2), attempts=5)
        folder = store.RunFolder(out, found, runner.planned_session("vllm", model, options), task.keys(), task,
                                 bench=bench)
        assert ("inputs" in folder.description) == (index == 1)  # a resumed shard keeps its description
    # The new shard saves a session and a few answers: evaluation accepts the mixed dataset (incomplete here).
    folder.add_session(legacy["sessions"][0])
    with folder.writer() as write:
        for key in task.keys()[:3]:
            write({"user_id": key[0], "item_id": key[1], "attempt": 1, "score": 0.5, "answer": "[[5]]",
                   "finish_reason": "stop"}, None)
    parts = results.load_parts(out / dataset / "test", bench=bench)
    assert sorted(run["shard"] for run in parts.values()) == ["0/2", "1/2"]
    answers, _ = results.load_answers(out / dataset / "test", bench=bench)
    results.check_pairs(bench, out / dataset / "test", answers, next(iter(parts.values())))
    assert results.evaluate(bench, out, "test", [dataset]) == {}  # shard 0/2 has no answers: incomplete
    options = settings.load(model, "vllm", overrides=["template.reasoning_effort=high"])
    found = runner.description(bench, dataset, "test", model=model, backend="vllm", settings=options,
                               max_users=None, shard=(1, 2), attempts=5)
    with pytest.raises(InputError, match="different template"):
        store.RunFolder(out, found, runner.planned_session("vllm", model, options), task.keys(), task, bench=bench)
