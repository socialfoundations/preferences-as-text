"""A real vLLM engine on a fake download: run, stop by SIGTERM, resume, kill, resume, evaluate (TEXTPREFBENCH_GPU=1;
never in CI).

The model is $TEXTPREFBENCH_GPU_MODEL (default Qwen/Qwen3-0.6B, a small reasoning model); it is downloaded unless
cached. Each run is a separate process, as a cluster job is: 5 users of 2 datasets, one shard each.
"""
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import fakes
import pytest

from textprefbench.data import Benchmark
from textprefbench.llm import results, store

pytestmark = pytest.mark.gpu
MODEL = os.environ.get("TEXTPREFBENCH_GPU_MODEL", "Qwen/Qwen3-0.6B")
USERS, CANDIDATES = 5, 10
# max_num_seqs 8: the engine answers a few pairs at a time, so that a run can be stopped half-way.
OVERRIDES = ["sampling.max_tokens=2048", "engine.max_model_len=8192", "engine.gpu_memory_utilization=0.5",
             "engine.max_num_seqs=8"]
SRC = Path(__file__).resolve().parents[2] / "src"

RUN = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from textprefbench.cli import _exit_on_sigterm
from textprefbench.data import Benchmark
from textprefbench.llm import runner, settings, store, tasks
from textprefbench.llm.vllm import VLLMBackend

_exit_on_sigterm()  # as the command line: SIGTERM ends the run through `finally`
bench, out, model, users = Benchmark(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], int(sys.argv[5])
options = settings.load(model, "vllm", overrides=json.loads(sys.argv[6]))
work = []
for dataset in bench.datasets:
    task = tasks.score_task(bench, dataset, "test", max_users=users, shard=(0, 1), linked=False, own_profiles=None)
    description = runner.description(bench, dataset, "test", model=model, backend="vllm", settings=options,
                                     max_users=users, shard=(0, 1), attempts=5)
    work.append((task, store.RunFolder(out, description, runner.planned_session("vllm", model, options),
                                       task.keys(), task, bench=bench)))
runner.run(work, lambda: VLLMBackend(model, options), options)
print("finished", flush=True)
"""


def start(root: Path, out: Path) -> subprocess.Popen:
    """A run in its own process group (the engine runs in child processes, as in a cluster job)."""
    return subprocess.Popen([sys.executable, "-c", textwrap.dedent(RUN), str(SRC), str(root), str(out), MODEL,
                             str(USERS), json.dumps(OVERRIDES)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, start_new_session=True)


def saved(out: Path, name: str = store.ANSWERS) -> list[tuple]:
    """(user, item, attempt) of every saved row."""
    return [(row["user_id"], row["item_id"], row["attempt"]) for path in sorted(out.glob(f"*/test/part-*/{name}"))
            for row in store.iter_jsonl(path)]


def locks(out: Path) -> list[Path]:
    return list(out.glob(f"*/test/part-*/{store.LOCK}"))


def finish(job: subprocess.Popen, timeout: float) -> str:
    """The job's output once it ends; then whatever engine processes it left are killed."""
    try:
        output, _ = job.communicate(timeout=timeout)
    finally:
        try:
            os.killpg(job.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        job.wait()
    return output


def stop_after(job: subprocess.Popen, out: Path, more_than: int, sig: int) -> str:
    """Once more than `more_than` answers are saved: SIGTERM to the job's main process (what condor_rm sends), or
    SIGKILL to all its processes. The job's output."""
    deadline = time.monotonic() + 1800
    while len(saved(out)) <= more_than:
        assert job.poll() is None, "the run ended before it could be stopped:\n" + job.stdout.read()
        assert time.monotonic() < deadline, "no new answers after 30 minutes"
        time.sleep(0.2)
    if sig == signal.SIGKILL:
        os.killpg(job.pid, sig)
    else:
        job.send_signal(sig)
    return finish(job, 600)


def test_run_stop_resume_evaluate(tmp_path):
    root = fakes.make_dataset_dir(tmp_path / "bench", n_users=USERS + 2, n_candidates=CANDIDATES, baselines=False,
                                  linking=False)
    bench, out = Benchmark(root), tmp_path / "run"
    total = len(bench.datasets) * USERS * CANDIDATES

    # 1. Stopped by SIGTERM: the saved answers are kept and every lock is released.
    output = stop_after(start(root, out), out, 0, signal.SIGTERM)
    first = len(saved(out))
    assert "stopped by SIGTERM" in output and 0 < first < total, output
    assert not locks(out), output

    # 2. Resumed, then killed: the lock of the shard being written stays behind.
    output = stop_after(start(root, out), out, first, signal.SIGKILL)
    second = len(saved(out))
    assert first < second < total, output
    assert locks(out), output

    # 3. Resumed on the same host: the killed job's lock is taken over and the run completes.
    job = start(root, out)
    output = finish(job, 3600)
    assert job.returncode == 0 and output.rstrip().endswith("finished"), output
    assert "taking over" in output and "that process is gone" in output, output
    assert not locks(out)

    # Every request once (evaluate also refuses a repeated or out-of-order attempt), and a reasoning row for each.
    keys = saved(out)
    assert len(keys) == len(set(keys)) and set(keys) <= set(saved(out, store.REASONING))
    found = results.evaluate(bench, out, "test", bench.datasets)
    assert list(found) == list(bench.datasets)
    for row in found.values():
        assert row["n_users"] == USERS and row["requests"] >= row["n_pairs"] == USERS * CANDIDATES
    sessions = {dataset: json.loads((out / dataset / "test" / "part-0-of-1" / "run.json").read_text())["sessions"]
                for dataset in bench.datasets}
    assert len(sessions[bench.datasets[0]]) >= 2  # its run was stopped while it was open
    for found_sessions in sessions.values():
        assert all(session["backend"] == "vllm" and session["versions"]["vllm"] for session in found_sessions)
        assert len({session["sampling"] for session in found_sessions}) == 1  # the same effective sampling
