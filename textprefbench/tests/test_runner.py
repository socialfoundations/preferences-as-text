"""The runner loop with the vLLM backend around a stand-in engine: scoring, retries, resuming (ported from the vLLM
runner prefs-bench, with its messages), and a stub run end to end."""
import json
import os
import shutil
import stat

import fakes
import numpy as np
import pandas as pd
import pytest
from llm_fakes import (
    PAIRS,
    SETTINGS,
    content,
    description,
    install_vllm,
    new_run,
    pair_task,
    part,
    planned_run,
    shard_folder,
)

from textprefbench import metrics
from textprefbench.data import Benchmark
from textprefbench.errors import InputError, RunStopped
from textprefbench.fileio import iter_jsonl
from textprefbench.llm import results, runner, settings, store, tasks
from textprefbench.llm.backends import Reply, StubBackend, stub_answer
from textprefbench.llm.vllm import VLLMBackend
from textprefbench.text import parse, prompts


def reply(text, finish_reason="stop", *, reasoning=None, output_tokens=9, reasoning_tokens=None):
    return Reply(key=("u1", "a"), attempt=1, text=text, reasoning=reasoning, finish_reason=finish_reason,
                 prompt_tokens=1, cached_tokens=0, output_tokens=output_tokens, reasoning_tokens=reasoning_tokens,
                 model=None)


def started(monkeypatch, replies, **options):
    record = install_vllm(monkeypatch, replies, **options)
    backend = VLLMBackend("org/m", SETTINGS)
    backend.start()
    return backend, record


def score(folder, backend):
    runner.execute(pair_task(), folder, backend, SETTINGS)
    return {(row["user_id"], row["item_id"]): row["score"] for row in list(iter_jsonl(folder.folder / store.ANSWERS))}


def asked(record):
    return [content(chat) for engine in record.engines for chat in engine.asked]


@pytest.mark.parametrize("text, expected", [
    ("maybe [[10]], no </think> [[3]]", 0.3),  # a score quoted while reasoning does not count
    ("[[0]] means never, [[10]] means", None),  # cut off while reasoning
    ("x</think>I cannot say", None),
    ("I must answer after `</think>`, such as `</think>[[10]]`. Unlikely.</think>[[1]]", 0.1),  # quoted marker
    ("My answer comes after `</think>`, for example [[10]].", None),  # only a quoted marker
    ('The user said "never"</think>[[1]]', 0.1),
    ('x</think>"[[1]]"', 0.1),
])
def test_only_the_answer_is_scored(text, expected):
    assert tasks.read_score(reply(text), SETTINGS, StubBackend())[0]["score"] == expected


def test_a_reply_cut_off_at_the_token_limit_has_no_score():
    """It may only mention the marker, so a number after it can still be part of the reasoning."""
    text = "The answer goes after </think>, like [[3]]. Wait,"
    assert tasks.read_score(reply(text, "length"), SETTINGS, StubBackend())[0]["score"] is None
    assert tasks.read_score(reply(text, "stop"), SETTINGS, StubBackend())[0]["score"] == 0.3


def test_model_without_reasoning():
    assert parse.split_reply("[[4]]", "") == ("", "[[4]]")
    row, reasoning = tasks.read_score(reply("[[4]]"), settings.Settings(), StubBackend())
    assert (row["score"], row["answer"], reasoning) == (0.4, "[[4]]", "")


def test_reasoning_returned_apart_is_never_split():
    """An API reply with reasoning_content: the content is the whole answer, the provider counts the tokens."""
    row, reasoning = tasks.read_score(reply("[[6]]", reasoning="maybe </think> [[1]]", reasoning_tokens=4), SETTINGS,
                                      StubBackend())
    assert (row["score"], row["answer"], row["reasoning_tokens"]) == (0.6, "[[6]]", 4)
    assert reasoning == "maybe </think> [[1]]"
    row, _ = tasks.read_score(reply(None, output_tokens=None), SETTINGS, StubBackend())
    assert (row["score"], row["answer"], row["reasoning_tokens"]) == (None, None, None)


def test_replies_match_their_pairs_and_failures_are_retried(tmp_path, monkeypatch):
    values = {"u1 a": 1, "u1 b": 2, "u2 a": 3}
    backend, record = started(monkeypatch, lambda text, n: "no end" if text == "u1 b" and n < 3
                              else f"r</think>[[{values[text]}]]")
    assert score(new_run(tmp_path), backend) == {PAIRS[0]: 0.1, PAIRS[1]: 0.2, PAIRS[2]: 0.3}
    assert sorted(asked(record)) == ["u1 a", "u1 b", "u1 b", "u1 b", "u2 a"]


def test_reasoning_and_answer_tokens_are_separated(tmp_path, monkeypatch):
    backend, _ = started(monkeypatch, lambda text, n: "a b c</think> d [[5]]")
    score(new_run(tmp_path), backend)
    row = list(iter_jsonl(part(tmp_path) / store.ANSWERS))[0]
    # the fake tokenizer counts words: 5 output tokens, 2 in the answer; the prompt "u1 a" with its template has 5
    assert (row["prompt_tokens"], row["cached_tokens"], row["output_tokens"], row["reasoning_tokens"]) == (5, 0, 5, 3)
    assert list(row) == ["user_id", "item_id", "attempt", "score", "answer", "finish_reason", "prompt_tokens",
                         "cached_tokens", "output_tokens", "reasoning_tokens"]


def test_each_reply_is_on_disk_before_the_next(tmp_path, monkeypatch):
    seen = []

    def replies(text, n):
        seen.append([len(list(iter_jsonl(part(tmp_path) / name))) for name in (store.REASONING, store.ANSWERS)])
        return "r</think>[[5]]"

    backend, _ = started(monkeypatch, replies, max_num_seqs=1)
    score(new_run(tmp_path), backend)
    assert seen == [[0, 0], [1, 1], [2, 2]]


def test_attempts_are_limited_across_restarts(tmp_path, monkeypatch):
    backend, record = started(monkeypatch, lambda text, n: "r</think>no score")
    score(new_run(tmp_path), backend)
    assert len(asked(record)) == 9 and not any(new_run(tmp_path).open(pair) for pair in PAIRS)


def test_resume_after_a_crash(tmp_path, monkeypatch):
    broken, _ = started(monkeypatch, lambda text, n: RuntimeError("GPU lost") if text == "u1 a" else "r</think>[[5]]")
    with pytest.raises(RuntimeError, match="GPU lost"):
        score(new_run(tmp_path), broken)
    assert not (part(tmp_path) / store.LOCK).exists()
    for name in (store.ANSWERS, store.REASONING):
        with (part(tmp_path) / name).open("a") as file:
            file.write('{"user_id": "u1", "it')  # a row cut off by the crash
    backend, record = started(monkeypatch, lambda text, n: "r</think>[[7]]")
    assert score(new_run(tmp_path), backend) == {PAIRS[0]: 0.7, PAIRS[1]: 0.5, PAIRS[2]: 0.5}
    assert asked(record) == ["u1 a"] and len(list(iter_jsonl(part(tmp_path) / store.REASONING))) == 3


def test_rows_written_before_the_lock_are_counted(tmp_path, monkeypatch):
    """Another job may finish pairs between the moment this one reads the shard and the moment it holds the lock."""
    folder = new_run(tmp_path)
    first, _ = started(monkeypatch, lambda text, n: "r</think>[[5]]")
    score(new_run(tmp_path), first)  # the other job
    backend, record = started(monkeypatch, lambda text, n: "r</think>[[7]]")
    assert set(score(folder, backend).values()) == {0.5} and asked(record) == []


def test_request_ids_must_be_unique(tmp_path, monkeypatch):
    backend, record = started(monkeypatch, lambda text, n: "r</think>[[5]]")
    record.engines[0].enqueue_chat = lambda chats, *_, **__: ["0-a"] * len(chats)
    with pytest.raises(RuntimeError, match="same id"):
        score(new_run(tmp_path), backend)


def test_a_lost_request_is_an_error(tmp_path, monkeypatch):
    def replies(text, n):
        record.engines[0]._queue.clear()
        return "r</think>[[5]]"

    backend, record = started(monkeypatch, replies)
    with pytest.raises(RunStopped, match="without answering 1 requests; repeat the command"):
        score(new_run(tmp_path), backend)


@pytest.mark.parametrize("error", [TypeError("unexpected keyword argument 'max_token'"),
                                   ValueError("temperature must be non-negative")])
def test_sampling_mistakes_show_before_the_model_loads(monkeypatch, error):
    """A mistake in the sampling settings is a user error (one line, exit 2), shown before the model loads."""
    record = install_vllm(monkeypatch, lambda text, n: "[[5]]")

    def stop(**options):
        raise error

    monkeypatch.setattr("vllm.SamplingParams", stop)
    with pytest.raises(InputError, match=f"^sampling: {error}$"):
        VLLMBackend("m", SETTINGS).start()
    assert record.engines == []


def test_wrong_marker_stops_early(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "MARKER_CHECK", 2)
    backend, _ = started(monkeypatch, lambda text, n: "[[5]]")
    with pytest.raises(InputError, match="answer_after"):
        score(new_run(tmp_path), backend)


@pytest.mark.parametrize("answer, message", [
    ("[[5]]", "none of the first 3 finished replies contains '</think>': set answer_after"),
    (("<think>long reasoning", "length"),
     "3 of the first 3 replies were cut at the token limit before '</think>': raise sampling.max_tokens"),
])
def test_a_run_with_fewer_keys_than_the_marker_check_is_checked(tmp_path, monkeypatch, answer, message):
    """A shard with fewer open keys than MARKER_CHECK (a small profile run) is checked once there are as many
    replies as keys, before the attempts of every key are spent. Replies cut before the marker do not count as a
    wrong marker: the advice is a larger max_tokens."""
    assert len(PAIRS) < runner.MARKER_CHECK
    backend, _ = started(monkeypatch, lambda text, n: answer)
    folder = new_run(tmp_path)
    with pytest.raises(InputError, match=message):
        score(folder, backend)
    assert len(list(iter_jsonl(folder.folder / store.ANSWERS))) == len(PAIRS)


def test_the_marker_check_counts_saved_answers(tmp_path, monkeypatch):
    """A resumed shard whose saved replies reached an answer is not stopped by later replies without one."""
    monkeypatch.setattr(runner, "MARKER_CHECK", 1)
    backend, _ = started(monkeypatch, lambda text, n: "r</think>[[5]]" if text == "u2 a" else "no end")
    folder, session = planned_run(tmp_path, pairs=PAIRS[2:])
    folder.add_session(session)
    score(folder, backend)
    backend, _ = started(monkeypatch, lambda text, n: "no end")
    runner.execute(pair_task(), new_run(tmp_path, pairs=PAIRS), backend, SETTINGS)


def test_the_queue_is_topped_up_in_key_order(tmp_path, monkeypatch):
    pairs = [(f"u{n // 5}", f"i{n % 5}") for n in range(40)]
    record = install_vllm(monkeypatch, lambda text, n: "r</think>[[5]]", max_num_seqs=1)
    backend = VLLMBackend("org/m", settings.Settings(answer_after="</think>", engine={"max_num_seqs": 1}))
    backend.start()
    assert backend.queue_limit == 16
    folder, session = planned_run(tmp_path, pairs=pairs)
    runner.execute(pair_task(pairs), folder, backend, SETTINGS)
    sizes = [call["n"] for call in record.engines[0].submitted]
    assert sizes[0] == 16 and max(sizes) == 16 and sum(sizes) == 40
    rows = list(iter_jsonl(folder.folder / store.ANSWERS))
    assert sorted((row["user_id"], row["item_id"]) for row in rows) == sorted(pairs)


def test_run_starts_no_backend_when_complete(tmp_path, monkeypatch, capsys):
    folder, session = planned_run(tmp_path, answer_after="")
    runner.run([(pair_task(), folder)], StubBackend, settings.Settings())
    again, _ = planned_run(tmp_path, answer_after="")
    runner.run([(pair_task(), again)], lambda: pytest.fail("started"), settings.Settings())
    assert "d: already complete (3 pairs)" in capsys.readouterr().out
    run = json.loads((part(tmp_path) / "run.json").read_text())
    assert len(run["sessions"]) == 1 and run["sessions"][0]["backend"] == "stub"
    assert run["sessions"][0]["versions"]["textprefbench"]


def test_a_shard_finished_by_another_job_meanwhile_is_left_out(tmp_path, capsys):
    """Two jobs read the same empty shard; the first finishes it before the second holds the lock. The second starts
    no backend, and run.json keeps the first job's session."""
    first, _ = planned_run(tmp_path, answer_after="")
    second, _ = planned_run(tmp_path, answer_after="")
    runner.run([(pair_task(), first)], StubBackend, settings.Settings())
    runner.run([(pair_task(), second)], lambda: pytest.fail("started"), settings.Settings())
    assert "d: already complete (3 pairs)" in capsys.readouterr().out
    assert len(json.loads((part(tmp_path) / "run.json").read_text())["sessions"]) == 1


def test_settings_changed_after_the_run_folder_was_made_are_refused(tmp_path, monkeypatch):
    """A Settings.update between the run folder and the backend would send what run.json does not record."""
    install_vllm(monkeypatch, lambda text, n: "r</think>[[5]]")
    changed = settings.Settings(answer_after="</think>")
    folder, _ = planned_run(tmp_path)
    changed.update({"sampling": {"temperature": 0.1}})
    with pytest.raises(InputError, match="the settings of the backend are not those of the run folder"):
        runner.run([(pair_task(), folder)], lambda: VLLMBackend("org/m", changed), changed)
    assert not (part(tmp_path) / "run.json").exists()  # no session claimed


def test_a_backend_for_another_model_is_refused(tmp_path, monkeypatch):
    """The session saves the model, engine seed and engine options the run folder plans: a vLLM backend that would
    start with another model or seed loads nothing."""
    record = install_vllm(monkeypatch, lambda text, n: "r</think>[[5]]")
    folder, _ = planned_run(tmp_path)
    with pytest.raises(InputError, match="^the model of the backend and of the run folder differ"):
        runner.run([(pair_task(), folder)], lambda: VLLMBackend("org/other", SETTINGS), SETTINGS)
    with pytest.raises(InputError, match="^the engine seed of the backend and of the run folder differ"):
        runner.run([(pair_task(), folder)], lambda: VLLMBackend("org/m", SETTINGS, seed=7), SETTINGS)
    assert record.engines == [] and not (part(tmp_path) / "run.json").exists()


def test_a_plan_from_python_tuples_is_the_backends(tmp_path, monkeypatch):
    """Engine options given from Python as tuples plan what the backend starts with (lists, as run.json stores
    them), so the run starts."""
    record = install_vllm(monkeypatch, lambda text, n: "r</think>[[5]]")
    options = settings.Settings(answer_after="</think>")
    options.update({"engine": {"hf_overrides": {"architectures": ("ExampleForCausalLM",)}}})
    plan = runner.planned_session("vllm", "org/m", options)
    assert plan == VLLMBackend("org/m", options).planned
    folder = store.RunFolder(tmp_path, description(), plan, PAIRS, pair_task())
    runner.run([(pair_task(), folder)], lambda: VLLMBackend("org/m", options), options)
    assert len(record.engines) == 1 and json.loads((part(tmp_path) / "run.json").read_text())["sessions"][0][
        "engine"] == {"hf_overrides": {"architectures": ["ExampleForCausalLM"]}}


def test_a_backend_without_a_plan_is_not_compared(tmp_path):
    """A backend with no `planned` (the stub, a backend of one's own) runs whatever its other attributes are called."""
    folder, _ = planned_run(tmp_path, answer_after="")

    class Seeded(StubBackend):
        seed, engine = 7, {"dtype": "half"}

    runner.run([(pair_task(), folder)], Seeded, settings.Settings())
    assert json.loads((part(tmp_path) / "run.json").read_text())["sessions"][0]["seed"] == 0


def test_sessions_saved_meanwhile_are_kept(tmp_path):
    """A job that made its folder before another job saved a session keeps that session when it adds its own."""
    first, session = planned_run(tmp_path)
    second, other = planned_run(tmp_path, {"started": "later"})
    first.add_session(session)
    second.add_session(other)
    run = json.loads((part(tmp_path) / "run.json").read_text())
    assert run["sessions"] == [session, other]


def test_settings_saved_meanwhile_by_another_job_are_compared(tmp_path):
    """A job that made its folder (e.g. waiting at the cost prompt) before another job saved the shard with other
    settings is refused once it holds the lock, before its backend starts; its settings are not run under the
    other job's description."""
    waiting, _ = planned_run(tmp_path, attempts=5, answer_after="")
    first, _ = planned_run(tmp_path, answer_after="")
    runner.run([(pair_task(), first)], StubBackend, settings.Settings())
    with pytest.raises(InputError, match="holds a run with a different attempts"):
        runner.run([(pair_task(), waiting)], lambda: pytest.fail("started"), settings.Settings())
    run = json.loads((part(tmp_path) / "run.json").read_text())
    assert run["attempts"] == 3 and len(run["sessions"]) == 1


def test_run_locks_before_the_backend_starts(tmp_path):
    folder, _ = planned_run(tmp_path)
    part(tmp_path).mkdir(parents=True)
    (part(tmp_path) / store.LOCK).write_text(json.dumps({"host": "elsewhere", "pid": 1, "started": "x"}))
    with pytest.raises(InputError, match="--steal-lock"):
        runner.run([(pair_task(), folder)], lambda: pytest.fail("started"), settings.Settings())


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_run_folders_are_private(tmp_path):
    """In a clone of the repository, a run folder that git does not ignore is refused before the backend starts (the
    Python API as the command line); the folders of a new shard are 0700 whatever the umask, also through a direct
    `RunFolder.writer`."""
    clone = fakes.make_clone(tmp_path / "clone", ["/runs/"])
    folder, _ = planned_run(clone / "study")
    with pytest.raises(InputError, match="is inside a clone of the textprefbench repository .* not ignored by git"):
        runner.run([(pair_task(), folder)], lambda: pytest.fail("started"), settings.Settings())
    assert not (clone / "study").exists()
    run, direct = clone / "runs" / "r", clone / "runs" / "w"
    previous = os.umask(0o022)
    try:
        folder, _ = planned_run(run, answer_after="")
        runner.run([(pair_task(), folder)], StubBackend, settings.Settings())
        with planned_run(direct)[0].writer():
            pass
    finally:
        os.umask(previous)
    for top in (run, direct):
        for path in (clone / "runs", top, top / "d", top / "d" / "test", part(top)):
            assert stat.S_IMODE(path.stat().st_mode) == 0o700, path
    for path in (part(run) / store.ANSWERS, part(run) / store.REASONING):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600, path


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_replies_never_leave_the_run_folder(tmp_path):
    """A link in an ignored run folder that leads to a place git sees, and a direct `RunFolder.writer` in a folder
    git sees, are refused before anything is written; with the benchmark known, so is a run folder inside the
    download or the link output (the Python API as the command line)."""
    clone = fakes.make_clone(tmp_path / "clone", ["/runs/"])
    (clone / "visible").mkdir()
    (clone / "runs" / "r").mkdir(parents=True)
    (clone / "runs" / "r" / "d").symlink_to(clone / "visible", target_is_directory=True)
    folder, _ = planned_run(clone / "runs" / "r")
    with pytest.raises(InputError, match="leads out of .* through a symbolic link"):
        runner.run([(pair_task(), folder)], lambda: pytest.fail("started"), settings.Settings())
    folder, session = planned_run(clone / "seen")
    with pytest.raises(InputError, match="not ignored by git"):
        with folder.writer():
            pytest.fail("opened")
    assert os.listdir(clone / "visible") == [] and not (clone / "seen").exists()
    root = fakes.make_dataset_dir(tmp_path / "bench", n_users=2, baselines=False, linked=True)
    bench = Benchmark(root, linked=fakes.linked_dir(root))
    options = settings.load("", "stub")
    task = tasks.score_task(bench, "amazon_x", "test", max_users=1, shard=(0, 1), linked=False, own_profiles=None)
    for out, what in ((root / "run", "the benchmark download"), (fakes.linked_dir(root) / "run", "the link output")):
        work = [(task, shard_folder(bench, out, "amazon_x", "test", task, backend="stub", model="stub",
                                    options=options, max_users=1))]
        with pytest.raises(InputError, match=f"the run folder .* is inside {what}"):
            runner.run(work, lambda: pytest.fail("started"), options)
        assert not out.exists()


def test_a_finished_shard_is_unlocked_at_once(tmp_path):
    """All shards are locked before the backend starts; each is unlocked once done, so that a job killed later
    leaves no lock on a complete shard."""
    bench = Benchmark(fakes.make_dataset_dir(tmp_path / "bench", n_users=3, baselines=False, linking=False))
    out, options, work = tmp_path / "out", settings.load("", "stub"), []
    for dataset in bench.datasets:
        task = tasks.score_task(bench, dataset, "test", max_users=2, shard=(0, 1), linked=False, own_profiles=None)
        work.append((task, shard_folder(bench, out, dataset, "test", task, backend="stub", model="stub",
                                        options=options, max_users=2)))
    seen = []

    class Watching(StubBackend):
        def start(self):
            seen.append(sorted(path.parts[-4] for path in out.glob(f"*/test/*/{store.LOCK}")))
            return super().start()

        def submit(self, requests):
            seen.append(sorted(path.parts[-4] for path in out.glob(f"*/test/*/{store.LOCK}")))
            super().submit(requests)

    runner.run(work, Watching, options)
    assert seen[0] == sorted(bench.datasets) and seen[-1] == [bench.datasets[-1]]
    assert not list(out.glob(f"*/test/*/{store.LOCK}"))


def test_numpy_counts_are_saved_as_python_numbers(tmp_path):
    """attempts and max_users as NumPy integers (which check_int takes) end up in run.json as numbers."""
    bench = Benchmark(fakes.make_dataset_dir(tmp_path / "bench", n_users=3, baselines=False, linking=False))
    options, dataset = settings.load("", "stub"), bench.datasets[0]
    task = tasks.score_task(bench, dataset, "test", max_users=np.int64(2), shard=(0, 1), linked=False,
                            own_profiles=None)
    folder = shard_folder(bench, tmp_path / "out", dataset, "test", task, backend="stub", model="stub",
                          options=options, max_users=np.int64(2), attempts=np.int64(3))
    runner.run([(task, folder)], StubBackend, options)
    run = json.loads((part(tmp_path / "out", dataset) / "run.json").read_text())
    assert (run["max_users"], run["attempts"]) == (2, 3) and type(run["max_users"]) is type(run["attempts"]) is int


@pytest.fixture(scope="module")
def stub_run(tmp_path_factory):
    """A complete stub run over both splits' first 5 sampled users of a fake download, in 2 shards."""
    root = fakes.make_dataset_dir(tmp_path_factory.mktemp("bench") / "bench", baselines=False, linking=False)
    bench, out = Benchmark(root), tmp_path_factory.mktemp("runs") / "stub"
    options = settings.load("", "stub")
    for index in range(2):
        work = []
        for dataset in bench.datasets:
            task = tasks.score_task(bench, dataset, "test", max_users=5, shard=(index, 2), linked=False,
                                    own_profiles=None)
            work.append((task, shard_folder(bench, out, dataset, "test", task, backend="stub", model="stub",
                                            options=options, max_users=5, shard=(index, 2))))
        runner.run(work, StubBackend, options)
    return bench, out


def test_stub_run_end_to_end(stub_run):
    """The stub's scores are the benchmark script's --stub scores; evaluate gives metrics.summarise of them."""
    bench, out = stub_run
    found = results.evaluate(bench, out, "test", bench.datasets)
    assert list(found) == list(bench.datasets)
    for dataset in bench.datasets:
        candidates = bench.candidates(dataset, "test", max_users=5)
        profiles = bench.profiles(dataset, "test").set_index("user_id").profile_text
        items = bench.item_descriptions(dataset)
        expected = [parse.parse_score(stub_answer(prompts.scoring_chat(dataset, profiles[user], items[item])))
                    for user, item in zip(candidates.user_id, candidates.item_id)]
        assert found[dataset] == {**metrics.summarise(candidates, pd.Series(expected).to_numpy()),
                                  "n_pairs": len(candidates), "unscored_pairs": 0, "requests": len(candidates),
                                  "truncated_requests": 0, "mean_output_tokens": 0.0}
    run = json.loads((part(out, bench.datasets[0], shard="1/2") / "run.json").read_text())
    assert run["backend"] == "stub" and run["inputs"] == bench.inputs(bench.datasets[0], "test", max_users=5)
    assert list(run)[:7] == ["model", "dataset", "split", "max_users", "shard", "attempts", "items"]


def test_a_vllm_session(tmp_path, monkeypatch, capsys):
    install_vllm(monkeypatch, lambda text, n: "r</think>[[5]]", commit="c0ffee")
    folder, _ = planned_run(tmp_path)
    runner.run([(pair_task(), folder)], lambda: VLLMBackend("org/m", SETTINGS), SETTINGS)
    session = json.loads((part(tmp_path) / "run.json").read_text())["sessions"][0]
    assert list(session) == ["started", "backend", "model_path", "seed", "engine", "gpus", "max_model_len", "sampling",
                             "model_commit", "load_s", "versions"]
    assert (session["gpus"], session["model_commit"]) == ("1 x Fake GPU", "c0ffee")
    assert list(session["versions"]) == ["textprefbench", "vllm", "torch", "transformers"]
    assert capsys.readouterr().out.startswith("Model loaded in 0 s on 1 x Fake GPU\nSamplingParams(")
    assert not (part(tmp_path) / store.LOCK).exists()
