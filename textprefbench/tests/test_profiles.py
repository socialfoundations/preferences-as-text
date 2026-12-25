"""Own profiles on a fake download and its link output: the profile task, replies, export, profile sets, and the
whole path (profile, export, run --profiles, evaluate)."""
import json
import shutil
from pathlib import Path

import fakes
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from api_fakes import install_api, run_task, user_text
from cli_fakes import write_profiler_inputs
from llm_fakes import shard_folder
from test_fit import goodreads_user

from textprefbench import data, datasets, fileio, identity, testing
from textprefbench.errors import Incomplete, InputError
from textprefbench.llm import profiles, results, runner, settings, store, tasks
from textprefbench.llm.api import ChatAPIBackend
from textprefbench.llm.backends import TOKEN_ESTIMATE, Reply, StubBackend, estimate_tokens
from textprefbench.llm.profiles import ProfileSet
from textprefbench.text import parse, prompts

DS, SPLIT, MODEL = "goodreads_x", "train", "openai/writer"


@pytest.fixture
def out(tmp_path):
    """A run folder next to the download (`bench` is in `tmp_path`): never one that holds it."""
    return tmp_path / "run"


@pytest.fixture
def bench(fake_benchmark_copy):
    """The fake download with references for the linked users and profiler inputs, opened with its link output."""
    root = fake_benchmark_copy
    linked = fakes.linked_dir(root)
    manifest_in = json.loads((root / data.MANIFEST_IN).read_text())
    for dataset in ("amazon_x", DS):
        for split in datasets.SPLITS:
            for table in ("users", "profiler_inputs"):
                rel = datasets.table_path(dataset, table, split)
                manifest_in["files"][rel]["digest"] = identity.table_digest(linked / rel)
    fileio.write_json_atomic(root / data.MANIFEST_IN, manifest_in)
    fakes.register_files(root, [data.MANIFEST_IN])
    return data.Benchmark(root, linked=linked)


def reply(text, finish_reason="stop", *, reasoning=None, key=("u",)):
    return Reply(key=key, attempt=1, text=text, reasoning=reasoning, finish_reason=finish_reason, prompt_tokens=3,
                 cached_tokens=None, output_tokens=7, reasoning_tokens=None, model=None)


def writer(bench, failing=()):
    """Fake API replies: a profile with a tag list for each user, none for the users in `failing`."""
    owner = {text: user for user, text in bench.profiler_inputs(DS, SPLIT).items()}

    def answer(kwargs):
        user = owner[user_text(kwargs)]
        tags = "" if user in failing else f"\n[mystery, \"{user[:6]}\", \u200bnoir]"
        return testing.fake_completion(f"Likes \u00a0{user[:6]}.{tags}", reasoning="thinking")

    return answer


def profile_run(bench, out, *, max_users=5, shards=1, attempts=2, monkeypatch, failing=()):
    install_api(monkeypatch, writer(bench, failing))
    options = settings.load(MODEL, "api")
    for index in range(shards):
        task = profiles.profile_task(bench, DS, SPLIT, max_users=max_users, shard=(index, shards))
        run_task(bench, out, DS, SPLIT, task, lambda: ChatAPIBackend(MODEL, options), backend="api", model=MODEL,
                 options=options, max_users=max_users, shard=(index, shards), attempts=attempts)


def test_task_keys_and_chats(bench):
    sampled = bench.sample_users(DS, SPLIT, 7).tolist()
    whole = profiles.profile_task(bench, DS, SPLIT, max_users=7, shard=(0, 1))
    assert (whole.name, whole.key_fields, whole.done_field) == ("profile", ("user_id",), "tags")
    assert whole.keys() == [(user,) for user in sampled]
    parts = [profiles.profile_task(bench, DS, SPLIT, max_users=7, shard=(n, 3)).keys() for n in range(3)]
    assert parts == [[(user,) for user in sampled[n::3]] for n in range(3)]
    inputs = bench.profiler_inputs(DS, SPLIT)
    for key in whole.keys():
        assert whole.chat(key) == prompts.profiler_chat(DS, inputs[key[0]])
    assert whole.chat(whole.keys()[0])[0]["content"] == prompts.PROFILER["goodreads"]


def test_task_refusals(bench, fake_benchmark):
    for shard in ((1, 1), (-1, 2)):
        with pytest.raises(InputError, match="0 <= i < n"):
            profiles.profile_task(bench, DS, SPLIT, max_users=2, shard=shard)
    with pytest.raises(InputError, match="n can be at most the number of sampled users"):
        profiles.profile_task(bench, DS, SPLIT, max_users=2, shard=(0, 3))
    with pytest.raises(InputError, match="pass --linked DIR"):
        profiles.profile_task(data.Benchmark(fake_benchmark), DS, SPLIT, max_users=2, shard=(0, 1))


def test_a_user_without_profiler_input_names_the_link_command(bench, monkeypatch):
    """The refusal counts the users without naming them (a dataset directory has the source's ids)."""
    inputs = bench.profiler_inputs(DS, SPLIT)
    monkeypatch.setattr(bench, "profiler_inputs", lambda dataset, split: inputs.iloc[1:])
    with pytest.raises(InputError, match=f"1 sampled user without a profiler input: rebuild them with `textprefbench "
                                         f"link profiler-inputs {DS} --raw RAW --out {bench.linked}`") as raised:
        profiles.profile_task(bench, DS, SPLIT, max_users=None, shard=(0, 1))
    assert inputs.index[0] not in str(raised.value)


def test_a_prompt_limit_shortens_only_the_inputs_over_it(bench):
    """Prompts within max_prompt_tokens are the same as without a limit; a longer one holds the fitted input, and its
    replies' rows record that. Counted here as the api and stub backends count, the whole long prompt once."""
    rows = len(bench.profiler_inputs(DS, SPLIT))
    texts = [goodreads_user(reviews=(2000,) * 10)] + [goodreads_user(reviews=(40, 60))] * (rows - 1)
    write_profiler_inputs(bench.root, DS, SPLIT, texts)
    bench = data.Benchmark(bench.root, linked=bench.linked)
    inputs = bench.profiler_inputs(DS, SPLIT)
    long_user = inputs.index[inputs == texts[0]][0]
    limit = estimate_tokens(prompts.profiler_chat(DS, texts[0])) - 1000
    counted = []
    task = profiles.profile_task(bench, DS, SPLIT, max_users=None, shard=(0, 1), max_prompt_tokens=limit,
                                 count=lambda chat, limit=None: counted.append(chat) or estimate_tokens(chat))
    task.prepare(task.keys())
    assert counted.count(prompts.profiler_chat(DS, texts[0])) == 1
    for (user,) in task.keys():
        found = task.fitted(user)
        assert (found is None) == (user != long_user)
        if found is None:
            assert task.chat((user,)) == prompts.profiler_chat(DS, inputs[user])  # byte for byte
    found = task.fitted(long_user)
    assert task.chat((long_user,)) == prompts.profiler_chat(DS, found.text) and found.fitted_tokens <= limit
    row, _ = task.read(reply("Reads.\n[x]", key=(long_user,)), settings.Settings(), StubBackend())
    assert row["fitted"] == found.record() and list(row)[-1] == "fitted"
    assert "fitted" not in task.read(reply("Reads.\n[x]", key=(task.keys()[1][0],)), settings.Settings(),
                                     StubBackend())[0]


def test_a_run_refuses_a_task_with_another_prompt_limit(bench):
    """The task fits its prompts to its own limit and the run records the settings' limit: they must agree."""
    options = settings.load("stub", "stub", task="profile")
    task = profiles.profile_task(bench, DS, SPLIT, max_users=2, shard=(0, 1))
    with pytest.raises(InputError, match="prompt limit 0 and the settings max_prompt_tokens 100000"):
        runner.run([(task, None)], StubBackend, options)


def test_read_profile():
    options, stub = settings.Settings(answer_after="</think>"), StubBackend()
    row, reasoning = profiles.read_profile(reply("hmm [x]</think>Reads noir.\n[noir, \"Crime\", noir, ]"), options,
                                           stub)
    assert row == {"tags": ["noir", "Crime"], "answer": "Reads noir.\n[noir, \"Crime\", noir, ]",
                   "finish_reason": "stop", "prompt_tokens": 3, "cached_tokens": None, "output_tokens": 7,
                   "reasoning_tokens": 7}
    assert reasoning == "hmm [x]"
    assert profiles.read_profile(reply("Reads noir. [noir]", "length"), settings.Settings(), stub)[0]["tags"] is None
    assert profiles.read_profile(reply("no list here"), settings.Settings(), stub)[0]["tags"] is None
    assert profiles.read_profile(reply("thinking [a]"), options, stub)[0]["answer"] is None
    row, reasoning = profiles.read_profile(reply("[b]", reasoning="apart [a]"), options, stub)
    assert (row["tags"], reasoning) == (["b"], "apart [a]")


def test_users_of_the_profiler_inputs(bench, out, monkeypatch):
    """`users="profiler_inputs"` asks the users of the profiler inputs in file order (a dataset directory has no
    sampling order before its profiles); the run records that rule as inputs without profiles (user_order stays, as
    it maps the link output's rows to public users), and `profile_frame` gives the table of the users that got a
    profile, as `export` writes it."""
    order = bench.profiler_inputs(DS, SPLIT).index.tolist()
    task = profiles.profile_task(bench, DS, SPLIT, max_users=3, shard=(0, 1), users="profiler_inputs")
    assert task.keys() == [(user,) for user in order[:3]] != profiles.profile_task(
        bench, DS, SPLIT, max_users=3, shard=(0, 1)).keys()
    assert profiles.profile_task(bench, DS, SPLIT, max_users=np.int64(3), shard=(0, 1),
                                 users="profiler_inputs").keys() == task.keys()  # as bench.sample_users takes it
    options = settings.load(MODEL, "api")
    folder = shard_folder(bench, out, DS, SPLIT, task, backend="api", model=MODEL, options=options, max_users=3,
                          attempts=2, users="profiler_inputs")
    assert folder.description["inputs"] == {**bench.inputs(DS, SPLIT, task="profile"), "profiles": None,
                                            "public_users": identity.ids_digest(bench.user_order(DS, SPLIT))}
    assert folder.description["inputs"]["user_order"] == bench.input_digest(DS, "user_order", SPLIT)
    install_api(monkeypatch, writer(bench, failing={order[1]}))
    runner.run([(task, folder)], lambda: ChatAPIBackend(MODEL, options), options)
    runs = results.load_parts(folder.folder.parent, bench=bench)
    frame = profiles.profile_frame(runs, order[:3], folder.folder)
    assert frame.user_id.tolist() == [order[0], order[2]] and set(frame.writer_model) == {MODEL}
    assert frame.tags.tolist() == [["mystery", user[:6], "noir"] for user in (order[0], order[2])]
    with pytest.raises(InputError, match="has answers for 2 users outside the run.s sample"):
        profiles.profile_frame(runs, order[:1], folder.folder)
    with pytest.raises(Incomplete, match="1 of 4 users still need a profile; rerun this command to finish"):
        profiles.profile_frame(runs, order[:4], folder.folder, command="this command")
    with pytest.raises(InputError, match="users 'all': use sample"):
        profiles.profile_task(bench, DS, SPLIT, max_users=3, shard=(0, 1), users="all")
    with pytest.raises(InputError, match="profiler_inputs for the profile task"):
        bench.inputs(DS, SPLIT, users="profiler_inputs")


def test_profiler_inputs_of_a_link_output_bind_the_public_users_they_map_to(bench, out):
    """A link output's row k is the public user profiles.user_id[user_order[k]]: a run of its profiler inputs in
    file order records those ids (the published profiles are not its input), so that profile rows in another order
    with the same user_order do not resume the old answers under other users."""
    def run():
        options = settings.load("stub", "stub", task="profile")
        task = profiles.profile_task(bench, DS, SPLIT, max_users=None, shard=(0, 1), users="profiler_inputs",
                                     max_prompt_tokens=options.max_prompt_tokens, count=estimate_tokens)
        folder = shard_folder(bench, out, DS, SPLIT, task, backend="stub", model="stub",
                              options=options, max_users=None, attempts=2, users="profiler_inputs")
        runner.run([(task, folder)], StubBackend, options)
        return folder.description["inputs"]

    before = run()
    rel = datasets.table_path(DS, "profiles", SPLIT)
    rows = pq.read_table(bench.root / rel)
    pq.write_table(rows.take([*range(1, rows.num_rows), 0]), bench.root / rel)
    fakes.register_files(bench.root, [rel])
    bench = data.Benchmark(bench.root, linked=bench.linked)
    with pytest.raises(InputError, match="public_users"):
        run()
    changed = bench.inputs(DS, SPLIT, task="profile", users="profiler_inputs")
    assert identity.differing(before, changed) == ["public_users"] and changed["profiles"] is None
    assert changed["public_users"] == identity.ids_digest(bench.user_order(DS, SPLIT))
    assert "public_users" not in bench.inputs(DS, SPLIT, task="profile")  # the profiles, an input, bind them


def test_a_profile_run_of_all_users_is_bound_to_the_user_order(bench, out, monkeypatch):
    """Without --max-users the user order still maps the link output's profiler inputs to public users and orders
    the shards: another order is refused on resume and on export, not given the old profiles."""
    profile_run(bench, out, max_users=None, shards=2, monkeypatch=monkeypatch)
    rel = datasets.user_order_path(DS, SPLIT)
    np.save(bench.root / rel, np.roll(np.load(bench.root / rel), 1), allow_pickle=False)
    fakes.register_files(bench.root, [rel])
    moved = data.Benchmark(bench.root, linked=bench.linked)
    with pytest.raises(InputError, match="other user_order"):
        shard_folder(moved, out, DS, SPLIT, profiles.profile_task(moved, DS, SPLIT, max_users=None, shard=(0, 2)),
                     backend="api", model=MODEL, options=settings.load(MODEL, "api"), max_users=None, shard=(0, 2),
                     attempts=2)
    with pytest.raises(InputError, match=r"another version of the benchmark than --data \(user_order of"):
        profiles.export(out, DS, SPLIT, bench=moved)


def test_description_of_a_profile_run(bench):
    found = runner.description(bench, DS, SPLIT, model=MODEL, backend="api", settings=settings.load(MODEL, "api"),
                               max_users=5, shard=(0, 1), attempts=3, task="profile")
    assert found["task"] == "profile" and "items" not in found
    assert list(found["inputs"]) == ["user_order", "profiles", "profiler_inputs", "prompt"]
    assert found["inputs"]["prompt"] == prompts.prompts_sha256("goodreads", "profile")
    assert "max_prompt_tokens" not in found and "token_estimate" not in found
    limited = settings.load(MODEL, "api", task="profile")
    found = runner.description(bench, DS, SPLIT, model=MODEL, backend="api", settings=limited, max_users=5,
                               shard=(0, 1), attempts=3, task="profile")
    assert (found["max_prompt_tokens"], found["token_estimate"]) == (100000, TOKEN_ESTIMATE)
    found = runner.description(bench, DS, SPLIT, model="org/m", backend="vllm", settings=settings.load(
        "org/m", "vllm", task="profile"), max_users=5, shard=(0, 1), attempts=3, task="profile")
    assert found["max_prompt_tokens"] == 100000 and "token_estimate" not in found


def test_export(bench, out, monkeypatch):
    sampled = bench.sample_users(DS, SPLIT, 5).tolist()
    profile_run(bench, out, shards=2, monkeypatch=monkeypatch, failing={sampled[1]})
    path = profiles.export(out, DS, SPLIT, bench=bench)
    assert path == out / DS / f"profiles-{SPLIT}.parquet"
    frame = ProfileSet(out).table(DS, SPLIT)
    users = [user for user in sampled if user != sampled[1]]
    assert frame.user_id.tolist() == users and list(frame.columns) == list(profiles.COLUMNS)
    assert frame.tags.tolist() == [["mystery", user[:6], "noir"] for user in users]
    assert frame.profile_text.tolist() == [f"Likes  {user[:6]}.\n[mystery, {user[:6]}, noir]" for user in users]
    assert set(frame.writer_model) == {MODEL}
    answer = f"Likes \u00a0{users[0][:6]}.\n[mystery, \"{users[0][:6]}\", \u200bnoir]"
    assert frame.profile_text[0] == parse.clean_profile_text(answer, frame.tags[0])
    sidecar = json.loads(path.with_suffix(".json").read_text())
    assert sidecar == {"writer_model": MODEL, "model_commit": None, "dataset": DS, "split": SPLIT, "max_users": 5,
                       "settings": {"backend": "api", "attempts": 2, "answer_after": "", "template": {},
                                    "sampling": {}, "request": {"temperature": 1.0}},
                       "prompt": prompts.prompts_sha256("goodreads", "profile"),
                       "profiler_inputs": bench.inputs(DS, SPLIT, task="profile", max_users=5)["profiler_inputs"],
                       "n_users": 5, "n_failed": 1, "n_fitted": 0, "fitted": {}, "version": profiles.__version__}
    reasoning = list(fileio.iter_jsonl(out / DS / SPLIT / "part-0-of-2" / store.REASONING))
    assert {row["reasoning"] for row in reasoning} == {"thinking"} and {row["model"] for row in reasoning} == {
        "fake/model"}
    with pytest.raises(InputError, match="profiles for 4 of 5 sampled users: profile again with more --attempts"):
        tasks.score_task(bench, DS, SPLIT, max_users=5, shard=(0, 1), linked=False, own_profiles=ProfileSet(out))


def test_export_needs_a_complete_profile_run(bench, out, monkeypatch):
    with pytest.raises(Incomplete, match="not started"):
        profiles.export(out, DS, SPLIT, bench=bench)
    install_api(monkeypatch, writer(bench))
    options = settings.load(MODEL, "api")
    task = profiles.profile_task(bench, DS, SPLIT, max_users=4, shard=(0, 2))
    run_task(bench, out, DS, SPLIT, task, lambda: ChatAPIBackend(MODEL, options), backend="api", model=MODEL,
             options=options, max_users=4, shard=(0, 2))
    with pytest.raises(Incomplete, match="shard 1/2 not started"):
        profiles.export(out, DS, SPLIT, bench=bench)
    other = profiles.profile_task(bench, DS, SPLIT, max_users=4, shard=(1, 2))
    folder = shard_folder(bench, out, DS, SPLIT, other, backend="api", model=MODEL, options=options, max_users=4,
                          shard=(1, 2))
    folder.add_session({"started": "now", "backend": "api", "model_path": MODEL})
    with pytest.raises(Incomplete, match=r"incomplete: 2 of 4 users still need a profile; rerun `textprefbench "
                                         r"profile` to finish"):
        profiles.export(out, DS, SPLIT, bench=bench)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_export_writes_only_to_private_folders(bench, tmp_path, monkeypatch):
    """In a clone of the repository, the Python runner and export refuse a run folder git does not ignore."""
    out = fakes.make_clone(tmp_path / "clone", ["/runs/"]) / "study"
    options = settings.load("stub", "stub", task="profile")
    with pytest.raises(InputError, match="not ignored by git"):
        task = profiles.profile_task(bench, DS, SPLIT, max_users=2, shard=(0, 1),
                                     max_prompt_tokens=options.max_prompt_tokens, count=estimate_tokens)
        run_task(bench, out, DS, SPLIT, task, lambda: pytest.fail("started"), backend="stub", model="stub",
                 options=options, max_users=2)
    with pytest.raises(InputError, match="not ignored by git"):
        profiles.export(out, DS, SPLIT, bench=bench)
    assert not out.exists()


def test_export_refuses_score_runs(bench, out):
    options = settings.load("stub", "stub")
    task = tasks.score_task(bench, DS, SPLIT, max_users=2, shard=(0, 1), linked=False, own_profiles=None)
    run_task(bench, out, DS, SPLIT, task, StubBackend, backend="stub", model="stub", options=options,
             max_users=2)
    with pytest.raises(InputError, match="holds a score run: export takes profile runs"):
        profiles.export(out, DS, SPLIT, bench=bench)


def test_own_profiles_end_to_end(bench, tmp_path, monkeypatch):
    """profile -> export -> run --profiles -> evaluate, and the leaderboard row names the writer."""
    profile_run(bench, tmp_path / "profiles", monkeypatch=monkeypatch)
    profile_run(bench, tmp_path / "profiles", monkeypatch=monkeypatch)  # complete: nothing asked again
    profiles.export(tmp_path / "profiles", DS, SPLIT, bench=bench)
    own = ProfileSet(tmp_path / "profiles")
    options = settings.load("stub", "stub")
    task = tasks.score_task(bench, DS, SPLIT, max_users=5, shard=(0, 1), linked=False, own_profiles=own)
    folder = run_task(bench, tmp_path / "scores", DS, SPLIT, task, StubBackend, backend="stub", model="stub",
                      options=options, max_users=5, own_profiles=own)
    text = dict(zip(own.table(DS, SPLIT).user_id, own.table(DS, SPLIT).profile_text))
    user, item = task.keys()[0]
    assert task.chat((user, item)) == prompts.scoring_chat(DS, text[user], bench.item_descriptions(DS)[item])
    run = json.loads((folder.folder / "run.json").read_text())
    assert run["profiles"] == "own" and run["inputs"]["profiles"] == "own:" + own.digest(DS, SPLIT)
    assert run["inputs"]["profiles_writer"] == MODEL
    found = results.evaluate(bench, tmp_path / "scores", SPLIT, [DS])
    assert found[DS]["n_users"] == 5 and found[DS]["unscored_pairs"] == 0
    entry = results.leaderboard_entry(bench, tmp_path / "scores", SPLIT)
    assert entry["settings"]["profiles"] == f"own, written by {MODEL}"
    requests = list(fileio.iter_jsonl(tmp_path / "profiles" / DS / SPLIT / "part-0-of-1" / store.ANSWERS))
    assert len(requests) == 5


def test_evaluate_refuses_profile_runs(bench, out, monkeypatch):
    profile_run(bench, out, max_users=2, monkeypatch=monkeypatch)
    with pytest.raises(InputError, match="holds a profile run"):
        results.evaluate(bench, out, SPLIT, [DS])


def write(path, frame, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path, **kw)


GOOD = pd.DataFrame({"user_id": ["u1", "u2"], "profile_text": ["likes a", "likes b"], "tags": [["a"], []],
                     "writer_model": ["me/m", "me/m"]})


def test_profile_set_of_any_folder(tmp_path):
    """Other columns (of any type) are left out of the table and its digest."""
    created = pd.to_datetime(["2026-01-01", "2026-01-02"]).as_unit("ms")
    write(tmp_path / DS / f"profiles-{SPLIT}.parquet", GOOD.assign(extra=[1, 2], created=created))
    found = ProfileSet(tmp_path)
    assert found.table(DS, SPLIT).astype(object).equals(GOOD.astype(object))
    assert found.writer_model(DS, SPLIT) == "me/m"
    write(tmp_path / "good" / DS / f"profiles-{SPLIT}.parquet", GOOD)
    assert found.digest(DS, SPLIT) == identity.table_digest(tmp_path / "good" / DS / f"profiles-{SPLIT}.parquet")
    other = tmp_path / "other"
    write(other / DS / f"profiles-{SPLIT}.parquet", GOOD.assign(extra=[1, 3]), compression="gzip", row_group_size=1)
    assert ProfileSet(other).digest(DS, SPLIT) == found.digest(DS, SPLIT)
    write(tmp_path / DS / f"profiles-{SPLIT}.parquet", GOOD.assign(tags=[["b"], []]))
    assert found.digest(DS, SPLIT) != ProfileSet(other).digest(DS, SPLIT)  # read again after a change


@pytest.mark.parametrize("frame, message", [
    (GOOD.drop(columns="tags"), "lacks the column tags"),
    (GOOD.assign(user_id=["u1", "u1"]), "its own user_id"),
    (GOOD.assign(profile_text=["likes a", " "]), "non-empty"),
    (GOOD.assign(writer_model=["me/m", "you/m"]), "one model"),
    (GOOD.assign(tags=["a", "b"]), "tags must be lists of text"),
    (GOOD.assign(tags=[["a"], None]), "without missing values"),
    (GOOD.assign(user_id=[1, 2]), "user_id must be text"),
    (GOOD.iloc[:0], "has no profiles"),
    # tags as the released rule writes them: no surrounding spaces, empty tags or repeats
    (GOOD.assign(tags=[[], ["a", " spaced "]]), r"1 of 2 tag lists do not follow the released tag rule \(first: row 1"),
    (GOOD.assign(tags=[["a", "a"], []]), "do not follow the released tag rule"),
    (GOOD.assign(tags=[["a", ""], []]), "do not follow the released tag rule"),
    (GOOD.assign(tags=[["a\u200b"], []]), "do not follow the released tag rule")])
def test_profile_set_refusals(tmp_path, frame, message):
    write(tmp_path / DS / f"profiles-{SPLIT}.parquet", frame)
    with pytest.raises(InputError, match=message):
        ProfileSet(tmp_path).table(DS, SPLIT)


def test_profile_set_refusals_quote_no_tags(tmp_path):
    """Tags may quote private text: a list against the tag rule is named by its row only."""
    write(tmp_path / DS / f"profiles-{SPLIT}.parquet", GOOD.assign(tags=[["MARKER", "MARKER"], []]))
    with pytest.raises(InputError) as raised:
        ProfileSet(tmp_path).table(DS, SPLIT)
    assert "first: row 0" in str(raised.value) and "MARKER" not in str(raised.value)


def test_profile_set_missing_files(tmp_path):
    with pytest.raises(InputError, match="is not a folder"):
        ProfileSet(tmp_path / "none")
    with pytest.raises(InputError, match=f"has no {DS}/profiles-{SPLIT}.parquet: write profiles"):
        ProfileSet(tmp_path).digest(DS, SPLIT)
    (tmp_path / DS / SPLIT / "part-0-of-1").mkdir(parents=True)
    with pytest.raises(InputError, match="yet: finish the profile run"):
        ProfileSet(tmp_path).table(DS, SPLIT)
    with pytest.raises(InputError, match="unknown split"):
        ProfileSet(tmp_path).table(DS, "validation")
    (tmp_path / DS / f"profiles-{SPLIT}.parquet").write_text("not parquet")
    with pytest.raises(InputError, match="is not a Parquet table"):
        ProfileSet(tmp_path).table(DS, SPLIT)


def test_export_refuses_a_run_without_any_profile(bench, out, monkeypatch):
    """No file ProfileSet would refuse: export fails when every user failed."""
    sampled = bench.sample_users(DS, SPLIT, 3).tolist()
    profile_run(bench, out, max_users=3, monkeypatch=monkeypatch, failing=set(sampled))
    with pytest.raises(InputError, match="no profile for any of 3 users"):
        profiles.export(out, DS, SPLIT, bench=bench)
    assert not profiles.profiles_path(out, DS, SPLIT).exists()


def test_export_names_answer_after_when_no_reply_reached_it(tmp_path):
    """Replies that stopped on their own but never reached the answer part point to answer_after, not to more
    attempts."""
    run = {"attempts": 1, "answer_after": "</think>"}
    rows = [{"user_id": user, "attempt": 1, "answer": None, "tags": None, "finish_reason": "stop"}
            for user in ("u1", "u2")]
    (tmp_path / store.ANSWERS).write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(InputError, match="no reply contains answer_after '</think>': set answer_after"):
        profiles.profile_frame({tmp_path: run}, ["u1", "u2"], tmp_path)
    rows[0]["answer"] = "A profile without a tag list."
    (tmp_path / store.ANSWERS).write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(InputError, match="no profile for any of 2 users"):
        profiles.profile_frame({tmp_path: run}, ["u1", "u2"], tmp_path)


def test_export_strips_the_answer_and_records_the_commit(bench, out, monkeypatch):
    """A reasoning writer's answer starts with blank lines after the marker: profile_text has none. A vLLM
    writer's weights commit is recorded."""
    install_api(monkeypatch, lambda kwargs: testing.fake_completion("<think>hmm</think>\n\n Likes noir.\n[noir, x]\n"))
    options = settings.load(MODEL, "api", overrides=['answer_after="</think>"'])
    task = profiles.profile_task(bench, DS, SPLIT, max_users=2, shard=(0, 1))
    folder = run_task(bench, out, DS, SPLIT, task, lambda: ChatAPIBackend(MODEL, options), backend="api",
                      model=MODEL, options=options, max_users=2)
    run = json.loads((folder.folder / "run.json").read_text())
    run["sessions"][0]["model_commit"] = "0123abcd"
    (folder.folder / "run.json").write_text(json.dumps(run))
    path = profiles.export(out, DS, SPLIT, bench=bench)
    assert ProfileSet(out).table(DS, SPLIT).profile_text.tolist() == ["Likes noir.\n[noir, x]"] * 2
    assert json.loads(path.with_suffix(".json").read_text())["model_commit"] == "0123abcd"


STRING_VIEW_FILE = Path(__file__).parent / "fixtures" / "profiles" / "string_view.parquet"  # GOOD, by pyarrow 27


def test_profile_set_reads_a_string_view_file(tmp_path):
    """Profiles written with text columns as string_view (pyarrow 27, as pandas 3 or Polars may write them) read in
    every supported pyarrow: older releases (at least up to 18.1) read such columns as string, newer ones as
    string_view."""
    write(tmp_path / "plain" / DS / f"profiles-{SPLIT}.parquet", GOOD)
    (tmp_path / "view" / DS).mkdir(parents=True)
    shutil.copyfile(STRING_VIEW_FILE, tmp_path / "view" / DS / f"profiles-{SPLIT}.parquet")
    found = ProfileSet(tmp_path / "view")
    assert found.table(DS, SPLIT).astype(object).equals(GOOD.astype(object))
    assert found.digest(DS, SPLIT) == ProfileSet(tmp_path / "plain").digest(DS, SPLIT)


def test_profile_set_reads_string_view_columns(tmp_path):
    path = tmp_path / DS / f"profiles-{SPLIT}.parquet"
    write(path, GOOD)
    plain = ProfileSet(tmp_path).digest(DS, SPLIT)
    other = tmp_path / "view"
    (other / DS).mkdir(parents=True)
    try:  # the input: string_view columns written by this pyarrow
        view = pa.Table.from_pandas(GOOD, preserve_index=False)
        view = view.cast(pa.schema([("user_id", pa.string_view()), ("profile_text", pa.string_view()),
                                    ("tags", pa.list_(pa.string_view())), ("writer_model", pa.string_view())]))
        pq.write_table(view, other / DS / f"profiles-{SPLIT}.parquet")
    except (AttributeError, pa.ArrowNotImplementedError) as error:
        pytest.skip(f"pyarrow {pa.__version__} cannot write string_view to Parquet ({error}); "
                    "test_profile_set_reads_a_string_view_file covers it")
    found = ProfileSet(other)
    assert found.table(DS, SPLIT).astype(object).equals(GOOD.astype(object))
    assert found.digest(DS, SPLIT) == plain and found.writer_model(DS, SPLIT) == "me/m"
