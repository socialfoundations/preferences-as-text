import functools
import json
import logging
import re
import shutil
import subprocess
import sys

import fakes
import numpy as np
import pandas as pd
import pytest

from textprefbench import fileio, testing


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
    one, two = (fakes.make_raw_sources(tmp_path / name, first) for name in ("raw1", "raw2"))
    names = sorted(p.relative_to(one).as_posix() for p in one.rglob("*.jsonl"))
    assert names and all((one / name).read_bytes() == (two / name).read_bytes() for name in names)
    # link tests rely on a pool that holds items outside the public items, as the real one does
    order = np.load(first / "linking/keys/goodreads_x/item_order.npy")
    assert len(order) > len(pd.read_parquet(first / "data/core/goodreads_x/items/items.parquet"))


@pytest.mark.benchmark
def test_raw_sources_rebuild_with_the_benchmark_linking_code(benchmark_root, tmp_path):
    """The linking code of the real download, run in a subprocess on a fake download and its upstream files: its own
    checks (SHA-256, line indexes, pool bitmaps and counts, history membership) pass, and every table of the fake
    link output it builds (item_metadata and item_text too; not the placeholder profiler_inputs) is its own."""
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


# --- FakeEngine --------------------------------------------------------------------------------------------------


def chat(text):
    return [{"role": "system", "content": "be brief"}, {"role": "user", "content": text}]


def drain(engine):
    """The finished outputs, as the runner loop keeps them."""
    outputs = []
    while engine.llm_engine.has_unfinished_requests():
        outputs += [output for output in engine.llm_engine.step() if output.finished]
    return outputs


def test_engine_requests():
    """Ids with a suffix, two steps per request, the last queued first, `max_num_seqs`, a request enqueued while the
    engine runs, and an exception of `replies` leaving step()."""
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

    failing = fakes.FakeEngine(lambda messages, n: (_ for _ in ()).throw(RuntimeError("GPU lost")))
    failing.enqueue_chat([chat("a")], None)
    [started] = failing.llm_engine.step()
    assert not started.finished
    with pytest.raises(RuntimeError, match="GPU lost"):
        failing.llm_engine.step()


def test_engine_model_config_tokenizer_and_long_prompts():
    engine = fakes.FakeEngine(lambda messages, n: ("x", "stop"), max_model_len=42)
    assert engine.model_config.max_model_len == 42 and engine.model_config.hf_config._commit_hash is None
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
    # transformers 5 returns a BatchEncoding by default: len() counts its keys, so code must read input_ids
    long = [{"role": "user", "content": "word " * 40}]
    encoding = tokenizer.apply_chat_template(long)
    assert sorted(encoding) == ["attention_mask", "input_ids"] and len(encoding) == 2
    assert len(encoding["input_ids"]) == 43 and encoding["attention_mask"] == [1] * 43
    with pytest.raises(ValueError, match="length 43\\) is longer than the maximum model length of 42"):
        engine.enqueue_chat([chat("short"), long], None)  # the engine counts tokens, not keys; the whole batch
    assert not engine.has_unfinished_requests() and engine.submitted == []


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
