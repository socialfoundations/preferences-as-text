"""The score task on a fake download: keys, chats, linked item text, own profiles, and the run description."""
import json

import fakes
import pandas as pd
import pytest

from textprefbench import data, datasets, fileio, identity
from textprefbench.errors import InputError
from textprefbench.llm import runner, settings, tasks
from textprefbench.text import prompts

DS = "amazon_x"


@pytest.fixture(scope="module")
def bench(fake_benchmark):
    return data.Benchmark(fake_benchmark)


def test_keys_follow_the_shards_of_the_sample(bench):
    whole = tasks.score_task(bench, DS, "test", max_users=5, shard=(0, 1), linked=False, own_profiles=None)
    parts = [tasks.score_task(bench, DS, "test", max_users=5, shard=(n, 3), linked=False, own_profiles=None).keys()
             for n in range(3)]
    pairs = bench.pairs(DS, "test", max_users=5, shards=3)
    assert whole.keys() == list(zip(pairs.user_id, pairs.item_id))
    for n, keys in enumerate(parts):
        chosen = pairs[pairs.shard == n]
        assert keys == list(zip(chosen.user_id, chosen.item_id))
    assert sorted(sum(parts, [])) == sorted(whole.keys())
    assert (whole.name, whole.key_fields, whole.done_field) == ("score", ("user_id", "item_id"), "score")


def test_chats_are_the_scoring_prompts(bench):
    task = tasks.score_task(bench, DS, "train", max_users=None, shard=(0, 1), linked=False, own_profiles=None)
    profiles = bench.profiles(DS, "train").set_index("user_id").profile_text
    items = bench.item_descriptions(DS)
    for user, item in task.keys()[:20]:
        assert task.chat((user, item)) == prompts.scoring_chat(DS, profiles[user], items[item])


def test_linked_item_text(fake_benchmark_copy):
    root = fake_benchmark_copy
    linked = fakes.linked_dir(root)
    rel = datasets.table_path(DS, "item_text", "items")
    manifest_in = json.loads((root / data.MANIFEST_IN).read_text())
    manifest_in["files"][rel]["digest"] = identity.table_digest(linked / rel)
    fileio.write_json_atomic(root / data.MANIFEST_IN, manifest_in)
    datasets.register_files(root, [data.MANIFEST_IN])
    with pytest.raises(InputError, match="needs --linked DIR"):
        tasks.score_task(data.Benchmark(root), DS, "test", max_users=2, shard=(0, 1), linked=True, own_profiles=None)
    bench = data.Benchmark(root, linked=linked)
    task = tasks.score_task(bench, DS, "test", max_users=2, shard=(0, 1), linked=True, own_profiles=None)
    user, item = task.keys()[0]
    text = bench.item_text(DS)[item]
    assert task.chat((user, item))[1]["content"].split("\n\n")[1] == f"Product description:\n{text}"
    found = runner.description(bench, DS, "test", model="org/m", backend="vllm", settings=settings.load("m", "vllm"),
                               max_users=2, shard=(0, 1), attempts=5, linked=True)
    assert found["items"] == "linked text and reviews" and found["inputs"]["items"].startswith("linked:")


def test_explicit_pairs_and_the_item_text_of_a_dataset_directory(fake_benchmark_copy):
    """A dataset directory that holds item_text scores with it without a link output, on the pairs given."""
    root = fake_benchmark_copy
    rel = datasets.table_path(DS, "item_text", "items")
    datasets.write_dataset(root, DS, {("item_text", "items"): pd.read_parquet(fakes.linked_dir(root) / rel)})
    bench = data.Benchmark(root)
    found = bench.pairs(DS, "test", max_users=2)
    pairs = list(zip(found.user_id, found.item_id))[::-1][:3]
    task = tasks.score_task(bench, DS, "test", max_users=None, shard=(0, 1), linked=True, own_profiles=None,
                            pairs=pairs)
    assert task.keys() == [tuple(pair) for pair in pairs]
    user, item = pairs[0]
    text = bench.item_text(DS)[item]
    assert task.chat((user, item))[1]["content"].split("\n\n")[1] == f"Product description:\n{text}"
    with pytest.raises(InputError, match="explicit pairs takes one shard and no max_users"):
        tasks.score_task(bench, DS, "test", max_users=2, shard=(0, 1), linked=True, own_profiles=None, pairs=pairs)
    with pytest.raises(InputError, match="1 user without a profile in") as raised:  # counted, not named
        tasks.score_task(bench, DS, "test", max_users=None, shard=(0, 1), linked=True, own_profiles=None,
                         pairs=[("nobody", item)])
    assert "nobody" not in str(raised.value)


class Own:
    """A stand-in for llm.profiles.ProfileSet with profiles for some users."""

    def __init__(self, bench, users):
        frame = bench.profiles(DS, "test")
        self.frame = frame[frame.user_id.isin(users)].assign(profile_text="my own words", writer_model="me/writer")

    def table(self, dataset, split):
        return self.frame.reset_index(drop=True)

    def digest(self, dataset, split):
        return "tpb-table-v1:own"

    def writer_model(self, dataset, split):
        return "me/writer"


def test_own_profiles(bench):
    sampled = bench.sample_users(DS, "test", 3)
    own = Own(bench, sampled)
    task = tasks.score_task(bench, DS, "test", max_users=3, shard=(0, 1), linked=False, own_profiles=own)
    assert {task.chat(key)[1]["content"].split("\n")[1] for key in task.keys()} == {"my own words"}
    found = runner.description(bench, DS, "test", model="org/m", backend="vllm", settings=settings.load("m", "vllm"),
                               max_users=3, shard=(0, 1), attempts=5, own_profiles=own)
    assert found["profiles"] == "own" and found["inputs"]["profiles"] == "own:tpb-table-v1:own"
    assert found["inputs"]["profiles_writer"] == "me/writer"
    with pytest.raises(InputError, match="profiles for 2 of 3 sampled users: profile again with more --attempts "
                                         "into a new run folder, or lower --max-users"):
        tasks.score_task(bench, DS, "test", max_users=3, shard=(0, 1), linked=False, own_profiles=Own(bench,
                                                                                                      sampled[:2]))


def test_bad_shards_are_refused(bench):
    for shard in ((1, 1), (-1, 2)):
        with pytest.raises(InputError, match="0 <= i < n"):
            tasks.score_task(bench, DS, "test", max_users=2, shard=shard, linked=False, own_profiles=None)
    with pytest.raises(InputError, match="n can be at most the number of sampled users"):
        tasks.score_task(bench, DS, "test", max_users=2, shard=(0, 3), linked=False, own_profiles=None)


def test_description_keys(bench):
    options = settings.load("Qwen/Qwen3.5-122B-A10B", "vllm")
    found = runner.description(bench, DS, "test", model="/hub/models--Qwen--Qwen3.5-122B-A10B/snapshots/abc",
                               backend="vllm", settings=options, max_users=None, shard=(1, 4), attempts=5)
    assert list(found) == ["model", "dataset", "split", "max_users", "shard", "attempts", "items", "answer_after",
                           "template", "sampling", "scoring", "inputs", "inputs_sha256", "benchmark_revision",
                           "benchmark_manifest_sha256"]
    assert found["model"] == "models--Qwen--Qwen3.5-122B-A10B" and found["shard"] == "1/4"
    assert found["inputs"] == bench.inputs(DS, "test") and found["inputs_sha256"] == identity.inputs_sha256(
        found["inputs"])
    api = runner.description(bench, DS, "test", model="openai/gpt-6-luna", backend="api",
                             settings=settings.load("openai/gpt-6-luna", "api"), max_users=100, shard=(0, 1),
                             attempts=5)
    assert (api["model"], api["backend"], api["request"]) == ("openai/gpt-6-luna", "api",
                                                              {"temperature": 1.0, "seed": 0})
    with pytest.raises(InputError, match="attempts"):
        runner.description(bench, DS, "test", model="m", backend="vllm", settings=options, max_users=None,
                           shard=(0, 1), attempts=0)
    assert runner.planned_session("api", "openai/x", settings.load("x", "api")) == {"model_path": "openai/x"}
