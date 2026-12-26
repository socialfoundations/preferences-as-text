"""Tasks of the runner: score candidate pairs (here), or write profiles (`llm.profiles`).

A task names its keys in file and sampling order, renders the chat of a key on demand (a 600k-pair shard never holds
all prompts in memory), and turns a reply into the row that answers.jsonl keeps.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from textprefbench import datasets as layout
from textprefbench.errors import InputError, counted
from textprefbench.text import parse, prompts

if TYPE_CHECKING:
    from textprefbench.data import Benchmark
    from textprefbench.llm.backends import Backend, Chat, Reply
    from textprefbench.llm.profiles import ProfileSet
    from textprefbench.llm.settings import Settings

PAIR = ("user_id", "item_id")
NOUNS = {"score": "pair", "profile": "user"}  # what one key of a task is


@dataclass(frozen=True)
class Task:
    """A task from its parts: the keys in order, a chat renderer and a reply reader."""

    name: str  # "score" | "profile"
    key_fields: tuple[str, ...]  # ("user_id", "item_id") | ("user_id",)
    done_field: str  # the row field whose value ends a key's requests: "score" | "tags"
    key_list: Sequence[tuple[str, ...]]
    chat: Callable[[tuple[str, ...]], Chat]
    read: Callable[[Reply, Settings, Backend], tuple[dict, str | None]]

    def keys(self) -> list[tuple[str, ...]]:
        return list(self.key_list)

    def prepare(self, keys: Sequence[tuple[str, ...]]) -> None:
        """Do the work the chats of `keys` need once the backend has started (InputError if one cannot be made)."""


def check_shard(shard: tuple[int, int]) -> None:
    """InputError unless the shard is i/n with 0 <= i < n."""
    index, count = shard
    if not 0 <= index < count:
        raise InputError(f"shard {index}/{count}: use i/n with 0 <= i < n")


def score_task(bench: Benchmark, dataset: str, split: str, *, max_users: int | None, shard: tuple[int, int],
               linked: bool, own_profiles: ProfileSet | None, pairs: Sequence[tuple[str, str]] | None = None) -> Task:
    """The candidate pairs of one shard of the sampled users (file order), each asked as `prompts.scoring_chat`
    with the user's profile (published, or `own_profiles`) and the item's text (public description, or with
    `linked` the original text and reviews of `bench.linked`, or of a dataset directory that holds them).

    `pairs`: these (user_id, item_id) keys in this order instead of the sampled candidates (one shard, no
    `max_users`), e.g. a subset of the users of a dataset directory."""
    check_shard(shard)
    in_directory = layout.table_path(dataset, "item_text", "items") in bench.manifest["files"]
    if linked and bench.linked is None and not in_directory:
        raise InputError("linked item text needs --linked DIR, the output of `textprefbench link items`")
    keys = _pair_keys(bench, dataset, split, max_users, shard, pairs)
    profiles = bench.profiles(dataset, split, own=own_profiles)
    profile_text = dict(zip(profiles.user_id.tolist(), profiles.profile_text.tolist()))
    if own_profiles is not None:
        sampled = bench.sample_users(dataset, split, max_users)
        if (covered := sum(user in profile_text for user in sampled.tolist())) < len(sampled):
            raise InputError(f"profiles for {covered} of {len(sampled)} sampled users: profile again with more "
                             "--attempts into a new run folder, or lower --max-users")
    items = bench.item_text(dataset) if linked else bench.item_descriptions(dataset)
    item_text = dict(zip(items.index.tolist(), items.tolist()))
    if missing := len({user for user, _ in keys if user not in profile_text}):  # counted: ids may be a source's
        raise InputError(f"{dataset} ({split}): {counted(missing, 'user')} without a profile in {bench.root}: "
                         "download the dataset again (or, in a dataset directory, write the profiles of these users "
                         "first)")
    if missing := [item for _, item in keys if item not in item_text][:1]:
        raise InputError(f"{dataset}: item {missing[0]} has no item text: download the dataset again, or rebuild "
                         "the link output (or the dataset directory)")

    def render(key: tuple[str, ...]) -> Chat:
        user, item = key
        return prompts.scoring_chat(dataset, profile_text[user], item_text[item])

    return Task("score", PAIR, "score", keys, render, read_score)


def _pair_keys(bench: Benchmark, dataset: str, split: str, max_users: int | None, shard: tuple[int, int],
               pairs: Sequence[tuple[str, str]] | None) -> list[tuple[str, ...]]:
    """The keys of `score_task`: `pairs` as given, else the sampled candidate pairs of the shard."""
    if pairs is not None:
        if max_users is not None or shard[1] != 1:
            raise InputError("score_task with explicit pairs takes one shard and no max_users")
        return [tuple(pair) for pair in pairs]
    found = bench.pairs(dataset, split, max_users=max_users, shards=shard[1])
    found = found[found.shard == shard[0]]
    return list(zip(found.user_id.tolist(), found.item_id.tolist()))


def split_answer(reply: Reply, settings: Settings) -> tuple[str, str | None]:
    """(reasoning, answer) of a reply: the provider's content when it returns the reasoning apart, else the text after
    the last `settings.answer_after` marker (the API backend joins reasoning the provider split off back to the
    content when `answer_after` is set, so the last marker counts there too); a reply without text (a refused
    request) has no answer."""
    if reply.reasoning is not None:
        return reply.reasoning, reply.text
    if reply.text is None:
        return "", None
    return parse.split_reply(reply.text, settings.answer_after)


def reader(field: str, parse_answer: Callable[[str | None], object]) -> Callable[..., tuple[dict, str | None]]:
    """A task's reply reader: (answers.jsonl row without key and attempt, reasoning text) of a reply (`split_answer`).

    `field` is `parse_answer(answer)` only for a reply that stopped on its own (rule 2), else None. Reasoning tokens:
    the provider's count, else output tokens minus the answer's tokens.
    """
    def read(reply: Reply, settings: Settings, backend: Backend) -> tuple[dict, str | None]:
        reasoning, answer = split_answer(reply, settings)
        value = parse_answer(answer) if reply.finish_reason == "stop" else None
        return {field: value, "answer": answer, **usage(reply, answer, backend)}, reasoning

    return read


read_score = reader("score", parse.parse_score)


def usage(reply: Reply, answer: str | None, backend: Backend) -> dict:
    """finish_reason and the token counts of a reply row, in the runner's order."""
    reasoning_tokens = reply.reasoning_tokens
    if reasoning_tokens is None and reply.output_tokens is not None:
        answer_tokens = backend.count_tokens(answer)
        reasoning_tokens = None if answer_tokens is None else reply.output_tokens - answer_tokens
    return {"finish_reason": reply.finish_reason, "prompt_tokens": reply.prompt_tokens,
            "cached_tokens": reply.cached_tokens, "output_tokens": reply.output_tokens,
            "reasoning_tokens": reasoning_tokens}
