"""Requests, replies, the Backend protocol and the offline stub backend.

A backend takes requests (a key, its chat and the attempt number) and returns replies in any order. Transport
failures never become replies: a backend retries them or stops the run with RunStopped.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Protocol

from textprefbench.errors import InputError

Chat = list[dict[str, str]]
TOKEN_ESTIMATE = "utf8_bytes/4.4"  # how the api and stub backends count a prompt's tokens (`estimate_tokens`)


class ContextTooShort(InputError):
    """Prompts do not fit the engine's context: `summary` says by how much, `needed` is the max_model_len they
    need, and the message adds the settings to change."""

    def __init__(self, summary: str, advice: str, needed: int) -> None:
        super().__init__(f"{summary}: {advice}")
        self.summary, self.needed = summary, needed


@dataclass(frozen=True)
class Request:
    key: tuple[str, ...]  # (user_id, item_id) to score a pair, (user_id,) to write a profile
    chat: Chat
    attempt: int  # 1 for the first request of a key


@dataclass(frozen=True)
class Reply:
    key: tuple[str, ...]
    attempt: int
    text: str | None  # the visible content (vLLM: the whole decoded output, reasoning included)
    reasoning: str | None  # reasoning the provider returns apart from the content, else None
    finish_reason: str | None  # "stop", "length", ...; None only if a provider omits it (then no score)
    prompt_tokens: int | None
    cached_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None  # as the provider counts them; None: the task computes them (vLLM)
    model: str | None  # the model the provider says answered (API), else None


class Backend(Protocol):
    name: str  # "vllm" | "api" | "stub"
    queue_limit: int  # requests kept submitted at once
    # A backend may also have `planned`: the session fields of `runner.planned_session` it starts with (the model,
    # and for vLLM the engine seed and options), which the runner compares with the run folder's. The stub has none:
    # it loads no model.

    def start(self) -> dict:
        """Load the model or check the endpoint; return the session fields it adds to run.json."""
        ...

    def preflight(self, chats: Iterator[Chat]) -> None:
        """Refuse (InputError) prompts the backend cannot take, before the first request. `chats` are rendered on
        demand and can be read only once (no len, no second pass)."""
        ...

    def submit(self, requests: Sequence[Request]) -> None: ...

    def poll(self) -> list[Reply]:
        """The replies finished since the last call; blocks until there is one or nothing is left to do."""
        ...

    def pending(self) -> int:
        """Requests submitted and not yet returned by poll."""
        ...

    def count_tokens(self, text: str | None) -> int | None: ...

    def prompt_tokens(self, chat: Chat, limit: int | None = None) -> int:
        """The tokens of the chat as the model reads it; with `limit`, an upper bound may come back instead when it
        is at most `limit`. Profile runs fit their prompts to `max_prompt_tokens` with it."""
        ...

    def close(self) -> None: ...


def estimate_tokens(chat: Chat, limit: int | None = None) -> int:
    """TOKEN_ESTIMATE: the UTF-8 bytes of the messages' contents divided by 4.4, rounded up (`limit` is not needed).
    4.4 is the median bytes per Qwen3 token of the benchmark's longest profiler prompts (3.3 to 4.8), so a limit of
    100,000 shortens about as many users as with that tokenizer; the same for every model."""
    return -(-sum(len(message["content"].encode()) for message in chat) * 5 // 22)


def stub_answer(chat: Chat) -> str:
    """The canned answer of the benchmark's `text_llm.py --stub`: a score from the SHA-256 of the user message."""
    return f"[[{hashlib.sha256(chat[-1]['content'].encode()).digest()[0] % 11}]]"


class StubBackend:
    """Offline, deterministic replies (`stub_answer`), finished with "stop" and zero token counts: for trying the
    commands and testing the run store without a model."""

    name = "stub"
    queue_limit = 256

    def __init__(self) -> None:
        self._queue: list[Request] = []

    def start(self) -> dict:
        return {}

    def preflight(self, chats: Iterable[Chat]) -> None:
        return None

    def submit(self, requests: Sequence[Request]) -> None:
        self._queue += requests

    def poll(self) -> list[Reply]:
        done, self._queue = self._queue, []
        return [Reply(key=request.key, attempt=request.attempt, text=stub_answer(request.chat), reasoning=None,
                      finish_reason="stop", prompt_tokens=0, cached_tokens=0, output_tokens=0, reasoning_tokens=0,
                      model=None) for request in done]

    def pending(self) -> int:
        return len(self._queue)

    def count_tokens(self, text: str | None) -> int | None:
        return 0

    def prompt_tokens(self, chat: Chat, limit: int | None = None) -> int:
        return estimate_tokens(chat)

    def close(self) -> None:
        self._queue = []
