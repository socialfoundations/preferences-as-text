"""Stand-ins for llm_api_client, shared with the paper's tests: `FakeAPIClient` and `fake_completion`."""
from __future__ import annotations

import hashlib
import logging
import threading
from collections.abc import Callable
from types import SimpleNamespace


class FakeAPIClient:
    """A stand-in for `llm_api_client.APIClient` with the surface the API backend uses.

    `make_requests` calls `self.api_call(**request)` for each request, as the real client does, so a backend that wraps
    `api_call` with `functools.partial` reaches `replies` with the wrapped kwargs too. `replies(kwargs)` returns a
    response (see `fake_completion`) or None; None or an exception is a failed request (None in the result). Each call
    counts as one the API backend's HTTP client sent (`api._CALL`), whose finish reason is that of the response's
    `model_dump()`. Like the real client it logs each request dict at
    DEBUG and appends to `history` one dict per request: the request, the response as `model_dump()`, its `content` and
    `created_at` (all None for a failed request). Records: `requests` (every request dict, in call order) and `calls`
    (the arguments of each make_requests call).
    """

    def __init__(self, replies: Callable[[dict], object | None]) -> None:
        self.replies = replies
        self.api_call = self._call
        self.requests: list[dict] = []
        self.calls: list[dict] = []
        self._history: list[dict] = []
        self._lock = threading.Lock()
        self._logger = logging.getLogger("llm_api_client.api_client")

    @property
    def history(self) -> list[dict]:
        return self._history

    def make_requests(self, requests: list[dict], *, max_workers: int | None = None, sanitize: bool = True,
                      timeout: float | None = None) -> list[object | None]:
        with self._lock:
            self.calls.append({"n": len(requests), "max_workers": max_workers, "sanitize": sanitize,
                               "timeout": timeout})
            self.requests += [dict(request) for request in requests]
        responses = []
        for request in requests:
            self._logger.debug("API Request - Model: %s; Parameters: %s", request.get("model"), request)
            try:
                response = self.api_call(**request)
            except Exception as error:
                self._logger.error("Request generated an exception: %s", error)
                response = None
            responses.append(response)
        with self._lock:
            self._history += [_history_entry(request, response) for request, response in zip(requests, responses)]
        return responses

    def _call(self, **kwargs) -> object | None:
        from textprefbench.llm import api

        api._CALL.sent = True  # as the real client sends the request through the HTTP client of the API backend
        response = self.replies(kwargs)
        if hasattr(response, "model_dump"):  # as that HTTP client reads the finish reason of the response body
            api._CALL.finish = api._native_finish(response.model_dump())
        return response


def _history_entry(request: dict, response) -> dict:
    """What `APIClient` keeps of one request: the response as `model_dump()`, its content and creation time."""
    from datetime import datetime

    from textprefbench.llm import api

    if isinstance(response, api._Outcome):  # what the API backend's api_call returns
        response = response.response
    if not response:
        return {"request": request, "response": None, "content": None, "created_at": None}
    dumped = getattr(response, "model_dump", lambda: response.__dict__)()
    choices = getattr(response, "choices", None)
    return {"request": request, "response": dumped, "content": choices[0].message.content if choices else None,
            "created_at": datetime.fromtimestamp(dumped["created"]).strftime("%Y-%m-%d %H:%M:%S")}


class _Response(SimpleNamespace):
    def model_dump(self) -> dict:
        return _dump(self)


def _dump(value):
    if isinstance(value, SimpleNamespace):
        return {key: _dump(item) for key, item in vars(value).items()}
    if isinstance(value, list):
        return [_dump(item) for item in value]
    return value


def fake_completion(content: str | None, *, reasoning: str | None = None, finish_reason: str | None = "stop",
                    prompt_tokens: int = 10, cached_tokens: int | None = None, completion_tokens: int = 5,
                    reasoning_tokens: int | None = None, model: str = "fake/model") -> _Response:
    """A Chat Completions response shaped like LiteLLM's: `choices[0].message.content` (and `reasoning_content` when
    `reasoning` is given), `choices[0].finish_reason`, `usage` with the token details, and `model`."""
    message = _Response(role="assistant", content=content)
    if reasoning is not None:
        message.reasoning_content = reasoning
    usage = _Response(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                      total_tokens=prompt_tokens + completion_tokens,
                      prompt_tokens_details=None if cached_tokens is None else _Response(cached_tokens=cached_tokens),
                      completion_tokens_details=(None if reasoning_tokens is None
                                                 else _Response(reasoning_tokens=reasoning_tokens)))
    return _Response(id="fake-" + hashlib.sha256(repr((content, reasoning)).encode()).hexdigest()[:12],
                     model=model, created=0, object="chat.completion", usage=usage,
                     choices=[_Response(index=0, message=message, finish_reason=finish_reason)])
