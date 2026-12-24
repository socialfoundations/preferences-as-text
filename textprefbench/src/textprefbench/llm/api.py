"""The Chat Completions backend: any endpoint LiteLLM reaches, through llm_api_client ([api] extra).

Worker threads send one request per call, so a slow reply holds up no other, and each call is bounded by the
timeout. One call is one request: LiteLLM and the OpenAI client are told to make no retries (`ONCE`), and the settings
refuse fallbacks, so that --max-requests and the confirmation count every request sent. The endpoint and the key are
bound to the client's call function, so they never enter a request dict or the client's history; log lines of
LiteLLM, the client and the HTTP libraries that quote the key (tracebacks included) show *** instead, for the rest of
the process (a call still in flight, or LiteLLM's own background logging, may log after `close`). The client logs
nothing, and what those libraries log on the threads of a call is withheld (`redaction.withhold`): an error of the
endpoint, or a debug line, may quote the prompt or the reply.

Three outcomes of a call:
- a reply (the response has a choice); it is scored only if it ended on its own (`finish_reason`);
- a refusal: the endpoint answered with an error about this request (the prompt exceeds the model's context, a content
  policy, or another 4xx not in FAILURE_STATUSES). It becomes a Reply with finish_reason "error" and no text: it uses an
  attempt and gives no score or profile, so a prompt the endpoint always refuses cannot stop a run. A refusal that may
  come from the settings (any 4xx but the first two kinds) is held back until a later request with the same settings
  (first attempts, or attempts with retry_request) gets a reply, or until nothing else is left to send;
  `max_consecutive_failures` distinct requests of one kind held back with no reply of that kind in between stop the run
  (a parameter the endpoint refuses, or an endpoint that refuses everything from some point on) and write nothing;
- a transport failure (no response, a response that cannot be read, a 5xx, the key, the model or the rate limit): no
  row and no attempt; the request is sent once more after RETRY_DELAY_S. A second failure of one request, or
  `max_consecutive_failures` failures in a row, stops sending.
After a stop, once the requests in flight are back and returned, `poll` raises RunStopped naming the last error
(class and HTTP status, never its message, which may quote the key), and a rerun resumes.
"""
from __future__ import annotations

import collections
import functools
import heapq
import itertools
import json
import logging
import os
import re
import sys
import threading
import time
import weakref
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple
from urllib.parse import urlsplit

from textprefbench.errors import InputError, RunStopped, check_int, check_number, counted, require
from textprefbench.llm import redaction
from textprefbench.llm.backends import Chat, Reply, Request, estimate_tokens

if TYPE_CHECKING:
    from textprefbench.llm.settings import Settings

RETRY_DELAY_S = 10.0  # wait before a request that failed is sent again
QUEUE_PER_WORKER = 4  # requests kept submitted per worker thread (plus room for the refusals held back)
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")  # the hosts --base-url may reach over plain http
POLL_WAIT_S = 1.0  # longest wait of `poll` between checks
API_KEY_ENV = "TEXTPREFBENCH_API_KEY"  # the variable read for the key of a --base-url endpoint
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Errors of a call about the request itself, whatever the settings (LiteLLM's classes; HTTP 413: payload too large).
REFUSALS = ("ContextWindowExceededError", "ContentPolicyViolationError")
REFUSAL_STATUSES = (413,)
# 4xx errors that every request would get as well (key, budget, model or URL, timeout, conflict, rate limit, a
# parameter LiteLLM refuses itself, an unknown provider): transport failures, never refusals.
FAILURE_STATUSES = (401, 402, 403, 404, 408, 409, 429)
FAILURES = ("UnsupportedParamsError", "LiteLLMUnknownProvider", "UnsupportedEndpointError",
            "EndpointNotSupportedByModelError", "PaymentRequiredError", "BudgetExceededError", "AuthenticationError",
            "PermissionDeniedError", "NotFoundError", "RateLimitError", "Timeout", "APITimeoutError",
            "APIConnectionError")
ERROR = "error"  # the finish_reason of a refused request
# Bound to every call: LiteLLM's retries (num_retries) and the OpenAI client's (max_retries) would send a failed
# request again within the call, past --max-requests.
ONCE = {"max_retries": 0, "num_retries": 0}
# Finish reasons of a reply that ended on its own, as providers write them (LiteLLM maps them to "stop"; it also maps
# a missing or null one, "error" and others to "stop", which give no score here: a missing or null one only in an
# OpenAI-shaped body, the only one whose reason is read as sent).
NATURAL_FINISH = ("stop", "end_turn", "stop_sequence", "STOP", "STOP_SEQUENCE", "COMPLETE", "eos", "eos_token")
_UNREAD = object()  # the finish reason of a response body that was not read
_BODY = threading.local()  # .finish: the finish reason in the body of the response of this thread's call
_SILENT = logging.Logger("textprefbench.llm.api.client")  # the client's logger: it would log errors with the prompt
_SILENT.disabled = True


def check_base_url(base_url: str) -> str:
    """The endpoint "scheme://host[:port]" of an API root such as https://host/v1. The root must name a host, hold
    no credentials, query or fragment, and use https unless the host is local (the checks of the benchmark's
    text_llm.py)."""
    try:
        url = urlsplit(base_url)
        url.port  # a malformed port raises here
    except (TypeError, ValueError, AttributeError):
        raise InputError("--base-url: give the API root, e.g. https://host/v1") from None
    if not url.hostname or url.username or url.password or url.query or url.fragment:
        raise InputError("--base-url: provide the API base URL without credentials, query or fragment")
    if url.scheme != "https" and not (url.scheme == "http" and url.hostname in LOCAL_HOSTS):
        raise InputError("--base-url: use HTTPS, or HTTP on a local server (localhost, 127.0.0.1, ::1)")
    return f"{url.scheme}://{url.netloc}"


def check_api_key_env(base_url: str | None, api_key_env: str) -> None:
    """Refuse --api-key-env without --base-url, where LiteLLM reads the provider's own key variable."""
    if base_url is None and api_key_env != API_KEY_ENV:
        raise InputError("--api-key-env applies with --base-url; without it LiteLLM reads the provider's own key "
                         "variable (e.g. OPENAI_API_KEY)")


def to_reply(request: Request, response, answer_after: str = "", raw_finish=_UNREAD) -> Reply | None:
    """The Reply of a Chat Completions response (LiteLLM's shape); None if it holds no choice (a failure).

    Its finish_reason is LiteLLM's, unless LiteLLM made "stop" of another reason: then the provider's own, from
    `raw_finish` (the response body's: None if missing) or else from LiteLLM's record of it (`_finish`).

    The content and the reasoning the provider returns apart (`reasoning_content`) are kept only as text; token
    counts only as integers. With `answer_after` (a model that writes an end-of-reasoning marker), the reasoning is
    joined back to the content at the marker: LiteLLM, and server-side reasoning parsers, split `<think>...</think>`
    content at the FIRST marker, while the answer is the text after the last one (`parse.split_reply`), so the task
    splits the whole output itself, as for vLLM.
    """
    try:
        choice = response.choices[0]
        message = choice.message
    except (AttributeError, IndexError, KeyError, TypeError):
        return None
    usage = getattr(response, "usage", None)
    text, reasoning = _text(getattr(message, "content", None)), _text(getattr(message, "reasoning_content", None))
    if answer_after and reasoning is not None:
        text, reasoning = reasoning if text is None else reasoning + answer_after + text, None
    return Reply(key=request.key, attempt=request.attempt, text=text, reasoning=reasoning,
                 finish_reason=_finish(choice, raw_finish),
                 prompt_tokens=_count(usage, "prompt_tokens"),
                 cached_tokens=_count(getattr(usage, "prompt_tokens_details", None), "cached_tokens"),
                 output_tokens=_count(usage, "completion_tokens"),
                 reasoning_tokens=_count(getattr(usage, "completion_tokens_details", None), "reasoning_tokens"),
                 model=_text(getattr(response, "model", None)))


def _finish(choice, raw):
    """The finish reason of a choice: "stop" only if the provider's own reason is a natural end (NATURAL_FINISH)."""
    mapped = _text(getattr(choice, "finish_reason", None))
    if raw is _UNREAD:
        fields = getattr(choice, "provider_specific_fields", None)
        raw = fields.get("native_finish_reason", mapped) if isinstance(fields, dict) else mapped
    if mapped == "stop" and raw not in NATURAL_FINISH:
        return _text(raw)
    return mapped


def _keep_finish(details) -> None:
    """LiteLLM's `logger_fn`, bound to every call: after the call, keeps in `_BODY` the finish reason of the first
    choice of an OpenAI-shaped response body as sent (None if missing), before LiteLLM maps it."""
    if not isinstance(details, dict) or details.get("log_event_type") != "post_api_call":
        return
    body = details.get("original_response")
    try:
        choice = (json.loads(body) if isinstance(body, (str, bytes)) else body)["choices"][0]
        _BODY.finish = choice.get("finish_reason")
    except Exception:  # not that shape: LiteLLM's record of the reason is used
        pass


def _text(value) -> str | None:
    return value if isinstance(value, str) else None


def _count(owner, name: str) -> int | None:
    value = getattr(owner, name, None)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


class _Quiet(logging.Filter):
    """Drops the records that a closed backend's own threads (its workers, and the client's threads running its
    calls) log while some of its calls are still out: once a run stops (a signal, an error), their replies are
    dropped, and LiteLLM would log each failure of those calls. Records of other threads, such as those of another
    backend or of LiteLLM's own background threads, are kept. The `textprefbench` command does not wait for those
    calls (`calls_out`)."""

    def __init__(self) -> None:
        super().__init__()
        self.closed: weakref.WeakSet[ChatAPIBackend] = weakref.WeakSet()

    def filter(self, record: logging.LogRecord) -> bool:
        return not any(backend.silences(record.thread) for backend in list(self.closed))


_QUIET = _Quiet()
_LIVE: weakref.WeakSet[ChatAPIBackend] = weakref.WeakSet()  # every started backend


def _private(thread: int | None) -> bool:
    """Whether the records of `thread` may quote a prompt or a reply (`redaction.withhold`): it is a worker of a
    started backend or runs one of its calls, or it is not the main thread while the client counts a prompt's tokens.
    """
    return any(thread in backend._threads or (backend._counts and thread != threading.main_thread().ident)
               for backend in list(_LIVE))


def calls_out() -> bool:
    """Whether a closed backend of this process still has calls out. The client runs each call on a thread that the
    interpreter joins at exit, so such a call holds up the exit until it returns (up to the timeout of a call)."""
    return any(backend.in_flight_after_close() for backend in list(_QUIET.closed))


class _Failure(NamedTuple):
    """A failed call: the error's class name (or what happened), its HTTP status, and the outcome."""

    name: str
    status: int | None
    outcome: str  # "refused" | "maybe" | "failed"

    def __str__(self) -> str:
        return self.name if self.status is None else f"{self.name}, HTTP {self.status}"


def _error(error: BaseException) -> _Failure:
    """The _Failure of a call that raised: outcome "refused" (about this request), "maybe" (a 4xx that may come from
    the settings as well) or "failed" (a transport failure). Never the message: it may quote the key."""
    status = _count(error, "status_code")
    if status is None:
        status = _count(getattr(error, "response", None), "status_code")
    names = {kind.__name__ for kind in type(error).__mro__}
    if names & set(REFUSALS) or status in REFUSAL_STATUSES:
        outcome = "refused"
    elif names & set(FAILURES) or status is None or not 400 <= status < 500 or status in FAILURE_STATUSES:
        outcome = "failed"
    else:
        outcome = "maybe"
    return _Failure(type(error).__name__, status, outcome)


class ChatAPIBackend:
    """Asks a Chat Completions endpoint; `start()` makes the client and its worker threads.

    `model` is a LiteLLM model id (`openai/<name>` for an OpenAI-compatible `base_url`). With `base_url`, the key is
    read from `$<api_key_env>` ("EMPTY" if unset, so that LiteLLM never sends another provider's key from the
    environment to that host); without it, LiteLLM uses the provider's own endpoint and key variables.
    `call_kwargs` replaces both (e.g. a gateway's client object). Each request is `{"model", "messages",
    **settings.request}`, with `settings.retry_request` merged over it from the second attempt on, and is sent as
    configured: no parameter is dropped and no prompt cut. `max_requests` bounds the calls of this backend, failed
    ones included.

    `queue_limit` leaves room for the refusals held back (fewer than `max_consecutive_failures` of each kind), so
    that they never fill the queue while the runner has requests to send.
    """

    name = "api"

    def __init__(self, model: str, settings: Settings, *, base_url: str | None = None,
                 api_key_env: str = API_KEY_ENV, call_kwargs: dict | None = None, max_rpm: int = 500,
                 max_tpm: int = 2_000_000, workers: int = 16, timeout_s: float = 600,
                 max_requests: int | None = None, max_consecutive_failures: int = 20) -> None:
        if not isinstance(model, str) or not model.strip():
            raise InputError("the api backend needs --model, a LiteLLM model id such as openai/<name>")
        if base_url is not None and call_kwargs is not None:
            raise InputError("give the endpoint as base_url or in call_kwargs, not both")
        if not isinstance(api_key_env, str) or not _ENV_NAME.fullmatch(api_key_env):
            raise InputError(f"--api-key-env must name an environment variable, not {api_key_env!r}")
        check_api_key_env(base_url, api_key_env)
        # as Python numbers, which the session in run.json records
        max_rpm, max_tpm, workers, max_consecutive_failures = (check_int(value, name, minimum=1) for name, value in (
            ("--max-rpm", max_rpm), ("--max-tpm", max_tpm), ("--workers", workers),
            ("max_consecutive_failures", max_consecutive_failures)))
        timeout_s = check_number(timeout_s, "--timeout")
        if max_requests is not None:
            max_requests = check_int(max_requests, "--max-requests", minimum=1)
        self.endpoint = None if base_url is None else check_base_url(base_url)
        self.model, self.settings, self.base_url, self.api_key_env = model, settings, base_url, api_key_env
        self.call_kwargs = None if call_kwargs is None else dict(call_kwargs)
        self.max_rpm, self.max_tpm, self.workers, self.timeout_s = max_rpm, max_tpm, workers, timeout_s
        self.max_requests, self.max_consecutive_failures = max_requests, max_consecutive_failures
        self.queue_limit = QUEUE_PER_WORKER * workers + 2 * max_consecutive_failures
        self._client: Any = None  # llm_api_client.APIClient once started
        self._lock = threading.Condition()
        self._ready: collections.deque[Request] = collections.deque()  # to send now, in submit order
        self._delayed: list[tuple[float, int, Request]] = []  # heap of (when to send again, order, request)
        self._order = itertools.count()
        self._replies: list[Reply] = []  # back from the endpoint, not yet returned by poll
        self._pending = self._in_flight = self._sent = self._in_a_row = 0
        self._failed: set[tuple[tuple[str, ...], int]] = set()  # (key, attempt) of requests whose last call failed
        self._held: list[tuple[bool, Reply]] = []  # refusals that may come from the settings: (retry kind, reply)
        # request kind (False: first attempts, True: retry_request) -> keys refused since the last reply of that kind
        self._refused: dict[bool, set[tuple[str, ...]]] = {}
        self._errors: dict[int, _Failure] = {}  # id(messages) -> error of a call in flight
        self._finishes: dict[int, object] = {}  # id(messages) -> finish reason in the response body (`_keep_finish`)
        self._errors_lock = threading.Lock()
        # Threads that may log about this backend's calls: {thread ident: number of calls or workers it runs}
        self._threads: collections.Counter[int] = collections.Counter()
        self._call_threads: dict[int, int] = {}  # id(messages) -> ident of the client thread running that call
        self._counts = 0  # token counts of the client running (`_counting`)
        self._stopped: str | None = None  # why no further request is sent
        self._closed = False

    def start(self) -> dict:
        """Make the client (one rate limit for all workers) and start the workers; the session fields: the endpoint
        (None: the provider's own, or one in call_kwargs) and the client's limits.

        Sets LITELLM_LOCAL_MODEL_COST_MAP=True unless it is set, so that importing LiteLLM fetches no cost map from the
        network; refuses to bind a key while `litellm.set_verbose` is on (it prints every call, key included, to
        stdout), or a key holding white space or control characters (LiteLLM may log it escaped, past the redaction);
        takes the client's usage tracker off LiteLLM's callbacks (it keeps every response and logs its text) and
        silences the client's logger (it logs failed calls with the endpoint's error, which may quote the prompt; the
        backend reports each failure itself). It also sets `litellm.suppress_debug_info`, for the rest of the
        process: LiteLLM would print a help banner to stdout for every failed call.
        """
        if self._client is not None:
            raise RuntimeError("ChatAPIBackend.start() was called twice")
        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        module = require("llm_api_client", "api")
        if (litellm := sys.modules.get("litellm")) is not None:
            litellm.suppress_debug_info = True
        bound = self._call_kwargs()
        if isinstance(key := bound.get("api_key"), str) and key != "EMPTY":
            if not key.isprintable() or any(character.isspace() for character in key):
                where = "the api_key in call_kwargs" if self.call_kwargs is not None else f"${self.api_key_env}"
                raise InputError(f"{where} holds white space or control characters")
        if getattr(litellm, "set_verbose", False) is True:
            raise InputError("litellm.set_verbose prints every call, API key included, to stdout: turn it off "
                             "(LITELLM_LOG=DEBUG logs calls without the key)")
        redaction.redact(*redaction.secrets(bound))
        self._check_model(bound)
        client = module.APIClient(max_requests_per_minute=self.max_rpm, max_tokens_per_minute=self.max_tpm,
                                  max_workers=1, max_delay_seconds=self.timeout_s)
        redaction.untrack(client)
        if hasattr(client, "_logger"):
            client._logger = _SILENT
        if callable(count := getattr(client, "count_messages_tokens", None)):
            client.count_messages_tokens = self._counting(count)
        _LIVE.add(self)
        redaction.withhold(_private)
        client.api_call = self._recording(functools.partial(client.api_call, **bound, logger_fn=_keep_finish))
        self._client = client
        for number in range(self.workers):
            threading.Thread(target=self._work, name=f"textprefbench-api-{number}", daemon=True).start()
        return {"endpoint": self.endpoint, "client": {"max_rpm": self.max_rpm, "max_tpm": self.max_tpm,
                                                      "workers": self.workers, "timeout_s": self.timeout_s}}

    def _check_model(self, bound: dict) -> None:
        """InputError if LiteLLM cannot tell which provider serves the model (an id without a provider prefix, such
        as my-model for openai/my-model). Every call would then fail before anything is sent, with an HTTP 400 that
        reads as a refusal of the endpoint. Other errors of LiteLLM's provider lookup are left to the calls."""
        resolve = getattr(sys.modules.get("litellm"), "get_llm_provider", None)
        if not callable(resolve):
            return
        given = {**self.settings.request, **bound}
        try:
            resolve(model=self.model, custom_llm_provider=given.get("custom_llm_provider"),
                    api_base=given.get("api_base") or given.get("base_url"))
        except Exception as error:
            if "LLM Provider NOT provided" not in str(error):
                return
            where = " for an OpenAI-compatible --base-url" if self.base_url is not None else ""
            raise InputError(f"LiteLLM cannot tell which provider serves --model {self.model}: give the provider "
                             f"as a prefix, e.g. openai/{self.model}{where}") from None

    def preflight(self, chats: Iterable[Chat]) -> None:
        """Nothing to check: the endpoint's tokenizer is unknown here, and a prompt it refuses settles as a reply
        without text."""
        return None

    def submit(self, requests: Sequence[Request]) -> None:
        """Queue requests for the workers (after a stop they stay queued, and `poll` reports the stop)."""
        if self._client is None:
            raise RuntimeError("ChatAPIBackend.start() must make the client first")
        with self._lock:
            self._ready.extend(requests)
            self._pending += len(requests)
            self._lock.notify_all()

    def poll(self) -> list[Reply]:
        """The replies back since the last call, waiting for one; [] when nothing is pending. RunStopped once sending
        has stopped and every reply of the requests in flight has been returned."""
        with self._lock:
            while not self._replies:
                if not self._pending:
                    return []
                if self._stopped is not None and not self._in_flight:
                    raise RunStopped(self._stopped)
                if self._held and not (self._ready or self._delayed or self._in_flight):
                    self._release(None)  # nothing else to send: these requests are refused for what they hold
                    break
                self._lock.wait(POLL_WAIT_S)
            replies, self._replies = self._replies, []
            self._pending -= len(replies)
            return replies

    def pending(self) -> int:
        with self._lock:
            return self._pending

    def count_tokens(self, text: str | None) -> int | None:
        """None: the endpoint's tokenizer is unknown here (reasoning tokens come from the provider's usage)."""
        return None

    def prompt_tokens(self, chat: Chat, limit: int | None = None) -> int:
        """`backends.estimate_tokens`: the endpoint's tokenizer is unknown here."""
        return estimate_tokens(chat)

    def close(self) -> None:
        """Stop the workers. Replies of the requests still in flight, and replies back but not returned by `poll`,
        are dropped (they write nothing); their number is printed, since the endpoint may charge for them. What the
        client and LiteLLM log from the backend's own threads while those calls are still out is dropped too
        (`_Quiet`)."""
        with self._lock:
            dropped = self._in_flight + len(self._replies)
            self._closed = True
            self._ready.clear()
            self._delayed.clear()
            self._held.clear()
            self._replies.clear()
            if self._in_flight:
                _QUIET.closed.add(self)
                for name in redaction.REDACTED_LOGGERS:
                    logging.getLogger(name).addFilter(_QUIET)  # added once: addFilter skips a filter already there
            self._lock.notify_all()
        self._client = None
        if dropped:
            print(f"textprefbench: warning: {counted(dropped, 'request')} in flight or answered "
                  f"{'was' if dropped == 1 else 'were'} dropped unsaved (the endpoint may charge for "
                  f"{'it' if dropped == 1 else 'them'})", file=sys.stderr, flush=True)

    def in_flight_after_close(self) -> bool:
        """Whether the backend is closed while some of its calls are still out."""
        return self._closed and self._in_flight > 0

    def silences(self, thread: int | None) -> bool:
        """Whether a log record of `thread` is dropped: the backend is closed with calls out, and the thread is one of
        its workers or runs one of its calls (`_Quiet`)."""
        return self.in_flight_after_close() and thread in self._threads

    def _thread(self, ident: int, change: int) -> None:
        """Count a call or worker that `ident` starts (1) or ends (-1); the caller holds `_errors_lock`."""
        self._threads[ident] += change
        if self._threads[ident] <= 0:
            del self._threads[ident]

    # --- workers ---------------------------------------------------------------------------------------------

    def _call_kwargs(self) -> dict:
        """The arguments bound to every call: the endpoint, the key, the timeout of one call, and no retries (`ONCE`;
        a client object in call_kwargs, such as an openai.OpenAI, is used as a copy with max_retries=0)."""
        if self.call_kwargs is not None:
            bound = {"timeout": self.timeout_s, **self.call_kwargs}
        elif self.base_url is None:
            bound = {"timeout": self.timeout_s}
        else:
            bound = {"api_base": self.base_url, "api_key": os.environ.get(self.api_key_env) or "EMPTY",
                     "timeout": self.timeout_s}
        if getattr(client := bound.get("client"), "max_retries", 0):
            if not callable(getattr(client, "with_options", None)):
                raise InputError("the client in call_kwargs sends a failed request again itself: give it "
                                 "max_retries=0")
            bound["client"] = client.with_options(max_retries=0)
        return {**bound, **ONCE}

    def _recording(self, call):
        """`call`, keeping by the id of the call's messages that it was made, the class and status of what it raises
        (the client returns None for a failed call) and the finish reason of the response body (`_keep_finish`)."""
        errors, finishes, lock = self._errors, self._finishes, self._errors_lock

        def recorded(**kwargs):
            ident = id(kwargs.get("messages"))
            with lock:
                errors[ident] = _Failure("no response", None, "failed")
                if ident not in self._call_threads:  # counted until `_send` is back: the client logs after the call
                    self._call_threads[ident] = threading.get_ident()
                    self._thread(self._call_threads[ident], 1)
            _BODY.finish = _UNREAD
            try:
                response = call(**kwargs)
            except Exception as error:
                with lock:
                    errors[ident] = _error(error)
                raise
            with lock:
                finishes[ident] = _BODY.finish
            return response

        return recorded

    def _counting(self, count):
        """The client's `count_messages_tokens`, keeping in `_counts` how many run: it counts on a thread of its own,
        where LiteLLM's token counter logs the messages at DEBUG (`_private`)."""
        def counted(*args, **kwargs):
            with self._errors_lock:
                self._counts += 1
            try:
                return count(*args, **kwargs)
            finally:
                with self._errors_lock:
                    self._counts -= 1

        return counted

    def _hint(self) -> str:
        """What to check when calls fail, by how the endpoint is given."""
        if self.call_kwargs is not None:
            return "--model and the endpoint given in call_kwargs"
        if self.base_url is None:
            return "--model and the provider's key variable (such as OPENAI_API_KEY)"
        return f"--base-url, --model and ${self.api_key_env}"

    def _work(self) -> None:
        with self._errors_lock:
            self._thread(threading.get_ident(), 1)
        try:
            while (request := self._next()) is not None:
                try:
                    response, error, finish = self._send(request)
                except Exception as raised:  # never lose a request: a failure of this call
                    response, error, finish = None, _Failure(type(raised).__name__, None, "failed"), _UNREAD
                with self._lock:
                    self._in_flight -= 1
                    try:
                        if not self._closed:
                            self._settle(request, response, error, finish)
                    except Exception as raised:  # neither answered nor queued: stop, so that poll cannot hang
                        self._stop(f"the api backend failed on a call ({type(raised).__name__}); rerun to resume")
                    self._lock.notify_all()
        finally:
            with self._errors_lock:
                self._thread(threading.get_ident(), -1)

    def _next(self) -> Request | None:
        """The next request to send, counted as sent and in flight; waits while there is none. None once closed."""
        with self._lock:
            while not self._closed:
                now = time.monotonic()
                while self._delayed and self._delayed[0][0] <= now:
                    self._ready.append(heapq.heappop(self._delayed)[2])
                if self._ready and self._stopped is None:
                    if self.max_requests is None or self._sent < self.max_requests:
                        self._sent += 1
                        self._in_flight += 1
                        return self._ready.popleft()
                    self._stop(f"--max-requests reached ({counted(self.max_requests, 'request')} sent); rerun "
                               "to resume")
                wait = self._delayed[0][0] - now if self._delayed and self._stopped is None else None
                self._lock.wait(wait)
        return None

    def _send(self, request: Request) -> tuple[Any, _Failure | None, object]:
        """One call: (the response or None if it failed, the error the call raised or None, the finish reason in the
        response body or _UNREAD). The client's history is emptied after each call."""
        client = self._client
        if client is None:  # closed meanwhile
            return None, None, _UNREAD
        messages = list(request.chat)  # its own list: the id that finds the call's error
        payload = {"model": self.model, "messages": messages, **self.settings.request,
                   **(self.settings.retry_request if request.attempt > 1 else {})}
        try:
            response = client.make_requests([payload], sanitize=False)[0]
        except Exception as raised:  # the client returns None for a failed call; anything it raises is a failure too
            response = None
            with self._errors_lock:
                self._errors.setdefault(id(messages), _Failure(type(raised).__name__, None, "failed"))
        finally:
            client.history.clear()  # it keeps every request and response otherwise
            with self._errors_lock:
                if (thread := self._call_threads.pop(id(messages), None)) is not None:
                    self._thread(thread, -1)
        with self._errors_lock:
            return response, self._errors.pop(id(messages), None), self._finishes.pop(id(messages), _UNREAD)

    def _settle(self, request: Request, response, error, finish=_UNREAD) -> None:
        """Keep the reply of a call, or the refusal, or send a failed request again later, or stop (the caller holds
        the lock)."""
        retry = request.attempt > 1 and bool(self.settings.retry_request)
        ident = (request.key, request.attempt)
        try:
            reply = None if response is None else to_reply(request, response, self.settings.answer_after, finish)
        except Exception as raised:  # a response object whose fields raise
            reply, response, error = None, None, _Failure(f"a response that cannot be read: {type(raised).__name__}",
                                                          None, "failed")
        if reply is not None:
            self._failed.discard(ident)
            self._in_a_row = 0
            self._refused.pop(retry, None)
            self._release(retry)
            self._replies.append(reply)
            return
        if response is not None:
            error = _Failure("a response without a choice", None, "failed")
        elif error is None:  # the client did not make the call
            error = _Failure("not sent: a request above --max-tpm, or a rate-limit wait above --timeout", None,
                             "failed")
        if error.outcome != "failed":
            self._failed.discard(ident)
            refusal = Reply(key=request.key, attempt=request.attempt, text=None, reasoning=None, finish_reason=ERROR,
                            prompt_tokens=None, cached_tokens=None, output_tokens=None, reasoning_tokens=None,
                            model=None)
            if error.outcome == "refused":
                self._replies.append(refusal)
                return
            self._held.append((retry, refusal))  # also once the kind had replies: the endpoint may refuse all now
            refused = self._refused.setdefault(retry, set())
            refused.add(request.key)
            if len(refused) >= self.max_consecutive_failures:
                what, where = ("retry_request attempt", "retry_request") if retry else ("request", "request")
                self._stop(f"the endpoint refused {counted(len(refused), what)} and answered none "
                           f"({error}): check the request settings (--set {where}.*), {self._hint()}; "
                           "rerun to resume")
            return
        second = ident in self._failed
        self._failed.add(ident)
        self._in_a_row += 1
        if second or self._in_a_row >= self.max_consecutive_failures:
            limited = error.status == 429 or "RateLimit" in error.name or error.name.startswith("not sent")
            advice = (f"lower --max-rpm, --max-tpm or --workers to the endpoint's rate limit, or check {self._hint()}"
                      if limited else f"check {self._hint()}")
            self._stop(f"{counted(len(self._failed), 'request')} failed ({error}): {advice}; rerun to "
                       "resume")
        else:
            self._resend(request, error)

    def _resend(self, request: Request, error: _Failure) -> None:
        """Send a failed request again after RETRY_DELAY_S (the caller holds the lock); the warning is left out once
        --max-requests is used up, as the run then stops instead."""
        if self.max_requests is None or self._sent < self.max_requests:
            print(f"textprefbench: warning: a request failed ({error}); sending it again in {RETRY_DELAY_S:g} s",
                  file=sys.stderr, flush=True)
        heapq.heappush(self._delayed, (time.monotonic() + RETRY_DELAY_S, next(self._order), request))

    def _release(self, retry: bool | None) -> None:
        """Return the refusals held back of one request kind (None: all), once a reply shows that its settings work
        or nothing else is left to send (the caller holds the lock). Releasing all keeps the count of refusals since
        the last reply of each kind."""
        if self._stopped is not None:
            return
        self._replies += [refusal for kind, refusal in self._held if retry is None or kind == retry]
        self._held = [(kind, refusal) for kind, refusal in self._held if not (retry is None or kind == retry)]

    def _stop(self, reason: str) -> None:
        if self._stopped is None:
            self._stopped = reason
            self._held.clear()  # refusals that may come from the settings write nothing
        self._lock.notify_all()
