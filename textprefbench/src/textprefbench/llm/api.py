"""The Chat Completions backend: an OpenAI(-compatible) or Azure endpoint, through LiteLLM and llm_api_client ([api]
extra).

Worker threads send one request per call, so a slow reply holds up no other, and each call is bounded by the timeout.
One call is one request, to the endpoint shown before sending, never redirected: LiteLLM sends each call through a
client the backend gives it (PROVIDERS), around an HTTP client of the backend that sends only the first request of a
call and only to that endpoint, and follows no redirect (`_send_hook`, `_response_hook`). On the thread of a call, no
other HTTPX client sends anything (`_guard_sends`: LiteLLM sends some calls through a client of its own, which it picks
per request), and a call that sent no request through the backend's client gives no reply (`_recording`). LiteLLM and
the OpenAI client are told to make no retries (`ONCE`), and the settings refuse fallbacks. So --max-requests and the
confirmation count every request sent. The endpoint and the key are bound to the client's call function, so they never
enter a request dict or the client's history; log lines of LiteLLM, the client and the HTTP libraries that quote the key
(tracebacks included) show *** instead, for the rest of the process (a call still in flight, or LiteLLM's own background
logging, may log after `close`). The client logs nothing, and what those libraries log on the threads of a call is
withheld (`redaction.withhold`): an error of the endpoint, or a debug line, may quote the prompt or the reply.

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
  `max_consecutive_failures` failures in a row, stops sending, as does a request or response the HTTP client refuses
  (a redirect, a second request within a call, another endpoint, another client, a reply with fields of unexpected
  types: `odd_fields`) or a call that sent none.
After a stop, once the requests in flight are back and returned, `poll` raises RunStopped naming the last error
(class and HTTP status, never its message, which may quote the key), and a rerun resumes.
"""
from __future__ import annotations

import collections
import copy
import functools
import heapq
import importlib
import itertools
import json
import logging
import os
import re
import ssl
import sys
import threading
import time
import weakref
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple
from urllib.parse import urlsplit

from textprefbench.errors import InputError, RunStopped, check_int, check_number, counted, require
from textprefbench.llm import redaction
from textprefbench.llm.backends import Chat, Reply, Request, estimate_tokens
from textprefbench.llm.settings import checked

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
# The providers of --model (its prefix): the API root used without --base-url (azure: $AZURE_API_BASE, None here) and
# the variable that then holds the key, as LiteLLM reads them. LiteLLM sends their calls through the OpenAI client
# given to it (`_provider_client`). Another provider would be sent through a client of LiteLLM's own, past the checks
# of the backend's HTTP client.
PROVIDERS = {"openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"), "azure": (None, "AZURE_API_KEY")}
AZURE_BASE_ENV, AZURE_VERSION_ENV = "AZURE_API_BASE", "AZURE_API_VERSION"
_PORTS = {"https": 443, "http": 80}
# Bound to every call: LiteLLM's retries (num_retries) and the OpenAI client's (max_retries) would send a failed
# request again within the call, past --max-requests.
ONCE = {"max_retries": 0, "num_retries": 0}
# Finish reasons of a reply that ended on its own, as OpenAI-compatible servers write them in the response body
# (`_native_finish`). LiteLLM maps some of them to "stop" (which ones depends on its version), but also a missing or
# null one and others, which give no score here.
NATURAL_FINISH = ("stop", "end_turn", "stop_sequence", "STOP", "STOP_SEQUENCE", "COMPLETE", "eos", "eos_token")
# How the backend's messages name its API root and limits: the options of `textprefbench run` and `profile` (a
# caller with other options gives their names as `flags`).
FLAGS = {"base_url": "--base-url", "max_rpm": "--max-rpm", "max_tpm": "--max-tpm", "workers": "--workers",
         "timeout_s": "--timeout", "max_requests": "--max-requests"}
_UNREAD = object()  # the finish reason of a response body not read, or without a list of choices
_BODY = threading.local()  # .finish: the finish reason in the body of the response of this thread's call
# The call this thread runs (`_recording`): .backend (None: no call), .sent (its request went out), .status (the HTTP
# status of its last response), .refused (the stop message of a request of the call that was not sent, or None)
_CALL = threading.local()
_SILENT = logging.Logger("textprefbench.llm.api.client")  # the client's logger: it would log errors with the prompt
_SILENT.disabled = True


def check_base_url(base_url: str, name: str = "--base-url") -> str:
    """The endpoint "scheme://host[:port]" of an API root such as https://host/v1 (given as `name`). The root must
    name a host, hold no credentials, query or fragment, and use https unless the host is local (the checks of the
    benchmark's text_llm.py)."""
    try:
        url = urlsplit(base_url)
        url.port  # a malformed port raises here
    except (TypeError, ValueError, AttributeError):
        raise InputError(f"{name}: give the API root, e.g. https://host/v1") from None
    if not url.hostname or url.username or url.password or url.query or url.fragment:
        raise InputError(f"{name}: provide the API base URL without credentials, query or fragment")
    if url.scheme != "https" and not (url.scheme == "http" and url.hostname in LOCAL_HOSTS):
        raise InputError(f"{name}: use HTTPS, or HTTP on a local server (localhost, 127.0.0.1, ::1)")
    return f"{url.scheme}://{url.netloc}"


def _api_root(base_url: str) -> str:
    """An API root as the backend sends to it and a run records it: the same root in any spelling (case of the scheme
    and host, the default port, final /s) gives the same text, and the client is given this text, so one recorded root
    means one request path."""
    url = urlsplit(base_url)
    scheme, host, port = _origin(url)
    host = f"[{host}]" if ":" in host else host
    return f"{scheme}://{host}{'' if port == _PORTS.get(scheme) else f':{port}'}{url.path.rstrip('/')}"


def _origin(url) -> tuple:
    """(scheme, host, port) of a URL: of urllib's split or of httpx's URL."""
    host = url.hostname if hasattr(url, "hostname") else url.host
    return url.scheme, (host or "").lower(), _PORTS.get(url.scheme) if url.port is None else url.port


class _Refused(Exception):
    """A request the backend's HTTP client does not send, or a response it does not pass on (`_CALL.refused`)."""


def _refuse(message: str):
    """Refuse a request of the call of this thread: the run stops with `message` (the first refusal of the call)."""
    if getattr(_CALL, "refused", None) is None:
        _CALL.refused = message
    raise _Refused(message)


def _guard_sends() -> None:
    """Make every HTTPX (and HTTPX2) client refuse to send on the thread of a call, except the HTTP client of the
    call's backend: LiteLLM sends some calls through a client of its own (its Responses API bridge, which it picks by
    the model and the request), with none of the checks of the backend's. Installed once; other threads are not
    affected."""
    for name in ("httpx", "httpx2"):
        try:
            library = importlib.import_module(name)
        except ImportError:
            continue
        for kind in (library.Client, library.AsyncClient):
            if not getattr(kind.send, "_textprefbench_guard", False):
                kind.send = _guarded(kind.send)


def _guarded(send):
    @functools.wraps(send)
    def guarded(client, *args, **kwargs):
        if (backend := getattr(_CALL, "backend", None)) is not None and client is not backend._http:
            _refuse("LiteLLM would send the call through an HTTP client of its own, past the checks of the "
                    "backend's (it does through its Responses API, for some models and request settings, such as "
                    "tools with reasoning_effort); nothing was sent: choose a chat model, or change --set request.*")
        return send(client, *args, **kwargs)

    guarded._textprefbench_guard = True  # type: ignore[attr-defined]
    return guarded


def check_api_key_env(base_url: str | None, api_key_env: str) -> None:
    """Refuse --api-key-env without --base-url, where the key is in the provider's own variable (PROVIDERS)."""
    if base_url is None and api_key_env != API_KEY_ENV:
        raise InputError("--api-key-env applies with --base-url; without it the key is read from the provider's own "
                         "variable (e.g. OPENAI_API_KEY)")


def to_reply(request: Request, response, answer_after: str = "", raw_finish=_UNREAD) -> Reply | None:
    """The Reply of a Chat Completions response (LiteLLM's shape); None if it holds no choice (a failure).

    Its finish_reason is "stop" for every natural end of NATURAL_FINISH, else LiteLLM's, unless LiteLLM made "stop" of
    another reason: then the provider's own, from `raw_finish` (the response body's: None if missing), or None if the
    body was not read (`_finish`).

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
    """The finish reason of a choice: "stop" if the provider's own reason, in the response body (`raw`) or else as
    LiteLLM kept it, is a natural end (NATURAL_FINISH: LiteLLM maps some of them to "stop", by version); otherwise
    LiteLLM's, but for its "stop" of another reason: then the body's, or None if the body was not read."""
    mapped = _text(getattr(choice, "finish_reason", None))
    natural = (mapped != "stop" and mapped in NATURAL_FINISH) if raw is _UNREAD else raw in NATURAL_FINISH
    if natural:
        return "stop"
    if mapped == "stop":
        return None if raw is _UNREAD else _text(raw)
    return mapped


def _after_call(details) -> None:
    """LiteLLM's `logger_fn`, bound to every call; after the call, on its thread: keeps in `_BODY` the finish reason of
    the response body as sent (`_native_finish`), before LiteLLM maps it, and marks the call's success as logged, so
    that LiteLLM's logging thread neither serializes the response (pydantic may warn about it, quoting the reply,
    whatever the warning filters are by then) nor passes it to callbacks."""
    if not isinstance(details, dict) or details.get("log_event_type") != "post_api_call":
        return
    details["has_logged_sync_success"] = True
    body = details.get("original_response")
    try:
        _BODY.finish = _native_finish(json.loads(body) if isinstance(body, (str, bytes)) else body)
    except ValueError:  # not JSON: the reason is unknown
        pass


def _no_history(**unused) -> None:
    """Stands in for the client's history writer, which serializes every response and keeps it."""


def _native_finish(body):
    """The finish reason of a response body as the endpoint wrote it, `choices[0].finish_reason`: None if missing,
    _UNREAD for a body without a list of choices."""
    if not isinstance(body, dict) or not isinstance(choices := body.get("choices"), list):
        return _UNREAD
    first = choices[0] if choices else None
    return first.get("finish_reason") if isinstance(first, dict) else None


def odd_fields(body: bytes) -> list[str] | None:
    """None if serializing a Chat Completions response body as the OpenAI client reads it gives no warning; else the
    fields of an unexpected type, as "path (JSON type)", where they are known (perhaps none). The client keeps a field
    of another type than its model declares (text content as a list of parts, an object as tool arguments), and
    LiteLLM serializes the response within the call, which pydantic warns about, quoting the value: the reply. The
    fields are those that strict validation refuses, which also names a value that lax validation converts (a number
    as a string). The values are never shown. A body that is not a JSON object is left to the client."""
    import pydantic
    from openai._models import construct_type
    from openai.types.chat import ChatCompletion

    try:
        data = json.loads(body)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    try:
        construct_type(type_=ChatCompletion, value=data).model_dump(warnings="error")
        return None
    except Exception:  # its message quotes the values
        pass
    try:
        ChatCompletion.model_validate(data, strict=True)
        return []
    except pydantic.ValidationError as error:
        found = [issue for issue in error.errors() if issue["type"] != "missing"]
    # a union (tool calls) fails on each of its kinds: show the wrong types before the other kind's literals
    found = [issue for issue in found if issue["type"] != "literal_error"] or found
    names = _field_names(ChatCompletion)
    return list(dict.fromkeys(f"{_path(issue['loc'], names)} ({_JSON_TYPES.get(type(issue['input']), 'value')})"
                              for issue in found))


_JSON_TYPES = {dict: "object", list: "array", str: "string", int: "number", float: "number", bool: "boolean",
               type(None): "null"}


@functools.cache
def _field_names(model) -> frozenset[str]:
    """The field names and aliases of a pydantic model and of the models its fields hold, at any depth."""
    import typing

    import pydantic

    names: set[str] = set()
    seen, kinds = set(), [model]
    while kinds:
        kind = kinds.pop()
        if not (isinstance(kind, type) and issubclass(kind, pydantic.BaseModel)):
            kinds += typing.get_args(kind)  # the kinds of a union, list, dict or annotation
        elif kind not in seen:
            seen.add(kind)
            for name, field in kind.model_fields.items():
                names |= {name, field.alias} - {None}
                kinds.append(field.annotation)
    return frozenset(names)


def _path(loc, names: frozenset[str]) -> str:
    """A pydantic error location as a JSON path, choices[0].message.content; class names of a union are left out,
    and parts that are not among the field `names` (keys of a dict field) show as ?, since a key of the body may be
    part of the reply."""
    path = ""
    for part in loc:
        if isinstance(part, int):
            path += f"[{part}]"
        elif part in names:
            path += f".{part}" if path else part
        elif not re.fullmatch(r"[A-Z][A-Za-z0-9]*", part):
            path += ".?" if path else "?"
    return path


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
    calls (`calls_out`). A filter of a logger runs on the thread that logs, which is the one checked (`record.thread`
    is None when `logging.logThreads` is off)."""

    def __init__(self) -> None:
        super().__init__()
        self.closed: weakref.WeakSet[ChatAPIBackend] = weakref.WeakSet()

    def filter(self, record: logging.LogRecord) -> bool:
        return not any(backend.silences(threading.get_ident()) for backend in list(self.closed))


_QUIET = _Quiet()
_LIVE: weakref.WeakSet[ChatAPIBackend] = weakref.WeakSet()  # every started backend


def _private(thread: int) -> bool:
    """Whether the records of `thread` may quote a prompt or a reply (`redaction.withhold`): it is a worker of a
    started backend or runs one of its calls."""
    return any(thread in backend._threads for backend in list(_LIVE))


def _count_tokens(messages, **unused) -> int:
    """The prompt tokens of a request for the client's --max-tpm: `estimate_tokens`. The client would count them
    with LiteLLM's token counter, on a thread of its own, which logs the messages at DEBUG (and may download a
    tokenizer)."""
    return estimate_tokens(messages)


def calls_out() -> bool:
    """Whether a closed backend of this process still has calls out. The client runs each call on a thread that the
    interpreter joins at exit, so such a call holds up the exit until it returns (up to the timeout of a call)."""
    return any(backend.in_flight_after_close() for backend in list(_QUIET.closed))


class _Failure(NamedTuple):
    """A failed call: the error's class name (or what happened), its HTTP status, and the outcome."""

    name: str
    status: int | None
    outcome: str  # "refused" | "maybe" | "failed" | "stop" (name: the stop message, `_recording`)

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

    `model` is a LiteLLM model id of one of PROVIDERS (`openai/<name>` for an OpenAI-compatible `base_url`). With
    `base_url`, the key is read from `$<api_key_env>` ("EMPTY" if unset, so that LiteLLM never sends another
    provider's key from the environment to that host); without it, the provider's own endpoint and key variable
    (PROVIDERS) are used. `endpoint` ("scheme://host[:port]") is the only one requests go to. `ca_bundle`: the CA
    certificates that verify the endpoint (default: $SSL_CERT_FILE, else certifi's). Each request is `{"model",
    "messages", **settings.request}`, with `settings.retry_request` merged over it from the second attempt on, and is
    sent as configured: no parameter is dropped and no prompt cut. `max_requests` bounds the calls of this backend,
    failed ones included.

    `flags`: how the messages name the API root and limits, {parameter: option} over FLAGS, for a caller with
    options of its own.
    `queue_limit` leaves room for the refusals held back (fewer than `max_consecutive_failures` of each kind), so
    that they never fill the queue while the runner has requests to send.
    """

    name = "api"

    def __init__(self, model: str, settings: Settings, *, base_url: str | None = None,
                 api_key_env: str = API_KEY_ENV, ca_bundle: str | None = None, max_rpm: int = 500,
                 max_tpm: int = 2_000_000, workers: int = 16, timeout_s: float = 600,
                 max_requests: int | None = None, max_consecutive_failures: int = 20,
                 flags: Mapping[str, str] | None = None) -> None:
        if not isinstance(model, str) or not model.strip():
            raise InputError("the api backend needs --model: openai/<name> (OpenAI, or an OpenAI-compatible server "
                             "with --base-url) or azure/<deployment>")
        self.provider = model.partition("/")[0] if "/" in model else ""
        if self.provider not in PROVIDERS:
            raise InputError(f"--model {model}: use an OpenAI-compatible endpoint (most providers offer one) as "
                             "openai/<model> --base-url URL, or azure/<deployment>")
        if not isinstance(api_key_env, str) or not _ENV_NAME.fullmatch(api_key_env):
            raise InputError(f"--api-key-env must name an environment variable, not {api_key_env!r}")
        check_api_key_env(base_url, api_key_env)
        if unknown := set(flags or {}) - FLAGS.keys():
            raise ValueError(f"flags: unknown parameters {', '.join(sorted(unknown))}; use those of FLAGS")
        self.flags = flag = {**FLAGS, **(flags or {})}
        # as Python numbers, which the session in run.json records
        max_rpm, max_tpm, workers, max_consecutive_failures = (check_int(value, name, minimum=1) for name, value in (
            (flag["max_rpm"], max_rpm), (flag["max_tpm"], max_tpm), (flag["workers"], workers),
            ("max_consecutive_failures", max_consecutive_failures)))
        timeout_s = check_number(timeout_s, flag["timeout_s"])
        if max_requests is not None:
            max_requests = check_int(max_requests, flag["max_requests"], minimum=1)
        root = base_url if base_url is not None else PROVIDERS[self.provider][0] or os.environ.get(AZURE_BASE_ENV)
        if root is None:
            raise InputError(f"--model {model}: set ${AZURE_BASE_ENV} to the endpoint of the Azure resource, or give "
                             "it as --base-url")
        self.endpoint = check_base_url(root, flag["base_url"] if base_url is not None else f"${AZURE_BASE_ENV}")
        self._root = _api_root(root)  # the client's root, as run.json records it
        self._destination = _origin(urlsplit(self._root))  # requests go to it only
        self.key_env = api_key_env if base_url is not None else PROVIDERS[self.provider][1]
        self._settings = checked(settings, "api")  # what is sent: a later change of `settings` changes nothing
        self.model, self.base_url, self.api_key_env = model, base_url, api_key_env
        self.ca_bundle = ca_bundle
        self.max_rpm, self.max_tpm, self.workers, self.timeout_s = max_rpm, max_tpm, workers, timeout_s
        self.max_requests, self.max_consecutive_failures = max_requests, max_consecutive_failures
        self.queue_limit = QUEUE_PER_WORKER * workers + 2 * max_consecutive_failures
        self._client: Any = None  # llm_api_client.APIClient once started
        self._http: Any = None  # the HTTP client that sends the calls (`_provider_client`)
        self._lock = threading.Condition()
        self._ready: collections.deque[Request] = collections.deque()  # to send now, in submit order
        self._delayed: list[tuple[float, int, Request]] = []  # heap of (when to send again, order, request)
        self._order = itertools.count()
        self._replies: list[Reply] = []  # back from the endpoint, not yet returned by poll
        self._pending = self._in_flight = self._sent = self._in_a_row = 0  # _sent: requests that went out
        self._failed: set[tuple[tuple[str, ...], int]] = set()  # (key, attempt) of requests whose last call failed
        self._held: list[tuple[bool, Reply]] = []  # refusals that may come from the settings: (retry kind, reply)
        # request kind (False: first attempts, True: retry_request) -> keys refused since the last reply of that kind
        self._refused: dict[bool, set[tuple[str, ...]]] = {}
        self._errors: dict[int, _Failure] = {}  # id(messages) -> error of a call in flight
        self._finishes: dict[int, object] = {}  # id(messages) -> finish reason in the response body (`_after_call`)
        self._went_out: set[int] = set()  # id(messages) of the calls in flight whose request was sent
        self._errors_lock = threading.Lock()
        # Threads that may log about this backend's calls: {thread ident: number of calls or workers it runs}
        self._threads: collections.Counter[int] = collections.Counter()
        self._call_threads: dict[int, int] = {}  # id(messages) -> ident of the client thread running that call
        self._stopped: str | None = None  # why no further request is sent
        self._closed = False

    @property
    def settings(self) -> Settings:
        """A copy of the settings the backend sends, as `settings.load` checks them: changing it changes nothing."""
        return copy.deepcopy(self._settings)

    @property
    def planned(self) -> dict:
        """The session field of `runner.planned_session` the backend sends with: the model. The runner compares it
        with the run folder's before the backend starts."""
        return {"model_path": self.model}

    def start(self) -> dict:
        """Make the client (one rate limit for all workers) and start the workers; the session fields: the endpoint,
        the API root and (Azure) version, which belong to the run's identity (a deployment or model name means a model
        at that root only), and the client's limits.

        Sets LITELLM_LOCAL_MODEL_COST_MAP to True unless it is set, so that LiteLLM fetches no cost map from the
        network; refuses to bind a key while `litellm.set_verbose` is on (it prints every call, key included, to
        stdout), or a key holding white space or control characters (LiteLLM may log it escaped, past the redaction);
        takes the client's usage tracker off LiteLLM's callbacks (it keeps every response and logs its text), silences
        the client's logger (it logs failed calls with the endpoint's error, which may quote the prompt; the backend
        reports each failure itself) and gives the client its token counts (`_count_tokens`). It also sets
        `litellm.suppress_debug_info`, for the rest of the process: LiteLLM would print a help banner to stdout for
        every failed call. Pydantic may warn about serializing a response, quoting the reply: the client keeps no
        history, LiteLLM's logging thread skips the backend's calls (`_after_call`), and LiteLLM's conversion of the
        response within the call gets no reply with a field of another type than the OpenAI client declares (the HTTP
        client refuses it: `odd_fields`).
        """
        if self._client is not None:
            raise RuntimeError("ChatAPIBackend.start() was called twice")
        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        module = require("llm_api_client", "api")
        if (litellm := sys.modules.get("litellm")) is not None:
            litellm.suppress_debug_info = True
        bound = self._call_kwargs()
        if bound["api_key"] != "EMPTY":
            if not bound["api_key"].isprintable() or any(character.isspace() for character in bound["api_key"]):
                raise InputError(f"${self.key_env} holds white space or control characters")
        if getattr(litellm, "set_verbose", False) is True:
            raise InputError("litellm.set_verbose prints every call, API key included, to stdout: turn it off "
                             "(LITELLM_LOG=DEBUG logs calls without the key)")
        redaction.redact(*redaction.secrets(bound))
        self._check_model()
        bound["client"] = self._provider_client(bound)
        _guard_sends()
        client = module.APIClient(max_requests_per_minute=self.max_rpm, max_tokens_per_minute=self.max_tpm,
                                  max_workers=1, max_delay_seconds=self.timeout_s)
        redaction.untrack(client)
        if hasattr(client, "_logger"):
            client._logger = _SILENT
        client._APIClient__save_history = _no_history
        client.count_messages_tokens = _count_tokens  # for --max-tpm
        _LIVE.add(self)
        redaction.withhold(_private)
        client.api_call = self._recording(functools.partial(client.api_call, **bound, logger_fn=_after_call))
        self._client = client
        for number in range(self.workers):
            threading.Thread(target=self._work, name=f"textprefbench-api-{number}", daemon=True).start()
        version = {"api_version": bound["api_version"]} if "api_version" in bound else {}
        return {"endpoint": self.endpoint, "api_base": self._root, **version,
                "client": {"max_rpm": self.max_rpm, "max_tpm": self.max_tpm, "workers": self.workers,
                           "timeout_s": self.timeout_s}}

    def _check_model(self) -> None:
        """InputError if LiteLLM would send every call through its Responses API, with a client of its own (by the
        model's mode in its model map, or a `responses/` model); calls it sends there for their request settings are
        refused as they are sent (`_guard_sends`)."""
        if (check := getattr(getattr(sys.modules.get("litellm"), "main", None), "responses_api_bridge_check",
                             None)) is None:
            return  # a stand-in client
        try:
            mode = check(model=self.model.partition("/")[2], custom_llm_provider=self.provider)[0].get("mode")
        except Exception:  # it does not know the model: chat
            return
        if mode == "responses":
            raise InputError(f"LiteLLM sends --model {self.model} through the Responses API, which the api backend "
                             "does not use: choose a chat model")

    def preflight(self, chats: Iterable[Chat]) -> None:
        """Refuse prompts above --max-tpm (by `estimate_tokens`, as the client counts them), which the client never
        sends. Nothing else: the endpoint's tokenizer is unknown here, and a prompt it refuses settles as a reply
        without text."""
        if over := [tokens for chat in chats if (tokens := estimate_tokens(chat)) > self.max_tpm]:
            limit = self.flags["max_tpm"]
            raise InputError(f"{counted(len(over), 'prompt')} {'exceeds' if len(over) == 1 else 'exceed'} {limit} "
                             f"({self.max_tpm} tokens; longest prompt about {max(over)}), which the client never "
                             f"sends: raise {limit}")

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
        """Stop the workers, and close the HTTP client once no call is out. Replies of the requests still in flight,
        and replies back but not returned by `poll`, are dropped (they write nothing); their number is printed, since
        the endpoint may charge for them. What the client and LiteLLM log from the backend's own threads while those
        calls are still out is dropped too (`_Quiet`)."""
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
            idle = not self._in_flight  # else the last call back closes the HTTP client (`_work`)
            self._lock.notify_all()
        self._client = None
        if idle:
            self._close_http()
        if dropped:
            print(f"textprefbench: warning: {counted(dropped, 'request')} in flight or answered "
                  f"{'was' if dropped == 1 else 'were'} dropped unsaved (the endpoint may charge for "
                  f"{'it' if dropped == 1 else 'them'})", file=sys.stderr, flush=True)

    def _close_http(self) -> None:
        """Close the backend's HTTP client (and its connections); called once no call is out on it."""
        if self._http is not None:
            self._http.close()

    def in_flight_after_close(self) -> bool:
        """Whether the backend is closed while some of its calls are still out."""
        return self._closed and self._in_flight > 0

    def silences(self, thread: int) -> bool:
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
        """The arguments bound to every call: the endpoint, the key, the timeout of one call, and no retries (`ONCE`).
        `start` adds the client (`_provider_client`)."""
        key = os.environ.get(self.key_env) or ("EMPTY" if self.base_url is not None else None)
        if key is None:
            raise InputError(f"--model {self.model} reads its key from ${self.key_env}, which is not set")
        bound = {"api_base": self._root, "api_key": key, "timeout": self.timeout_s}
        if self.provider == "azure":
            if not (version := os.environ.get(AZURE_VERSION_ENV)):
                raise InputError(f"--model {self.model}: set ${AZURE_VERSION_ENV} to the API version of the resource")
            bound["api_version"] = version
        return {**bound, **ONCE}

    def _provider_client(self, bound: dict):
        """The OpenAI client LiteLLM sends every call through, around the backend's HTTP client: that sends the first
        request of a call only, to the endpoint only (`_send_hook`), and follows no redirect (`_response_hook`)."""
        import httpx
        import openai

        cafile = self.ca_bundle or os.environ.get("SSL_CERT_FILE")
        try:
            verify = ssl.create_default_context(cafile=cafile) if cafile else True
        except OSError as error:
            raise InputError(f"the CA bundle {cafile} cannot be read ({error.strerror or error})") from None
        http = self._http = httpx.Client(timeout=self.timeout_s, follow_redirects=False, verify=verify, event_hooks={
            "request": [self._send_hook], "response": [self._response_hook]})
        if self.provider == "azure":
            return openai.AzureOpenAI(azure_endpoint=bound["api_base"], api_version=bound["api_version"],
                                      api_key=bound["api_key"], http_client=http, max_retries=0)
        return openai.OpenAI(base_url=bound["api_base"], api_key=bound["api_key"], http_client=http, max_retries=0)

    def _send_hook(self, request) -> None:
        """Before each request of the backend's HTTP client: send it only if it is the first of a call of this
        backend (LiteLLM sends a request again within a call after some errors of the endpoint) and goes to the
        endpoint."""
        if getattr(_CALL, "backend", None) is not self:
            _refuse(f"the backend's HTTP client refused a request outside the calls of the backend: check "
                    f"{self._hint()}; rerun to resume")
        if _CALL.sent:
            answer = "the call failed" if _CALL.status is None else f"the endpoint answered HTTP {_CALL.status}"
            _refuse(f"{answer}, and LiteLLM would send the call again, changed (it does after some errors of the "
                    "endpoint, such as one about the order of the roles of a chat), which the backend does not: check "
                    "that the endpoint accepts the benchmark's chats (a system message, then the user's) and the "
                    "request settings (--set request.*)")
        if _origin(request.url) != self._destination:
            _refuse(f"the backend's HTTP client refused a request to another endpoint than {self.endpoint}: check "
                    f"{self._hint()}; rerun to resume")
        _CALL.sent = True

    def _response_hook(self, response) -> None:
        """After each response of the backend's HTTP client: refuse a redirect, whose request would go out again, and
        a reply with fields of other types than the OpenAI client declares (`odd_fields`)."""
        _CALL.status = response.status_code
        if response.has_redirect_location:
            _refuse(f"the backend's HTTP client refused a redirect of the endpoint, HTTP {response.status_code}: "
                    f"check {self._hint()}; rerun to resume")
        if response.is_success and (odd := odd_fields(response.read())) is not None:
            _refuse(f"the endpoint's reply has fields of another type than the Chat Completions format gives them"
                    f"{': ' + ', '.join(odd) if odd else ''}, which pydantic would quote in a warning when LiteLLM "
                    f"converts the reply, so it was not used: check that {self._hint()} name an endpoint that answers "
                    "in that format")

    def _recording(self, call):
        """`call`, keeping by the id of the call's messages that it was made, the class and status of what it raises
        (the client returns None for a failed call), and the finish reason of the response body (`_after_call`).
        A call that the backend's HTTP client refused a request of (`_CALL.refused`), whatever LiteLLM made of it,
        or that sent no request through that client (LiteLLM may have sent it some other way), fails with a stop."""
        errors, finishes, lock = self._errors, self._finishes, self._errors_lock

        def recorded(**kwargs):
            ident = id(kwargs.get("messages"))
            with lock:
                errors[ident] = _Failure("no response", None, "failed")
                if ident not in self._call_threads:  # counted until `_send` is back: the client logs after the call
                    self._call_threads[ident] = threading.get_ident()
                    self._thread(self._call_threads[ident], 1)
            _BODY.finish = _UNREAD
            _CALL.backend, _CALL.sent, _CALL.status, _CALL.refused = self, False, None, None
            raised = failure = None
            try:
                response = call(**kwargs)
            except Exception as error:
                raised, failure = error, _error(error)
            finally:
                _CALL.backend = None
            if (stop := _CALL.refused) is None and not _CALL.sent:
                stop = (f"a call {'returned' if failure is None else f'failed ({failure})'} without sending its "
                        "request through the backend's HTTP client, so LiteLLM may have sent it past the checks of "
                        "that client: check --model and the request settings (--set request.*)")
            with lock:
                if _CALL.sent:
                    self._went_out.add(ident)
                if stop is not None or failure is not None:
                    errors[ident] = failure if stop is None else _Failure(stop, None, "stop")
                else:
                    finishes[ident] = _BODY.finish
            if stop is None and raised is not None:
                raise raised
            return None if stop is not None else response

        return recorded

    def _advice(self, error: _Failure) -> str:
        """What to do when requests keep failing with `error`."""
        flag = self.flags
        if error.name.startswith("not sent"):  # the client did not make the call
            return f"raise {flag['max_tpm']} above the prompt's tokens, or {flag['timeout_s']}"
        if error.status == 429 or "RateLimit" in error.name:
            return (f"lower {flag['max_rpm']}, {flag['max_tpm']} or {flag['workers']} to the endpoint's rate limit, "
                    f"or check {self._hint()}")
        return f"check {self._hint()}"

    def _hint(self) -> str:
        """What to check when calls fail, by how the endpoint is given."""
        return f"{'' if self.base_url is None else self.flags['base_url'] + ', '}--model and ${self.key_env}"

    def _work(self) -> None:
        with self._errors_lock:
            self._thread(threading.get_ident(), 1)
        try:
            while (request := self._next()) is not None:
                try:
                    response, error, finish, sent = self._send(request)
                except Exception as raised:  # never lose a request: a failure of this call, which may have sent it
                    response, error, finish, sent = None, _Failure(type(raised).__name__, None, "failed"), _UNREAD, True
                with self._lock:
                    self._in_flight -= 1
                    self._sent += sent
                    try:
                        if not self._closed:
                            self._settle(request, response, error, finish)
                    except Exception as raised:  # neither answered nor queued: stop, so that poll cannot hang
                        self._stop(f"the api backend failed on a call ({type(raised).__name__}); rerun to resume")
                    last = self._closed and not self._in_flight
                    self._lock.notify_all()
                if last:
                    self._close_http()
        finally:
            with self._errors_lock:
                self._thread(threading.get_ident(), -1)

    def _next(self) -> Request | None:
        """The next request to send, counted in flight; waits while there is none. None once closed. --max-requests
        counts the requests sent and those in flight (which may send theirs): a call that sent nothing (the client
        did not make it) frees its place."""
        with self._lock:
            while not self._closed:
                now = time.monotonic()
                while self._delayed and self._delayed[0][0] <= now:
                    self._ready.append(heapq.heappop(self._delayed)[2])
                if self._ready and self._stopped is None:
                    if self.max_requests is None or self._sent + self._in_flight < self.max_requests:
                        self._in_flight += 1
                        return self._ready.popleft()
                    if not self._in_flight:
                        self._stop(f"{self.flags['max_requests']} reached ({counted(self._sent, 'request')} sent); "
                                   "rerun to resume")
                wait = self._delayed[0][0] - now if self._delayed and self._stopped is None else None
                self._lock.wait(wait)
        return None

    def _send(self, request: Request) -> tuple[Any, _Failure | None, object, bool]:
        """One call: (the response or None if it failed, the error the call raised or None, the finish reason in the
        response body or _UNREAD, whether its request was sent). The client's history is emptied after each call."""
        client = self._client
        if client is None:  # closed meanwhile
            return None, None, _UNREAD, False
        messages = list(request.chat)  # its own list: the id that finds the call's error
        payload = {"model": self.model, "messages": messages, **self._settings.request,
                   **(self._settings.retry_request if request.attempt > 1 else {})}
        try:
            response = client.make_requests([payload], sanitize=False)[0]
        except Exception as raised:  # the client returns None for a failed call; anything it raises is a failure too
            response = None
            with self._errors_lock:
                self._errors.setdefault(id(messages), _Failure(type(raised).__name__, None, "failed"))
        finally:
            client.history.clear()  # in case the client still keeps one
            with self._errors_lock:
                if (thread := self._call_threads.pop(id(messages), None)) is not None:
                    self._thread(thread, -1)
        ident = id(messages)
        with self._errors_lock:
            sent = ident in self._went_out
            self._went_out.discard(ident)
            return response, self._errors.pop(ident, None), self._finishes.pop(ident, _UNREAD), sent

    def _settle(self, request: Request, response, error, finish=_UNREAD) -> None:
        """Keep the reply of a call, or the refusal, or send a failed request again later, or stop (the caller holds
        the lock)."""
        retry = request.attempt > 1 and bool(self._settings.retry_request)
        ident = (request.key, request.attempt)
        try:
            reply = None if response is None else to_reply(request, response, self._settings.answer_after, finish)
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
            error = _Failure(f"not sent: a request above {self.flags['max_tpm']}, or a rate-limit wait above "
                             f"{self.flags['timeout_s']}", None, "failed")
        if error.outcome == "stop":
            self._stop(error.name)
            return
        if error.outcome != "failed":
            self._failed.discard(ident)
            self._refuse(request, retry, error)
            return
        second = ident in self._failed
        self._failed.add(ident)
        self._in_a_row += 1
        if second or self._in_a_row >= self.max_consecutive_failures:
            self._stop(f"{counted(len(self._failed), 'request')} failed ({error}): {self._advice(error)}; rerun to "
                       "resume")
        else:
            self._resend(request, error)

    def _refuse(self, request: Request, retry: bool, error: _Failure) -> None:
        """Settle a request the endpoint refused (outcome "refused"), or hold it back (outcome "maybe"; the caller
        holds the lock)."""
        refusal = Reply(key=request.key, attempt=request.attempt, text=None, reasoning=None, finish_reason=ERROR,
                        prompt_tokens=None, cached_tokens=None, output_tokens=None, reasoning_tokens=None, model=None)
        if error.outcome == "refused":
            self._replies.append(refusal)
            return
        self._held.append((retry, refusal))  # also once the kind had replies: the endpoint may refuse all now
        refused = self._refused.setdefault(retry, set())
        refused.add(request.key)
        if len(refused) >= self.max_consecutive_failures:
            what, where = ("retry_request attempt", "retry_request") if retry else ("request", "request")
            self._stop(f"the endpoint refused {counted(len(refused), what)} and answered none ({error}): check the "
                       f"request settings (--set {where}.*), {self._hint()}; rerun to resume")

    def _resend(self, request: Request, error: _Failure) -> None:
        """Send a failed request again after RETRY_DELAY_S (the caller holds the lock); the warning is left out once
        --max-requests is used up, as the run then stops instead."""
        if self.max_requests is None or self._sent + self._in_flight < self.max_requests:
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
