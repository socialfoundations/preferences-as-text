"""Keeps secrets out of the logs of the API backend: the key and the provider tokens, shown as *** in the records
of LiteLLM, llm_api_client and the HTTP libraries (message, traceback and stack) for the rest of the process; the
records those libraries log during a call, withheld whole (they may quote the prompt or the reply); pydantic's
serializer warnings, which quote the start of a reply, not shown; and llm_api_client's usage tracker, which logs every
response, taken off LiteLLM's callbacks."""
from __future__ import annotations

import logging
import os
import re
import sys
import threading
import warnings
from collections.abc import Callable

# Environment variables whose values are redacted too: the provider keys LiteLLM reads (OPENAI_API_KEY, ...) when
# no key is bound, and tokens a client object may have read. Values shorter than SECRET_MIN are left alone.
SECRET_ENV = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD)$", re.IGNORECASE)
SECRET_MIN = 8
# Loggers whose records (and their child loggers') may quote the arguments of a call: older LiteLLM logs every call
# argument at DEBUG.
REDACTED_LOGGERS = ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy", "llm_api_client.api_client", "openai", "httpx",
                    "httpcore")
WITHHELD = "(withheld: logged during an API call, it may quote the prompt or the reply)"
# The start of the warning pydantic shows when an object does not serialize as its model says, quoting the start of
# the object: with some versions of LiteLLM and pydantic, every response does.
SERIALIZER_WARNING = "Pydantic serializer warnings"


class _Redact:
    """Replaces secrets by *** in the records of REDACTED_LOGGERS and of their child loggers (httpcore.http11, …):
    in the message, the traceback and the stack. It works as the record factory, so every handler sees the redacted
    record, logging.lastResort included; a logger's filter would miss its children's records and the traceback."""

    def __init__(self) -> None:
        self.secrets: tuple[str, ...] = ()  # longest first: a secret inside another must not leave its rest
        self._factory: Callable[..., logging.LogRecord] | None = None  # the factory this one wraps, once installed
        self.private: Callable[[int], bool] | None = None  # whether a thread is making a call (`withhold`)

    def install(self) -> None:
        if self._factory is None:
            self._factory = logging.getLogRecordFactory()
            logging.setLogRecordFactory(self._make)

    def _make(self, *args, **kwargs) -> logging.LogRecord:
        assert self._factory is not None
        record = self._factory(*args, **kwargs)
        name = record.name
        if not any(name == logger or name.startswith(logger + ".") for logger in REDACTED_LOGGERS):
            return record
        # The factory runs on the thread that logs (record.thread is None when logging.logThreads is off).
        if self.private is not None and self.private(threading.get_ident()):
            record.msg, record.args, record.exc_info, record.exc_text = WITHHELD, None, None, None
            record.stack_info = None
        elif self.secrets:
            self._scrub(record)
        return record

    def _scrub(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
        except Exception:  # unformattable: the handler would print msg and args as they are
            message = f"{record.msg} {record.args!r}"
        if (hidden := self._hide(message)) != message:
            record.msg, record.args = hidden, None
        if record.exc_info and not record.exc_text:
            text = logging.Formatter().formatException(record.exc_info)
            if (hidden := self._hide(text)) != text:  # the handler prints exc_text and has no exc_info to format again
                record.exc_text, record.exc_info = hidden, None
        if record.stack_info:
            record.stack_info = self._hide(record.stack_info)

    def _hide(self, text: str) -> str:
        for secret in self.secrets:
            text = text.replace(secret, "***")
        return text


_REDACT = _Redact()  # one record factory for the life of the process: never removed, calls may log after close
_REDACT_LOCK = threading.Lock()


def redact(*secrets: str) -> None:
    """Show `secrets` as *** in the records of REDACTED_LOGGERS and their children from now on, for the rest of the
    process."""
    with _REDACT_LOCK:
        _REDACT.secrets = tuple(sorted({*_REDACT.secrets, *secrets}, key=len, reverse=True))
        _REDACT.install()


def withhold(private: Callable[[int], bool]) -> None:
    """From now on, replace the message, traceback and stack of each record of REDACTED_LOGGERS and their children
    that a thread for which `private(thread ident)` holds logs by WITHHELD."""
    with _REDACT_LOCK:
        _REDACT.private = private
        _REDACT.install()


def quiet_serializer() -> None:
    """Show no pydantic serializer warning from now on, for the rest of the process and on every thread: the client's
    history and LiteLLM's logging thread serialize every response, which may quote the reply. A filter of the
    warnings module, which comes before every way of showing a warning (logging.captureWarnings included)."""
    warnings.filterwarnings("ignore", message=SERIALIZER_WARNING)


def secrets(bound: dict) -> set[str]:
    """What the logs must not show: the bound api_key, and the values of the environment variables named like
    SECRET_ENV, which LiteLLM may read."""
    found = {key for key in (bound.get("api_key"),) if isinstance(key, str) and key and key != "EMPTY"}
    for name, value in os.environ.items():
        if SECRET_ENV.search(name) and len(value.strip()) >= SECRET_MIN:
            found |= {value, value.strip()}
    return found


def untrack(client) -> None:
    """Take the usage tracker of an llm_api_client client off LiteLLM's success callbacks. The tracker keeps every
    response, its text included, for the life of the client and logs each one on the root logger at INFO; for a
    model without a price it logs an error on every call instead."""
    tracker = getattr(client, "_tracker", None)
    if tracker is None:
        return
    litellm = sys.modules.get("litellm")
    for name in ("success_callback", "_async_success_callback"):
        callbacks = getattr(litellm, name, None)
        if isinstance(callbacks, list):
            setattr(litellm, name, [found for found in callbacks if getattr(found, "__self__", None) is not tracker])
    tracker._log_response = lambda *args, **kwargs: None  # kept nothing even if LiteLLM copied the callback
