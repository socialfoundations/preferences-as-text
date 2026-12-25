"""Per-model settings: how to switch reasoning on, where the answer starts, sampling, engine and request options.

`llm/models/default.toml` applies to every vLLM model, `llm/models/api/default.toml` to every API (and stub) model. A
file of the same folder whose name occurs in the model's name adds to it, and `--set section.key=value` overrides
both. A new model therefore needs no code, and often no file. A `[profile]` table of a file holds the settings that
differ for the profile task (`textprefbench profile`), whose prompts hold all of a user's reviews.
"""
from __future__ import annotations

import copy
import datetime
import json
import math
import re
import tomllib
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from textprefbench.errors import InputError, check_int
from textprefbench.text.parse import SCORING_RULE

MODELS = Path(__file__).parent / "models"
BACKENDS = ("vllm", "api", "stub")
TASKS = ("score", "profile")
PROFILE = "profile"  # the table of a settings file that applies to the profile task only
_BACKEND_SECTIONS = {"vllm": ("template", "sampling", "engine"), "api": ("request", "retry_request")}  # of one backend
KEY = re.compile(r"[\w-]+(\.[\w-]+)*", re.ASCII)  # a dotted settings key, e.g. sampling.max_tokens
HUB_ID = re.compile(r"[\w.-]+/[\w.-]+")  # a Hugging Face model id, org/name
COMMIT = re.compile(r"[0-9a-f]{40}")  # a full commit of a Hub repository
_DATES = (datetime.date, datetime.time)  # datetime.datetime is a date
# Request fields the backend sets itself (also in extra_body, which the client merges into the payload).
_PAYLOAD = {"model": "--model", "messages": "the benchmark's prompts",
            "stream": "the backend, which reads whole replies"}
# Call arguments the backend binds to every call (a request field of the same name would replace them), and those
# that send the request to another model or provider than --model (deployment_id: an Azure deployment).
_BOUND = {"timeout": "the backend's timeout", "client": "the backend",
          "logger_fn": "the backend, which reads the provider's finish reason with it",
          "api_version": "$AZURE_API_VERSION", "deployment_id": "--model", "custom_llm_provider": "--model",
          "azure": "--model"}
# Options of LiteLLM and its clients that resend a request or send it to another model; the backend binds no retries
# to every call, so that one call is one request, counted by --max-requests and the confirmation.
_RESENDS = re.compile(r"retr(?:y|ies)|fallback|router|^model_list$", re.IGNORECASE)
_MOCKS = re.compile(r"^mock_", re.IGNORECASE)  # LiteLLM options that answer a call without sending the request
_ENDPOINT = {"api_base", "base_url", "organization", "project"}  # call arguments that pick the endpoint
# Keys that may hold a credential, at any level: HTTP headers, and names of secrets (KEY allows hyphens: x-api-key).
_SECRET = re.compile(r"(?:api|subscription)[_-]?key|secret|password|passwd|authori[sz]ation|credential|bearer|cookie"
                     r"|access[_-]?token|(?:^|[_-])token$|headers$", re.IGNORECASE)
# Sampling options the backend sets itself.
_FIXED_SAMPLING = {"skip_special_tokens": "the vllm backend keeps special tokens, because some models end their "
                                          "reasoning with one"}


@dataclass
class Settings:
    answer_after: str = ""  # the answer is the text after its last occurrence; "" reads the whole reply
    template: dict = field(default_factory=dict)  # arguments of the chat template, such as the reasoning effort (vLLM)
    sampling: dict = field(default_factory=dict)  # vLLM SamplingParams; the model's generation config fills the rest
    engine: dict = field(default_factory=dict)  # vLLM LLM(...) arguments; HARDWARE ones may differ between sessions
    request: dict = field(default_factory=dict)  # Chat Completions fields of every request (API)
    retry_request: dict = field(default_factory=dict)  # fields merged over `request` from the second attempt on (API)
    max_prompt_tokens: int = 0  # profile task: longer profiler prompts are shortened (`text.fit`); 0: no limit

    def update(self, values: dict) -> None:
        """Merge `values` (parsed TOML): sections are updated key by key, nested tables too (a value that is not a
        table replaces the old one, lists included); answer_after and max_prompt_tokens are replaced."""
        names = list(asdict(self))
        for key, value in values.items():
            if key not in names:
                raise InputError(f"unknown setting {key!r}: use one of {', '.join(names)}")
            current = getattr(self, key)
            if key == "max_prompt_tokens":
                value = check_int(value, "max_prompt_tokens (0: no limit)")
            if not isinstance(value, type(current)):
                raise InputError(f"{key} must be text" if key == "answer_after" else f"set {key}.<name>, not {key}")
            if isinstance(current, dict):
                _merge(current, value)
            else:
                setattr(self, key, value)


def _merge(current: dict, values: dict) -> None:
    """Update `current` with `values` key by key, recursing into tables that both have, so that a nested key (e.g.
    `--set engine.compilation_config.cudagraph_mode=NONE`) replaces only itself."""
    for key, value in values.items():
        if isinstance(value, dict) and isinstance(current.get(key), dict):
            _merge(current[key], value)
        else:
            current[key] = copy.deepcopy(value)


def model_name(model: str) -> str:
    """The last part of a Hub id or folder; for a folder of the Hugging Face cache, the model it belongs to."""
    path = Path(model)
    return path.parent.parent.name if path.parent.name == "snapshots" else path.name


def _folder(backend: str) -> Path:
    if backend not in BACKENDS:
        raise InputError(f"unknown backend {backend!r}: use one of {', '.join(BACKENDS)}")
    return MODELS if backend == "vllm" else MODELS / "api"


def find_file(model: str, backend: str) -> Path | None:
    """The settings file of a model folder or id: the longest file name in the backend's folder (llm/models/ for
    vllm, llm/models/api/ for api and stub) that is contained in the model's name."""
    folder = _folder(backend)
    name = model_name(model).lower() if model else ""
    matches = [path for path in sorted(folder.glob("*.toml")) if path.stem != "default" and path.stem in name]
    return max(matches, key=lambda path: len(path.stem), default=None)


def _read(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise InputError(f"--settings {path}: no such file") from None
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise InputError(f"{path} is not a valid TOML file: {error}") from None


def _override(override: str) -> dict:
    """`KEY=VALUE` parsed as TOML; a VALUE that is not TOML (an unquoted word such as high) is text."""
    key, equals, value = override.partition("=")
    if not equals or not KEY.fullmatch(key):  # the text is not shown: it may hold a credential
        raise InputError("--set: use KEY=VALUE with a dotted settings key, e.g. sampling.max_tokens=8192")
    if value in ("True", "False"):
        value = value.lower()
    try:
        parsed = tomllib.loads(f"{key} = {value}")
    except tomllib.TOMLDecodeError:
        return tomllib.loads(f"{key} = {json.dumps(value)}")
    leaf = parsed
    for part in key.split("."):
        leaf = leaf[part]
    if isinstance(leaf, _DATES):  # a date such as 2026-12-23 stays text, as typed
        return tomllib.loads(f"{key} = {json.dumps(value)}")
    return parsed


def load(model: str, backend: str, file: str | Path | None = None, overrides: Sequence[str] = (), *,
         task: str = "score") -> Settings:
    """The backend's default.toml, then `file` (default: `find_file`), then each `--set KEY=VALUE` override (`--set
    profile.KEY=VALUE` for the profile task only).

    For the profile task, the `[profile]` table of each file applies right after that file, and the one of
    default.toml after the model's own file of the package (`find_file`), whose scoring settings it replaces, but
    before a `file` given by the user, which overrides the package's defaults of both tasks. Sections of the other
    backend are refused (`_refuse_other_backend`).
    """
    if task not in TASKS:
        raise InputError(f"unknown task {task!r}: use one of {', '.join(TASKS)}")
    settings = Settings()
    folder = _folder(backend)
    defaults, own = (_split(_read(path), str(path)) if path else ({}, {})
                     for path in (folder / "default.toml", Path(file) if file else find_file(model, backend)))
    if task != PROFILE:
        order = [defaults[0], own[0]]
    else:  # a file given by the user overrides the profile defaults, the package's model files do not
        order = [*defaults, *own] if file else [defaults[0], own[0], defaults[1], own[1]]
    for values in order:
        settings.update(values)
    for override in overrides:
        values, profile = _split(_override(override), f"--set {override.partition('=')[0]}")
        settings.update(values)
        if task == PROFILE:
            settings.update(profile)
    settings = checked(settings, backend)
    if settings.max_prompt_tokens and task != PROFILE:
        raise InputError("max_prompt_tokens applies to `textprefbench profile` only: set it as "
                         f"{PROFILE}.max_prompt_tokens")
    return settings


def checked(settings: Settings, backend: str) -> Settings:
    """A copy of `settings` as run.json stores it (`_plain`: tuples become lists), with the checks of `load` for
    `backend`. The backends send the requests of such a copy and the runner records it, so that a later
    `Settings.update` of the original changes neither, and passes no check by."""
    if not isinstance(settings, Settings):
        raise InputError(f"the settings must be a Settings (llm.settings.load), not {type(settings).__name__}")
    values, settings = _plain(asdict(settings), "the settings"), Settings()
    settings.update(values)
    _refuse_other_backend(settings, backend)
    for section in ("request", "retry_request"):
        _check_request(section, getattr(settings, section))
    _check_vllm(settings)
    return settings


def same(settings: Settings, description: dict) -> bool:
    """Whether a run description (run.json) records `settings` (`describe`)."""
    described = describe(settings)
    return all(description.get(key) == described.get(key) for key in {*asdict(settings), *described} - {"engine"})


def _refuse_other_backend(settings: Settings, backend: str) -> None:
    """Refuse sections that only the other backend reads (template, sampling, engine: vllm; request, retry_request:
    api and stub)."""
    for owner, sections in _BACKEND_SECTIONS.items():
        if (backend == "vllm") == (owner == "vllm"):
            continue
        if used := [name for name in sections if getattr(settings, name)]:
            raise InputError(f"{', '.join(used)} {'applies' if len(used) == 1 else 'apply'} to the {owner} backend "
                             f"only: remove {'it' if len(used) == 1 else 'them'} from the settings of --backend "
                             f"{backend}")


def _split(values: dict, where: str) -> tuple[dict, dict]:
    """(the settings, the settings of the profile task) of a parsed file or override; the profile table is checked
    whatever the task, so that a mistake in it shows in every run."""
    values = dict(values)
    profile = values.pop(PROFILE, {})
    if not isinstance(profile, dict):
        raise InputError(f"{where}: {PROFILE} must be a table of settings, such as {PROFILE}.engine.max_model_len")
    if PROFILE in profile:
        raise InputError(f"{where}: {PROFILE} tables do not nest")
    values, profile = _plain(values, where), _plain(profile, where, PROFILE)
    Settings().update(profile)
    return values, profile


def _plain(values, where: str, name: str = ""):
    """A copy of `values` as JSON stores it (run.json): tables with text keys, lists (also of a tuple), text, finite
    numbers, true, false and null, subclasses as their plain values (keys too: the checks of a key, such as a
    credential's name, see the text JSON writes); so that a run compares equal to its run.json. Anything else is
    refused: TOML dates and times, nan and inf (which would never equal itself), other objects; naming the key only,
    since a value next to it may be a credential."""
    def inner(key) -> str:
        return f"{name}.{key}" if name else str(key)

    if isinstance(values, dict):
        if any(not isinstance(key, str) for key in values):
            raise InputError(f"{where}: {name or 'the settings'} has a key that is not text, which run.json cannot "
                             "store")
        return {str.__str__(key): _plain(value, where, inner(str.__str__(key))) for key, value in values.items()}
    if isinstance(values, (list, tuple)):
        return [_plain(value, where, inner(index)) for index, value in enumerate(values)]
    if isinstance(values, _DATES):
        raise InputError(f"{where}: {name} is a TOML date or time, which run.json cannot store: quote it")
    if isinstance(values, float) and not math.isfinite(values):
        raise InputError(f"{where}: {name} is nan or infinite, which run.json cannot store: use a finite number")
    for kind in (bool, int, float, str):  # a subclass (an enum, a NumPy float) as the plain value JSON writes
        if isinstance(values, kind):
            return str.__str__(values) if kind is str else kind(values)  # str() of an enum is its name
    if values is None:
        return None
    raise InputError(f"{where}: {name} is a {type(values).__name__}, which run.json cannot store")


def _names(values, prefix: str) -> list[str]:
    """The dotted names of every key in `values`, in nested tables and lists too (`prefix.list[0].key`)."""
    found = []
    items = values.items() if isinstance(values, dict) else enumerate(values) if isinstance(values, list) else ()
    for key, value in items:
        name = f"{prefix}.{key}" if isinstance(values, dict) else f"{prefix}[{key}]"
        if isinstance(values, dict):
            found.append(name)
        found += _names(value, name)
    return found


def _check_request(section: str, values: dict) -> None:
    """Refuse request fields that replace the model, the prompt or the arguments bound to every call, client options
    that answer a call without sending it, resend a request or route it elsewhere, and endpoints or credentials,
    which run.json and leaderboard rows would keep."""
    body = values.get("extra_body")
    for key, source in _PAYLOAD.items():
        for name, where in ((key, values), (f"extra_body.{key}", body if isinstance(body, dict) else {})):
            if key in where:
                raise InputError(f"{section}.{name} is set by {source}: remove it from the settings")
    for key, source in _BOUND.items():
        if key in values:
            raise InputError(f"{section}.{key} is set by {source}: remove it from the settings")
    if found := [key for key in values if _MOCKS.search(key)]:
        raise InputError(f"{', '.join(f'{section}.{key}' for key in found)}: LiteLLM would answer the call itself, "
                         f"without sending the request: remove {'it' if len(found) == 1 else 'them'} from the settings")
    if found := [key for key in values if _RESENDS.search(key)]:
        raise InputError(f"{', '.join(f'{section}.{key}' for key in found)}: the backend sends each request once, "
                         "to --model, and resends a failed one itself within its request limit: remove "
                         f"{'it' if len(found) == 1 else 'them'} from the settings")
    if found := [name for name in _names(values, section) if name.partition(".")[2] in _ENDPOINT
                 or _SECRET.search(name.rpartition(".")[2])]:  # credentials at every level
        raise InputError(f"{', '.join(found)}: settings are saved in run.json, so they hold no endpoint or "
                         "credential; give the endpoint and the name of the variable that holds the key as options "
                         "of the command (--base-url and --api-key-env of textprefbench run)")


def _check_vllm(settings: Settings) -> None:
    """Refuse credentials in the vLLM sections, which run.json keeps (engine options in every session), and the
    sampling options the backend sets itself."""
    for section in ("template", "sampling", "engine"):
        if found := [name for name in _names(getattr(settings, section), section)
                     if _SECRET.search(name.rpartition(".")[2])]:
            raise InputError(f"{', '.join(found)}: settings are saved in run.json, so they hold no credential; give "
                             "a Hugging Face token with the HF_TOKEN environment variable")
    for key, reason in _FIXED_SAMPLING.items():
        if key in settings.sampling:
            raise InputError(f"sampling.{key}: {reason}; remove it from the settings")


def describe(settings: Settings) -> dict:
    """The settings that define a run; engine options may differ between sessions, so they are kept with those.
    Empty request sections and no prompt limit are left out, so that runs of prefs-bench and earlier profile runs
    keep their identity. Values as run.json stores them (`_plain`)."""
    values = _plain(asdict(settings), "the settings")
    del values["engine"]
    for name in ("request", "retry_request", "max_prompt_tokens"):
        if not values[name]:
            del values[name]
    return {**values, "scoring": SCORING_RULE}
