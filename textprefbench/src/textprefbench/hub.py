"""Where the benchmark lives on the Hugging Face Hub, its download, and the check of files against MANIFEST.json.

A download is a folder holding MANIFEST.json ({"files": {path: {bytes, sha256, …}}}) and the files of some parts.
Every file is checked against MANIFEST.json before it is read: its size each time, its SHA-256 once per process.
Nothing is ever imported or run from a download.
"""
from __future__ import annotations

import contextlib
import errno
import fnmatch
import hashlib
import os
import re
import socket
import ssl
import sys
import threading
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TypeVar

from textprefbench import datasets, fileio
from textprefbench.errors import (
    NOT_WRITABLE,
    NO_SPACE,
    InputError,
    IntegrityError,
    RunStopped,
    say,
    unwritable,
    warn,
    writing,
)

REPO_ID = "acruz/TextPrefBench"
TESTED_REVISION = "c7834caeed7829b1aca2813b76ed84260c4294b0"  # bumped per release with known_manifests.json
PARTS = {"core": ["MANIFEST.json", "reference_results.json", "matched_results.json", "data/core/**",
                  "linking/keys/*/user_order_*.npy"],
         "baselines": ["weights/**", "predictions/**"],
         "linking": ["linking/**"]}
SOURCE = ".textprefbench/source.json"  # what `download(local_dir=…)` fetched: repo, revision, parts, version
CACHE_FOLDER = "datasets--" + REPO_ID.replace("/", "--")  # the repo's folder in the Hugging Face cache
LOCK_TIMEOUT = 3600.0  # seconds a download into a local_dir waits for another one into the same folder
T = TypeVar("T")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SOCKET_ERRORS = (ConnectionError, TimeoutError, socket.gaierror, ssl.SSLError)  # network errors with an errno
_UNREACHABLE = frozenset({errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN, errno.EHOSTDOWN})
_checked: dict[tuple, str] = {}  # fileio.content_key -> sha256 of files checked by this process
_ERROR_TEXT_CHARS = 300  # error text kept in a RunStopped message
_HUB_SETTINGS = threading.Lock()  # held by a call into huggingface_hub while it changes the client's global settings
_undo: list[Callable[[], None]] = []  # what restores the settings of the call that holds _HUB_SETTINGS


def _after_fork() -> None:
    """In a forked child: a new lock and the settings from before the call that held it at the fork (that call's
    thread is not in the child)."""
    global _HUB_SETTINGS
    _HUB_SETTINGS = threading.Lock()
    while _undo:
        _undo.pop()()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def download(*, revision: str | None = None, local_dir: Path | None = None,
             include: Sequence[str] = ("core",), offline: bool | None = None) -> Path:
    """Fetch the parts `include` ("core", "baselines", "linking" or "all") at `revision` (None: the tested one) into
    the Hugging Face cache or `local_dir`, check their files against MANIFEST.json, and return the folder.

    A branch or tag is resolved to its commit first, so that all files come from one commit. Online, the
    MANIFEST.json of a `local_dir` is always fetched again (the Hub client would return the file on disk when it
    cannot reach the Hub), so a folder is recorded as a commit (SOURCE, bound to the MANIFEST.json bytes checked)
    only after the Hub served it; a folder of another revision is refused. Online, downloads into one `local_dir`
    take turns under its MANIFEST lock. `offline` (None: $HF_HUB_OFFLINE): only files on disk; a `local_dir` then
    holds the commit `folder_commits` finds, which a `revision` given must be.
    """
    offline = is_offline(offline)
    parts, patterns = _parts(include)
    local = Path(local_dir).resolve() if local_dir is not None else None
    with contextlib.ExitStack() as stack:
        if local is not None and not offline:
            with writing(f"cannot write {local}", "download to another --local-dir"):
                local.mkdir(parents=True, exist_ok=True)
                stack.enter_context(datasets.manifest_lock(local, LOCK_TIMEOUT,
                                                           waiting=f"Waiting for another download into {local}"))
        return _download(revision, local, parts, patterns, offline)


def _download(revision: str | None, local: Path | None, parts: list[str], patterns: list[str],
              offline: bool) -> Path:
    from huggingface_hub import constants, hf_hub_download, snapshot_download

    previous = _read_source(local, current=False) if local is not None else None  # a download repairs it
    requested = revision or TESTED_REVISION
    commit = _requested_commit(requested, offline, local, previous)
    target = commit or requested

    def get_manifest() -> str:  # a local_dir's, fetched again online: the Hub client would return the file on disk
        return hf_hub_download(REPO_ID, "MANIFEST.json", repo_type="dataset", revision=target, local_dir=local,
                               local_files_only=offline, force_download=local is not None and not offline)

    manifest_path = Path(_hub_call(get_manifest, target, offline))
    manifest, manifest_sha256 = _read_manifest(manifest_path)
    if offline and local is not None:
        commit = _offline_commit(local, revision)
    missing = [entry["bytes"] for rel, entry in manifest["files"].items()
               if _selected(rel, patterns) and not (manifest_path.parent / rel).is_file()]
    if missing and not offline:
        size = f"{sum(missing) / 1e6:.0f} MB" if sum(missing) >= 1e6 else f"{sum(missing) / 1e3:.0f} kB"
        say(f"Downloading TextPrefBench {target[:7]} ({size}) to {local or constants.HF_HUB_CACHE}")
    root = Path(_hub_call(lambda: snapshot_download(REPO_ID, repo_type="dataset", revision=target,
                                                    allow_patterns=patterns, local_dir=local,
                                                    local_files_only=offline), target, offline))
    if local is None:
        commit = commit or resolved_revision(root)
        if not offline and commit is not None and commit != requested:
            _record_ref(root, requested, commit)
    if commit is not None and commit != TESTED_REVISION:
        _warn_untested(commit)
    for rel, entry in sorted(manifest["files"].items()):
        if _selected(rel, patterns):
            _check_or_repair(root, rel, entry, commit, local, offline)
    if local is not None and commit is not None:
        _write_source(local, commit, sorted(set(previous["parts"] if previous is not None else []) | set(parts)),
                      manifest_sha256)
    return root


def _requested_commit(requested: str, offline: bool, local: Path | None, previous: dict | None) -> str | None:
    """The commit of `requested`; None offline into a `local_dir`, whose MANIFEST.json decides (`_offline_commit`).
    InputError for a branch or tag offline into a `local_dir`, or a commit other than the one it holds."""
    if offline and local is not None:
        if not _COMMIT.fullmatch(requested):
            raise InputError(f"offline, --revision {requested} cannot be resolved to a commit: pass a commit, or "
                             "leave out --revision")
        return None
    commit = _commit(requested, offline)
    if previous is not None and commit is not None and previous["revision"] != commit:
        raise InputError(f"{local} holds revision {previous['revision'][:7]}, not {commit[:7]}: use another "
                         "--local-dir")
    return commit


def _write_source(local: Path, commit: str, parts: list[str], manifest_sha256: str) -> None:
    """Record `commit` for the MANIFEST.json bytes read and checked; RunStopped if another program changed them."""
    from textprefbench._version import __version__

    if _manifest_sha256(local) != manifest_sha256:
        raise RunStopped(f"{local / 'MANIFEST.json'} changed during the download (another program writes to "
                         f"{local}): download again once it is done")
    with writing(f"cannot write {local / SOURCE}", "download to another --local-dir"):
        fileio.write_json_atomic(local / SOURCE, {"repo": REPO_ID, "revision": commit, "parts": parts,
                                                  "manifest_sha256": manifest_sha256, "version": __version__})


def _check_or_repair(root: Path, rel: str, entry: Mapping, commit: str | None, local: Path | None,
                     offline: bool) -> None:
    """`check_file`; online, a file that differs is fetched once more first: the Hub client keeps a file on disk
    without hashing it."""
    try:
        check_file(root, rel, entry, revision=commit, local_dir=local is not None)
    except IntegrityError:
        if offline:
            raise
        from huggingface_hub import hf_hub_download

        _hub_call(lambda: hf_hub_download(REPO_ID, rel, repo_type="dataset", revision=commit, local_dir=local,
                                          force_download=True), commit)
        check_file(root, rel, entry, revision=commit, local_dir=local is not None)


def _record_ref(snapshot: Path, revision: str, commit: str) -> None:
    """Record branch or tag `revision` -> `commit` in the cache's refs/, as the Hub client does for a download by
    branch, so that the branch is found offline; a read-only cache is left as it is."""
    refs = Path(snapshot).parents[1] / "refs"
    path = refs / revision
    try:
        if path.resolve().is_relative_to(refs.resolve()) and (not path.is_file() or path.read_text() != commit):
            fileio.write_atomic(path, lambda temporary: temporary.write_text(commit))
    except OSError:
        pass


def locate(data: Path | str | None = None, *, revision: str | None = None, include: Sequence[str] = ("core",),
           offline: bool | None = None) -> Path:
    """The benchmark folder: `data` (a download or dataset directory) > $TEXTPREFBENCH_DATA > the Hugging Face cache
    at `revision` (None: the tested one; a commit, or any revision offline) > a download. A `revision` given with a
    folder must be the folder's. `offline` None means $HF_HUB_OFFLINE; offline and not on disk is an InputError.
    """
    if data is not None or os.environ.get("TEXTPREFBENCH_DATA"):
        where = "--data" if data is not None else "TEXTPREFBENCH_DATA"
        root = Path(data if data is not None else os.environ["TEXTPREFBENCH_DATA"])
        if not (root / "MANIFEST.json").is_file():
            raise InputError(f"{where} {root} holds no MANIFEST.json: pass a benchmark download (`textprefbench "
                             "download --local-dir DIR`) or a dataset directory")
        root = root.resolve()
        if revision is not None:
            _check_folder_revision(root, revision, where, is_offline(offline))
        return root
    again = "" if revision is None else f" --revision {revision}"
    revision = revision or TESTED_REVISION
    offline = is_offline(offline)
    parts, patterns = _parts(include)
    if offline or _COMMIT.fullmatch(revision):
        if (cached := _cached(revision, patterns)) is not None:
            if (held := resolved_revision(cached)) != TESTED_REVISION:
                _warn_untested(held or revision)
            return cached
    if offline:
        raise InputError(f"the benchmark ({', '.join(parts)} at {revision[:7]}) is not in the Hugging Face "
                         f"cache and the network is off: run `textprefbench download{again}` with network, or pass "
                         "--data with a download")
    return download(revision=revision, include=include, offline=False)


def _check_folder_revision(root: Path, revision: str, where: str, offline: bool) -> None:
    """InputError unless the folder `root` holds `revision`."""
    commits = folder_commits(root)
    if not commits:
        raise InputError(f"--revision {revision} does not apply to {where} {root}, which records no revision: leave "
                         f"out one of them")
    if not _COMMIT.fullmatch(revision) and offline:
        raise InputError(f"offline, --revision {revision} cannot be checked against {where} {root}: pass its commit, "
                         "or leave out one of them")
    commit = _commit(revision, offline)
    if commit not in commits:
        raise InputError(f"{where} {root} holds revision {commits[-1][:7]}, not {revision}: leave out --revision, or "
                         f"pass a download of {revision}")


def folder_commits(root: Path) -> list[str]:
    """The commits the folder `root` holds: its snapshot name or SOURCE, else, for a plain copy, those that served its
    MANIFEST.json (resources/known_manifests.json, oldest first); [] for a dataset directory."""
    from textprefbench import identity

    if (held := resolved_revision(root)) is not None:
        return [held]
    known = identity.known_manifest(fileio.sha256_file(Path(root) / "MANIFEST.json"))
    return [commit for commit in (known or {}).get("revisions", []) if commit]


def _offline_commit(local: Path, revision: str | None) -> str | None:
    """Offline, the commit of the `local_dir` `local` (the tested one, else the latest; None for a dataset
    directory); InputError if `revision` is given and not one of them."""
    commits = folder_commits(local)
    if revision is None:
        return TESTED_REVISION if TESTED_REVISION in commits else (commits[-1] if commits else None)
    if revision in commits:
        return revision
    if commits:
        raise InputError(f"{local} holds revision {commits[-1][:7]}, not {revision[:7]}: use another --local-dir")
    raise InputError(f"offline, --revision {revision[:7]} cannot be checked against {local}, which records no "
                     "revision and whose MANIFEST.json is not a known one: leave out --revision, or download with "
                     "network")


def resolved_revision(root: Path) -> str | None:
    """Commit of a download: its Hugging Face snapshot folder name or SOURCE, else None."""
    root = Path(root)
    if _snapshot(root):
        return root.name
    source = _read_source(root)
    return source["revision"] if source is not None else None


def _snapshot(root: Path) -> bool:
    """Whether `root` is a snapshot of the benchmark in a Hugging Face cache (a local_dir named so is not)."""
    return root.parent.name == "snapshots" and root.parent.parent.name == CACHE_FOLDER and bool(
        _COMMIT.fullmatch(root.name))


def is_offline(offline: bool | None = None) -> bool:
    """`offline`, or if None, whether $HF_HUB_OFFLINE is set (1, true, yes or on)."""
    if offline is not None:
        return bool(offline)
    return os.environ.get("HF_HUB_OFFLINE", "").strip().upper() in {"1", "ON", "YES", "TRUE"}


def check_file(root: Path, rel: str, entry: Mapping, *, revision: str | None = None,
               local_dir: bool | None = None) -> Path:
    """`root/rel`, its size and SHA-256 checked against its MANIFEST.json `entry` (hashed once while the file stays
    the same): IntegrityError if it differs, InputError if it is missing. `local_dir`: whether `root` is a
    `download(local_dir=…)` (None: whether it has SOURCE), for the advice."""
    path = Path(root) / rel
    try:
        stat = path.stat()
    except FileNotFoundError:
        raise InputError(f"{rel} is missing from {root}: download the part that holds it "
                         f"(`textprefbench download --include {part_of(rel) or 'all'}`)") from None
    sha256 = None
    if stat.st_size == entry.get("bytes"):  # on every call: a digest checked before may be another entry's
        key = fileio.content_key(path, stat)
        sha256 = _checked.get(key) if key is not None else None
        if sha256 is None:
            sha256 = fileio.sha256_file(path)
            if key is not None:
                _checked[key] = sha256
    if sha256 is None or sha256 != entry.get("sha256"):
        raise IntegrityError(f"{rel} differs from MANIFEST.json: {_repair(Path(root), rel, revision, local_dir)}")
    return path


def _repair(root: Path, rel: str, revision: str | None, local: bool | None) -> str:
    """How to replace a damaged file `rel` of `root`: a download fetches it again (`_check_or_repair`); a plain copy
    has nothing to fetch it from."""
    part = part_of(rel)
    include = f" --include {part}" if part not in (None, "core") else ""
    snapshot = _snapshot(root)
    if local is None:
        try:
            local = not snapshot and _read_source(root) is not None
        except InputError:
            local = False
    if revision is None and not snapshot and not local:
        return (f"copy it again from where {root} came from, or download the benchmark with `textprefbench download "
                f"--local-dir DIR{include}` and pass --data DIR")
    again = f" --revision {revision}" if revision else ""
    where = f" --local-dir {root}" if local else ""
    return f"download again with `textprefbench download{again}{where}{include}`"


def fetch(root: Path, rel: str, revision: str) -> Path | None:
    """Fetch one file of a `download` (cache or `local_dir`) at `revision`, unchecked; None for a copy or a dataset
    directory."""
    from huggingface_hub import hf_hub_download

    root = Path(root)
    if resolved_revision(root) is None:
        return None
    snapshot = _snapshot(root)
    say(f"Downloading {rel} of TextPrefBench {revision[:7]}")
    return Path(_hub_call(lambda: hf_hub_download(REPO_ID, rel, repo_type="dataset", revision=revision,
                                                  cache_dir=root.parents[2] if snapshot else None,
                                                  local_dir=None if snapshot else root), revision))


def part_of(rel: str) -> str | None:
    """The part whose patterns select `rel` (the first one), else None."""
    return next((part for part, patterns in PARTS.items() if _selected(rel, patterns)), None)


def _parts(include: Sequence[str]) -> tuple[list[str], list[str]]:
    """(the parts `include` names, their file patterns)."""
    if isinstance(include, str):
        include = [include]
    if unknown := sorted(set(include) - set(PARTS) - {"all"}):
        raise InputError(f"unknown part {', '.join(unknown)}: use {', '.join(PARTS)} or all")
    parts = list(PARTS) if "all" in include else [part for part in PARTS if part in include]
    return parts, [pattern for part in parts for pattern in PARTS[part]]


def _selected(rel: str, patterns: Sequence[str]) -> bool:
    """fnmatch, as the Hub's allow_patterns: `*` also matches "/"."""
    return any(fnmatch.fnmatchcase(rel, pattern) for pattern in patterns)


def _commit(revision: str, offline: bool) -> str | None:
    """The commit of `revision`: itself if a commit; online, asked from the Hub; offline, None (the cache knows it)."""
    if _COMMIT.fullmatch(revision):
        return revision
    if offline:
        return None
    from huggingface_hub import HfApi

    return _hub_call(lambda: HfApi().dataset_info(REPO_ID, revision=revision).sha, revision)


def _cached(revision: str, patterns: Sequence[str]) -> Path | None:
    """The Hugging Face cache snapshot of `revision` if it holds every file of `patterns`."""
    from huggingface_hub import try_to_load_from_cache

    found = try_to_load_from_cache(REPO_ID, "MANIFEST.json", revision=revision, repo_type="dataset")
    if not isinstance(found, str):
        return None
    root = Path(found).parent
    try:
        files = _read_manifest(Path(found))[0]["files"]
    except IntegrityError:
        return None
    return root if all((root / rel).is_file() for rel in files if _selected(rel, patterns)) else None


def _read_manifest(path: Path) -> tuple[dict, str]:
    """(the MANIFEST.json `path`, `datasets.parse_manifest`, the SHA-256 of the bytes read)."""
    try:
        raw = path.read_bytes()
    except OSError:
        raw = b""
    return datasets.parse_manifest(raw, path), hashlib.sha256(raw).hexdigest()


def _read_source(root: Path, *, current: bool = True) -> dict | None:
    """The download record (SOURCE) of `root`, or None; InputError if it is not one or, if `current`, was written for
    another MANIFEST.json."""
    path = Path(root) / SOURCE
    if not fileio.exists(path):
        return None
    source = fileio.read_json(path, "download to another --local-dir")
    if (not isinstance(source, dict) or source.get("repo") != REPO_ID or not isinstance(source.get("parts"), list)
            or not _COMMIT.fullmatch(str(source.get("revision")))
            or not _SHA256.fullmatch(str(source.get("manifest_sha256")))):
        raise InputError(f"{path} is not a textprefbench download record: download to another --local-dir")
    if current and source["manifest_sha256"] != _manifest_sha256(Path(root)):
        revision = source["revision"]
        raise InputError(f"{path} records revision {revision[:7]} for another MANIFEST.json: download it again with "
                         f"`textprefbench download --revision {revision} --local-dir {root}`, or delete {path} if "
                         "the folder now holds a copy of another revision")
    return source


def _manifest_sha256(root: Path) -> str | None:
    try:
        return fileio.sha256_file(root / "MANIFEST.json")
    except FileNotFoundError:
        return None


def _warn_untested(revision: str) -> None:
    from textprefbench._version import __version__

    warn(f"revision {revision[:7]} is untested with textprefbench {__version__} (tested: {TESTED_REVISION[:7]}); it "
         "works if its MANIFEST.json lists the files and columns this version reads")


def _hub_call(call: Callable[[], T], revision: str, offline: bool = False) -> T:
    """`call()` into huggingface_hub at `revision`, its failures as package errors:
    - a revision, file or repository the Hub does not show (HTTP 401/403 too), offline and not on disk, a folder
      without write permission -> InputError; a full disk or quota -> RunStopped;
    - a network or Hub failure -> RunStopped: OSError, the transport errors of httpx or httpx2 (not OSErrors), the
      RuntimeError of an HTTP client closed after a failure or of a failed hf_xet transfer, also wrapped in the
      ValueError of a forced download.
    Other local OSErrors (disk I/O) and anything else (a bug) propagate."""
    from huggingface_hub.utils import (
        EntryNotFoundError,
        LocalEntryNotFoundError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )

    try:
        with _hub_settings(offline):
            return _unwrapped(call)
    except RevisionNotFoundError:
        raise InputError(f"{REPO_ID} has no revision {revision!r}: use a branch, tag or commit of it") from None
    except RepositoryNotFoundError as error:  # also GatedRepoError, and HTTP 401 on repository URLs
        raise InputError(f"{REPO_ID} was not found or is not accessible{_status(error)}: check HF_TOKEN (unset an "
                         "invalid token; the benchmark needs none)") from None
    except LocalEntryNotFoundError as error:
        if offline:
            raise InputError("the benchmark files are not on disk and the network is off: run `textprefbench "
                             "download` with network, or pass --data with a download") from None
        raise _stopped(error) from None
    except EntryNotFoundError:
        raise InputError(f"{REPO_ID} at {revision[:7]} lacks a file this textprefbench reads: use the tested "
                         f"revision {TESTED_REVISION[:7]}, or upgrade the package") from None
    except _network_errors() as error:
        if (failure := _failure(error, revision)) is None:
            raise
        raise failure from None


def _unwrapped(call: Callable[[], T]) -> T:
    """`call()`; the ValueError a forced download raises from a failed lookup is raised as that failure."""
    try:
        return call()
    except ValueError as error:
        if not isinstance(error.__cause__, _network_errors()):
            raise
        raise error.__cause__ from None


@contextlib.contextmanager
def _hub_settings(offline: bool) -> Iterator[None]:
    """For one call: with `offline`, huggingface_hub's own offline flag on (`local_files_only` alone does not keep
    it off the network: 2.x fetches a list of agents for request headers unless `constants.HF_HUB_OFFLINE`, read
    from $HF_HUB_OFFLINE only at import, is set); progress bars only on a terminal (in a log each update adds a
    line), unless HF_HUB_DISABLE_PROGRESS_BARS decides. Both are process-wide, so calls from several threads take
    turns (`_HUB_SETTINGS`)."""
    from huggingface_hub import constants
    from huggingface_hub.utils import are_progress_bars_disabled, disable_progress_bars, enable_progress_bars

    with _HUB_SETTINGS:
        before = constants.HF_HUB_OFFLINE
        quiet = not (getattr(sys.stderr, "isatty", lambda: False)() or "HF_HUB_DISABLE_PROGRESS_BARS" in os.environ
                     or are_progress_bars_disabled())

        def undo() -> None:
            constants.HF_HUB_OFFLINE = before
            if quiet:
                enable_progress_bars()

        _undo.append(undo)  # from before the changes until after their undoing: a child forked at any point undoes them
        constants.HF_HUB_OFFLINE = before or offline
        if quiet:
            disable_progress_bars()
        try:
            yield
        finally:
            undo()
            _undo.clear()  # the one entry: calls take turns


def _failure(error: BaseException, revision: str) -> InputError | RunStopped | OSError | None:
    """The package error for an OSError, RuntimeError or HTTP client error of huggingface_hub; None: it propagates
    (a bug, or a local system error)."""
    status = getattr(getattr(error, "response", None), "status_code", None)
    if status in (401, 403):
        return InputError(f"{REPO_ID} at {revision[:7]} is not accessible (HTTP {status}): check HF_TOKEN (unset an "
                          "invalid token; the benchmark needs none)")
    if (isinstance(error, OSError) and error.errno is not None and not isinstance(error, _SOCKET_ERRORS)
            and error.errno not in _UNREACHABLE):  # a local system error
        if error.errno in NO_SPACE | NOT_WRITABLE:
            return unwritable(error, "cannot store the benchmark files", "fix the permissions, or download to "
                              "another folder (--local-dir, or HF_HUB_CACHE)")
        return None
    if isinstance(error, RuntimeError) and "client has been closed" not in str(error) and not _from_xet(error):
        return None
    return _stopped(error)


def _from_xet(error: BaseException) -> bool:
    """Whether `error` came through huggingface_hub's `xet_get`: hf_xet, which fetches the files stored on Xet (the
    benchmark's Parquet files), reports a failed transfer as a plain RuntimeError."""
    return any(frame.f_code.co_name == "xet_get" for frame, _ in traceback.walk_tb(error.__traceback__))


def _network_errors() -> tuple[type[BaseException], ...]:
    """OSError, RuntimeError and the HTTPError base of the HTTP clients already imported (the one in use is)."""
    clients = (sys.modules.get(name) for name in ("httpx", "httpx2", "requests"))
    return (OSError, RuntimeError) + tuple(client.HTTPError for client in clients
                                           if client is not None and isinstance(getattr(client, "HTTPError", None),
                                                                                type))


def _status(error: BaseException) -> str:
    """" (HTTP <status>)" of an HTTP error that has a response, else ""."""
    status = getattr(getattr(error, "response", None), "status_code", None)
    return f" (HTTP {status})" if isinstance(status, int) else ""


def _stopped(error: BaseException) -> RunStopped:
    text = " ".join(str(error).split())
    text = text[:_ERROR_TEXT_CHARS] + "…" if len(text) > _ERROR_TEXT_CHARS else text
    return RunStopped(f"download from the Hugging Face Hub failed ({type(error).__name__}{': ' + text if text else ''})"
                      ": check the network and rerun; files already fetched are kept")
