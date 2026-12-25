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
import json
import os
import re
import socket
import ssl
import sys
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TypeVar

from textprefbench import datasets, fileio
from textprefbench.errors import NO_SPACE, NOT_WRITABLE, InputError, IntegrityError, RunStopped, unwritable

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


def download(*, revision: str | None = None, local_dir: Path | None = None,
             include: Sequence[str] = ("core",), offline: bool | None = None) -> Path:
    """Fetch the parts `include` ("core", "baselines", "linking" or "all") at `revision` (None: the tested one) into
    the Hugging Face cache or `local_dir`, check every file of those parts against MANIFEST.json, and return the
    folder.

    A branch or tag is resolved to its commit first, so that all files come from one commit. Online, the
    MANIFEST.json of a `local_dir` is always fetched from the Hub (the Hub client would return the file on disk when
    it cannot reach the Hub), so a folder is recorded as a commit only after the Hub served that commit's
    MANIFEST.json; a cache snapshot is a commit's own folder, used as it is. `local_dir` gets
    `.textprefbench/source.json`, bound to the MANIFEST.json bytes this call read and checked; a folder that holds
    another revision is refused. Online, a download into a `local_dir` holds the folder's MANIFEST lock
    (`datasets.manifest_lock`), so that downloads into one folder run one after the other. `offline`: only files
    already on disk (None means $HF_HUB_OFFLINE); a `local_dir` then holds the commit `folder_commits` finds (none
    for a dataset directory, which gets no source.json), and a `revision` given must be that commit.
    """
    offline = is_offline(offline)
    parts = _parts(include)
    local = Path(local_dir).resolve() if local_dir is not None else None
    with contextlib.ExitStack() as stack:
        if local is not None and not offline:
            try:
                local.mkdir(parents=True, exist_ok=True)
                stack.enter_context(datasets.manifest_lock(local, LOCK_TIMEOUT,
                                                           waiting=f"Waiting for another download into {local}"))
            except OSError as error:
                raise unwritable(error, f"cannot write {local}", "download to another --local-dir") from None
        return _download(revision, local, parts, offline)


def _download(revision: str | None, local: Path | None, parts: list[str], offline: bool) -> Path:
    from huggingface_hub import hf_hub_download, snapshot_download

    patterns = _patterns(parts)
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
        where = local if local is not None else _cache_dir()
        print(f"Downloading TextPrefBench {target[:7]} ({_size(sum(missing))}) to {where}", file=sys.stderr,
              flush=True)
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
    """The commit to download `requested` at (`_commit`); offline into a `local_dir`, None: the folder's, once its
    MANIFEST.json is read (`_offline_commit`). InputError for a branch or tag offline into a `local_dir`, or a commit
    other than the one the `local_dir` holds."""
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
    """Record `commit` for the MANIFEST.json of SHA-256 `manifest_sha256` (the bytes read and checked); RunStopped if
    the folder's MANIFEST.json is no longer those bytes (another program wrote it during the download)."""
    from textprefbench._version import __version__

    if _manifest_sha256(local) != manifest_sha256:
        raise RunStopped(f"{local / 'MANIFEST.json'} changed during the download (another program writes to "
                         f"{local}): download again once it is done")
    try:
        fileio.write_json_atomic(local / SOURCE, {"repo": REPO_ID, "revision": commit, "parts": parts,
                                                  "manifest_sha256": manifest_sha256, "version": __version__})
    except OSError as error:
        raise unwritable(error, f"cannot write {local / SOURCE}", "download to another --local-dir") from None


def _check_or_repair(root: Path, rel: str, entry: Mapping, commit: str | None, local: Path | None,
                     offline: bool) -> None:
    """check_file; online, a file that differs is fetched once more first: the Hub client keeps a file already on
    disk without hashing it, so a changed file would otherwise stay."""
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
    """Record branch or tag `revision` -> `commit` in the cache's refs/ (as the Hub client does when it downloads by
    branch), so that the branch is found offline after a download by commit. A cache without write access is left
    as it is."""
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
    at `revision` (None: the tested one; only a commit, or any revision when offline) > a download (printing one
    line).

    `offline` None means $HF_HUB_OFFLINE. Offline and not on disk -> InputError. A `revision` given with a folder
    must be the folder's (InputError otherwise).
    """
    if data is not None or os.environ.get("TEXTPREFBENCH_DATA"):
        where = "--data" if data is not None else "TEXTPREFBENCH_DATA"
        root = _benchmark_dir(Path(data if data is not None else os.environ["TEXTPREFBENCH_DATA"]), where)
        if revision is not None:
            _check_folder_revision(root, revision, where, is_offline(offline))
        return root
    again = "" if revision is None else f" --revision {revision}"
    revision = revision or TESTED_REVISION
    offline = is_offline(offline)
    parts = _parts(include)
    if offline or _COMMIT.fullmatch(revision):
        if (cached := _cached(revision, _patterns(parts))) is not None:
            if (held := resolved_revision(cached)) != TESTED_REVISION:
                _warn_untested(held or revision)
            return cached
    if offline:
        raise InputError(f"the benchmark ({', '.join(parts)} at {revision[:7]}) is not in the Hugging Face "
                         f"cache and the network is off: run `textprefbench download{again}` with network, or pass "
                         "--data with a download")
    return download(revision=revision, include=include, offline=False)


def _check_folder_revision(root: Path, revision: str, where: str, offline: bool) -> None:
    """InputError unless the folder `root` holds `revision` (`folder_commits`)."""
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
    """The commits the folder `root` is known to hold: its snapshot name or source.json, else, for a plain copy, the
    commits that served its MANIFEST.json (resources/known_manifests.json, oldest first); [] for a dataset
    directory."""
    from textprefbench import identity

    if (held := resolved_revision(root)) is not None:
        return [held]
    known = identity.known_manifest(fileio.sha256_file(Path(root) / "MANIFEST.json"))
    return [commit for commit in (known or {}).get("revisions", []) if commit]


def _offline_commit(local: Path, revision: str | None) -> str | None:
    """Offline, the commit of the `local_dir` `local` (`folder_commits`: the tested one, else the latest; None for a
    dataset directory); InputError if `revision` is given and not one of them."""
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
    """Commit of a download: its Hugging Face snapshot folder name or `.textprefbench/source.json`, else None."""
    root = Path(root)
    if (root.parent.name == "snapshots" and root.parent.parent.name == CACHE_FOLDER
            and _COMMIT.fullmatch(root.name)):
        return root.name
    source = _read_source(root)
    return source["revision"] if source is not None else None


def is_offline(offline: bool | None = None) -> bool:
    """`offline`, or if None, whether $HF_HUB_OFFLINE is set (1, true, yes or on)."""
    if offline is not None:
        return bool(offline)
    return os.environ.get("HF_HUB_OFFLINE", "").strip().upper() in {"1", "ON", "YES", "TRUE"}


def check_file(root: Path, rel: str, entry: Mapping, *, revision: str | None = None,
               local_dir: bool | None = None) -> Path:
    """`root/rel`, after checking its size and SHA-256 against its MANIFEST.json `entry` (once per process, while the
    file stays the same: `fileio.content_key`). IntegrityError if it differs, InputError if it is missing. `local_dir`:
    whether `root` is a `download(local_dir=…)` (None: whether it holds `.textprefbench/source.json`), for the
    advice of the error."""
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
    """How to replace a damaged file `rel` of the folder `root`: a download into the cache or into `--local-dir
    root` fetches a file that differs again (`_check_or_repair`); a plain copy has nothing to fetch it from."""
    part = part_of(rel)
    include = f" --include {part}" if part not in (None, "core") else ""
    snapshot = root.parent.name == "snapshots"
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
    """Fetch one file of a download made by `download` (Hugging Face cache or `local_dir`) at `revision`; None if
    `root` is no such download (a copy or a dataset directory). Not checked: use `check_file`."""
    from huggingface_hub import hf_hub_download

    root = Path(root)
    if resolved_revision(root) is None:
        return None
    snapshot = root.parent.name == "snapshots"
    print(f"Downloading {rel} of TextPrefBench {revision[:7]}", file=sys.stderr, flush=True)
    return Path(_hub_call(lambda: hf_hub_download(REPO_ID, rel, repo_type="dataset", revision=revision,
                                                  cache_dir=root.parents[2] if snapshot else None,
                                                  local_dir=None if snapshot else root), revision))


def part_of(rel: str) -> str | None:
    """The part whose patterns select `rel` (the first one), else None."""
    return next((part for part, patterns in PARTS.items() if _selected(rel, patterns)), None)


def _parts(include: Sequence[str]) -> list[str]:
    if isinstance(include, str):
        include = [include]
    if unknown := sorted(set(include) - set(PARTS) - {"all"}):
        raise InputError(f"unknown part {', '.join(unknown)}: use {', '.join(PARTS)} or all")
    return list(PARTS) if "all" in include else [part for part in PARTS if part in include]


def _patterns(parts: Sequence[str]) -> list[str]:
    return [pattern for part in parts for pattern in PARTS[part]]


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


def _benchmark_dir(path: Path, where: str) -> Path:
    if not (path / "MANIFEST.json").is_file():
        raise InputError(f"{where} {path} holds no MANIFEST.json: pass a benchmark download (`textprefbench download "
                         "--local-dir DIR`) or a dataset directory")
    return path.resolve()


def parse_manifest(raw: bytes, path: Path) -> dict:
    """The MANIFEST.json `path` read as `raw`, checked: a "files" mapping of paths inside its folder to entries with
    a byte count and a SHA-256, else IntegrityError."""
    try:
        manifest = json.loads(raw)
    except ValueError:
        manifest = None
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        raise IntegrityError(f"{path} is not a benchmark MANIFEST.json: download the benchmark again")
    if bad := fileio.outside_paths(manifest["files"]):
        raise IntegrityError(f"{path} lists {bad[0]!r}, a path outside its folder: it is not a benchmark "
                             "MANIFEST.json")
    for rel, entry in manifest["files"].items():
        if not (isinstance(entry, dict) and type(entry.get("bytes")) is int and entry["bytes"] >= 0
                and isinstance(entry.get("sha256"), str) and _SHA256.fullmatch(entry["sha256"])):
            raise IntegrityError(f"{path} lists {rel!r} without its size in bytes and SHA-256: it is not a "
                                 "benchmark MANIFEST.json")
    return manifest


def _read_manifest(path: Path) -> tuple[dict, str]:
    """(the MANIFEST.json `path`, checked by `parse_manifest`, the SHA-256 of the bytes read)."""
    try:
        raw = path.read_bytes()
    except OSError:
        raw = b""
    return parse_manifest(raw, path), hashlib.sha256(raw).hexdigest()


def _read_source(root: Path, *, current: bool = True) -> dict | None:
    """The download record of `root`, None if it has none; InputError if it is not one, or, if `current`, if the
    folder's MANIFEST.json is not the one it was written with (the record no longer says what the folder holds)."""
    path = Path(root) / SOURCE
    if not path.is_file():
        return None
    try:
        source = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        source = None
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


def _cache_dir() -> Path:
    from huggingface_hub import constants

    return Path(constants.HF_HUB_CACHE)


def _size(n_bytes: int) -> str:
    return f"{n_bytes / 1e6:.0f} MB" if n_bytes >= 1e6 else f"{n_bytes / 1e3:.0f} kB"


def _warn_untested(revision: str) -> None:
    from textprefbench._version import __version__

    print(f"textprefbench: warning: revision {revision[:7]} is untested with textprefbench {__version__} (tested: "
          f"{TESTED_REVISION[:7]}); it works if its MANIFEST.json lists the files and columns this version reads",
          file=sys.stderr, flush=True)


def _hub_call(call: Callable[[], T], revision: str, offline: bool = False) -> T:
    """`call()`, a call into huggingface_hub at `revision`, with its failures as package errors:
    - a revision or file the Hub does not have, a repository it does not show (missing, or gated or private for
      this token: HTTP 401/403), offline and not on disk, a folder without write permission -> InputError;
    - a full disk or quota -> RunStopped (the files already fetched are kept);
    - a network or Hub failure (OSError, the transport errors of httpx or httpx2, which are not OSError, other HTTP
      errors, the RuntimeError of an HTTP client closed after a failure, and that of a failed hf_xet transfer;
      also when a forced download wraps them in a ValueError) -> RunStopped, with the error's text.
    Any other OSError with an errno (a local system error, such as disk I/O) propagates, as does anything else (a
    bug)."""
    from huggingface_hub.utils import (
        EntryNotFoundError,
        LocalEntryNotFoundError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )

    try:
        with _bars_on_terminals_only(), _hub_offline(offline):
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
def _hub_offline(offline: bool) -> Iterator[None]:
    """With `offline`, huggingface_hub's own offline setting on for the call. `local_files_only` alone does not
    keep it off the network: huggingface_hub 2.x builds request headers also for files it reads from disk, and
    fetches a list of agents for them unless `constants.HF_HUB_OFFLINE` is set (read only at import from
    $HF_HUB_OFFLINE)."""
    if not offline:
        yield
        return
    from huggingface_hub import constants

    before = constants.HF_HUB_OFFLINE
    constants.HF_HUB_OFFLINE = True
    try:
        yield
    finally:
        constants.HF_HUB_OFFLINE = before


@contextlib.contextmanager
def _bars_on_terminals_only() -> Iterator[None]:
    """huggingface_hub's progress bars only when stderr is a terminal: in a log each update would add a line.
    HF_HUB_DISABLE_PROGRESS_BARS, when set, decides."""
    from huggingface_hub.utils import (
        are_progress_bars_disabled,
        disable_progress_bars,
        enable_progress_bars,
    )

    terminal = getattr(sys.stderr, "isatty", lambda: False)()
    if terminal or "HF_HUB_DISABLE_PROGRESS_BARS" in os.environ or are_progress_bars_disabled():
        yield
        return
    disable_progress_bars()
    try:
        yield
    finally:
        enable_progress_bars()


def _failure(error: BaseException, revision: str) -> InputError | RunStopped | OSError | None:
    """The package error for an OSError, RuntimeError or HTTP client error of huggingface_hub; None: it propagates
    (a bug, or a local system error)."""
    if _status_code(error) in (401, 403):
        return InputError(f"{REPO_ID} at {revision[:7]} is not accessible{_status(error)}: check HF_TOKEN (unset an "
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
    """OSError, RuntimeError and the HTTPError base of the HTTP clients huggingface_hub may use (only those already
    imported: the one in use is)."""
    clients = (sys.modules.get(name) for name in ("httpx", "httpx2", "requests"))
    return (OSError, RuntimeError) + tuple(client.HTTPError for client in clients
                                           if client is not None and isinstance(getattr(client, "HTTPError", None),
                                                                                type))


def _status_code(error: BaseException) -> int | None:
    """The status of an HTTP error that has a response, else None."""
    status = getattr(getattr(error, "response", None), "status_code", None)
    return status if isinstance(status, int) else None


def _status(error: BaseException) -> str:
    """" (HTTP <status>)" of an HTTP error that has a response, else ""."""
    status = _status_code(error)
    return f" (HTTP {status})" if status is not None else ""


def _stopped(error: BaseException) -> RunStopped:
    text = " ".join(str(error).split())
    text = text[:_ERROR_TEXT_CHARS] + "…" if len(text) > _ERROR_TEXT_CHARS else text
    return RunStopped(f"download from the Hugging Face Hub failed ({type(error).__name__}{': ' + text if text else ''})"
                      ": check the network and rerun; files already fetched are kept")
