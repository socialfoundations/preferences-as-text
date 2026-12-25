"""Upstream Goodreads and Amazon files: list, resumable download, SHA-256, line access.

The download's `linking/sources.json` lists every upstream JSON Lines file a link task reads (name, url, size,
SHA-256, gzip size, and for Amazon the path on the Hugging Face mirror) and, per dataset, the files of a full rebuild
and of the profile reviews. A raw folder (`--raw`) holds them uncompressed as `<raw>/amazon/<name>` and
`<raw>/goodreads/<name>`; an archive named as the last part of its url, next to them, is extracted on first use.

Every file is checked by size and SHA-256 before it is read. The results are kept in
`<raw>/.textprefbench-verified.json`, keyed by name, size and mtime, so the 128.5 GB of JSON Lines are hashed once
(`recheck` hashes again); a raw folder that cannot be written keeps them for the process only.

Several processes may share a raw folder: each extracts to a temporary file of its own and links it into place only
if no other process did so first, and a download holds `<file>.part.lock` while it writes `<file>.part`.
"""
from __future__ import annotations

import errno
import glob
import gzip
import hashlib
import http.client
import json
import os
import re
import sys
import urllib.error
import urllib.request
import zlib
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import accumulate, islice
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from textprefbench import datasets, fileio
from textprefbench.errors import InputError, IntegrityError, RunStopped, unwritable

if TYPE_CHECKING:
    import numpy as np

    from textprefbench.data import Benchmark

SOURCES_JSON = "linking/sources.json"
# The Amazon files on Hugging Face, at the commit whose files match sources.json (size and SHA-256 of all 12)
HUB_COMMIT = "2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e"
HUB_MIRROR = f"https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/{HUB_COMMIT}/"
MIRRORS = ("ucsd", "hub")
TASKS = ("items", "reviews", "profiler-inputs", "rebuild")
VERIFIED = ".textprefbench-verified.json"  # in the raw folder: "<source>/<name>" -> {bytes, mtime_ns, sha256}
EXTRACTING = ".extracting"  # suffix of extraction temporaries
TIMEOUT = 120  # seconds without data before a download attempt fails
_BLOCK = 1 << 20
_SHA256 = re.compile(r"[0-9a-f]{64}")
_checked: dict[tuple[str, int, int], str] = {}  # (path, size, mtime_ns) -> SHA-256 of files checked in this process


@dataclass(frozen=True)
class SourceFile:
    """One upstream JSON Lines file: `bytes` and `sha256` of the uncompressed file, `gzip_bytes` of the archive at
    `url`; `hub_path` its path on the Hugging Face mirror (Amazon files only)."""
    name: str
    url: str
    bytes: int
    sha256: str
    gzip_bytes: int
    hub_path: str | None


class Sources:
    """The download's linking/sources.json, manifest-verified: `files` (name -> SourceFile) and `datasets` (dataset
    -> {"rebuild": names, "reviews": names})."""

    def __init__(self, bench: Benchmark) -> None:
        self.bench = bench
        text = bench.file(SOURCES_JSON).read_text(encoding="utf-8")
        try:
            spec = json.loads(text)
            self.files = {name: _source_file(name, entry) for name, entry in sorted(spec["files"].items())}
            self.datasets = {dataset: {task: sorted(_names(entry[task])) for task in ("rebuild", "reviews")}
                             for dataset, entry in sorted(spec["datasets"].items())}
        except (KeyError, TypeError, AttributeError, ValueError) as error:
            raise IntegrityError(f"{SOURCES_JSON} of {bench.root} is not a sources list ({error}): download the "
                                 "linking part again (`textprefbench download --include linking`)") from None
        self._source: dict[str, str] = {}  # file name -> the source folder that holds it
        for dataset, entry in self.datasets.items():
            source = datasets.source_of(dataset)
            for name in entry["rebuild"] + entry["reviews"]:
                if name not in self.files:
                    raise IntegrityError(f"{SOURCES_JSON}: {dataset} reads {name}, which it does not describe: "
                                         "download the linking part again")
                if self._source.setdefault(name, source) != source:
                    raise IntegrityError(f"{SOURCES_JSON}: Amazon and Goodreads datasets both read {name}: download "
                                         "the linking part again")

    def files_for(self, dataset: str, task: Literal["items", "reviews", "profiler-inputs", "rebuild"],
                  split: str | None = None) -> list[SourceFile]:
        """The files a task reads for one dataset, by name: items (catalogue and community reviews), reviews (the
        profile reviews of `split`, else of both splits), profiler-inputs (both of these), rebuild (all of them)."""
        from textprefbench.link import keys

        if task not in TASKS:
            raise InputError(f"unknown link task {task!r}: use one of {', '.join(TASKS)}")
        if split is not None:
            datasets.check_split(split)
        if split is not None and task in ("items", "rebuild"):
            raise InputError(f"--split applies to reviews and profiler-inputs, not to {task}")
        if dataset not in self.datasets:
            raise InputError(f"{SOURCES_JSON} lists no sources for {dataset!r}: link a dataset of the benchmark "
                             f"({', '.join(self.datasets)})")
        names: set[str] = set()
        if task in ("items", "profiler-inputs"):
            names |= set(keys.item_lines(self.bench, dataset))
        if task in ("reviews", "profiler-inputs"):
            names |= (set(keys.profile_rows(self.bench, dataset, split).column("file").to_pylist()) if split
                      else set(self.datasets[dataset]["reviews"]))
        if task == "rebuild":
            names = set(self.datasets[dataset]["rebuild"])
        if unknown := sorted(names - set(self.datasets[dataset]["rebuild"])):
            raise IntegrityError(f"the linking keys of {dataset} read {', '.join(unknown)}, which {SOURCES_JSON} does "
                                 "not list for it: download the linking part again")
        return [self.files[name] for name in sorted(names)]

    def url(self, f: SourceFile, mirror: Literal["ucsd", "hub"] = "ucsd") -> str:
        """Where to download `f`: its publisher's archive (ucsd), or the uncompressed file on the Hugging Face mirror
        (hub; Goodreads files have no mirror and keep their publisher's url)."""
        _check_mirror(mirror)
        return HUB_MIRROR + f.hub_path if mirror == "hub" and f.hub_path else f.url

    def source_of(self, f: SourceFile) -> str:
        """The folder of `f` in a raw folder: "amazon" or "goodreads"."""
        if f.name not in self._source:
            raise InputError(f"{f.name} is read by no dataset of {SOURCES_JSON}")
        return self._source[f.name]

    def path(self, raw: Path, name: str) -> Path:
        """`<raw>/<source>/<name>`, checked by size and SHA-256 (extracted from its archive if needed); never
        downloads. The link tasks read upstream files only through this."""
        if name not in self.files:
            raise IntegrityError(f"{name} is not described by {SOURCES_JSON}: download the linking part again")
        return self.prepare(raw, self.files[name], download=False, mirror="ucsd")

    def prepare(self, raw: Path, f: SourceFile, *, download: bool, mirror: str, recheck: bool = False) -> Path:
        """`<raw>/<source>/<name>`, ready to read: downloaded if missing and `download` (a partial transfer is
        resumed), extracted from its archive if needed, and checked by size and SHA-256 (results kept in
        `<raw>/.textprefbench-verified.json`; `recheck` hashes again). Nothing is downloaded while the file or its
        archive is there. IntegrityError if it differs from sources.json. The files hold reviews and source user
        ids: before a download or an extraction, its folder and partial files are checked as `fileio.check_private`
        checks such outputs (in `raw`), a partial file is refused unless a regular file of this user with no other
        name, and the files written are 0600; files that are there are read wherever they lead."""
        _check_mirror(mirror)
        raw = Path(raw)
        key, dest, archive = self._paths(raw, f)
        if not dest.exists() and (download or archive.exists()):
            _check_destination(raw, dest, archive)
        if not dest.exists() and not archive.exists() and download:
            _make_dirs(dest.parent)
            if mirror == "hub" and f.hub_path is not None:
                return _download_from_hub(raw, f, key, dest, archive, recheck)
            mirror_advice = ", or rerun with --mirror hub" if f.hub_path is not None else ""
            supply = f"supply the uncompressed {f.name} in {dest.parent}{mirror_advice}"
            _download(f.url, archive, f.gzip_bytes, other_size=f"it may have been compressed again: {supply}",
                      unavailable=supply)
        if dest.exists():
            _check(raw, f, dest, key, recheck=recheck)
        elif archive.is_file():
            _extract(raw, f, archive, dest, key)
        else:
            raise InputError(f"{dest} is missing: supply it or {archive.name}, or rerun with --download")
        _tidy(dest, archive)
        return dest

    def missing(self, raw: Path, files: Sequence[SourceFile]) -> list[Path]:
        """The `<raw>/<source>/<name>` of `files` that `prepare` cannot find without --download: neither the file nor
        its archive is there. Nothing is read or hashed."""
        found = []
        for f in files:
            _, dest, archive = self._paths(Path(raw), f)
            if not dest.exists() and not archive.exists():
                found.append(dest)
        return found

    def _paths(self, raw: Path, f: SourceFile) -> tuple[str, Path, Path]:
        """(`<source>/<name>`, the file under `raw`, its archive next to it). InputError if either is a symbolic
        link to nothing: it would hide the file that is placed or downloaded there."""
        key = f"{self.source_of(f)}/{f.name}"
        dest = raw / key
        archive = dest.with_name(f.url.rsplit("/", 1)[-1])
        for path in (dest, archive):
            if path.is_symlink() and not path.exists():
                raise InputError(f"{path} is a broken symbolic link: point it at the file or remove it")
        return key, dest, archive


def read_lines(path: Path, encoded: np.ndarray) -> Iterator[tuple[int, dict]]:
    """(rank, record) of the lines an item-lines key selects, in file order. Each value holds the gap from the
    previous selected line (the first from line 0) times 8, plus the rank: 0 for an item's metadata, 1-5 for its
    community reviews."""
    path = Path(path)
    pairs = [divmod(int(value), 8) for value in encoded.tolist()]
    if any(gap < 1 for gap, _ in pairs):
        raise IntegrityError(f"the item-lines key of {path.name} is invalid: download the linking part again")
    numbers = list(accumulate(gap for gap, _ in pairs))
    for (_, rank), (_, record) in zip(pairs, read_selected(path, numbers)):
        yield rank, record


def read_selected(path: Path, lines: Sequence[int]) -> Iterator[tuple[int, dict]]:
    """(line, record) of the given 1-based line numbers, which must increase strictly, in that order."""
    path = Path(path)
    with path.open("rb", buffering=_BLOCK) as file:
        previous = 0
        for number in lines:
            number = int(number)
            if number <= previous:
                raise IntegrityError(f"the line index of {path.name} repeats or goes back at line {number:,}: "
                                     "download the linking part again")
            line = next(islice(file, number - previous - 1, number - previous), None)
            if line is None:
                raise IntegrityError(f"{path.name} ends before line {number:,}: check it with --recheck")
            previous = number
            yield number, _record(line, path, number)


def _record(line: bytes, path: Path, number: int) -> dict:
    try:
        record = json.loads(line)
    except ValueError:
        record = None
    if not isinstance(record, dict):
        raise IntegrityError(f"line {number:,} of {path.name} is not a JSON object: check the file with --recheck")
    return record


def _source_file(name: str, entry: dict) -> SourceFile:
    if Path(name).name != name or not name.endswith(".jsonl"):
        raise ValueError(f"invalid source file name {name!r}")
    f = SourceFile(name=name, url=str(entry["url"]), bytes=int(entry["bytes"]), sha256=str(entry["sha256"]),
                   gzip_bytes=int(entry["gzip_bytes"]), hub_path=entry.get("hub_path"))
    archive = f.url.rsplit("/", 1)[-1]
    if (not f.url.startswith("https://") or not archive.endswith(".gz") or Path(archive).name != archive
            or not _SHA256.fullmatch(f.sha256) or min(f.bytes, f.gzip_bytes) < 0):
        raise ValueError(f"invalid entry for {name}")
    if f.hub_path is not None and (not isinstance(f.hub_path, str) or ".." in f.hub_path.split("/")):
        raise ValueError(f"invalid hub_path for {name}")
    return f


def _names(value) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(name, str) for name in value):
        raise ValueError("file lists must be lists of names")
    return value


def _check_mirror(mirror: str) -> None:
    if mirror not in MIRRORS:
        raise InputError(f"unknown mirror {mirror!r}: use {' or '.join(MIRRORS)}")


def _check(raw: Path, f: SourceFile, path: Path, key: str, *, recheck: bool = True, store: bool = True,
           sha256: str | None = None) -> str:
    """Size and SHA-256 of `path` against `f` (`sha256`: already computed); returns the SHA-256. Unless `recheck`, a
    result of this process or of `<raw>/.textprefbench-verified.json` for the same size and mtime is reused; `store`
    keeps the result."""
    stat = path.stat()
    if stat.st_size != f.bytes:
        raise IntegrityError(f"{path} has {stat.st_size:,} bytes, sources.json says {f.bytes:,}: replace it (delete "
                             "it and rerun with --download)")
    memo = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    cache = _read_verified(raw) if store else {}
    entry = cache.get(key)
    if not (isinstance(entry, dict) and entry.get("bytes") == stat.st_size
            and entry.get("mtime_ns") == stat.st_mtime_ns and isinstance(entry.get("sha256"), str)):
        entry = None
    if sha256 is None and not recheck:
        sha256 = _checked.get(memo) or (entry or {}).get("sha256")
    if sha256 is None:
        sha256 = fileio.sha256_file(path)
    first = memo not in _checked
    if store:
        _checked[memo] = sha256
        if entry is None or entry["sha256"] != sha256:
            _write_verified(raw, cache | {key: {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                                                "sha256": sha256}})
    if sha256 != f.sha256:
        raise IntegrityError(f"{path} differs from sources.json (SHA-256): replace it (delete it and rerun with "
                             "--download)")
    if store and first:
        print(f"SHA-256 OK  {path}", file=sys.stderr, flush=True)
    return sha256


def _read_verified(raw: Path) -> dict:
    try:
        cache = json.loads((Path(raw) / VERIFIED).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return cache if isinstance(cache, dict) else {}


def _write_verified(raw: Path, cache: dict) -> None:
    try:
        fileio.write_json_atomic(Path(raw) / VERIFIED, dict(sorted(cache.items())))
    except OSError:  # a read-only raw folder: the result lasts for this process only
        pass


def _extract(raw: Path, f: SourceFile, archive: Path, dest: Path, key: str) -> None:
    """Decompress `archive` to `dest` through a temporary file of this process, hashing on the way, and link it into
    place unless another process did so first; nothing is left on failure. Decompression stops as soon as the
    output exceeds the size in sources.json, so a wrong archive never fills the disk."""
    _remove_orphans(dest)
    print(f"Extracting {archive}", file=sys.stderr, flush=True)
    temporary = fileio.own_temporary(dest, EXTRACTING)
    digest = hashlib.sha256()
    ours = False
    try:
        try:
            with gzip.open(archive, "rb") as source, open(_create(temporary), "wb") as target:
                written = 0
                while block := _read_archive(source, archive):
                    written += len(block)
                    if written > f.bytes:
                        raise IntegrityError(f"{archive} holds more than the {f.bytes:,} bytes of {f.name} in "
                                             "sources.json: delete it and rerun with --download")
                    digest.update(block)
                    target.write(block)
        except OSError as error:
            raise unwritable(error, f"extracting {archive} to {dest.parent} failed",
                             "fix the folder's permissions, or choose another --raw") from None
        try:
            _check(raw, f, temporary, key, store=False, sha256=digest.hexdigest())
        except IntegrityError:
            raise IntegrityError(f"{archive} does not hold the {f.name} of sources.json: delete it and rerun with "
                                 "--download") from None
        except FileNotFoundError:
            raise InputError(f"{temporary} was removed by another process while {archive} was extracted to it: "
                             "rerun the command") from None
        ours = _place(temporary, dest)
    finally:
        temporary.unlink(missing_ok=True)
    _check(raw, f, dest, key, recheck=False, sha256=digest.hexdigest() if ours else None)


def _remove_orphans(dest: Path) -> None:
    """Remove the extraction temporaries of `dest` that a killed process of this host and PID namespace left; name the
    others that no process of this host and namespace owns, once (`fileio.remove_orphans`)."""
    fileio.remove_orphans(dest.parent.glob(f"{glob.escape(dest.name)}.*{EXTRACTING}"), EXTRACTING, "an extraction")


def _tidy(dest: Path, archive: Path) -> None:
    """Once `dest` is in place: remove what interrupted transfers and extractions left next to it (the `.part` of
    either mirror, unless a download still writes it, and dead extraction temporaries)."""
    for part in (dest.with_name(dest.name + ".part"), archive.with_name(archive.name + ".part")):
        if part.exists():
            try:
                with _claim(part):
                    part.unlink(missing_ok=True)
                print(f"Removed {part}, left by an interrupted download", file=sys.stderr, flush=True)
            except (InputError, RunStopped, OSError):  # still being written, or no lock can be written: keep it
                pass
    _remove_orphans(dest)


def _read_archive(source, archive: Path) -> bytes:
    """The next block of a gzip archive; IntegrityError if the archive is damaged or cut short."""
    try:
        return source.read(_BLOCK)
    except (OSError, EOFError, zlib.error) as error:
        raise IntegrityError(f"{archive} is not a complete gzip archive ({error}): delete it and rerun with "
                             "--download") from None


def _place(temporary: Path, dest: Path) -> bool:
    """`fileio.link_new` (True if `dest` is now this process's file); a file system error is `unwritable`."""
    try:
        return fileio.link_new(temporary, dest)
    except OSError as error:
        raise unwritable(error, f"could not move {temporary} to {dest}", "fix the folder's permissions and rerun"
                         ) from None


def _check_destination(raw: Path, dest: Path, archive: Path) -> None:
    """`fileio.check_private` (in `raw`) of the folder of `dest` and of the partial files of a download of `dest` or
    `archive`."""
    fileio.check_private(dest.parent, "", "choose another --raw", within=raw)
    for path in (dest, archive):
        fileio.check_private(path.with_name(path.name + ".part"), "", "choose another --raw", file=True, within=raw)


def _make_dirs(folder: Path) -> None:
    try:
        fileio.make_private_dirs(folder)
    except OSError as error:
        raise unwritable(error, f"cannot create {folder}", "choose a --raw folder you can write") from None


class _HTTPSOnly(urllib.request.HTTPRedirectHandler):
    """Follows redirects to https urls only."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith("https://"):
            raise urllib.error.URLError(f"refused a redirect to {newurl} (https only)")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(request: urllib.request.Request):
    """The response to `request`; redirects to https only."""
    return urllib.request.build_opener(_HTTPSOnly).open(request, timeout=TIMEOUT)


def _download_from_hub(raw: Path, f: SourceFile, key: str, dest: Path, archive: Path, recheck: bool) -> Path:
    """Download the uncompressed `f` from the Hugging Face mirror to `dest`; a complete but wrong file is removed."""
    publisher = "rerun with --mirror ucsd, which downloads it from the publisher"
    computed: dict[str, str] = {}

    def verify(part: Path) -> None:
        try:
            computed["sha256"] = _check(raw, f, part, key, store=False)
        except IntegrityError:
            raise IntegrityError(f"the Hugging Face mirror's {f.hub_path} differs from the benchmark's record of "
                                 f"{f.name} (size or SHA-256): {publisher}") from None

    _download(HUB_MIRROR + str(f.hub_path), dest, f.bytes, verify=verify, other_size=publisher, unavailable=publisher)
    _check(raw, f, dest, key, recheck=recheck, sha256=computed.get("sha256"))  # None: placed by another
    _tidy(dest, archive)
    return dest


def _download(url: str, target: Path, length: int, *, verify: Callable[[Path], None] | None = None,
              other_size: str = "retry later", unavailable: str = "check the URL") -> Path:
    """Download `url` (`length` bytes) to `target` through `<target>.part`, continuing a partial transfer when the
    server accepts HTTP ranges. `verify` checks the complete part file first; a part it refuses is removed. The
    process holds `<target>.part.lock` meanwhile, so two processes never write one part file; a target another process
    completed is returned as it is. `other_size`: what to do when the server's file has another size (the part is
    removed); `unavailable`: when the server refuses it for good (`_transfer`). Returns `target`."""
    if not url.startswith("https://"):
        raise InputError(f"refused to download {url}: https only")
    target = Path(target)
    part = target.with_name(target.name + ".part")
    with _claim(part):
        if target.exists():  # completed by another process meanwhile
            return target
        _transfer(url, part, length, other_size, unavailable)
        if verify is not None:
            try:
                verify(part)
            except IntegrityError:
                part.unlink(missing_ok=True)
                raise
        try:
            os.replace(part, target)
        except OSError as error:
            raise unwritable(error, f"could not move {part} to {target}", "fix the folder's permissions and rerun"
                             ) from None
    return target


def _transfer(url: str, part: Path, length: int, other_size: str = "retry later",
              unavailable: str = "check the URL") -> None:
    """Fill `part` with the `length` bytes of `url`, from where an earlier transfer stopped if the server accepts
    HTTP ranges. A server file of another size (announced, or more bytes than `length`) is an IntegrityError that
    says `other_size`, and the part is removed; so is a part already larger than `length`. An HTTP status that a
    rerun would get again (4xx but 408 and 429: the file is gone, moved or forbidden) is an InputError that says
    `unavailable`; network errors, 5xx, 408 and 429 are RunStopped (a rerun resumes), and a part that cannot be
    written is `unwritable`. A part there is checked as the writers of private text check their files before
    anything changes it, also a complete one that needs no request (`_open_part`)."""
    start = 0
    if (descriptor := _open_part(part, create=False)) is not None:
        start = os.fstat(descriptor).st_size
        os.close(descriptor)
    if start > length:
        print(f"Removed {part}, larger than the file it downloads", file=sys.stderr, flush=True)
        part.unlink()
        start = 0
    while start < length:
        saved = f"{start:,} of {length:,} bytes saved" if start else f"{length:,} bytes"
        print(f"Downloading {url} ({saved})", file=sys.stderr, flush=True)
        start = _fetch(url, part, start, length, other_size, unavailable)
        received = part.stat().st_size
        if not start < received <= length:
            raise RunStopped(f"no data from {url} at byte {start:,}: rerun the command later to resume")
        start = received


def _fetch(url: str, part: Path, start: int, length: int, other_size: str, unavailable: str) -> int:
    """One request for the bytes of `url` from byte `start` on, appended to `part`, or written over it when the
    server sends the whole file. Returns the byte the received data starts at (`start`, or 0 for the whole file).
    Errors as in `_transfer`."""
    headers = {"Range": f"bytes={start}-"} if start else {}
    try:
        with _open(urllib.request.Request(url, headers=headers)) as response:
            return _receive(response, url, part, start, length, other_size)
    except urllib.error.HTTPError as error:
        if error.code == 416:  # the part holds more bytes than the server's file
            raise _other_size(url, part, None, length, other_size, smaller=True) from None
        status = f"HTTP {error.code} {' '.join(str(error.reason).split())}".strip()
        if 400 <= error.code < 500 and error.code not in (408, 429):
            raise InputError(f"{url} is not served ({status}): {unavailable}") from None
        raise RunStopped(f"downloading {url} failed ({status}): rerun the command to resume") from None
    except (urllib.error.URLError, http.client.HTTPException, OSError) as error:  # the network, e.g. IncompleteRead
        message = " ".join(str(error).split())
        raise RunStopped(f"downloading {url} failed ({type(error).__name__}: {message}): rerun the command to "
                         "resume") from None


def _receive(response, url: str, part: Path, start: int, length: int, other_size: str) -> int:
    """Write the body of `response` (to a request from byte `start` on) to `part`; returns the byte it starts at."""
    status = getattr(response, "status", 200)
    if status == 206 and not response.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
        raise RunStopped(f"{url} sent another range than asked: rerun the command later to resume")
    if (size := _announced_size(response, status)) not in (None, length):
        raise _other_size(url, part, size, length, other_size)
    if status != 206:
        start = 0
    file = open(_open_part(part, create=True, empty=status != 206), "ab")
    with file:
        whole = _copy(response, file, part, length - start)
    if not whole:
        raise _other_size(url, part, None, length, other_size)
    return start


def _create(path: Path) -> int:
    """A descriptor of the new file `path` for writing, of mode 0600. InputError for a symbolic link, never
    followed."""
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_EXCL, 0o600)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise InputError(f"{path} is a symbolic link: remove it, or choose another --raw") from None
        raise
    try:
        os.fchmod(descriptor, 0o600)
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def _open_part(part: Path, *, create: bool, empty: bool = False) -> int | None:
    """A descriptor of `part` for appending (`fileio.open_private`: refused unless a regular file of this user with
    no other name, checked before anything changes it), made 0600 and, if `empty`, emptied; None if `part` does not
    exist and not `create`. An OSError is `unwritable`."""
    try:
        descriptor = fileio.open_private(part, create=create, fix="choose another --raw")
        if descriptor is None:
            return None
        try:
            os.fchmod(descriptor, 0o600)
            if empty:
                os.ftruncate(descriptor, 0)
        except BaseException:
            os.close(descriptor)
            raise
    except OSError as error:
        raise _cannot_write(part, error) from None
    return descriptor


def _copy(response, file, part: Path, left: int) -> bool:
    """Copy at most `left` bytes of the response to `file`, open on `part`; False if the response holds more."""
    while left and (block := response.read(min(_BLOCK, left))):
        try:
            file.write(block)
            file.flush()  # a full disk fails here, not when the file is closed
        except OSError as error:
            raise _cannot_write(part, error) from None
        left -= len(block)
    return bool(left) or not response.read(1)


def _cannot_write(part: Path, error: OSError) -> InputError | RunStopped | OSError:
    """A failed write of the local `part`: `unwritable`, not a failed download, which a rerun resumes."""
    return unwritable(error, f"cannot write {part}", "choose a --raw folder you can write")


def _announced_size(response, status: int) -> int | None:
    """The size of the whole file as the server gives it (Content-Range of a 206, Content-Length of a 200)."""
    if status == 206:
        found = response.headers.get("Content-Range", "").rpartition("/")[2]
    else:
        found = response.headers.get("Content-Length") or ""
    return int(found) if found.isdigit() else None


def _other_size(url: str, part: Path, size: int | None, length: int, advice: str, *,
                smaller: bool = False) -> IntegrityError:
    part.unlink(missing_ok=True)
    found = f"is {size:,} bytes" if size is not None else "has fewer bytes" if smaller else "has more bytes"
    return IntegrityError(f"{url} {found}, sources.json records {length:,}: {advice}")


@contextmanager
def _claim(part: Path) -> Iterator[None]:
    """Hold `<part>.lock` (`fileio.lock_owner`) while downloading to `part`. A lock left by a process of this host
    and PID namespace that no longer runs (`fileio.holder_gone`) is taken over (by one process only,
    `fileio.take_over`); any other lock is refused with an InputError naming it."""
    lock = part.with_name(part.name + ".lock")
    owner = fileio.lock_owner()
    for attempt in range(2):
        try:
            if _new_lock(lock, owner):
                break
            holder = _lock_holder(lock)
            if attempt == 0 and holder is not None and fileio.holder_gone(holder):
                if fileio.take_over(lock, holder, owner):  # left by a download of this host that was killed
                    break
                continue
        except OSError as error:
            raise unwritable(error, f"cannot write in {part.parent}", "choose a --raw folder you can write"
                             ) from None
        where = f" by process {holder.get('pid')} on {holder.get('host')}" if holder else ""
        raise InputError(f"{part.name[:-len('.part')]} is being downloaded{where} ({lock}): wait for it to "
                         f"finish, or delete {lock.name} if that download no longer runs")
    try:
        yield
    finally:
        if _lock_holder(lock) == owner:  # not taken over meanwhile
            lock.unlink(missing_ok=True)


def _new_lock(lock: Path, owner: dict) -> bool:
    """Create `lock` holding `owner`; False if it exists. If the write fails (a full disk), the lock is removed
    again: left empty, it would name no holder, and so refuse every later download."""
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(owner, file)
    except BaseException:
        lock.unlink(missing_ok=True)
        raise
    return True


def _lock_holder(lock: Path) -> dict | None:
    try:
        holder = json.loads(lock.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return holder if isinstance(holder, dict) else None
