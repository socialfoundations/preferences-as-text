"""File helpers of the whole package: where outputs with private text may go, atomic writes, claims, locks and
JSON Lines.

JSON Lines files are append-only: a killed writer may leave a partial last line, which readers ignore and only the
file's single writer cuts. JSON claims are created once by hard link, so of several processes exactly one wins and no
process ever sees a partial file, also on file systems without locks.
"""
from __future__ import annotations

import contextlib
import errno
import fnmatch
import hashlib
import itertools
import json
import os
import re
import socket
import subprocess
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from stat import S_ISDIR, S_ISLNK, S_ISREG
from typing import TYPE_CHECKING, BinaryIO, TextIO

from textprefbench.errors import InputError, say, unwritable, warn

if TYPE_CHECKING:
    import pyarrow as pa

BLOCK = 1 << 20  # bytes read at a time when hashing
SETTLED_S = 3.0  # a file modified longer ago than this has a timestamp that tells its versions apart
MARKER_STALE_S = 30.0  # a takeover holds its marker for milliseconds
_TEMPORARY_TAG = re.compile(r"(?:([0-9a-f]{8})-(\d+)-)?[0-9a-f]+")  # of `own_temporary`, or of a name without owner
_named: set[Path] = set()  # temporaries of other hosts already named in a warning


def content_key(path: Path, stat: os.stat_result) -> tuple | None:
    """A cache key of what a file holds: (path, size, mtime, inode, ctime). None while the file was modified less
    than SETTLED_S ago: coarse timestamps (1 s on Lustre, 2 s on FAT) give a file rewritten meanwhile the same mtime."""
    if time.time() - stat.st_mtime < SETTLED_S:
        return None
    return str(path), stat.st_size, stat.st_mtime_ns, stat.st_ino, stat.st_ctime_ns


def is_dir(path: Path) -> bool:
    """Whether `path` is a folder (links followed). An OSError other than a missing path is raised, where
    Path.is_dir returns False from Python 3.14."""
    try:
        return S_ISDIR(os.stat(path).st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False


def exists(path: Path) -> bool:
    """Whether `path` exists (links followed); other OSErrors are raised, as by `is_dir`."""
    try:
        os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    return True


def entries(folder: Path, pattern: str = "*") -> list[Path]:
    """The sorted paths in `folder` whose names match `pattern` (case-sensitive); none if there is no such folder.
    A folder that cannot be listed is an OSError, where Path.glob skips it."""
    try:
        names = os.listdir(folder)
    except (FileNotFoundError, NotADirectoryError):
        return []
    return sorted(Path(folder) / name for name in names if fnmatch.fnmatchcase(name, pattern))


def failed_call(error: BaseException) -> bool:
    """Whether `error` is an OSError with an errno (EACCES, EIO): a failed read, which says nothing of the content.
    pyarrow and numpy raise bad content as other errors or as an OSError without errno."""
    return isinstance(error, OSError) and error.errno is not None


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while block := file.read(BLOCK):
            digest.update(block)
    return digest.hexdigest()


def outside_paths(files) -> list[str]:
    """The MANIFEST.json keys among `files` that leave the folder: empty, absolute, with `..` or a backslash."""
    return [rel for rel in files if not rel or rel.startswith("/") or "\\" in rel or ".." in rel.split("/")
            or Path(rel).is_absolute()]


def _dumps(obj) -> str:
    return json.dumps(obj, indent=1) + "\n"


def _temporary(path: Path) -> Path:
    """A unique name next to `path`: concurrent writers never share one."""
    return path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")


# --- outputs with private text --------------------------------------------------------------------------------


def resolved(path: Path, flag: str = "") -> Path:
    """`path` resolved; InputError for a loop of symbolic links (`resolve` raises RuntimeError for one only before
    Python 3.13, so `stat` of the result is checked for ELOOP)."""
    try:
        real = Path(path).resolve()
        try:
            real.stat()
        except OSError as error:
            if error.errno == errno.ELOOP:
                raise
        return real
    except (RuntimeError, OSError) as error:
        label = f"{flag} {path}" if flag else str(path)
        raise InputError(f"{label} is not a valid path ({error}): write it elsewhere") from None


def destinations(path: Path, flag: str = "") -> list[Path]:
    """Where a write of the file `path` may land: through a final symbolic link, and at the link's own name, which an
    atomic replace turns into a file."""
    path = Path(path)
    return list(dict.fromkeys([resolved(path, flag), resolved(path.parent, flag) / path.name]))


def source_clone(path: Path) -> Path | None:
    """The git work tree of `path` if it is a clone of the textprefbench repository, else None."""
    tree = next((folder for folder in (path, *path.parents) if (folder / ".git").exists()), None)
    return tree if tree is not None and (tree / "textprefbench" / "pyproject.toml").is_file() else None


NOT_IGNORED = "not ignored by git"


def not_ignored(tree: Path, path: Path, *, folder: bool = True) -> str | None:
    """None if the git work tree `tree` ignores `path`, else why not: NOT_IGNORED, or why git cannot tell. `folder`
    matters: a folder pattern such as `/scores/` does not match a file of that name."""
    try:
        found = subprocess.run(["git", "-C", str(tree), "check-ignore", "-q", f"{path}{os.sep if folder else ''}"],
                               capture_output=True, text=True, errors="replace")
    except OSError:
        return "git cannot check whether it is ignored (git not found)"
    if found.returncode in (0, 1):
        return None if found.returncode == 0 else NOT_IGNORED
    reason = next(iter(found.stderr.strip().splitlines()), f"exit {found.returncode}")
    return f"git cannot check whether it is ignored ({reason})"


def check_private(path: Path, flag: str = "--out", fix: str = "choose a folder outside it", *, file: bool = False,
                  within: Path | None = None, replace: bool = False, git_ignored: bool = True) -> Path:
    """`path` resolved, checked as a place to write, InputError if it leads out of `within` through a symbolic link,
    if a folder (`file` False) is a file, if a file is a folder or another special file (a named pipe, a device) or,
    where it does not exist yet (always with `replace`), its nearest existing folder is not one this user can write,
    or, with `git_ignored` (outputs with private text), if it is in a clone of the textprefbench repository that does
    not ignore it: a clone of the public repository must never commit such outputs. A file is checked at every place
    of `destinations`.

    Writers of private text check their folders before a model loads or a request is sent, and each file as they
    write it."""
    path = Path(path)
    label = f"{flag} {path}" if flag else str(path)
    places = destinations(path, flag) if file else [resolved(path, flag)]
    if within is not None and not all(place.is_relative_to(resolved(within)) for place in places):
        raise InputError(f"{label} leads out of {within} through a symbolic link: remove the link")
    if not file and places[0].exists() and not places[0].is_dir():
        raise InputError(f"{label} is a file: choose a folder")
    for place in places if file else ():
        if place.is_dir():
            raise InputError(f"{label} is a folder: {fix}")
        if place.exists() and not place.is_file():  # a named pipe or a device: a writer must not replace it
            raise InputError(f"{label} is not a file: {fix}")
        if replace or not place.exists():
            folder = next(folder for folder in place.parents if folder.exists())
            if not folder.is_dir() or not os.access(folder, os.W_OK | os.X_OK):
                raise InputError(f"cannot write {label}: {folder} is not a folder this user can write: {fix}")
    for place in places if git_ignored else ():
        if (tree := source_clone(place)) is not None and (why := not_ignored(tree, place, folder=not file)):
            raise InputError(f"{label} is inside a clone of the textprefbench repository ({tree}) and "
                             f"{why}: {fix}{' or list it in .gitignore' if why == NOT_IGNORED else ''}")
    return places[0]


def make_private_dirs(path: Path) -> None:
    """Create `path` and its missing parents with mode 0700 (existing folders keep theirs)."""
    path = Path(path)
    missing: list[Path] = []
    while not path.exists():
        missing.append(path)
        path = path.parent
    for folder in reversed(missing):
        folder.mkdir(mode=0o700, exist_ok=True)
        os.chmod(folder, 0o700)  # the umask may have removed the owner's bits


def create_private(path: Path) -> int:
    """A descriptor for writing of the new file `path`, mode 0600, never through a symbolic link. A failure after
    the file was created removes it; one that exists is left alone."""
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        os.fchmod(descriptor, 0o600)  # the umask may have removed the owner's bits
    except BaseException:
        os.close(descriptor)
        Path(path).unlink(missing_ok=True)
        raise
    return descriptor


def write_private(path: Path, write: Callable[[Path], object], *, within: Path | None = None) -> None:
    """`write_atomic` of a file with private text, after `check_private` (in `within`): new folders 0700, the file
    0600. An OSError, also of a library that names no file, is `errors.unwritable` for `path`."""
    path = Path(path)
    check_private(path, "", "write it elsewhere", file=True, within=within)
    try:
        make_private_dirs(path.parent)
        write_atomic(path, lambda temporary: (os.close(create_private(temporary)), write(temporary)))
    except OSError as error:
        if error.filename == str(path):  # as `write_atomic` names it: said once
            error = OSError(error.errno, error.strerror)
        raise unwritable(error, f"cannot write {path}", "choose a destination you can write") from None


@contextlib.contextmanager
def append_private(paths: Sequence[Path], *, within: Path | None = None) -> Iterator[list[TextIO]]:
    """The JSON Lines files `paths` with private text, open to append lines (line-buffered UTF-8) for their single
    writer. Every file is checked before any is changed (`check_private`, then `open_private`: a hard link elsewhere
    would show every line); only then are missing ones created, and each is made 0600 and cut after its last complete
    line. A refused file keeps its content and mode."""
    paths = [Path(path) for path in paths]
    for path in paths:
        check_private(path, "", "write it elsewhere", file=True, within=within)
    with contextlib.ExitStack() as stack:
        def opened(path: Path, create: bool) -> TextIO | None:
            descriptor = open_private(path, create=create)
            return None if descriptor is None else stack.enter_context(
                open(descriptor, "a", buffering=1, encoding="utf-8"))

        files = [opened(path, False) for path in paths]  # every file there is checked before one is created
        files = [file or opened(path, True) for path, file in zip(paths, files)]
        for file in files:
            os.fchmod(file.fileno(), 0o600)
            _cut_incomplete_line(file.fileno())
        yield files


def open_private(path: Path, *, create: bool, fix: str = "write the run to another folder") -> int | None:
    """A descriptor of `path` for reading and appending (mode unchanged), None if it does not exist and not `create`.
    InputError, saying `fix`, for a symbolic link or a special file (refused before an open, which may act on a
    device or block on a named pipe), a file with another name (a hard link elsewhere, perhaps where git does not
    ignore it, would show what is written), of another user (whose mode cannot be set), or no longer at its place."""
    if not _present(path, fix) and not create:
        return None
    flags = os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW | os.O_CLOEXEC | (os.O_CREAT if create else 0)
    try:
        descriptor = os.open(path, flags, 0o600)
    except OSError as error:
        if error.errno not in (errno.ELOOP, errno.EISDIR, errno.ENXIO):
            raise
        raise _not_appendable(path, error.errno == errno.ELOOP, fix) from None
    try:
        _check_appendable(path, descriptor, fix)
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def _present(path: Path, fix: str) -> bool:
    """Whether `path` exists; InputError, without opening it, if it is no regular file."""
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        return False
    if not S_ISREG(mode):
        raise _not_appendable(path, S_ISLNK(mode), fix)
    return True


def _not_appendable(path: Path, link: bool, fix: str) -> InputError:
    return InputError(f"{path} is {'a symbolic link' if link else 'not a file'}: remove it, or {fix}")


def _check_appendable(path: Path, descriptor: int, fix: str) -> None:
    """InputError unless `descriptor` is a regular file of this user (any, for root), with one name, still `path`."""
    found, named = os.fstat(descriptor), os.lstat(resolved(path.parent) / path.name)
    if not S_ISREG(found.st_mode) or (found.st_dev, found.st_ino) != (named.st_dev, named.st_ino):
        raise _not_appendable(path, False, fix)
    if found.st_nlink != 1:
        raise InputError(f"{path} has another name (a hard link), which would show what is written: replace it "
                         f"with a copy, or {fix}")
    if found.st_uid != os.geteuid() and os.geteuid() != 0:
        raise InputError(f"{path} belongs to another user: {fix}")


# --- atomic writes --------------------------------------------------------------------------------------------


def write_atomic(path: Path, write: Callable[[Path], object]) -> None:
    """`write(temporary path)` in the same folder, then os.replace to `path`: readers never see a part. An OSError
    on the temporary file (or a name that starts with it) is raised naming `path`, the file the caller asked for."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary(path)
    try:
        write(temporary)
        os.replace(temporary, path)
    except OSError as error:
        names = [str(name) for name in (error.filename, error.filename2) if name is not None]
        if error.errno is None or not all(name == str(path) or name.startswith(str(temporary)) for name in names):
            raise
        raise OSError(error.errno, error.strerror, str(path)) from None
    finally:
        temporary.unlink(missing_ok=True)


def write_json_private(path: Path, obj, *, within: Path | None = None) -> None:
    """`write_json_atomic` with `write_private`."""
    write_private(path, lambda temporary: temporary.write_text(_dumps(obj), encoding="utf-8"), within=within)


def write_json_atomic(path: Path, obj) -> None:
    """Write `obj` as JSON (indent 1, trailing newline) with `write_atomic`."""
    write_atomic(path, lambda temporary: temporary.write_text(_dumps(obj), encoding="utf-8"))


def write_table_private(arrow: pa.Table, path: Path, *, within: Path | None = None) -> None:
    """`datasets.write_parquet` with `write_private`."""
    from textprefbench import datasets

    write_private(path, lambda temporary: datasets.write_parquet(arrow, temporary), within=within)


def claim_json(path: Path, obj) -> bool:
    """Create the JSON file `path` unless it exists, by hard link of a complete temporary; True if this call did."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary(path)
    try:
        temporary.write_text(_dumps(obj), encoding="utf-8")
        os.link(temporary, path)
        return True
    except FileExistsError:
        return False
    finally:
        temporary.unlink(missing_ok=True)


def link_new(temporary: Path, path: Path) -> bool:
    """Give `temporary` the name `path` unless `path` exists (False): by hard link, or by a move where the file
    system has none."""
    try:
        os.link(temporary, path)
        return True
    except FileExistsError:
        return False
    except OSError:  # a file system without hard links
        pass
    if path.exists():
        return False
    os.replace(temporary, path)
    return True


def pid_namespace() -> str | None:
    """The PID namespace of this process ("pid:[4026531836]"), or None without /proc."""
    try:
        return os.readlink("/proc/self/ns/pid")
    except OSError:
        return None


def process_start(pid: int) -> int | None:
    """The start time of a process in clock ticks after boot (field 22 of /proc/<pid>/stat), or None."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        return int(stat[stat.rindex(")") + 2:].split()[19])  # after the command name, which may hold spaces
    except (OSError, ValueError, IndexError):
        return None


def lock_owner() -> dict:
    """What a lock file names of its holder: host, pid, PID namespace, start time and a token."""
    return {"host": socket.gethostname(), "pid": os.getpid(), "pid_namespace": pid_namespace(),
            "process_start": process_start(os.getpid()), "token": uuid.uuid4().hex}


def process_gone(pid: int) -> bool:
    """Whether no process has id `pid`."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except OSError:  # e.g. PermissionError: a process of another user runs
        pass
    return False


def host_tag() -> str:
    """A short tag of this host and PID namespace for file names (host names may hold dots)."""
    return hashlib.sha256(f"{socket.gethostname()} {pid_namespace()}".encode()).hexdigest()[:8]


def own_temporary(path: Path, suffix: str) -> Path:
    """`<path>.<host tag>-<pid>-<token><suffix>`: a temporary that `remove_orphans` removes once its process is
    gone."""
    return path.with_name(f"{path.name}.{host_tag()}-{os.getpid()}-{uuid.uuid4().hex[:8]}{suffix}")


def remove_orphans(paths: Iterable[Path], suffix: str, what: str) -> None:
    """Remove the temporaries `paths` (`own_temporary`, ending in `suffix`) of dead processes of this host and PID
    namespace; name the others of no process here once (another host or container). `what`: "an extraction"."""
    for path in sorted(paths):
        tag = path.name[:-len(suffix)].rpartition(".")[2] if path.name.endswith(suffix) else ""
        if not (found := _TEMPORARY_TAG.fullmatch(tag)):
            continue
        host, pid = found.groups()
        if host == host_tag() and int(pid) > 0 and process_gone(int(pid)):
            try:
                path.unlink(missing_ok=True)
                say(f"Removed {path}, left by {what} that no longer runs")
            except OSError:
                pass
        elif host != host_tag() and path not in _named:
            _named.add(path)
            warn(f"{path} is left by {what} of another host, container or an earlier version: delete it if no such "
                 "process runs")


def holder_gone(holder: dict) -> bool:
    """Whether the `lock_owner` of a lock file no longer runs: a process of this host and PID namespace whose pid is
    unused or now another process's. Containers and batch jobs on one host share its name but not its PID namespace:
    a holder of another namespace (or of none, where this one's is known) or without a valid pid is never gone."""
    pid = holder.get("pid")
    if (holder.get("host") != socket.gethostname() or isinstance(pid, bool) or not isinstance(pid, int)
            or pid <= 0 or holder.get("pid_namespace") != pid_namespace()):  # both None without /proc
        return False
    if process_gone(pid):
        return True
    # the pid is in use, maybe by another process: compare start times
    started, found = holder.get("process_start"), process_start(pid)
    return isinstance(started, int) and found is not None and found != started


@contextlib.contextmanager
def lock(path: Path, *, timeout: float, fix: str, busy: Callable[[dict | None], str],
         waiting: str | None = None) -> Iterator[None]:
    """Hold the JSON lock file `path`. While another process holds it, try again (twice at least) for `timeout`
    seconds, then InputError(busy(holder)), holder None if it was released each time; a gone holder's lock is taken
    over. `waiting`: the start of a line printed once while another process holds it; `fix`: for `read_holder`."""
    path = Path(path)
    me, holder = lock_owner(), None
    deadline, delay = time.monotonic() + timeout, 0.01
    for attempt in itertools.count():
        if _claim_lock(path, me):
            break
        if (found := read_holder(path, fix)) is not None:  # else released meanwhile: try again
            holder = found
            if holder_gone(holder) and take_over(path, holder, me):
                break
            if waiting is not None:
                say(f"{waiting}: {busy(holder)}")
                waiting = None
        if attempt and time.monotonic() > deadline:
            raise InputError(busy(holder))
        time.sleep(delay)
        delay = min(2 * delay, 0.5)
    try:
        yield
    finally:
        if read_holder(path, fix) == me:  # not taken over meanwhile
            path.unlink(missing_ok=True)


def _claim_lock(path: Path, owner: dict) -> bool:
    """`claim_json`, or where the file system has no hard links an exclusive create, removed if its write fails (a
    lock read while written names no holder, {}, which is refused and never taken over)."""
    try:
        return claim_json(path, owner)
    except OSError as error:
        if error.filename2 is None:  # the temporary failed (a full disk), not the link
            raise
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_CLOEXEC, 0o644)
    except FileExistsError:
        return False
    try:
        with open(descriptor, "w", encoding="utf-8") as file:
            file.write(_dumps(owner))
            file.flush()
            os.fsync(file.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return True


def take_over(path: Path, held: dict, mine: dict) -> bool:
    """Replace the JSON lock file `path`, read as `held` (a gone holder), by `mine`; True if this call did.

    Processes that find the same stale lock must not each remove it, or one would remove the lock another has just
    written. So each first creates a marker named after the stale content, which only one can do; the winner checks
    that the lock still holds `held` and replaces it in one step, then removes the marker: a later process sees
    another content and leaves the lock alone. A marker holds its creator's pid; one left by a killed takeover (older
    than MARKER_STALE_S, its process gone) is passed over for the next, `<marker>.1` and so on, so again only one
    process wins and no marker is removed while another process may hold it. Hard links are not needed.
    """
    path = Path(path)
    digest = hashlib.sha256(json.dumps(held, sort_keys=True).encode()).hexdigest()[:16]
    first = path.with_name(f"{path.name}.taken-{digest}")
    passed = []
    while True:
        marker = first.with_name(f"{first.name}.{len(passed)}") if passed else first
        try:
            descriptor = create_private(marker)
        except FileExistsError:
            if not _stale_marker(marker):
                return False
            passed.append(marker)
            continue
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(str(os.getpid()))
        break
    try:
        if read_holder(path) != held:
            return False
        write_json_atomic(path, mine)
        for left in passed:  # the lock is replaced: nobody takes over `held` any more
            left.unlink(missing_ok=True)
        return True
    finally:
        marker.unlink(missing_ok=True)


def read_holder(path: Path, fix: str = "start again in another run folder") -> dict | None:
    """The holder of the JSON lock file `path`: None if there is none, {} (a live holder of no host) if it holds no
    JSON object. InputError, saying `fix`, if it is no file (a pipe would block) or a link to none, which no writer
    could claim or remove. A failed read (EACCES, EIO) is its OSError: it names no holder."""
    try:
        file = open_file(path, fix)
    except FileNotFoundError:
        if os.path.islink(path):
            raise InputError(f"{path} is a symbolic link to a missing file: remove it, or {fix}") from None
        return None
    with file:
        content = file.read()
    try:
        holder = json.loads(content.decode("utf-8"))
    except ValueError:
        return {}
    return holder if isinstance(holder, dict) else {}


def _stale_marker(marker: Path) -> bool:
    """Whether a takeover marker is older than MARKER_STALE_S and its pid, if written, no longer runs (takeovers
    happen only in the holder's host and PID namespace)."""
    try:
        if time.time() - marker.stat().st_mtime < MARKER_STALE_S:
            return False
        with open_file(marker) as file:
            text = file.read().decode("utf-8").strip()
    except (OSError, ValueError):  # also no file, or removed meanwhile: by a winner, after it replaced the lock
        return False
    # without a process id: killed before writing it
    return not text.isdigit() or process_gone(int(text))


def read_json(path: Path, fix: str = "write to another folder", *, strict: bool = False) -> object | None:
    """The JSON value of `path`; None if it is missing or (unless `strict`: InputError) not JSON. InputError, saying
    `fix`, if it is no file."""
    try:
        file = open_file(path, fix)
    except FileNotFoundError:
        return None
    with file:
        try:
            return json.loads(file.read().decode("utf-8"))
        except ValueError as error:
            if strict:
                raise InputError(f"{path} is not valid JSON ({error}): restore it, or {fix}") from None
            return None


def package_versions(names) -> dict[str, str | None]:
    """name -> the installed version of each distribution in `names`, or None."""
    from importlib import metadata

    found: dict[str, str | None] = {}
    for name in names:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def open_file(path: Path, fix: str = "start again in another run folder") -> BinaryIO:
    """`path` open to read bytes (links followed). InputError, saying `fix`, for anything but a regular file,
    refused before it is opened: an open may block on a pipe or act on a device."""
    if not S_ISREG(os.stat(path).st_mode):
        raise InputError(f"{path} is not a file: remove it, or {fix}")
    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)  # never blocks if replaced by a pipe
    file = open(descriptor, "rb")
    if not S_ISREG(os.fstat(descriptor).st_mode):
        file.close()
        raise InputError(f"{path} is not a file: remove it, or {fix}")
    return file


def iter_jsonl(path: Path) -> Iterator[dict]:
    """The rows of a JSON Lines file, in constant memory, without an incomplete last line; none if it is missing."""
    try:
        file = open_file(path)
    except FileNotFoundError:
        return
    with file:
        for number, line in enumerate(file, 1):
            if not line.endswith(b"\n"):
                return  # being written, or cut off by a killed writer
            if line.strip():
                try:
                    row = json.loads(line)
                except ValueError:
                    raise InputError(f"{path}:{number} is not a JSON row: restore the file, or start again in "
                                     "another run folder") from None
                yield row


def _cut_incomplete_line(descriptor: int) -> None:
    """Cut the partial last line a killed writer left; for the file's single writer only."""
    end = position = os.fstat(descriptor).st_size
    while position > 0:  # search backwards, one block at a time: answer files can be large
        start = max(0, position - BLOCK)
        newline = os.pread(descriptor, position - start, start).rfind(b"\n")
        if newline >= 0:
            position = start + newline + 1
            break
        position = start
    if position != end:
        os.ftruncate(descriptor, position)
