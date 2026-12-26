"""Exception types. The command line prints only their message, one line that names the fix.

Messages may contain public benchmark ids (`u` + 24 hex, item ids), never source ids, review or profile text.
"""
from __future__ import annotations

import contextlib
import errno
import importlib
import math
import sys
from collections.abc import Iterable, Iterator
from types import ModuleType


class TextPrefBenchError(Exception):
    """Base class; the command line prints only the message."""


class InputError(TextPrefBenchError, ValueError):
    """A mistake in what the user passed (exit 2)."""


class IntegrityError(TextPrefBenchError, ValueError):
    """A file or table differs from its reference (exit 2)."""


class Incomplete(TextPrefBenchError):
    """Pairs, shards or profiles are missing; the rest may be fine."""


class RunStopped(TextPrefBenchError, RuntimeError):
    """The backend, endpoint, network or disk failed; saved work is kept and a rerun resumes (exit 3)."""


def say(text: str) -> None:
    """Print a line of progress or a notice on stderr at once (stdout holds the results)."""
    print(text, file=sys.stderr, flush=True)


def warn(text: str) -> None:
    """`say` a warning."""
    say(f"textprefbench: warning: {text}")


NO_SPACE = frozenset({errno.ENOSPC, errno.EDQUOT})  # a full disk or quota: a rerun resumes once there is room
NOT_WRITABLE = frozenset({errno.EACCES, errno.EPERM, errno.EROFS})  # a folder this process may not write
# a destination that is not a valid path: a file where a folder is needed (or the reverse), a name too long, a loop
INVALID_PATH = frozenset({errno.ENOTDIR, errno.EISDIR, errno.EEXIST, errno.ENAMETOOLONG, errno.ELOOP})


def unwritable(error: OSError, failed: str, advice: str) -> InputError | RunStopped | OSError:
    """The error for an OSError while writing, "<failed> (<error>)...": RunStopped for a full disk or quota (a rerun
    resumes once there is room), an InputError that says `advice` for NOT_WRITABLE or INVALID_PATH (or no errno),
    otherwise an OSError of the same errno (exit 74, as for any other system error)."""
    if error.errno in NO_SPACE:
        return RunStopped(f"{failed} ({error}): free some space, then rerun the command to resume")
    if error.errno is None or error.errno in NOT_WRITABLE | INVALID_PATH:
        return InputError(f"{failed} ({error}): {advice}")
    return OSError(error.errno, f"{failed} ({error.strerror or error})")


@contextlib.contextmanager
def writing(failed: str, advice: str) -> Iterator[None]:
    """An OSError of the block raised as `unwritable(error, failed, advice)`."""
    try:
        yield
    except OSError as error:
        raise unwritable(error, failed, advice) from None


class MissingExtra(TextPrefBenchError, ImportError):
    """An optional dependency is not installed; the message names the extra to install (exit 2)."""


def install_hint(extra: str) -> str:
    """How to install an extra. Not from PyPI by name: textprefbench is not there yet, so pip would install whatever
    another account uploads under that name."""
    return f"pip install './textprefbench[{extra}]' from the root of a clone of the repository (not on PyPI yet)"


def missing_extra(module: str, extra: str) -> MissingExtra:
    """The MissingExtra for a `module` that `extra` installs."""
    return MissingExtra(f"{module} is not installed: {install_hint(extra)}")


def require(module: str, extra: str) -> ModuleType:
    """Import `module`, or raise `missing_extra(module, extra)`.

    Only a missing `module` (or one of its parent packages) becomes MissingExtra: a missing dependency of an installed
    module is a broken installation and keeps its own error.
    """
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as error:
        parts = module.split(".")
        if error.name not in {".".join(parts[:n]) for n in range(1, len(parts) + 1)}:
            raise
        raise missing_extra(module, extra) from error


SEED_MAX = 2**32 - 1  # the largest seed of numpy's RandomState (and of the implicit and sklearn models)


def check_int(value: object, name: str, *, minimum: int = 0, maximum: int | None = None) -> int:
    """`value` as a Python int (NumPy numbers are not JSON), InputError unless it is an integer, Python or NumPy (not
    a bool), >= `minimum` (and <= `maximum`)."""
    import numpy as np

    if (isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum
            or (maximum is not None and value > maximum)):
        bounds = ("a positive integer" if minimum == 1 and maximum is None else
                  f"an integer >= {minimum}" if maximum is None else f"an integer from {minimum} to {maximum}")
        raise InputError(f"{name} must be {bounds}, not {value!r}")
    return int(value)


def check_seed(value: object, name: str = "seed") -> int:
    """`value` as an int seed for RandomState: InputError unless an integer from 0 to SEED_MAX."""
    return check_int(value, name, maximum=SEED_MAX)


def check_number(value: object, name: str, *, positive: bool = True) -> float:
    """`value` as a Python float, InputError unless it is a finite number, Python or NumPy (not a bool), > 0
    (`positive`) or >= 0."""
    import numpy as np

    try:
        number = float(value) if isinstance(value, (int, float, np.integer, np.floating)) else math.nan
    except OverflowError:  # an int too large for a float
        number = math.nan
    if isinstance(value, bool) or not math.isfinite(number) or number < 0 or (positive and number == 0):
        raise InputError(f"{name} must be a {'positive number' if positive else 'number >= 0'}, not {value!r}")
    return number


def names(values: Iterable[str], what: str) -> list[str]:
    """`values` as a list without repeats (first occurrence kept); InputError for a single string or a non-string."""
    if isinstance(values, (str, bytes)):
        raise InputError(f"{what} must be a list of names, not the string {values!r}: pass [{values!r}]")
    found = list(dict.fromkeys(values))
    if bad := [value for value in found if not isinstance(value, str)]:
        raise InputError(f"{what} must be names (strings), not {bad[0]!r}")
    return found


def counted(count: int, noun: str) -> str:
    """A count and its noun for messages: "1 user", "2 users", "1,000 open pairs"."""
    return f"{count:,} {noun}{'' if count == 1 else 's'}"
