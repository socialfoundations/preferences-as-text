"""The `textprefbench` command.

Each command lives in one of the modules `cli/{data,llm,link,baselines,study}.py`, imported only when its command runs.
A command module provides `configure(command, parser)`, which adds the command's arguments and sets the default
`handler`: a function of the parsed arguments returning an exit code (None = 0).

Exit codes: 0 ok; 1 a `--check` difference or nothing complete to evaluate (returned by handlers); 2 an error in the
input or the data (one line `textprefbench: error: <message>`); 3 stopped (a failure of the backend or the network, a
full disk or quota, Ctrl-C or SIGTERM; saved work is kept and a rerun resumes); 70 an unexpected exception
(traceback: a bug); 74 an operating-system error, such as an I/O error of the file system (one line `textprefbench:
system error: <message>`), except that a full disk or quota is 3 and a destination (`--out`, `--save`, ...) that
cannot be written, is not a valid path or has no hard links is 2 (`map_os_error`); 141 the reader of the output went
away (`textprefbench preview | head`), as for programs a shell sees ended by SIGPIPE.
"""
from __future__ import annotations

import argparse
import contextlib
import errno
import importlib
import os
import signal
import sys
import threading
import traceback
from collections.abc import Iterator, Sequence
from pathlib import Path

from textprefbench._version import __version__
from textprefbench.errors import INVALID_PATH, NO_SPACE, NOT_WRITABLE, InputError, RunStopped, TextPrefBenchError

# command: (module under textprefbench.cli, one-line help)
COMMANDS: dict[str, tuple[str, str]] = {
    "download": ("data", "download and verify the benchmark files"),
    "preview": ("data", "print the first chat of each dataset (no GPU)"),
    "run": ("llm", "score candidate pairs with an LLM; resumes when repeated"),
    "profile": ("llm", "write own user profiles from profiler inputs; resumes when repeated"),
    "evaluate": ("llm", "metrics of a run folder or of prediction files"),
    "baselines": ("baselines", "score the reference methods, or check them against the published results"),
    "link": ("link", "rebuild the original item text, reviews and profiler inputs from the upstream files"),
    "tags": ("study", "tag the items with the tags of own profiles (categorical representation; GPU)"),
    "tune": ("study", "tune CF and the categorical MLP on split train, then report the best on split test"),
}
# SIGTERM (condor_rm, eviction, timeout) exits through `finally`: locks and partial files removed
SIGTERM_COMMANDS = frozenset({"download", "link", "run", "profile", "tags", "tune", "baselines"})
EXIT_INPUT, EXIT_STOPPED, EXIT_BUG, EXIT_SYSTEM, EXIT_PIPE = 2, 3, 70, 74, 141


def build_parser(command: str | None = None) -> argparse.ArgumentParser:
    """The parser of all commands; only `command`'s module is imported to add its arguments."""
    from textprefbench.hub import TESTED_REVISION

    parser = argparse.ArgumentParser(prog="textprefbench", description="TextPrefBench: score and evaluate models of "
                                     "user preferences on the benchmark.")
    parser.add_argument("--version", action=_Version, help="show the version and the tested benchmark revision, then "
                        "exit", version=f"textprefbench {__version__} (tested benchmark revision {TESTED_REVISION})")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for name, (module, help_text) in COMMANDS.items():
        subparser = commands.add_parser(name, help=help_text, description=help_text[0].upper() + help_text[1:] + ".")
        if name == command:
            importlib.import_module(f"textprefbench.cli.{module}").configure(name, subparser)
    return parser


class _Version(argparse.Action):
    """argparse's version action, without the line wrapping that splits the revision from its label."""

    def __init__(self, option_strings, version: str, dest=argparse.SUPPRESS, default=argparse.SUPPRESS,
                 help=None):
        super().__init__(option_strings, dest=dest, default=default, nargs=0, help=help)
        self.version = version

    def __call__(self, parser, namespace, values, option_string=None):
        print(self.version)
        parser.exit()


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; returns its exit code."""
    argv = list(sys.argv[1:] if argv is None else argv)
    command = next((arg for arg in argv if not arg.startswith("-")), None)
    try:
        args = build_parser(command if command in COMMANDS else None).parse_args(argv)
    except SystemExit as stop:  # --help, --version or a usage error (2)
        return stop.code if isinstance(stop.code, int) else EXIT_INPUT
    with sigterm_exits() if args.command in SIGTERM_COMMANDS else contextlib.nullcontext():
        code = _handle(args)
    end_if_calls_out(code)
    return code


def _handle(args: argparse.Namespace) -> int:
    """The exit code of the command's handler, after printing the error or stop it raised."""
    try:
        code = args.handler(args)
        sys.stdout.flush()  # a closed pipe shows here, not in the interpreter's flush at exit
    except BrokenPipeError:
        _discard_stdout()
        return EXIT_PIPE
    except RunStopped as error:
        print(f"textprefbench: stopped: {error}", file=sys.stderr)
        return EXIT_STOPPED
    except KeyboardInterrupt:
        print("textprefbench: stopped; saved work is kept: rerun the command to resume", file=sys.stderr)
        return EXIT_STOPPED
    except TextPrefBenchError as error:
        print(f"textprefbench: error: {error}", file=sys.stderr)
        return EXIT_INPUT
    except Exception as error:
        if isinstance(error, OSError) and error.errno is not None:  # a failed system call, not a library's OSError
            return _system_error(args, error)
        traceback.print_exc()
        print(f"textprefbench {__version__}: unexpected error, a bug: please report it with the traceback above",
              file=sys.stderr)
        return EXIT_BUG
    return 0 if code is None else int(code)


DESTINATIONS = ("out", "save", "per_user", "export", "local_dir")  # the options that name what a command writes
# A parser that sets the default `read_only` (e.g. ("out",)) only reads those options: they are not destinations.
# errno of os.link when no hard link can be made (no support, another device, too many links)
NO_HARD_LINKS = frozenset({errno.EPERM, errno.EXDEV, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS, errno.EMLINK})


def _system_error(args: argparse.Namespace, error: OSError) -> int:
    """Print a failed system call and return its exit code: 3 or 2 as `map_os_error` says, otherwise 74."""
    if (found := map_os_error(args, error)) is None:
        print(f"textprefbench: system error: {error}; fix its cause and rerun the command", file=sys.stderr)
        return EXIT_SYSTEM
    stopped = isinstance(found, RunStopped)
    print(f"textprefbench: {'stopped' if stopped else 'error'}: {found}", file=sys.stderr)
    return EXIT_STOPPED if stopped else EXIT_INPUT


def map_os_error(args: argparse.Namespace, error: OSError) -> RunStopped | InputError | None:
    """The error to report for a failed system call: RunStopped for a full disk or quota anywhere (a rerun resumes);
    for a file of a destination (DESTINATIONS) or of its parents, an InputError if no hard link can be made there,
    or if it cannot be written or is not a valid path; else None (a system error)."""
    name = next((os.fsdecode(name) for name in (error.filename, error.filename2)
                 if isinstance(name, (str, bytes, os.PathLike))), None)
    where, reason = f" {name}" if name else "", error.strerror or str(error)
    if error.errno in NO_SPACE:
        return RunStopped(f"cannot write{where} ({reason}): free some space, then rerun the command to resume")
    if name is None or (flag := _destination(args, Path(name))) is None:
        return None
    if error.filename2 is not None and error.errno in NO_HARD_LINKS:
        return InputError(f"cannot make a hard link in {Path(name).parent} ({reason}): runs need a file system with "
                          f"hard links; choose another {flag}")
    if error.errno in NOT_WRITABLE | INVALID_PATH:
        return InputError(f"cannot write{where} ({reason}): choose {'an' if flag[2] in 'aeiou' else 'a'} {flag} you "
                          "can write")
    return None


def _destination(args: argparse.Namespace, path: Path) -> str | None:
    """The option (--out, ...) of the destination of the command that `path` is in, is a parent of, or is a
    temporary file next to; None if there is none."""
    path = Path(os.path.abspath(path))
    read_only = getattr(args, "read_only", ())
    for name in DESTINATIONS:
        if isinstance(value := getattr(args, name, None), (str, os.PathLike)) and name not in read_only:
            value = Path(os.path.abspath(value))
            if (path == value or value in path.parents or path in value.parents
                    or (path.parent == value.parent and path.name.startswith(f".{value.name}."))):
                return "--" + name.replace("_", "-")
    return None


def end_if_calls_out(code: int) -> None:
    """End the process at once with exit code `code` if a stopped API backend still has calls out (`api.calls_out`):
    their replies are dropped, and the interpreter's exit would wait for them, up to the timeout of a call. Saved work
    and locks are settled by then."""
    api = sys.modules.get("textprefbench.llm.api")
    if api is None or not api.calls_out():
        return
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()
    os._exit(code)


def _discard_stdout() -> None:
    """Point stdout at os.devnull, so that the output still buffered does not raise again at exit."""
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        os.close(devnull)
    except (OSError, ValueError):  # no file descriptor (e.g. a captured stdout): nothing is flushed to a pipe
        pass


@contextlib.contextmanager
def sigterm_exits() -> Iterator[None]:
    """Within the block, SIGTERM (condor_rm, an eviction, a timeout) raises SystemExit(3), so that `finally` blocks
    run and shard locks are removed, as in the commands: for scripts that call the package. Main thread only; the
    previous handler is restored after the block. If an API run stopped that way still has calls out, the process
    ends when the SystemExit leaves the block (`end_if_calls_out`)."""
    previous = _exit_on_sigterm()
    try:
        yield
    except SystemExit as stop:
        if stop.code == EXIT_STOPPED:
            end_if_calls_out(EXIT_STOPPED)
        raise
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)


def _exit_on_sigterm():
    """Turn the first SIGTERM into SystemExit(3) so that `finally` blocks run, and ignore later ones so that they
    cannot abort that cleanup; returns the previous handler (None outside the main thread, where signals cannot be
    handled)."""
    if threading.current_thread() is not threading.main_thread():
        return None

    def stop(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)  # a second condor_rm or a forwarded signal: let cleanup finish
        print("textprefbench: stopped by SIGTERM; saved work is kept: rerun the command to resume", file=sys.stderr)
        raise SystemExit(EXIT_STOPPED)

    return signal.signal(signal.SIGTERM, stop)
