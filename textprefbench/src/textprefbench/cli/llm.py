"""Commands `run`, `profile` and `evaluate`."""
from __future__ import annotations

import argparse
import contextlib
import errno
import functools
import importlib.util
import json
import os
import sys
import tempfile
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from textprefbench import fileio
from textprefbench.cli import _common, data
from textprefbench.errors import NO_SPACE, NOT_WRITABLE, Incomplete, InputError, RunStopped, counted, missing_extra

if TYPE_CHECKING:
    import pandas as pd

    from textprefbench.data import Benchmark
    from textprefbench.llm.backends import Backend
    from textprefbench.llm.profiles import ProfileSet
    from textprefbench.llm.settings import Settings
    from textprefbench.llm.store import RunFolder
    from textprefbench.llm.tasks import Task

# backend: (flag, dest) of the options that only it reads
BACKEND_OPTIONS = {"vllm": (("--gpus", "gpus"), ("--seed", "seed"), ("--trust-remote-code", "trust_remote_code")),
                   "api": (("--base-url", "base_url"), ("--api-key-env", "api_key_env"), ("--max-rpm", "max_rpm"),
                           ("--max-tpm", "max_tpm"), ("--workers", "workers"), ("--timeout", "timeout"),
                           ("--max-requests", "max_requests"), ("--yes", "yes"))}
EXTRAS = {"vllm": ("vllm", "vllm"), "api": ("llm_api_client", "api")}  # backend: (module it needs, extra)
PREDICTION_SUFFIXES = (".parquet", ".csv", ".csv.gz")  # files `evaluate` reads as predictions
STUB_MODEL = "stub"  # the model name of a stub run without --model


def configure(command: str, parser: argparse.ArgumentParser) -> None:
    """Add the arguments of `command` and set its `handler`."""
    if command == "evaluate":
        _configure_evaluate(parser)
        return
    _common.add_data(parser)
    _common.add_select(parser)
    if command == "run":
        _common.add_inputs(parser)
    else:
        _common.add_inputs(parser, profiler=True)
    _common.add_backend(parser)
    what = "this run; one --out holds one run" if command == "run" else "this profile run; the profiles are " \
        "exported to <out>/<dataset>/profiles-<split>.parquet"
    parser.add_argument("--out", type=Path, required=True, metavar="DIR", help=f"folder of {what}")
    parser.set_defaults(handler=run if command == "run" else profile)


# --- run and profile -------------------------------------------------------------------------------------------


def run(args: argparse.Namespace) -> int | None:
    """Score the candidate pairs of the sampled users; resumes when repeated. 1 if the user declines to send API
    requests."""
    from textprefbench.llm import profiles, tasks

    bench, settings = _start(args, "score")
    own = profiles.ProfileSet(args.profiles) if args.profiles is not None else None
    linked = args.linked is not None

    def task(dataset: str, backend: Backend) -> Task:
        return tasks.score_task(bench, dataset, args.split, max_users=args.max_users, shard=args.shard,
                                linked=linked, own_profiles=own)

    sent = "the items' original text and community reviews (--linked)" if linked else None
    with out_errors(args.out):
        names = _execute(args, bench, settings, task, linked=linked, own_profiles=own, sent=sent)
    return 1 if names is None else None


def profile(args: argparse.Namespace) -> int | None:
    """Write own profiles of the sampled users from their profiler inputs; export each dataset once every user is
    settled. 1 if the user declines to send API requests."""
    from textprefbench.llm import profiles

    bench, settings = _start(args, "profile")

    def task(dataset: str, backend: Backend) -> Task:
        return profiles.profile_task(bench, dataset, args.split, max_users=args.max_users, shard=args.shard,
                                     max_prompt_tokens=settings.max_prompt_tokens, count=backend.prompt_tokens)

    with out_errors(args.out):
        names = _execute(args, bench, settings, task, sent="the users' own reviews (their profiler inputs)")
    if names is None:
        return 1
    exported, failed = [], False
    for dataset in names:  # a dataset that cannot be exported does not keep the others from it
        try:
            with out_errors(args.out):
                path = profiles.export(args.out, dataset, args.split, bench=bench)
        except Incomplete as reason:
            print(f"{dataset}: {reason}")
            continue
        except InputError as error:
            print(f"textprefbench: error: {error}", file=sys.stderr)
            failed = True
            continue
        exported.append(dataset)
        summary = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        shortened = (f" ({summary['n_fitted']} of {counted(summary['n_users'], 'user')} from shortened profiler "
                     "inputs)" if summary["n_fitted"] else "")
        print(f"{dataset}: profiles in {path}{shortened}")
    if exported:
        options = [f"--profiles {args.out}", f"--split {args.split}"]
        if exported != list(bench.datasets):  # name the datasets that have profiles
            options += [f"--dataset {dataset}" for dataset in exported]
        if args.max_users is not None:
            options.append(f"--max-users {args.max_users}")
        print(f"Score with them: textprefbench run {' '.join(options)} ...")
    return 2 if failed else None  # the exit code of an InputError


# errno of os.link when no hard link can be made here (no support, another device, too many links)
_NO_HARD_LINKS = {errno.EPERM, errno.EXDEV, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS, errno.EMLINK}


@contextlib.contextmanager
def out_errors(out: Path) -> Iterator[None]:
    """A full disk or quota anywhere as RunStopped (the saved work is kept and a rerun resumes), and an OSError of a
    file under `out` that means an --out that cannot be used (no permission, read only, no hard links) as InputError.
    Other OSErrors pass unchanged (exit 74)."""
    try:
        yield
    except BrokenPipeError:
        raise
    except OSError as error:
        name = os.fsdecode(error.filename) if isinstance(error.filename, (str, bytes, os.PathLike)) else None
        where, reason = f" {name}" if name else "", error.strerror or str(error)
        if error.errno in NO_SPACE:
            raise RunStopped(f"cannot write{where} ({reason}): free space or raise the quota, then rerun the command "
                             "to resume") from error
        if name is None or not _inside(Path(name), Path(out)):
            raise
        if error.filename2 is not None and error.errno in _NO_HARD_LINKS:
            raise InputError(f"cannot make a hard link in {Path(name).parent} ({reason}): runs need a file system "
                             "with hard links; choose another --out") from error
        if error.errno in NOT_WRITABLE:
            raise InputError(f"cannot write{where} ({reason}): choose an --out you can write") from error
        raise


def _inside(path: Path, folder: Path) -> bool:
    path, folder = Path(os.path.abspath(path)), Path(os.path.abspath(folder))
    return path == folder or folder in path.parents


def _start(args: argparse.Namespace, task: str) -> tuple[Benchmark, Settings]:
    """Check the options that belong to one backend, load the settings of `task` and open the benchmark."""
    from textprefbench.link.tables import check_locations
    from textprefbench.llm import settings as llm_settings

    _check_backend_options(args)
    if args.backend == "api":
        data.refuse_offline(args, "--backend api sends requests to an endpoint")
    if args.model is None:
        if args.backend != "stub":
            raise InputError(f"--backend {args.backend} needs --model: a Hugging Face id or folder (vllm), or "
                             "openai/<name> or azure/<deployment> (api)")
        args.model = STUB_MODEL
    settings = llm_settings.load(args.model, args.backend, args.settings, args.overrides, task=task)
    source = args.settings or llm_settings.find_file(args.model, args.backend) or "default.toml only"
    print(f"Settings from {source}: {settings}", flush=True)
    bench = data.open_benchmark(args, linked=args.linked)
    check_locations(bench, args.out)  # not in the download, the link output, a cache, the package or a clone
    return bench, settings


def _check_backend_options(args: argparse.Namespace) -> None:
    """Refuse options of another backend than --backend: those given a value other than their default."""
    from textprefbench.llm.api import check_api_key_env

    defaults = _backend_defaults()
    for backend, options in BACKEND_OPTIONS.items():
        if args.backend == backend:
            continue
        flags = [flag for flag, dest in options if getattr(args, dest) != defaults[dest]]
        if flags:
            hint = ("; the API's seed is a request field: --set request.seed=N"
                    if backend == "vllm" and "--seed" in flags and args.backend == "api" else "")
            raise InputError(f"{', '.join(flags)} {'applies' if len(flags) == 1 else 'apply'} to --backend "
                             f"{backend}{hint}")
    if args.backend == "api":
        check_api_key_env(args.base_url, args.api_key_env)


@functools.cache
def _backend_defaults() -> dict:
    """The default value of every backend option."""
    parser = argparse.ArgumentParser()
    _common.add_backend(parser)
    return vars(parser.parse_args([]))


def _execute(args: argparse.Namespace, bench: Benchmark, settings: Settings,
             task_of: Callable[[str, Backend], Task], *,
             sent: str | None, linked: bool = False, own_profiles: ProfileSet | None = None) -> list[str] | None:
    """Make the shard folder of every dataset, confirm API requests, and run them; returns the datasets, or None if
    the user declined to send the requests."""
    from textprefbench.llm import runner, store

    names = data.datasets(bench, args.dataset)
    planned = runner.planned_session(args.backend, args.model, settings, seed=args.seed,
                                     trust_remote_code=args.trust_remote_code)
    backend = _backend(args, settings)
    work = []
    for dataset in names:
        task = task_of(dataset, backend)
        description = runner.description(bench, dataset, args.split, model=args.model, backend=args.backend,
                                         settings=settings, max_users=args.max_users, shard=args.shard,
                                         attempts=args.attempts, task=task.name, linked=linked,
                                         own_profiles=own_profiles)
        work.append((task, store.RunFolder(args.out, description, planned, task.keys(), task, bench=bench)))
    if args.backend == "api" and not _confirm(args, work, sent, backend.endpoint):
        return None
    runner.run(work, lambda: backend, settings, steal_lock=args.steal_lock)
    return names


def _backend(args: argparse.Namespace, settings: Settings) -> Backend:
    """The backend of --backend, made before any work so that its options and its extra are checked first (no model
    loaded, the library not imported)."""
    if args.backend in EXTRAS and not _installed(EXTRAS[args.backend][0]):
        module, extra = EXTRAS[args.backend]
        raise missing_extra(module, extra)
    if args.backend == "vllm":
        from textprefbench.llm.vllm import VLLMBackend

        return VLLMBackend(args.model, settings, gpus=args.gpus, seed=args.seed,
                           trust_remote_code=args.trust_remote_code)
    if args.backend == "api":
        from textprefbench.llm.api import ChatAPIBackend

        return ChatAPIBackend(args.model, settings, base_url=args.base_url, api_key_env=args.api_key_env,
                              max_rpm=args.max_rpm, max_tpm=args.max_tpm, workers=args.workers,
                              timeout_s=args.timeout, max_requests=args.max_requests)
    from textprefbench.llm.backends import StubBackend

    return StubBackend()


def _installed(module: str) -> bool:
    """Whether `module` can be imported, found without importing it."""
    if module in sys.modules:
        return sys.modules[module] is not None
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _confirm(args: argparse.Namespace, work: Sequence[tuple[Task, RunFolder]], sent: str | None,
             endpoint: str) -> bool:
    """Say how many requests at most go to which endpoint (the only one the backend sends to); ask on a terminal,
    else require --yes."""
    from textprefbench.llm.tasks import NOUNS

    open_keys = [(folder, key) for task, folder in work for key in task.keys() if folder.open(key)]
    bound = sum(folder.attempts.allowed - folder.attempts.tries[key] for folder, key in open_keys)
    if not bound:
        return True
    # A request that fails in transport uses no attempt and is sent once more (a second failure stops the run), so
    # the calls are at most twice the attempts left; --max-requests counts every call.
    keys = f"{counted(len(open_keys), 'open ' + NOUNS[work[0][0].name])}"
    if args.max_requests is not None and args.max_requests < 2 * bound:
        most = f"at most {counted(args.max_requests, 'request')} (--max-requests) for {keys}"
    else:
        most = (f"up to {counted(bound, 'request')} for {keys} (at most {counted(2 * bound, 'call')}: a request "
                "that fails in transport is sent once more)")
    line = (f"--backend api sends {most} to {endpoint}{', with ' + sent if sent else ''}; the endpoint may charge "
            "for each request")
    if args.yes:
        print(line, file=sys.stderr, flush=True)
        return True
    if not sys.stdin.isatty():
        raise InputError(f"{line}: pass --yes to send them (stdin is not a terminal)")
    try:
        answer = input(f"{line}.\nSend them? [y/N] ")
    except EOFError:  # Ctrl-D declines
        answer = ""
        print()  # end the prompt's line
    if answer.strip().lower() in ("y", "yes"):
        return True
    print("Nothing sent.", file=sys.stderr)
    return False


# --- evaluate --------------------------------------------------------------------------------------------------


def _configure_evaluate(parser: argparse.ArgumentParser) -> None:
    from textprefbench.metrics import DEFAULT_METRICS, TIE_MODES

    parser.add_argument("path", type=Path, metavar="PATH",
                        help="a run folder (the --out of `run`), a predictions file (user_id, item_id, score: "
                             ".parquet, .csv or .csv.gz), or a folder of <dataset>.parquet predictions")
    _common.add_data(parser)
    _common.add_select(parser)
    group = parser.add_argument_group("evaluate")
    group.add_argument("--partial", action="store_true",
                       help="evaluate the users whose candidates all have a score, and say how many they are")
    group.add_argument("--candidates", type=Path, metavar="FILE",
                       help="candidates file (user_id, item_id, label) for a predictions file, as the benchmark's "
                            "evaluate.py; reads nothing else")
    group.add_argument("--ties", choices=TIE_MODES, default="average",
                       help="average: expected value over the orders of tied scores (default); numpy-2.3.5: the "
                            "paper's tables; numpy-2.3.5-negated: the paper's per-user files")
    group.add_argument("--metrics", type=_metric_list, default=DEFAULT_METRICS, metavar="LIST",
                       help="comma-separated metrics: auc, ndcg@k, mrr, precision@k, recall@k (default: "
                            f"{','.join(DEFAULT_METRICS)})")
    group.add_argument("--save", type=Path, metavar="FILE", help="also write the metrics, with 95%% intervals, as JSON")
    group.add_argument("--per-user", type=Path, metavar="CSV", help="also write the metrics of every user")
    group.add_argument("--export", type=Path, metavar="DIR",
                       help="run folders: also write the scores used, <DIR>/<dataset>.parquet")
    parser.set_defaults(handler=evaluate)


def _metric_list(text: str) -> tuple[str, ...]:
    names = tuple(dict.fromkeys(name.strip() for name in text.split(",") if name.strip()))
    if not names:
        raise argparse.ArgumentTypeError("name at least one metric, e.g. auc,ndcg@10,mrr")
    return names


def evaluate(args: argparse.Namespace) -> int | None:
    """Metrics of a run folder, a predictions file or a folder of predictions; 1 if nothing could be evaluated."""
    path = args.path
    from textprefbench.llm import store

    if not fileio.exists(path):
        raise InputError(f"{path}: no such run folder or predictions file")
    # A run folder holds run-<split>.json or <dataset>/<split>/part-i-of-n (its datasets are checked once known).
    run = fileio.is_dir(path) and bool(fileio.entries(path, "run-*.json") or store.part_folders(path))
    _check_outputs(args, run)
    for flag, value, file in (("--per-user", args.per_user, True), ("--export", args.export, False)):
        if value is not None:  # they name users, which in a dataset directory are source ids
            fileio.check_private(value, flag, "write it elsewhere", file=file)
    if args.candidates is not None:
        return _evaluate_candidates(args)
    bench = data.open_benchmark(args)
    for flag, value in (("--save", args.save), ("--per-user", args.per_user), ("--export", args.export)):
        if value is not None:
            data.outside(bench, value, flag)
    # A folder without run-<split>.json: one of predictions if it holds such files (`_prediction_files`), else a run
    # if a split folder of one of its datasets holds shards; one that cannot be read is an OSError, not predictions
    named = {f"{dataset}{suffix}" for dataset in bench.datasets for suffix in PREDICTION_SUFFIXES}
    predictions = fileio.is_dir(path) and any(file.name in named and file.is_file() for file in fileio.entries(path))
    if run or (fileio.is_dir(path) and not predictions and store.part_folders(path, datasets=bench.datasets)):
        return _evaluate_run(args, bench)
    if args.export is not None:
        raise InputError("--export writes the scores of a run folder: prediction files hold them already")
    return _evaluate_predictions(args, bench)


def _check_outputs(args: argparse.Namespace, run: bool, exported: Sequence[str] = ()) -> None:
    """InputError if an output of `evaluate` (--save, --per-user, --export) would overwrite what it reads or another
    output: PATH or --candidates (also through a symlink or a hard link), a place in the run folder PATH (also in a
    folder that a link there leads to, or a file a link there leads to), a file of predictions (.parquet, .csv,
    .csv.gz) in the folder PATH or one that a link there leads to (an atomic replace would turn the link into the
    output), or the file --export writes for a dataset of `exported`."""
    named = (("--save", args.save), ("--per-user", args.per_user), ("--export", args.export))
    outputs = [(flag, Path(value)) for flag, value in named if value is not None and flag != "--export"]
    if args.export is not None:
        outputs[:0] = [("--export", args.export), *((f"--export ({name})", args.export / f"{name}.parquet")
                                                    for name in exported)]
    if not outputs:
        return  # nothing to check: a run is read, never walked, without them
    inputs = [("the input", args.path), *([("--candidates", args.candidates)] if args.candidates is not None else [])]
    folder = args.path.resolve() if args.path.is_dir() else None
    folders, files = _read_places(args.path, run)
    for n, (flag, output) in enumerate(outputs):
        places = fileio.destinations(output, flag)  # also the name of a final link, which a replace makes a file
        if any(place in files or not folders.isdisjoint(place.parents)
               or (folder in place.parents and place.name.endswith(PREDICTION_SUFFIXES)) for place in places):
            raise InputError(f"{flag} {output} is inside {'the run folder' if run else 'the predictions folder'} "
                             f"{args.path}: write it elsewhere")
        for other, path in [*inputs, *outputs[:n]]:
            if path.resolve() in places or (output.exists() and path.exists() and os.path.samefile(output, path)):
                raise InputError(f"{flag} {output} is the same file as {other}: write it elsewhere")


def _read_places(path: Path, run: bool) -> tuple[set[Path], set[Path]]:
    """The folders that no output of `evaluate` may go into and the files it must not replace, resolved, as links
    lead: for a run folder PATH, PATH and the folders of its shards (`<dataset>/<split>/part-i-of-n`,
    `store.part_folders`) with their split and dataset folders, and the files in them; for a folder of predictions,
    its prediction files."""
    from textprefbench.llm import store

    def real(path: Path) -> Path:
        return Path(os.path.realpath(path))  # a loop of links is no file that evaluate reads

    if not path.is_dir():
        return set(), set()
    if not run:
        return set(), {real(file) for file in path.iterdir() if file.name.endswith(PREDICTION_SUFFIXES)}
    folders = {path, *(folder for part in store.part_folders(path) for folder in (part, *part.parents[:2]))}
    return {real(folder) for folder in folders}, {real(file) for folder in folders for file in folder.iterdir()}


def _evaluate_run(args: argparse.Namespace, bench: Benchmark) -> int | None:
    from textprefbench.llm import results

    if args.partial:
        raise InputError("--partial applies to prediction files: a run folder is evaluated on its complete "
                         "datasets; pass --max-users N to evaluate its first N users")
    started = [name for name in bench.datasets if fileio.is_dir(args.path / name / args.split)]
    names = data.datasets(bench, args.dataset) if args.dataset else started
    if not names:
        print(f"No {args.split} run under {args.path}", file=sys.stderr)
        return 1
    _check_outputs(args, True, names)
    with tempfile.TemporaryDirectory(prefix="textprefbench-scores-") as scratch:
        export = args.export or (Path(scratch) if args.per_user is not None else None)
        found = results.evaluate(bench, args.path, args.split, names, max_users=args.max_users, ties=args.ties,
                                 metrics=args.metrics, export=export)
        if not found:
            print(f"No complete dataset under {args.path}", file=sys.stderr)
            return 1
        print(results.show(found, len(names)))
        if args.per_user is not None:
            from textprefbench.metrics import KEYS, read_predictions

            tables = {}
            for dataset in found:
                scores = read_predictions(export / f"{dataset}.parquet")
                candidates = bench.candidates(dataset, args.split).merge(scores[KEYS], on=KEYS)
                tables[dataset] = (candidates, scores)
            _write_per_user(args, tables)
    if args.save is not None:
        fileio.write_json_atomic(args.save, found)
    return None


def _evaluate_predictions(args: argparse.Namespace, bench: Benchmark) -> int | None:
    from textprefbench.llm import results
    from textprefbench.metrics import read_predictions, summarise

    files = _prediction_files(args, bench)
    tables, found = {}, {}
    hint = ("check --max-users, or pass --partial" if args.max_users is not None else
            "pass --max-users N if they are the benchmark's first N sampled users, or --partial")
    for dataset, file in files.items():
        full = bench.candidates(dataset, args.split, max_users=args.max_users)
        what, predictions = f"{file} ({dataset}, {args.split})", read_predictions(file)
        if args.max_users is not None:
            _within_sample(full, predictions, what, args.max_users)
        candidates, scores = _covered(full, predictions, what, partial=args.partial, hint=hint)
        tables[dataset] = candidates, scores
        found[dataset] = summarise(candidates, scores, metrics=args.metrics, ties=args.ties)
    print(results.show(found, len(files), run_columns=False))
    if args.per_user is not None:
        _write_per_user(args, tables)
    if args.save is not None:
        fileio.write_json_atomic(args.save, found)
    return None


def _prediction_files(args: argparse.Namespace, bench: Benchmark) -> dict[str, Path]:
    """{dataset: predictions file} of PATH: a file (with one --dataset) or a folder of <dataset>.<suffix>."""
    path = args.path
    if path.is_file():
        if len(args.dataset or ()) != 1:
            raise InputError(f"{path} is the predictions of one dataset: name it with --dataset, or pass the "
                             "candidates file with --candidates")
        return {data.datasets(bench, args.dataset)[0]: path}
    files: dict[str, Path] = {}
    for dataset in bench.datasets:
        present = [path / f"{dataset}{suffix}" for suffix in PREDICTION_SUFFIXES
                   if (path / f"{dataset}{suffix}").is_file()]
        if len(present) > 1:
            raise InputError(f"{path} holds {' and '.join(file.name for file in present)}: keep one file per dataset")
        if present:
            files[dataset] = present[0]
    if not files:
        raise InputError(f"{path} holds neither a run (<dataset>/<split>/part-i-of-n) nor predictions "
                         "(<dataset>.parquet, .csv or .csv.gz)")
    names = data.select(args.dataset, list(files), path)
    return {name: files[name] for name in names}


def _within_sample(candidates: pd.DataFrame, scores: pd.DataFrame, what: str, max_users: int) -> None:
    """InputError if `scores` scores users beyond the --max-users sample `candidates`."""
    beyond = len(set(scores.user_id.dropna().unique()) - set(candidates.user_id.unique()))
    if beyond:
        raise InputError(f"{what} scores {counted(beyond, 'user')} beyond the first {max_users} sampled: pass "
                         f"--max-users {max_users + beyond} if they are the first {max_users + beyond} sampled "
                         "users, or --partial without --max-users")


def _covered(candidates: pd.DataFrame, scores: pd.DataFrame, what: str, *, partial: bool,
             hint: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(candidates, scores) to evaluate: all of them when every user's candidates have a score; with `partial`,
    those of the users whose candidates all have one (printing how many); else InputError naming `hint`."""
    import pandas as pd

    from textprefbench.metrics import KEYS

    scored = scores.loc[scores.score.notna(), KEYS].drop_duplicates()
    found = candidates[KEYS].merge(scored, on=KEYS, how="left", indicator=True)["_merge"].eq("both").to_numpy()
    complete = pd.Series(found, index=candidates.user_id.to_numpy(dtype=object)).groupby(level=0, sort=False).all()
    n_complete, n_users = int(complete.sum()), len(complete)
    if n_complete == n_users:
        return candidates, scores
    if not partial:
        raise InputError(f"{what} scores {n_complete} of {counted(n_users, 'user')} completely: {hint} to evaluate the "
                         "complete users only")
    if not n_complete:
        raise InputError(f"{what} scores no user completely: nothing to evaluate")
    users = complete.index[complete.to_numpy()]
    print(f"{what}: evaluated on {n_complete} of {counted(n_users, 'user')}")
    return (candidates[candidates.user_id.isin(users)].reset_index(drop=True),
            scores[scores.user_id.isin(users)].reset_index(drop=True))


def _evaluate_candidates(args: argparse.Namespace) -> None:
    """The benchmark's evaluate.py: a predictions file against a candidates file, nothing else read. Prints the means
    as evaluate.py does; --save writes the summary with 95% intervals, as the other inputs of `evaluate`."""
    from textprefbench.metrics import evaluate as metrics_evaluate
    from textprefbench.metrics import read_predictions, summarise

    for flag, given in (("--data", args.data is not None), ("--revision", args.revision is not None),
                        ("--dataset", bool(args.dataset)), ("--split", args.split != "test"),
                        ("--max-users", args.max_users is not None), ("--export", args.export is not None)):
        if given:
            raise InputError(f"{flag} needs the benchmark: leave out --candidates, or leave out {flag}")
    if not args.path.is_file():
        raise InputError(f"--candidates takes one predictions file, not the folder {args.path}")
    candidates, scores = _covered(_read_candidates(args.candidates), read_predictions(args.path), str(args.path),
                                  partial=args.partial, hint="pass --partial")
    per_user, means = metrics_evaluate(candidates, scores, metrics=args.metrics, ties=args.ties)
    if args.per_user is not None:
        _write_csv(args.per_user, per_user.reset_index())
    for name, value in means.items():
        print(f"{name}: {value:.6f}" if name != "n_users" else f"{name}: {value}")
    if args.save is not None:
        fileio.write_json_atomic(args.save, summarise(candidates, scores, metrics=args.metrics, ties=args.ties))


def _read_candidates(path: Path) -> pd.DataFrame:
    """A candidates file (user_id, item_id, label): Parquet, CSV or gzipped CSV; ids as text (`metrics.read_csv`)."""
    import pandas as pd
    from pyarrow import ArrowException

    from textprefbench.metrics import KEYS, read_csv

    if not path.is_file():
        raise InputError(f"--candidates {path}: no such file")
    parquet = path.name.lower().endswith(".parquet")
    if not parquet and not path.name.lower().endswith((".csv", ".csv.gz")):
        raise InputError(f"--candidates {path}: a candidates file ends in .parquet, .csv or .csv.gz")
    try:
        frame = pd.read_parquet(path) if parquet else read_csv(path, "label")
    except (ArrowException, ValueError, OSError, EOFError) as error:
        raise InputError(f"--candidates {path}: not a readable candidates file ({type(error).__name__})") from None
    if missing := [column for column in (*KEYS, "label") if column not in frame.columns]:
        raise InputError(f"--candidates {path} has no column {', '.join(missing)}: it needs user_id, item_id, label")
    for key in KEYS:
        if not pd.api.types.is_string_dtype(frame[key]):
            frame[key] = frame[key].map(str, na_action="ignore")
    return frame


def _write_per_user(args: argparse.Namespace, tables: dict[str, tuple[pd.DataFrame, pd.DataFrame]]) -> None:
    """One CSV row per dataset and user (columns dataset, user_id and the metrics)."""
    import pandas as pd

    from textprefbench.metrics import per_user

    frames = [per_user(candidates, scores, metrics=args.metrics, ties=args.ties).reset_index()
              .assign(dataset=dataset) for dataset, (candidates, scores) in tables.items()]
    table = pd.concat(frames, ignore_index=True)
    _write_csv(args.per_user, table[["dataset", *table.columns[:-1]]])


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    """Write `frame` as CSV through `fileio.write_private` (the rows name users), compressed or archived as pandas
    infers from the name of `path` (`.csv.gz`, `.zip`, `.tar.gz`): pandas writes a file of that name in a private
    temporary folder, so it also names an archive's member after `path`."""
    def write(temporary: Path) -> None:
        with tempfile.TemporaryDirectory(prefix=f"{temporary.name}.", dir=temporary.parent) as folder:
            named = Path(folder) / path.name
            frame.to_csv(named, index=False)
            os.chmod(named, 0o600)
            os.replace(named, temporary)

    fileio.write_private(path, write)
