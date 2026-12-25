"""Helpers shared by the paper's entry points (scripts/): KEY=VALUE options, exit codes, file names and the
appendix statistics file (local copies of databases: `llms_for_md.sources.local_copy`)."""
from __future__ import annotations

import ast
import dataclasses
import errno
import hashlib
import json
import logging
import os
import re
import sys
from argparse import Action, ArgumentParser, Namespace, RawDescriptionHelpFormatter
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from textprefbench import fileio
from textprefbench.errors import unwritable

if TYPE_CHECKING:
    from llms_for_md.protocol import Split
    from llms_for_md.sources import SourceTables

logger = logging.getLogger(__name__)


LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


def script_parser(doc: str, dataset_dir: str | None = "dataset directory of build_dataset.py", *,
                  dataset: str = "goodreads_fantasy_paranormal", split: bool = False) -> ArgumentParser:
    """A script's parser: the first paragraph of `doc` as description and, unless `dataset_dir` (its help) is None,
    --dataset-dir and --dataset (help example `dataset`); `split` adds --split."""
    parser = ArgumentParser(description=doc.split("\n\n")[0], formatter_class=RawDescriptionHelpFormatter)
    if dataset_dir is not None:
        parser.add_argument("--dataset-dir", type=Path, required=True, help=dataset_dir)
        parser.add_argument("--dataset", required=True, help=f"dataset name, e.g. {dataset}")
    if split:
        parser.add_argument("--split", required=True, choices=("train", "test"),
                            help="train: the paper's validation users; test: its test users")
    return parser


def add_job_options(parser: ArgumentParser, *, log_level: str | None = "INFO") -> None:
    """--log-level (default `log_level`; None: none) and the scheduler's --results-dir (which the submitter always
    passes)."""
    if log_level is not None:
        parser.add_argument("--log-level", default=log_level, choices=LOG_LEVELS)
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="job folder of scripts/submit_htcondor_jobs.py (its scheduler logs hold the output)")


def basic_logging(args: Namespace) -> None:
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(message)s")


class KeyValueAction(Action):
    """argparse action for repeated `--flag KEY=VALUE` options into one dict; values are Python literals when they
    parse as one (int, float, bool, list, dict, ...), else strings."""

    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs=None, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        key, sep, val_str = values.partition("=")
        if not sep:
            parser.error(f"{option_string} expects KEY=VALUE (got: {values!r})")
        try:
            val = ast.literal_eval(val_str)
        except (ValueError, SyntaxError):
            val = val_str
        current = getattr(namespace, self.dest, None)
        if current is None:
            current = {}
        current[key] = val
        setattr(namespace, self.dest, current)


def hash_dict(d: dict, length: int = 8) -> str:
    """SHAKE-256 hex digest of `d` as sorted-key JSON, `length` characters (job hashes, db_hash, user_ids_hash)."""
    return hashlib.shake_256(json.dumps(d, sort_keys=True).encode()).hexdigest(length // 2)


def load_dotenv() -> Path | None:
    """Load the checkout's .env (API keys of the LLM gateway), if python-dotenv and the file are there; returns its
    path. The checkout is `site_config.repo_root()` (LLMS_FOR_MD_REPO_ROOT, this package's checkout, or the one of
    the running script), so that a non-editable install still reads the .env of the checkout it runs from."""
    from llms_for_md.pipeline import site_config

    try:
        from dotenv import load_dotenv as load
    except ModuleNotFoundError:
        return None
    try:
        path = site_config.repo_root() / ".env"
    except site_config.UnsetSiteVariableError:
        logger.warning("no checkout found to read .env from: API keys come from the environment only (set "
                       "LLMS_FOR_MD_REPO_ROOT to the checkout)")
        return None
    if not path.is_file():
        logger.warning("no %s: API keys come from the environment only", path)
        return None
    load(path)
    return path


def failed(error: Exception) -> int:
    """For a script's `except (TextPrefBenchError, OSError)`: print the error in one line and return the exit code of
    the textprefbench command, 3 if a rerun resumes (Incomplete, RunStopped: e.g. a full disk), 2 for another input
    error, 74 for a failed system call such as EIO. An OSError with no errno (a library's) is raised again."""
    from textprefbench.errors import Incomplete, RunStopped, TextPrefBenchError

    if isinstance(error, TextPrefBenchError):
        print(f"error: {error}", file=sys.stderr)
        return 3 if isinstance(error, (Incomplete, RunStopped)) else 2
    if not isinstance(error, OSError) or not error.errno:
        raise error
    print(f"error: system error: {error}; fix its cause and rerun the command", file=sys.stderr)
    return 74


def sanitize_name(name: str, *, omit_org: bool = False) -> str:
    """`name` lower-cased with runs of other characters than letters and digits as one "_" (for file names);
    `omit_org` drops an organisation prefix ("org/model", "org--model")."""
    if omit_org:
        if "/" in name:
            name = name.split("/")[-1]
        if "--" in name:
            name = name.split("--")[-1]
    sanitized = re.sub(r"[^a-zA-Z0-9]", "_", name.lower())
    return re.sub(r"_+", "_", sanitized).strip("_")


def get_results_file_prefix(model_name: str) -> str:
    """`<YYYY-mm-dd_HH-MM-SS>_<sanitized model name>`: the prefix of a run's result files."""
    curr_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return f"{curr_timestamp}_{sanitize_name(model_name, omit_org=True)}"


def dataset_tag(source: SourceTables) -> str:
    """`<source>_<sanitized category>`, e.g. goodreads_fantasy_paranormal or amazon_toys_games."""
    return f"{source.source}_{sanitize_name(source.category)}"


def write_appendix_statistics(source: SourceTables, split: Split, *, results_dir: Path,
                              basic_summary: dict[str, Any] | None = None, include_dataset: bool = False,
                              filename: str = "appendix_stats.json") -> Path:
    """Write the split summary (`stats.split_summary`, unless given) and the appendix statistics
    (`stats.appendix_statistics`; `include_dataset` adds the expensive whole-database distributions) to
    `results_dir/filename` as one JSON file, for the appendix-report builder. Distributions are pre-binned. A failed
    write (also of `make_results_dir`, which a script calls before its work) is `errors.unwritable`."""
    from llms_for_md import stats

    results_dir = make_results_dir(results_dir)
    if basic_summary is None:
        basic_summary = stats.split_summary(source, split)
    payload = {"dataset_tag": dataset_tag(source), "split_details": dataclasses.asdict(split.config),
               "basic_summary": basic_summary,
               "appendix_statistics": stats.appendix_statistics(source, split, include_dataset=include_dataset)}
    out_path = results_dir / filename
    text = json.dumps(payload, indent=2, sort_keys=True, default=str)
    try:
        fileio.write_atomic(out_path, lambda temporary: temporary.write_text(text, encoding="utf-8"))
    except OSError as error:
        raise unwritable(error, f"cannot write {out_path}", "choose another --results-dir") from None
    logger.info("Wrote appendix statistics to %s", out_path.as_posix())
    return out_path


def make_results_dir(results_dir: Path) -> Path:
    """`results_dir`, created if missing; `errors.unwritable` if it cannot be, or is not a folder this user can write
    (a file there is an InputError), so that a script refuses it before its work."""
    results_dir = Path(results_dir)
    try:
        results_dir.mkdir(parents=True, exist_ok=True)
        if not os.access(results_dir, os.W_OK | os.X_OK):
            raise PermissionError(errno.EACCES, "not a folder this user can write", str(results_dir))
    except OSError as error:
        raise unwritable(error, f"cannot write to --results-dir {results_dir}", "choose another one") from None
    return results_dir
