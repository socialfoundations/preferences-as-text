#!/usr/bin/env python3
"""Write the users' text profiles of one split of a dataset directory with an API LLM (the paper's step 1).

    python scripts/generate_profiles.py --dataset-dir data/datasets/goodreads_fantasy_paranormal \\
        --dataset goodreads_fantasy_paranormal --split test --model azure/gpt-5 \\
        --run-dir data/profile_runs/goodreads_fantasy_paranormal/gpt_5 --temperature 1.0

Each user of the split's profiler inputs (the users the paper profiled) is asked for a profile with the profiler
prompt of the source (`textprefbench.text.prompts.profiler_chat`) through the package's API backend and the
gateway routing of `llms_for_md.llm_providers`. Replies are stored under --run-dir (a rerun resumes); a reply
counts when it ends with a bracketed tag list (`textprefbench.text.parse.profile_tags`). The profiles (user_id,
profile_text, tags, writer_model) are then written into the dataset directory as the split's profiles table.
Users without a profile after all attempts get none; the paper drew candidates only for profiled users, so the
script then names the rebuild (scripts/build_dataset.py --profiles-from).

A prompt over the package's limit (`max_prompt_tokens`, 100,000 tokens estimated as UTF-8 bytes / 4.4) has its
profiler input shortened in its longest reviews and item details (`textprefbench.text.fit`); `--set
max_prompt_tokens=0` sends whole inputs. The paper's client did not shorten them this way, but cut the end of a prompt
over the model's input limit.

A split's profiles table is written once: when the directory already holds it, the script stops before its first
request (a finished run folder whose table it is sends nothing and succeeds). A test run (--max-users) writes no
table; its replies stay in its run folder, and the full run uses another one.

This sends one request per user and attempt to a paid endpoint: --max-requests caps them.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
from textprefbench import datasets, fileio
from textprefbench.errors import InputError, TextPrefBenchError, counted

from llms_for_md import experiments
from llms_for_md.pipeline.commons import failed, load_dotenv

# Requests per user: the paper's profile step asked again after a reply without a tag line up to three times
# (`complete_prompt_responses(..., max_retries_invalid_answers=3)` at the tag), 4 requests in all. Scoring runs
# use experiments.DEFAULT_ATTEMPTS (2: the paper's default of one retry).
PROFILE_ATTEMPTS = 4
# The options of the client limits, as the backend's messages name them.
FLAGS = {"max_rpm": "--max-api-rpm", "max_tpm": "--max-api-tpm", "workers": "--workers", "timeout_s": "--timeout-s",
         "max_requests": "--max-requests"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, required=True, help="dataset directory of build_dataset.py")
    parser.add_argument("--dataset", required=True, help="dataset name, e.g. goodreads_fantasy_paranormal")
    parser.add_argument("--split", required=True, choices=("train", "test"),
                        help="train: the paper's validation users; test: its test users")
    parser.add_argument("--model", required=True, help="openai/<model>, azure/<deployment> or bifrost/<model>")
    parser.add_argument("--run-dir", type=Path, required=True, help="folder of the replies; reuse it to resume")
    parser.add_argument("--max-users", type=int, default=None,
                        help="profile only the first N users and write no table (a test run; the full run then "
                             "needs another --run-dir)")
    parser.add_argument("--attempts", type=int, default=PROFILE_ATTEMPTS,
                        help=f"requests per user until a reply with tags (default {PROFILE_ATTEMPTS}, the paper's)")
    parser.add_argument("--seed", type=int, default=experiments.PAPER_SEED,
                        help=f"request seed (default {experiments.PAPER_SEED}, the paper's; -1: none)")
    parser.add_argument("--temperature", type=float, default=None, help="request temperature (default: the model's)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="a settings override, e.g. request.max_completion_tokens=8000 (repeatable)")
    parser.add_argument("--max-api-rpm", type=int, default=experiments.LLM_DEFAULTS["max_api_rpm"])
    parser.add_argument("--max-api-tpm", type=int, default=experiments.LLM_DEFAULTS["max_api_tpm"])
    parser.add_argument("--workers", type=int, default=experiments.LLM_DEFAULTS["workers"])
    parser.add_argument("--timeout-s", type=float, default=experiments.LLM_DEFAULTS["timeout_s"])
    parser.add_argument("--max-requests", type=int, default=None, help="stop after this many requests")
    parser.add_argument("--steal-lock", action="store_true",
                        help="take over the --run-dir lock of a job that is gone (killed, or restarted on another "
                             "node)")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="job folder of scripts/submit_htcondor_jobs.py (its scheduler logs hold the output)")
    return parser


def settings_overrides(args: argparse.Namespace) -> list[str]:
    """The `--set` overrides of the run with the request seed (-1: none) and temperature."""
    seed = args.seed if args.seed is not None and args.seed >= 0 else None
    return experiments.request_overrides(args.set, seed=seed, temperature=args.temperature)


def has_profiles(bench, dataset: str, split: str) -> bool:
    """Whether the dataset directory holds the split's profiles table."""
    return datasets.table_path(dataset, "profiles", split) in bench.manifest["files"]


def run_profiles(bench, args: argparse.Namespace) -> tuple[pd.DataFrame, int]:
    """Ask for the profiles (resuming the run under --run-dir); returns the profiles table, users in file order, and
    the number of users whose profiler inputs were shortened. The users are those of the split's profiler inputs, in
    file order (`users="profiler_inputs"` of the package's profile task, as a dataset directory has no sampling
    order)."""
    from textprefbench.llm import profiles, results, runner, store
    from textprefbench.llm import settings as llm_settings
    from textprefbench.llm.backends import estimate_tokens

    if args.attempts < 1:
        raise InputError(f"--attempts must be a positive integer, not {args.attempts}")
    if args.max_users is not None and args.max_users < 1:
        raise InputError(f"--max-users must be a positive integer, not {args.max_users}")
    settings = llm_settings.load(args.model, "api", overrides=settings_overrides(args), task=llm_settings.PROFILE)
    task = profiles.profile_task(bench, args.dataset, args.split, max_users=args.max_users, shard=(0, 1),
                                 users="profiler_inputs", max_prompt_tokens=settings.max_prompt_tokens,
                                 count=estimate_tokens)
    description = runner.description(bench, args.dataset, args.split, model=args.model, backend="api",
                                     settings=settings, max_users=args.max_users, shard=(0, 1),
                                     attempts=args.attempts, task="profile", users="profiler_inputs")
    folder = store.RunFolder(args.run_dir, description, experiments.api_plan(args.model, settings), task.keys(), task,
                             bench=bench)

    def backend_factory():
        if args.max_users is None and has_profiles(bench, args.dataset, args.split):
            raise InputError(f"{args.dataset_dir} already holds the profiles of {args.dataset} ({args.split}) and "
                             "a table is written once, so nothing was sent: build a new directory with "
                             "scripts/build_dataset.py to profile again")
        return experiments.api_backend(args.model, settings, max_rpm=args.max_api_rpm, max_tpm=args.max_api_tpm,
                                       workers=args.workers, timeout_s=args.timeout_s, max_requests=args.max_requests,
                                       flags=FLAGS)

    runner.run([(task, folder)], backend_factory, settings, steal_lock=args.steal_lock)
    runs = results.load_parts(folder.folder.parent, bench=bench)
    users = [user for (user,) in task.keys()]
    table = profiles.profile_frame(runs, users, folder.folder, command="this command")
    return table, sum(task.fitted(user) is not None for user in users)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(message)s")
    from textprefbench.cli import sigterm_exits
    from textprefbench.data import Benchmark

    try:
        with sigterm_exits():  # SIGTERM exits through `finally` blocks, which remove the run folder's lock
            load_dotenv()
            bench = Benchmark(args.dataset_dir)
            if args.max_users is None:  # the directory and the files of the table, before any request
                datasets.check_destination(args.dataset_dir, args.dataset, [("profiles", args.split)],
                                           flag="--dataset-dir")
            else:  # a test run writes no table
                fileio.check_private(args.dataset_dir, "--dataset-dir", "write it elsewhere")
            table, n_fitted = run_profiles(bench, args)
            n_inputs = len(bench.profiler_inputs(args.dataset, args.split))
            n_inputs = n_inputs if args.max_users is None else min(n_inputs, args.max_users)
            shortened = f"; {counted(n_fitted, 'user')} with shortened profiler inputs" if n_fitted else ""
            if args.max_users is not None:
                print(f"Test run: {len(table)} of {counted(n_inputs, 'user')} of {args.dataset} ({args.split}) got a "
                      f"profile{shortened}; the replies are in {args.run_dir}, and no table was written")
                return 0
            datasets.write_dataset(args.dataset_dir, args.dataset, {("profiles", args.split): table})
            print(f"Wrote {counted(len(table), 'profile')} of {args.dataset} ({args.split}); "
                  f"{counted(n_inputs - len(table), 'user')} without one{shortened}")
            drawn = set(bench.table(args.dataset, "candidates", args.split, columns=["user_id"]).user_id.astype(str))
            if missing := len(drawn - set(table.user_id)):
                print(f"{counted(missing, 'user')} with candidates {'has' if missing == 1 else 'have'} no profile: "
                      "the paper drew candidates only for profiled users; build a new directory with "
                      f"scripts/build_dataset.py ... --profiles-from {args.dataset_dir}")
    except (TextPrefBenchError, OSError) as error:
        return failed(error)
    return 0


if __name__ == "__main__":
    sys.exit(main())
