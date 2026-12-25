#!/usr/bin/env python3
"""Evaluate one paper model on one split of a dataset directory (`scripts/build_dataset.py`).

Writes `<prefix>_eval_stats.json`, `<prefix>_predictions.csv` and `<prefix>_eval.log` under --results-dir
(`llms_for_md.pipeline.eval_artifacts`). Models: random_baseline, review_count_baseline,
collaborative_filtering_baseline, supervised_tabular_baseline, or an API LLM (`azure/gpt-5`, `bifrost/<model>`),
whose answers are stored under --run-dir (a rerun resumes).

    python scripts/run_eval.py --dataset-dir data/datasets/goodreads_fantasy_paranormal \\
        --dataset goodreads_fantasy_paranormal --split test --model collaborative_filtering_baseline \\
        --param factors=100 --param alpha=40.0 --n-train-interactions 100000 --results-dir results/cf

Split `train` holds the paper's validation users. `--param KEY=VALUE` sets a model parameter (values are Python
literals: `--param hidden_layer_sizes=[64,32]`); `--seed` is the job seed: the subsample of `--n-eval-users` and the
default seed of the seeded models.

Exit codes: 2 an input error, also a --results-dir that cannot be written; 3 stopped (a full disk or quota, an LLM
run cut short: a rerun resumes); 74 another operating-system error, such as an I/O error.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from textprefbench import fileio
from textprefbench.errors import Incomplete, InputError, RunStopped, TextPrefBenchError, unwritable

from llms_for_md import experiments, protocol
from llms_for_md.pipeline.commons import KeyValueAction, load_dotenv
from llms_for_md.utils import setup_log_file

SEEDED = ("random_baseline", "collaborative_filtering_baseline", "supervised_tabular_baseline")  # models with a seed
CAPPED = ("review_count_baseline", "collaborative_filtering_baseline")  # models that take train_users


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, required=True, help="dataset directory of build_dataset.py")
    parser.add_argument("--dataset", required=True, help="dataset name, e.g. goodreads_fantasy_paranormal")
    parser.add_argument("--split", required=True, choices=("train", "test"),
                        help="train: the paper's validation users; test: its test users")
    parser.add_argument("--model", required=True, help=f"one of {', '.join(experiments.MODELS)}, or provider/model")
    parser.add_argument("--param", action=KeyValueAction, default=None, metavar="KEY=VALUE",
                        help="a model parameter (repeatable)")
    parser.add_argument("--results-dir", type=Path, required=True, help="folder of the result files")
    parser.add_argument("--seed", type=int, default=experiments.PAPER_SEED,
                        help=f"job seed (default {experiments.PAPER_SEED})")
    parser.add_argument("--n-eval-users", type=int, default=None,
                        help="evaluate the paper's subsample of this many users (default: all)")
    cap = parser.add_mutually_exclusive_group()
    cap.add_argument("--n-train-interactions", type=int, default=None,
                     help="train on the pool users of this interaction cap (a train-cap table of build_dataset.py)")
    cap.add_argument("--n-train-users", type=int, default=None,
                     help="train on a sample of this many pool users (a train-cap table of build_dataset.py)")
    parser.add_argument("--run-dir", type=Path, default=None,
                        help="answers of an API LLM (default: <results-dir>/llm_run); reuse it to resume")
    parser.add_argument("--steal-lock", action="store_true",
                        help="take over the --run-dir lock of a job that is gone (killed, or restarted on another "
                             "node)")
    parser.add_argument("--log-level", default="WARNING", choices=("DEBUG", "INFO", "WARNING", "ERROR"),
                        help="console log level (the log file records INFO and above)")
    return parser


def model_params(args: argparse.Namespace, bench) -> tuple[dict, dict]:
    """(model parameters, data_details of the train cap) from the command line."""
    params = dict(args.param or {})
    if (args.model in SEEDED or experiments.is_llm(args.model)) and "seed" not in params:
        params["seed"] = args.seed
    caps = {kind: getattr(args, kind) for kind in protocol.CAP_ARGUMENTS if getattr(args, kind) is not None}
    if not caps:
        return params, {}
    if args.model not in CAPPED:
        raise InputError(f"{args.model} takes no train cap: use it with {' or '.join(CAPPED)}")
    if "train_users" in params:
        raise InputError("pass the train cap as --n-train-interactions or --n-train-users, not as --param")
    (kind, value), = caps.items()
    users = bench.table(args.dataset, "train_caps", protocol.cap_table(kind, value), columns=["user_id"]).user_id
    params["train_users"] = users.astype(str).tolist()
    return params, {kind: value}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from textprefbench.cli import sigterm_exits
    from textprefbench.data import Benchmark

    from llms_for_md.pipeline import eval_artifacts

    prefix = eval_artifacts.results_file_prefix(args.model, args.split)
    handlers = logging.getLogger().handlers[:]
    try:
        fileio.check_private(args.results_dir, "--results-dir", "write it elsewhere")  # before the log file
        try:
            fileio.make_private_dirs(args.results_dir)  # the predictions name users
            setup_log_file(logger_name=None, file_path=args.results_dir / f"{prefix}_eval.log",
                           console_level=getattr(logging, args.log_level), file_level=logging.INFO)
        except OSError as error:
            raise unwritable(error, f"cannot write --results-dir {args.results_dir}", "write it elsewhere") from None
        with sigterm_exits():  # SIGTERM exits through `finally` blocks, which remove the run folder's lock
            load_dotenv()
            bench = Benchmark(args.dataset_dir)
            params, cap = model_params(args, bench)
            run_dir = args.run_dir or args.results_dir / "llm_run"
            stats = eval_artifacts.evaluate(
                args.model, bench, args.dataset, args.split, params, results_dir=args.results_dir,
                out=run_dir if experiments.is_llm(args.model) else None, data_details=cap, prefix=prefix,
                n_eval_users=args.n_eval_users, eval_seed=args.seed, steal_lock=args.steal_lock)
    except TextPrefBenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return 3 if isinstance(error, (Incomplete, RunStopped)) else 2  # 3: stopped, a rerun resumes
    except OSError as error:
        if not error.errno:
            raise
        print(f"error: system error: {error}; fix its cause and rerun the command", file=sys.stderr)
        return 74  # as the textprefbench command: an operating-system error such as EIO
    finally:
        for handler in logging.getLogger().handlers[len(handlers):]:
            logging.getLogger().removeHandler(handler)
            handler.close()
    print(json.dumps(stats["eval_metrics"], indent=4))
    return 0


if __name__ == "__main__":
    sys.exit(main())
