#!/usr/bin/env python3
"""Expand a job file into jobs and submit them to HTCondor, or print their commands.

Usage
-----
    # Print the command of every job without submitting (works without HTCondor):
    python scripts/submit_htcondor_jobs.py \\
        --job-file scripts/jobs/amazon_Movies_TV_gpt-5/0-print-eval-data-split-stats.json \\
        --root-results-dir results/amazon_Movies_TV_gpt-5/step0 \\
        --dry-run

    # Submit to HTCondor:
    python scripts/submit_htcondor_jobs.py --job-file <json> --root-results-dir <dir>

    # Staggered starts (pause 2.4 s between submissions, <= 25 per minute):
    python scripts/submit_htcondor_jobs.py --job-file <json> --root-results-dir <dir> \\
        --submit-interval-seconds 2.4

A dry run prints one shell command per job. The commands can be run by hand or handed to any other scheduler;
HTCondor is only one way to run them.

Job file format
---------------
Each JSON file defines a single experiment (dict) or a grid of experiments
(list of dicts). Every key becomes a ``--key-name value`` CLI argument passed
to the target script. Special keys:

    script_path     Path to the Python script to execute (required in the JSON
                    or via ``--script-path``).
    job_*           Resource requests (``job_cpus``, ``job_memory_gb``,
                    ``job_disk_gb``, ``job_bid``, ``job_gpus``,
                    ``job_gpu_memory_gb``). These are consumed by the submitter
                    and NOT forwarded to the script.
    __NAME__        Keys wrapped in double underscores are comments.
    use_tmp_dir     Boolean; rendered as a flag (``--use-tmp-dir``).
    param           Dict of KEY=VALUE pairs; each entry is rendered as
                    ``--param KEY=VALUE`` (a list of dicts is a grid axis).

Values that are lists generate a parameter grid (all combinations).

Paths are written with site variables, ``${LLMS_FOR_MD_REPO_ROOT}``, ``${LLMS_FOR_MD_DATA_DIR}`` and
``${LLMS_FOR_MD_DB_DIR}`` (see ``llms_for_md/pipeline/site_config.py`` and ``site.example.env``). A job file that uses a
variable that is not set is refused.

Example JSON (single job)::

    {
        "script_path": "${LLMS_FOR_MD_REPO_ROOT}/scripts/run_eval.py",
        "job_cpus": 8,
        "job_memory_gb": 256,
        "dataset_dir": "${LLMS_FOR_MD_DATA_DIR}/datasets/amazon_movies_tv",
        "dataset": "amazon_movies_tv",
        "split": "test",
        "model": "collaborative_filtering_baseline",
        "n_train_interactions": [null, 100000, 1000000],
        "param": {"factors": 100, "alpha": 40.0}
    }

Numbered job files
------------------
Job files under ``scripts/jobs/<dataset>/`` are numbered by execution order
(e.g., ``0-*.json`` runs before ``1-*.json``). Later steps may depend on
artifacts produced by earlier ones.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from pprint import pprint

from dotenv import load_dotenv
from sklearn.model_selection import ParameterGrid
from textprefbench import fileio

from llms_for_md.pipeline import site_config
from llms_for_md.pipeline.htcondor_job import HtcondorJob

# Load site variables (LLMS_FOR_MD_*) from a .env file at the repository root, if there is one. Jobs get only the
# variables of LLMS_FOR_MD_CONDOR_ENVIRONMENT and of their job file, never the submitter's environment.
load_dotenv(Path(__file__).parent.parent / ".env")

DEFAULT_JOB_CPUS = 16
DEFAULT_JOB_MEMORY_GB = 256
DEFAULT_JOB_DISK_GB = 400  # Must fit whole DB! 200GB+
DEFAULT_JOB_BID = 500
DEFAULT_JOB_GPUS = 0
DEFAULT_JOB_GPU_MEMORY_GB = 70


def _substitute_placeholders(kwargs: dict, job_hash: str) -> None:
    """Substitute ``{kwarg_name}`` and ``{hash}`` placeholders in string kwargs.

    Mutates ``kwargs`` in place. After ParameterGrid expansion, a single
    string template (e.g. ``output_dir = ".../f{factors}_{hash}/"``) is
    rendered into a unique value per combination using the combo's other
    kwargs and the job's 8-char hash.

    Templates with unresolved placeholders or any other ``str.format`` failure
    (e.g. a malformed format spec raising ``ValueError``, or attribute access
    raising ``AttributeError``) are left unchanged so existing JSONs whose
    string values happen to contain ``{`` / ``}`` are not corrupted by an
    accidental substitution attempt.
    """
    template_vars = {**kwargs, "hash": job_hash[:8]}
    for k, v in list(kwargs.items()):
        if isinstance(v, str) and "{" in v and "}" in v:
            try:
                kwargs[k] = v.format(**template_vars)
            except Exception:  # noqa: BLE001 — never corrupt non-template strings
                pass


def _non_negative_seconds(value: str) -> float:
    """argparse type of ``--submit-interval-seconds``: a finite number >= 0."""
    seconds = float(value)
    if not (math.isfinite(seconds) and seconds >= 0):
        raise argparse.ArgumentTypeError(f"must be a finite number >= 0, got {value!r}")
    return seconds


def launch_all(combinations: list[dict], launch_job, *, interval_seconds: float = 0.0, dry_run: bool = False) -> None:
    """Call ``launch_job`` on every combination in order, pausing ``interval_seconds`` between two
    submissions (staggered job starts). A dry run never sleeps; ``0`` (default) never pauses."""
    if interval_seconds > 0:
        total_min = interval_seconds * max(len(combinations) - 1, 0) / 60
        if dry_run:
            print(f"Dry run: --submit-interval-seconds {interval_seconds:g} ignored (a real submission would "
                  f"pause {interval_seconds:g} s between jobs, ~{total_min:.1f} min in total).\n")
        else:
            print(f"Pausing {interval_seconds:g} s between submissions (~{total_min:.1f} min in total).\n")
    for idx, combination in enumerate(combinations):
        if idx > 0 and interval_seconds > 0 and not dry_run:
            time.sleep(interval_seconds)
        launch_job(combination)


def setup_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Expand a job file into jobs; submit them to HTCondor or, with --dry-run, print their commands.")

    parser.add_argument(
        "--script-path",
        type=Path,
        help="[path] Path to the script to run. Can also be specified in the job file.",
        required=False,
        default=None,
    )

    parser.add_argument(
        "--job-file",
        type=Path,
        help="[path] Path to the job file to run (a JSON file with the job parameter grid).",
        required=True,
    )

    parser.add_argument(
        "--root-results-dir",
        type=Path,
        help="[path] Directory under which results will be saved.",
        required=True,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the shell command of every job without submitting anything (no HTCondor needed).",
        default=False,
    )

    parser.add_argument(
        "--submit-interval-seconds",
        type=_non_negative_seconds,
        default=0.0,
        help=("[seconds] Pause between consecutive job submissions (default: 0, no pause). Each job is one "
              "cluster, so this staggers job starts (e.g. 2.4 = at most 25 per minute; an 800-job file then "
              "takes ~32 min). Dry runs never sleep."),
    )

    # Job resource parameters
    parser.add_argument(
        "--job-cpus",
        type=int,
        help=f"Number of CPUs per job (default: {DEFAULT_JOB_CPUS}).",
        default=DEFAULT_JOB_CPUS,
    )

    parser.add_argument(
        "--job-memory-gb",
        type=int,
        help=f"Memory per job in GB (default: {DEFAULT_JOB_MEMORY_GB}).",
        default=DEFAULT_JOB_MEMORY_GB,
    )

    parser.add_argument(
        "--job-gpus",
        type=int,
        help=f"Number of GPUs per job (default: {DEFAULT_JOB_GPUS}).",
        default=DEFAULT_JOB_GPUS,
    )

    parser.add_argument(
        "--job-gpu-memory-gb",
        type=int,
        help=f"GPU memory per job in GB (default: {DEFAULT_JOB_GPU_MEMORY_GB}).",
        default=DEFAULT_JOB_GPU_MEMORY_GB,
    )

    return parser


def _as_lists(settings: dict) -> dict:
    """The job settings with every value wrapped in a list (the ParameterGrid input)."""
    return {k: (v if isinstance(v, list) else [v]) for k, v in settings.items()}


def extract_cluster_settings(job_settings: dict) -> tuple[dict, dict]:
    """Separate cluster-prefixed settings from task kwargs.

    Parameters
    ----------
    job_settings : dict
        Dictionary describing a single job combination.

    Returns
    -------
    tuple[dict, dict]
        Cluster settings (prefixed with ``job_``) and task kwargs.
    """
    cluster_settings = {k: v for k, v in job_settings.items() if k.startswith("job_")}
    # Keys wrapped in double underscores (e.g. "__WARNING__") are human-readable comments (not forwarded).
    comment_keys = {k for k in job_settings if k.startswith("__") and k.endswith("__")}
    job_kwargs = {k: v for k, v in job_settings.items() if k not in cluster_settings and k not in comment_keys}
    return cluster_settings, job_kwargs


def _resolve_script_path(args: argparse.Namespace, job_settings: dict | list) -> Path:
    """Resolve script_path from CLI arguments and/or job config file.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments.
    job_settings : dict | list
        Job settings loaded from the JSON config file.

    Returns
    -------
    Path
        Resolved script path.

    Raises
    ------
    ValueError
        If script_path is not provided in either CLI or config file, or if
        both are provided but resolve to different paths.
    FileNotFoundError
        If the resolved script path does not exist.
    """
    # Extract script_path from config (handle both dict and list formats)
    config_script_path = None
    if isinstance(job_settings, dict):
        config_script_path = job_settings.pop("script_path", None)
    elif isinstance(job_settings, list) and len(job_settings) > 0:
        # For list format, script_path should be consistent across all entries
        config_script_path = job_settings[0].pop("script_path", None)
        for entry in job_settings[1:]:
            entry.pop("script_path", None)

    cli_script_path = args.script_path

    # Determine which script_path to use
    if cli_script_path is None and config_script_path is None:
        raise ValueError(
            "script_path must be provided either via --script-path CLI argument "
            "or in the job config file."
        )

    if cli_script_path is not None and config_script_path is not None:
        # Both provided - verify they resolve to the same path
        cli_resolved = Path(cli_script_path).resolve()
        config_resolved = Path(config_script_path).resolve()
        if cli_resolved != config_resolved:
            raise ValueError(
                f"script_path mismatch: CLI argument resolves to '{cli_resolved}' "
                f"but config file specifies '{config_resolved}'. "
                "Please ensure both point to the same file or provide only one."
            )
        script_path = cli_resolved
    elif cli_script_path is not None:
        script_path = Path(cli_script_path).resolve()
    else:
        script_path = Path(config_script_path).resolve()

    # Validate the script exists
    if not script_path.exists() or not script_path.is_file():
        raise FileNotFoundError(f"Script not found at '{script_path}'.")

    return script_path


def main():
    """CLI entry point for HTCondor job submission."""

    # Parse command-line arguments
    parser = setup_arg_parser()
    args = parser.parse_args()

    # These may be overridden by the job file
    default_job_resources = {
        "job_cpus": args.job_cpus,
        "job_memory_gb": args.job_memory_gb,
        "job_gpus": args.job_gpus,
        "job_gpu_memory_gb": args.job_gpu_memory_gb,
        "job_disk_gb": DEFAULT_JOB_DISK_GB,
        "job_bid": DEFAULT_JOB_BID,
    }

    # Set-up results directory; created readable by the owner alone: predictions name users
    fileio.make_private_dirs(Path(args.root_results_dir))

    # Load the job file; site variables (${LLMS_FOR_MD_*}) are expanded, an unset one is an error
    job_settings = site_config.load_job_file(args.job_file)

    # Resolve script_path from config and/or CLI
    script_path = _resolve_script_path(args, job_settings)

    if isinstance(job_settings, dict):
        job_settings = _as_lists(job_settings)
    elif isinstance(job_settings, list):
        assert isinstance(job_settings[0], dict)
        job_settings = [_as_lists(job_dict) for job_dict in job_settings]
    else:
        raise ValueError(f"Invalid job settings: {job_settings}")

    all_combinations = list(ParameterGrid(job_settings))
    print(f"{'Expanding' if args.dry_run else 'Launching'} {len(all_combinations)} job(s)...\n")

    def launch_job(combination: dict):
        # Extract cluster settings from the job file
        cluster_settings, job_kwargs = extract_cluster_settings(combination)

        for key, value in default_job_resources.items():
            cluster_settings.setdefault(key, value)

        # Create job config object
        job = HtcondorJob(
            script_path=script_path.as_posix(),
            kwargs=job_kwargs,
            **cluster_settings,
        )

        # Compute the job hash up-front; use it both for the log-dir suffix and
        # as a synthetic {hash} placeholder for any string-template kwargs (e.g.
        # output_dir). This lets a single JSON dict with grid-valued axes produce
        # unique paths per combination after ParameterGrid expansion, instead of
        # listing every output_dir explicitly.
        job_hash = job.hash()
        _substitute_placeholders(job.kwargs, job_hash)

        # Create results directory for this job
        timestamp = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
        job_results_dir = args.root_results_dir / f"{timestamp}_{job_hash}"
        if not args.dry_run:
            fileio.make_private_dirs(job_results_dir)

        # Add results_dir to kwargs
        job.kwargs["results_dir"] = job_results_dir.as_posix()

        if args.dry_run:
            print("Dry run (nothing submitted); shell command of this job:")
            print(job.get_shell_command(python=sys.executable), end="\n\n")
        else:
            sub_obj = job.launch(results_dir=job_results_dir)
            cluster_id = sub_obj.cluster()
            print(f"Launched job with cluster-id={cluster_id}")
        pprint(job.to_dict(), indent=4)
        print()

    # Launch all jobs (staggered when --submit-interval-seconds > 0; never in a dry run)
    launch_all(all_combinations, launch_job, interval_seconds=args.submit_interval_seconds, dry_run=args.dry_run)

    print(f"{'Printed' if args.dry_run else 'Launched'} {len(all_combinations)} job(s).")


if __name__ == "__main__":
    main()
