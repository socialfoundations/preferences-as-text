"""Job object behind ``scripts/submit_htcondor_jobs.py``.

A job is a script plus keyword arguments. It renders its command line (used by ``--dry-run``, with any scheduler
or none) and can submit itself to HTCondor. The ``htcondor`` Python bindings are needed only for a real
submission. Site-specific scheduler settings come from :mod:`llms_for_md.pipeline.site_config`.
"""
from __future__ import annotations

import json
import logging
import shlex
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import htcondor

from textprefbench import fileio

from llms_for_md.pipeline import site_config
from llms_for_md.pipeline.commons import hash_dict

# Default resources of a job (scripts/submit_htcondor_jobs.py; a job file's job_* keys override them)
DEFAULT_JOB_CPUS = 16
DEFAULT_JOB_MEMORY_GB = 256
DEFAULT_JOB_DISK_GB = 400        # must fit a whole database copy
DEFAULT_JOB_BID = 500            # rendered as ``jobprio = bid - 1000``
DEFAULT_JOB_GPUS = 0
DEFAULT_JOB_GPU_MEMORY_GB = 70


def excluded_nodes() -> tuple[str, ...]:
    """Node names every job avoids: ``$LLMS_FOR_MD_CONDOR_EXCLUDED_NODES`` (comma-separated; default none)."""
    return site_config.get_list("CONDOR_EXCLUDED_NODES")


@dataclass
class HtcondorJob:
    """A generic job to run on the cluster."""
    script_path: str
    kwargs: dict = field(default_factory=dict)
    env_vars: str = ""

    job_cpus: int = DEFAULT_JOB_CPUS
    job_memory_gb: int = DEFAULT_JOB_MEMORY_GB
    job_disk_gb: int = DEFAULT_JOB_DISK_GB
    job_bid: int = DEFAULT_JOB_BID

    job_gpus: int = DEFAULT_JOB_GPUS
    job_gpu_memory_gb: int = DEFAULT_JOB_GPU_MEMORY_GB
    job_gpu_cuda_capability: str = "9.0"

    def __post_init__(self):
        # Prepend the site's environment string (``$LLMS_FOR_MD_CONDOR_ENVIRONMENT``). HTCondor uses
        # last-write-wins for duplicate keys, so a job's own ``env_vars`` override the site defaults.
        site_env = site_config.get("CONDOR_ENVIRONMENT", "")
        self.env_vars = " ".join(part for part in (site_env, self.env_vars) if part)

    def hash(self) -> str:
        """A hexadecimal hash of the script and its arguments (results_dir and hash left out)."""
        kwargs_for_hash = dict(executable_path=self.script_path, **self.kwargs)
        kwargs_for_hash.pop("results_dir", None)
        kwargs_for_hash.pop("hash", None)

        return hash_dict(kwargs_for_hash)

    def to_dict(self) -> dict:
        return asdict(self)

    def get_cmd_line_args(self) -> str:
        """`get_argv` in HTCondor's new-style arguments syntax: double-quoted, a token with a space or "&"
        single-quoted."""
        return '"' + " ".join(f"'{token}'" if " " in token or "&" in token else token
                              for token in self.get_argv()) + '"'

    def get_argv(self) -> list[str]:
        """The command as an argument vector: script path, then ``--key value`` tokens (no interpreter)."""
        argv = [Path(self.script_path).as_posix()]
        for key, value in self.kwargs.items():
            flag = f"--{key.replace('_', '-')}"
            if value is None or value is False:
                continue
            if value is True:
                argv.append(flag)
            elif isinstance(value, list):
                for item in value:
                    argv += [flag, str(item)]
            elif isinstance(value, dict):
                for sub_key, item in value.items():
                    argv += [flag, f"{sub_key}={item}"]
            else:
                argv += [flag, str(value)]
        return argv

    def get_shell_command(self, python: str = "python") -> str:
        """The command as one shell line (POSIX quoting), to run the job by hand or with another scheduler."""
        return shlex.join([python, *self.get_argv()])

    def get_requirements(self) -> str:
        """The HTCondor ``requirements`` expression: GPU gates, then one exclusion per excluded node."""
        requirements = ""
        if self.job_gpus > 0 and self.job_gpu_memory_gb:
            requirements = f"(TARGET.CUDAGlobalMemoryMb > {self.job_gpu_memory_gb * 1_000})"
        if self.job_gpus > 0 and self.job_gpu_cuda_capability is not None:
            requirements += f" && (TARGET.CUDACapability >= {self.job_gpu_cuda_capability})"

        for node in excluded_nodes():
            if requirements.strip() != "":
                requirements += " && "
            requirements += f"(TARGET.UtsnameNodename != \"{node}\")"
        return requirements

    def launch(self, results_dir: str | Path) -> htcondor.SubmitResult:
        """Launch the job on the HTCondor cluster."""
        # Importing the bindings may initialize networking even on a dry run.
        try:
            import htcondor
        except ModuleNotFoundError as exc:
            if exc.name != "htcondor":
                raise
            raise ModuleNotFoundError(
                "Submitting needs the `htcondor` Python bindings. Use --dry-run to print the commands and run "
                "them by hand or with another scheduler."
            ) from exc
        logs_root = site_config.logs_dir()
        logs_dir = Path(results_dir) if logs_root is None else logs_root / Path(results_dir).name
        fileio.make_private_dirs(logs_dir)  # job output may quote what the job read
        cluster_job_log_name = (logs_dir / "log.$(Cluster).$(Process)").as_posix()

        cmd_line_args = self.get_cmd_line_args()
        print(f"cmd_line_args: {cmd_line_args}")
        job_description_parameters = {
            "executable": f"{sys.executable}",  # correct env for the python executable
            "arguments": cmd_line_args,
            "output": f"{cluster_job_log_name}.out",
            "error": f"{cluster_job_log_name}.err",
            "log": f"{cluster_job_log_name}.log",
            "request_cpus": f"{self.job_cpus}",
            "request_memory": f"{self.job_memory_gb}GB",
            "request_disk": f"{self.job_disk_gb}GB",
            "jobprio": f"{self.job_bid - 1000}",
            "request_gpus": f"{self.job_gpus}",
            "requirements": self.get_requirements(),  # GPU gates and node exclusions
            # Environment variables: only those of the site and the job (no variable of the submitter's shell)
            "environment": self.env_vars or "",
        }
        # Optional site settings
        notify_user = site_config.get("CONDOR_NOTIFY_USER")
        if notify_user:
            job_description_parameters.update({"notify_user": notify_user, "notification": "error"})
        concurrency_limits = site_config.get("CONDOR_CONCURRENCY_LIMITS")
        if concurrency_limits:
            job_description_parameters["concurrency_limits"] = concurrency_limits

        submit_result = htcondor.Schedd().submit(htcondor.Submit(job_description_parameters))
        cluster_id = submit_result.cluster()
        job_description_path = Path(results_dir) / f"job_description.{cluster_id}.json"
        with open(job_description_path, "w") as f:
            json.dump(job_description_parameters, f, indent=4, sort_keys=True)

        logging.info(f"Launched {submit_result.num_procs()} process(es) with cluster-ID={cluster_id}")
        return submit_result
