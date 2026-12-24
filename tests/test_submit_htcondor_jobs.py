"""Tests for scripts/submit_htcondor_jobs.py.

Covers the {kwarg}/{hash} placeholder substitution that powers
ParameterGrid sweeps with templated output paths. Without these guards a
typo in a placeholder name silently produces literal `{hidden_size}` paths
on disk; the substitution helper itself swallows KeyError, so the test
suite is the only place this regression would be caught.

Also covers the staggered starts (``--submit-interval-seconds``), the submit
description with and without site settings (with a fake ``htcondor``), the
shell commands of a dry run, and the site variables of job files.
"""
from __future__ import annotations

import itertools
import json
import os
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def test_substitute_placeholders_basic():
    import submit_htcondor_jobs as mod

    kwargs = {
        "hidden_size": 16,
        "learning_rate": 2e-5,
        "output_dir": "/path/r{hidden_size}_lr{learning_rate}_{hash}/",
    }
    mod._substitute_placeholders(kwargs, job_hash="abcd1234ef567890")
    assert kwargs["output_dir"] == "/path/r16_lr2e-05_abcd1234/"
    # Non-templated kwargs are untouched.
    assert kwargs["hidden_size"] == 16
    assert kwargs["learning_rate"] == 2e-5


def test_substitute_placeholders_truncates_hash_to_8_chars():
    import submit_htcondor_jobs as mod

    kwargs = {"output_dir": "/x/{hash}/"}
    mod._substitute_placeholders(kwargs, job_hash="0123456789abcdef" * 4)
    assert kwargs["output_dir"] == "/x/01234567/"


def test_substitute_placeholders_leaves_no_template_strings_unchanged():
    import submit_htcondor_jobs as mod

    kwargs = {"plain": "/no/braces/here", "x": 42}
    mod._substitute_placeholders(kwargs, job_hash="deadbeef")
    assert kwargs == {"plain": "/no/braces/here", "x": 42}


def test_substitute_placeholders_unresolved_placeholder_left_alone():
    """A typo in a placeholder name produces a KeyError at format time,
    which the helper swallows. The original templated string survives
    unchanged so the missing substitution shows up at the filesystem level
    (`/path/{not_a_kwarg}/...`) rather than as a silently-wrong path."""
    import submit_htcondor_jobs as mod

    kwargs = {"hidden_size": 16, "output_dir": "/path/{not_a_kwarg}/"}
    mod._substitute_placeholders(kwargs, job_hash="deadbeef")
    assert kwargs["output_dir"] == "/path/{not_a_kwarg}/"


def test_substitute_placeholders_partial_failure_leaves_template_untouched():
    """If even one placeholder in the string is unresolvable, str.format
    raises before substituting any others. The whole string is preserved
    verbatim — we don't get a half-substituted string."""
    import submit_htcondor_jobs as mod

    kwargs = {
        "hidden_size": 16,
        "output_dir": "/path/r{hidden_size}_x{not_a_kwarg}/",
    }
    mod._substitute_placeholders(kwargs, job_hash="deadbeef")
    assert kwargs["output_dir"] == "/path/r{hidden_size}_x{not_a_kwarg}/"


def test_substitute_placeholders_empty_braces_treated_as_positional_index():
    """`{}` in str.format consumes positional args; format() with only
    kwargs raises IndexError, which we swallow. Verifies the IndexError
    branch of the except clause."""
    import submit_htcondor_jobs as mod

    kwargs = {"weird": "{} unresolved positional"}
    mod._substitute_placeholders(kwargs, job_hash="deadbeef")
    assert kwargs["weird"] == "{} unresolved positional"


def test_substitute_placeholders_non_string_values_skipped():
    """Numbers, lists, bools, None are skipped — only strings can carry
    templates. Guards against TypeError from .format on a non-string."""
    import submit_htcondor_jobs as mod

    kwargs = {
        "rank": 16,
        "epochs": 1.0,
        "modules": ["q", "k"],
        "thinking": False,
        "missing": None,
        "output_dir": "/x/r{rank}/",
    }
    mod._substitute_placeholders(kwargs, job_hash="deadbeef")
    assert kwargs["rank"] == 16
    assert kwargs["epochs"] == 1.0
    assert kwargs["modules"] == ["q", "k"]
    assert kwargs["thinking"] is False
    assert kwargs["missing"] is None
    assert kwargs["output_dir"] == "/x/r16/"


def test_substitute_placeholders_only_one_brace_skipped():
    """The `"{" in v and "}" in v` guard short-circuits before .format,
    avoiding spurious ValueError from unbalanced braces."""
    import submit_htcondor_jobs as mod

    kwargs = {"a": "open{ only", "b": "close} only", "c": "neither"}
    mod._substitute_placeholders(kwargs, job_hash="deadbeef")
    assert kwargs["a"] == "open{ only"
    assert kwargs["b"] == "close} only"
    assert kwargs["c"] == "neither"


def test_substitute_placeholders_self_reference_uses_pre_substitution_value():
    """template_vars is built before iteration starts, so a kwarg's template
    is resolved against the *original* sibling values — even if a sibling
    is later overwritten in the same call. This determinism matters for
    grid sweeps where multiple templated paths might depend on each other."""
    import submit_htcondor_jobs as mod

    kwargs = {
        "rank": 16,
        "a": "/a/r{rank}/",
        "b": "/b/r{rank}/",
    }
    mod._substitute_placeholders(kwargs, job_hash="deadbeef")
    assert kwargs["a"] == "/a/r16/"
    assert kwargs["b"] == "/b/r16/"


def test_substitute_placeholders_hash_alone():
    import submit_htcondor_jobs as mod

    kwargs = {"output_dir": "/runs/{hash}/"}
    mod._substitute_placeholders(kwargs, job_hash="abcdef0123456789")
    assert kwargs["output_dir"] == "/runs/abcdef01/"


def test_substitute_placeholders_idempotent_after_substitution():
    """Calling the helper a second time on already-substituted kwargs is
    a no-op (no remaining placeholders). Guards against any future caller
    that runs the substitution again."""
    import submit_htcondor_jobs as mod

    kwargs = {"rank": 16, "output_dir": "/x/r{rank}_{hash}/"}
    mod._substitute_placeholders(kwargs, job_hash="deadbeefcafe1234")
    expected = "/x/r16_deadbeef/"
    assert kwargs["output_dir"] == expected
    mod._substitute_placeholders(kwargs, job_hash="00000000ffff1111")
    assert kwargs["output_dir"] == expected


# ---------------------------------------------------------------------------
# Staggered starts (--submit-interval-seconds) and the submit description.
# htcondor is replaced by a fake module in every test below: nothing reaches a schedd.
# ---------------------------------------------------------------------------

SITE_SETTINGS = {
    "LLMS_FOR_MD_CONDOR_ENVIRONMENT": "PATH=/opt/env/bin:/usr/bin LD_LIBRARY_PATH=/opt/cuda/lib64",
    "LLMS_FOR_MD_CONDOR_NOTIFY_USER": "someone@example.org",
    "LLMS_FOR_MD_CONDOR_EXCLUDED_NODES": "node07, node12",
    "LLMS_FOR_MD_CONDOR_CONCURRENCY_LIMITS": "user.example:25",
}
EXCLUDED_NODES_REQUIREMENTS = '(TARGET.UtsnameNodename != "node07") && (TARGET.UtsnameNodename != "node12")'


@pytest.fixture
def fake_condor(monkeypatch):
    """Fake htcondor (records every submit) and time.sleep (records every pause), in one event list."""
    import submit_htcondor_jobs as mod

    events: list[tuple] = []
    cluster_ids = itertools.count(99000001)

    class _Schedd:
        def submit(self, description):
            cid = next(cluster_ids)
            events.append(("submit", cid, description))
            return SimpleNamespace(cluster=lambda: cid, num_procs=lambda: 1)

    monkeypatch.setitem(sys.modules, "htcondor", SimpleNamespace(Submit=dict, Schedd=_Schedd))
    monkeypatch.setattr(mod.time, "sleep", lambda s: events.append(("sleep", s)))
    for key in [k for k in os.environ if k.startswith("LLMS_FOR_MD_")]:
        monkeypatch.delenv(key)
    return events


def _job_file(tmp_path: Path, n_jobs: int = 3) -> tuple[Path, Path]:
    script = tmp_path / "noop.py"
    script.write_text("")
    job_file = tmp_path / "jobs.json"
    job_file.write_text(json.dumps({"script_path": str(script), "job_cpus": 2, "job_memory_gb": 8,
                                    "job_disk_gb": 20, "seed": list(range(1, n_jobs + 1))}))
    return job_file, script


def _run_submitter(monkeypatch, capsys, job_file: Path, root: Path, *extra: str) -> str:
    import submit_htcondor_jobs as mod

    monkeypatch.setattr(sys, "argv", ["submit_htcondor_jobs.py", "--job-file", str(job_file),
                                      "--root-results-dir", str(root), *extra])
    mod.main()
    return capsys.readouterr().out


def _expected_description(desc: dict, script: Path) -> dict:
    run_dir = Path(desc["output"]).parent
    log = f"{run_dir.as_posix()}/log.$(Cluster).$(Process)"
    seed = int(desc["arguments"].split("--seed ")[1].split()[0])
    return {
        "executable": sys.executable,
        "arguments": f'"{script.as_posix()} --seed {seed} --results-dir {run_dir.as_posix()}"',
        "output": f"{log}.out", "error": f"{log}.err", "log": f"{log}.log",
        "request_cpus": "2", "request_memory": "8GB", "request_disk": "20GB", "jobprio": "-500",
        "request_gpus": "0", "requirements": "", "environment": "",
    }


def test_default_submits_without_site_settings_and_without_sleeping(fake_condor, tmp_path, monkeypatch, capsys):
    job_file, script = _job_file(tmp_path)
    out = _run_submitter(monkeypatch, capsys, job_file, tmp_path / "results")
    assert [e[0] for e in fake_condor] == ["submit"] * 3          # no pause between submissions
    assert "Pausing" not in out and "Dry run" not in out
    for _, cid, desc in fake_condor:
        # the full submit description: no site-specific key when no site variable is set
        assert desc == _expected_description(desc, script)
        run_dir = Path(desc["output"]).parent
        sidecar = json.loads((run_dir / f"job_description.{cid}.json").read_text())
        assert sidecar == desc


def test_site_settings_enter_the_submit_description(fake_condor, tmp_path, monkeypatch, capsys):
    for key, value in SITE_SETTINGS.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("LLMS_FOR_MD_LOGS_DIR", str(tmp_path / "scheduler_logs"))
    job_file, script = _job_file(tmp_path, n_jobs=1)
    _run_submitter(monkeypatch, capsys, job_file, tmp_path / "results")
    (_, _, desc), = fake_condor
    run_dir = next((tmp_path / "results").iterdir())
    log = f"{(tmp_path / 'scheduler_logs' / run_dir.name).as_posix()}/log.$(Cluster).$(Process)"
    assert desc == {
        **_expected_description(desc, script),
        "arguments": f'"{script.as_posix()} --seed 1 --results-dir {run_dir.as_posix()}"',
        "output": f"{log}.out", "error": f"{log}.err", "log": f"{log}.log",
        "environment": SITE_SETTINGS["LLMS_FOR_MD_CONDOR_ENVIRONMENT"],
        "requirements": EXCLUDED_NODES_REQUIREMENTS,
        "notify_user": "someone@example.org", "notification": "error",
        "concurrency_limits": "user.example:25",
    }


def test_the_submitters_environment_stays_out_of_the_job(fake_condor, tmp_path, monkeypatch, capsys):
    """No variable of the submitter's shell (an API key, say) enters a job's environment, which other users of the
    pool can read in its ClassAd, nor the sidecar."""
    for key in ("WANDB_API_KEY", "WANDB_PROJECT", "OPENAI_API_KEY"):
        monkeypatch.setenv(key, "secret-value")
    job_file, _ = _job_file(tmp_path, n_jobs=1)
    _run_submitter(monkeypatch, capsys, job_file, tmp_path / "results")
    (_, cid, desc), = fake_condor
    sidecar = (Path(desc["output"]).parent / f"job_description.{cid}.json").read_text()
    assert desc["environment"] == "" and "secret-value" not in json.dumps(desc) + sidecar


def test_interval_pauses_between_submissions_only(fake_condor, tmp_path, monkeypatch, capsys):
    job_file, _ = _job_file(tmp_path)
    out = _run_submitter(monkeypatch, capsys, job_file, tmp_path / "results", "--submit-interval-seconds", "2.4")
    assert [e[0] if e[0] == "submit" else e for e in fake_condor] == [
        "submit", ("sleep", 2.4), "submit", ("sleep", 2.4), "submit"]
    assert "Pausing 2.4 s between submissions (~0.1 min in total)" in out
    assert out.count("cluster-id=9900000") == 3


def test_interval_changes_no_job_hash_or_description(fake_condor, tmp_path, monkeypatch, capsys):
    """The interval is a submitter option: job hashes (run-dir names) and descriptions do not depend on it."""
    job_file, _ = _job_file(tmp_path)
    _run_submitter(monkeypatch, capsys, job_file, tmp_path / "a")
    _run_submitter(monkeypatch, capsys, job_file, tmp_path / "b", "--submit-interval-seconds", "0.5")
    descs = [d for kind, _, d in (e for e in fake_condor if e[0] == "submit")]
    assert len(descs) == 6

    def normalized(desc: dict) -> tuple[str, str]:
        run_dir = Path(desc["output"]).parent           # <root>/<timestamp>_<job hash>
        text = json.dumps(desc, sort_keys=True).replace(run_dir.as_posix(), "<RUN_DIR>")
        return run_dir.name.split("_", 1)[1], text

    assert [normalized(d) for d in descs[:3]] == [normalized(d) for d in descs[3:]]


def test_dry_run_never_sleeps_or_submits(fake_condor, tmp_path, monkeypatch, capsys):
    job_file, _ = _job_file(tmp_path, n_jobs=4)
    out = _run_submitter(monkeypatch, capsys, job_file, tmp_path / "results", "--dry-run",
                         "--submit-interval-seconds", "60")
    assert fake_condor == []
    assert out.count("Dry run (nothing submitted)") == 4
    assert "Dry run: --submit-interval-seconds 60 ignored" in out and "~3.0 min in total" in out
    assert not list((tmp_path / "results").iterdir())     # dry runs create no run dirs


@pytest.mark.parametrize("bad", ["-1", "nan", "inf"])
def test_invalid_interval_is_refused(fake_condor, tmp_path, monkeypatch, capsys, bad):
    job_file, _ = _job_file(tmp_path)
    with pytest.raises(SystemExit):
        _run_submitter(monkeypatch, capsys, job_file, tmp_path / "results", "--submit-interval-seconds", bad)
    assert fake_condor == []


def test_dry_run_prints_one_shell_command_per_job(fake_condor, tmp_path, monkeypatch, capsys):
    """The printed command is a plain shell line: interpreter, script, then the job's arguments."""
    script = tmp_path / "noop.py"
    script.write_text("")
    job_file = tmp_path / "jobs.json"
    job_file.write_text(json.dumps({
        "script_path": str(script), "category": "Movies & TV", "use_tmp_dir": True, "skip_me": False,
        "n_train_interactions": None, "eval_params": {"hidden": "[64, 32]", "ratio": 0.2}, "seed": 7}))
    out = _run_submitter(monkeypatch, capsys, job_file, tmp_path / "results", "--dry-run")
    lines = out.splitlines()
    command = lines[lines.index("Dry run (nothing submitted); shell command of this job:") + 1]
    argv = shlex.split(command)
    assert argv[:2] == [sys.executable, script.as_posix()]
    assert argv[2:-2] == ["--category", "Movies & TV", "--eval-params", "hidden=[64, 32]", "--eval-params",
                          "ratio=0.2", "--seed", "7", "--use-tmp-dir"]
    assert argv[-2] == "--results-dir" and argv[-1].startswith((tmp_path / "results").as_posix())


def test_shell_command_and_htcondor_arguments_agree():
    from llms_for_md.pipeline.htcondor_job import HtcondorJob

    job = HtcondorJob(script_path="/x/run.py", kwargs={
        "category": "Movies & TV", "flag": True, "off": False, "none": None, "seeds": [1, 2],
        "eval_params": {"a": "b c", "n": 3}, "name": "plain"})
    condor_arguments = job.get_cmd_line_args()
    assert condor_arguments.startswith('"') and condor_arguments.endswith('"')
    assert shlex.split(condor_arguments[1:-1]) == job.get_argv()
    assert shlex.split(job.get_shell_command(python="python3")) == ["python3", *job.get_argv()]


def test_excluded_nodes_for_cpu_and_gpu_jobs(monkeypatch):
    import submit_htcondor_jobs  # noqa: F401  (puts scripts/ on the path and stubs as the other tests do)
    from llms_for_md.pipeline import htcondor_job as hj

    monkeypatch.delenv("LLMS_FOR_MD_CONDOR_EXCLUDED_NODES", raising=False)
    assert hj.excluded_nodes() == ()
    assert hj.HtcondorJob(script_path="/x/run.py", job_gpus=0).get_requirements() == ""
    monkeypatch.setenv("LLMS_FOR_MD_CONDOR_EXCLUDED_NODES", " node07,node12 ,,node07")
    assert hj.excluded_nodes() == ("node07", "node12")
    cpu = hj.HtcondorJob(script_path="/x/run.py", job_gpus=0)
    assert cpu.get_requirements() == EXCLUDED_NODES_REQUIREMENTS
    gpu = hj.HtcondorJob(script_path="/x/run.py", job_gpus=1, job_gpu_memory_gb=150, job_gpu_cuda_capability="10.0")
    assert gpu.get_requirements() == (
        f"(TARGET.CUDAGlobalMemoryMb > 150000) && (TARGET.CUDACapability >= 10.0) && {EXCLUDED_NODES_REQUIREMENTS}")


# ---------------------------------------------------------------------------
# Site variables in job files
# ---------------------------------------------------------------------------

def test_job_file_site_variables_are_expanded(tmp_path, monkeypatch):
    import submit_htcondor_jobs  # noqa: F401
    from llms_for_md.pipeline import site_config

    monkeypatch.setenv("LLMS_FOR_MD_DATA_DIR", "/srv/data")
    monkeypatch.setenv("LLMS_FOR_MD_DB_DIR", "/srv/db")
    monkeypatch.delenv("LLMS_FOR_MD_REPO_ROOT", raising=False)
    job_file = tmp_path / "job.json"
    job_file.write_text(json.dumps([{
        "script_path": "${LLMS_FOR_MD_REPO_ROOT}/scripts/x.py",
        "db_path": "${LLMS_FOR_MD_DB_DIR}/amazon/amazon.db",
        "eval_params": {"model_user_to_tags_path": ["${LLMS_FOR_MD_DATA_DIR}/a.json",
                                                    "${LLMS_FOR_MD_DATA_DIR}/b.json"]},
        "output_dir": "${LLMS_FOR_MD_DATA_DIR}/out_{hash}", "seed": 1, "use_tmp_dir": True,
    }]))
    (job,) = site_config.load_job_file(job_file)
    assert job == {
        "script_path": f"{site_config.CHECKOUT_ROOT.as_posix()}/scripts/x.py",   # the only variable with a default
        "db_path": "/srv/db/amazon/amazon.db",
        "eval_params": {"model_user_to_tags_path": ["/srv/data/a.json", "/srv/data/b.json"]},
        "output_dir": "/srv/data/out_{hash}", "seed": 1, "use_tmp_dir": True,
    }
    monkeypatch.setenv("LLMS_FOR_MD_REPO_ROOT", "/opt/code")
    assert site_config.load_job_file(job_file)[0]["script_path"] == "/opt/code/scripts/x.py"


@pytest.mark.parametrize("value", [None, "", "  "])
def test_job_file_with_an_unset_site_variable_is_refused(tmp_path, monkeypatch, value):
    import submit_htcondor_jobs  # noqa: F401
    from llms_for_md.pipeline import site_config

    monkeypatch.setenv("LLMS_FOR_MD_DATA_DIR", "/srv/data")
    if value is None:
        monkeypatch.delenv("LLMS_FOR_MD_DB_DIR", raising=False)
    else:
        monkeypatch.setenv("LLMS_FOR_MD_DB_DIR", value)
    job_file = tmp_path / "job.json"
    job_file.write_text(json.dumps({"script_path": "x.py", "db_path": "${LLMS_FOR_MD_DB_DIR}/amazon/amazon.db"}))
    with pytest.raises(site_config.UnsetSiteVariableError, match="LLMS_FOR_MD_DB_DIR"):
        site_config.load_job_file(job_file)


def test_every_job_file_uses_site_variables_only(monkeypatch):
    """No job file holds an absolute path; with the three path variables set, every job file loads."""
    import submit_htcondor_jobs  # noqa: F401
    from llms_for_md.pipeline import site_config

    job_files = sorted((SCRIPTS_DIR / "jobs").rglob("*.json"))
    assert job_files
    for name in ("REPO_ROOT", "DATA_DIR", "DB_DIR"):
        monkeypatch.setenv(f"LLMS_FOR_MD_{name}", f"/site/{name.lower()}")
    for job_file in job_files:
        raw = json.loads(job_file.read_text())
        entries = raw if isinstance(raw, list) else [raw]
        for entry in entries:
            for value in _strings(entry):
                assert not value.startswith(("/", "~")), f"{job_file.name}: absolute path {value!r}"
        loaded = site_config.load_job_file(job_file)
        assert all("${" not in value for value in _strings(loaded)), job_file.name


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, list):
        for item in obj:
            yield from _strings(item)
    elif isinstance(obj, dict):
        for key, item in obj.items():
            if not (key.startswith("__") and key.endswith("__")):
                yield from _strings(item)


def test_dry_run_without_htcondor(monkeypatch, tmp_path):
    """Only real submissions should attempt to import HTCondor."""
    import builtins
    from importlib.util import module_from_spec, spec_from_file_location

    monkeypatch.setitem(sys.modules, "htcondor", None)
    spec = spec_from_file_location("llms_for_md.pipeline.no_bindings",
                                   SCRIPTS_DIR.parent / "llms_for_md" / "pipeline" / "htcondor_job.py")
    module = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    imports = []
    original_import = builtins.__import__

    def record_import(name, *args, **kwargs):
        if name == "htcondor":
            imports.append(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", record_import)
    spec.loader.exec_module(module)
    job = module.HtcondorJob("sample.py")
    assert "sample.py" in job.get_shell_command()
    assert not imports
    with pytest.raises(ModuleNotFoundError, match="Submitting needs"):
        job.launch(tmp_path)
