"""Tests for llms_for_md/pipeline/htcondor_job.py — HtcondorJob CLI rendering.

Focus: a ``None`` job-config value must omit its CLI flag entirely, so a
JSON grid axis such as ``"n_train_interactions": [null, 1000, 3000, ...]``
yields one full-train job carrying no ``--n-train-interactions`` flag (the
target script then falls back to its ``default=None`` → full-train path).
Without this guard ``parse_param`` renders the literal
``--n-train-interactions None``, which crashes the script's ``type=int``
argparse.
"""
from __future__ import annotations

import sys
from pathlib import Path


SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def test_none_valued_kwarg_omits_flag_from_command_line():
    """A None-valued kwarg (JSON null) renders no flag at all — not even the
    literal string 'None' — while sibling kwargs still render normally."""
    from llms_for_md.pipeline.htcondor_job import HtcondorJob

    job = HtcondorJob(
        script_path="/x/run.py",
        kwargs={"n_train_interactions": None, "seed": 123},
    )
    args = job.get_cmd_line_args()
    assert "--n-train-interactions" not in args
    assert "None" not in args
    assert "--seed 123" in args


def test_parse_param_none_is_omitted_but_concrete_values_still_render():
    """parse_param maps None to '' (omit the flag); a concrete value still
    renders the flag normally, so only None is special-cased."""
    from llms_for_md.pipeline.htcondor_job import HtcondorJob

    assert HtcondorJob.parse_param("n_train_interactions", None) == ""
    assert (
        HtcondorJob.parse_param("n_train_interactions", 1000)
        == "--n-train-interactions 1000"
    )
