"""Helpers of the command-line tests: run `textprefbench` in this process, and a fake download whose link output
has reference digests."""
from __future__ import annotations

from pathlib import Path

import fakes
import pandas as pd

from textprefbench import cli
from textprefbench.datasets import table_path


def textprefbench(capsys, *argv) -> tuple[int, str, str]:
    """(exit code, stdout, stderr) of `textprefbench argv...` run in this process."""
    capsys.readouterr()
    code = cli.main([str(arg) for arg in argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def make_download(root: Path, **options) -> Path:
    """A fake download with a link output next to it (`fakes.linked_dir`) whose tables have reference digests in
    the download's MANIFEST.json.in, as the package reference does for the real download."""
    fakes.make_dataset_dir(root, linked=True, **options)
    fakes.reference_link_output(root, linked=fakes.linked_dir(root))
    return root


def write_profiler_inputs(root: Path, dataset: str, split: str, texts: list[str]) -> None:
    """Make `texts` (in table order) the profiler inputs of the link output of `root`, with reference digests."""
    path = fakes.linked_dir(root) / table_path(dataset, "profiler_inputs", split)
    frame = pd.read_parquet(path)
    frame["profiler_input"] = texts
    frame.to_parquet(path, index=False)
    fakes.reference_link_output(root)


def stub_run(capsys, root: Path, out: Path, users: int = 3, dataset: str | None = "amazon_x") -> None:
    """A run of the stub backend over `users` users of `dataset` (None: every dataset) into `out`."""
    code, _, err = textprefbench(capsys, "run", "--data", root, "--backend", "stub", "--out", out, "--max-users",
                                 users, *(["--dataset", dataset] if dataset else []))
    assert code == 0, err


def fit_and_select(capsys, root: Path, out: Path, method: str, *fit_flags) -> None:
    """`tune fit --all` then `tune select` of `method` into `out`."""
    for step in (["fit", "--all", *fit_flags], ["select"]):
        code, _, err = textprefbench(capsys, "tune", *step, "--data", root, "--method", method, "--out", out)
        assert code == 0, err
