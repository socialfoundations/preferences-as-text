"""Small tests of the archive interface. No archive or model calls required."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from textprefbench import metrics

from llms_for_md.figures.metrics import ranking_metric

ROOT = Path(__file__).resolve().parents[1]
ENV = {"PATH": "/usr/bin:/bin", "PYTHONPATH": f"{ROOT / 'textprefbench' / 'src'}:{ROOT}"}


@pytest.fixture
def runner():
    script = ROOT / "notebooks" / "reproduce_paper.py"
    spec = importlib.util.spec_from_file_location("reproduce_paper", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tables_only_needs_no_plot_inputs(runner, tmp_path, monkeypatch):
    archive = tmp_path / "paper"
    results = archive / "results"
    results.mkdir(parents=True)
    reference = archive / "reference/paper_tables"
    reference.mkdir(parents=True)
    output = tmp_path / "out"
    commands = []
    for name, count in runner.TABLES.items():
        (reference / name).write_text(" & ".join(["0.500"] * count))

    def run(command, **kwargs):
        commands.append(command)
        assert command[command.index("--results-root") + 1] == results
        assert "--results-only" in command
        target = command[command.index("--output-dir") + 1]
        target.mkdir(parents=True)
        for name, count in runner.TABLES.items():
            (target / name).write_text(" & ".join(["0.500"] * count))

    monkeypatch.setattr(runner.subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", ["reproduce_paper.py", "--tables",
                                      "--archive", str(archive), "--output", str(output)])
    runner.main()
    assert [cmd[2].name for cmd in commands] == ["build_ensemble_tables.py"]
    assert not (output / "figures").exists()


@pytest.mark.parametrize("change", ["label", "value", "emphasis"])
def test_table_check_catches_changes(runner, tmp_path, monkeypatch, change):
    monkeypatch.setattr(runner, "TABLES", {"sample.tex": 2})
    reference = tmp_path / "reference/paper_tables"
    output = tmp_path / "tables"
    reference.mkdir(parents=True)
    output.mkdir()
    original = r"Text & \textbf{0.500} & \underline{0.400} \\"
    (reference / "sample.tex").write_text(original)
    changes = {"label": ("Text", "Tags"), "value": ("0.500", "0.499"), "emphasis": ("textbf", "underline")}
    (output / "sample.tex").write_text(original.replace(*changes[change]))
    if change == "label":
        with pytest.raises(ValueError, match="different LaTeX"):
            runner.compare_tables(tmp_path, tmp_path)
    else:
        with pytest.raises(SystemExit, match="1 table cell"):
            runner.compare_tables(tmp_path, tmp_path)


def test_repeated_cf_fits_use_latest_result_for_plot_and_predictions(monkeypatch):
    pytest.importorskip("seaborn")
    from notebooks import plot_cf_scaling_curve as plot

    def rows(dataset, split, *args, **kwargs):
        def row(model, timestamp, value):
            return dict(actual_n=100, fingerprint=(model,), run_order=(timestamp, 0, ""),
                        select=value, report=value, predictions_path=Path(f"{model}-{timestamp}.csv"))

        if split == "validation":
            return [row("a", "1", .9), row("b", "1", .7), row("a", "2", .5)]
        return [row("b", "2", .4), row("b", "1", .8), row("a", "1", .95)]

    monkeypatch.setattr(plot, "_load_split", rows)
    monkeypatch.setattr(plot, "_load_cf_runs_full", rows)
    assert plot._best_by_val("demo", "user_wise_auc", "test") == {100: (.4, False)}
    assert plot._best_cf_paths_per_n("demo", "user_wise_auc", "test") == {100: Path("b-2.csv")}


def test_stats_and_predictions_use_matching_prefix(tmp_path):
    """The predictions of a selected run folder are those of its run; a folder with several runs is refused, as by
    the selection (the predictions of none of them are taken)."""
    from llms_for_md.utils.user_wise_metrics import SeveralRuns, find_predictions_csv, run_predictions_csv

    (tmp_path / "001_eval_stats.json").write_text("{}")
    for name in ("001", "002"):
        (tmp_path / f"{name}_predictions.csv").write_text("score,label")
    assert run_predictions_csv(tmp_path) == tmp_path / "001_predictions.csv"
    (tmp_path / "002_eval_stats.json").write_text("{}")
    with pytest.raises(SeveralRuns, match="holds the results of 2 runs"):
        run_predictions_csv(tmp_path)
    assert find_predictions_csv(tmp_path / "002_eval_stats.json") == tmp_path / "002_predictions.csv"
    assert find_predictions_csv(tmp_path / "003_eval_stats.json") is None


def test_unversioned_scores_recomputed_when_predictions_available(tmp_path):
    from llms_for_md.utils.user_wise_metrics import load_aggregate_metric

    path = tmp_path / "a_eval_stats.json"
    path.write_text("{}")
    (tmp_path / "a_user_wise_extras.json").write_text('{"user_wise_mrr": {"mean": 0.1}}')
    assert load_aggregate_metric(path, {}, "user_wise_mrr") == 0.1
    (tmp_path / "a_predictions.csv").write_text("user_id,score,label\nu,1,1\nu,0,0\n")
    assert load_aggregate_metric(path, {}, "user_wise_mrr") == 1.0


def test_average_ties_mode_runs_the_scripts_through_the_bootstrap(runner, tmp_path, monkeypatch, capsys):
    """--ties average: every plotting command goes through AVERAGE_TIES, and table differences are reported
    without failing the run."""
    archive = tmp_path / "paper"
    (archive / "results").mkdir(parents=True)
    (archive / "reference/paper_tables").mkdir(parents=True)
    for name, count in runner.TABLES.items():
        (archive / "reference/paper_tables" / name).write_text(" & ".join(["0.500"] * count))
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        target = command[command.index("--output-dir") + 1]
        target.mkdir(parents=True)
        for name, count in runner.TABLES.items():
            (target / name).write_text(" & ".join(["0.499"] + ["0.500"] * (count - 1)))

    monkeypatch.setattr(runner.subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", ["reproduce_paper.py", "--tables", "--ties", "average",
                                      "--archive", str(archive), "--output", str(tmp_path / "out")])
    runner.main()
    (command,) = commands
    assert command[2:4] == ["-c", runner.AVERAGE_TIES] and command[4].name == "build_ensemble_tables.py"
    assert "430 of 432 table cells match the paper (ties: average)" in capsys.readouterr().out


def bootstrap(runner, script: Path, *args: str, prefix: str = "") -> str:
    """The output of `script` with `args`, run under the AVERAGE_TIES bootstrap of reproduce_paper.py (after the
    code `prefix`)."""
    return subprocess.run([sys.executable, "-c", prefix + runner.AVERAGE_TIES, str(script), *args],
                          capture_output=True, text=True, env=ENV, check=True,
                          timeout=120).stdout  # spawned workers of an unpatched bootstrap hang under runpy


def test_average_ties_bootstrap_changes_the_tie_order(runner, tmp_path):
    """The bootstrap makes the paper's metric functions take the expectation over tie orders."""
    script = tmp_path / "probe.py"
    script.write_text("import json, pandas as pd\n"
                      "from llms_for_md.figures.metrics import ranking_metric\n"
                      "frame = pd.DataFrame({'label': [1] + [0] * 49, 'score': [0.5] * 50})\n"
                      "print(json.dumps(ranking_metric(frame, 'ndcg@10')))\n")
    output = bootstrap(runner, script)
    labels, scores = np.array([1] + [0] * 49, dtype=float), np.full(50, 0.5)
    expected = metrics.user_metrics(labels, scores, metrics=("ndcg@10",), ties="average")["ndcg@10"]
    paper = ranking_metric(pd.DataFrame({"label": labels, "score": scores}), "ndcg@10")
    assert json.loads(output) == pytest.approx(expected) and expected != pytest.approx(paper)


def test_average_ties_bootstrap_reaches_pool_workers(runner, tmp_path):
    """Per-user metrics computed in a multiprocessing.Pool (plot_cf_scaling_curve) use the tie mode "average" too,
    also where the default start method is spawn (macOS): the bootstrap forks its workers."""
    labels = [1] + [0] * 49
    pd.DataFrame({"user_id": "u1", "score": [0.5] * 50, "label": labels}).to_csv(tmp_path / "p.csv", index=False)
    script = tmp_path / "probe.py"
    script.write_text("import json, multiprocessing as mp, sys\n"
                      "from llms_for_md.utils import user_wise_metrics as uwm\n"
                      "with mp.Pool(1) as pool:\n"
                      "    (values,) = pool.starmap(uwm.compute_per_user_metric_from_csv,\n"
                      "                             [(sys.argv[1], 'user_wise_ndcg_at_10')])\n"
                      "print(json.dumps({'method': mp.get_start_method(), 'ndcg': float(values.iloc[0])}))\n")
    spawn_default = "import multiprocessing\nmultiprocessing.set_start_method('spawn')\n"
    output = bootstrap(runner, script, str(tmp_path / "p.csv"), prefix=spawn_default)
    expected = metrics.user_metrics(np.array(labels, dtype=float), np.full(50, 0.5), metrics=("ndcg@10",),
                                    ties="average")["ndcg@10"]
    result = json.loads(output)
    assert result["method"] == "fork" and result["ndcg"] == pytest.approx(expected)


def test_average_ties_bootstrap_recomputes_stored_ranking_means(runner, tmp_path):
    """Under the bootstrap a ranking mean stored in eval_metrics (P@10, of the paper's tie order) is recomputed from
    the run's predictions, as NDCG@10 is; without predictions the stored mean stays. Without the bootstrap the stored
    mean is used."""
    run = tmp_path / "run"
    run.mkdir()
    (run / "a_eval_stats.json").write_text(json.dumps({"eval_metrics": {"user_wise_precision_at_10": 0.123}}))
    labels = np.array([1, 1, 1] + [0] * 47, dtype=float)
    scores = np.concatenate([np.full(20, 0.5), np.linspace(0.4, 0.0, 30)])  # three positives among 20 tied
    pd.DataFrame({"user_id": "u", "score": scores, "label": labels}).to_csv(run / "a_predictions.csv", index=False)
    alone = tmp_path / "alone"
    alone.mkdir()
    (alone / "b_eval_stats.json").write_text(json.dumps({"eval_metrics": {"user_wise_precision_at_10": 0.456}}))
    script = tmp_path / "probe.py"
    script.write_text("import json, sys\nfrom pathlib import Path\n"
                      "from llms_for_md.utils.user_wise_metrics import load_aggregate_metric\n"
                      "found = []\n"
                      "for path in sys.argv[1:]:\n"
                      "    path = Path(path)\n"
                      "    found.append(load_aggregate_metric(path, json.loads(path.read_text()),\n"
                      "                                       'user_wise_precision_at_10'))\n"
                      "print(json.dumps(found))\n")
    paths = [str(run / "a_eval_stats.json"), str(alone / "b_eval_stats.json")]
    expected = metrics.user_metrics(labels, scores, metrics=("precision@10",), ties="average")["precision@10"]
    assert json.loads(bootstrap(runner, script, *paths)) == [pytest.approx(expected), 0.456]
    assert expected == pytest.approx(0.15)
    plain = subprocess.run([sys.executable, str(script), *paths], capture_output=True, text=True, env=ENV, check=True)
    assert json.loads(plain.stdout) == [0.123, 0.456]
    assert sorted(p.name for p in run.iterdir()) == ["a_eval_stats.json", "a_predictions.csv"]  # no cache written
