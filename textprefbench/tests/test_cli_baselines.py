"""`baselines` on a fake download: the method list, scoring with tables, exports and saved summaries, and --check
against a synthetic reference file."""
import json
import shutil
from pathlib import Path

import fakes
import pandas as pd
import pytest
from cli_fakes import make_download, textprefbench

from textprefbench import baselines, datasets, fileio
from textprefbench.data import Benchmark


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return make_download(tmp_path_factory.mktemp("cli") / "bench")


@pytest.fixture
def referenced(root, tmp_path):
    """A copy of the download with a reference_results.json: popularity and random exact, als changed."""
    import shutil

    copy = shutil.copytree(root, tmp_path / "bench")
    bench = Benchmark(copy)
    reference = {}
    for key in ("random", "popularity", "als"):
        rows = {dataset: {"test": baselines.result(bench, key, dataset, "test")} for dataset in bench.datasets}
        reference[key] = {"settings": {}, "results": rows}
    reference["als"]["results"]["amazon_x"]["test"]["auc"]["mean"] += 0.01
    fileio.write_json_atomic(copy / "reference_results.json", reference)
    datasets.register_files(copy, ["reference_results.json"])
    return copy


def test_list_needs_no_data(capsys, monkeypatch):
    monkeypatch.setattr(Benchmark, "open", lambda *args, **kwargs: pytest.fail("opened the benchmark"))
    code, out, _ = textprefbench(capsys, "baselines", "--list")
    lines = out.splitlines()
    assert code == 0 and lines[0] == "| Method | Name | Kind | Needs | Reference row |"
    assert [line.split(" | ")[0][2:] for line in lines[2:]] == list(baselines.METHODS)
    assert "| clicks_1m | Tuned ALS, 1M clicks | fit | the baselines extra, --linked | yes |" in lines
    assert "| item_als | Item ALS | fit | the baselines extra | no |" in lines
    code, out, _ = textprefbench(capsys, "baselines", "--list", "als", "--runs", "text_mine=.")
    assert code == 0 and len(out.splitlines()) == 3
    code, out, _ = textprefbench(capsys, "baselines", "--list", "text_mine", "--runs", "text_mine=.")
    assert code == 0 and "| text_mine | mine | run | --runs | if published |" in out
    code, out, _ = textprefbench(capsys, "baselines", "--list", "--refit", "categorical_mlp")
    assert code == 0 and "| categorical_mlp | Categorical MLP | fit | the baselines extra | yes |" in out


def test_an_export_stopped_while_written_leaves_no_partial_file(root, capsys, tmp_path, monkeypatch):
    """A job stopped during --export (killed or evicted) leaves whole files only: `evaluate` never reads a part."""
    import pyarrow.parquet as pq

    write = pq.write_table

    def stopped(table, where, **options):
        write(table.slice(0, 1), where, **options)
        raise SystemExit(3)  # as cli turns SIGTERM

    monkeypatch.setattr(pq, "write_table", stopped)
    with pytest.raises(SystemExit):
        textprefbench(capsys, "baselines", "random", "--data", root, "--dataset", "amazon_x", "--export",
                      tmp_path / "scores")
    assert [path for path in (tmp_path / "scores").rglob("*") if path.is_file()] == []


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_an_export_in_a_clone_goes_where_git_ignores(root, capsys, tmp_path):
    """The scores name users (source ids in a dataset directory): in a clone, --export must be ignored by git."""
    clone = fakes.make_clone(tmp_path / "clone", ["/scores/"])
    code, _, err = textprefbench(capsys, "baselines", "random", "--data", root, "--export", clone / "out")
    assert code == 2 and "--export" in err and "not ignored by git" in err and not (clone / "out").exists(), err
    code, _, err = textprefbench(capsys, "baselines", "random", "--data", root, "--export", clone / "scores")
    assert code == 0 and any((clone / "scores").rglob("*.parquet")), err
    (clone / "visible").mkdir()
    (clone / "scores" / "linked").mkdir()
    (clone / "scores" / "linked" / "random").symlink_to(clone / "visible", target_is_directory=True)
    code, out, err = textprefbench(capsys, "baselines", "random", "--data", root, "--export",
                                   clone / "scores" / "linked")
    assert code == 2 and "leads out of" in err and out == "" and not any((clone / "visible").iterdir()), err


def test_score_the_file_methods(root, capsys, tmp_path):
    bench = Benchmark(root)
    code, out, err = textprefbench(capsys, "baselines", "--data", root, "--export", tmp_path / "scores", "--save",
                                   tmp_path / "results.json")
    assert code == 0 and err == ""
    keys = [key for key, method in baselines.METHODS.items() if method.kind == "file"]
    blocks = out.split("\n\n")
    assert [block.splitlines()[0] for block in blocks] == ["NDCG@10", "AUC", "MRR"]
    assert blocks[0].splitlines()[1] == "| Method | amazon_x | goodreads_x |"
    saved = json.loads((tmp_path / "results.json").read_text())
    assert sorted(saved) == sorted(keys)
    for key in keys:
        for dataset in bench.datasets:
            scored = baselines.score(bench, key, dataset, "test")
            assert saved[key]["results"][dataset]["test"] == scored.result
            exported = pd.read_parquet(tmp_path / "scores" / key / "test" / f"{dataset}.parquet")
            pd.testing.assert_frame_equal(exported, scored.candidates[["user_id", "item_id"]].assign(
                score=scored.scores))
        row = [line for line in blocks[1].splitlines() if line.startswith(f"| {baselines.METHODS[key].label} |")]
        expected = [f"{baselines.result(bench, key, dataset, 'test')['auc']['mean']:.4f}" for dataset in bench.datasets]
        assert row == [f"| {baselines.METHODS[key].label} | " + " | ".join(expected) + " |"]


def test_default_methods_skip_what_cannot_be_scored(root, capsys):
    code, out, err = textprefbench(capsys, "baselines", "--data", root, "--split", "train", "--dataset", "amazon_x")
    assert code == 0 and "| ALS, default |" in out and "| Categorical MLP |" not in out
    assert "amazon_x categorical_mlp: skipped: predictions/amazon_x/mlp.parquet scores the test split only" in err
    code, _, err = textprefbench(capsys, "baselines", "categorical_mlp", "--data", root, "--split", "train")
    assert code == 2 and "scores the test split only: pass refit=True (--refit)" in err


def test_score_a_run_and_the_matched_users(root, capsys, tmp_path):
    from textprefbench import cli

    out = tmp_path / "run"
    assert cli.main(["run", "--data", str(root), "--backend", "stub", "--out", str(out), "--max-users", "100"]) == 0
    code, text, _ = textprefbench(capsys, "baselines", "popularity", "text_stub", "--runs", f"text_stub={out}",
                                  "--data", root, "--matched")
    bench = Benchmark(root)
    matched = baselines.result(bench, "text_stub", "amazon_x", "test", matched=True,
                               options=baselines.Options(runs={"text_stub": out}))
    assert code == 0 and f"| stub | {matched['ndcg@10']['mean']:.4f} |" in text and "(N users)" not in text
    small = tmp_path / "small"  # a run of 3 users: its means are marked as over fewer users than popularity's
    assert cli.main(["run", "--data", str(root), "--backend", "stub", "--out", str(small), "--max-users", "3",
                     "--dataset", "amazon_x"]) == 0
    code, text, _ = textprefbench(capsys, "baselines", "popularity", "text_stub", "--runs", f"text_stub={small}",
                                  "--data", root, "--dataset", "amazon_x")
    three = baselines.result(bench, "text_stub", "amazon_x", "test",
                             options=baselines.Options(runs={"text_stub": small}))
    popularity = baselines.result(bench, "popularity", "amazon_x", "test")
    assert code == 0 and f"| stub | {three['ndcg@10']['mean']:.4f} (3 users) |" in text
    assert f"| {baselines.METHODS['popularity'].label} | {popularity['ndcg@10']['mean']:.4f} |" in text
    assert text.splitlines()[-1].startswith("(N users): a mean over fewer users than the other rows of its column")

    code, _, err = textprefbench(capsys, "baselines", "--data", root, "--matched", "--split", "train")
    assert code == 2 and "the matched users are test users" in err


def test_check_exits_1_on_a_difference(referenced, capsys):
    code, out, _ = textprefbench(capsys, "baselines", "random", "popularity", "als", "--check", "--data", referenced)
    lines = out.splitlines()
    assert code == 1
    assert lines[-1] == "5 exact, 1 differs"
    assert [line.split(":")[0] for line in lines[:-1]] == [
        f"{status:8} {dataset} {key} test" for dataset in ("amazon_x", "goodreads_x")
        for key, status in (("random", "exact"), ("popularity", "exact"),
                            ("als", "differs" if dataset == "amazon_x" else "exact"))]
    code, out, _ = textprefbench(capsys, "baselines", "random", "popularity", "--check", "--data", referenced)
    assert code == 0 and out.splitlines()[-1] == "4 exact"


def test_check_says_once_per_method_what_it_skipped(referenced, capsys):
    """A reference row of a run without --runs (the open-weight rows), and reasons that name their dataset: one line
    for all datasets, after the rest."""
    reference = json.loads((referenced / "reference_results.json").read_text())
    reference["text_other"] = reference["popularity"]
    fileio.write_json_atomic(referenced / "reference_results.json", reference)
    datasets.register_files(referenced, ["reference_results.json"])
    shutil.rmtree(referenced / "weights")
    code, out, _ = textprefbench(capsys, "baselines", "--check", "--data", referenced, "--offline")
    lines = out.splitlines()[:-1]  # the last: the counts
    skipped = [line.startswith("skipped") for line in lines]
    assert code == 0 and skipped == sorted(skipped)  # the skipped lines last
    assert [line for line in lines if "text_other" in line] == [
        "skipped  2 datasets text_other test: scored from a run folder, which the download does not include: "
        "pass --runs text_other=DIR"]
    assert [line for line in lines if " als " in line] == [
        "skipped  2 datasets als test: weights/<dataset>/als-1.npz is not downloaded: run `textprefbench download "
        "--include baselines`"]
    assert "skipped  2 datasets clicks_1m test, train: clicks_1m has settings for " in out and "not <dataset>" in out


@pytest.mark.parametrize("argv, message", [
    (["popularty"], "unknown method 'popularty': did you mean popularity?"),
    (["text_mine"], "text_mine is scored from a run folder: pass --runs text_mine=DIR"),
    (["--runs", "mine=."], "run key 'mine' must be text_<name>"),
    (["--runs", "text_a=.", "--runs", "text_a=."], "--runs names a key twice"),
    (["--runs", "text_a=nowhere"], "is not a folder"),
    (["--check", "--save", "x.json"], "--check compares every split of the reference rows and writes nothing"),
    (["--check", "--split", "test"], "leave out --split"),
    (["--dataset", "amazon_y"], "did you mean amazon_x?"),
    (["--save", "{root}/x.json"], "is inside the benchmark download"),
    (["--export", "{root}/scores"], "is inside the benchmark download"),
    (["clicks_1m"], "clicks_1m has settings for"),
    (["--linked", "{root}-typo"], "is not a folder: pass the --out folder of `textprefbench link`"),
    (["--check", "--linked", "{root}-typo"], "is not a folder: pass the --out folder of `textprefbench link`"),
])
def test_refusals(root, capsys, argv, message):
    code, _, err = textprefbench(capsys, "baselines", "--data", root, *[value.format(root=root) for value in argv])
    assert code == 2 and message in err, err


@pytest.mark.parametrize("flag, name", [("--save", "inside.json"), ("--export", "scores")])
def test_outputs_inside_the_link_output_are_refused(root, capsys, flag, name):
    """As `tune collect --save`: a file written into the link output would make `link verify` fail there."""
    linked = fakes.linked_dir(root)
    code, _, err = textprefbench(capsys, "baselines", "popularity", "--data", root, "--linked", linked, "--dataset",
                                 "amazon_x", flag, linked / name)
    assert code == 2 and f"{flag} {linked / name} is inside the link output {linked}: write it elsewhere" in err
    assert not (linked / name).exists()


def test_an_export_file_inside_the_link_output_is_refused(root, capsys, tmp_path):
    """--export outside the link output that holds it under a method's name: its files are checked, not only the
    folder."""
    export = tmp_path / "scores"
    linked = Path(shutil.copytree(fakes.linked_dir(root), export / "popularity"))
    before = sorted(linked.rglob("*"))
    code, _, err = textprefbench(capsys, "baselines", "popularity", "--data", root, "--linked", linked, "--dataset",
                                 "amazon_x", "--export", export)
    assert code == 2 and "amazon_x.parquet is inside the link output" in err, err
    assert sorted(linked.rglob("*")) == before


def test_a_save_file_of_another_shape_is_refused_before_scoring(root, capsys, tmp_path, monkeypatch):
    from textprefbench import baselines

    path = tmp_path / "bad.json"
    path.write_text("[1]")
    monkeypatch.setattr(baselines, "score", lambda *args, **kw: pytest.fail("scored before checking --save"))
    code, out, err = textprefbench(capsys, "baselines", "popularity", "--data", root, "--save", path, "--export",
                                   tmp_path / "scores")
    assert code == 2 and f"--save {path} is not a results file" in err and not out
    assert not (tmp_path / "scores").exists()


def test_an_mlp_refit_of_another_split_than_the_saved_one_is_refused_before_the_fit(root, capsys, tmp_path,
                                                                                    monkeypatch):
    """A refit's settings name its split, so `save` would refuse it after the fit: the CLI refuses it first."""
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"categorical_mlp": {"settings": {"amazon_x": {"split": "train"}},
                                                    "results": {"amazon_x": {"train": {"n_users": 1}}}}}))
    monkeypatch.setattr(baselines, "score", lambda *args, **kw: pytest.fail("scored before checking --save"))
    code, out, err = textprefbench(capsys, "baselines", "categorical_mlp", "--refit", "--data", root, "--save", path)
    assert code == 2 and not out
    assert f"--save {path} holds categorical_mlp on amazon_x (train), and a refit on test has other settings" in err


def test_a_save_refused_after_scoring_writes_no_export(root, capsys, tmp_path):
    """The merge into --save is checked whole before any prediction file is replaced."""
    path, export = tmp_path / "results.json", tmp_path / "scores"
    path.write_text(json.dumps({"popularity": {"settings": {"amazon_x": {"seed": 8}},
                                               "results": {"amazon_x": {"train": {"n_users": 1}}}}}))
    saved = path.read_bytes()
    code, _, err = textprefbench(capsys, "baselines", "popularity", "--data", root, "--save", path, "--export", export)
    assert code == 2 and "holds popularity on amazon_x (train) with other settings (seed differ)" in err, err
    assert path.read_bytes() == saved and not export.exists()


def test_a_save_where_an_export_goes_is_refused_before_scoring(root, capsys, tmp_path, monkeypatch):
    """--save at a file --export writes, at a folder that holds one, or at a link to either is refused before the
    fits; a summary next to the exports is not."""
    export = tmp_path / "scores"
    prediction = export / "popularity" / "test" / "amazon_x.parquet"
    (tmp_path / "alias.json").symlink_to(prediction)
    with monkeypatch.context() as patch:
        patch.setattr(baselines, "score", lambda *args, **kw: pytest.fail("scored before checking --save"))
        for save in (prediction, prediction.parent, export, tmp_path / "alias.json"):
            code, _, err = textprefbench(capsys, "baselines", "popularity", "--data", root, "--dataset", "amazon_x",
                                         "--export", export, "--save", save)
            assert code == 2 and f"--save {save} is a file or folder that --export {export} writes" in err, err
    assert not export.exists()
    code, _, err = textprefbench(capsys, "baselines", "popularity", "--data", root, "--dataset", "amazon_x",
                                 "--export", export, "--save", export / "summary.json")
    assert code == 0 and prediction.read_bytes()[:4] == b"PAR1" and "popularity" in json.loads(
        (export / "summary.json").read_text()), err


def test_two_exports_that_are_one_file_through_a_link_are_refused_before_scoring(root, capsys, tmp_path, monkeypatch):
    """A method's export folder linked to another's (or one file linked to another) would make the later scores
    replace the earlier: refused before the fits. Exports that only share a folder are not."""
    export = tmp_path / "scores"
    (export / "popularity" / "test").mkdir(parents=True)
    (export / "random").symlink_to(export / "popularity", target_is_directory=True)
    (export / "tag_overlap" / "test").mkdir(parents=True)
    (export / "tag_overlap" / "test" / "amazon_x.parquet").symlink_to(export / "popularity" / "test" / "x.parquet")
    (export / "popularity" / "test" / "goodreads_x.parquet").symlink_to(export / "popularity" / "test" / "x.parquet")
    with monkeypatch.context() as patch:
        patch.setattr(baselines, "score", lambda *args, **kw: pytest.fail("scored before checking --export"))
        for keys in (["random", "popularity"], ["popularity", "tag_overlap"]):
            code, _, err = textprefbench(capsys, "baselines", *keys, "--data", root, "--export", export)
            assert code == 2 and "to one file through a link" in err, err
    assert sorted(path.name for path in (export / "popularity" / "test").iterdir()) == ["goodreads_x.parquet"]
    (export / "random").unlink()
    code, _, err = textprefbench(capsys, "baselines", "random", "popularity", "--data", root, "--dataset", "amazon_x",
                                 "--export", export)
    assert code == 0, err


def test_matched_rows_never_replace_the_full_ones(root, capsys, tmp_path):
    """--matched rows go to their own file and export folder: saving them over a method's rows of every user is
    refused, and their scores are written to <method>/test-matched/."""
    path, export = tmp_path / "results.json", tmp_path / "scores"
    code, _, err = textprefbench(capsys, "baselines", "popularity", "--data", root, "--save", path)
    assert code == 0, err
    full = json.loads(path.read_text())
    code, out, err = textprefbench(capsys, "baselines", "popularity", "--data", root, "--matched", "--save", path,
                                   "--export", export)
    assert code == 2 and f"--save {path} holds rows of every user of the split for popularity, and these are rows " \
        "of the matched users (--matched): save them to another file" in err, err
    assert json.loads(path.read_text()) == full and not out and not export.exists()  # refused before scoring
    matched = tmp_path / "matched.json"
    code, _, err = textprefbench(capsys, "baselines", "popularity", "--data", root, "--matched", "--save", matched,
                                 "--export", export)
    assert code == 0, err
    saved = json.loads(matched.read_text())["popularity"]
    assert saved["rows"] == "matched" and "rows" not in full["popularity"]
    assert sorted(p.relative_to(export).as_posix() for p in export.rglob("*.parquet")) == [
        f"popularity/test-matched/{dataset}.parquet" for dataset in sorted(Benchmark(root).datasets)]
    code, _, err = textprefbench(capsys, "baselines", "popularity", "--data", root, "--save", matched)
    assert code == 2 and "holds rows of the matched users (--matched) for popularity, and these are rows of every " \
        "user of the split" in err, err
