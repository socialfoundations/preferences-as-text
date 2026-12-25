"""The stats line of scripts/results/extract_pipeline_stats.py: interaction counts and LLM usage of selected runs."""
import json

import extract_pipeline_stats as stats
import pytest

from llms_for_md.utils.user_wise_metrics import RUN_DIRECTORIES, parse_summary_metric_value, summary_rows


def test_runs_without_a_cost_show_their_calls_and_tokens():
    """The package records no prices (total_cost null): a finished run shows its calls and tokens, not 'pending'."""
    line = stats._render_line({"test_n_eval_samples": 49300, "llm_test_model": "gpt-5", "llm_test_cost": None,
                               "llm_test_num_api_calls": 98600, "llm_test_tokens": (1000, 200),
                               "llm_val_model": "gpt-5-mini", "llm_val_cost": None, "llm_val_num_api_calls": 10})
    assert line == ("*Pipeline stats: test eval interactions 49,300; test LLM (gpt-5) 98,600 API calls, 1,000 prompt "
                    "and 200 completion tokens (cost not recorded); val LLM (gpt-5-mini) 10 API calls (cost not "
                    "recorded).*")
    paper = stats._render_line({"llm_test_model": "gpt-5", "llm_test_cost": 0.0})
    assert paper == "*Pipeline stats: test LLM (gpt-5) " + stats._fmt_cost(0.0) + " (0 API calls, cached).*"


def test_selection_directories_of_the_pipeline_docs(tmp_path, capsys):
    """docs/pipeline.md selects into all-selected-models-cf-train-interactions-<cap>: --symlinks-dir reads them, and
    a missing default directory names the selection directories that exist."""
    variant = "all-selected-models-cf-train-interactions-1M_sel-ndcg-at-10"
    folder = tmp_path / "test" / variant
    (folder / "r").mkdir(parents=True)
    (folder / "SUMMARY.md").write_text("## Run Directories\n\n| Model | Validation | Test |\n| --- | --- | --- |\n"
                                       "| LLM (gpt-5) | - | `r` |\n")
    (folder / "r" / "x_eval_stats.json").write_text('{"data_details": {"n_eval_samples": 5300}}')
    found = stats._extract_dataset(tmp_path, "user_wise_ndcg_at_10", "all-selected-models-cf-train-interactions-1M")
    assert found["_test_runs"] == {"LLM (gpt-5)": "r"} and found["test_n_eval_samples"] == 5300
    assert stats._extract_dataset(tmp_path, "user_wise_ndcg_at_10")["_test_runs"] == {}
    assert f"no selection directory all-selected-models_sel-ndcg-at-10; found {variant}" in capsys.readouterr().err


def test_cf_train_interactions_of_a_capped_run(tmp_path):
    """A selected CF run with a train cap reports its own training pool, plus the profile interactions it folded in
    (an estimate from the step-0 log when it did not record them: step 1.1 may have filtered users out since); a run
    on the whole pool, the pool of the step-0 log; a capped run that did not record its pool, no count."""
    splits = {"train": {"interactions_total": 416}, "test": {"interactions_profile": 12},
              "validation": {"interactions_profile": 10, "interactions_total": 30}}
    (tmp_path / "step0").mkdir()
    (tmp_path / "step0" / "log.1.0.out").write_text(json.dumps({"dataset": "d", "eval_split": {"splits": splits}}))

    def extract(variant: str, test: dict, validation: dict) -> tuple:
        for split, details in (("test", test), ("validation", validation)):
            folder = tmp_path / split / f"{variant}_sel-ndcg-at-10"
            (folder / "r").mkdir(parents=True)
            (folder / "SUMMARY.md").write_text("## Run Directories\n\n| Model | Validation | Test |\n"
                                               "| --- | --- | --- |\n| Collaborative Filtering | `r` | `r` |\n")
            details = {"n_eval_samples": 50, **details}
            (folder / "r" / "x_eval_stats.json").write_text(json.dumps({"data_details": details}))
        found = stats._extract_dataset(tmp_path, "user_wise_ndcg_at_10", variant)
        line = stats._render_line(found)
        assert ("(estimate" in line) == found.get("cf_train_test_estimated", False), line
        return found.get("cf_train_test"), found.get("cf_train_val")

    capped = {"n_train_interactions": 60, "n_train_interactions_actual": 63}
    assert extract("all-selected-models-cf-train-interactions-60", capped, {}) == (63 + 12, 416 + 10)
    assert extract("all-selected-models-cf-train-interactions-61", capped | {"n_profile_interactions_actual": 9},
                   {"n_profile_interactions_actual": 8}) == (63 + 9, 416 + 8)
    assert extract("all-selected-models-cf-train-users-30", {"n_train_users": 30},
                   {"n_train_users": None, "n_train_interactions": None}) == (None, 416 + 10)


def test_no_cf_count_without_a_selected_cf_run(tmp_path):
    """A selection without a CF run has no CF training interactions, even next to a step-0 log."""
    splits = {"train": {"interactions_total": 416}, "test": {"interactions_profile": 12}}
    (tmp_path / "step0").mkdir()
    (tmp_path / "step0" / "log.1.0.out").write_text(json.dumps({"dataset": "d", "eval_split": {"splits": splits}}))
    folder = tmp_path / "test" / "all-selected-models_sel-ndcg-at-10"
    (folder / "llm").mkdir(parents=True)
    (folder / "SUMMARY.md").write_text("## Run Directories\n\n| Model | Validation | Test |\n| --- | --- | --- |\n"
                                       "| LLM (gpt-5) | - | `llm` |\n")
    (folder / "llm" / "x_eval_stats.json").write_text('{"data_details": {"n_eval_samples": 50}}')
    found = stats._extract_dataset(tmp_path, "user_wise_ndcg_at_10")
    assert "cf_train_test" not in found and "CF" not in stats._render_line(found)


SELECTION = """# Best Model Selection: x

| Model            | Config | Val AUC | Test AUC | # Configs |
| ---------------- | ------ | ------: | -------: | --------: |
| LLM (gpt-5) *    | -      |       - |   0.7000 |         1 |
| Popularity (all) | -      |  0.6000 |   0.6100 |         1 |

*\\* Best config selected on test (no validation results available)*

## Run Directories

| Model | Validation | Test |
| ----- | ---------- | ---- |
| LLM (gpt-5) * | - | `llm` |
| Popularity (all) | `pv` | `pt_STALE-DB-abc` |
"""
MANUAL = ("## Run Directories\n\n| Model | Validation | Test |\n| --- | --- | --- |\n"
          "| Collaborative Filtering | - | `cf` |\n")


@pytest.mark.parametrize("text, section, expected", [
    (SELECTION, None, [{"Model": "LLM (gpt-5)", "Config": None, "Val AUC": None, "Test AUC": "0.7000",
                        "# Configs": "1"},
                       {"Model": "Popularity (all)", "Config": None, "Val AUC": "0.6000", "Test AUC": "0.6100",
                        "# Configs": "1"}]),
    (SELECTION, RUN_DIRECTORIES, [{"Model": "LLM (gpt-5)", "Validation": None, "Test": "llm"},
                                  {"Model": "Popularity (all)", "Validation": "pv", "Test": "pt_STALE-DB-abc"}]),
    (MANUAL, RUN_DIRECTORIES, [{"Model": "Collaborative Filtering", "Validation": None, "Test": "cf"}]),
    (MANUAL, None, [{"Model": "Collaborative Filtering", "Validation": None, "Test": "cf"}]),
    ("# no table\n", RUN_DIRECTORIES, []),
])
def test_summary_rows(tmp_path, text, section, expected):
    (tmp_path / "SUMMARY.md").write_text(text)
    assert summary_rows(tmp_path / "SUMMARY.md", section) == expected


def test_summary_readers(tmp_path):
    """The metric reader looks columns up by name; the run readers skip '-' and runs of another database hash."""
    (tmp_path / "test").mkdir()
    (tmp_path / "test" / "SUMMARY.md").write_text(SELECTION)
    path = tmp_path / "test" / "SUMMARY.md"
    assert parse_summary_metric_value(path, "LLM", "test", "user_wise_auc") == 0.7
    assert parse_summary_metric_value(path, "LLM", "validation", "user_wise_auc") is None
    assert parse_summary_metric_value(path, "Popularity", "validation", "user_wise_auc") == 0.6
    assert parse_summary_metric_value(path, "Popularity", "test", "user_wise_mrr") is None
    assert parse_summary_metric_value(tmp_path / "missing.md", "LLM", "test", "user_wise_auc") is None
    with pytest.raises(ValueError):
        parse_summary_metric_value(path, "LLM", "train", "user_wise_auc")
    assert stats._parse_summary_md(path) == {"LLM (gpt-5)": "llm"}
