"""The stats line of scripts/results/extract_pipeline_stats.py for LLM runs of the paper and of the package."""
import extract_pipeline_stats as stats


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
