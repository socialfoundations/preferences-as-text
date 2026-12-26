# Multi-LLM comparison (appendix)

For the supplementary plot, use the [archived win rates](reproduce.md).

## New runs

Repeat [steps 0 to 4](../pipeline.md#job-order) for Movies & TV. Start with `scripts/jobs/amazon_Movies_TV_gpt-5/`. Set `model` in the profile and text-model jobs and give each model its own dataset directories, run folders and MLP pair folder (`dataset_dir`, `out`, `profiles_from`, `run_dir`, and the step-1.5 `output_path` with the folder of the MLP jobs' `train_pairs`): a directory holds one set of profiles, a run folder the answers of one model, and a pair folder the pairs of one set of tags. Each model needs a separate results directory.

| LLM | Tree | `model` |
|---|---|---|
| GPT-5 | `amazon_Movies_TV_gpt-5` | `azure/gpt-5` |
| GPT-6.1-sol | `amazon_Movies_TV_gpt-6` | `bifrost/gpt-6.1-sol` |
| GPT-6-astra | `amazon_Movies_TV_gpt-6-astra` | `bifrost/gpt-6-astra` |
| Claude Opus 5.5 | `amazon_Movies_TV_claude-opus-5-5` | `bifrost/claude-opus-5-5` |
| GPT-6-luna | `amazon_Movies_TV_gpt-6-luna` | `bifrost/gpt-6-luna` |
| GPT-5-mini | `amazon_Movies_TV_gpt-5-mini` | `bifrost/gpt-5-mini` |

- GPT-6-luna and GPT-5-mini share the CF sweep of GPT-6.1-sol. This holds only while their datasets have the same
  candidates: a user without a profile in one tree changes the draws of the users after it. The summary scripts stop
  when a user has other candidates, or the same in another row order, in any two of the runs they compare; then run
  the CF and popularity jobs in that model's tree and set it as the CF tree in `MODELS`
  (`scripts/analysis/multi_llm_winrate_figures.py`).
- Profile generation and scoring incur API charges. Check your provider's prices first.

Supported models; other LiteLLM providers are refused, so reach them through an OpenAI-compatible gateway
([API endpoints](../../textprefbench/docs/models.md#api-endpoints)):

| Prefix | Variables |
|---|---|
| `bifrost/<model>` (an OpenAI-compatible gateway) | `BIFROST_API_BASE`, `BIFROST_KEY` |
| `openai/<model>` | `OPENAI_API_KEY` |
| `azure/<deployment>` | `AZURE_API_KEY`, `AZURE_API_BASE`, `AZURE_API_VERSION` |

## Summaries

Run [model selection](../pipeline.md#selection) for each tree. For the 10M comparison, also select the 10M configuration in each tree with a CF sweep. Run this from the repository root with `ds` set to the tree name.

```bash
variant=all-selected-models
if [ "$ds" = amazon_Movies_TV_gpt-5 ]; then variant=all-selected-models-cf-full-train; fi
python scripts/results/summarize_best_results.py \
    --results-dir "$LLMS_FOR_MD_RESULTS_DIR/$ds" \
    --selection-metric user_wise_ndcg_at_10 --update-symlinks \
    --symlinks-dir "$variant" \
    --config-filter "CollaborativeFilteringClassifier:n_train_interactions=10000000"
```

Generate the summaries from these selections. GPT-5 mini and GPT-6 Luna use the CF and popularity results of their CF tree in `MODELS`.

```bash
python scripts/analysis/multi_llm_winrate_figures.py llm
python scripts/analysis/multi_llm_metrics.py --split test
python scripts/analysis/multi_llm_winrate_inputs.py
```

Use `--results-root` for the GPT-5 results, `--multi-llm-results-root` for other models and `--out-dir` for outputs.
