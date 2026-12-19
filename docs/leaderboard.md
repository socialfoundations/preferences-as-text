# Update the TextPrefBench leaderboard

The [leaderboard](https://socialfoundations.github.io/preferences-as-text/benchmark.html) is built from data. A new model needs no HTML changes.

## Add a model

1. **Get its results** as JSON in the schema of the benchmark's [`reference_results.json`](https://huggingface.co/datasets/acruz/TextPrefBench/blob/main/reference_results.json), with `test` scores for all six datasets. If the run covers only part of the test set, include `settings.n_pairs`, the number of scored pairs per dataset. The cost per recommendation is worked out from it, and the page marks the row with a star and gives it no rank.

   [`benchmark_runner/`](../benchmark_runner/README.md) scores open-weight models on your own GPUs. After a run, write the file with:

   ```bash
   prefs-bench evaluate --data benchmark --out runs/my-model --save metrics.json
   python - <<'EOF'
   import json
   metrics = json.load(open("metrics.json"))
   entry = {"settings": {"n_pairs": {name: row["n_pairs"] for name, row in metrics.items()}},
            "results": {name: {"test": row} for name, row in metrics.items()}}
   json.dump({"text_my-model": entry}, open("new_model.json", "w"), indent=1)
   EOF
   ```

   The token counts for `cost_usd` are in the `answers.jsonl` files of the run: `prompt_tokens` and `output_tokens`, which include reasoning and retries.

2. **Add an entry** to `methods` in [`textprefbench_methods.json`](../scripts/tools/textprefbench_methods.json). Use the same `key` as in the results file. One row per model.

   | Field | Value |
   |---|---|
   | `name`, `subtitle` | Name on the chart, and the short line below it in the table. Say whether the weights are open and whether the model is zero-shot |
   | `hf_id` | For open weights, the exact Hugging Face repository. Shown at the top of the hover card, so `name` can be short |
   | `kind` | `llm` (ranked if it ran on the full test set, in colour) or `baseline` (unranked, striped) |
   | `maker` | For an LLM, its key in [`logos.js`](../site/js/logos.js) |
   | `description`, `details` | Text and extra rows of the hover card |
   | `footnote` | Only for an unusual run, such as a subsample. It also appears in the grey note below the table |
   | `cost_usd` | Cost of the run as scored, or `null`: its tokens at the public list price of the model developer's own API. If the developer has no price, the median of the model's paid hosts on OpenRouter. Count every request, retries included. Reasoning counts as output. No discount for cached input. Do not round it: the build rounds at the end |
   | `cost_off_peak_usd` | Only if the developer has a cheaper off-peak price: the same run at that price. Shown on hover, focus and tap |
   | `cost_note` | The price used and anything unusual about it, shown with the cost and on the model's hover card. Without a `cost_usd`, the reason why there is no price |

3. **Rebuild.** Pass every results file, because each build starts from scratch.

   ```bash
   python scripts/tools/build_site_data.py --results reference_results.json --results new_model.json
   ```

4. **Preview** with `python3 -m http.server 8000 -d site`, then commit `site/data/leaderboard.json` and `site/data/paperfigs-data.js` with the methods file.

## Updates itself

- Six-dataset means and confidence intervals. The interval of the mean treats the six datasets as independent. About 130 people are in more than one, so it is slightly too narrow: by less than 0.0001 for the open-weight models
- Bars, ranks and the order of rows, on both the benchmark page and the landing page
- Cost per 1,000 recommendations, so a run on a subsample compares with a full run
- The rank correlation between datasets, in the grey note below the table
- The footnotes in that note
- The star of a run on part of the test set

## Check by hand

- [ ] **Logo.** A maker missing from `logos.js` gets a badge with its first letter. Add its logo and colour there, from the developer's own site if possible, and its source and terms to [`logos.md`](../site/js/logos.md).
- [ ] **Footnotes.** Remove a model's `footnote` when its full run replaces a subsample, as for GPT-6 Luna. The star and the missing rank follow `settings.n_pairs` by themselves.
- [ ] **Retries.** The grey note says how open-weight models were retried. Check that it holds for a new model.
- [ ] **Rank correlation.** Read the sentence again. It covers every row, baselines included, and is coarse with few rows.
- [ ] **Baseline text.** If a baseline is refitted, update its `description` and `details`.
- [ ] **1M Clicks (CF).** Its scores are the `clicks_1m` entry of `reference_results.json`. Versions of that file without the entry stop the build with "No results for 'clicks_1m'". In that case, pass the results as one more `--results` file. To get them, run `python examples/interactions_als.py --max-interactions 1000000 --seed 0 --out clicks_1m.json` in a [full local copy](https://huggingface.co/datasets/acruz/TextPrefBench/blob/main/LINKING.md#rebuild-the-full-benchmark) of the benchmark, then move each dataset's `metrics` to `results` in the schema above.
- [ ] **Datasets.** If the test set changes, update `test_pairs` in the methods file, and the dataset table and the line above it in `benchmark.html`.
- [ ] **Hugging Face.** Keep `reference_results.json`, `BASELINES.md` and the dataset card in line with the page.
- [ ] **Layout.** Look at the chart on a phone and in dark mode, especially with long model names.
