# Update the TextPrefBench leaderboard

The [leaderboard](https://socialfoundations.github.io/preferences-as-text/benchmark.html) is built from data. A new model needs no HTML changes.

## Add a model

1. **Get its results** as JSON in the schema of the benchmark's [`reference_results.json`](https://huggingface.co/datasets/acruz/TextPrefBench/blob/main/reference_results.json), with `test` scores for all six datasets. If the run covers only part of the test set, include `settings.n_pairs`, the number of scored pairs per dataset. The cost per recommendation is worked out from it, and the hover card states the share of the test set. Also say so in a `footnote`.

   The [`textprefbench`](../textprefbench/README.md) package scores open-weight models on your own GPUs
   (`textprefbench run`). After a complete run, write the file with:

   ```python
   import json
   from pathlib import Path

   import textprefbench
   from textprefbench.llm import results

   entry = results.leaderboard_entry(textprefbench.load(), Path("runs/my-model"))
   json.dump({"text_my-model": entry}, open("new_model.json", "w"), indent=1)
   ```

   The entry holds the run's settings (model, revision, sampling, attempts, requests, token counts) and its `test`
   scores. For a run on a local folder of weights, pass the weights' commit as `revision=`. For `cost_usd`, use the
   entry's `settings.tokens` (`input` and `output`, summed over every request of the run's pairs, retries and
   reasoning included).

2. **Add an entry** to `methods` in [`textprefbench_methods.json`](../scripts/tools/textprefbench_methods.json). Use the same `key` as in the results file. One row per model.

   | Field | Value |
   |---|---|
   | `name` | Short name on the chart and in the table |
   | `hf_id` | For open weights, the exact Hugging Face repository. Shown at the top of the hover card, so `name` can be short. Only models with an `hf_id` are ranked; without one, a model is listed as proprietary |
   | `params_b` | Total parameters in billions as the developer states them, shown in grey behind the name. Leave it out if they are not published |
   | `kind` | `llm` (in colour) or `baseline` (striped, never ranked) |
   | `maker` | For an LLM, its key in [`logos.js`](../site/js/logos.js) |
   | `active_b` | Active parameters in billions: a number, or a range such as `"8 to 16"`. On the hover card, as are the next three |
   | `released` | Release date, as `YYYY-MM-DD` |
   | `precision` | Precision of the weights that were run, such as `BF16`, or `NVFP4 (experts)` if only the experts have it |
   | `reasoning` | Reasoning effort of the run, with `(default)` if it is the developer's default |
   | `description` | Only for a baseline: one or two short sentences for the hover card |
   | `footnote` | Only for an unusual run, such as a subsample or more than five attempts. Shown under **Leaderboard details** below the table |
   | `cost_usd` | Cost of the run as scored, or `null`: its tokens at the public list price of the model developer's own API. If the developer has no price, the median of the model's paid hosts on OpenRouter. Count every request, retries included. Reasoning counts as output. No discount for cached input. Do not round it: the build rounds at the end |
   | `cost_off_peak_usd` | Only if the developer has a cheaper off-peak price: the same run at that price. Shown on hover, focus and tap |
   | `cost_note` | The price per 1M tokens, whose it is and anything unusual about it. Shown with the cost on hover, focus and tap. Without a `cost_usd`, the reason why there is no price |

3. **Rebuild.** Pass every results file, because each build starts from scratch.

   ```bash
   python scripts/tools/build_site_data.py --results reference_results.json --results new_model.json
   ```

4. **Preview** with `python3 -m http.server 8000 -d site`, then commit `site/data/leaderboard.json` and `site/data/paperfigs-data.js` with the methods file.

## Updates itself

- Six-dataset means and confidence intervals. The interval of the mean treats the six datasets as independent. About 130 people are in more than one, so it is slightly too narrow: by less than 0.0001 for the open-weight models
- Bars, ranks and the order of rows, on both the benchmark page and the landing page
- Cost per 1,000 recommendations, so a run on a subsample compares with a full run
- The rank correlation between datasets and run footnotes under **Leaderboard details**
- The button below the table, which shows the ranked models after the tenth. Proprietary models and baselines are always listed

## Check by hand

- [ ] **Logo.** A maker missing from `logos.js` gets a badge with its first letter. Add its logo and colour there, from the developer's own site if possible, and its source and terms to [`logos.md`](../site/js/logos.md).
- [ ] **Footnotes.** Remove a model's `footnote` when its full run replaces a subsample, as for GPT-6 Luna.
- [ ] **Retries.** Open **Leaderboard details** below the table and check that the retry policy for open-weight models holds for the new model.
- [ ] **Scope.** The ranked models are state-of-the-art, open-weight and above 90B parameters. Check that this holds for a new model. The line above the table, set in `leaderboard.js`, leaves out the size limit to keep it simple.
- [ ] **Rank correlation.** Read the sentence again. It covers the language models, proprietary ones included.
- [ ] **Baseline text.** If a baseline is refitted, update its `description`, and the paragraph on baselines under **Leaderboard details** in `benchmark.html`.
- [ ] **1M Clicks (CF).** Its scores are the `clicks_1m` entry of `reference_results.json`. Versions of that file without the entry stop the build with "No results for 'clicks_1m'". In that case, pass the results as one more `--results` file. To get them, rebuild the pool interactions with `textprefbench link rebuild all --raw sources --out full --download` ([linking](../textprefbench/docs/linking.md)), then run `textprefbench baselines clicks_1m --linked full --save clicks_1m.json`, which writes the schema above.
- [ ] **Datasets.** If the test set changes, update `test_pairs` in the methods file, and the dataset table and the line above it in `benchmark.html`.
- [ ] **Hugging Face.** Keep `reference_results.json`, `BASELINES.md` and the dataset card in line with the page.
- [ ] **Layout.** Look at the chart on a phone and in dark mode, especially with long model names.
