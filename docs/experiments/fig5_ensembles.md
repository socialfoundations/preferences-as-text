# Fig. 5

The plot compares GPT-5 with four ensembles. Each ensemble averages its models' scores for the same user and item.

Paper results: [reproduction guide](reproduce.md). New runs: use the [Table 1](table1_base_models.md) predictions selected at one million training interactions, with no additional fitting.

```bash
python notebooks/main_paper_plots.py --combined --main-only --metric ndcg_at_10 \
    --selection-metric user_wise_ndcg_at_10 \
    --variants all-selected-models-cf-train-interactions-1M \
    --results-root "$LLMS_FOR_MD_RESULTS_DIR" --imgs-root out/plots
```

Look under `out/plots/amazon_and_goodreads_all/test/`.

| Filename ending | Layout |
|---|---|
| `all-ensembles-ndcg-at-10-stacked.test.pdf` | Two rows of three datasets |
| `all-ensembles-ndcg-at-10.test.pdf` | One row of six datasets |

Replace `--main-only` with `--paper-only` to include the cold/warm and profile-length plots.
