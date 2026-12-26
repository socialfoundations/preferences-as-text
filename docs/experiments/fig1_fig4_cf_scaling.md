# Figs. 1 and 4

Figure 1 compares collaborative filtering (CF) with GPT-5 as training size grows. Figure 4 shows the fraction of users for whom CF scores higher, counting ties as half a win.

Paper results: [reproduction guide](reproduce.md). New runs: complete [steps 0 to 2](../pipeline.md#job-order), then run these jobs on each dataset.

| Split | Job files | Purpose |
|---|---|---|
| Validation | Both `3-*CF_grid-search*` files | Select by NDCG@10 at each training size |
| Test | Both `4-*CF_grid-search*` files and `4-*LLM-gpt-5_test.json` | Compare selected CF fits with text predictions |

Each grid has 154 configurations at each of nine interaction caps, from 1,000 to 10 million. The plotting script selects directly from the validation runs.

```bash
python notebooks/plot_cf_scaling_curve.py --paper-hero --win-rate-grid \
    --x-axis-mode interactions --splits test \
    --metric user_wise_ndcg_at_10 --selection-metric user_wise_ndcg_at_10 \
    --results-root "$LLMS_FOR_MD_RESULTS_DIR" --imgs-root out/plots
```

Look for `cf_scaling_hero_*.pdf` and `cf_winrate_grid_*.pdf` in `out/plots/amazon_and_goodreads_all/test/`.

To estimate where the curves cross, run

```bash
python scripts/analysis/compute_cf_llm_intersection_points.py \
    --results-root "$LLMS_FOR_MD_RESULTS_DIR" --output out/crossovers.md
```
