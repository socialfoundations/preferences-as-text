# Table 1 and the full results table

After [extracting the paper results](../../README.md#reproduce-the-tables-and-figures-from-stored-results), run

```bash
python notebooks/reproduce_paper.py --archive paper --output out-tables --tables
```

See the [PDF instructions](reproduce.md#results-tables) to view both tables on one page.

## From new model fits

Follow the [pipeline](../pipeline.md) on all six datasets.

| Step | Jobs |
|---|---|
| 0 to 2 | Build splits, generate profiles and tags, prepare training pairs |
| 3 | Run the baselines and tune collaborative filtering (CF) and the tag MLP on validation users |
| 4 | Evaluate the same model families on test users, plus default CF and GPT-5 |
| [Selection](../pipeline.md#selection) | Create links at 100K and 1M training interactions |

The tables require only those two CF training sizes. [Figs. 1 and 4](fig1_fig4_cf_scaling.md) use the full sweep.

```bash
python notebooks/build_ensemble_tables.py \
    --results-root "$LLMS_FOR_MD_RESULTS_DIR" --output-dir out-tables/tables
```

| File in `out-tables/tables/` | Rows |
|---|---|
| `table_base_models_cf-variants.tex` | Text, Categorical, Interactions at two sizes with tuned and default settings, Popularity |
| `table_all_models_cf-variants.tex` | The same rows plus four [ensembles](fig5_ensembles.md) |

Scores are user averages of NDCG@10, MRR, AUC and Recall@10. Bold marks the best model and statistical ties (paired Wilcoxon test, p > 0.05). The full table also underlines the best base model and statistical ties unless they are already bold.
