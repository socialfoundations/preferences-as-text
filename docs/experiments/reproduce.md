# Reproduce the results tables and figures

Download `paper-results.tar.gz` from [Zenodo](https://doi.org/10.5281/zenodo.25304576) and follow the [installation and extraction steps](../../README.md#reproduce-the-tables-and-figures-from-stored-results). Run commands from the repository root. Use `tar` on a filesystem that supports symbolic links.

| To generate | Command |
|---|---|
| Table 1 and the full appendix results table | `python notebooks/reproduce_paper.py --archive paper --output out-tables --tables` |
| Figs. 1, 4 and 5 | `python notebooks/reproduce_paper.py --archive paper --output out-main --main` |
| Main and supplementary plots, Table 1 and the full results table | `python notebooks/reproduce_paper.py --archive paper --output out` |

Allow several minutes on CPU. Add `--jobs 4` to run up to four scripts at once. Choose a new output directory for each run.

## Results tables

The [table script](../../notebooks/build_ensemble_tables.py) recomputes per-user metrics from the selected test predictions and averages model scores to form each ensemble. It computes the means and paired Wilcoxon tests on users shared by the rows of each table. Reference files are read only for verification.

| LaTeX file in `tables/` | Contents |
|---|---|
| `table_base_models_cf-variants.tex` | Table 1, seven rows per dataset |
| `table_all_models_cf-variants.tex` | Full appendix results, eleven rows per dataset |

Each file contains a `tabular` block for use with `booktabs` and `multirow`. The paper supplies captions and table numbers. To view both on one page, install a LaTeX distribution with pdfLaTeX and run this after the tables-only command.

```bash
(cd out-tables/tables && pdflatex -halt-on-error ../../notebooks/results_tables.tex)
```

Open `out-tables/tables/results_tables.pdf`.

## Plot files

- `figures/` contains the generated PDFs. The full run keeps the paper's filenames for comparison.
- `plots/` holds intermediate files. The original PDFs and tables in `paper/reference/` are used for comparison.

| Output | Input in `paper/` | Script |
|---|---|---|
| Figs. 1 and 4 | Validation and test metrics, selected predictions | [CF scaling](../../notebooks/plot_cf_scaling_curve.py) |
| Fig. 5, cold and warm cohorts, profile length | Test predictions at 1M training interactions | [Model comparisons](../../notebooks/main_paper_plots.py) |
| Table 1 and the full results table | Test predictions at 100K and 1M, including default CF fits | [Results tables](../../notebooks/build_ensemble_tables.py) |
| Popularity by profile length | `figure_inputs/validation_popularity.csv` | [Supplement](../../notebooks/plot_supplement.py) |
| Movies & TV win rates | `figure_inputs/movies_tv_win_rates.csv` | [Supplement](../../notebooks/plot_supplement.py) |
| CF tuning heatmaps | Validation NDCG@10 at the 10M cap | [Supplement](../../notebooks/plot_supplement.py) |

## Checks

- The script compares both LaTeX tables with the references, including all 432 scores, model labels and significance marks. The rankings use a portable implementation of the original NumPy 2.3.5 AVX2 tie order. Keep the archived row order.
- It reports a match or difference for each plot PDF after ignoring creation times.
- Missing outputs or table differences cause a nonzero exit.
- `--ties average` ranks tied scores by their expected value over all orders, as the benchmark does, and prints how
  many of the 432 cells still match. Runs whose predictions the archive does not hold keep their stored means, which
  use the paper's order. This mode never fails on a difference.

For tied MRR and recall scores, the tables reverse an ascending sort. The win-rate plots sort negated scores. These conventions preserve the published results.

Use the [reference versions](../../requirements/paper.txt) and preserve the archive's file order and symbolic links. On Linux, verify the extracted files with `(cd paper && sha256sum --quiet -c paper-results.sha256)`.
