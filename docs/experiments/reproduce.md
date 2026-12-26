# Reproduce the results tables and figures

Download `paper-results.tar.gz` from [Zenodo](https://doi.org/10.5281/zenodo.25304576) and follow the [installation and extraction steps](../../README.md#reproduce-the-tables-and-figures-from-stored-results). Run commands from the repository root. Use `tar` on a filesystem that supports symbolic links.

| To generate | Command |
|---|---|
| Table 1 and the full appendix results table | `python notebooks/reproduce_paper.py --archive paper --output out-tables --tables` |
| Figs. 1, 4 and 5 | `python notebooks/reproduce_paper.py --archive paper --output out-main --main` |
| Main and supplementary plots, Table 1 and the full results table | `python notebooks/reproduce_paper.py --archive paper --output out` |

Allow several minutes on CPU. Add `--jobs 4` to run up to four scripts at once. Choose a new output directory for each run. Figs. 2 and 3 are diagrams in `paper/reference/paper_figures/`.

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

- `figures/` contains the generated PDFs: `fig1.pdf`, `fig4.pdf`, `fig5.pdf` and `fig5-wide.pdf` with `--main`; the full run
  keeps the paper's filenames for comparison.
- `plots/` holds intermediate files. The original PDFs and tables in `paper/reference/` are used for comparison.

| Output | Input in `paper/` | Script |
|---|---|---|
| Fig. 1 (ranking quality as the number of training interactions grows) and Fig. 4 (how often collaborative filtering beats the text model for a user) | Validation and test metrics, selected predictions | [CF scaling](../../notebooks/plot_cf_scaling_curve.py) |
| Fig. 5 (ensembles of text, tags and interactions), cold and warm cohorts, profile length | Test predictions at 1M training interactions | [Model comparisons](../../notebooks/main_paper_plots.py) |
| Table 1 and the full results table | Test predictions at 100K and 1M, including default CF fits | [Results tables](../../notebooks/build_ensemble_tables.py) |
| Popularity by profile length | `figure_inputs/validation_popularity.csv` | [Supplement](../../notebooks/plot_supplement.py) |
| Movies & TV win rates | `figure_inputs/movies_tv_win_rates.csv` | [Supplement](../../notebooks/plot_supplement.py) |
| CF tuning heatmaps | Validation NDCG@10 at the 10M cap | [Supplement](../../notebooks/plot_supplement.py) |

## Checks

- The script compares both LaTeX tables with the paper's: Table 1 (168 cells) and the full appendix table (264
  cells), every score, significance mark and label, and the LaTeX. Keep the archived row order: the rankings replay
  the original tie order ([order of tied scores](../paper_reproduction.md#order-of-tied-scores)). `--ties average`
  instead ranks tied scores as the benchmark does (independent of the row order), prints how many cells still match
  and never fails on a difference.
- It compares the 12 plot PDFs byte for byte after masking their creation times.
- Missing outputs or table differences cause a nonzero exit.

Use the [reference versions](../../requirements/paper.txt) and preserve the archive's file order and symbolic links. On Linux, verify the extracted files with `(cd paper && sha256sum --quiet -c paper-results.sha256)`.
