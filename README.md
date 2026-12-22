# A Description is Worth a Million Clicks

[📄 Paper](https://arxiv.org/abs/2612.27582) · [📊 Interactive figures](https://socialfoundations.github.io/preferences-as-text/) · [📦 Replication data](https://doi.org/10.5281/zenodo.25304576) · [🏆 TextPrefBench](https://socialfoundations.github.io/preferences-as-text/benchmark.html) · [🤗 Dataset](https://huggingface.co/datasets/acruz/TextPrefBench)

This companion repository contains code to rerun the paper’s experiments and reproduce its tables and figures.

We compare three ways to predict what people will read, watch or buy. Each model ranks the same 50 items per user, including 10 held-out choices, across six Amazon and Goodreads datasets.

| Representation | Model | Input |
|---|---|---|
| Interactions | Collaborative filtering (implicit ALS) | The user's history and other users' interactions |
| Categorical | Multilayer perceptron (MLP) | Tags for the user and item |
| Text | GPT-5, zero-shot | A profile written from the user's reviews and an item description |

## Reproduce the tables and figures from stored results

Download `paper-results.tar.gz` (about 166 MB) from [Zenodo](https://doi.org/10.5281/zenodo.25304576). Put it in the repository root. Use a fresh Python 3.11 environment and a filesystem that supports symbolic links. A CPU is enough. No benchmark download, source databases or API calls are needed.

```bash
python -m pip install -r requirements/paper.txt
python -m pip install --no-deps .
mkdir paper
tar -xzf paper-results.tar.gz -C paper
python notebooks/reproduce_paper.py --archive paper --output out
```

This rebuilds **Table 1 and the full appendix results table** from stored predictions, plus all 12 plot PDFs. The script compares both LaTeX tables with the paper, including all 432 scores, significance marks and labels.

| Output | File in `out/tables/` |
|---|---|
| Table 1 | `table_base_models_cf-variants.tex` |
| Full appendix table, including four ensembles | `table_all_models_cf-variants.tex` |

For a shorter run, choose one of these commands. Each needs a fresh output directory.

```bash
python notebooks/reproduce_paper.py --archive paper --output out-tables --tables
python notebooks/reproduce_paper.py --archive paper --output out-main --main
```

| Figure | What it shows | File in `out-main/figures/` |
|---|---|---|
| 1 | Ranking quality as the number of training interactions grows | `fig1.pdf` |
| 4 | How often collaborative filtering beats the text model for a user | `fig4.pdf` |
| 5 | Ensembles of text, tags and interactions | `fig5.pdf` and `fig5-wide.pdf` |

Figs. 2 and 3 are diagrams in `paper/reference/paper_figures/`. See the [reproduction guide](docs/experiments/reproduce.md) to compile both tables as a PDF. The [benchmark](https://huggingface.co/datasets/acruz/TextPrefBench) uses different candidates and tie handling.

## TextPrefBench

Predict user choices from text profiles. See the [leaderboard](https://socialfoundations.github.io/preferences-as-text/benchmark.html) and get the files from [Hugging Face](https://huggingface.co/datasets/acruz/TextPrefBench). Three example notebooks run on those files.

| Notebook | What it does |
|---|---|
| [popularity.ipynb](notebooks/examples/popularity.ipynb) | Ranks items by their number of ratings |
| [tag_overlap.ipynb](notebooks/examples/tag_overlap.ipynb) | Counts the tags shared by user and item |
| [profiles.ipynb](notebooks/examples/profiles.ipynb) | Explores profile length and tag counts |

To score an open-weight model on your own GPUs, use [`benchmark_runner/`](benchmark_runner/README.md). To add a model, follow [Update the leaderboard](docs/leaderboard.md).

## Run new experiments

| Task | Guide |
|---|---|
| Build the Amazon or Goodreads database | [Source files and filters](docs/data.md) |
| Configure paths, preview commands and run jobs | [Pipeline](docs/pipeline.md) |
| Compare models and select hyperparameters | [Table 1](docs/experiments/table1_base_models.md) |
| Vary training size or combine scores | [Figs. 1 and 4](docs/experiments/fig1_fig4_cf_scaling.md) · [Fig. 5](docs/experiments/fig5_ensembles.md) |
| Compare six language models on Movies & TV | [Supplement](docs/experiments/multi_llm.md) |

## Data, tests and license

- The [replication data](https://doi.org/10.5281/zenodo.25304576) on Zenodo holds the stored results and generated inputs. The [source datasets](docs/data.md) are Amazon Reviews 2023 and Goodreads.
- Install the package with `python -m pip install ".[tests]"` and run `python -m pytest`.
- [MIT](LICENSE) covers the code and website. The website examples use CC BY 4.0. The source datasets retain their own terms.

## Citing

If you use this in your research, please cite the [paper](https://arxiv.org/abs/2612.27582).

```bibtex
@article{cruz2026description,
  title         = {A Description is Worth a Million Clicks},
  author        = {Cruz, Andr{\'e} F. and Bjerre-Nielsen, Andreas and Kleinberg, Jon and Abebe, Rediet},
  journal       = {arXiv preprint arXiv:2612.27582},
  year          = {2026},
  eprint        = {2612.27582},
  archivePrefix = {arXiv},
  primaryClass  = {cs.IR},
  doi           = {10.48550/arXiv.2612.27582},
  url           = {https://arxiv.org/abs/2612.27582}
}
```
