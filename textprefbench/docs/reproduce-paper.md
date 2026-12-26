# Reproduce the paper's results

The [paper](https://arxiv.org/abs/2612.27582) runs the [full study](study.md) on the benchmark's users and
published profiles, with its own candidate lists, held-out interactions, catalogue and train-cap draws, which the
benchmark does not publish. Its setup is a dataset directory `D` per dataset that holds them, built from the source
data by the repository's scripts, which need the repository installed
([dataset folders for the package](https://github.com/socialfoundations/preferences-as-text/blob/main/docs/paper_reproduction.md#dataset-folders-for-the-package)),
and these commands, from the root of a clone:

```bash
pip install "./textprefbench[api,tags,baselines]"
TUNE="--data D --tags runs/T --out runs/O --seed 123 \
    --cap-users table --matrix-order sorted --negatives-from catalogue --heldout-positives \
    --exclude-from-negatives interactions --shuffle-pairs"
textprefbench run --data D --linked D --backend api --model azure/gpt-5 --attempts 2 --set request.seed=123 \
    --out runs/S --yes
textprefbench tags --data D --linked D --items catalogue --out runs/T
textprefbench tune grid $TUNE --ties numpy-2.3.5 > runs/fits.txt
sh runs/fits.txt                                                        # one job per line on a cluster
textprefbench tune select $TUNE
textprefbench tune collect --data D --out runs/O --runs text_gpt-5=runs/S --save runs/results.json
```

In `D`, train holds the paper's validation users and test its test users, with the published profiles (GPT-5 for
test, GPT-5 mini for train). The prompts, the grids, the CF caps (100,000 and 1,000,000 interactions), selection by
NDCG@10, five tags per item and the embedder are the package's defaults. `azure/gpt-5` needs the Azure variables of
[API endpoints](models.md#api-endpoints).

| Step | Work per dataset |
|---|---|
| `run` | about 50,000 test pairs: up to about 100,000 GPT-5 requests with `--attempts 2`, at most about 200,000 calls (a request that fails in transport is sent once more); `--max-requests N` caps the calls |
| `tags --items catalogue` | every catalogue item (166,869 in goodreads_history_biography): 2.4 hours on one A100 with Qwen3-Embedding-0.6B, longer with the default 8B embedder; a progress line every 8,150 items |
| `sh runs/fits.txt` | 472 fits: 308 CF (up to 1,000 factors on 1,000,000 interactions), 160 one-thread MLP, 4 more ([costs](study.md#costs)) |

`--exclude-from-negatives interactions --shuffle-pairs` draw the MLP's training pairs as the paper did: a negative
can be one of the user's candidates, which the package's default never draws.

`runs/results.json` holds the eight individual methods of each dataset: CF tuned and with default settings at each
cap, popularity, tag overlap, the categorical MLP and GPT-5. The paper's tables (with the ensembles and the significance
marks) and figures are made from its stored results:
[Reproduce the results tables and figures](https://github.com/socialfoundations/preferences-as-text/blob/main/docs/experiments/reproduce.md).

The outputs are not byte-identical to the paper's, because bugs were fixed since, such as the parsing that split
Amazon list fields into characters. The code of the published numbers is the git tag `paper-reproduction`:
[docs/paper_reproduction.md](https://github.com/socialfoundations/preferences-as-text/blob/main/docs/paper_reproduction.md).

## Citation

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
