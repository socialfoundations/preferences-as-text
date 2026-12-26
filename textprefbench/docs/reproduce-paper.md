# Reproduce the paper's results

The [paper](https://arxiv.org/abs/2612.27582) runs the [full study](study.md) on the users, candidates and pool of
its own datasets, which the benchmark does not publish. Its setup is a dataset directory `D` per dataset, built
from the source data with the published profiles (the repository's
[dataset folders for the package](https://github.com/socialfoundations/preferences-as-text/blob/main/docs/paper_reproduction.md#dataset-folders-for-the-package)),
and these options:

```bash
textprefbench run --data D --linked D --backend api --model azure/gpt-5 --attempts 2 --set request.seed=123 --out S --yes
textprefbench tags --data D --linked D --items catalogue --out T
textprefbench tune grid --data D --tags T --out O --seed 123 --ties numpy-2.3.5 --cap-users table --matrix-order sorted --negatives-from catalogue --heldout-positives > fits.txt
sh fits.txt
textprefbench tune select --data D --tags T --out O --seed 123 --cap-users table --matrix-order sorted --negatives-from catalogue --heldout-positives
textprefbench tune collect --data D --out O --runs text_gpt-5=S --save results.json
```

In `D`, train holds the paper's validation users and test its test users, with the profiles GPT-5 (test) and
GPT-5 mini (train) wrote. The prompts, the grids, the CF caps (100,000 and 1,000,000 interactions), selection by
NDCG@10, five tags per item and the embedder are the package's defaults. `azure/gpt-5` needs the Azure variables of
[API endpoints](models.md#api-endpoints). `tune select` repeats the options of `tune grid`, which define the grids;
`tune collect` scores the text run with the selections' tie mode and prints AUC, NDCG@10, MRR and Recall@10 for every
row.

The outputs are not byte-identical to the paper's, because bugs were fixed since, such as the parsing that split
Amazon list fields into characters. The code of the published numbers is the git tag `paper-reproduction`:
[docs/paper_reproduction.md](https://github.com/socialfoundations/preferences-as-text/blob/main/docs/paper_reproduction.md).
