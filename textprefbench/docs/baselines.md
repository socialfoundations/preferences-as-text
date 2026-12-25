# Baselines

`textprefbench baselines` scores the reference methods of the leaderboard and prints NDCG@10, AUC and MRR per method
and dataset. `--check` compares them with the published rows instead.

```bash
textprefbench download --include baselines
textprefbench baselines                               # the methods read from files, test split
textprefbench baselines als popularity --split train --save results.json --export scores/
textprefbench baselines --check                       # exit 1 if a method differs
textprefbench baselines --check --matched             # the first 100 sampled test users (the leaderboard's GPT-6 rows)
textprefbench baselines --list
```

## Methods

| Key | Scores | Reads |
|---|---|---|
| `random` | all candidates tied: the expected value over random orders | candidates |
| `popularity` | the item's number of ratings by pool users | `items` |
| `tag_overlap` | tags shared by the user's profile and the item, in the user's split vocabulary | `profiles`, `item_tags` |
| `als`, `als_alpha40` | the shipped ALS factors (100 factors, alpha 1 or 40) | `weights/` |
| `categorical_mlp` | the published MLP predictions; `--refit` fits the MLP on the tag features | `predictions/<dataset>/mlp.parquet` |
| `text_gpt-6-luna`, `text_gpt-6-luna_hub`, `text_gpt-6.3-astra_hub` | the published GPT-6 predictions (100 test users) | `predictions/` |
| `clicks_1m` | tuned ALS fitted on about one million pool clicks, with each user's profile items folded in | `--linked` |
| `item_als`, `item_als_alpha40` | ALS on pooled item pairs and the benchmark histories (no reference row) | `cooccurrences`, `history` |
| `text_<name>` | a saved run, `--runs text_<name>=DIR` | the run folder |

Without method names, `baselines` scores the methods read from files, `clicks_1m` when `--linked` is given, and the
runs of `--runs`, and skips (with the reason) any whose inputs are missing; a named method that cannot be scored is
an error. `--check` without names checks every method, the item ALS fits too, and the open-weight rows. The fits
need the extra `baselines` ([install](../README.md#install)), and `clicks_1m` needs a full rebuild (`textprefbench
link rebuild`). `--threads` sets the threads of the ALS fits (it changes the speed, not the scores), `--seed` the
seed of every fit.

The GPT-6 rows are means over 100 test users, the other rows over the whole split; the tables mark a mean over fewer
users than the rest of its column, such as `0.6793 (100 users)`. `--matched` scores every method on those 100 users.

The baselines use the published settings; `textprefbench tune` tunes CF and the MLP, and `textprefbench tags` tags
items from own profiles ([full study](study.md)).

`--save FILE` adds the summaries to a JSON file in the shape of `reference_results.json`, with the settings of each
fit or run, one per dataset. A split whose settings differ from those of the split already saved goes to another file:
the MLP refitted on each split (refused before the fit) and a run's splits (the settings hold per-split counts).
`--export DIR` writes the scores, `<DIR>/<method>/<split>/<dataset>.parquet`, which `textprefbench evaluate` reads;
in a clone of the repository `DIR` must be a folder git ignores (the files are readable by you alone). Two of these
files that a link makes one are refused before scoring. With `--matched` the scores go to
`<DIR>/<method>/test-matched/`, and `--save` refuses a file that holds the method's rows of all users (or
`textprefbench tune collect` rows): save matched rows to their own file, as the benchmark keeps
`matched_results.json`.

## Checks

`--check` compares each method with its row in `reference_results.json` (with `--matched`, `matched_results.json`), on
the splits the row has, and prints one line per method, dataset and split, then one line per skipped method and
reason:

| Status | Meaning |
|---|---|
| `exact` | the summary (means, intervals and number of users) equals the published one |
| `within` | a refit whose means are all within the tolerance of the published ones |
| `differs` | neither, or inputs that contradict the benchmark; the command exits with 1 |
| `reported` | no published row (item ALS) |
| `skipped` | an optional input is missing: the baselines part, a link output, a run folder or the extra |

Scores read from files reproduce the published rows exactly on any platform. The refits (`clicks_1m`, and
`categorical_mlp --refit`) are exact on the platform the rows were made on: Python 3.11, NumPy 2.3.5, scikit-learn
1.8.0 and implicit 0.7.2 with OpenBLAS, on an AMD EPYC 7662 CPU. Elsewhere they can differ slightly (`clicks_1m`
with the same software on an Intel CPU: in the third to sixth decimal), because OpenBLAS picks other kernels there
(AVX-512 instead of AVX2); the fits run BLAS on one thread, so the machine's thread settings do not matter. The
tolerance is 0.002 for the MLP and 0.003 for `clicks_1m`. The MLP fits on one thread, as the published one; six fits
on the full datasets can take hours.

The open-weight rows (`text_*` keys from runs of the open-weight models) are checked when you pass their run folders
with `--runs`, and skipped otherwise: the download does not include those folders, so these skips are expected.
