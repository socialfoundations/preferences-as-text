# Run new experiments

For the published figures, use the [stored results](experiments/reproduce.md). The steps below build the paper's
datasets from the [source databases](data.md) and train and evaluate the models on them. For the code that produced
the published numbers, see [exact paper reproduction](paper_reproduction.md).

## Setup

Run from the repository root in a fresh Python 3.11 environment. The light install covers collaborative filtering,
the MLP and plotting; the full install adds language models and item embeddings. Both install `textprefbench` from
its folder.

```bash
python -m pip install -r requirements/light.txt   # or requirements/full.txt
export LLMS_FOR_MD_DB_DIR="$PWD/databases"
export LLMS_FOR_MD_DATA_DIR="$PWD/data"
export LLMS_FOR_MD_RESULTS_DIR="$PWD/results"
```

Build the [databases](data.md) in the first directory; the other two hold generated inputs and model outputs. For
other paths and provider credentials, see [site.example.env](../site.example.env); the job launcher also reads `.env`.
Keep credentials out of Git.
Dataset directories, run folders, results and training pairs hold source user ids, profiles, model requests or paths:
in a clone of the repository the scripts write them only to folders git ignores (such as these three). Before loading
a source or model or sending a request, they refuse other folders of a clone and links leading out, and they make new
folders (the launcher's too) and files private to you.

## Dataset directories

Every step after the split reads a dataset directory: the tables of one dataset in the layout of the benchmark, with
a `MANIFEST.json` of their checksums, so it opens as a `textprefbench.Benchmark`. `scripts/build_dataset.py` writes
it from a source database with the paper's protocol (`llms_for_md.protocol`): the user split, the candidates (10
held-out items and 40 popularity-weighted negatives per user), the users' profile interactions and profiler inputs,
the pool of users who are never evaluated, the items and their texts (`item_text`, and `item_metadata` with the
concise text the Amazon item tags embed).
Two tables are for the paper's models only: `catalogue` (every item of the source with its popularity: the pool of
the MLP's training negatives) and `heldout` (every interaction held out of a user's profile: positives of the MLP's
pairs for the test split, never drawn as negatives). The split `train` holds the paper's validation users, `test` its
test users. Collaborative filtering trains on the pool and uses each evaluation user's profile interactions to fit
their user factors.

The profile and tag steps add their tables (`profiles`, `item_tags`) to the directory. A table that exists is never
overwritten: to change one, build a new directory. Both steps check this before their first request or model load,
and refuse a file in the place of the table, its user_order or the directory's lock that cannot be such a file; a
profile test run (`--max-users`) writes no table.

## Preview a job

Choose a folder under [scripts/jobs](../scripts/jobs). This example prints the command that checks the Goodreads
History split.

```bash
ds=goodreads_history-and-biography_gpt-5
python scripts/submit_htcondor_jobs.py --dry-run \
    --job-file "scripts/jobs/$ds/0-print-eval-data-split-stats.json" \
    --root-results-dir "$LLMS_FOR_MD_RESULTS_DIR/$ds/step0"
```

- Run the printed commands locally or with your scheduler. Omitting `--dry-run` submits to HTCondor and requires its
  Python bindings.
- Each JSON file can expand to many commands. Check the command count and API costs first.
- Jobs with `--use-tmp-dir` copy the database to the temporary folder (`TMPDIR`). Allow enough space for the copy.
  Jobs on one machine share the copy of a database path. It is copied again when the database's size,
  modification time, inode or change time differ from those recorded with the copy. A database modified in the
  3 seconds before it was copied is copied again by every job, since a second change within its timestamps'
  resolution would go unseen. Add `--refresh-tmp-copy` to copy it again in any case.

## Job order

```mermaid
flowchart TD
    db[("source database")] --> s0["0: build_dataset.py<br/>data/datasets/profiling/"]
    s0 --> s1["1: generate_profiles.py<br/>profiles and user tags (paid API calls)"]
    s1 --> s11["1.1: build_dataset.py --profiles-from<br/>data/datasets/, --train-cap pools, --catalogue-texts"]
    s11 --> s15["1.5: generate_train_tabular_pairs.py<br/>MLP training pairs"]
    s11 --> s2["2: generate_item_tags.py --catalogue<br/>item tags (GPU)"]
    s15 & s2 --> s3["3: run_eval.py on validation"] & s4["4: run_eval.py on test"]
    s3 & s4 --> sel["selection"] --> out["tables and figures"]
    imp["import_paper_profiles.py<br/>instead of steps 1 and 2"] -.-> s0 & s11
```

Repeat the preview with the relevant JSON filename. Use `$LLMS_FOR_MD_RESULTS_DIR/$ds/validation` for step 3 and
`$LLMS_FOR_MD_RESULTS_DIR/$ds/test` for step 4.

| Step | Job filename | Output |
|---|---|---|
| 0 | `0-build-dataset.json` | Dataset directory under `data/datasets/profiling/` for the profile step |
| 0 | `0-print-eval-data-split-stats.json` | Split sizes (optional) |
| 1 | `1-generate-user-profiles_*` | Profiles and user tags of each split (paid API calls) |
| 1.1 | `1.1-build-dataset-profiled-users.json` | Dataset directory under `data/datasets/` for every later step, with the texts of every catalogue item (`--catalogue-texts`, for step 2's `--catalogue`) |
| 1.5 | `1.5-*` | Positive and negative MLP training pairs, without the evaluated users' candidates as negatives (`--exclude-eval-candidates`; the step-3 and step-4 MLP jobs train on these). For the pairs of the paper's Table 1, see [MLP training pairs](paper_reproduction.md#mlp-training-pairs) |
| 2 | `2-generate-item-tags.json` | Item tags of both splits (GPU) for every catalogue item (`--catalogue`; the MLP's training pairs draw from the catalogue): the 5 most similar profile tags per item, from the item text with five reviews (Goodreads) or the concise text with three (Amazon), as in the paper |
| 2 | `2-cluster_*` | Tag clusters (an ablation; no reported model uses them) |
| 3 | `3-*` | Validation predictions and metrics |
| 4 | `4-*` | Test predictions and metrics |

The paper drew candidates only for users with a profile, so step 1.1 builds the directory again for the users the
profile step covered and copies their profiles. It refuses a first directory built with other arguments (its
profiler inputs must equal the new build's) or without the profiles of both splits. It also writes the pool users of
each training-size cap of the CF ablation (`--train-cap`), which the evaluation jobs read with
`--n-train-interactions`. `scripts/import_paper_profiles.py` adds the original profile and item-tag files of the
paper's runs instead of steps 1 and 2 (profiles to the step-0 directory, item tags to the step-1.1 directory); it
needs the files keyed by the source's ids ([paper reproduction](paper_reproduction.md#the-tag-paper-reproduction)).
The `representative` MLP jobs are subsets of the full grid: skip them when running the full grid.

| Model | Jobs in steps 3 and 4 | Resources per dataset |
|---|---|---|
| Popularity | `*_baselines_validation.json`, `*_baselines_test.json` | CPU |
| Collaborative filtering | Both `*CF_grid-search*` files per split, plus `*CF_default*` on test | 1,386 grid fits per split, about 1 to 3 CPU hours per fit |
| Categorical MLP | `*unclustered-mlp*` | Up to 160 configurations per split. Item tagging takes about 8 to 10 GPU hours |
| Text | `*LLM-gpt-5_test*` | About 50,000 paid calls per dataset, plus profile generation |

GPT-5 writes test profiles and GPT-5 mini writes validation profiles. A profiler input whose prompt exceeds 100,000
tokens (estimated as UTF-8 bytes / 4.4) is shortened in its longest reviews and item details (`--set
max_prompt_tokens=0`: no limit; see [paper reproduction](paper_reproduction.md#differences-from-the-tag)). Test scoring
uses GPT-5. GPT-5 mini validation scoring is optional and has jobs for five datasets, excluding Fantasy & Paranormal.
The answers of a language model are stored in a run folder under `data/llm_runs/` (profiles: `data/profile_runs/`); a
job that stops resumes from there when it is submitted again. A job killed without SIGTERM leaves the folder's lock: if
it restarts on another node, add `--steal-lock` to `scripts/run_eval.py` or `scripts/generate_profiles.py`.

## One evaluation by hand

```bash
python scripts/run_eval.py --dataset-dir data/datasets/goodreads_history_biography \
    --dataset goodreads_history_biography --split test --model collaborative_filtering_baseline \
    --param factors=100 --param alpha=40.0 --param iterations=100 --n-train-interactions 1000000 \
    --results-dir results/goodreads_history-and-biography_gpt-5/test/cf_1M
```

Models: `random_baseline`, `review_count_baseline` (popularity), `collaborative_filtering_baseline`,
`supervised_tabular_baseline` (the categorical MLP, with `--param train_pairs=<file of step 1.5>`) and API models
(`azure/gpt-5`, `bifrost/<model>`). The result folder gets `<prefix>_eval_stats.json`, `<prefix>_predictions.csv` and
a log, as in the paper's results. Give each configuration its own result folder, as the job launcher does: a
selection links folders by name, so it refuses two selected folders of one name, and it and every reader of a
selected folder (figures, analyses, pipeline statistics) refuse a folder with several runs and read only the run a
folder holds directly, not one in a folder below it.

## Selection

After steps 3 and 4, run the following for each dataset. It links the best validation NDCG@10 configuration and its
test run at both training sizes. Add `--dry-run` to preview the links.

```bash
for cap in 100K 1M
do
    interactions=100000
    if [ "$cap" = 1M ]; then interactions=1000000; fi
    python scripts/results/summarize_best_results.py \
        --results-dir "$LLMS_FOR_MD_RESULTS_DIR/$ds" \
        --selection-metric user_wise_ndcg_at_10 --update-symlinks \
        --symlinks-dir "all-selected-models-cf-train-interactions-$cap" \
        --config-filter "CollaborativeFilteringClassifier:n_train_interactions=$interactions"
done
```

Each selection directory contains a `SUMMARY.md`. Keep seed replicates in separate results directories because
selection retains the newest run per configuration. The selection stops, with no link changed, at results it
cannot read and at configurations of one model that it cannot rank on validation (several test-only ones, or one of
several without the metric): test scores never choose. Of several variants of one model in a test selection (LLMs, MLP scoring
functions), the figures show the one of the best validation score. They read the run folders the `SUMMARY.md` lists,
and refuse a selection folder that holds other ones, a run they cannot read or one of the other split, a validation
selection they cannot read and one without a variant. Once all six datasets are ready, build
[Table 1](experiments/table1_base_models.md), [Figs. 1 and 4](experiments/fig1_fig4_cf_scaling.md) and
[Fig. 5](experiments/fig5_ensembles.md).
