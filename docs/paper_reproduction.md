# Exact paper reproduction

The code on `main` builds the paper's datasets and runs its models on the `textprefbench` package. It follows the
paper's protocol, but some of its outputs differ from those of the code that produced the published numbers. That
code is kept at the git tag `paper-reproduction`.

## The tag `paper-reproduction`

The tag [`paper-reproduction`](https://github.com/socialfoundations/preferences-as-text/tree/paper-reproduction)
marks `main` before the `textprefbench` package was merged. Check it out next to your clone:

```bash
git fetch origin tag paper-reproduction
git worktree add ../paper-reproduction paper-reproduction
cd ../paper-reproduction
python -m pip install -r requirements/paper.txt
python -m pip install --no-deps .
```

`requirements/paper.txt` at the tag pins the versions of the published runs (NumPy 2.3.5, pandas 2.3.3,
scikit-learn 1.8.0, implicit 0.7.2). With the Zenodo archive [`paper-results.tar.gz`](https://doi.org/10.5281/zenodo.25304576)
extracted to `paper/`, the [reproduction command](../README.md#reproduce-the-tables-and-figures-from-stored-results)
rebuilds the tables and figures and [checks them](experiments/reproduce.md#checks) against the paper's. The same
command works on `main`.

The paper's runs wrote pickles and hash-named files (eval points, serialized profiles, tag files, training pairs).
Only the code of the tag reads the pickles (eval points, training pairs). `main` reads the runs' profile and item-tag
JSON files, which are keyed by the source's ids: `scripts/import_paper_profiles.py` adds them to a dataset
directory. The Zenodo archive `paper-inputs.tar.gz` holds JSON and Parquet exports of the profiles, tags, candidates
and training pairs, for inspection. Their ids are dataset-specific aliases, so neither the tag nor `main` can add
them to a dataset directory built from the source databases.

## Order of tied scores

A user's 50 candidates often hold tied scores (a text model answers in tenths, popularity counts
repeat). The paper's ranking metrics took ties in the order of `numpy.argsort` in NumPy 2.3.5 on AVX2 CPUs, which
depends on the row order of the predictions. `textprefbench.metrics.argsort_numpy_2_3_5` replays that order with any NumPy
on any machine for finite lists of up to 256 scores; longer lists use the installed NumPy, whose order can depend on
the version and the CPU.

| Where | Tie mode | Rule |
|---|---|---|
| Tables (`llms_for_md.figures.metrics`) | `numpy-2.3.5` | NDCG on `argsort_numpy_2_3_5(-score)`; precision@k and recall@k on `argsort_numpy_2_3_5(score)[-k:]`; MRR on `argsort_numpy_2_3_5(score)[::-1]` |
| Per-user metrics (`llms_for_md.utils.user_wise_metrics`) | `numpy-2.3.5-negated` | all four on `argsort_numpy_2_3_5(-score)` |
| The benchmark (`textprefbench evaluate`) | `average` | the expectation over all orders of the tied items |

AUC uses average ranks for ties, so it is the same in every mode. `reproduce_paper.py --ties numpy-2.3.5` (the
default) uses the paper's order and needs the archive's row order: extract it with `tar`, and do not sort or rewrite
the prediction files. `--ties average` ranks tied scores as the benchmark does and prints how many of the 432 cells
still match; it never fails on a difference, and runs whose predictions the archive does not hold keep their stored
means, which use the paper's order. The win-rate plots sort negated scores.

## Amazon product metadata

A parsing bug split every Amazon product's categories, features and description into single characters in the
paper's runs. All Amazon results of the text
model and the categorical model in the paper were produced from such inputs, through the profiles (the profile
writer saw the item texts), the scoring prompts and the item tags. Collaborative filtering, popularity and random
scores do not read item text and are unaffected. On Movies & TV, item metadata was 3.4 times its clean token count;
on Toys & Games, 9.6 times.

The code at the tag already holds the fix: its parser never splits a value into characters and refuses a list it
cannot parse, so new runs with it use clean metadata, unlike the published ones. `main` uses the same rules
(`textprefbench.text.amazon`).

The Movies & TV experiments were run again with clean metadata in November 2026 (the fixed parser, without the
benchmark's clean text rules that `main` also applies): the same models, split, users, candidates and labels, with
new profiles and item tags. The text model (zero-shot GPT-5) and the categorical MLP both changed by a small amount:
user-wise AUC −0.0068 [−0.0097, −0.0039] and NDCG@10 −0.0092 [−0.0153, −0.0032] for text; AUC −0.0059 [−0.0095,
−0.0022] and NDCG@10 −0.0042 [−0.0122, +0.0040] for the MLP (95% intervals over 985 users). The clean runs are
slightly worse. No conclusion of the paper changed: no bold mark of Table 1 changed, no order between the text
model, the MLP and the ensembles flipped significantly (one ensemble pair swapped on MRR, p = 0.37), and no crossing
point of text and collaborative filtering moved by a factor of 1.5. One tie mark of the appendix table changed
(Recall@10). The paper's Amazon results stay as published. The re-run does not bound Toys & Games, whose prompts
were far more garbled, or Digital Music.

## Running the paper's pipeline on `main`

The [pipeline](pipeline.md#job-order) lists the jobs. On the fixture of `tests/`, `llms_for_md.protocol.build_dataset`
and `scripts/run_eval.py` give the tag's split, candidates, CF factors and scores, popularity scores and every metric
of the eval stats (`tests/test_goodreads_eval_golden.py`). The fixture's candidates were drawn by a capped job after its
cap draw, so the test passes `drawn_after_cap`; `scripts/build_dataset.py` draws candidates without a cap, as for the
six datasets, whose capped runs reused the uncapped candidates.

## Dataset folders for the package

The package's [paper setup](https://socialfoundations.github.io/preferences-as-text/textprefbench/reproduce-paper/)
reads a dataset directory built from the source databases ([data](data.md)) with the published profiles, which are
the paper's. The scripts below need the repository installed, with DuckDB for the Amazon sources; the full install
also installs the package with the extras of that page. For one dataset, from the repository root:

```bash
python -m pip install -r requirements/full.txt
python scripts/build_dataset.py --db-path DB --category history_biography --dataset goodreads_history_biography \
    --out data/datasets/profiling/goodreads_history_biography --use-tmp-dir
textprefbench link profiler-inputs goodreads_history_biography --raw sources --out linked --download
python scripts/import_paper_profiles.py --dataset-dir data/datasets/profiling/goodreads_history_biography \
    --dataset goodreads_history_biography --published linked
python scripts/build_dataset.py --db-path DB --category history_biography --dataset goodreads_history_biography \
    --profiles-from data/datasets/profiling/goodreads_history_biography --catalogue-texts \
    --train-cap n_train_interactions=100000,1000000 --out data/datasets/goodreads_history_biography --use-tmp-dir
```

The first and last commands are the jobs `0-build-dataset.json` and `1.1-build-dataset-profiled-users.json` of the
dataset's folder in `scripts/jobs/` (here `goodreads_history-and-biography_gpt-5/`; with `--category` as there; the
job adds the other caps of the CF ablation). `--use-tmp-dir` copies the database to the temporary folder (`TMPDIR`)
first, for file systems without locks. The import takes the place of step 1: `--published` writes the benchmark's
profiles under the source's user ids, through the users table of the link output.
Run that page's commands with `data/datasets/goodreads_history_biography` in place of `D`.

## Differences from the tag

Outputs that change on `main`, by component.

| Component | At the tag | On `main` |
|---|---|---|
| Score of a reply | first `[[n]]` of the reply | the same for API models (the whole reply is the answer); a reply cut at the token limit gets no score, and after the last attempt the pair gets 0.5 |
| Request failures | up to three resends; unsupported parameters dropped | one resend, then the run stops and resumes later; no parameter dropped |
| Profiler inputs | whole; the API client cut the end of a prompt over the model's input limit | prompts over 100,000 tokens shortened in their longest parts ([long profiler inputs](../textprefbench/docs/profiles.md#long-profiler-inputs)) |
| Profile tags | the first bracketed line of the reply, split on commas | the last bracketed list, unquoted and normalised (the benchmark's rule) |
| Profile text | the whole reply | the reply with invisible characters removed and a final JSON-quoted tag list written plainly |
| Profile failures | 4 requests, then the user was skipped without a count | the same 4 requests (`--attempts`); the users without a profile are reported |
| Scores | float32 probabilities | float64: the same ranking for integer scores, other calibration bins at times (see [text-model scores](#text-model-scores)) |
| Goodreads item text | not normalised (see [clean item text](#clean-item-text)) | the benchmark's clean text rules |
| Amazon item text | lists parsed whole, no clean text rules (the published runs: garbled lists, see [Amazon product metadata](#amazon-product-metadata)) | the benchmark's clean text rules on every field (see [clean item text](#clean-item-text)) |
| Amazon reviews at one timestamp | of a user's reviews of one product at the same latest timestamp, the one DuckDB's parallel sort put first, which changes from run to run | the one with the most helpful votes, then by rating, title, text, asin and images: the same in every build, and the release's profiler inputs for every profiled user of the three Amazon datasets |
| Item tags | the whole catalogue | the whole catalogue with `--catalogue` (the job files set it), else the dataset's items; most similar tag first ([pipeline](pipeline.md)) |
| Tag features | vocabularies in set order | sorted |
| MLP | float32 sample weights, dense features | float64 weights, sparse features: close metrics, but pair scores up to 0.78 apart (mean within-user Spearman 0.91 and 0.96 on two datasets) |
| MLP training pairs | see [MLP training pairs](#mlp-training-pairs) | the paper's pairs for the draws of Table 1, other draws otherwise |
| MLP item features | tags of every catalogue item | the same with catalogue item tags; otherwise zero features outside the dataset's items |
| Collaborative filtering | unrated or repeated pool interactions stored as matrix cells | absent cells (the pools of the six datasets have neither, so nothing changes) |
| Collaborative filtering BLAS threads | the job's CPU count (8 or 16) | one (see [threads](#collaborative-filtering-threads)) |

Amazon reviews of one product at one timestamp that are not exact copies: 2 pairs in Movies & TV (they differ in
helpful votes only), 10 in Toys & Games and 1 in Digital Music, so the profiler input of one Movies & TV test user
changed between builds at the tag.

### Clean item text

Goodreads: at the tag the text was not normalised, items without reviews had the line "Community User Reviews: N/A
(no reviews found).", and co-authors named "Unknown" were listed; `main` applies the benchmark's clean text rules,
leaves that line out, and leaves out authors named "Unknown" (the field says "Unknown" only when no author is left).
Amazon: `main` applies the clean text rules to every field, writes the brand's byline without "& 0 more" and empty
names, replaces a placeholder brand by the next source (details `brand`, then `store`), writes prices with two
decimals and leaves out placeholder descriptions.

### MLP training pairs

The positives are the profile items, plus every held-out interaction of the validation users for the test split.
The negatives are ceil(ratio × positives) per user, drawn from the whole catalogue with
popularity weights (all of them when there are too few), and the pairs are shuffled per user. At the tag,
`--exclude-eval-candidates` replaces excluded candidates by a second draw (seed + 1). The job files pass it,
but the stored MLP runs of the paper's Table 1 (all six datasets) trained on pairs made without it
(`val_test_pairs_popularity_weighted_<n>x.pkl`). `main` uses the same positives, catalogue, weights and per-user
shuffle (the `heldout` and `catalogue` tables): pairs made without `--exclude-eval-candidates`, those of Table 1,
are the paper's row for row, popularity-weighted or uniform, up to the first user whose pool of items left runs out
(the tag took that pool in order, without a draw) or whose items left all have the same nonzero popularity (the tag
drew those with weights); the later users' draws differ too. The shared sampler is checked against the tag's by
`textprefbench/tests/equivalence`, the script against the stored `val_test_pairs_popularity_weighted_5x` files of
Goodreads History and Movies & TV. Pairs made with `--exclude-eval-candidates` (which never draws an excluded candidate instead
of drawing again) have the paper's counts but other draws. The package's `tune` draws the pairs of Table 1 with
`--negatives-from catalogue --heldout-positives --exclude-from-negatives interactions --shuffle-pairs`; its default
never draws one of the user's candidates and puts the positives first, which changes the draws.

The step-1.5 jobs of the [pipeline](pipeline.md#job-order) pass `--exclude-eval-candidates`. To reproduce the pairs
of Table 1, drop it and remove `_no-eval-candidates` from the `train_pairs` of the step-3 and step-4 MLP jobs
(`sed -i 's/_no-eval-candidates//' scripts/jobs/$ds/[34]-*mlp*.json`).

### Text-model scores

A score of n becomes the probability n / 10. The tag stored it as float32 (0.699999988079071 for 7), `main` as
float64 (0.7). For integer scores (the prompt asks for an integer from 0 to 10) the order and the ties of a user's
scores are the same, and so are the ranking metrics. The parser also accepts decimals: float32 gives 7 and 7.0000001
the same value, a tie, while float64 keeps them apart, so their ranking metrics can differ. `avg_confidence` and
`cross_entropy` differ from about the eighth digit. The expected calibration error can change by more: a score on the
edge of a calibration bin can fall into the next bin (for labels 1 and 0 with scores 0.3 and 0.2, the error is 0.45
with the tag's float32 scores and 0.25 with float64).

### Fields of `eval_stats.json`

Fields that change (their values change only as described on this page):

| Field | At the tag | On `main` |
|---|---|---|
| `user_profiles_path`, `eval_points_path` | present | gone; `dataset_dir` is new |
| `data_details` | the old split object (`class`, `prompting_params`, the split settings, id hashes and counts) | the dataset directory (`dataset`, `candidates_digest`, and `db_hash` and `user_ids_hash` from its tables); keeps `n_users`, `n_test_users` and `n_validation_users` (the CF scaling figures read them; pool users = `n_users` minus both), counted over the directory's pool and candidates, and adds `n_pool_users` |
| CF `model_kwargs` | holds `calculate_training_loss` | no longer holds it |
| CF `interactions_matrix_shape` | every user of the split (Goodreads History & Biography 130,606 rows at the 1M cap, Amazon Movies & TV 418,670) | the training users plus the split's users with a profile (130,592 and 418,660; users without a profile were never scored) |
| CF `data_details.n_profile_interactions_actual` | absent | the split's profile-interaction rows, rated or not, including items the model has no factors for (the fold-in uses the rated rows of items with factors); `scripts/results/extract_pipeline_stats.py` adds it to the training pool, which also counts every row |
| MLP pairs file | `train_eval_points_path` | `train_pairs` (`scripts/results/summarize_best_results.py` reads both) |
| Run log | | `<prefix>_eval.log` |
| API `api_stats.total_cost` | | null: the run folder keeps no prices; price the token totals beside it |
| API `api_history_path`, `_api_request_history.json` | present | gone: the run folder's `answers.jsonl` holds the replies (key, answer, finish reason, token counts) and `reasoning.jsonl` their reasoning, but not the requests |

To rebuild the messages sent for a pair, render them from the dataset directory of the run:

```python
from textprefbench.data import Benchmark
from textprefbench.llm import tasks

task = tasks.score_task(Benchmark("<dataset dir>"), "<dataset>", "<split>", max_users=None, shard=(0, 1),
                        linked=True, own_profiles=None, pairs=[("<user_id>", "<item_id>")])
messages = task.chat(task.keys()[0])   # [system, user]
```

### Collaborative filtering threads

Collaborative filtering scores depend on the CPU and the number of BLAS threads. implicit's float32 ALS runs through
OpenBLAS, whose AVX2 kernels (AMD EPYC 7662) and AVX-512 kernels (Intel Xeon, AMD EPYC 9654) give slightly different
factors; the thread count matters with the AVX2 kernels (in Y^T Y) and, from about 200 factors, with both (in the
conjugate-gradient step). The paper's jobs ran BLAS on the job's 8 or 16 CPUs; `main` uses one thread, so its fits and
scores do not depend on the machine's thread settings (implicit's own `threads` changes only the speed). We refit the
five paper CF runs of Goodreads History & Biography and of Amazon Movies & TV (100K and 1M caps with default and tuned
settings, and the tuned run on the full pool) on both CPU classes, with one BLAS thread and with 8 or 16:

| Runs | CPU class of the paper's run | `main` gives the stored scores (to 1e-6) on that class |
|---|---|---|
| Amazon, the four capped runs | AVX-512 | yes |
| Amazon, tuned on the full pool | AVX2 (EPYC 7662) | yes |
| Goodreads, 100K tuned | AVX-512 | yes |
| Goodreads, 100K and 1M default (100 factors) | AVX2 (EPYC 7662) | no: they need the paper's 8 BLAS threads, which only the tag uses |
| Goodreads, 1M and full-pool tuned (250 factors) | AVX-512 | no: they need the paper's 8 BLAS threads, which only the tag uses |

Where `main` does not reproduce a run, on the other CPU class or on the paper's class with one BLAS thread, a score
moved by up to 0.03 (Goodreads; 0.022 for the two default runs on an EPYC 7662) or 0.12 (Amazon, 100K default), and
no metric of the compared reruns moved by more than 0.0007.

### Prompts

The scoring and profiler prompts, headers and questions are byte-equal to the tag's. Rendered prompts differ only in
the item and review text, which `main` renders as the benchmark does (`textprefbench.text.render`). Besides the rules
in the table, the order changes: the benchmark cleans a review or description before it cuts it to its length limit
(10,000 and 5,000 characters) and before it joins its lines, and it cleans each Amazon description entry on its own;
the tag cut and joined the raw text. The test prompts of two datasets rebuilt on `main`, against earlier runs:

- Goodreads History & Biography, against the paper's requests (same profiles): 46,650 of the 49,300 messages are
  byte-equal and 2,640 differ only by the clean rules. Of the other 10, 6 leave out a co-author named "Unknown" and 4
  (one item) differ only in the spaces of one review.
- Amazon Movies & TV, against the requests of the clean re-run above (fixed parser, no clean rules, other profiles): 3,052 of
  its 33,489 item texts are byte-equal and 29,767 differ only by the clean rules (mostly the brand byline, entities
  and markup in reviews, and one-decimal prices). Of the other 670, 506 differ in the spaces of the description and
  150 in a description or review cut at its limit (3 in both), 16 in a placeholder description (".", "nan", "n/a")
  that the benchmark leaves out, and 1 in a brand "Unknown" replaced by the next source.
