# Metrics

Each metric is computed per user over that user's candidates, where a higher score ranks an item earlier, and
averaged over users with equal weight. Every user has at least one positive and one negative candidate.

| Name | Per user |
|---|---|
| `auc` | share of (positive, negative) pairs ranked in the right order; ties count one half |
| `ndcg@k` | discounted gain of the positives in the top k, divided by its best value |
| `mrr` | reciprocal rank of the first positive |
| `precision@k` | positives in the top k, divided by k |
| `recall@k` | positives in the top k, divided by the user's positives |

The default is `auc,ndcg@10,mrr`, as on the leaderboard; `evaluate --metrics auc,ndcg@5,recall@10` picks others, and
any k from 1 up works.

## Ties

`--ties` (and the `ties` argument in Python) sets how tied scores are ranked:

| Mode | NDCG@k | MRR | precision@k, recall@k | Depends on row order |
|---|---|---|---|---|
| `average` (default) | expected value over all orders of the tied items | the same | the same: a tie group across rank k adds its share of positives | no |
| `numpy-2.3.5` | replayed order of the negated scores | reversed ascending order | last k of the ascending order; precision divided by min(k, n) | yes |
| `numpy-2.3.5-negated` | replayed order of the negated scores | the same | top k of that order; precision divided by k | yes |

AUC is the same in every mode, and in `average` AUC, NDCG@k and MRR equal the benchmark's own `evaluate.py` bit for
bit. The `numpy-2.3.5` modes match scores ranked with `numpy.argsort` in NumPy 2.3.5 (AVX2): they replay its tie
order, with any NumPy on any CPU, for lists of up to 256 items, and use `numpy.argsort` for longer lists, whose tie
order depends on the NumPy version and the CPU. The row order is that of each user's candidates in the candidates
file (in the benchmark: sorted by item id).

`evaluate` and the other metric functions cast scores to float64 before ranking. Called directly,
`metrics.argsort_numpy_2_3_5` replays NumPy 2.3.5 only for float32, float64, int32, int64, uint32 and uint64 arrays
(NumPy 2.3.5 sorted other dtypes, such as bool, int8, int16 and float16, without its AVX2 network) and returns
`numpy.argsort` for the others: cast to float64 first.

## Intervals

`evaluate --save` and the baselines' summaries give each mean with a 95% interval: the mean plus or minus 1.96
standard errors of the per-user values (sample standard deviation), rounded to six decimals. There is no interval for
a single user, and none for the random baseline, as in `reference_results.json`. Datasets share some users, so an
interval of the mean over datasets is slightly too narrow.

## In Python

```python
from textprefbench import metrics

per_user, means = metrics.evaluate(candidates, predictions)          # means: {metric: mean over users, "n_users": n}
summary = metrics.summarise(candidates, predictions)                 # {"n_users", metric: {"mean", "ci95"}}
values = metrics.user_metrics(labels, scores, metrics=("auc", "mrr"), ties="average")
table = metrics.per_user(candidates, scores_array, order="input")    # scores aligned with the candidate rows
frame = metrics.read_predictions("predictions.csv.gz")               # ids as text, scores exactly as written
```

`candidates` has `user_id`, `item_id` and `label`; predictions have `user_id`, `item_id` and `score`, one row per
candidate. Missing, repeated or extra rows, NaN scores and users without a positive or a negative candidate are
errors.
