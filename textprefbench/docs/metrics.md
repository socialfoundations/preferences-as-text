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

- `average` (default): every metric is its expected value over all orders of the tied items, each equally likely,
  so the result does not depend on the row order. AUC, NDCG@k and MRR equal the benchmark's former `evaluate.py`
  bit for bit. A tie group that straddles rank k adds its share of positives to precision@k and recall@k.
- `numpy-2.3.5`: replays the tie order of `numpy.argsort` in NumPy 2.3.5 (AVX2), with any NumPy on any CPU, for
  lists of up to 256 items: NDCG on the replayed order of the negated scores, precision@k and recall@k on the last k
  of the replayed ascending order (precision divided by min(k, n)), MRR on the reversed ascending order. Longer lists
  use `numpy.argsort`, whose tie order depends on the NumPy version and the CPU.
- `numpy-2.3.5-negated`: every metric on the replayed order of the negated scores; precision@k divided by k.

AUC is the same in every mode. The two `numpy-2.3.5` modes depend on the row order of each user's candidates, which
is the order of the candidates file (in the benchmark: sorted by item id).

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
