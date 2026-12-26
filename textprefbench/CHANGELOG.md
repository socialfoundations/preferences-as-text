# Changelog

## 0.1.0 (unreleased)

- First release: download and verify the benchmark, score candidate pairs with vLLM or an OpenAI-compatible API,
  write your own profiles, evaluate runs and prediction files, reproduce the reference baselines, rebuild the original
  item text and reviews from the upstream files (`link`), tag items from your own profiles (`tags`) and tune CF and the
  categorical MLP (`tune`).
- Replaces the scripts in the Hugging Face dataset and the `prefs-bench` runner (0.3.0); it reads `prefs-bench` run
  folders (0.1 to 0.3).
- `profile` shortens profiler prompts over 100,000 tokens in their longest reviews and item details; every reviewed
  item, its rating and the summary statistics stay ([long profiler inputs](docs/profiles.md#long-profiler-inputs)).
- The API backend reaches OpenAI-compatible endpoints only: `openai/<model>`, with `--base-url` for other servers,
  and `azure/<deployment>`.
