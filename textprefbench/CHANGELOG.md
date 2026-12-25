# Changelog

## 0.1.0 (unreleased)

First release. One package for the benchmark; the paper code builds on it. Download and verify the data, score
candidate pairs with vLLM or a Chat Completions endpoint, write own profiles, evaluate runs and prediction files,
reproduce the reference baselines, rebuild the original item text and reviews from the upstream files, and tag items
from own profiles and tune CF and the categorical MLP as in the paper (`tags`, `tune`).
Replaces the scripts in the Hugging Face dataset and the `prefs-bench` runner (0.3.0), whose run folders it reads.
`profile` shortens profiler prompts over 100,000 tokens (`max_prompt_tokens`) in their longest reviews and item
details, keeping every reviewed item, its rating and the summary statistics.
The API backend reaches OpenAI-compatible endpoints only (`openai/<model>`, with `--base-url` for other servers,
and `azure/<deployment>`).
