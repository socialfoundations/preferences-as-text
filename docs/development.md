# Development

Install both packages and run the two test suites as the [README](../README.md#data-tests-and-license) says.

## Tests against the tag `paper-reproduction`

The package's tests marked `equivalence` (`textprefbench/tests/equivalence/`) compare the package and the paper
layer with the code of the published numbers, the tag `paper-reproduction`. They are skipped without what they need:

| Marker | Needs |
|---|---|
| `equivalence` | `TEXTPREFBENCH_OLD_CODE`: a checkout of the tag (`git worktree add --detach ../paper-reproduction paper-reproduction`) |
| `paper` | the repository's `llms_for_md` layer (`pip install -r requirements/light.txt`); required with `equivalence` |

`TEXTPREFBENCH_REQUIRE=equivalence` (or `1`, which also requires the benchmark download) turns those skips into
failures, as in CI, the `paper` ones included. The old code runs with `$TEXTPREFBENCH_OLD_PYTHON` (in CI, a venv of
the tag's `requirements/paper.txt`), else with the current Python.
