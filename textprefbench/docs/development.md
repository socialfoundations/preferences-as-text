# Development

From the repository root:

```bash
pip install -e "./textprefbench[all]"
pip install flake8 flake8-pyproject
pytest textprefbench/tests
(cd textprefbench && flake8 src tests tools)
```

## Tests

The unit tests (`textprefbench/tests/`, written `tests/` below) run on synthetic downloads made by `tests/fakes.py`
(`make_dataset_dir`, `make_raw_sources`, `FakeEngine`) and on `textprefbench.testing.FakeAPIClient`, and need no
network, GPU or benchmark download. Tests that need more carry a marker and are skipped when their resource is
missing:

| Marker | Needs |
|---|---|
| `benchmark` | every part of a download (`--include all`): `TEXTPREFBENCH_DATA`, or the Hugging Face cache at the tested revision |
| `equivalence` | `TEXTPREFBENCH_OLD_CODE`: a checkout of the tag `paper-reproduction` |
| `paper` | the repository's `llms_for_md` layer (from the repository root: `pip install -r requirements/light.txt`); required with `equivalence` |
| `private` | `TEXTPREFBENCH_V2`: the authors' private copy of the full benchmark (prints digests and counts only) |
| `gpu` | `TEXTPREFBENCH_GPU=1`, a GPU and vLLM |

`TEXTPREFBENCH_REQUIRE=benchmark,equivalence` (or `1` for both) turns those skips into failures, as in CI; with
`equivalence` it also requires the `llms_for_md` layer (tests marked `paper`). The old code runs with
`$TEXTPREFBENCH_OLD_PYTHON` (in CI, a venv of the tag's `requirements/paper.txt`), else with the current Python.
Tests marked `benchmark` run offline; those that compare with the benchmark's own scripts (`evaluate.py`, `baselines/`)
skip when the download does not hold them.

CI (`.github/workflows/tests.yml`) runs the package's suite in these jobs:

| Job | Installs | Runs |
|---|---|---|
| `package` | the core package, then `[all]` (every extra but `vllm` and `tags`) | the whole suite in each; the tests of an extra skip without it |
| `package-latest` | `[all]` with the newest releases | the whole suite |
| `package-lowest` | the lowest versions `pyproject.toml` allows (`uv pip install --resolution lowest-direct`) | the whole suite; raise a lower bound when it fails |
| `package-tags` | `[tags]` at its lowest sentence-transformers, with CPU torch | the item-tag tests with a small real model (`TEXTPREFBENCH_EMBEDDER=sentence-transformers/all-MiniLM-L6-v2`) |
| `docs` | `requirements/docs.txt` | a strict build of the documentation site |

Tests that start a local server clear the proxy variables for it.

## Documentation site

The site is MkDocs with the Material theme (`textprefbench/mkdocs.yml`), published with the project website under
`textprefbench/` (`.github/workflows/pages.yml`). Its pages are `docs/*.md`; `tools/docs_hooks.py` adds the home
page from `README.md` and the command-line reference from the parsers, and rewrites the links that leave `docs/`.
From the repository root:

```bash
pip install -r requirements/docs.txt
mkdocs build --strict -f textprefbench/mkdocs.yml -d /tmp/docs-site     # or `mkdocs serve -f ...` to preview
```

## Maintainer tools

`textprefbench/tools/` is not installed with the package:

- `known_manifests.py` rebuilds `resources/known_manifests.json`, the list of every `MANIFEST.json` the Hub has
  served with the digests of the files that fix a run's inputs; it lets runs made against older revisions evaluate.
  `--check` exits with 1 if the resource is out of date.
- `make_link_reference.py` rebuilds `resources/link_reference.json`, the row counts and content digests that
  `textprefbench link` checks against, from the authors' private copy of the full benchmark (`--v2`), and adds the
  digests of `link reviews` outputs made in the pinned environment (`--reviews`; run the tool in that environment too:
  it checks the folder's `LINKED.json`, the environment and each file's pyarrow version). It prints counts and digests
  only.
- `check_vllm_api.py VERSION...` checks, from the release's wheel on PyPI and without installing it, that a vLLM
  release has every name the vllm backend uses. Run it before lowering the floor of the `[vllm]` extra, and when the
  backend starts using a new vLLM name.
- `make_equivalence_goldens.py --old-code OLD` writes `tests/goldens/`, the old code's metrics and prompts that the
  equivalence tests compare with; `--check` exits with 1 if one is out of date. Run it when a case in
  `tests/equivalence/equivalence_cases.py` or a fixture DB of the repository's tests changes.

## Release

1. Set `hub.TESTED_REVISION` to the benchmark commit the release was tested with, and refresh both resources with
   the tools above.
2. Bump `_version.py` and add the changes to `CHANGELOG.md`. For the first release, make `errors.install_hint` and
   every install command of the README and the docs name the package on PyPI (`git grep -n "\./textprefbench"`),
   remove `tests/test_readme.py::test_no_install_command_takes_the_name_from_pypi`, which refuses such commands, and
   update the other lines that say it is not on PyPI (`git grep -n -i "on PyPI"`: the root README, `pyproject.toml`
   and `requirements/*.txt`, the example notebooks, `errors.py`).
3. Tag the commit `textprefbench-v<version>`; the publish workflow builds the package and uploads it to PyPI
   through trusted publishing, once the PyPI project is configured for it.

Every resource file and model settings file must ship in the wheel (`[tool.setuptools.package-data]` in
`pyproject.toml`); the build job checks the wheel's contents. The sdist holds the package, `docs/` and `CHANGELOG.md`
but no tests (`MANIFEST.in`): they need the repository's shared fixtures and goldens, so run them from a clone.
