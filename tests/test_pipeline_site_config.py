"""`llms_for_md.pipeline.site_config` and the figure roots never default into an installed copy of the package
(site-packages): the checkout comes from LLMS_FOR_MD_REPO_ROOT, the source tree the package was imported from, the
running script or the working directory, and outside a checkout they raise. Also: the paper's requirements install
textprefbench, which llms_for_md imports, from its folder."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from llms_for_md.pipeline import site_config

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_SRC = ROOT / "textprefbench" / "src"

PROBE = """
import json, os, sys
from llms_for_md.pipeline import site_config
out = {"checkout_root": None if site_config.CHECKOUT_ROOT is None else str(site_config.CHECKOUT_ROOT),
       "module": site_config.__file__}
for name in ("repo_root", "results_dir", "data_dir"):
    try:
        out[name] = str(getattr(site_config, name)())
    except site_config.UnsetSiteVariableError as error:
        out[name] = "error: " + error.args[0]
try:
    out["job"] = site_config.load_job_file(sys.argv[1])[0]["script_path"]
except site_config.UnsetSiteVariableError as error:
    out["job"] = "error: " + error.args[0]
if "TPB_PROBE_DOTENV" in os.environ:  # only in the test that makes its own checkout with a .env
    from llms_for_md.pipeline import commons
    found = commons.load_dotenv()
    out["dotenv"], out["probe_key"] = None if found is None else str(found), os.environ.get("TPB_PROBE_KEY")
if len(sys.argv) > 2:
    from llms_for_md.figures import plotting
    for name, call in (("plot_results", plotting.resolve_results_base_dir), ("plot_imgs", plotting.default_imgs_root)):
        try:
            out[name] = str(call())
        except site_config.UnsetSiteVariableError as error:
            out[name] = "error: " + error.args[0]
print(json.dumps(out))
"""


@pytest.fixture(scope="module")
def installed(tmp_path_factory) -> Path:
    """A copy of llms_for_md outside any checkout, as `pip install .` leaves it in site-packages."""
    site_packages = tmp_path_factory.mktemp("site-packages")
    shutil.copytree(ROOT / "llms_for_md", site_packages / "llms_for_md",
                    ignore=shutil.ignore_patterns("__pycache__"))
    return site_packages


def _probe(tmp_path: Path, site_packages: Path, cwd: Path, *, script: Path | None = None, figures: bool = False,
           env: dict | None = None) -> dict:
    job = tmp_path / "job.json"
    job.write_text(json.dumps([{"script_path": "${LLMS_FOR_MD_REPO_ROOT}/scripts/run_eval.py"}]))
    script = script or tmp_path / "probe.py"
    script.write_text(PROBE)
    clean = {key: value for key, value in os.environ.items() if not key.startswith(site_config.PREFIX)}
    clean = clean | {"MPLBACKEND": "Agg"} | (env or {})
    argv = [str(script), str(job)] + (["figures"] if figures else [])
    # -I keeps the working directory off sys.path; the probe gets the copy and textprefbench, and its own argv
    code = (f"import sys; sys.path[:0] = {[str(site_packages), str(PACKAGE_SRC)]!r}; sys.argv = {argv!r}; "
            f"exec(compile(open({str(script)!r}).read(), {str(script)!r}, 'exec'))")
    result = subprocess.run([sys.executable, "-I", "-c", code], cwd=cwd, env=clean, capture_output=True, text=True,
                            timeout=120)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_the_source_tree_is_the_checkout():
    assert site_config.CHECKOUT_ROOT == ROOT and site_config.is_checkout(ROOT)
    assert site_config.find_checkout() == ROOT


def test_an_installed_copy_outside_a_checkout_has_no_default(installed, tmp_path):
    out = _probe(tmp_path, installed, tmp_path, figures=True)
    assert out["module"].startswith(str(installed)) and out["checkout_root"] is None
    for name in ("repo_root", "results_dir", "data_dir", "job", "plot_results", "plot_imgs"):
        assert out[name].startswith("error: "), (name, out[name])
        assert str(installed) not in out[name].partition("(")[0]
    assert "LLMS_FOR_MD_REPO_ROOT is not set" in out["job"]
    assert "LLMS_FOR_MD_RESULTS_DIR is not set" in out["results_dir"]


def test_an_installed_copy_uses_the_variables(installed, tmp_path):
    out = _probe(tmp_path, installed, tmp_path, figures=True,
                 env={"LLMS_FOR_MD_REPO_ROOT": "/opt/code", "LLMS_FOR_MD_RESULTS_DIR": "/srv/results"})
    assert (out["repo_root"], out["job"]) == ("/opt/code", "/opt/code/scripts/run_eval.py")
    assert (out["results_dir"], out["data_dir"]) == ("/srv/results", "/opt/code/data")
    assert (out["plot_results"], out["plot_imgs"]) == ("/srv/results", "/opt/code/imgs")


def test_an_installed_copy_finds_the_checkout_of_the_working_directory(installed, tmp_path):
    out = _probe(tmp_path, installed, ROOT / "llms_for_md" / "figures")
    assert out["checkout_root"] is None
    assert (out["repo_root"], out["results_dir"]) == (str(ROOT), str(ROOT / "results"))
    assert out["job"] == f"{ROOT.as_posix()}/scripts/run_eval.py"


def test_an_installed_copy_finds_the_checkout_of_the_running_script(installed, tmp_path):
    checkout = tmp_path / "checkout"
    for marker in site_config.CHECKOUT_MARKERS:
        (checkout / marker).parent.mkdir(parents=True, exist_ok=True)
        (checkout / marker).mkdir() if "." not in Path(marker).name else (checkout / marker).write_text("")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (checkout / ".env").write_text("TPB_PROBE_KEY=from-the-checkout\n")
    out = _probe(tmp_path, installed, elsewhere, script=checkout / "scripts" / "probe.py",
                 env={"TPB_PROBE_DOTENV": "1"})
    assert out["repo_root"] == str(checkout.resolve()) and out["data_dir"] == str(checkout.resolve() / "data")
    # the .env of the checkout the script runs from, not one next to the installed copy
    assert (out["dotenv"], out["probe_key"]) == (str(checkout.resolve() / ".env"), "from-the-checkout")


def test_an_installed_copy_outside_a_checkout_loads_no_dotenv(installed, tmp_path):
    (installed / ".env").write_text("TPB_PROBE_KEY=next-to-the-copy\n")
    (tmp_path / ".env").write_text("TPB_PROBE_KEY=in-the-working-directory\n")
    out = _probe(tmp_path, installed, tmp_path, env={"TPB_PROBE_DOTENV": "1"})
    assert (out["dotenv"], out["probe_key"]) == (None, None)


def test_find_checkout_from_a_folder(tmp_path):
    assert site_config.find_checkout(ROOT / "scripts" / "jobs") == ROOT
    assert site_config.find_checkout(tmp_path) is None


def _name(requirement: str) -> str:
    return re.split(r"[<>=!~\[; ]", requirement, maxsplit=1)[0].strip().lower().replace("_", "-")


def test_the_paper_requirements_install_textprefbench_at_the_pins():
    """`pip install -r requirements/paper.txt` then `pip install --no-deps .` (the README) needs textprefbench, which
    `llms_for_md.utils.user_wise_metrics` imports; its dependencies (core, baselines, link) are all pinned."""
    lines = [line.strip() for line in (ROOT / "requirements" / "paper.txt").read_text().splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    local = [line for line in lines if line.startswith("./textprefbench")]
    assert local == ["./textprefbench[baselines,link]"]
    pins = {_name(line): line for line in lines if "==" in line}
    project = tomllib.loads((ROOT / "textprefbench" / "pyproject.toml").read_text())["project"]
    needed = project["dependencies"] + project["optional-dependencies"]["baselines"] + \
        project["optional-dependencies"]["link"]
    assert sorted(_name(req) for req in needed if _name(req) not in pins) == []


def test_textprefbench_is_installed_from_its_folder_only():
    """textprefbench is not on PyPI: a requirement by name would let pip install anyone's upload of that name. The
    root pyproject.toml does not list it, and every requirements file names the folder."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    declared = project["dependencies"] + [req for reqs in project.get("optional-dependencies", {}).values()
                                          for req in reqs]
    assert "dependencies" not in project.get("dynamic", []) and declared
    assert [req for req in declared if _name(req) == "textprefbench"] == []
    named = {path.name: [line.split("#")[0].strip() for line in path.read_text().splitlines()
                         if "textprefbench" in line.split("#")[0]]
             for path in (ROOT / "requirements").glob("*.txt")}
    assert {name for name, lines in named.items() if lines} == {"docs.txt", "full.txt", "light.txt", "paper.txt"}
    assert all(line == "./textprefbench" or line.startswith("./textprefbench[") for lines in named.values()
               for line in lines), named
