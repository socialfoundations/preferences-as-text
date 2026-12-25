"""Download, location and file checks, with huggingface_hub replaced by a fake that copies a synthetic download."""
import errno
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub
import pytest
from huggingface_hub.utils import EntryNotFoundError, LocalEntryNotFoundError, RevisionNotFoundError

from textprefbench import datasets, fileio, hub
from textprefbench.errors import InputError, IntegrityError, RunStopped

OTHER = "2" * 40  # an untested commit


def _hub_error(cls, status: int | None = None):
    """An exception of huggingface_hub's `cls` without an HTTP exchange; `status`: its response's status code."""
    error = cls.__new__(cls)
    Exception.__init__(error, f"{cls.__name__} for the test")
    if status is not None:
        error.response = SimpleNamespace(status_code=status)
    return error


def run_script(script: str, *args, cwd: Path, drop=(), **env: str) -> subprocess.CompletedProcess:
    """`script` in a fresh Python with this package and the tests' `fakes` on PYTHONPATH, os.environ without the
    names `drop`, and `env`."""
    environment = {name: value for name, value in os.environ.items() if name not in drop}
    environment |= {"PYTHONPATH": os.pathsep.join([str(Path(hub.__file__).parents[1]), str(Path(__file__).parent)])}
    environment |= env
    return subprocess.run([sys.executable, "-c", script, *map(str, args)], capture_output=True, text=True,
                          env=environment, timeout=300, cwd=cwd)


class FakeHub:
    """The Hub for two commits (the tested one and OTHER) of the same synthetic download, and a local cache."""

    def __init__(self, remote: Path, cache: Path) -> None:
        self.remote, self.cache = remote, cache
        self.calls: list[tuple] = []
        self.branches = {"main": hub.TESTED_REVISION, "dev": OTHER}
        self.fail: Exception | None = None

    @property
    def repo(self) -> Path:
        return self.cache / hub.CACHE_FOLDER

    def snapshot(self, commit: str) -> Path:
        return self.repo / "snapshots" / commit

    def _cached_ref(self, revision: str) -> str | None:
        """As the real cache: a branch is known offline only through refs/<branch>."""
        ref = self.repo / "refs" / revision
        return ref.read_text() if ref.is_file() else None

    def _commit(self, revision: str, local_files_only: bool, record: bool = False) -> str:
        if revision in self.branches.values():
            return revision
        if local_files_only:
            if (commit := self._cached_ref(revision)) is None:
                raise LocalEntryNotFoundError(f"{revision} is not cached")
            return commit
        if revision not in self.branches:
            raise _hub_error(RevisionNotFoundError)
        if record:  # a download by branch into the cache records the branch, as the real client does
            (self.repo / "refs").mkdir(parents=True, exist_ok=True)
            (self.repo / "refs" / revision).write_text(self.branches[revision])
        return self.branches[revision]

    def _copy(self, rel: str, commit: str, local_dir, local_files_only: bool, force: bool = False) -> Path:
        target = (Path(local_dir) if local_dir is not None else self.snapshot(commit)) / rel
        if force or not target.exists():  # like the real client: a file on disk is kept without hashing it
            if local_files_only:
                raise LocalEntryNotFoundError(f"{rel} is not cached")
            if self.fail is not None:
                raise self.fail
            target.parent.mkdir(parents=True, exist_ok=True)
            target.unlink(missing_ok=True)
            shutil.copy(self.remote / rel, target)
        return target

    def hf_hub_download(self, repo_id, filename, *, repo_type, revision, local_dir=None, local_files_only=False,
                        cache_dir=None, force_download=False):
        assert cache_dir is None or Path(cache_dir) == self.cache
        assert repo_id == hub.REPO_ID and repo_type == "dataset"
        self.calls.append(("file", filename, revision, local_files_only) + (("force",) if force_download else ()))
        commit = self._commit(revision, local_files_only, record=local_dir is None)
        return str(self._copy(filename, commit, local_dir, local_files_only, force_download))

    def snapshot_download(self, repo_id, *, repo_type, revision, allow_patterns, local_dir=None,
                          local_files_only=False):
        assert repo_id == hub.REPO_ID and repo_type == "dataset"
        self.calls.append(("snapshot", tuple(allow_patterns), revision, local_files_only))
        commit = self._commit(revision, local_files_only, record=local_dir is None)
        for path in sorted(self.remote.rglob("*")):
            rel = path.relative_to(self.remote).as_posix()
            if path.is_file() and hub._selected(rel, allow_patterns):
                self._copy(rel, commit, local_dir, local_files_only)
        return str(Path(local_dir) if local_dir is not None else self.snapshot(commit))

    def try_to_load_from_cache(self, repo_id, filename, *, revision, repo_type):
        commit = revision if hub._COMMIT.fullmatch(revision) else self._cached_ref(revision)
        if commit is None:
            return None
        path = self.snapshot(commit) / filename
        return str(path) if path.is_file() else None

    def dataset_info(self, repo_id, *, revision):
        self.calls.append(("info", revision))
        if self.fail is not None:
            raise self.fail
        return SimpleNamespace(sha=self._commit(revision, False))


@pytest.fixture
def fake_hub(fake_benchmark, tmp_path, monkeypatch):
    fake = FakeHub(fake_benchmark, tmp_path / "cache")
    for name in ("hf_hub_download", "snapshot_download", "try_to_load_from_cache"):
        monkeypatch.setattr(huggingface_hub, name, getattr(fake, name))
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: SimpleNamespace(dataset_info=fake.dataset_info))
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(fake.cache))
    monkeypatch.delenv("TEXTPREFBENCH_DATA", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    return fake


def record(root: Path, revision: str) -> None:
    """The download record `download` writes into a --local-dir, of `revision` and part core, for the folder's
    MANIFEST.json (a minimal one if it has none)."""
    if not (Path(root) / "MANIFEST.json").exists():
        Path(root).mkdir(parents=True, exist_ok=True)
        (Path(root) / "MANIFEST.json").write_text('{"files": {}}')
    hub._write_source(Path(root), revision, ["core"], fileio.sha256_file(Path(root) / "MANIFEST.json"))


def files_of(root: Path) -> list[str]:
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*")
                  if path.is_file() and ".textprefbench" not in path.parts)


def test_download_local_dir(fake_hub, fake_benchmark, tmp_path, capsys):
    local = tmp_path / "local"
    root = hub.download(local_dir=local)
    assert root == local.resolve()
    manifest = json.loads((fake_benchmark / "MANIFEST.json").read_text())["files"]
    expected = sorted(["MANIFEST.json"] + [rel for rel in manifest if hub.part_of(rel) == "core"])
    assert files_of(root) == expected and not (root / "weights").exists()
    assert json.loads((root / hub.SOURCE).read_text()) == {
        "repo": hub.REPO_ID, "revision": hub.TESTED_REVISION, "parts": ["core"],
        "manifest_sha256": fileio.sha256_file(root / "MANIFEST.json"),
        "version": __import__("textprefbench").__version__}
    assert hub.resolved_revision(root) == hub.TESTED_REVISION
    err = capsys.readouterr().err
    assert err.startswith(f"Downloading TextPrefBench {hub.TESTED_REVISION[:7]} (") and str(root) in err
    assert "untested" not in err
    hub.download(local_dir=local, include=["baselines"])  # parts accumulate
    assert json.loads((root / hub.SOURCE).read_text())["parts"] == ["baselines", "core"]
    assert (root / "weights/amazon_x/als-1.npz").is_file()
    capsys.readouterr()
    hub.download(local_dir=local, include=["core"])  # nothing missing: no download line, files checked again
    assert capsys.readouterr().err == ""


def test_download_resolves_branches_once(fake_hub, tmp_path, capsys):
    root = hub.download(revision="dev", local_dir=tmp_path / "local", include=["all"])
    assert ("info", "dev") in fake_hub.calls
    assert {call[2] for call in fake_hub.calls if call[0] in ("file", "snapshot")} == {OTHER}
    assert json.loads((root / hub.SOURCE).read_text())["parts"] == ["baselines", "core", "linking"]
    assert "warning: revision 2222222 is untested" in capsys.readouterr().err
    with pytest.raises(InputError, match="holds revision 2222222, not c7834ca: use another --local-dir"):
        hub.download(local_dir=tmp_path / "local")
    with pytest.raises(InputError, match="has no revision 'nope'"):
        hub.download(revision="nope", local_dir=tmp_path / "other")


def test_download_to_cache(fake_hub):
    root = hub.download()
    assert root == fake_hub.snapshot(hub.TESTED_REVISION) and hub.resolved_revision(root) == hub.TESTED_REVISION
    assert not (root / hub.SOURCE).exists()


def test_download_checks_every_file(fake_hub, fake_benchmark_copy, tmp_path):
    fake_hub.remote = fake_benchmark_copy
    rel = "data/core/amazon_x/history/test.parquet"
    path = fake_benchmark_copy / rel
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(IntegrityError, match=f"{rel} differs from MANIFEST.json: download again with "
                                             f"`textprefbench download --revision {hub.TESTED_REVISION} "
                                             f"--local-dir {tmp_path / 'local'}`"):
        hub.download(local_dir=tmp_path / "local")
    assert not (tmp_path / "local" / hub.SOURCE).exists()


@pytest.mark.parametrize("rel", ["data/core/../../outside.bin", "/etc/outside.bin", "data\\core\\x"])
def test_manifest_paths_outside_the_folder_are_refused(fake_hub, fake_benchmark_copy, tmp_path, rel):
    """A MANIFEST.json entry that leaves the download folder is refused before any file is checked or fetched,
    by the download and by Benchmark, as Benchmark refuses such a table name."""
    from textprefbench import data

    fake_hub.remote = fake_benchmark_copy
    manifest = json.loads((fake_benchmark_copy / "MANIFEST.json").read_text())
    manifest["files"][rel] = {"bytes": 1, "sha256": "0" * 64}
    (fake_benchmark_copy / "MANIFEST.json").write_text(json.dumps(manifest))
    message = re.escape(repr(rel)) + ", a path outside"
    with pytest.raises(IntegrityError, match=message):
        hub.download(local_dir=tmp_path / "local")
    assert files_of(tmp_path / "local") == ["MANIFEST.json"]
    with pytest.raises(IntegrityError, match=message):
        data.Benchmark(fake_benchmark_copy)


@pytest.mark.parametrize("entry", [{}, {"bytes": 3}, {"sha256": "0" * 64}, {"bytes": -1, "sha256": "0" * 64},
                                   {"bytes": True, "sha256": "0" * 64}, {"bytes": "3", "sha256": "0" * 64},
                                   {"bytes": 3, "sha256": "0" * 63}, {"bytes": 3, "sha256": "A" * 64}, None])
def test_manifest_entries_need_a_size_and_sha256(fake_hub, fake_benchmark_copy, tmp_path, entry):
    """An entry that cannot check its file is refused, by Benchmark and by a download offline or online."""
    from textprefbench import data

    manifest = json.loads((fake_benchmark_copy / "MANIFEST.json").read_text())
    manifest["files"]["data/core/amazon_x/history/test.parquet"] = entry
    (fake_benchmark_copy / "MANIFEST.json").write_text(json.dumps(manifest))
    message = "lists 'data/core/amazon_x/history/test.parquet' without its size in bytes and SHA-256"
    with pytest.raises(IntegrityError, match=message):
        data.Benchmark(fake_benchmark_copy)
    with pytest.raises(IntegrityError, match=message):
        hub.download(local_dir=fake_benchmark_copy, offline=True)
    fake_hub.remote = fake_benchmark_copy
    with pytest.raises(IntegrityError, match=message):
        hub.download(local_dir=tmp_path / "local")


def test_download_offline(fake_hub, tmp_path):
    local = tmp_path / "local"
    with pytest.raises(InputError, match="not on disk and the network is off: run `textprefbench download` with "
                                         "network"):
        hub.download(local_dir=local, offline=True)
    with pytest.raises(InputError, match="offline, --revision main cannot be resolved to a commit"):
        hub.download(revision="main", local_dir=local, offline=True)
    hub.download(local_dir=local)
    fake_hub.calls.clear()
    assert hub.download(local_dir=local, offline=True) == local.resolve()
    assert hub.download(revision=hub.TESTED_REVISION, local_dir=local, offline=True) == local.resolve()
    assert all(call[3] for call in fake_hub.calls) and not any(call[0] == "info" for call in fake_hub.calls)
    assert {call[2] for call in fake_hub.calls} == {hub.TESTED_REVISION}  # the commit recorded in source.json
    with pytest.raises(InputError, match="offline, --revision main cannot be resolved to a commit"):
        hub.download(revision="main", local_dir=local, offline=True)  # not the recorded commit, which main may leave
    with pytest.raises(InputError, match=f"{local} holds revision c7834ca, not 2222222: use another --local-dir"):
        hub.download(revision=OTHER, local_dir=local, offline=True)


def test_offline_download_records_only_a_commit_it_can_establish(fake_hub, fake_benchmark_copy, monkeypatch):
    """Offline, a --local-dir without source.json holds the commit that served its MANIFEST.json, else none (a
    dataset directory, which gets no source.json): a --revision given must be that commit, the tested one too."""
    root = fake_benchmark_copy
    for revision in (OTHER, hub.TESTED_REVISION):
        with pytest.raises(InputError, match=f"offline, --revision {revision[:7]} cannot be checked against {root}"):
            hub.download(revision=revision, local_dir=root, offline=True)
    assert hub.download(local_dir=root, offline=True) == root.resolve()
    assert not (root / hub.SOURCE).exists() and hub.resolved_revision(root) is None
    with pytest.raises(InputError, match="does not apply to --data"):
        hub.locate(root, revision=hub.TESTED_REVISION)  # an explicit pin, as any other revision
    assert hub.locate(root) == root.resolve()
    monkeypatch.setattr("textprefbench.identity.known_manifest", lambda digest: {"revisions": [OTHER]})
    with pytest.raises(InputError, match="holds revision 2222222, not c7834ca: use another --local-dir"):
        hub.download(revision=hub.TESTED_REVISION, local_dir=root, offline=True)
    assert hub.download(local_dir=root, offline=True) == root.resolve() and hub.resolved_revision(root) == OTHER


def test_download_honours_hf_hub_offline(fake_hub, tmp_path, monkeypatch):
    """With $HF_HUB_OFFLINE set and nothing on disk, download() reports the offline setting, as locate() does, not
    a network failure."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(InputError, match="network is off"):
        hub.download()
    with pytest.raises(InputError, match="network is off"):
        hub.download(local_dir=tmp_path / "local")
    assert all(call[3] for call in fake_hub.calls) and not any(call[0] == "info" for call in fake_hub.calls)
    assert hub.download(offline=False) == fake_hub.snapshot(hub.TESTED_REVISION)  # an explicit False wins


def test_branch_download_works_offline(fake_hub, capsys):
    """A branch downloaded into the cache is found offline afterwards, as after a download by branch with the Hub
    client: download() resolves it to a commit, fetches by commit and records refs/<branch> itself."""
    root = hub.download(revision="main")
    assert root == fake_hub.snapshot(hub.TESTED_REVISION)
    assert {call[2] for call in fake_hub.calls if call[0] in ("file", "snapshot")} == {hub.TESTED_REVISION}
    assert (fake_hub.repo / "refs" / "main").read_text() == hub.TESTED_REVISION
    fake_hub.calls.clear()
    assert hub.locate(revision="main", offline=True) == root
    assert hub.download(revision="main", offline=True) == root
    assert all(call[3] for call in fake_hub.calls) and not any(call[0] == "info" for call in fake_hub.calls)
    fake_hub.branches["main"] = OTHER  # main moved on: the next online download records the new commit
    hub.download(revision="main")
    assert (fake_hub.repo / "refs" / "main").read_text() == OTHER
    assert "untested" in capsys.readouterr().err


RECORDED_BRANCH_SCRIPT = """
import sys
from pathlib import Path
import fakes
from textprefbench import hub
from textprefbench.errors import InputError
snapshot = Path(sys.argv[1])
fakes.make_dataset_dir(snapshot)
assert hub.locate(offline=True) == snapshot, "the commit is not found"
try:
    hub.locate(revision="main", offline=True)
    raise AssertionError("main is found before its ref is recorded")
except InputError as error:
    assert "not in the Hugging Face cache" in str(error), error
hub._record_ref(snapshot, "main", hub.TESTED_REVISION)
assert hub.locate(revision="main", offline=True) == snapshot, "the recorded main is not found"
hub._record_ref(snapshot, "../../escape", hub.TESTED_REVISION)  # a ref outside refs/ is never written
print("ok")
"""


def test_recorded_branch_is_read_by_the_real_cache(tmp_path):
    """The ref _record_ref writes is the one the installed huggingface_hub reads offline (snapshot layout of a
    download by commit, which has no refs/). In a subprocess with HF_HUB_CACHE set, as a user sets it: some
    huggingface_hub modules copy the cache folder at import, so a patch of `constants` in this process would depend
    on which tests imported them first."""
    cache = tmp_path / "cache"
    snapshot = cache / hub.CACHE_FOLDER / "snapshots" / hub.TESTED_REVISION
    result = run_script(RECORDED_BRANCH_SCRIPT, snapshot, cwd=tmp_path,
                        drop=("HF_HUB_OFFLINE", "TEXTPREFBENCH_DATA", "HF_HOME", "HF_DATASETS_CACHE"),
                        HF_HUB_CACHE=str(cache), HF_HUB_DISABLE_TELEMETRY="1")
    assert result.returncode == 0 and result.stdout.splitlines()[-1] == "ok", result.stderr[-2000:]
    assert (snapshot.parents[1] / "refs" / "main").read_text() == hub.TESTED_REVISION
    assert not (cache / "escape").exists() and not (tmp_path / "escape").exists()


OFFLINE_DOWNLOAD_SCRIPT = """
import socket
import sys
from pathlib import Path
attempts = []
connect = socket.socket.connect
def record(self, address):
    attempts.append(address)
    return connect(self, address)
socket.socket.connect = record
import fakes
from textprefbench import hub
local = fakes.make_dataset_dir(Path(sys.argv[1]))
assert hub.download(offline=True, local_dir=local) == local.resolve()
hub.download(offline=True, local_dir=local)  # a second call: the setting was restored and set again
from huggingface_hub import constants
assert not constants.HF_HUB_OFFLINE, "the offline setting is left on"
print("attempts:", attempts)
"""


def test_offline_download_opens_no_socket(tmp_path):
    """download(offline=True) connects to nothing, also when huggingface_hub would ask the Hub for its request
    headers (2.x fetches a list of agents unless its own offline setting is on). In a subprocess with a fresh
    HF_HOME and an endpoint on the discard port, so that nothing cached in this process hides a request."""
    proxies = [name for name in os.environ if name.lower().endswith("_proxy")]
    result = run_script(OFFLINE_DOWNLOAD_SCRIPT, tmp_path / "local", cwd=tmp_path,
                        drop=("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "TEXTPREFBENCH_DATA", "HF_HUB_CACHE", *proxies),
                        HF_HOME=str(tmp_path / "hf"), HF_ENDPOINT="http://127.0.0.1:9")
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.splitlines()[-1] == "attempts: []"


def test_branch_ref_needs_no_writable_cache(fake_hub):
    fake_hub.repo.mkdir(parents=True)
    (fake_hub.repo / "refs").write_text("")  # refs/ cannot be made: the ref is not recorded, the download works
    assert hub.download(revision="main") == fake_hub.snapshot(hub.TESTED_REVISION)
    assert (fake_hub.repo / "refs").is_file()


@pytest.mark.parametrize("local", [False, True])
def test_download_repairs_a_changed_file(fake_hub, tmp_path, local):
    """A file changed on disk after its download is fetched again (the Hub client keeps files on disk without
    hashing them), so the advice of check_file, to download again, works."""
    local_dir = tmp_path / "local" if local else None
    root = hub.download(local_dir=local_dir)
    rel = "data/core/amazon_x/history/test.parquet"
    good = (root / rel).read_bytes()
    (root / rel).unlink()  # a cache snapshot holds links to blobs: replace the file, as an edit would
    (root / rel).write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    with pytest.raises(IntegrityError, match="differs from MANIFEST.json"):
        hub.download(local_dir=local_dir, offline=True)  # offline: nothing to fetch it from
    fake_hub.calls.clear()
    assert hub.download(local_dir=local_dir) == root and (root / rel).read_bytes() == good
    forced = ("MANIFEST.json", rel) if local else (rel,)  # a cache snapshot's MANIFEST.json is its commit's
    assert [call for call in fake_hub.calls if call[-1] == "force"] == [
        ("file", name, hub.TESTED_REVISION, False, "force") for name in forced]


@pytest.mark.parametrize("local", [False, True])
def test_advice_for_a_damaged_file_repairs_it(fake_hub, tmp_path, local):
    """The command that check_file names for a damaged file of a download replaces that file: for a --local-dir
    download it names that folder (a download into the cache would leave it as it is), and the part of the file."""
    from textprefbench import data

    local_dir = tmp_path / "local" if local else None
    root = hub.download(local_dir=local_dir, include=["core", "baselines"])
    for rel in ("data/core/amazon_x/history/test.parquet", "weights/amazon_x/als-1.npz"):
        good = (root / rel).read_bytes()
        (root / rel).unlink()
        (root / rel).write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
        with pytest.raises(IntegrityError, match="differs from MANIFEST.json") as raised:
            data.Benchmark(root).file(rel)
        include = "" if rel.startswith("data/core/") else " --include baselines"
        where = f" --local-dir {root}" if local else ""
        assert str(raised.value).endswith(f"`textprefbench download --revision {hub.TESTED_REVISION}{where}"
                                          f"{include}`")
        hub.download(local_dir=local_dir, include=[hub.part_of(rel)])  # the advised command
        assert (root / rel).read_bytes() == good
        data.Benchmark(root).file(rel)


def test_hub_failures_name_their_cause(fake_hub, tmp_path, monkeypatch):
    """Failures that rerunning does not fix are InputError naming the fix; the others keep the error's text."""
    from huggingface_hub.utils import HfHubHTTPError, RepositoryNotFoundError

    def fails(failure):
        fake_hub.fail = failure
        return hub.download(revision=hub.TESTED_REVISION, local_dir=tmp_path / "local")

    with pytest.raises(InputError, match=f"{hub.REPO_ID} was not found or is not accessible: check HF_TOKEN"):
        fails(_hub_error(RepositoryNotFoundError))
    for status in (401, 403):
        with pytest.raises(InputError, match=f"at c7834ca is not accessible \\(HTTP {status}\\): check HF_TOKEN"):
            fails(_hub_error(HfHubHTTPError, status))
    with pytest.raises(RunStopped, match=r"failed \(HfHubHTTPError: HfHubHTTPError for the test\): check the network"):
        fails(_hub_error(HfHubHTTPError, 503))
    for code in (errno.ENOSPC, errno.EDQUOT):  # a full disk stops, as in the other commands
        with pytest.raises(RunStopped, match=f"cannot store the benchmark files \\(\\[Errno {code}\\] full: "
                                             f"'{tmp_path}/blob'\\): free some space, then rerun the command"):
            fails(OSError(code, "full", str(tmp_path / "blob")))
    with pytest.raises(InputError, match="cannot store the benchmark files .*Permission denied.*: fix the permissions"):
        fails(PermissionError(errno.EACCES, "Permission denied"))
    with pytest.raises(RunStopped, match=r"failed \(ConnectionResetError: \[Errno 104\] Connection reset by peer\)"):
        fails(OSError(errno.ECONNRESET, "Connection reset by peer"))
    for bug in (NotImplementedError("feature x"), RuntimeError("an unexpected state"),  # bugs propagate,
                OSError(errno.EIO, "Input/output error")):  # and so does a local system error (exit 74)
        with pytest.raises(type(bug), match=re.escape(str(bug))):
            fails(bug)


def test_a_full_disk_while_recording_the_download_stops(fake_hub, tmp_path, monkeypatch):
    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(fileio, "write_json_atomic", full)
    with pytest.raises(RunStopped, match=f"cannot write {tmp_path}/local/{hub.SOURCE} .*: free some space"):
        hub.download(local_dir=tmp_path / "local")


class TransportError(Exception):
    """Like httpx.TransportError (and httpx2's): the network failures of recent huggingface_hub, not OSError."""


@pytest.mark.parametrize("failure", [OSError("connection reset"), TransportError("connection refused"),
                                     RuntimeError("Cannot send a request, as the client has been closed."),
                                     LocalEntryNotFoundError("cannot reach the Hub and not cached")])
def test_network_failure_stops(fake_hub, tmp_path, monkeypatch, failure):
    """Online, every network failure stops the run (exit 3), for a branch (dataset_info) and for a commit
    (hf_hub_download: an unreachable Hub is LocalEntryNotFoundError there)."""
    monkeypatch.setattr(hub, "_network_errors", lambda: (OSError, RuntimeError, TransportError))
    fake_hub.fail = failure
    with pytest.raises(RunStopped, match=f"download from the Hugging Face Hub failed \\({type(failure).__name__}: "
                                         f"{failure}\\): check the network and rerun"):
        hub.download(revision="main", local_dir=tmp_path / "local")
    for local in (tmp_path / "local", None):
        with pytest.raises(RunStopped):
            hub.download(local_dir=local)
    root = tmp_path / "copy"
    record(root, hub.TESTED_REVISION)
    with pytest.raises(RunStopped):
        hub.fetch(root, "reference_results.json", hub.TESTED_REVISION)


def test_a_download_that_cannot_reach_the_hub_records_no_revision(fake_hub, fake_benchmark_copy, monkeypatch):
    """The Hub client returns the files already in a --local-dir when its lookups fail: the download fetches
    MANIFEST.json again, so that a folder is recorded as a commit only once the Hub served that commit's
    MANIFEST.json, against which every file is then checked."""
    monkeypatch.setattr(hub, "_network_errors", lambda: (OSError, RuntimeError, TransportError))
    root = fake_benchmark_copy  # every file in place, no record of where they came from
    fake_hub.fail = TransportError("connection refused")
    with pytest.raises(RunStopped, match="download from the Hugging Face Hub failed"):
        hub.download(local_dir=root)
    assert not (root / hub.SOURCE).exists() and hub.folder_commits(root) == []
    fake_hub.fail = None
    assert hub.download(local_dir=root) == root.resolve() and hub.resolved_revision(root) == hub.TESTED_REVISION
    assert ("file", "MANIFEST.json", hub.TESTED_REVISION, False, "force") in fake_hub.calls


def test_a_complete_cache_needs_no_hub(fake_hub, monkeypatch):
    """A cache snapshot is its commit's own folder: a download into the cache that holds every file of the pinned
    commit succeeds without the Hub, and leaves its files as they are."""
    monkeypatch.setattr(hub, "_network_errors", lambda: (OSError, RuntimeError, TransportError))
    root = hub.download()
    fake_hub.calls.clear()
    fake_hub.fail = TransportError("connection refused")
    assert hub.download() == root
    assert not [call for call in fake_hub.calls if call[-1] == "force"]


def test_a_record_holds_only_for_the_manifest_it_was_written_with(fake_hub, tmp_path):
    """source.json names the MANIFEST.json the Hub served for its commit: once that file is another (the folder's
    files replaced by a copy of another revision, say), or for a record without its digest, the folder is refused,
    not taken for the commit the record names; downloading that commit again repairs the folder."""
    root = hub.download(local_dir=tmp_path / "local")
    manifest = root / "MANIFEST.json"
    record = json.loads((root / hub.SOURCE).read_text())
    assert record["manifest_sha256"] == fileio.sha256_file(manifest)
    original = manifest.read_bytes()
    manifest.write_bytes(original + b"\n")
    for check in (lambda: hub.resolved_revision(root), lambda: hub.locate(root, revision=hub.TESTED_REVISION),
                  lambda: hub.download(local_dir=root, offline=True)):
        with pytest.raises(InputError, match=f"records revision c7834ca for another MANIFEST.json: download it again "
                                             f"with `textprefbench download --revision {hub.TESTED_REVISION} "
                                             f"--local-dir {root}`"):
            check()
    assert hub.download(local_dir=root) == root and manifest.read_bytes() == original
    assert hub.resolved_revision(root) == hub.TESTED_REVISION
    del record["manifest_sha256"]
    fileio.write_json_atomic(root / hub.SOURCE, record)
    with pytest.raises(InputError, match="is not a textprefbench download record"):
        hub.resolved_revision(root)


def test_downloads_into_one_folder_run_one_after_the_other(fake_hub, tmp_path, monkeypatch, capsys):
    """A download into a --local-dir holds the folder's MANIFEST lock: another one into the same folder, of a commit
    with another MANIFEST.json, waits for it (giving up after hub.LOCK_TIMEOUT), so it cannot replace MANIFEST.json
    between the first one's read and its record, and says which lock it waits for and who holds it; once the first is
    done, the folder holds its commit only."""
    local = tmp_path / "local"
    monkeypatch.setattr(hub, "LOCK_TIMEOUT", 0.2)
    other = json.dumps({**json.loads((fake_hub.remote / "MANIFEST.json").read_text()), "note": "another"}).encode()
    fetch, snapshot = fake_hub.hf_hub_download, fake_hub.snapshot_download

    def hf_hub_download(repo_id, filename, *, revision, **options):
        path = fetch(repo_id, filename, revision=revision, **options)
        if filename == "MANIFEST.json" and revision == OTHER:
            Path(path).write_bytes(other)
        return path

    def snapshot_download(repo_id, *, revision, **options):
        if revision == hub.TESTED_REVISION:  # the second download starts while the first one fetches
            with pytest.raises(InputError, match=r"\.MANIFEST\.lock is held by process"):
                hub.download(local_dir=local, revision=OTHER)
        return snapshot(repo_id, revision=revision, **options)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    root = hub.download(local_dir=local)
    assert (f"Waiting for another download into {root}: {root / datasets.LOCK} is held by process {os.getpid()} on "
            f"{socket.gethostname()}: wait for that writer to finish, or delete the file") in capsys.readouterr().err
    record = json.loads((root / hub.SOURCE).read_text())
    assert (root / "MANIFEST.json").read_bytes() == (fake_hub.remote / "MANIFEST.json").read_bytes()
    assert record["revision"] == hub.TESTED_REVISION
    assert record["manifest_sha256"] == fileio.sha256_file(root / "MANIFEST.json")
    assert not (root / datasets.LOCK).exists()
    with pytest.raises(InputError, match="holds revision c7834ca, not 2222222"):
        hub.download(local_dir=local, revision=OTHER)


def test_a_manifest_changed_during_the_download_is_not_recorded(fake_hub, tmp_path, monkeypatch):
    """source.json is bound to the MANIFEST.json bytes the download read and checked: another program that rewrites
    the file meanwhile (one that takes no lock) stops the download before the record is written."""
    local, snapshot = tmp_path / "local", fake_hub.snapshot_download

    def snapshot_download(*args, local_dir=None, **options):
        found = snapshot(*args, local_dir=local_dir, **options)
        manifest = Path(local_dir) / "MANIFEST.json"
        manifest.write_bytes(manifest.read_bytes() + b"\n")
        return found

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    with pytest.raises(RunStopped, match=f"{local}/MANIFEST.json changed during the download"):
        hub.download(local_dir=local)
    assert not (local / hub.SOURCE).exists() and not (local / datasets.LOCK).exists()


def test_xet_transfer_failure_stops(fake_hub, tmp_path, monkeypatch):
    """hf_xet reports a failed transfer as a plain RuntimeError, raised through huggingface_hub's xet_get: the
    network, not a bug. The same RuntimeError raised elsewhere stays a bug."""
    failure = RuntimeError("Task error: File reconstruction error: CAS Client Error: error sending request")

    def xet_get(*args, **kwargs):  # as huggingface_hub.file_download.xet_get with the Xet server out of reach
        raise failure

    fake_hub.fail = failure
    with pytest.raises(RuntimeError, match="Task error"):
        hub.download(local_dir=tmp_path / "local")
    monkeypatch.setattr(fake_hub, "_copy", xet_get)
    with pytest.raises(RunStopped, match="download from the Hugging Face Hub failed \\(RuntimeError: Task error"):
        hub.download()


def test_hub_failures_that_are_not_the_network(fake_hub, tmp_path):
    fake_hub.fail = EntryNotFoundError("no such file")
    with pytest.raises(InputError, match="lacks a file this textprefbench reads: use the tested revision c7834ca"):
        hub.download(local_dir=tmp_path / "local")
    fake_hub.fail = TypeError("a changed huggingface_hub signature")  # a bug, not the network: not hidden
    with pytest.raises(TypeError):
        hub.download(local_dir=tmp_path / "local")


def test_network_errors_names_the_http_client_in_use():
    errors = hub._network_errors()
    assert OSError in errors and RuntimeError in errors
    for name in ("httpx", "httpx2"):
        if name in sys.modules:
            assert sys.modules[name].HTTPError in errors


def _closed_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


REAL_HUB_SCRIPT = """
import json, sys, tempfile, time
from pathlib import Path
time.sleep = lambda seconds: None  # huggingface_hub's retries, without the waits
import fakes
from textprefbench import hub
from textprefbench.errors import RunStopped
full = fakes.make_dataset_dir(Path(tempfile.mkdtemp()) / "data", datasets=["amazon_x"], baselines=False,
                              linking=False)  # every file on disk, which the Hub client then returns
results = []
for revision in ("main", hub.TESTED_REVISION):
    for local in (None, tempfile.mkdtemp(), full):
        try:
            hub.download(revision=revision, local_dir=local)
            results.append("no error")
        except RunStopped as error:
            results.append("RunStopped: " + str(error))
        except Exception as error:
            results.append(f"{type(error).__module__}.{type(error).__name__}: {error}")
print(json.dumps(results + [(full / hub.SOURCE).exists()]))
"""


def test_network_failure_with_the_real_huggingface_hub(tmp_path, loopback_only):
    """The installed huggingface_hub, against an endpoint that refuses connections: RunStopped for a branch and a
    commit, without local_dir and with an empty or a full one, which gets no record (in a subprocess: the endpoint
    is read at import)."""
    result = run_script(REAL_HUB_SCRIPT, cwd=tmp_path,
                        drop=("HF_HUB_OFFLINE", "TEXTPREFBENCH_DATA", "HF_HUB_CACHE", "HF_DATASETS_CACHE"),
                        HF_HOME=str(tmp_path / "hf"), HF_ENDPOINT=f"http://127.0.0.1:{_closed_port()}",
                        TMPDIR=str(tmp_path), HF_HUB_DISABLE_TELEMETRY="1")
    assert result.returncode == 0, result.stderr[-2000:]
    *results, recorded = json.loads(result.stdout.splitlines()[-1])
    assert len(results) == 6 and not recorded
    for outcome in results:
        assert outcome.startswith("RunStopped: download from the Hugging Face Hub failed ("), outcome


def test_parts():
    with pytest.raises(InputError, match="unknown part weights: use core, baselines, linking or all"):
        hub.download(include=["weights"])
    assert hub._parts(["linking", "core"])[0] == ["core", "linking"] and hub._parts("all")[0] == list(hub.PARTS)
    assert hub.part_of("data/core/x/candidates/test.parquet") == "core"
    assert hub.part_of("linking/keys/x/user_order_test.npy") == "core"
    assert hub.part_of("linking/keys/x/item_keys.bin") == "linking"
    assert hub.part_of("predictions/x/luna.parquet") == "baselines" and hub.part_of("README.md") is None


def test_locate_order(fake_hub, fake_benchmark, tmp_path, monkeypatch, capsys):
    assert hub.locate(fake_benchmark) == fake_benchmark.resolve()
    with pytest.raises(InputError, match="--data .* holds no MANIFEST.json"):
        hub.locate(tmp_path)
    monkeypatch.setenv("TEXTPREFBENCH_DATA", str(fake_benchmark))
    assert hub.locate() == fake_benchmark.resolve() and not fake_hub.calls
    monkeypatch.setenv("TEXTPREFBENCH_DATA", str(tmp_path))
    with pytest.raises(InputError, match="TEXTPREFBENCH_DATA .* holds no MANIFEST.json"):
        hub.locate()
    monkeypatch.delenv("TEXTPREFBENCH_DATA")
    with pytest.raises(InputError, match="not in the Hugging Face cache and the network is off"):
        hub.locate(offline=True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(InputError, match="network is off"):
        hub.locate()
    monkeypatch.delenv("HF_HUB_OFFLINE")
    root = hub.locate()  # not cached: downloaded
    assert root == fake_hub.snapshot(hub.TESTED_REVISION) and any(c[0] == "snapshot" for c in fake_hub.calls)
    fake_hub.calls.clear()
    assert hub.locate() == root and not fake_hub.calls  # cached commit: no network
    with pytest.raises(InputError, match=r"run `textprefbench download --revision main` with network"):
        hub.locate(revision="main", offline=True)  # a download by commit does not tell which commit main is
    assert not fake_hub.calls
    assert hub.locate(include=["baselines"]) == root and any(c[0] == "snapshot" for c in fake_hub.calls)
    capsys.readouterr()
    hub.locate(revision=OTHER)
    assert "untested" in capsys.readouterr().err


def test_a_given_revision_must_be_the_folders(fake_hub, fake_benchmark_copy, monkeypatch):
    """--revision with --data or TEXTPREFBENCH_DATA is checked against the folder, never ignored."""
    root = fake_benchmark_copy
    with pytest.raises(InputError, match=f"--revision {OTHER} does not apply to --data .*, which records no revision"):
        hub.locate(root, revision=OTHER)
    monkeypatch.setenv("TEXTPREFBENCH_DATA", str(root))
    with pytest.raises(InputError, match="--revision main does not apply to TEXTPREFBENCH_DATA"):
        hub.locate(revision="main")
    assert hub.locate() == root.resolve()
    with pytest.raises(InputError, match=f"--revision {hub.TESTED_REVISION} does not apply to TEXTPREFBENCH_DATA"):
        hub.locate(revision=hub.TESTED_REVISION)
    record(root, OTHER)
    assert hub.locate(revision=OTHER) == root.resolve()
    assert hub.locate(revision="dev") == root.resolve()  # a branch, resolved online
    with pytest.raises(InputError, match="TEXTPREFBENCH_DATA .* holds revision 2222222, not main: leave out "
                                         "--revision, or pass a download of main"):
        hub.locate(revision="main")
    with pytest.raises(InputError, match="offline, --revision dev cannot be checked against TEXTPREFBENCH_DATA"):
        hub.locate(revision="dev", offline=True)
    monkeypatch.setattr(hub, "resolved_revision", lambda folder: None)  # a plain copy of a known MANIFEST.json
    monkeypatch.setattr("textprefbench.identity.known_manifest",
                        lambda digest: {"revision": "3" * 40, "revisions": ["3" * 40, OTHER]})
    assert hub.locate(revision=OTHER, offline=True) == root.resolve()


def test_resolved_revision(tmp_path):
    snapshot = tmp_path / hub.CACHE_FOLDER / "snapshots" / OTHER
    snapshot.mkdir(parents=True)
    assert hub.resolved_revision(snapshot) == OTHER
    other_repo = tmp_path / "datasets--someone--else" / "snapshots" / OTHER
    other_repo.mkdir(parents=True)
    assert hub.resolved_revision(other_repo) is None and hub.resolved_revision(tmp_path) is None
    record(tmp_path, OTHER)
    assert hub.resolved_revision(tmp_path) == OTHER
    fileio.write_json_atomic(tmp_path / hub.SOURCE, {"repo": hub.REPO_ID, "revision": "main", "parts": ["core"]})
    with pytest.raises(InputError, match="is not a textprefbench download record"):
        hub.resolved_revision(tmp_path)


def test_check_file_hashes_once(tmp_path, monkeypatch):
    path = tmp_path / "a.bin"
    path.write_bytes(b"abc")
    os.utime(path, (time.time() - 60,) * 2)  # settled: its timestamp tells versions apart
    entry = {"bytes": 3, "sha256": fileio.sha256_file(path)}
    hashed = []
    real = fileio.sha256_file
    monkeypatch.setattr(fileio, "sha256_file", lambda p: hashed.append(p) or real(p))
    assert hub.check_file(tmp_path, "a.bin", entry) == path
    hub.check_file(tmp_path, "a.bin", entry)
    assert len(hashed) == 1
    path.write_bytes(b"abd")
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 10 ** 9))  # same size, new mtime
    with pytest.raises(IntegrityError, match="a.bin differs from MANIFEST.json: copy it again from where .* came "
                                             "from, or download the benchmark with `textprefbench download "
                                             "--local-dir DIR` and pass --data DIR"):
        hub.check_file(tmp_path, "a.bin", entry, revision=None)
    assert len(hashed) == 2
    path.write_bytes(b"abcd")
    with pytest.raises(IntegrityError):
        hub.check_file(tmp_path, "a.bin", entry)
    assert len(hashed) == 2  # a size mismatch needs no hashing
    with pytest.raises(InputError, match="b.bin is missing from"):
        hub.check_file(tmp_path, "b.bin", entry)


def test_check_file_compares_the_size_at_every_call(tmp_path):
    """A digest checked before is the file's, not the entry's: a size or digest the entry lacks or contradicts is
    refused also once the file has been hashed."""
    path = tmp_path / "a.bin"
    path.write_bytes(b"abc")
    os.utime(path, (time.time() - 60,) * 2)  # settled: its digest is kept
    entry = {"bytes": 3, "sha256": fileio.sha256_file(path)}
    assert hub.check_file(tmp_path, "a.bin", entry) == path
    for other in ({**entry, "bytes": 7}, {"sha256": entry["sha256"]}, {"bytes": 3}, {}):
        with pytest.raises(IntegrityError, match="a.bin differs from MANIFEST.json"):
            hub.check_file(tmp_path, "a.bin", other)


def test_check_file_sees_a_rewrite_with_the_same_mtime(tmp_path):
    """On a file system with coarse timestamps (1 s on Lustre), a file rewritten with the same size right after a
    check can keep its mtime: a file that young is hashed at every check."""
    path = tmp_path / "a.bin"
    path.write_bytes(b"abc")
    entry = {"bytes": 3, "sha256": fileio.sha256_file(path)}
    hub.check_file(tmp_path, "a.bin", entry)
    stat = path.stat()
    path.write_bytes(b"abd")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))  # the same timestamp as before the rewrite
    with pytest.raises(IntegrityError, match="a.bin differs from MANIFEST.json"):
        hub.check_file(tmp_path, "a.bin", entry)


def test_fetch_only_for_downloads(tmp_path):
    assert hub.fetch(tmp_path, "weights/x/als-1.npz", hub.TESTED_REVISION) is None


def test_is_offline(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    assert not hub.is_offline() and hub.is_offline(True) and not hub.is_offline(False)
    for value, expected in (("1", True), ("true", True), ("ON", True), ("0", False), ("", False)):
        monkeypatch.setenv("HF_HUB_OFFLINE", value)
        assert hub.is_offline() is expected and hub.is_offline(False) is False


@pytest.mark.parametrize("terminal", [False, True])
def test_progress_bars_only_on_a_terminal(monkeypatch, terminal):
    """In a log (stderr not a terminal) the Hub client draws no progress bars; afterwards they
    are as before. HF_HUB_DISABLE_PROGRESS_BARS, when set, is left to decide."""
    from huggingface_hub.utils import are_progress_bars_disabled

    monkeypatch.delenv("HF_HUB_DISABLE_PROGRESS_BARS", raising=False)
    monkeypatch.setattr(sys, "stderr", SimpleNamespace(isatty=lambda: terminal, write=sys.__stderr__.write))
    before = are_progress_bars_disabled()
    assert hub._hub_call(are_progress_bars_disabled, hub.TESTED_REVISION) is (before or not terminal)
    assert are_progress_bars_disabled() is before
    with pytest.raises(ValueError, match="a bug"):  # a bug propagates, and the bars are as before
        hub._hub_call(lambda: (_ for _ in ()).throw(ValueError("a bug")), hub.TESTED_REVISION)
    assert are_progress_bars_disabled() is before
    monkeypatch.setenv("HF_HUB_DISABLE_PROGRESS_BARS", "0")
    assert hub._hub_call(are_progress_bars_disabled, hub.TESTED_REVISION) is before
