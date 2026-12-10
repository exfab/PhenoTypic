"""Tests for the docs retention machinery: slot archiving, its CI wiring, and the version pin."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / ".github" / "scripts"
DOCS_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "docs.yml"
PUBLISH_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "publish_to_pypi.yml"
MAKEFILE = REPO_ROOT / "docs" / "Makefile"

#: gh-pages root as of tip af950f87 (2026-12-10), plus the stray root folders.
REAL_LAYOUT = [
    "experimental",
    "v0.15.0",
    "v0.15.1",
    "v0.17.0",
    "v0.17.1",
    "v0.17.2",
    "v0.17.3",
    "v0.18.1",
    "v0.19.0",
    "v0.20.1",
    "v0.20.2",
    "v0.21.0",
    "_static",
    "api_reference",
    ".doctrees",
]


def _load_archive_module():
    """Import the archive script the way CI runs it: with its folder on sys.path."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(
        "archive_docs_versions", SCRIPTS / "archive_docs_versions.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


archive = _load_archive_module()


# --------------------------------------------------------------------------- selection


def test_real_layout_keeps_the_three_newest_releases() -> None:
    assert archive.select_slots_to_archive(REAL_LAYOUT, 3) == [
        "v0.15.0",
        "v0.15.1",
        "v0.17.0",
        "v0.17.1",
        "v0.17.2",
        "v0.17.3",
        "v0.18.1",
        "v0.19.0",
    ]


def test_versions_compare_numerically_not_as_strings() -> None:
    assert archive.select_slots_to_archive(["v0.9.0", "v0.10.0", "v0.11.0", "v0.12.0"], 3) == [
        "v0.9.0"
    ]


def test_prereleases_do_not_count_toward_keep() -> None:
    names = ["v2.0.0rc1", "v1.2.0", "v1.1.0b2", "v1.1.0", "v1.0.0", "v0.9.0b1"]
    # Floor is v1.1.0 (2nd newest stable); v2.0.0rc1 is newer, so it stays.
    assert archive.select_slots_to_archive(names, 2) == ["v0.9.0b1", "v1.0.0", "v1.1.0b2"]


def test_nothing_selected_at_or_below_keep() -> None:
    assert archive.select_slots_to_archive(["experimental", "v0.20.2", "v0.21.0"], 3) == []
    assert archive.select_slots_to_archive(["v0.19.0", "v0.20.2", "v0.21.0"], 3) == []


@pytest.mark.parametrize("keep", [0, -1])
def test_keep_below_one_is_refused(keep: int) -> None:
    with pytest.raises(ValueError):
        archive.select_slots_to_archive(REAL_LAYOUT, keep)


# ------------------------------------------------------------------- archive against git


class FakeGitHub:
    """An in-memory stand-in for the git-data endpoints the script calls."""

    def __init__(self, existing_branch_tree: dict[str, str] | None = None) -> None:
        self.calls: list[tuple[str, str, dict | None]] = []
        self.trees: dict[str, list[dict]] = {}
        self.commits: dict[str, dict] = {}
        self.refs: dict[str, str] = {}
        self.fail_on: str | None = None
        if existing_branch_tree is not None:
            tree_sha = self._store_tree(
                [{"path": p, "mode": "040000", "type": "tree", "sha": s} for p, s in existing_branch_tree.items()]
            )
            self.refs["docs-archive"] = self._store_commit({"tree": tree_sha, "parents": []})

    @staticmethod
    def _sha(payload: object) -> str:
        return hashlib.sha1(repr(payload).encode()).hexdigest()

    def _store_tree(self, entries: list[dict]) -> str:
        sha = self._sha(sorted((e["path"], e["sha"]) for e in entries))
        self.trees[sha] = entries
        return sha

    def _store_commit(self, body: dict) -> str:
        sha = self._sha(body)
        self.commits[sha] = body
        return sha

    def __call__(self, method: str, path: str, payload: dict | None = None) -> dict:
        self.calls.append((method, path, payload))
        if self.fail_on and self.fail_on in f"{method} {path}":
            raise archive.GhApiError(f"simulated failure on {method} {path}", 500)
        if method == "GET" and "/git/ref/heads/" in path:
            branch = path.rsplit("/git/ref/heads/", 1)[1]
            if branch not in self.refs:
                raise archive.GhApiError("Not Found", 404)
            return {"object": {"sha": self.refs[branch]}}
        if method == "GET" and "/git/commits/" in path:
            return {"tree": {"sha": self.commits[path.rsplit("/", 1)[1]]["tree"]}}
        if method == "POST" and path.endswith("/git/trees"):
            base = {e["path"]: e for e in self.trees.get(payload.get("base_tree"), [])}
            for entry in payload["tree"]:
                base[entry["path"]] = entry
            sha = self._store_tree(list(base.values()))
            return {"sha": sha, "tree": list(base.values())}
        if method == "POST" and path.endswith("/git/commits"):
            return {"sha": self._store_commit(payload)}
        if method == "POST" and path.endswith("/git/refs"):
            self.refs[payload["ref"].removeprefix("refs/heads/")] = payload["sha"]
            return {"object": {"sha": payload["sha"]}}
        if method == "PATCH" and "/git/refs/heads/" in path:
            self.refs[path.rsplit("/git/refs/heads/", 1)[1]] = payload["sha"]
            return {"object": {"sha": payload["sha"]}}
        raise AssertionError(f"unexpected call {method} {path}")

    def posted_tree(self) -> dict:
        return next(p for m, path, p in self.calls if m == "POST" and path.endswith("/git/trees"))


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


@pytest.fixture
def gh_pages(tmp_path: Path) -> Path:
    """A committed gh-pages-like checkout: four release slots and experimental."""
    root = tmp_path / "gh-pages"
    root.mkdir()
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "test@example.invalid")
    _git(root, "config", "user.name", "test")
    for slot in ["experimental", "v0.19.0", "v0.20.1", "v0.20.2", "v0.21.0"]:
        (root / slot).mkdir()
        (root / slot / "index.html").write_text(f"<p>{slot}</p>")
    (root / "versions.json").write_text("[]")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "seed")
    return root


def test_archive_sends_head_tree_shas_and_creates_the_branch(gh_pages: Path, monkeypatch) -> None:
    fake = FakeGitHub()
    monkeypatch.setattr(archive, "_gh_api", fake)
    expected_sha = _git(gh_pages, "rev-parse", "HEAD:v0.19.0")

    removed = archive.archive_old_slots(gh_pages, 3, "exfab/PhenoTypic")

    assert removed == ["v0.19.0"]
    tree = fake.posted_tree()
    assert "base_tree" not in tree
    assert tree["tree"] == [{"path": "v0.19.0", "mode": "040000", "type": "tree", "sha": expected_sha}]
    commit = next(p for m, path, p in fake.calls if path.endswith("/git/commits") and m == "POST")
    assert commit["parents"] == []
    assert ("POST", "repos/exfab/PhenoTypic/git/refs") in [(m, p) for m, p, _ in fake.calls]
    assert not (gh_pages / "v0.19.0").exists()
    assert (gh_pages / "v0.20.1").is_dir()


def test_archive_builds_on_an_existing_branch(gh_pages: Path, monkeypatch) -> None:
    fake = FakeGitHub(existing_branch_tree={"v0.15.0": "a" * 40})
    old_tip = fake.refs["docs-archive"]
    monkeypatch.setattr(archive, "_gh_api", fake)

    archive.archive_old_slots(gh_pages, 3, "exfab/PhenoTypic")

    assert "base_tree" in fake.posted_tree()
    commit = next(p for m, path, p in fake.calls if path.endswith("/git/commits") and m == "POST")
    assert commit["parents"] == [old_tip]
    patch = next(p for m, _, p in fake.calls if m == "PATCH")
    assert patch["force"] is False
    final_tree = {e["path"] for e in fake.trees[fake.commits[fake.refs["docs-archive"]]["tree"]]}
    assert final_tree == {"v0.15.0", "v0.19.0"}


@pytest.mark.parametrize("failing", ["POST repos/exfab/PhenoTypic/git/trees", "/git/commits", "/git/refs"])
def test_api_failure_removes_nothing(gh_pages: Path, monkeypatch, failing: str) -> None:
    fake = FakeGitHub()
    fake.fail_on = failing
    monkeypatch.setattr(archive, "_gh_api", fake)

    with pytest.raises(archive.GhApiError):
        archive.archive_old_slots(gh_pages, 3, "exfab/PhenoTypic")

    assert (gh_pages / "v0.19.0").is_dir()


def test_tree_mismatch_removes_nothing(gh_pages: Path, monkeypatch) -> None:
    fake = FakeGitHub()

    def lying_api(method, path, payload=None):
        reply = fake(method, path, payload)
        if method == "POST" and path.endswith("/git/trees"):
            reply = {"sha": reply["sha"], "tree": []}
        return reply

    monkeypatch.setattr(archive, "_gh_api", lying_api)
    with pytest.raises(RuntimeError, match="v0.19.0"):
        archive.archive_old_slots(gh_pages, 3, "exfab/PhenoTypic")
    assert (gh_pages / "v0.19.0").is_dir()
    assert not any(path.endswith("/git/commits") and m == "POST" for m, path, _ in fake.calls)


def test_uncommitted_old_slot_stays_in_place(gh_pages: Path, monkeypatch, capsys) -> None:
    (gh_pages / "v0.18.1").mkdir()
    (gh_pages / "v0.18.1" / "index.html").write_text("rebuilt from an old tag")
    fake = FakeGitHub()
    monkeypatch.setattr(archive, "_gh_api", fake)

    removed = archive.archive_old_slots(gh_pages, 3, "exfab/PhenoTypic")

    assert removed == ["v0.19.0"]
    assert (gh_pages / "v0.18.1").is_dir()
    assert "::warning::v0.18.1" in capsys.readouterr().out
    assert [e["path"] for e in fake.posted_tree()["tree"]] == ["v0.19.0"]


def test_dry_run_makes_no_calls_and_removes_nothing(gh_pages: Path, monkeypatch, capsys) -> None:
    fake = FakeGitHub()
    monkeypatch.setattr(archive, "_gh_api", fake)

    assert archive.main([str(gh_pages), "--keep", "3", "--dry-run"]) == 0

    assert fake.calls == []
    assert (gh_pages / "v0.19.0").is_dir()
    assert "Archiving to docs-archive: v0.19.0" in capsys.readouterr().out


def test_nothing_to_archive_makes_no_calls(gh_pages: Path, monkeypatch) -> None:
    fake = FakeGitHub()
    monkeypatch.setattr(archive, "_gh_api", fake)
    assert archive.archive_old_slots(gh_pages, 4, "exfab/PhenoTypic") == []
    assert fake.calls == []


# --------------------------------------------------------------------------- CI wiring


def _deploy_steps() -> list[dict]:
    return yaml.safe_load(DOCS_WORKFLOW.read_text(encoding="utf-8"))["jobs"]["deploy"]["steps"]


def _step_index(steps: list[dict], needle: str) -> int:
    matches = [i for i, s in enumerate(steps) if needle in s.get("run", "")]
    assert len(matches) == 1, needle
    return matches[0]


def test_archive_step_runs_after_packaging_and_before_regen_and_push() -> None:
    steps = _deploy_steps()
    archive_at = _step_index(steps, "archive_docs_versions.py")
    assert _step_index(steps, "pip install --quiet packaging") < archive_at
    assert archive_at < _step_index(steps, "regen_versions_json.py")
    assert archive_at < _step_index(steps, "git push origin gh-pages")
    step = steps[archive_at]
    assert step["env"]["GH_TOKEN"] == "${{ github.token }}"
    assert '--keep "${DOCS_KEEP_RELEASES}"' in step["run"]
    job = yaml.safe_load(DOCS_WORKFLOW.read_text(encoding="utf-8"))["jobs"]["deploy"]
    assert job["env"]["DOCS_KEEP_RELEASES"] == 3
    assert job["permissions"]["contents"] == "write"


def test_slot_copy_excludes_and_deletes_doctrees() -> None:
    steps = _deploy_steps()
    copy = steps[_step_index(steps, "rsync -a")]["run"]
    assert "--exclude=/.doctrees/" in copy
    assert "--delete-excluded" in copy


def test_makefile_keeps_doctrees_out_of_the_html_output() -> None:
    build_lines = [line for line in MAKEFILE.read_text(encoding="utf-8").splitlines() if line.strip().startswith("sphinx-build")]
    assert build_lines and all("-d build/doctrees" in line for line in build_lines)


def test_publish_runs_only_for_v_tags_and_checks_the_version() -> None:
    job = yaml.safe_load(PUBLISH_WORKFLOW.read_text(encoding="utf-8"))["jobs"]["deploy"]
    assert "startsWith(github.event.release.tag_name, 'v')" in job["if"]
    names = [s.get("name", "") for s in job["steps"]]
    guard_at = next(i for i, n in enumerate(names) if n.startswith("Require the release tag"))
    assert guard_at < names.index("Build package")
    guard = job["steps"][guard_at]
    assert guard["env"]["TAG_NAME"] == "${{ github.event.release.tag_name }}"
    assert "${{" not in guard["run"]
    assert '"$TAG_NAME" != "v${VERSION}"' in guard["run"]


def test_version_is_0_21_1() -> None:
    """0.21.1 republishes 0.21.0, whose PyPI file names a data release took first."""
    import phenotypic

    assert phenotypic.__version__ == "0.21.1"
