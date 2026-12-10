"""Move old release slots off gh-pages onto a ``docs-archive`` branch.

GitHub Pages refuses to deploy a site larger than 10 GB, and every docs
release adds a ~0.5 GB version slot to gh-pages. This script keeps the live
site to the newest ``--keep`` stable releases (plus ``experimental`` and any
pre-release newer than the oldest kept release) and moves every older slot to
a separate branch, so its documentation stays available in the repository.

The move costs no new storage and no transfer: the slot folders on gh-pages
are already git tree objects, so the archive commit simply references them by
SHA through GitHub's git-data REST API (called with ``gh api``). Folders are
removed from the gh-pages working tree only after the archive branch has been
updated; any API error raises, so the caller's ``git push`` never runs.

Reading an archived version::

    git fetch origin docs-archive
    git archive FETCH_HEAD v0.17.3 | tar -x -C <dir>

Usage:
    python archive_docs_versions.py <gh_pages_root> --keep N
        [--repo OWNER/NAME] [--branch docs-archive] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from packaging.version import Version

# The sibling script's folder is on sys.path when this file runs as a script,
# so the slot-naming rules are shared rather than copied.
from regen_versions_json import EXPERIMENTAL_DIR, IGNORED_NAMES, _parse_tag

DEFAULT_BRANCH = "docs-archive"
TREE_MODE = "040000"


class GhApiError(RuntimeError):
    """A ``gh api`` call failed.

    Attributes:
        status: The HTTP status parsed from gh's error output, or ``None``
            when gh failed before getting a response.
    """

    def __init__(self, message: str, status: int | None) -> None:
        super().__init__(message)
        self.status = status


def select_slots_to_archive(names: list[str], keep: int) -> list[str]:
    """Choose the version slots that fall outside the newest ``keep`` releases.

    Only stable releases count toward ``keep``. The oldest kept stable release
    is the floor: every parsed slot (stable or pre-release) older than it is
    selected, so a pre-release newer than the floor stays live. Names that do
    not parse as ``v<PEP 440 version>``, ``experimental`` and the generated
    root files are never selected. Versions are compared as
    ``packaging.version.Version``, never as strings (``v0.9.0 < v0.10.0``).

    Args:
        names: Folder names at the gh-pages root.
        keep: How many stable releases stay live. Must be at least 1.

    Returns:
        The selected names, oldest version first. Empty when there are no more
        than ``keep`` stable releases.

    Raises:
        ValueError: If ``keep`` is less than 1.

    Example:
        >>> select_slots_to_archive(["v0.9.0", "v0.10.0", "v0.11.0", "v0.12.0"], 3)
        ['v0.9.0']
    """
    if keep < 1:
        raise ValueError(f"keep must be at least 1, got {keep}")
    parsed: list[tuple[str, Version]] = []
    for name in names:
        if name in IGNORED_NAMES or name == EXPERIMENTAL_DIR:
            continue
        version = _parse_tag(name)
        if version is not None:
            parsed.append((name, version))
    stable = sorted((v for _, v in parsed if not v.is_prerelease), reverse=True)
    if len(stable) <= keep:
        return []
    floor = stable[keep - 1]
    parsed.sort(key=lambda pair: pair[1])
    return [name for name, version in parsed if version < floor]


def committed_slot_trees(root: Path, slots: list[str]) -> tuple[dict[str, str], list[str]]:
    """Look up each slot's tree SHA in the gh-pages checkout's ``HEAD`` (``git ls-tree``).

    Args:
        root: The gh-pages working tree (a shallow clone is enough).
        slots: Top-level folder names to look up.

    Returns:
        ``(found, missing)``: a ``{slot: tree_sha}`` mapping for slots that
        are committed folders at ``HEAD``, and the slots that are not (for
        example one just built from an old tag and not yet committed).
    """
    found: dict[str, str] = {}
    missing: list[str] = []
    for slot in slots:
        # `HEAD:<path>^{tree}` cannot be used: after the colon git reads the
        # rest, peel suffix included, as the path. ls-tree reports the type.
        result = subprocess.run(
            ["git", "-C", str(root), "ls-tree", "HEAD", "--", slot],
            capture_output=True,
            text=True,
            check=False,
        )
        fields = result.stdout.split(None, 3) if result.returncode == 0 else []
        if len(fields) == 4 and fields[0] == TREE_MODE and fields[1] == "tree" and fields[3].strip() == slot:
            found[slot] = fields[2]
        else:
            missing.append(slot)
    return found, missing


def _gh_api(method: str, path: str, payload: dict | None = None) -> dict:
    """Call the GitHub REST API through ``gh api`` and return the JSON reply.

    Args:
        method: HTTP method, e.g. ``"GET"`` or ``"POST"``.
        path: API path relative to ``https://api.github.com/``.
        payload: JSON body, sent on stdin; ``None`` sends no body.

    Returns:
        The decoded JSON response.

    Raises:
        GhApiError: If gh exits non-zero; ``status`` carries the HTTP code.
    """
    command = ["gh", "api", "--method", method, path]
    stdin = None
    if payload is not None:
        command += ["--input", "-"]
        stdin = json.dumps(payload)
    result = subprocess.run(command, input=stdin, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        match = re.search(r"HTTP (\d{3})", result.stderr)
        status = int(match.group(1)) if match else None
        raise GhApiError(
            f"gh api {method} {path} failed: {result.stderr.strip() or result.stdout.strip()}",
            status,
        )
    return json.loads(result.stdout) if result.stdout.strip() else {}


def branch_tip(repo: str, branch: str) -> str | None:
    """Return the commit SHA a branch points at, or ``None`` if it does not exist.

    Args:
        repo: ``OWNER/NAME``.
        branch: Branch name without ``refs/heads/``.

    Returns:
        The tip commit SHA, or ``None`` on a 404.

    Raises:
        GhApiError: On any failure other than a 404.
    """
    try:
        ref = _gh_api("GET", f"repos/{repo}/git/ref/heads/{branch}")
    except GhApiError as error:
        if error.status == 404:
            return None
        raise
    return ref["object"]["sha"]


def commit_entries_to_branch(repo: str, branch: str, entries: list[dict], message: str) -> str:
    """Add tree entries to a branch as one new commit, creating the branch if absent.

    The new tree is built on top of the branch tip's tree, so earlier archive
    content is kept. The returned tree is checked to hold every top-level
    entry at the requested SHA before the commit is made, and the ref update
    is a fast-forward (``force: false``).

    Args:
        repo: ``OWNER/NAME``.
        branch: Branch name without ``refs/heads/``.
        entries: git-data tree entries (``path``, ``mode``, ``type``, ``sha``).
        message: Commit message.

    Returns:
        The new commit's SHA.

    Raises:
        GhApiError: If any API call fails.
        RuntimeError: If GitHub's tree or ref does not match what was asked.
    """
    tip = branch_tip(repo, branch)
    tree_request: dict = {"tree": entries}
    if tip is not None:
        tree_request["base_tree"] = _gh_api("GET", f"repos/{repo}/git/commits/{tip}")["tree"]["sha"]
    tree = _gh_api("POST", f"repos/{repo}/git/trees", tree_request)

    have = {item["path"]: item["sha"] for item in tree.get("tree", [])}
    # Nested paths and inline-content blobs carry no SHA to check here.
    top_level = [e for e in entries if "/" not in e["path"] and e.get("sha")]
    wrong = [e["path"] for e in top_level if have.get(e["path"]) != e["sha"]]
    if wrong:
        raise RuntimeError(f"new tree {tree.get('sha')} lacks or misplaces: {', '.join(wrong)}")

    commit = _gh_api(
        "POST",
        f"repos/{repo}/git/commits",
        {"message": message, "tree": tree["sha"], "parents": [tip] if tip else []},
    )
    if tip is None:
        ref = _gh_api(
            "POST", f"repos/{repo}/git/refs", {"ref": f"refs/heads/{branch}", "sha": commit["sha"]}
        )
    else:
        ref = _gh_api(
            "PATCH",
            f"repos/{repo}/git/refs/heads/{branch}",
            {"sha": commit["sha"], "force": False},
        )
    if ref.get("object", {}).get("sha") != commit["sha"]:
        raise RuntimeError(f"{branch} did not move to {commit['sha']}: {ref}")
    return commit["sha"]


def archive_trees(repo: str, branch: str, slot_trees: dict[str, str], source: str) -> str:
    """Commit slot folders, by tree SHA, to the archive branch.

    Args:
        repo: ``OWNER/NAME``.
        branch: Archive branch name.
        slot_trees: ``{slot: tree_sha}`` to place at the branch root.
        source: Short description of where the trees came from, for the
            commit message.

    Returns:
        The archive commit's SHA.
    """
    entries = [
        {"path": slot, "mode": TREE_MODE, "type": "tree", "sha": sha}
        for slot, sha in sorted(slot_trees.items())
    ]
    message = f"Archive docs {', '.join(sorted(slot_trees))} from {source}"
    return commit_entries_to_branch(repo, branch, entries, message)


def _head_sha(root: Path) -> str:
    """Return the gh-pages checkout's ``HEAD`` commit, or ``"gh-pages"`` if unknown."""
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return f"gh-pages@{result.stdout.strip()[:12]}" if result.returncode == 0 else "gh-pages"


def archive_old_slots(
    root: Path, keep: int, repo: str | None, branch: str = DEFAULT_BRANCH, dry_run: bool = False
) -> list[str]:
    """Archive and remove the slots beyond the newest ``keep`` stable releases.

    Args:
        root: The gh-pages working tree.
        keep: Stable releases to keep live.
        repo: ``OWNER/NAME``; may be ``None`` only with ``dry_run``.
        branch: Archive branch name.
        dry_run: Report the selection without calling the API or deleting.

    Returns:
        The slots removed from ``root`` (empty in a dry run).

    Raises:
        GhApiError: If an API call fails; nothing has been removed.
        RuntimeError: If GitHub's reply does not match; nothing has been removed.
    """
    names = sorted(entry.name for entry in root.iterdir() if entry.is_dir())
    selected = select_slots_to_archive(names, keep)
    if not selected:
        print(f"Nothing to archive: at most {keep} stable release(s) on gh-pages.")
        return []

    slot_trees, uncommitted = committed_slot_trees(root, selected)
    for slot in uncommitted:
        print(f"::warning::{slot} is not committed on gh-pages; leaving it in place.")
    if not slot_trees:
        return []

    archived = sorted(slot_trees, key=lambda name: selected.index(name))
    print(f"Archiving to {branch}: {', '.join(archived)}")
    for slot in archived:
        print(f"  {slot} tree {slot_trees[slot]}")
    if dry_run:
        print("Dry run: no API calls made, nothing removed.")
        return []
    if not repo:
        raise ValueError("--repo (or $GITHUB_REPOSITORY) is required unless --dry-run")

    commit = archive_trees(repo, branch, slot_trees, _head_sha(root))
    print(f"{branch} is now at {commit}")
    for slot in archived:
        shutil.rmtree(root / slot)
    return archived


def main(argv: list[str] | None = None) -> int:
    """Run the archive step from the command line.

    Args:
        argv: Arguments without the program name; ``None`` reads ``sys.argv``.

    Returns:
        The process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("gh_pages_root", type=Path)
    parser.add_argument("--keep", type=int, required=True)
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY"))
    parser.add_argument("--branch", default=DEFAULT_BRANCH)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    root = args.gh_pages_root.resolve()
    if not root.is_dir():
        print(f"not a directory: {root}", file=sys.stderr)
        return 2
    try:
        archive_old_slots(root, args.keep, args.repo, args.branch, args.dry_run)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
