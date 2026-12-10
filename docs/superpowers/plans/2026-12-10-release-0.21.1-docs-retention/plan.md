# Publish PhenoTypic 0.21.1 and bring the docs site under the GitHub Pages limit

Source: the 2026-12-10 handoff, recorded here as the plan. A log of what each
session did is at the end; the plan text above it is unchanged except where the
log says so.

## Goal

The maintainer asked for three things on 2026-12-10:

1. Bump PhenoTypic to **0.21.1** and **publish it** (GitHub release, PyPI upload, docs).
2. **Keep the documentation for old versions available in a repository.**
3. **Show only the latest 3 versions** on the live docs site.

Done means: `pip install phenotypic==0.21.1` installs the code at the v0.21.1 tag; the
"pages build and deployment" workflow succeeds; the version switcher at
https://exfab.github.io/PhenoTypic/ lists `experimental (main)` plus the 3 newest
releases; every older version's files are on a `docs-archive` branch; and the CI changes
that keep both problems from recurring are on `main`.

`main` is protected (pull request with 1 approving review required, and `lock_branch`
enabled), so the change lands through a PR the maintainer approves.

## Background (verified 2026-12-10)

### PyPI: the 0.21.0 file names were already taken

- `publish_to_pypi.yml` ran on **every** published release and never checked the tag.
- The `data-v2` sample-data release (published 2026-11-20, target `main`) triggered run
  44658106698 at `433dda8e`, where `__version__` was already `"0.21.0"`, and uploaded
  wheel and sdist to https://pypi.org/project/phenotypic/0.21.0/.
- The real `v0.21.0` release (2026-12-09, `9b4ec15e`, 166 commits later) ran
  48386542781 and twine got `400 Bad Request`: PyPI never accepts a file name twice. So
  PyPI's 0.21.0 is stale code and cannot be replaced; 0.21.1 is the fix.
- Earlier evidence of the same gap: the `v0.19.0` release uploaded `0.20.0`.
- For a `release` event GitHub runs the workflow file **from the tagged commit**, so the
  guard only protects releases whose target contains it; data releases target `main`.

### Docs: gh-pages is ~13 GB, over the 10 GB Pages limit

- The `docs` workflow succeeds; the separate "pages build and deployment" workflow
  fails at `actions/deploy-pages` ("total size is less than 10GB"). Last success
  2026-10-01 (run 36903857440); 11 failures since 2026-10-07 (latest 48397815250).
- gh-pages at `af950f87` holds 11 release slots plus `experimental`, 1.1–1.2 GB each,
  plus an old unversioned root build (~310 MB).
- In the v0.21.0 slot (1,168 MB): `.doctrees/` is 688 MB (59%), copied notebooks 193 MB,
  HTML 355 MB. `.doctrees` is Sphinx's build cache and is never served.
- Cause: `docs/Makefile:40` ran `sphinx-build -n -b html source build/html` without
  `-d`, so the cache went to `build/html/.doctrees`, which the deploy job rsyncs.
- The switcher reads the root `versions.json`, built by
  `.github/scripts/regen_versions_json.py` from the `v*`/`experimental` folders present.

## Decisions (revisit only with the maintainer)

- **Archive location:** a `docs-archive` branch in the same repository, whose commits
  reference the slots' existing tree objects (no new storage, no transfer).
- **"Latest 3" means 3 stable releases**; `experimental` is shown in addition. A
  pre-release newer than the oldest kept stable release stays visible; anything older is
  archived. *Open: confirm `experimental` does not count toward the 3.*
- `.doctrees` folders are dropped from live slots; archived copies keep them.
- The old root-level build is archived under `legacy-root/`.
- Known consequence: links to archived versions on exfab.github.io will 404.

## Work items

1. **Version bump** — `src/phenotypic/__init__.py:17` to `"0.21.1"`; move the pin test
   (`test_version_is_0_21_0` out of `tests/unit/cli/test_cli_slurm_submission_summary.py`,
   `test_version_is_0_21_1` into the new test module). Leave `versionadded`/`versionchanged`
   notes and `"phenotypic_version": "0.21.0"` fixtures alone.
2. **`docs/Makefile`** — `sphinx-build -n -b html -d build/doctrees source build/html`.
3. **`publish_to_pypi.yml`** — job `if:` gains `startsWith(github.event.release.tag_name, 'v')`;
   a step before "Build package" fails unless the tag equals `v<installed version>`, with the
   tag passed through `env:`. Leave the old `checkout@v3` / `setup-python@v4` pins.
4. **`docs.yml` deploy job** — `DOCS_KEEP_RELEASES: 3`; rsync with
   `--delete --delete-excluded --exclude=/.doctrees/`; an archive step after the packaging
   install and before the regen step, with `GH_TOKEN: ${{ github.token }}`; header comment.
5. **`.github/scripts/archive_docs_versions.py` + tests** in `tests/unit/ci/` —
   `select_slots_to_archive(names, keep)` (floor = `keep`-th newest stable; select every
   parsed slot `< floor`; `ValueError` for `keep < 1`); tree SHAs from the gh-pages
   checkout's `HEAD`, an uncommitted slot warned about and left in place; archive via the
   git-data API (get ref → base tree → `POST git/trees` → check entries → `POST git/commits`
   → `PATCH` ref `force: false` or `POST git/refs`); delete folders only after the ref
   update. CLI `<root> --keep N [--repo] [--branch] [--dry-run]`.
6. **One-time gh-pages cleanup, before the release** — through the git-data API: archive
   the 8 slots v0.15.0 … v0.19.0 and the legacy root build (under `legacy-root/`, plus a
   README) to `docs-archive`; confirm every archived path at its original SHA; then one
   trimmed gh-pages tree (archived paths, legacy paths and the kept slots' `.doctrees`
   removed; `versions.json`/`index.html` regenerated for `experimental`, v0.20.1, v0.20.2,
   v0.21.0), committed on the tip with `force: false`. Confirm "pages build and deployment"
   succeeds. Estimate (unmeasured): ~0.5 GB per kept slot, ~2 GB total.
7. **Release** — PR (items 1–5) approved and merged; release `v0.21.1` created on the merge
   commit with a user token (a `GITHUB_TOKEN`-created release starts no workflows). Verify:
   PyPI 0.21.1 has wheel + sdist; the publish log shows "Release tag v0.21.1 matches package
   version 0.21.1"; the docs deploy log shows `Archiving to docs-archive: v0.20.1`;
   `docs-archive` holds v0.20.1; Pages deploy succeeds; live `versions.json` lists
   `experimental`, `v0.21.1` (preferred), `v0.21.0`, `v0.20.2`.

## Not yet verified

- Neither the archive script nor the cleanup has run against the real GitHub API.
- Whether `lock_branch` on `main` also blocks PR merges.
- gh-pages history still holds every old blob, so full clones stay large; rewriting it
  would need a force-push and was not requested.

## Session log

### 2026-12-09 (this machine: HPCC, branch `release/0.21.1-docs-retention`)

Done:

- Items 1–5 committed as `769a7128d`, on top of `main` at `9b4ec15e`. 20 tests in
  `tests/unit/ci/test_docs_version_archive.py` pass, alongside the shard manifest test and
  the slurm-summary module (40 in all); ruff is clean.
- Mutation checks: changing `version < floor` to `<=` failed 6 tests; deleting folders
  before the archive call failed 4; skipping the tree-entry check failed 1.
- The publish workflow was re-indented to two spaces. Parsing old and new with
  `yaml.safe_load` shows that only the job `if:` and the new guard step differ; every `run:`
  block is byte-identical after YAML dedent.
- Item 6 is scripted as `cleanup_gh_pages.py` in this folder: dry run by default, writes
  only with `--execute`, refuses on an unrecognised root entry, and checks the trimmed tree
  before moving gh-pages. Smoke-tested against an in-memory fake of the API and layout;
  **not yet run against GitHub**.

Deviation from the plan text:

- Item 5 specified `git rev-parse --verify --quiet HEAD:<slot>`. The script uses
  `git ls-tree HEAD -- <slot>` instead, which also confirms the entry is a tree. (An
  attempt to add `^{tree}` to the rev-parse form failed: after the colon git reads the
  suffix as part of the path.)

Not done here, and why:

- `actionlint`: no binary on HPCC, and its installer cannot download one (blocked/SSL).
  The workflows are parsed by the tests; CI's own checks still have to pass on the PR.
- PR, cleanup and release: the `gh` token on this machine is invalid, so no API calls.
  The branch itself was pushed over SSH (`~/.ssh/github_agent`), workflow changes
  included: the `workflow` scope applies only to OAuth/PAT pushes, not to SSH keys.

### 2026-12-10 (macOS workstation, worktree of `release/0.21.1-docs-retention` at `43e0a8779`)

Decision closed: the maintainer confirmed that **`experimental` stays live in addition
to the 3 stable releases** and does not count toward them. That is what
`select_slots_to_archive` already does, so no code changed.

Done, in order:

- Local checks re-run: 40 passed; ruff clean; `uvx --from actionlint-py actionlint`
  reported only the existing `checkout@v3` / `setup-python@v4` warnings.
- Live refs matched the handoff: `main` and `v0.21.0` at `9b4ec15e`, gh-pages at
  `af950f87`, no `docs-archive`.
- PR exfab/PhenoTypic#289 opened. The maintainer asked for an admin merge, done with
  `gh pr merge --admin --merge` while PR CI was still pending, at merge commit
  `01262c851e49d1f93d47b874128a936af84e637f`. `lock_branch` did not block it. CI on
  main afterwards: `run-pytest` 48452904822 success, `docs` 48452904823 success.
- Cleanup dry run printed exactly the expected archive/keep sets, with an estimated 1.86 GB
  of uncompressed files in the kept slots. With the maintainer's approval, `--execute`:
  `docs-archive` created at `e9c7e2307118615189f583ca45ef7ac68d4e7498` (29 archived
  paths verified at their original SHAs); gh-pages moved `af950f87` → `3a241311`.
- Both API questions came out as hoped: `sha: null` deleted nested `<slot>/.doctrees`
  (none left in the 4 kept slots, checked through the contents API), and
  `legacy-root/<name>` entries created the subfolder (21 entries).
- "pages build and deployment" 48452700790 succeeded, the first success since 2026-10-01.
  **Measured artifact: 0.675 GB** (compressed `github-pages` artifact). The ~2 GB guess
  was too high, because `.doctrees` was most of each slot and the artifact is compressed.
- The main `docs` run's archive step ran with nothing to archive and pushed gh-pages;
  Pages run 48460448062 succeeded.
- Release `v0.21.1` created on `01262c85` with the user token. Publish to PyPI
  48460577389: "Release tag v0.21.1 matches package version 0.21.1"; uploaded
  `phenotypic-0.21.1-py3-none-any.whl` and `phenotypic-0.21.1.tar.gz`; both appear in
  `https://pypi.org/pypi/phenotypic/0.21.1/json`.
- Tag `docs` run 48460576968: "Archiving to docs-archive: v0.20.1" (tree `256ef5ba`).
  The workflow's `GITHUB_TOKEN` can write `docs-archive`, and `docs-archive` now also
  holds `v0.20.1`. Pages run 48467669113 succeeded, with an artifact of 0.678 GB.
- Live `versions.json`: `experimental`, `v0.21.1` (preferred), `v0.21.0`, `v0.20.2`.

Differences from the plan:

- Work happened in a separate git worktree, because the main checkout had unrelated
  uncommitted changes.
- The merge was an admin merge requested by the maintainer, not a reviewed approval.
- `~/.claude/tools/render_md_artifact.py` is not on this machine, so
  `plan.html` was **not** re-rendered and is now behind this log.

The "Not yet verified" list above is resolved except for the gh-pages history note:
old blobs remain in gh-pages history, so full clones stay large.
