# Fixes · PA4–PA5 deep review (#283 PR A)

**Review:** `review-pa4-pa5.md` (committed at `42feaf741`): 0 Critical, 1 Important, 6 Minor.
**Code commit:** `930def4a3` (`fix(gui): PA4-PA5 review fixes: ...`). The spec, plan, rendered
HTML and this report are in the docs commit that follows it.
**Lead decisions implemented:** I-1 (refuse, as the CLI does), M-1 (keep, correct the text),
M-4 (accept and document), M-5 (pin the re-emit), M-2/M-3/M-6 (smallest correct fix).

## Finding by finding

### I-1. R's row-named TSV: Browse now refuses it, as the CLI does

- **Code.** `read_metadata_csv_table` (`shell/_metadata_context.py`) raises a `ValueError`
  when a data row has **more** fields than the header:
  `plates.tsv: line 2 has 3 fields but the header has 2. A table written with row names (R's
  write.table default) has one more field per data row than its header; write it with
  row.names = FALSE.`
  It no longer cuts rows to the header width. `metadata_payload_from_path` now logs the
  exception text beside the path and returns `None`, as before for an unreadable table.
- **A shorter row is still padded.** This is a deviation from the brief's wording ("a row
  whose field count differs"), made to follow its rule ("match the CLI's polars reader"). Probe,
  `read_metadata_csv` on this node:
  - R's default output (`"Metadata_ImageName"\t"Strain"`, then `"1"\t"plate1"\t"WT"`):
    `ComputeError: found more fields than defined in 'Schema'`;
  - a short row (`plate1\tWT` under a three-column header): read, the missing field `null`;
  - a CSV row with a trailing empty field: `ComputeError`, the same as the R case.

  Refusing short rows would make Browse refuse a table that the run accepts. That is the same
  disagreement as I-1, in the other direction. `test_a_short_row_is_padded_as_the_cli_fills_it`
  pins that both readers accept a short row.
- **Tests** (`tests/unit/gui/test_tsv_metadata_pickers.py`). The module docstring now names both
  of Review Focus 3's authors.
  - `test_an_r_row_named_tsv_is_refused_by_browse_and_the_cli` writes R's default
    `write.table(sep="\t")` bytes. It asserts that `read_metadata_csv_table` raises with
    `line 2 has 3 fields but the header has 2`, that `metadata_payload_from_path` returns
    `None`, and that the CLI's `read_metadata_csv` raises `ComputeError`.
  - `test_an_r_row_named_tsv_gets_one_verdict_in_browse_and_the_preflight` points a stored
    payload at the R file. It asserts that Browse's lookup reads `unavailable` (before the fix it
    read `no_match`, because the image names had become `"1"`, `"2"`) and that the run console's
    preflight reads `blocked`.
  - The Excel BOM-and-quoted-tab tests are unchanged and pass.
- **What the user sees.** The shared picker's confirm callback (`shell/_callbacks.py:413`) keeps
  the modal open and shows nothing when the payload is `None`. That has been true for every
  unreadable table and is unchanged here; the message reaches the server log. See
  "Out of scope".

### M-1. The two-snapshot refusal: kept conservative, with the console's own text

- `reference_metadata_requirement` returns the new `BOTH_METADATA_SNAPSHOTS_MESSAGE`
  (`run_console/_callbacks.py`) in place of the resolver's text. The resolver's text ended
  "or re-run with --metadata", which reads as a CLI requirement. The new text is:
  "This output folder holds both deliverables/metadata.csv and deliverables/metadata.tsv. The
  run console does not start a run from it while both exist: remove the one that is not this
  run's metadata table, or pick a metadata table."
- The docstring states the scope. The refusal applies to every pipeline, in every mode, with or
  without `--overwrite`, and is checked before the pipeline is read. The CLI refuses only
  `--mode full` without `--metadata`, and `--mode measure`, for any pipeline, and never under
  `--overwrite` (`phenotypicCLI.py`, `_refuse_ambiguous_metadata_snapshot`; I checked the
  condition at `:3082-3086`). In the other direction, a picked table returns `None`, and a
  `--mode measure` launch over two snapshots then fails at the CLI.
- **Tests:** `test_both_snapshots_show_the_resolvers_message` is now parametrized over a
  reference and a plain (`OtsuDetector`) pipeline. It asserts the exact message, both file names,
  "run console does not start a run", "remove the one", and no `--metadata`. The new
  `test_a_picked_table_lifts_the_two_snapshot_refusal` pins the `None`.

### M-2. Discovery asks the verdict once

- `OutputRoot._discover_snapshot` now calls `judge_mutation(run_state, layout.output_root)`
  once and gets `(reusable, run_failed_images)` from it. `load_or_scan_processing_inventory`
  takes the first value as a new required keyword, `reusable`. It has one caller (`grep`: `src/`
  only, no test calls it).
- `_judge_mutation` is renamed `judge_mutation` and exported from `_mutation_guard`, because a
  second module now calls it. `authorize`'s two calls are renamed too; they are otherwise
  unchanged.
- This removes one of the three hashes of the master per bind. `core_readable`'s hash is a
  different question, which the review also left out of scope.
- **Test:** `test_discovery_asks_the_verdict_once` (`tests/unit/gui/results_viewer/test_output_root.py`)
  counts calls to `_mutation_guard.run_finished_with_failures` while a confirmed run binds.
  Before the fix the count was 2, and it is now 1.

### M-3. Function-level imports

- `_processing_inventory.py`'s import of the predicate is gone (M-2).
- `_output_root.py`'s import of `judge_mutation` remains, with its comment: `_mutation_guard`
  imports `_output_root`. The predicate was not moved to a flask-free module. That is not
  trivial: C11's tests monkeypatch `_mutation_guard.run_finished_with_failures`, so a move would
  have to keep that seam.
- `tune/_layout.py` imports `SETUP_METADATA_SUFFIXES` at module scope now, rather than gaining a
  comment. This is a deviation from "comment it", made because a comment would have had to give a
  reason, and there is none:
  - no cycle exists (`_setup_authoring` does not import `_layout`);
  - `python -c "import phenotypic._gui.tune._layout"` already loads
    `phenotypic._gui.tune._setup_authoring` through `_layout`'s own module-scope imports
    (`-X importtime`; `sys.modules` check), so the lazy import saved nothing;
  - both import orders (`_layout` first, `_setup_authoring` first) succeed.

### M-4. Curation against a local CLI re-finalize: accepted, documented in both orders

No code change. Spec R14 and D17 now name curation, and the plan's Execution amendments tell
PA6 T1 to carry it into the GUI tutorial and the DVC how-to. I forwarded the correction below to
the lead at the time.

**One correction to the brief.** The brief says that D11's label re-apply recovers the loss at
the next GUI write. That holds for only one of the two orders:

- **The re-finalize lands last.** The curation's mirror write is lost, and the mirror is
  reseeded uncurated. The labels survive, and the next guarded GUI write after a refresh
  re-applies them (D11). Recovered at the next GUI write.
- **The curation write lands last** (the review's scenario). `_write_curated_mirror` writes
  `filtered_df(self._mirror_df)` (`_curation_labels.py:861`). `_mirror_df` is the viewer's
  `master_df` (`load`, `:407`), which is the **on-disk mirror**. So the re-run's repaired rows
  are missing from the mirror, and no later GUI write restores them, because every refresh reads
  that mirror back. Only the next finalize (a plain re-run of the same command) restores them,
  after which D11 re-applies the labels. The review says the same ("the loss lasts until the
  next finalize").

This comes from reading the code, not from a reproduction.

### M-5. The D11 test pins the CLI's re-emit

`test_a_cli_rerun_after_curation_reseeds_and_the_gui_reapplies` now records each
`errors/*.parquet`'s `(st_ino, st_mtime_ns)` after the GUI mark. It asserts that the GUI wrote
no `error_analysis.parquet`. After the re-run it asserts the same partition names, a different
identity for every partition, and that `error_analysis.parquet` exists. The existing
`errors_dir.is_dir()` assertion stays. The review's MP1 is now killed (mutation table, M5-a).

### M-6. `QcRecipe` and `RecipeState` agree on a failed retirement

- `QcRecipe._retire_old_typed_sibling` now catches `OSError` from the unlink, logs it, and
  returns. The call moved out of the write's `try`, so `_write_qc_array` returns `True`.
- The old `False` was worse than inconsistent. `add` and its siblings roll the in-memory edit
  back on `False`, while the canonical file already held it, so memory and disk disagreed.
  `seed_mtime_ns` was not refreshed either, so the next write was refused as stale.
- Both docstrings now name the shared rule.
- **Tests** (`tests/unit/qc/test_qc_recipe.py`, `TestOldTypedRetirement`):
  - a publish retires the old-typed twin;
  - a failed retirement still returns the new id. The entry stays in memory and on disk, the old
    file remains, and `is_stale()` is `False`.

## Red first

Slurm job `32643668` (batch, 8 CPU). It ran in a detached worktree at `42feaf741` (the fixes'
parent) with only the four changed test files copied in (`dirty=0`, then `4` after the overlay).
Log: `gate-results/guiplan/pa45/fix-red-32643668.log`.
**6 failed, 15 passed.** Each failed for the intended reason:

| Test | Failure at `42feaf741` |
|---|---|
| `test_an_r_row_named_tsv_is_refused_by_browse_and_the_cli` | `Failed: DID NOT RAISE <class 'ValueError'>` |
| `test_an_r_row_named_tsv_gets_one_verdict_in_browse_and_the_preflight` | `assert 'no_match' == 'unavailable'`: the shifted read |
| `test_both_snapshots_show_the_resolvers_message[reference]`, `[plain]` | `ImportError: cannot import name 'BOTH_METADATA_SNAPSHOTS_MESSAGE'` |
| `test_discovery_asks_the_verdict_once` | `assert 2 == 1` |
| `TestOldTypedRetirement::test_a_failed_retirement_still_reports_the_publish` | `assert None is not None`, after "Atomic write of qc array failed" on the `PermissionError` |

The D11 test passed at `42feaf741`, as expected, because the re-emit exists there. Its red is the
mutation table below (M5-a to M5-c). The M-1 pair failed at import, not on the message. M1 in the
table shows they fail on the behaviour too. The short-row and picked-table tests are pins of
existing behaviour and passed.

## Green

- **Focused**, job `32643669` (live worktree, 16 CPU): the four changed test files, plus
  `tests/unit/gui/analysis/test_recipe_state_retires_old_typed.py`, `tests/unit/gui/tune` and
  `tests/integration/gui/tune`: **268 passed** in 83.45 s.
  Log: `gate-results/guiplan/pa45/fix-32643669.log`.
- **Surface**, job `32643848`: the affected surface, **2 failed, 2089 passed, 5 skipped, 7 xfailed** in
  208.11 s. The surface is 104 entries in `gate-results/guiplan/pa45/fix-surface.txt`:
  - every test file that imports a changed module (`grep -rlE` over `tests/`, excluding
    `e2e/` and `migration/`);
  - all of `tests/gui/browse/`;
  - the metadata-context, request-safety (preflight), reference-requirement, curation,
    QC-recipe and QC-tab-registry files;
  - `tests/unit/gui/tune` and `tests/integration/gui/tune`;
  - the three startup-import guards.

  Log: `gate-results/guiplan/pa45/fix-32643848.log`. Both failures are in `known-issues.md`, and
  I ran each alone (job `32644137`, `fix-iso-32644137.log`):
  - `test_run_console_callbacks.py::test_run_app_owns_one_startable_observer_lifecycle` fails
    alone as well, with the recorded cause: `LocalRunner._atexit_cleanup_all` is registered
    ahead of the spy. It is pre-existing and fails at `3f2055b6a` (C3).
  - `test_run_console_callbacks.py::test_immediate_local_exit_terminalizes_allocated_generation`
    **passes alone** (1 passed in 8.87 s). It is the recorded 10 s real-subprocess deadline under
    load.

## Lint and types

- `uv run ruff check --fix` on the eight source modules and four test files: **All checks passed!**
- `uv run mypy` on the eight changed modules (job `32643713`): **Found 20 errors in 6 files
  (checked 8 source files)**. None is in a changed module. The 20 are the same set C11 reports
  (`image_metrics.py`, `_reference_metadata.py`, ...).
  Log: `gate-results/guiplan/pa45/fix-mypy-32643713.log`.

## Mutation table

Harness `gate-results/guiplan/pa45/fixmut/mutate.py`, log `fixmut/mut-32643875.log`. It ran in
the detached worktree `gate-worktrees/fixpa45-930def4a3` at `930def4a3`, synced with the full
group and extra set. The tree was `dirty_before 0` and `dirty_after 0`, and the baseline was
**6 passed**. Each mutant is an exact-anchor deletion. It was restored from the saved bytes, and
its SHA-256 was compared, which matched for every mutant. The `afterany` job `32643876` (1 h
limit) removes this worktree and the red run's `fixpa45-red-42feaf741`, then runs
`git worktree prune`.

| # | File | Mutant | Must fail | Failed | Result | Summary |
|---|---|---|---|---|---|---|
| I1-a | `shell/_metadata_context.py` | deletion: the field-count check | `test_an_r_row_named_tsv_is_refused_by_browse_and_the_cli` | 1/1 | killed | 1 failed in 1.76s |
| I1-b | `shell/_metadata_context.py` | deletion: the check, with the old `row[:width]` cut restored (the pre-fix reader) | the above, and `test_an_r_row_named_tsv_gets_one_verdict_in_browse_and_the_preflight` | 2/2 | killed | 2 failed in 1.40s |
| M5-a | `_cli/_cli_error_outputs.py` | deletion: the whole re-emit (the review's MP1) | `test_a_cli_rerun_after_curation_reseeds_and_the_gui_reapplies` | 1/1 | killed | 1 failed in 17.59s |
| M5-b | `_cli/_cli_error_outputs.py` | deletion: `write_error_partitions()` only | the D11 test | 1/1 | killed | 1 failed in 15.31s |
| M5-c | `_cli/_cli_error_outputs.py` | deletion: `_write_error_analysis()` only | the D11 test | 1/1 | killed | 1 failed in 14.81s |
| M1 | `run_console/_callbacks.py` | deletion: the two-snapshot refusal (returns `None`) | `test_both_snapshots_show_the_resolvers_message` | 2/2 | killed | 2 failed in 2.52s |
| M6 | `sdk_/_qc_recipe/_recipe.py` | deletion: `QcRecipe`'s failed-unlink handler | `TestOldTypedRetirement::test_a_failed_retirement_still_reports_the_publish` | 1/1 | killed | 1 failed in 1.25s |

**7 of 7 killed.**
- **I1-a** fails on the message. Without the check, pandas still raises a `ValueError` (more
  values than columns), so the file is refused either way, but with no line or count. The test's
  `match=` is what pins the clear message.
- **I1-b** is the pre-fix reader, and it reopens the silent misread. Both R tests fail.
- **M1.** The harness log prints `PARTIAL 0/1` for M1. That is a labelling artifact: it compared
  the bare test id with the two parametrized ids pytest reports. Both parametrized cases,
  `[plain]` and `[reference]`, failed (the `failed:` lines in the log), so the mutant is killed.
- **Not mutated:** M-2's single call. Its red run (`assert 2 == 1` at `42feaf741`) is the
  evidence that the test fails while discovery asks twice.

## Spec and plan

- Spec (`specs/2026-11-24-gui-dvc-followups/design.md`):
  - R14 and D17 add curation, in both orders (M-4);
  - PA9's `read_metadata_csv_table` row, `reference_metadata_requirement` row and test bullets
    are updated (I-1, M-1);
  - a new §12 table, "PA4–PA5 deep review", records all seven findings.
- Plan README, Execution amendments: five rows (I-1, M-1, M-4 with the PA6 T1 instruction, M-2/M-3,
  M-6), and the intro names this report.
- Both HTMLs were re-rendered with the commands the brief gives, and committed with the
  Markdown.

## Deviations

1. **I-1 pads short rows** rather than refusing every row whose count differs from the header,
   to match the CLI (probe above).
2. **M-3's tune import moved to module scope** rather than gaining a comment, because no reason
   for the lazy import exists to write down.
3. **M-4's recovery text** names both orders. D11's re-apply does not restore rows that a stale
   curation write removed from the mirror; the next finalize does.
4. **M-2 renames `_judge_mutation` to `judge_mutation`** and exports it, so that discovery does
   not import a private name.
5. **The R refusal's message reaches the log, not the picker.** The shared picker shows nothing
   for any unreadable table (unchanged).

## Out of scope, observed (not fixed)

From the review:
- **A plain-`.json` tuning spec is still listed as a pipeline.** Only a content peek could tell
  the two apart.
- **A deliverables snapshot satisfies `reference_metadata_requirement` under `--overwrite`**, while
  the CLI refuses `--overwrite` without `--metadata` for a reference pipeline. This is the
  inverse of M-1, and it predates this change.

New:
- **The metadata picker gives no reason when it refuses a table.** `_confirm_metadata_picker`
  (`shell/_callbacks.py:413`) leaves the modal open on a `None` payload, with no message. The
  user sees no reason for any unreadable table. The R refusal's text is in the server log only.
- **An unmark in a later session cannot return a row to the mirror until the next finalize.**
  This comes from reading the code, not from a run. The curated mirror is
  `filtered_df(on-disk mirror)`, an anti-join, so an object labeled in an earlier session is
  already absent from the mirror the next session loads. Unmarking it removes the label, but no
  GUI write puts its row back. This is the same mechanism as M-4's second order.
