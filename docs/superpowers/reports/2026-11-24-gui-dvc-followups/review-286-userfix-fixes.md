# Fixes for the review of `64bc246ca` (PR #286)

- **Review:** `review-286-userfix.md`, in this folder. It found 0 Critical, 1 Important and 10 Minor. The owner approved fixing all of them on #286.
- **Branch:** `feat/gui-dvc-followups`, on `64bc246ca`. Not pushed.
- **Evidence:** the logs and the harness are in `/bigdata/exfab/anguy344/gate-results/guiplan/fix286b/`.

## Commits

| SHA | What |
|---|---|
| `674f68de1` | I1: finalize moves a legacy dashboard's download to the TSV before it retires the CSV. Also m10: a frozen legacy dashboard fixture |
| `2b10e2bb9` | Minors m1-m7 and m9: tests, docstrings, the restructured fence close, and both `CLAUDE.md` files |
| `18caa25e0` | m3 follow-up: the symlink test matches the refusal's own words, because mutant M18 survived the first run (see "Mutants" below) |

## I1: the CLI's CSV retirement now upgrades the dashboard

`_seed_measurements` (`_cli_output_manager.py`) retires a pre-#283 `measurements.csv` inside `retire_stale_csv`.

- **The fix.** That step now calls `upgrade_measurements_download(dashboard_html_path(output_dir))` first, before the unlink. It is the owner's function from `_dashboard/_generator.py`, the one curation already calls.
- **Guarding.** The call sits in the same guarded call (`_guarded_terminal_call(commit_guard, ...)`), so it runs under `commit_guard` when one is given. The count of guard entries is unchanged; `test_terminal_auxiliary_writers_stop_at_early_middle_and_late_revocation` depends on that count.
- **Best-effort.** It catches `(OSError, UnicodeError)`, the same set curation catches. The warning names the dashboard and the TSV. Finalize never fails because of it.
- **The import is lazy, inside the function.** `_dashboard/__init__` loads `_manifest_builder` and, through it, `_cli_completion`, so a module-level import would load those for every importer of the output manager.
- **Which paths it reaches.** Every finalize through `finalize_post_master_outputs`: full, measure, recompile, and a full-run `--mode migrate`. Migrate is the path that needed it, because nothing else there regenerates the dashboard.

### The SLURM finalizer does not conflict with it

The SLURM finalizer, `_run_finalize` (`_cli_checkpoint_handler.py`), aggregates first, which reaches `_seed_measurements` and the upgrade. It then calls `generate_dashboard` in the same process. The second write replaces the file with the current template, and an upgrade of a current template is a no-op, so the two writes are sequential and agree. The same holds for a local run and for recompile, which both regenerate the dashboard after finalize.

A GUI curation that races a finalize writes the same current download either way: the upgrade replaces the file atomically, and it does nothing to a page without `cmd-csv`.

### Tests

All three tests are in `tests/unit/cli/test_tsv_cutover_old_tree.py`.

- **`test_a_full_run_migrate_moves_a_legacy_dashboard_download_to_the_tsv`.**
  1. It starts from the committed v1 full-run tree (`v1_tree`), which has `measurements.csv`, and replaces its dashboard with the frozen pre-#283 SLURM page at mode `0640`.
  2. It runs the real `--mode migrate` through `run_cli`.
  3. It asserts that the CSV is gone, the TSV exists, the download names the TSV (exactly the four download lines changed), and the mode is kept.
- **`test_the_dashboard_moves_inside_the_guard_before_the_csv_goes`.** The upgrade comes right after the guard is entered and right before the CSV unlink, and the guard is left after the unlink.
- **`test_a_dashboard_update_error_never_fails_the_finalize`.** An upgrade that raises `PermissionError` still lets the CSV go, keeps the TSV and Parquet whole, and logs the warning.

### m10: a frozen legacy fixture

`tests/fixtures/legacy_dashboard/slurm_dashboard_pre_tsv.html` (43,009 bytes) is the output of the real generator at `c8243524e^`.

- **How it is produced.** `_generate.py` beside it reads that module from git and executes it with the logo blanked. So a regeneration gives the same bytes at any commit.
- **What uses it.** `tests/_output_layout.py` gains `write_legacy_slurm_dashboard` and `assert_download_upgraded_to_tsv`. The second asserts that exactly four lines differ from the legacy page, and that each of the four TSV spellings appears in one changed line.
- **The curation test now uses it.** `test_curation_updates_a_legacy_slurm_dashboard_download` no longer derives "legacy" HTML by inverting the replacements under test.

## Minors

| # | Fix | Test or check |
|---|---|---|
| m1 | The CLI test asserts `Retry the command` is printed, and that `Unexpected error` and `Traceback` are not | M7 now killed |
| m2 | New test: a restored TSV with the cached CSV's **exact** mtime (`os.utime(..., ns=(csv_mtime, csv_mtime))`) must invalidate. The module docstring no longer says "once per mtime". `_file_identity` gets a Google docstring | M10 now killed |
| m3 | New test: a marked fixture whose metadata and pipeline differ from the constants is reused, with its plates untouched, and rewritten. New test: a symlinked `PLATES_DIR` is refused before any write | M16 killed in run 1; M18 killed in run 2 (below) |
| m4 | New test `test_a_staged_retirement_leaves_another_epochs_controller_alone`: a staged fence `g`, a controller state with `epoch="other"`, retire. The deactivation journal has nothing for `other`, and the state's epoch and phase are unchanged | M5 now killed |
| m5 | The CLI test triggers the replacement inside retirement: it wraps `_fence_retirement_candidate` (called only by `retire_dead_lifecycle_fence` and the GUI's `fence_is_retirable`), so the replacement lands after the candidate is returned and before the lock is taken. The scheduler call-count assertion is gone | the test passes at head and kills M4 and M7 |
| m6 | `_cli/CLAUDE.md`: the stale "through `deactivate_orchestration`" is replaced by a paragraph on the in-lock recheck, the staged epoch guard, `SlurmFenceChangedError`'s exit `1` message ("Retry the command"), and the narrowed race. The output-layout section notes the dashboard upgrade at finalize. `_gui/CLAUDE.md`: `FENCE_CLOSED_BY_FINALIZER` is added to the SLURM lifecycle row. A new "Single-purpose (writer)" row covers `upgrade_measurements_download`. The module count is **9**, counted with `grep -rlE "from phenotypic\._cli\|import phenotypic\._cli" src/phenotypic/_gui` | docs |
| m7 | Google-style docstrings for `fence_is_retirable` (its old `Args`/`Returns` restored and updated), `_fence_retirement_candidate`, `_deactivatable_orchestration` and `upgrade_measurements_download` | docs |
| m9 | The fence close is now a separate `if not _deactivate_generation_locked(...): raise changed`, after the read-only checks. The `retire_dead_lifecycle_fence` docstring says the recheck **narrows** the race, and names `append_lifecycle_entry`'s missing lock as the accepted residue | M1, M4 still killed; M2, M3 still individually redundant |

### Documented instead of fixed

- **m8 (optional in the review): the first curated mark imports the `_cli._dashboard` package.** Not moved to `sdk_`.
  - The function now has two callers (CLI finalize and curation), and both call the one function, which is the point.
  - Moving the template knowledge into `sdk_` would put dashboard-specific strings in the layer every consumer imports.
  - The measured cost in the real GUI case is about 0.6 s, once, with no heavy module.
  - The import is now recorded as its own row in `_gui/CLAUDE.md`.
- **The review's side note under O1 (call the curation upgrade only when `mirror_csv` exists) is not applied.** It would stop curation from repairing a legacy dashboard whose CSV some earlier path had already removed. The triage did not ask for that change of behaviour.
- **O2 and O3** were recorded by the review as agreed with the commit. Nothing changed.
- **M2 and M3** stay individually redundant by design, as the review documents: `_deactivate_generation_locked` refuses another generation, and the in-lock compare refuses it first. M4, the pair, is killed.

## TDD: the failing tests seen first

The 5 touched test files were run from this tree against the **base source** (`PYTHONPATH` at a `64bc246ca` worktree; the job printed `phenotypic.__file__` from that worktree). Job `32697976`:

```
FAILED tests/unit/cli/test_tsv_cutover_old_tree.py::test_a_dashboard_update_error_never_fails_the_finalize
FAILED tests/unit/cli/test_tsv_cutover_old_tree.py::test_a_full_run_migrate_moves_a_legacy_dashboard_download_to_the_tsv
FAILED tests/unit/cli/test_tsv_cutover_old_tree.py::test_the_dashboard_moves_inside_the_guard_before_the_csv_goes
3 failed, 107 passed in 308.62s (0:05:08)
```

- **The migrate test failed for the right reason.** It failed at `assert_download_upgraded_to_tsv` (`_output_layout.py:182`, no changed lines) after its "CSV is gone" assertion had passed. So migrate does retire the CSV, and on the base it leaves the dashboard as it was.
- **The other new tests strengthen coverage of code that was already right.** Each was seen failing under its mutant instead (M5, M7, M10, M16, M18; see "Mutants" below).

## Commands and summary lines

All tests ran as Slurm jobs, never on the interactive node, with `env QT_QPA_PLATFORM=offscreen uv run pytest -q --no-header -p no:randomly -o addopts= -m "not slow" -n 16 -rfE <files>` on `short`, 16 CPUs, 48 GB.

### The surface

144 files at `2b10e2bb9` (`surface.txt`):

- every test file that names `_cli_output_manager`, `_dashboard`, `_cli_staged_orchestration`, `_schema_cache`, the changed helper `_output_layout`, or `capture_gui_tutorial_screenshots`;
- plus the 3 startup-import guards (`tests/unit/ci/test_startup_imports.py`, `tests/unit/ci/test_deferred_imports.py`, `tests/unit/gui/shell/test_hub_startup_imports.py`);
- minus `tests/e2e`, which needs Playwright (10 e2e files match).

The files were split round-robin into 4 shards:

| Job | Summary |
|---|---|
| 32698129 (shard 0) | 2 failed, 886 passed, 1 skipped |
| 32698130 (shard 1) | 579 passed, 2 skipped, 3 xfailed |
| 32698131 (shard 2) | 5 failed, 988 passed, 2 xfailed |
| 32698132 (shard 3) | 1 failed, 804 passed, 4 skipped, 2 xfailed |
| **Total** | **3257 passed, 8 failed, 7 skipped, 7 xfailed** |

All 8 reds are in `known-issues.md`:

- `test_cli_figures_run_date.py::test_a_staged_step_builds_its_manager_from_the_recorded_call[1]` and `[3]`;
- the 4 races in `test_lifecycle_publication_races.py`, from the inherited `ImagePipeline` cause;
- `test_measure_pass_completion.py::test_stage4_measure_failure_supersedes_an_older_migrated_record[local]`;
- the timing red `test_run_console_callbacks.py::test_immediate_local_exit_terminalizes_allocated_generation`.

The startup-import guards passed.

`18caa25e0` changes only one `match=` string in `test_capture_tutorial_script.py`. That file then passed as the baseline of mutation run 2 (below).

### Lint and types

- **Ruff:** `uv run ruff check` on the 11 changed `.py` files: `All checks passed!`. After `18caa25e0`, on the capture test: `All checks passed!`.
- **mypy:** job `32698145`, `uv run mypy --no-incremental` on the 4 changed `src` modules (`_cli_output_manager.py`, `_cli_staged_orchestration.py`, `_dashboard/_generator.py`, `_gui/_schema_cache.py`): `Found 1 error in 1 file (checked 4 source files)`.
  - The one error is `_schema_cache.py:134 [call-overload]`. It is the review's pre-existing `:133`, one line lower because the module docstring grew a line.
  - The same job's base run reports it at `:133`.

## Mutants

The harness is `fix286b/mutate.py`, adapted from the review's `rev286userfix/mutate.py`:

- M1-M19 keep the review's definitions. M3 and M4 are re-expressed for the restructured close: `_deactivate_generation_locked(...)` with its result ignored.
- M20-M23 are new, for I1.
- It runs in a detached worktree at the commit, with the full documented `uv sync`.
- It refuses to start on a red baseline.
- It restores each file from its saved bytes, checks the sha256, and checks the worktree is clean after each mutant. No `git checkout --` is used.

**Run 1:** job `32698144`, worktree `gate-worktrees/fix286b-2b10e2bb9`. The baseline had 154 passed. Of 23 mutants, 20 were killed and 3 survived (M2, M3, M18).

**Run 2:** job `32698736`, worktree `gate-worktrees/fix286b-18caa25e0`, mutants M16-M19 only. The baseline had 10 passed, and all 4 were killed (`survivors=0 of 4`).

| # | Mutant | Result | Killed by |
|---|---|---|---|
| M1 | drop the in-lock ledger recheck | KILLED | `test_fence_retirement_rechecks_the_ledger_after_the_scheduler_query` |
| M2 | drop the in-lock generation compare | survived | redundant with M3 by design |
| M3 | ignore `_deactivate_generation_locked`'s result | survived | redundant with M2 by design |
| M4 | M2 and M3 together | KILLED | 4 tests: both replacement parametrizations, and `--restart` and `--overwrite` |
| M5 | drop the staged epoch match | KILLED | `test_a_staged_retirement_leaves_another_epochs_controller_alone` (new, m4) |
| M6 | drop the staged controller deactivation | KILLED | `test_a_dead_staged_fence_is_retired_through_the_orchestration` |
| M7 | the CLI does not catch `SlurmFenceChangedError` | KILLED | `test_a_replacement_fence_stops_output_reset[--restart]` and `[--overwrite]` (m1) |
| M8 | the observer drops the finalizer-closed `reconciling` arm | KILLED | observer tests |
| M9 | the schema cache ignores the text-mirror identity | KILLED | schema-cache tests |
| M10 | schema-cache identity is mtime only | KILLED | `test_a_restored_tsv_with_the_csvs_exact_mtime_invalidates` (new, m2) |
| M11 | curation skips the dashboard upgrade | KILLED | curation tests |
| M12 | a dashboard error propagates out of curation | KILLED | curation tests |
| M13 | the upgrade drops mode preservation | KILLED | curation tests (frozen fixture at `0640`) |
| M14 | the `getElementById` rename is missed | KILLED | curation tests |
| M15 | the URL rename is missed | KILLED | curation tests |
| M16 | capture ignores the marker | KILLED | `test_a_marked_dataset_is_reused_after_its_constants_change` (new, m3) |
| M17 | capture accepts any non-empty directory | KILLED | `test_an_unrelated_dataset_dir_is_refused_without_mutation[False]` and `[True]` |
| M18 | capture drops the symlink refusal | run 1: survived; run 2: KILLED | `test_a_symlinked_plates_dir_is_refused_without_mutation` (new, m3, tightened in `18caa25e0`) |
| M19 | capture reuses an empty directory without plates | KILLED | `test_an_existing_empty_dataset_dir_is_initialized` |
| M20 | (I1) CLI finalize skips the dashboard upgrade | KILLED | all 3 new I1 tests, the migrate test included |
| M21 | (I1) a dashboard error propagates out of finalize | KILLED | `test_a_dashboard_update_error_never_fails_the_finalize` |
| M22 | (I1) the upgrade runs after the CSV is gone | KILLED | `test_the_dashboard_moves_inside_the_guard_before_the_csv_goes` |
| M23 | (I1) the upgrade runs outside the guarded call | KILLED | `test_the_retirement_runs_inside_the_commit_guard` and the new guard test |

### Why M18 survived run 1

The test asserted `pytest.raises(ValueError, match="symlinked")`. Every refusal message starts with `DATASET_DIR`, and its `tmp_path` holds the test's name, `test_a_symlinked_plates_dir_is_r0`. So with the symlink check removed, the generic "is not a tutorial dataset" refusal matched as well.

`18caa25e0` matches `"has symlinked tutorial files"`, the refusal's own words.

### Cleanup

Each mutation worktree, and the base worktree, is removed by an `afterany` Slurm job on `short` with a 1 h 30 min limit:

- job `32698382` after run 1 removed `fix286b-2b10e2bb9` and `fix286b-base-64bc246ca` (its log says "removed" for both);
- job `32698737` after run 2 removes `fix286b-18caa25e0` (still deleting its `.venv` when this report was committed).
