# Review: `64bc246ca` "Fix PR 286 lifecycle and GUI review findings"

- **Reviewed commit:** `64bc246ca`, on `54bf3e642` (`feat/gui-dvc-followups`, PR #286). The review used detached worktrees under `/bigdata/exfab/anguy344/gate-worktrees/` (`rev-286fix`, `rev-286fix-mut`, `rev-286fix-base`) with the full documented `uv sync`.
- **Triage note:** it lives at `docs/superpowers/plans/2026-11-24-gui-dvc-followups/pr-286-triage.md`, not under `reports/`.
- **Evidence:** the logs and harness are in `/bigdata/exfab/anguy344/gate-results/guiplan/rev286userfix/`.

## Verdict

**0 Critical, 1 Important, 10 Minor.** All five fixes are correct for the findings the triage names:

- staged orchestration (fence retirement);
- observer (finalizer drain);
- capture script (dataset ownership);
- curation and dashboard;
- schema cache.

None of them regresses a decided behaviour:

- **Curation write order** is unchanged: Parquet, then TSV, then CSV retirement, and I7 unlinks both text mirrors on a failed TSV write.
- **Fence retirement** keeps the GUI and the CLI on one predicate.
- **The observer's cancel precedence** and its D13 `failed` arm are intact.

The Important finding is a gap left by the dashboard fix. A `--mode migrate` full run reaches the CLI's own CSV retirement, which still leaves a legacy SLURM dashboard pointing at the deleted CSV.

### Measured

| Check | Result |
|---|---|
| Changed test files (5), slow tests included | 127 passed (job 32694560) |
| Surface: 135 files, every direct importer of a changed module plus the 3 startup-import guards, minus `tests/e2e` (needs Playwright); `-m "not slow"`, 4 shards on `short` | 3015 passed, 8 failed, 24 skipped, 21 xfailed (jobs 32694556-9) |
| The 8 reds | All are listed in `known-issues.md`: the 4 races in `test_lifecycle_publication_races.py`, 2 cases of `test_cli_figures_run_date.py` (both the inherited `ImagePipeline` cause), `test_measure_pass_completion.py::…[local]`, and `test_immediate_local_exit_terminalizes_allocated_generation` |
| The timing red, A/B on one node (`r41`, job 32695058), 3 rounds each | Head: 1 of 3 passed. Base `54bf3e642`, via `PYTHONPATH`: 1 of 3 passed. It also failed alone on `c16` (32694646). This is the same pre-existing flake |
| Startup-import guards (`test_startup_imports.py`, `test_deferred_imports.py`, `test_hub_startup_imports.py`) | Passed (in the surface) |
| Ruff on the 12 changed Python paths | All checks passed |
| mypy on the 6 changed `src` modules | 1 error, `_schema_cache.py:133`, last changed in `0ee143eae2`; pre-existing, not this commit |
| Deletion mutants (harness `mutate.py`, job 32694568) | 19 run: 12 killed, 7 survived. The baseline was green (127 passed). Every file was restored from saved bytes and its sha256 checked; the worktree was clean afterwards |

### Mutant table

| # | Mutant | Result | Meaning |
|---|---|---|---|
| M1 | drop the in-lock ledger recheck | KILLED (`test_fence_retirement_rechecks_the_ledger_after_the_scheduler_query`) | pinned |
| M2 | drop the in-lock generation compare | survived | redundant with M3: `_deactivate_generation_locked` also refuses another generation |
| M3 | ignore the return value of `_deactivate_generation_locked` | survived | redundant with M2 |
| M4 | M2 and M3 together (pre-fix generation handling) | KILLED (4 tests: both replacement parametrizations, plus `--restart` and `--overwrite`) | the pair is pinned |
| M5 | drop the staged `state["epoch"] == generation` match | survived | untested defensive branch (Minor m4) |
| M6 | drop the staged controller deactivation in retire | KILLED (`test_a_dead_staged_fence_is_retired_through_the_orchestration`) | pinned |
| M7 | CLI does not catch `SlurmFenceChangedError` | survived | the CLI test cannot tell the handled refusal from the generic `Unexpected error` path (Minor m1) |
| M8 | observer drops the finalizer-closed `reconciling` arm | KILLED | pinned |
| M9 | schema cache ignores the text-mirror identity | KILLED (3 tests) | pinned |
| M10 | schema-cache identity reduced to mtime only | survived | path, inode, size and ctime are not pinned (Minor m2) |
| M11 | curation skips the dashboard upgrade | KILLED | pinned |
| M12 | dashboard error propagates out of curation | KILLED | pinned |
| M13 | dashboard upgrade drops mode preservation | KILLED | pinned |
| M14 | `getElementById` rename missed | KILLED | pinned |
| M15 | URL rename missed | KILLED | pinned |
| M16 | capture ignores the marker | survived | the marker path is not pinned (Minor m3) |
| M17 | capture accepts any non-empty directory | KILLED | pinned |
| M18 | capture drops the symlink refusal | survived | untested (Minor m3) |
| M19 | capture reuses an empty directory without plates (pre-fix) | KILLED | pinned |

### Additional check: a real legacy dashboard

The new dashboard test builds its "legacy" HTML by reversing the four replacements on the current template, which is circular. So I generated a dashboard with the real pre-PA3 generator (`git show c8243524e^:src/phenotypic/_cli/_dashboard/_generator.py`) and ran `upgrade_measurements_download` on it. The result has no `cmd-csv` and no `deliverables/measurements.csv'`. It differs from the current template by one line only, the JS comment `// base = output root; measurements.csv lives in deliverables/ now.`, which is harmless. The fix therefore works on real legacy dashboards. The script is in the session scratchpad and was not kept.

---

## Critical

None.

## Important

### I1. A full-run `--mode migrate` still retires `measurements.csv` under a legacy SLURM dashboard

- **Evidence.** The commit adds the dashboard upgrade at one of the two places that retire the mirror CSV: `src/phenotypic/_gui/results_viewer/_curation_labels.py:878-889`. The other is the CLI's `_seed_measurements` (`src/phenotypic/_cli/_cli_output_manager.py:1009-1018`, `retire_stale_csv`). It calls `remove_stale_csv_sibling(tsv_path)` and never touches `deliverables/dashboard.html`.
- **How migrate reaches it:**
  1. `finalize_migration_attempt` (`_cli_migrate.py:1109`)
  2. `_publish_migration_aggregate` (`:1052-1071`)
  3. `aggregate_measurements` (`_cli_output_manager.py:1627`), then `finalize_run`
  4. `finalize_post_master_outputs` (`_cli_finalize_run.py:952`)
  5. `_seed_measurements` (`_cli_output_manager.py:1228`)
- **Nothing regenerates the dashboard on that path.** No `_cli_migrate*.py` module calls `generate_dashboard` or `regenerate_dashboard_artifacts`; the only callers are `_cli_execution_strategies.py:657,1496`, `_cli_checkpoint_handler.py:377`, `_cli_recompile_worker.py:1029` and `phenotypicCLI.py:5087,5426`.
- **Other finalize paths are covered.** A SLURM resubmission writes the current template at submission, a local run regenerates at the end, and recompile regenerates. Migrate is the one path I confirmed that does not.
- **Failure scenario.**
  1. A SLURM tree from before #283 has a `dashboard.html` whose download section says `wget …/deliverables/measurements.csv`.
  2. The user runs `--mode migrate`.
  3. The finalizer writes `measurements.tsv` and deletes `measurements.csv`.
  4. The dashboard's "Measurements (CSV)" command now returns 404.

  This is the same symptom the triage's "P2 · Legacy SLURM dashboard" fixes for curation. On `main`, migrate kept the CSV, so the gap was introduced by PR A (PA3 T1, `c8243524e`), not by this commit, but it is inside #286.
- **Fix.** Upgrade the dashboard inside `retire_stale_csv`, before the unlink and with the same best-effort handling:

  ```python
  def retire_stale_csv() -> None:
      try:
          upgrade_measurements_download(dashboard_html_path(output_dir))
      except (OSError, UnicodeError):
          logger.warning("Could not update the dashboard download command", exc_info=True)
      try:
          remove_stale_csv_sibling(tsv_path)
      ...
  ```

  `upgrade_measurements_download` is already in `_cli/_dashboard/_generator.py`, so the CLI side needs no new layering. Pin it with a migrate-shaped test: seed a legacy dashboard, run `finalize_post_master_outputs`, and assert `cmd-tsv`. Alternatively, accept the gap like R6a and document it; that choice is the owner's (decision O1).

## Minor

### m1. The CLI test does not prove that the CLI handles the refusal (M7 survived)

- **Evidence.** `tests/unit/cli/test_dvc_outs_at_submission.py:270-301` asserts exit `1` and `"changed during retirement" in result.output`. Without the `try/except` (`phenotypicCLI.py:1247-1254`), the exception reaches the catch-all at `phenotypicCLI.py:4712-4717`. That prints `Unexpected error: SLURM generation 'old' changed during retirement`, plus a traceback, and also exits `1`, so the test passes.
- **What is still safe.** Nothing is reset on either path, because `_retire_dead_fence` runs before the `--restart` and `--overwrite` handling at `phenotypicCLI.py:3715`.
- **Impact.** The friendly "Retry the command" message and the absence of a traceback are not pinned.
- **Fix.** Add `assert "Retry the command" in result.output` and `assert "Unexpected error" not in result.output`.

### m2. Schema-cache identity is pinned only by mtime (M10 survived), and the module docstring is stale

- **Evidence.** `_schema_cache.py:159-167` keys the cache by `(path, st_ino, st_size, st_mtime_ns, st_ctime_ns)`. The new test (`tests/unit/gui/test_schema_cache.py:200-215`) restores a TSV whose mtime differs from the CSV's, so an mtime-only key also passes.
- **Failure scenario.** Path, inode, size and ctime could be dropped without any test noticing, and that would reintroduce the restore bug whenever the restored TSV's mtime equals the cached CSV's. That happens with `cp -p` or `touch -r` from a sibling, or on coarse-timestamp filesystems.
- **Stale docstring.** The module docstring (`:7-8`) still says "reads each source file once per mtime".
- **Fix.** Add a case that sets `os.utime(tsv, ns=(csv_mtime, csv_mtime))` exactly, and update the docstring.

### m3. Two capture-script branches are unpinned (M16 and M18 survived)

- **Evidence.**
  - `scripts/capture_gui_tutorial_screenshots.py:291-294` (the marker check): a fixture the current script built is also accepted by `_is_legacy_tutorial_dataset`, so ignoring the marker changes no test.
  - `:283-284` (the symlink refusal) has no test.
- **Failure scenario.** The marker exists so that a fixture keeps being reused after `METADATA_ROWS` or `PIPELINE_DOC` change. A regression there would make a marked fixture refuse after such a change, and no test would notice.
- **Fix.**
  - Add a test with a marked fixture whose `metadata.csv` and pipeline differ from the current constants; assert that it is reused and rewritten.
  - Add a test in which `PLATES_DIR` is a symlink, expecting `ValueError`.

### m4. The staged epoch guard in retire is untested (M5 survived)

- **Evidence.** `_cli_staged_orchestration.py:1246-1249`. No test reaches a staged fence whose generation differs from the controller-state epoch once the in-lock checks have passed.
- **Fix.** Write a controller state with `epoch="other"` under a staged fence `g`, retire it, and assert that `deactivated_epoch_phase(out, "other") is None`. Or leave it documented as defensive.

### m5. The CLI regression test is coupled to the preflight's scheduler call count

- **Evidence.** `test_dvc_outs_at_submission.py:285,297`: `if len(queries) == 2:  # the retirement check follows CLI preflight` and `assert queries == ["77", "77"]`.
- **Failure scenario.** If `_refuse_live_slurm_run` ever queries twice, or once per role, the replacement happens during preflight instead of during retirement. The test then fails for an unrelated reason, or stops testing the race.
- **Fix.** Trigger the replacement from inside retirement: wrap `_cli_staged_orchestration._fence_retirement_candidate`, so the replacement runs after it returns and before the lock is taken. Drop the call-count assertion.

### m6. Project docs are out of step with the code

- **`src/phenotypic/_cli/CLAUDE.md:1308-1311`.** It still says a staged fence is retired "through `deactivate_orchestration`". It does not mention the in-lock recheck or the new `SlurmFenceChangedError` exit `1` ("Retry the command").
- **`src/phenotypic/_gui/CLAUDE.md:456-476`.** The table of surviving `_cli` imports does not list the two new ones:
  - `FENCE_CLOSED_BY_FINALIZER` in `run_console/_slurm_observer.py:18`;
  - `upgrade_measurements_download` in `results_viewer/_curation_labels.py:878`. This is a *writer* of a CLI deliverable, which the table's reader/submitter taxonomy does not cover.

  The table's whole purpose is to let a reader tell a legitimate import from a regression.
- **Fix.** Amend both files. Add the curation import as its own "Single-purpose" row.

### m7. Google-style docstrings were dropped or omitted

- **Evidence.**
  - `fence_is_retirable` (`_cli_staged_orchestration.py:1181-1188`) lost its `Args:` and `Returns:`.
  - `_fence_retirement_candidate` (`:1167`) and `upgrade_measurements_download` (`_dashboard/_generator.py:53`) have one-line docstrings without `Args:`.
  - `_deactivatable_orchestration` (`:1252`) has no docstring.

  The root `CLAUDE.md` requires Google-style docstrings everywhere.
- **Fix.** Restore and add them.

### m8. The first curation write imports the `_cli._dashboard` package

- **Evidence.** `_curation_labels.py:878` imports `phenotypic._cli._dashboard._generator`, which runs `_dashboard/__init__.py`, which eagerly imports `_manifest_builder`. That pulls in `_cli_completion`, `_cli_update_state`, `_cli_failure_tracker` and others.
- **Measured on this interactive node:**
  - With only `_curation_labels` imported: 398 new modules, including `pandas` and `pyarrow` (both in `HEAVY_STARTUP_MODULES`), in 19.4 s cold.
  - After the results-viewer `_app` is imported, which is the real GUI case: 15 new modules, 0.64 s, none heavy.

  It is a lazy import, so the startup guards are unaffected (they passed).
- **Impact.** A one-off delay of about 0.6 s, inside the curation lock, on the first mark in a session.
- **Fix (optional).** Move the HTML rewrite to a small `sdk_` helper, such as an atomic text rewrite that preserves the file mode. That also removes the GUI-to-`_cli` writer import from m6.

### m9. A side effect inside the condition, and a residual unlocked window

- **Side effect in a condition.** `_cli_staged_orchestration.py:1235-1244` performs the fence close (`_deactivate_generation_locked`) as the last operand of an `or` chain inside an `if` that raises. It is correct today, because the close is the last operand. But reordering the operands would close a fence and then raise. A separate `if not _deactivate_generation_locked(...): raise` after the checks is clearer.
- **Residual window.** `append_lifecycle_entry` (`_cli_slurm_lifecycle.py:~269`) takes no lifecycle lock. So the in-lock `read_job_ledger(...) != checked_rows` comparison narrows the window but does not close it: a row could still land between the comparison and the fence write. Only a writer the scheduler has just reported dead could append there, so the window is accepted, but the docstring should say "narrows" and not imply it is closed.

### m10. The legacy-dashboard test is circular

- **Evidence.** `tests/unit/gui/results_viewer/test_curation_labels.py:768-791` derives "legacy" HTML by inverting the same four replacements the fix applies. If the real legacy template had differed in one of those strings, the test would still pass. I checked against the real `c8243524e^` generator and it is fine (see "Additional check" above), but the test does not carry that proof.
- **Fix.** Commit a frozen legacy fixture, or generate one from a pinned copy of the old download block, and assert the upgrade against it.

---

## For the owner to decide

1. **O1 (I1).** Either extend the dashboard upgrade to the CLI's `_seed_measurements` retirement, which covers migrate and every other finalize, or accept and document that a migrated pre-#283 SLURM tree keeps a stale download command, like R6a. If it is extended, also consider calling the curation-side upgrade only when `mirror_csv` exists, so that a mark stops reading the whole dashboard on every write.
2. **O2.** When the dashboard update fails, curation still retires the CSV. `test_dashboard_update_error_keeps_curated_outputs_usable` pins this, so the dashboard's download command then 404s, and only a log line names the TSV. The alternative, keeping the CSV, would leave an uncurated table beside a curated TSV, which is worse. I agree with the commit's choice; recording it as a decision.
3. **O3.** `--force` no longer regenerates a non-empty directory that is neither marked nor recognized as a legacy fixture (`capture_gui_tutorial_screenshots.py:287-302`). An old fixture whose pipeline document predates the current `PIPELINE_DOC` is therefore refused even with `--force`, and must be deleted by hand. The triage asks for exactly this ("refusal of unrelated files with and without `--force`"). CI is unaffected because `_dataset/` is gitignored and starts empty.
