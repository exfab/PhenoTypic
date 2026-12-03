# Merge of #286's fix commit into PR B

**Date:** 2026-12-03 · **Branch:** `feat/gui-prb-stage4-measure` (PR #288)

| | SHA |
|---|---|
| PR B before | `d26f97062` (backup branch `prb-pre-286fix`) |
| #286 tip merged | `64bc246ca`, the owner's "Fix PR 286 lifecycle and GUI review findings" |
| Merge base | `54bf3e642` |
| Merge commit | `b28673ff7` (one `--no-ff` merge, no rebase, not pushed) |

The owner's triage note is at
`docs/superpowers/plans/2026-11-24-gui-dvc-followups/pr-286-triage.md`, under
`plans/`, not `reports/`.

## Resolutions

### Conflict: `src/phenotypic/_gui/run_console/_slurm_observer.py`

At the merge base, the `if inactive:` arm in `SlurmLifecycleObserver` came after
the staged and marker arms. It held two returns: one for "every job ended", and a
`cancelling` fallback.

- **PR B (#282 PB5, blocker 2)** moved the "every job ended" return,
  `inactive and all_confirmed_inactive` →
  `_finished_without_marker_observation`, *above* the staged and marker arms.
  There it decides every finished run, staged or not. Only the `cancelling` arm
  and explicit `failed` evidence come before it. PR B deleted the return from
  `if inactive:`.
- **The owner (P2, finalizer drain)** kept that return in `if inactive:` and
  added a branch after it. When the fence is inactive and was closed by the
  finalizer (`closed_by == FENCE_CLOSED_BY_FINALIZER`) but jobs are still
  draining, the observation is `reconciling` instead of `cancelling`.

**Resolution:** keep PR B's early return as it is. Drop the owner's copy of the
`all_confirmed_inactive` return, which PR B's early return makes unreachable.
Keep the owner's finalizer-closed `reconciling` branch, with a comment, as the
first statement of `if inactive:`. The owner's `FENCE_CLOSED_BY_FINALIZER`
import merged cleanly.

**No behaviour disagreement.** The two rules decide disjoint cases:

| Fence inactive, and… | PR B | Owner | Merged |
|---|---|---|---|
| every ledgered job ended | `finished_run_outcome` decides (early arm) | `finished_run_outcome` decides (after the staged and marker arms) | PR B's early arm |
| jobs still draining, `closed_by: finalizer` | `cancelling` (base behaviour, unchanged by PR B) | `reconciling` | `reconciling` |
| jobs still draining, closed by a cancel (`closed_by` unset) | `cancelling` | `cancelling` | `cancelling` |

PR B never decided the draining case. It kept the base's `cancelling` there, so
the owner's change is the only rule for that row. The owner's test drives a run
with failures through both rows: it reads `reconciling` while job 902 runs, then
`complete_with_failures` with N=1 once 902 completes. That second poll goes
through PR B's early arm, and the test passes on the merge. The safeguards ahead
of both rules are untouched and still come first: the `record.status ==
"cancelling"` arm, and explicit staged or marker `failed` evidence. No existing
test pins `cancelling` for a finalizer-closed fence with jobs running.
`test_cancellation_waits_for_every_recovered_id` pins it for a fence with
`closed_by` unset, which is still `cancelling`.

### Touched on both sides, auto-merged, checked by hand

- **`scripts/capture_gui_tutorial_screenshots.py`.** The owner's dataset
  ownership is present: the `_DATASET_MARKER_*` marker, `_is_legacy_tutorial_dataset`,
  refusal of unrelated content, and `parser.error` on `ValueError` in `main()`.
  PR B's `--only` selector, the `ONLY_WORKFLOWS` gate (including skipping the
  standalone captures) and its new run frames are also present. A line check
  finds every added line from both sides in the merged file.
  - **Semantic check:** PR B's `run_slurm` frame writes
    `dino_embedding.pht-pipe.json` into the dataset directory. The owner's
    ownership check does not refuse that file. A marked dataset is reused
    whatever else it holds, and the marker is written before any frame runs. The
    legacy predicate compares the contents of `metadata.csv` and the pipeline,
    not the directory listing.
- **`src/phenotypic/_gui/FEATURES.md`.** All 24 rows PR B added are present. So
  are the owner's edited "Curated TSV mirror" row and new "SLURM finalizer
  reconciliation" row. No row the owner removed is left behind.
- **`src/phenotypic/phenotypicCLI.py`.** The two sides' hunks don't overlap.
  Diffing the merge against `d26f97062` gives exactly the owner's diff
  (`SlurmFenceChangedError` in `_retire_dead_fence`). PR B's
  `decide_embed_stage` references (5 of them) are intact. The owner's other
  orchestration changes (`_fence_retirement_candidate`,
  `_deactivatable_orchestration`, `_record_orchestration_deactivation`) don't
  touch any function PR B calls, and `fence_is_retirable` keeps its signature.
- **`tests/unit/gui/run_console/test_slurm_observer.py`.** The owner's
  `test_finalizer_closed_fence_reconciles_until_the_scheduler_job_exits` and all
  of PR B's tests are present. PR B leaves the helpers it uses unchanged:
  `FakeScheduler`, `_bound_observer`, `_registered_slurm_run_with_failures` and
  `_close_fence_as_the_finalizer`.

## Verification (Slurm, partition `short`, worktree at `b28673ff7`)

Logs: `/bigdata/exfab/anguy344/gate-results/guiplan/prb/merge286fix/`.

**Environment.** `uv sync --group dev --group test-qt --group docs --extra gui
--extra napari --extra tune --extra topology` ran as job 32694532. It installed
nothing (`Audited 326 packages`).

**Surface.** The file list (`files_all.txt`, 486 files) is the union of:

- every test file importing a `src/` module the merge changed relative to either
  parent (21 modules), found with `grep -rlE`;
- importers of the capture script;
- every test file changed relative to either parent;
- the named files: `test_slurm_observer.py`, `test_runs_registry.py`,
  `test_cli_wait.py` and `test_measure_pass_completion.py`, plus the owner's
  `test_dvc_outs_at_submission.py`, `test_curation_labels.py`,
  `test_schema_cache.py` and `test_capture_tutorial_script.py`;
- the three startup-import guards.

The list is wide because `phenotypic.sdk_` (PR B's additive exports) has 472
importers.

**Excluded:** the 15 `tests/e2e/` files (`files_e2e_excluded.txt`). Their
conftest calls a module-level `pytest.skip` unless `PLAYWRIGHT=1`. Passed
explicitly, that aborts collection, and the first array (32694535 tasks 0–11,
kept in `attempt1-e2e-collection/`) failed before running anything. They are
outside `testpaths` and were not run.

| Job | What | Result |
|---|---|---|
| 32694573_0–11 | 470 files, 12 round-robin shards, `-n 16 -m "not slow" -p no:randomly -o addopts=` | **14 failed, 10829 passed, 167 skipped, 21 xfailed** |
| 32694535_12 | `tests/integration/cli/test_gui_measure_argv.py`, `-n 2` | 16 passed |
| 32694535_13 | `mypy --no-incremental` on `_slurm_observer.py` and `phenotypicCLI.py` | `Success: no issues found in 2 source files` |
| 32694535_13 | `check_features_md.py --strict` | exit 0, `332 shipping of 513 rows, 0 in progress` |
| 32694535_13 | `check_workflows_md.py -v` | exit 0, `WORKFLOWS.md OK -- 14 workflows, 14 capture functions, 14 dispatched` |

`ruff check` on all 45 changed `.py` files: `All checks passed!`. `ruff format
--check` would reformat `_slurm_observer.py`, but it reports the same for that
file at `d26f97062`, `64bc246ca` and `54bf3e642`. That drift predates the merge,
and this merge leaves it alone.

### Reds: all 14 are in `known-issues.md`

| Tests | Error | Attribution |
|---|---|---|
| `test_cli_durable_writes_transport.py::test_staged_stage_step_hands_the_flag_to_its_output_manager[True-1,True-3,False-1,False-3,None-1,None-3]` (6) | `_cli_staged_slurm_worker` has no attribute `ImagePipeline` (`:229`) | known-issues "INHERITED FROM MAIN (dab321874)", the `ImagePipeline` cause. The owner's triage B1 fixes these in a separate test-only commit that is not in `64bc246ca` |
| `test_cli_figures_run_date.py::test_a_staged_step_builds_its_manager_from_the_recorded_call[1,3]` (2) | same (`:463`) | same entry, B1 |
| `test_lifecycle_publication_races.py::test_stage1_root_replace…`, `test_stage2_token_replace…`, `test_stage3_token_delete…`, `test_stage2_shard_reraises_inactive_without_failure_outcome` (4) | same (`:122`) | same entry, B1 |
| `test_measure_pass_completion.py::test_stage4_measure_failure_supersedes_an_older_migrated_record[local]` | `('pending', '...ation failed') == ('failed', 'ValueError')` | known-issues "INHERITED FROM MAIN (dab321874)" |
| `test_measure_dino_embedding_sizes.py::test_load_dino_backbone_passes_the_compute_dtype` | `No module named 'huggingface_hub'` | known-issues "ENVIRONMENT": only the `foundation` extra installs it |

Every named file, including the owner's four new test files and the
startup-import guards, ran inside shards 0–11 with no failure.

## Not done

- No push. The merge and this report are local commits on
  `feat/gui-prb-stage4-measure`.
- `tests/e2e/` was not run (see Surface).
- `_gui/CLAUDE.md`'s observer paragraph says "staged and marker evidence only
  drive `reconciling` while jobs drain". It is still true, but it doesn't
  mention the owner's third `reconciling` source, a finalizer-closed fence while
  jobs drain. That source is documented in the new FEATURES row, not in
  `CLAUDE.md`. This is a candidate for the owed PB4 T1 docs pass.
