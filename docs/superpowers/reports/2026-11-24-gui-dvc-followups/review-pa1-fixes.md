# PA1 deep-review fixes (`review-pa1.md`)

**Branch:** `feat/gui-dvc-followups`, worktree `gui-followups`. **Date:** 2026-12-02.
**Review:** `review-pa1.md`, committed at `6c239742c`. **Decisions:** the lead's calls on I-1,
I-2, I-3 and the Minors (2026-12-02).

## Commits

| SHA | What |
|---|---|
| `ba134d25b` | sdk_: the verdict never returns `0` (Minor 1); `measurement_deliverable_exists` (Minor 4) |
| `47418a71d` | gui: an ambiguous SLURM exit never binds or cancels a pre-launch generation (I-1) |
| `a2e957f94` | tests: the exit-5 variant under a bound generation (I-2) |
| `a3d5b748f` | gui: a run that finished with failures but no count never prints `None` (I-3); Minors 4 (GUI side), 5, 6, 8 |
| `5f9a64354` | spec PA1, PA4, §9 call 3, §12; plan README "Execution amendments"; PA1 gate filename (Minor 9); `tracked_state.md` observer row (Minor 7); both HTMLs re-rendered |

## Findings → fix → test

| Finding | Fix | Tests |
|---|---|---|
| **I-1** exit 1 bound or cancelled another run's generation | `_generation_before_launch` snapshots the fence generation before `_run_submitter_streamed`; `_reconcile_submission(..., before_launch=)` returns no jobs for a fence still naming it: no cancel, no ledger or comment read, no `SlurmSubmitPending`, active or not. Only the ambiguous arm passes it | `test_slurm.py::test_an_ambiguous_exit_never_touches_a_generation_from_before_launch` (12 cases: active/inactive × submitted/intent × exit 1/timeout/stream error; the active-submitted-exit-1 case is probe P3); `::test_this_launchs_generation_is_still_reconciled_over_an_old_fence[open/closed]` (this launch's generation still bound after exit 1, still cancelled after a timeout); `::test_the_timeout_arm_still_cancels_an_inactive_generation` (now written by the launch) |
| **I-2** MA and ME survived | Tests only, from real writers, generation bound | `test_cli_wait.py::test_an_earlier_generations_marker_is_not_this_submissions` (kills MA); `::test_the_variant_under_a_bound_generation_names_the_excluded_store[finalizer/cancel]` (the N3 shape under G; `[cancel]` kills ME and pins "the published line wins") |
| **I-3** `None` printed for an unknown N; MB survived | `status_label` → "complete · some images failed"; `finished_with_failures_label` → "Run complete · some images failed"; observer detail → "SLURM run finished; some images failed". The record stays `complete_with_failures`, `failed_images=None` | `test_runs_registry.py::test_status_label_is_total_over_the_count`, `::test_recent_runs_renders_an_unknown_count_without_a_number`; `test_run_console_callbacks.py::test_the_banner_renders_an_unknown_count_without_a_number`, `::test_the_no_dashboard_message_renders_an_unknown_count_without_a_number`; `test_snapshot_status.py::test_the_badge_label_is_total_over_the_count`; `test_slurm_observer.py::test_a_measure_resubmission_with_failures_has_no_count` (rule 2 from real writers), `::test_a_finished_measure_resubmission_is_complete` (kills MB) |
| **Minor 1** verdict returned `0` | `if failed == 0: return None` | `test_run_finished_with_failures.py::test_a_failed_state_with_no_images_returns_none_not_zero` |
| **Minor 2** verdict under the registry lock | Not restructured (lead's call). Noted: a cold-cache deep pass inside `observe_local_exit`/`observe_finished_without_submission` blocks every registry call for its duration; `allocate` already does the same | — |
| **Minor 3** N stale across a CLI continuation | Left for PA7's tutorial text, beside D17 (recorded in the plan amendments) | — |
| **Minor 4** the existence disjunction restated | `measurement_deliverable_exists(output_dir)`, exported from `phenotypic.sdk_`; the verdict and `_foreign_run_conflict` both call it | mutant M4 (below) fails one test in each caller |
| **Minor 5** observer test hand-edited the fence | `test_a_cancelled_fence_with_failures_stays_failed` closes it with `cancel_generation(run_command=fake)`; asserts `closed_by` unset | itself |
| **Minor 6** v1 path in `_measurement_source.py:9` | Docstring names the run's descriptor `tables.runs.<n>-<sha12>.measurements`, or a v1 store's flat one | — |
| **Minor 7** docs lag | `tracked_state.md` observer row: one shallow `resolve_run_state` inside `_cli_wait._run_snapshot`, and N may be `None`. `_gui/CLAUDE.md`'s readers table left for PA6 T1 | — |
| **Minor 8** process-tree gate test never reached step 5 | `failed_stems=("a", "b")`; the message now counts 2 | `test_runs_registry.py::test_a_process_tree_with_failures_refuses` |
| **Minor 9** report filename | PA1 gate in `pa1-verdict-and-exit-codes.md` names `review-pa1.md` and this file | — |

## Red before green

Slurm job **32633825** (`batch`, 16 CPU), log
`/bigdata/exfab/anguy344/gate-results/guiplan/pa1/fix-red-32633825.log`, with the new tests in
place and only I-1's code changed: **11 failed, 449 passed**. The failures:
- the 9 new tests for I-3 and Minor 1 (status label ×2, Recent Runs, banner, no-dashboard,
  badge ×2, observer detail, the zero guard), each on the defect named;
- `test_immediate_local_exit_terminalizes_allocated_generation`, the known pre-existing one;
- `test_finished_without_submitting_binds_nothing[0]` and `[3]`: **my first I-1 draft broke
  them.** It also snapshotted the job set's generation through `read_submitted_job_set`,
  which exit 0/3 must never call. I narrowed the snapshot to the fence generation alone (the
  lead's wording) and dropped the fence-less test that needed it; see Deviations.

The I-1, I-2 and MB tests target behaviour that the fixed code or the existing code already
has, so their red evidence is the mutation check below, where each fails on the mutant.

## Green

- Slurm job **32633881** (`batch`): the touched files plus `test_run_state.py`,
  `test_run_state_layering.py` and `test_startup_imports.py`: **1 failed, 672 passed in
  236.81s**. The failure is the known `test_immediate_local_exit_terminalizes_allocated_generation`.
- The PA1 surface, Slurm job **32633972**, in a detached worktree at `a3d5b748f`
  (`/bigdata/exfab/anguy344/gate-worktrees/pa1-fixes`, removed by `afterany` job 32633973),
  log `/bigdata/exfab/anguy344/gate-results/guiplan/pa1/fix-final-32633972.log`:
  `tests/unit/gui/run_console tests/unit/gui/shell tests/unit/gui/test_snapshot_status.py
  tests/unit/cli/test_cli_wait.py tests/unit/sdk_/test_run_finished_with_failures.py
  tests/unit/sdk_/test_run_state.py tests/integration/gui/test_run_console_callbacks.py
  tests/unit/ci/test_startup_imports.py`: **1 failed, 946 passed, 12 warnings in 145.65s**,
  the same known failure.
- `uv run ruff check` on every changed path: all checks passed (nothing to fix).
- `uv run mypy` on the six changed modules: 18 errors, all in followed imports
  (`_grid_inference_mixin.py`, `image_metrics.py`, `_robust_color_stats.py`,
  `_color_correction/_helpers.py`, `_overlay_visuals.py`); none in a changed module.

## Mutation check

Same job (32633972), same detached worktree, after the surface run. Harness:
`/bigdata/exfab/anguy344/gate-results/guiplan/pa1/fix-mutants/mutants.py`, results in
`results.json` beside it. It refused to start unless every named test passed unmutated
(**baseline: 27 passed**). Each mutant: full-path backup, one exact replacement (asserted to
match once), the named tests, restore from the saved bytes, sha256 checked. Never
`git checkout --`. **10 mutants, 10 killed.** `git status --porcelain` was empty at the end,
and every restored hash equals the blob at `a3d5b748f`.

| Mutant | File | Must fail | Outcome |
|---|---|---|---|
| I1-guard: the pre-launch return deleted | `_slurm.py` | the 12 I-1 cases | 12 failed, killed |
| I1-callsite: `before_launch=` not passed | `_slurm.py` | the 12 I-1 cases | 12 failed, killed |
| MA: `_proof_published_by`'s `execution_epoch` filter deleted | `_cli_wait.py` | `test_an_earlier_generations_marker_is_not_this_submissions` | failed, killed |
| ME: `cancelled` checked before `published_proof` | `_cli_wait.py` | `test_the_variant_under_a_bound_generation_names_the_excluded_store[cancel]` | failed, killed (`[finalizer]` passes, as it should) |
| MB: observer's `COMPLETE` arm disabled | `_slurm_observer.py` | `test_a_finished_measure_resubmission_is_complete` | failed, killed |
| I3: observer detail prints `str(None)` | `_slurm_observer.py` | `test_a_measure_resubmission_with_failures_has_no_count` | failed, killed |
| I3: `status_label`'s `None` arm deleted | `_runs_registry.py` | status label, Recent Runs, banner, no-dashboard | 4 failed (the `3` case passes), killed |
| I3: badge label's `None` arm deleted | `_snapshot_status.py` | `test_the_badge_label_is_total_over_the_count[None-…]` | failed, killed |
| M1: `failed == 0` guard disabled | `_run_state.py` | `test_a_failed_state_with_no_images_returns_none_not_zero` | failed, killed |
| M4: `measurement_deliverable_exists` returns `False` | `_run_state.py` | the verdict's and the claim gate's old-master tests | 2 failed, killed |

The I-1 rows are also appended to `c3-mutation.md` (rows k, l), as the lead asked.

## Deviations

1. **The I-1 snapshot is the fence generation only.** My first draft also snapshotted the
   job set's generation (via `read_submitted_job_set`), to cover a fence-less legacy tree.
   That made exit 0/3 call the reader, which `test_finished_without_submitting_binds_nothing`
   pins at zero calls (spec PA1: "read no job set"). I took the lead's wording ("the active
   fence's generation, if any"). The snapshot is any fence's generation, active **or
   inactive**, because the review's inactive-fence twin (cancelling a finished run) is the
   same harm. **Residual:** a pre-fence legacy tree, with scheduler metadata and no fence,
   still has its metadata job set reconciled after an ambiguous exit, as before. Recorded in
   spec PA1 and the plan amendments.
2. **Five existing `test_slurm.py` tests changed setup, not assertions.**
   `test_submit_slurm_reconciles_stream_failure_with_durable_job`,
   `test_timeout_attaches_to_durable_submission`,
   `test_timeout_recovers_incomplete_intent_from_scheduler_comment`,
   `test_timeout_with_unresolved_intent_remains_recoverable` and
   `test_the_timeout_arm_still_cancels_an_inactive_generation` wrote their fence or job set
   before the launch. Under I-1 that is another run's state, so each now writes it during the
   launch, through a `_launching` side effect on the streamed-submitter mock. Every
   assertion is unchanged. The legacy-metadata stream-error test passes either way, since
   only a fence is snapshotted.
3. **The badge's `None` arm is reached only through its helper.** The badge's N is the
   verdict's, which is a count or `None` (and `None` means unconfirmed, so the badge takes the
   `failed` arm). `finished_with_failures_label` is total anyway, per the lead's call, and its
   test calls the helper directly.
4. **Minor 4 adds one public `phenotypic.sdk_` export**, `measurement_deliverable_exists`.
   The GUI imports run-state readers from `phenotypic.sdk_` only, so a shared helper had to
   be exported to be shared.

## Not done here

- The live SLURM lane (`test_run_console_slurm_live.py`, `PHENOTYPIC_RUN_LIVE_SLURM=1`),
  review "Only the user can decide" item 3, is still unrun. Spec PA1 schedules it once, after
  the rebase and before PR A opens.
