# Fixes for the PR B PB1–PB3 deep review

**Review:** `review-prb-pb1-pb3.md` (`7f861d58e`). **Branch:** `feat/gui-prb-stage4-measure`,
worktree `.claude/worktrees/gui-prb`. **Commits:**

| SHA | What |
|---|---|
| `8232d30ce` | Code and tests: I1, I2, M1–M5, M7 |
| `899bc1c62` | Spec PB1, PB5 and §12; the plan's execution amendments; `tracked_state.md` (I3); `_gui/CLAUDE.md` (owed PR B items); both artifacts re-rendered |
| this file's commit | This report |

Every test and the type check ran as a Slurm job (`short`); ruff ran locally. Logs:
`/bigdata/exfab/anguy344/gate-results/guiplan/prb/fix13/`.

## I1: a full-only control left set in measure is refused, never dropped (lead decision)

- `_state.py`: `full_only_control_in_measure(state)` returns a refusal for a measure state with
  Dry-run, Retry terminal failures or Sample set (in form order), else `None`. The three
  messages (`MEASURE_REFUSES_DRY_RUN`, `MEASURE_REFUSES_RETRY_FAILURES`,
  `MEASURE_REFUSES_SAMPLE`) name the control and the remedy. The controls are disabled in
  Measure, so the remedy is "switch to Full, uncheck it (or clear Sample), then switch back to
  Measure". The Dry-run message says measure has no dry run and that a measure pass rewrites the
  output.
- `_callbacks.py` `_launch_state`: raises that refusal after the stale-Validate check and before
  the plan's blockers, so no record is allocated and nothing starts or submits.
- The values stay in state (Review Focus 5). `to_argv` still never sends the three flags.
- **Tests that pinned the drop:**
  - `test_state.py::test_the_measure_argv_carries_only_accepted_flags` keeps its assertions; they
    are `to_argv`'s own guarantee. Its docstring now says the seam refuses such a state first.
  - `test_gui_measure_argv.py`'s `every_flag` form no longer sets Dry-run, Retry or Sample,
    because no console launch carries them now. Its comment says so.
- **New tests** (`tests/integration/gui/test_run_console_callbacks.py`):
  - `test_the_seam_refuses_a_full_only_control_left_set_in_measure_mode`: 3 controls × local and
    SLURM. Through `click_action`, it checks the message, that no record is added and that
    nothing is submitted or started. It also checks that the value stays in state.
  - `test_a_full_only_control_still_launches_in_full_mode`, the control (3 cases).

## I2: the CLI's last line for error exits only (lead decision)

- `_runs_registry.py`: `_error_exit_line(returncode, detail)` replaces `_exit_line`. It returns
  `None` for exit `0` and `3`, so `observe_local_exit` never records the completion tail.
  - **Measure:** `_measure_exit_outcome` gives exit `3` the fixed
    `MEASURE_PASS_FAILURES_DETAIL` and no longer reads the line there.
  - **Full mode:** keeps PR A's text in both arms. A confirmed exit `3` is
    `complete_with_failures` with no detail. An unconfirmed one is `failed` with "local process
    exited with status 3".
  - An error exit (`1`, …) still records the line, `Error: …` included (A5).
- `_callbacks.py` `_exit_detail`: unchanged in behaviour; its docstring points at the registry's
  rule.
- **Tests:**
  - `test_a_real_local_measure_exit_3_never_records_the_results_saved_line` (integration) is the
    review's measured case, driven end to end:
    1. a real forward run over `tiny_inputs_one_bad` (exit `3`);
    2. a GUI-launched local `--mode measure` through `click_action` and the real `python -m
       phenotypic`;
    3. it asserts the runner's last log line is exactly `Results saved to: <out>`, the exit is
       `3`, the status is `complete_with_failures` and the detail is the fixed wording.
  - `test_an_exit_3_never_records_the_results_saved_line[measure|full]` (registry unit).
  - `test_the_results_saved_line_is_the_clis_real_tail` ties that literal to
    `phenotypicCLI.py`'s source.
  - `test_measure_exits_map_by_code_alone`'s local exit-`3` expectation is now the fixed wording.
- Spec PB1 (the A5 sentence), PB5 (the local-exit bullets and the settled amendment) and §12 are
  amended in place.
- **The line moved.** It is `phenotypicCLI.py:4675` at `899bc1c62`; it was `:4671`. M7's comment
  added four lines above it.

## I3: `tracked_state.md` and the owed `_gui/CLAUDE.md` items

- **`tracked_state.md`, the `_run_marker_observation` row.** It now drives `reconciling` (or
  `complete` after the grace) only while jobs drain, and marker failure is terminal at any time.
  Once the fence is inactive and every ledgered job has ended, it decides nothing.
- **`tracked_state.md`, the `_finished_without_marker_observation` row.** It now decides every
  SLURM run once the fence is inactive and every job has ended, staged or not, published or not.
  Only the `cancelling` arm and explicit `failed` evidence come before it. The row also names
  `FinishedRunOutcome`'s `generation_failures`, `cancelled` and `terminal_error`.
- **`_gui/CLAUDE.md`, the readers table:**
  - a new "Launch plan" row: `load_pipeline_or_none`, `embed_stage_facts`, `decide_embed_stage`,
    `find_gpu_detectors`, `UnstageableGpuDetectorError`, `reference_operation_paths`,
    `refuse_measuring_reference_pipeline` and `RunMode`, all in `run_console/_launch_plan.py`;
  - `pipeline_requires_gpu` is gone from the single-purpose row, with a note saying why;
  - "8 modules" is now 9;
  - stale line numbers in two rows are updated.
- **`_gui/CLAUDE.md`, the paragraph below the table:** it now lists three `sdk_` answers, adding
  `recorded_embed_stage`. It also gives `FinishedRunOutcome`'s new fields and blocker 2's rule.
- **What else `known-issues.md` lists as owed for PR B:**
  - L2's measure-mode metadata help was already in place (`MEASURE_METADATA_HELP`);
  - the tutorial pages and `FEATURES.md` stay with PB4 T1.

## Minors

| | Fix |
|---|---|
| **M1** | Kept the reset, on purpose: the preflight's source changes with the mode. `MEASURE_METADATA_HELP` now says switching resets the choice to Omit. `test_switching_the_cli_mode_resets_the_metadata_choice` pins it |
| **M2** | `build_metadata_preflight(..., measure=)` and `recheck_metadata_selection(..., measure=)`. In measure mode they ignore the input folder and give a readable table `pending` with no "select a source" warning, so Include needs no acknowledgement. Measure is recorded in the fingerprint only when set, so full-mode fingerprints keep their bytes. `_metadata_preflight_children(report, measure=)` shows the status "not checked here; measure joins the table against the output's stores at run time" and drops the Source and Compatibility lines. `_preflight_input_dir` is deleted, since the flag replaces it. Tests: `test_a_measure_preflight_includes_a_readable_table_without_acknowledgement` (unit) and `test_a_measure_preflight_needs_no_source_acknowledgement` (callback, with a full-mode control) |
| **M3** | (a) A hidden input folder that does not resolve in the sandbox reads as `None` in measure mode (`_hidden_input_dir`). (b) A malformed Sample in measure raises I1's Sample message. (c) A hidden GPU section's malformed text: `_state_from_action_controls` asks the launch plan only when the text does not parse, and drops the text if the section is hidden. Tests cover each, with full-mode or shown-section controls |
| **M4** | Documented on `show_launch_plan`. It fires on form inputs only, so a disk-reading blocker stays until a form value changes. The seam asks the same plan at click time |
| **M5** | `find_gpu_detectors` is inside the broad `try`, with `UnstageableGpuDetectorError` caught first. `KeyError` is added to the tuple: the old tuple lacked it, so moving the call alone would not have caught the review's named case (`pipeline_slot_of`'s ambiguity). Test: `test_a_pipeline_whose_tree_walk_raises_has_no_facts` |
| **M6** | No doc, tutorial or screenshot quotes "staged orchestration and publication completed" (`git grep` over `src`, `tests` and `docs`, reports excluded). Only one test docstring names the old string, and it describes the old behaviour. Recorded in spec §12 as accepted; no change |
| **M7** | `test_the_recorded_stage_is_reread_when_the_state_changes` pins the cache key: rewrite the state, then read again. Comments are added on R1's order in `_resolve_embed_stage` and on the publication grace (it now covers only an active fence or draining jobs). The "state file with no `config` block" bullet has no fix in the review; it is left as is, because the CLI exits `1` there anyway |

## Failing tests seen first (TDD)

1. **`32687088`** (`-k` on the new tests, before any `src` edit): 21 failed, 7 passed.
   - 14 of the failures were `TypeError: build_metadata_preflight() got an unexpected keyword
     argument 'measure'`, from the shared test helper, which already passed M2's new keyword. So
     they did not show the behaviours.
   - The genuine reds:
     - `test_an_exit_3_never_records_the_results_saved_line[measure|full]`, with `'Results save…'
       == 'measure pass…'` and `'local proces…'`;
     - `test_measure_exits_map_by_code_alone[3-…-local_exit]`;
     - `test_a_measure_preflight_includes_a_readable_table_without_acknowledgement`;
     - `test_a_pipeline_whose_tree_walk_raises_has_no_facts` (`KeyError` propagated);
     - `test_switching_the_cli_mode_resets_the_metadata_choice` (no "resets" in the help).
2. **`32687122`**: the helper temporarily reverted (restored from a saved copy afterwards), the
   seam tests only. 11 failed, 3 passed:
   - I1, local: "Failed: a measure run was started" (3).
   - I1, SLURM: the run was submitted ("SLURM submitter startup failed" logged), and the message
     lookup raised `AttributeError` (3).
   - M3, the hidden GPU text: `'GPU-stage SLURM entries must use…'` (2).
   - M3, the hidden input: `'input_dir is outside the GUI sandbox'`.
   - M3, the malformed Sample: `ImportError` for its constant.
   - I2, the real-CLI test: `'Results saved to: …/out' == 'measure pass complete with failures;
     see the log'`. This is the review's measured case, reproduced.

## Commands and results

| Job | What | Result |
|---|---|---|
| `32687336` | the touched files, `-n 16`: `test_run_console_callbacks.py`, `test_runs_registry.py`, `test_launch_plan.py`, `test_request_safety.py`, `test_state.py`, `test_form.py`, `test_slurm_observer.py`, `test_tsv_metadata_pickers.py`, `test_runs_registry_layout.py` | 1 failed, 405 passed: `test_a_measure_launch_ignores_a_hidden_input_outside_the_sandbox`'s full-mode control met the preflight-fingerprint refusal first. The test was fixed: the preflight is built from the outside path |
| `32687570` | that test alone | 1 passed |
| `32687337` | `test_gui_measure_argv.py`, `-n 2` | 16 passed |
| `32687338` | `mypy --no-incremental` on the 8 changed `src` modules | `Success: no issues found in 8 source files` |
| local | `uv run ruff check` on the 14 changed `.py` files | `All checks passed!` |
| `32687613_{0..4}` | **the PB1–PB3 surface** (`prb/j/surface.txt`, J's five shards) in the detached worktree `gate-worktrees/fixprb13-899bc1c62` at `899bc1c62`, with `phenotypic` imported from that tree; shard 0 is `test_gui_measure_argv.py` at `-n 2` | s0: 16 passed. s1: 2 failed, 512 passed. s2: 262 passed, 3 skipped. s3: 372 passed, 1 skipped. s4: 2 failed, 345 passed. `dirty_end=0` on every shard |
| `32687702` | the 4 surface reds, in one process | `test_immediate_local_exit_terminalizes_allocated_generation` and `test_streamed_submitter_timeout_stops_pipe_inheriting_descendant` pass. `test_run_app_owns_one_startable_observer_lifecycle` and `test_stage4_measure_failure_supersedes_an_older_migrated_record[local]` fail |
| `32687713_{0,1}` | `test_run_app_owns_one_startable_observer_lifecycle` alone, at `899bc1c62` and at `7f861d58e` | fails identically at both: `LocalRunner._atexit_cleanup_all` registered before the spy's `stop` |

**All 4 surface reds are known pre-existing entries in `known-issues.md`:**
- the observer-lifecycle `atexit` order test (also red alone at the review's base);
- the 10 s local-exit timing test and the 0.2 s descendant-pipe timing test (both green in
  isolation);
- the `test_stage4_measure_failure_supersedes…[local]` entry inherited from main.

## Mutation checks (I1, I2)

**How they ran:**
- **Where:** job `32687641`, in a detached worktree `gate-worktrees/fixprb13-899bc1c62-mut` at
  `899bc1c62`.
- **Tests:** `test_run_console_callbacks.py`, `test_runs_registry.py` and `test_state.py`, at
  `-n 16`.
- **Restore:** before the first mutant, the three mutated files were copied to a backup and
  hashed. Each mutant was undone by copying those bytes back, and `sha256sum -c` passed after
  every mutant.
- **Baseline:** 279 passed.

| Mutant | Deleted | Result |
|---|---|---|
| I1-seam | the `full_only_control_in_measure` refusal in `_launch_state` | **killed**, 6 failed: every case of `test_the_seam_refuses_a_full_only_control_left_set_in_measure_mode` |
| I1-dry-run | the Dry-run arm | **killed**, 2 failed (`[dry_run-slurm]`, `[dry_run-local]`) |
| I1-retry | the Retry arm | **killed**, 2 failed |
| I1-sample | the Sample arm | **killed**, 2 failed |
| I1-mode-gate | `if state.cli_mode != "measure": return None` | **killed**, 4 failed: the three full-mode controls and `test_preset_round_trip_restores_all_controls_for_raw_run` |
| I2-gate | the exit-`0`/`3` guard in `_error_exit_line` | **killed**, 1 failed: `test_an_exit_3_never_records_the_results_saved_line[full]` |
| I2-measure-arm | (replacement) `line or` restored in `_measure_exit_outcome`'s exit-`3` arm | **survived, equivalent:** with the gate in place no line reaches that arm on exit `3`. `observe_local_exit` gates it, and `observe_finished_without_submission` passes `None` |
| I2-revert | both, which is the pre-fix code | **killed**, 4 failed, including the real-CLI test and `test_measure_exits_map_by_code_alone[3-…-local_exit]` |

**Cleanup.** Job `32687746` (`--time=01:00:00`) removed both `fixprb13-*` worktrees and
pruned. Before that, the mutation tree had been checked out at `7f861d58e` for the
observer-lifecycle comparison, with `dirty 0`.

## Deviations

1. **The two worktree names.** The surface gate used the brief's `fixprb13-899bc1c62`, so the
   mutants ran in a second tree, `fixprb13-899bc1c62-mut`. That kept the gate's tree untouched
   while they ran.
2. **The I1 messages say how to clear the control,** not only "uncheck Dry-run". Measure
   disables the box (spec PB5), so the user must go through Full.
3. **M5 adds `KeyError`** to the broad `except`, beyond moving the call (see M5 above).
4. **M2 adds a `measure` keyword** to `build_metadata_preflight` and `recheck_metadata_selection`
   and deletes `_preflight_input_dir`. The tests' `_guard_action_controls` helper passes it.
5. **M3's GPU half re-asks the launch plan** in `_state_from_action_controls`, but only for text
   that does not parse. `_launch_state` still drops valid hidden tokens (I10) as before.
6. **M3 is narrower than all hidden fields.** A hidden GPU shards value is not covered, because
   the number input gives `None` for invalid input.
7. **The surface ran at `899bc1c62`.** This report's commit changes no code.
