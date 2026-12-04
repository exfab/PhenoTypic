# PR B lane L3 mutation check: registry `cli_mode`, `FinishedRunOutcome`, blocker 2 (PB3 T2–T3)

**Tree:** branch `prb-l3` @ `c3400803a` (T2 `6eb62fe22`, T3 `eaa17cba6`, pins `aff3d5b8e`
and `c3400803a`), in the detached worktree
`/bigdata/exfab/anguy344/gate-worktrees/prb-l3-mut-c3400803a`.

**Harness:** `/bigdata/exfab/anguy344/gate-results/guiplan/prb/l3/mutate.py` (stdlib only),
Slurm array `32683782` on `short` (`run_mutation_array.sh`): task 0 is the baseline, tasks
1–28 are one mutant each. Logs and one TSV row per task are under
`/bigdata/exfab/anguy344/gate-results/guiplan/prb/l3/mutation/`.

## Procedure

Mutate by deletion, one conjunct or arm at a time:
1. Each task copies the worktree's `src/` to its own node-local `/scratch/<user>/<jobid>/mut`.
   The mutation is applied to that copy, never to the worktree. Tests run from the worktree
   with `PYTHONPATH=<copy>/src:<worktree>`, so the 28 mutants run in parallel without sharing a
   file.
2. The copy's target is checked byte-identical to the commit (sha256) before mutating.
3. The original bytes are saved by full path, the mutant is written, and the named tests run
   (`-p no:xdist`, `-o addopts=`, `-m "not slow"`). The saved bytes are restored in a
   `finally`, and the sha256 is checked (`restored=True` on every row).
4. Each task re-hashes the worktree's five target files at its end and fails if any changed.
5. Red-baseline refusal: task 0 runs all 18 test selections unmutated. **All 18 passed**
   (`exit=0`, `baseline.tsv`).

`git checkout --` was never used. After the array, the worktree is clean
(`git status --porcelain` empty), and each target's `git hash-object` equals its blob at
`c3400803a`:
- `_runs_registry.py`: `369cc8856a20…`;
- `_slurm_observer.py`: `6f9b14d65f22…`;
- `_cli_wait.py`: `0ea30a9a720a…`;
- `run_console/_layout.py`: `44e168074242…`;
- `run_console/_recent_runs.py`: `c31d9a2c3a97…`.

The first attempt, one sequential job (`32683489`) running each selection under
`pytest -n 8` against the worktree's GPFS `src/`, took 345 s for one test. It was cancelled
after its first baseline line, before any mutation was written. Nothing was mutated.

## Mutation table

Every mutant was **killed** (pytest exit `1`), and its named killer test is among the failures.
`M` numbers match the harness rows.

| # | File | Mutant (deletion) | Killer test(s), all failed |
|---|---|---|---|
| M1 | `_runs_registry.py` | The measure arm in `observe_local_exit` | `test_measure_exits_map_by_code_alone[0-complete-local_exit]`, `[3-complete_with_failures-local_exit]` |
| M2 | `_runs_registry.py` | The measure arm in `observe_finished_without_submission` | `test_measure_exits_map_by_code_alone[0-…, 3-…, 1-failed-finished_without_submission]` |
| M3 | `_runs_registry.py` | `_measure_exit_outcome`'s exit-`0` arm | `test_measure_exits_map_by_code_alone[0-complete-local_exit]`, `[0-complete-finished_without_submission]` |
| M4 | `_runs_registry.py` | `_measure_exit_outcome`'s exit-`3` arm | `test_measure_exits_map_by_code_alone[3-complete_with_failures-*]` (both) |
| M5 | `_runs_registry.py` | `line or` in the measure exit-`3` detail | `test_measure_exits_map_by_code_alone[3-complete_with_failures-local_exit]` |
| M6 | `_runs_registry.py` | `line or` in a full run's non-zero detail (A5) | `test_a_full_run_nonzero_exit_shows_the_clis_last_line` |
| M7 | `_runs_registry.py` | The blank-line strip in `_exit_line` | `test_a_full_run_nonzero_exit_without_a_line_keeps_todays_text[   ]` |
| M8 | `_runs_registry.py` | `cli_mode=` in `allocate`'s record | `test_a_measure_record_round_trips_cli_mode` |
| M9 | `_runs_registry.py` | `"cli_mode"` in the persisted owner record | `test_a_measure_record_round_trips_cli_mode` |
| M10 | `_runs_registry.py` | `cli_mode=` in `_read_owner_record` | `test_a_measure_record_round_trips_cli_mode` |
| M11 | `run_console/_layout.py` | The measure branch of the Mode cell | `test_recent_runs_shows_measure_beside_the_execution_mode` |
| M12 | `run_console/_recent_runs.py` | `cli_mode=` on the scanner's row | `test_recent_runs_shows_measure_beside_the_execution_mode` |
| M13 | `_slurm_observer.py` | **Blocker 2's decision arm** (`inactive and all_confirmed_inactive` → `_finished_without_marker_observation`, above the staged and marker arms) | `test_measure_pass_completion.py::test_the_gui_reads_a_clean_staged_measure_pass_complete[same-pipeline]`, `[differing-pipeline]`, `…journalled_failures_with_the_pass_wording`, `…unfinished_staged_pass_failed_with_its_reason` |
| M14 | `_slurm_observer.py` | Conjunct `all_confirmed_inactive` of that arm | `test_inactive_fence_with_published_ordinary_run_reconciles_finalizer`, `test_inactive_fence_with_staged_publication_reconciles_finalizer` |
| M15 | `_slurm_observer.py` | Conjunct `inactive` of that arm | `test_completed_jobs_enter_grace_before_failed` |
| M16 | `_cli_wait.py` | `generation_failures=` in `finished_run_outcome` | `test_a_pass_with_its_own_failures_uses_the_pass_wording[forward_failed0]`, `[forward_failed1]` |
| M17 | `_cli_wait.py` | `cancelled=` in `finished_run_outcome` | `test_a_cancelled_fence_says_cancelled[measure]`, `[full]` |
| M18 | `_cli_wait.py` | `terminal_error=` in `finished_run_outcome` | `test_a_u16_leftover_is_terminal_failed_and_releases_the_output` |
| M19 | `_cli_wait.py` | One fence read: `_ended_outcome` no longer hands `lifecycle=` to `_published`/`_cancelled` | `test_finished_run_outcome_carries_the_seams_from_one_read` (3 reads, not 1) |
| M20 | `_cli_wait.py` | Own-generation conjunct of `_terminal_error` | `test_finished_run_outcome_never_lends_another_generations_terminal_error` |
| M21 | `_cli_wait.py` | `terminal_status` conjunct of `_terminal_error` | `test_a_terminal_error_needs_a_terminal_status` |
| M22 | `_slurm_observer.py` | The observer's `terminal_error` arm of the `failed` detail | `test_a_forward_chunk_submission_failure_shows_its_terminal_error`, `test_a_u16_leftover_is_terminal_failed_and_releases_the_output` |
| M23 | `_slurm_observer.py` | The observer's `cancelled` arm of the `failed` detail | `test_a_cancelled_fence_says_cancelled[measure]`, `[full]` |
| M24 | `_slurm_observer.py` | `terminal_error or` in the `complete_with_failures` detail | `test_a_process_run_the_waiter_reads_3_still_shows_its_terminal_error` |
| M25 | `_slurm_observer.py` | The measure wording of the `complete_with_failures` detail | `test_a_clean_pass_over_a_forward_run_with_failures_uses_the_forward_wording`, `test_a_pass_with_its_own_failures_uses_the_pass_wording[*]` |
| M26 | `_slurm_observer.py` | The measure wording of the `complete` detail | `test_a_clean_measure_pass_reads_measure_pass_complete` |
| M27 | `_slurm_observer.py` | `measure_failure_detail`'s pass-count arm | `test_a_pass_with_its_own_failures_uses_the_pass_wording[*]`, `test_measure_failure_detail_has_both_wordings[3-5-expected0]` |
| M28 | `_slurm_observer.py` | `measure_failure_detail`'s forward-count arm (made `if False:`) | `test_a_clean_pass_over_a_forward_run_with_failures_uses_the_forward_wording`, `test_measure_failure_detail_has_both_wordings[0-5-expected1]` |

The brief's required mutants are covered as follows:
- blocker 2's new decision arm is M13, with its conjuncts M14 and M15;
- the shared measure mapping in each observer method is M1 and M2, with the mapping's own
  arms M3–M5;
- each new `FinishedRunOutcome` field's use is covered at both ends: in `finished_run_outcome`
  (M16–M18, M19 for the one read) and in the observer (M22–M28).

None survived.

## Pins added to kill a mutant

Two conjuncts had no test until this table was drawn up. Each got one, in its own commit:
- **M21**: `aff3d5b8e`, `test_a_terminal_error_needs_a_terminal_status`;
- **M24**: `c3400803a`, `test_a_process_run_the_waiter_reads_3_still_shows_its_terminal_error`.

Writing M24 showed that `terminal_error` could never reach the `COMPLETE` detail. A fence
carrying one never publishes (`_published`), and `COMPLETE` needs this generation's
publication. `c3400803a` removed that unreachable use instead of leaving it unpinned.
