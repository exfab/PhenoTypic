# PR B Wave 2 (J, C21): mutation check for PB3 T4

**Reviewed:** every PR B edit to `run_console/_callbacks.py`, and the U12 rule added to
`run_console/_launch_plan.py` (the lead's call on L1's I10 gap). Commits `becbf8107` (PB3 T4)
and `b121dbb0c` (the gate fix, and one equivalent comparison removed). The final table is at
`b121dbb0c`.

**Method.** Deletion only, one conjunct, arm or keyword at a time, never inversion (README
"Conventions"). A few mutants replace an expression with its unconditional half (J24 `False`,
J26 `{}`, J28/J29 the bare mode); each deletes the condition and keeps the shape.

The harness is `/bigdata/exfab/anguy344/gate-results/guiplan/prb/j/mut/run_mutant.py` (stdlib
only), with the mutants in `mutants.py` beside it. It ran as a Slurm array on `short`:
- the `__pycache__` warm-up job `32684520`;
- baseline task `32684521_0`, which runs all three files unmutated (**110 passed**);
- the mutants, `32684522_1-33`, which start only after the baseline succeeds (the red-baseline
  refusal).

Logs, one TSV row per task and each mutant's pytest output are in the same folder.

Each task does the following:
1. It copies the detached worktree's `src/` (`/bigdata/exfab/anguy344/gate-worktrees/prb-j-mut-b121dbb0c`)
   to node-local `/scratch/$USER/$SLURM_JOB_ID/mut<i>`.
2. It checks that the copy's target is byte-identical to the commit's blob (sha256).
3. It saves the target's bytes by full path, writes the mutant, and runs the named test files
   with the copy first on `PYTHONPATH` (`-n 4`, `-o addopts=`, `-m "not slow"`).
4. In a `finally`, which a `SIGTERM` also reaches, it writes the saved bytes back and checks the
   sha256 (`restored=True` on every row).
5. It re-hashes the worktree's two target files and reads `git status --porcelain`
   (`tree_unchanged=True`, `dirty_start=0`, `dirty_end=0` on every row).

The worktree itself is never written, and `git checkout --` is never used.

Test files: `CB` = `tests/integration/gui/test_run_console_callbacks.py`,
`RR` = `tests/unit/gui/run_console/test_reference_requirement.py`,
`LP` = `tests/unit/gui/run_console/test_launch_plan.py`.

## Table (`b121dbb0c`)

| ID | Deleted | File | Result | Killer(s), all failed |
|---|---|---|---|---|
| J1 | seam: `if not plan.gpu_section_visible: state = replace(state, gpu_slurm_args=(), gpu_shards=1)` | `_callbacks.py` | killed | `test_hidden_gpu_tokens_are_never_sent_nor_digested` |
| J2 | `cli_mode=state.cli_mode` in the SLURM `allocate` | `_callbacks.py` | killed | `test_a_measure_launch_records_cli_mode[slurm]` |
| J3 | `cli_mode=` in the local `allocate` | `_callbacks.py` | killed | `test_a_measure_launch_records_cli_mode[local]` |
| J4 | `cli_mode=` in the Validate `allocate` | `_callbacks.py` | **survived, equivalent** | (see below) |
| J5 | `detail=_exit_detail(...)` in the local run's exit callback | `_callbacks.py` | killed | `test_a_failed_local_run_records_the_clis_last_line[run]` |
| J6 | `detail=` in Validate's exit callback | `_callbacks.py` | killed | `test_a_failed_local_run_records_the_clis_last_line[validate]` |
| J7 | `_exit_detail`'s `returncode == 0` guard | `_callbacks.py` | **survived, equivalent** | (see below) |
| J8 | `update_run_disabled`: `pipeline_refused or` (the refusal alert's `is_open`) | `_callbacks.py` | killed | `test_a_refused_pipeline_is_explained_and_run_is_disabled[local,slurm]`, `test_a_measure_output_without_a_run_disables_run_with_the_message[missing,empty]` |
| J9 | `reference_metadata_requirement`: the measure two-snapshot arm | `_callbacks.py` | killed | `test_measure_with_both_snapshots_is_refused_even_with_a_picked_table`, `test_the_callback_passes_the_cli_mode`, `test_the_seam_refuses_two_snapshots_with_the_measure_text` |
| J10 | the measure arm's `return None` (measure skips the reference-columns half) | `_callbacks.py` | killed | `test_the_reference_alert_stays_closed_for_a_reference_pipeline_in_measure` |
| J11 | `launch_plan`: the U12 arm (section shown, decision retried with the section's tokens) | `_launch_plan.py` | killed | `test_a_u12_refusal_shows_the_section_so_its_profile_can_be_entered` |
| J12 | the conjunct `not _a_profile_cures_it(_decide)` | `_launch_plan.py` | killed | `test_a_refusal_a_profile_cannot_cure_keeps_the_section_hidden` |
| J13 | the conjunct `not is_slurm` | `_launch_plan.py` | **survived, equivalent** | (see below) |
| J15 | seam: the stale-Validate refusal (`action == "validate" and not plan.validate_allowed`) | `_callbacks.py` | killed | `test_the_seam_refuses_a_stale_validate_in_measure_mode` |
| J16 | seam: `if plan.blockers: raise` | `_callbacks.py` | killed | `test_the_seam_refuses_a_racing_click_before_allocating`, `test_run_action_refuses_the_pipeline_before_allocating_or_submitting` |
| J17 | `_preflight_input_dir`'s measure arm | `_callbacks.py` | killed | `test_a_measure_launch_ignores_the_hidden_input_folder` (and 6 measure-launch tests) |
| J18 | the seam's re-check through `_preflight_input_dir` | `_callbacks.py` | killed | `test_a_measure_launch_ignores_the_hidden_input_folder` (and 6 more) |
| J19 | the displayed preflight through `_preflight_input_dir` | `_callbacks.py` | killed | `test_a_measure_launch_ignores_the_hidden_input_folder` |
| J20 | seam: `cli_mode=` to `reference_metadata_requirement` | `_callbacks.py` | killed | `test_the_seam_refuses_two_snapshots_with_the_measure_text` |
| J21 | the reference alert's `cli_mode=` | `_callbacks.py` | killed | `test_the_callback_passes_the_cli_mode` |
| J22 | the embed hint's "has no embedder" help | `_callbacks.py` | killed | `test_one_callback_writes_the_whole_plan` |
| J23 | its conjunct "a pipeline loads" | `_callbacks.py` | killed | `test_one_callback_writes_the_whole_plan` |
| J24 | Validate's `disabled` from the plan | `_callbacks.py` | killed | `test_one_callback_writes_the_whole_plan` |
| J25 | the embed options' `disabled` from the plan | `_callbacks.py` | killed | `test_one_callback_writes_the_whole_plan` |
| J26 | slot rules: the input picker hidden | `_callbacks.py` | killed | `test_the_input_slot_is_hidden_in_measure_and_its_value_kept` |
| J27 | slot rules: Dry-run and Retry disabled | `_callbacks.py` | killed | `test_the_input_slot_is_hidden_in_measure_and_its_value_kept` |
| J28 | banner (SLURM): `mode_label` | `_callbacks.py` | killed | `test_the_banner_shows_measure_beside_the_execution_mode[slurm]` |
| J29 | banner (local): `mode_label` | `_callbacks.py` | killed | `test_the_banner_shows_measure_beside_the_execution_mode[local]` |
| J30 | form sync: `cli_mode` in the payload | `_callbacks.py` | killed | `test_the_form_sync_parses_gpu_lines_as_the_seam_does` |
| J31 | form sync: GPU lines through `_parse_key_value_lines` | `_callbacks.py` | killed | `test_the_form_sync_parses_gpu_lines_as_the_seam_does` |
| J32 | action controls: `embed_stage=values[24]` | `_callbacks.py` | killed | `test_preset_round_trip_restores_all_controls_for_raw_run` |
| J33 | action controls: `cli_mode=values[25]` | `_callbacks.py` | killed | `test_the_input_slot_is_hidden_in_measure_and_its_value_kept` (and 6 measure-launch tests) |
| J34 | preset controls: `embed_stage=values[24]` | `_callbacks.py` | killed | `test_preset_round_trip_restores_all_controls_for_raw_run` |

The lead's named mutants map as follows:
- the seam's hidden-section token clearing is J1;
- `cli_mode` passed to `allocate` is J2 and J3, with J4 equivalent;
- the `detail=` pass-through is J5 and J6;
- `update_run_disabled`'s blocker read is J8;
- the measure-mode two-snapshot arm is J9, with its seam and callback wiring in J20 and J21;
- the U12-shows-section rule is J11 and J12.

## Survivors: each is equivalent

| ID | Why no test can kill it |
|---|---|
| J4 | The seam refuses Validate in measure mode (J15) before any allocation, so at the Validate `allocate` `state.cli_mode` is always `"full"`, the keyword's default. Kept, so all three launch sites read alike. |
| J7 | `observe_local_exit` never reads `detail` on exit `0`: full mode records no detail there, and `_measure_exit_outcome(0, line)` returns its fixed wording. The guard only spares a buffer read on success, and the brief says "on every non-zero local exit". |
| J13 | U12 is SLURM-only (`adopt_recorded_embed_stage` raises it only when `is_slurm`), and a local decision ignores `gpu_slurm_given`. So no local refusal is cured by a profile, and the probe returns `False` locally without the conjunct. Kept as the explicit statement that the section never shows locally. |
| J14 (removed) | At `becbf8107`, `_a_profile_cures_it` returned `decide(True).stage == "gpu"`, and deleting the comparison survived. A decision that a GPU profile makes pass has adopted `gpu` (U12 is the only profile-dependent refusal). `b121dbb0c` removed the comparison rather than leave an unpinnable conjunct, as L1 did for its M3. |

## Notes

**`test_immediate_local_exit_terminalizes_allocated_generation` is a timing test.** It gives a
real `python -m phenotypic` subprocess 10 s to exit. It failed in some mutant tasks on loaded
nodes (J20, J22–J34 at `b121dbb0c`), and in every `CB` task of the first pass at `becbf8107`,
where the harness copied `src/` without `__pycache__` and the subprocess recompiled the whole
package. It is never the only failure of a killed mutant. The baseline passed with it, and so
did J4 and J7 at `b121dbb0c` (`68 passed`). The first pass's rows are kept in
`gate-results/guiplan/prb/j/mut-becbf8107/`; its verdicts match the final table, except that
J4 and J7 were wrongly "killed" there by this test alone.
