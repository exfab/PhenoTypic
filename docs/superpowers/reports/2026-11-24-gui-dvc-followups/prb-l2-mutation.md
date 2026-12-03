# PR B lane L2 (C18): mutation check, PB1 T2 and PB3 T1

**Tree:** detached worktree `/bigdata/exfab/anguy344/gate-worktrees/prb-l2-mut-e92840169` at
`e92840169` (PB3 T1's commit; `bc31a9441` after it only rewraps lines). **Job:** `32683972`
(`short`, node `c23`, 8 CPUs), log
`/bigdata/exfab/anguy344/gate-results/guiplan/prb/l2/mutation-32683972.log`, raw table
`mutation_results.tsv` beside it. **Harness:** `mutation_harness.py` in the same folder.

**Procedure.** Every mutant deletes one guard or conjunct, never an inversion. The harness
holds the targets' bytes in memory by full path, applies one mutant (its anchor must occur
exactly once), runs the named test files with the worktree's `src` first on `PYTHONPATH`
(checked: `_state.py` imports from the worktree), then writes the saved bytes back and checks
the sha256, in a `finally` that a `SIGTERM` also reaches. It refuses to mutate on a red
baseline. No `git checkout --`.

- Baseline, all three files: `66 passed`. `dirty=0` before, `dirty_end=0` after.
- Tests run per mutant: `tests/unit/gui/run_console/test_state.py` and `test_form.py`; M14 and
  M15 add `tests/integration/cli/test_gui_measure_argv.py`.
- **Survivors: 0 of 19.** Each mutant was killed by the test named for it.

A first attempt (`32683189`, node `c16`, `CPULoad` 78 on 64 cores) was cancelled after M1
because each run took about 12 minutes. M1 was already killed by the expected test. The SIGTERM
had no handler then, so the cancelled run left `_state.py` mutated. It was restored from
`git show e92840169:<path>` bytes (sha256 `a508f5e9…` matched) before the rerun, and the
handler was added.

| # | Mutant (deletion) | File | Killed by | Result |
|---|---|---|---|---|
| M1 | `run_state_to_json`: the default-omission guard on `embed_stage` (always emitted) | `_state.py` | `test_defaults_leave_the_json_and_the_digest_unchanged` | killed (1 failed) |
| M2 | `run_state_to_json`: the default-omission guard on `cli_mode` (always emitted) | `_state.py` | `test_defaults_leave_the_json_and_the_digest_unchanged` | killed (1 failed) |
| M3 | `run_state_to_json`: `embed_stage` never emitted | `_state.py` | `test_defaults_leave_the_json_and_the_digest_unchanged` | killed (1 failed) |
| M4 | `run_state_to_json`: `cli_mode` never emitted | `_state.py` | `test_defaults_leave_the_json_and_the_digest_unchanged` | killed (1 failed) |
| M5 | `run_state_from_json`: `embed_stage=` not passed | `_state.py` | `test_defaults_leave_the_json_and_the_digest_unchanged` | killed (1 failed) |
| M6 | `run_state_from_json`: `cli_mode=` not passed | `_state.py` | `test_defaults_leave_the_json_and_the_digest_unchanged` | killed (1 failed) |
| M7 | `_choice_or_default`: the `isinstance(value, str)` conjunct | `_state.py` | `test_an_unknown_cli_mode_in_a_preset_loads_as_full` | killed (1 failed) |
| M8 | `state_from_controls`: `embed_stage=` not passed | `_state.py` | `test_state_from_controls_reads_the_embed_stage[gpu,inline]` | killed (2 failed) |
| M9 | `state_from_controls`: `cli_mode=` not passed | `_state.py` | `test_state_from_controls_reads_the_cli_mode[measure]` | killed (1 failed) |
| M10 | `state_from_controls`: the `embed_stage` validation | `_state.py` | `test_state_from_controls_refuses_an_unknown_embed_stage` | killed (1 failed) |
| M11 | `state_from_controls`: the `cli_mode` validation | `_state.py` | `test_state_from_controls_refuses_an_unknown_cli_mode` | killed (1 failed) |
| M12 | `to_argv`: the `!= "auto"` guard on `--embed-stage` | `_state.py` | `test_auto_emits_no_flag` (also `test_to_argv_emits_required_explicit_path_options`) | killed (2 failed) |
| M13 | `to_argv`: `--embed-stage` never sent | `_state.py` | `test_gpu_and_inline_emit_the_flag[gpu,inline]`, `test_the_measure_argv_carries_only_accepted_flags` | killed (3 failed) |
| M14 | `to_argv`: the measure guard on `--input` | `_state.py` | `test_the_measure_argv_carries_only_accepted_flags`, `test_switching_cli_mode_keeps_the_input_slot`, `test_a_measure_argv_needs_no_input_folder`, all 12 `test_every_measure_argv_parses` | killed (15 failed) |
| M15 | `to_argv`: the measure guard on `--dry-run`/`--retry-failures`/`--sample` | `_state.py` | `test_the_measure_argv_carries_only_accepted_flags`, the 6 `every_flag` cases of `test_every_measure_argv_parses` | killed (7 failed) |
| M16 | `to_argv`: the `not measure and` conjunct of the input requirement | `_state.py` | `test_a_measure_argv_needs_no_input_folder` | killed (1 failed) |
| M17 | `_form`: `debounce=True` on the GPU-stage textarea | `_form.py` | `test_the_gpu_textarea_is_debounced` | killed (1 failed) |
| M18 | `_form`: the Full / Measure radio | `_form.py` | `test_the_cli_mode_radio_sits_beside_the_execution_mode` | killed (1 failed) |
| M19 | `_form`: the embed-stage hint slot | `_form.py` | `test_the_embed_stage_radio_sits_beside_retry_failures` | killed (1 failed) |

M1 is the mutant the lead named: with the default-omission removed, the digest test fails on
its literal pre-PR-B JSON. The literal and the digest
(`sha256:fd195588…09c2`) were computed by `run_state_to_json` and `_command_digest` at
`54bf3e642`, before either field existed.

**A note on cost.** Run alone (`-n 0`), `test_gui_measure_argv.py` takes 31 s: 29 s for the
module fixture's forward run, and under 1 s for each of its 16 cases (job `32684304`, node
`c07`). Under `-n 8`, every xdist worker builds its own copy of the module fixture. On a loaded
node that took 5 to 15 minutes. A gate should give this file a small worker count.
