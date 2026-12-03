# PR B lane L1 (C17): mutation checks for PB1 T1 and PB2 T1

**Reviewed:** `decide_embed_stage` and its two CLI call sites (PB1 T1, `ed8f9bcf5`), and
`launch_plan`, `recorded_embed_stage` and the moved measure refusal (PB2 T1, `198a9e798`), with
the follow-up `0b2a826c6`.

**Method.** Deletion only, one conjunct or step at a time, never inversion (README
"Conventions"). Each mutant ran in a detached worktree at the SHA named, under
`/bigdata/exfab/anguy344/gate-worktrees/prb-l1-mut-*`, never in the lane worktree. The harness
(`/bigdata/exfab/anguy344/gate-results/guiplan/prb/l1/mut/run_mutants.py`):
- backs each file up by full path and restores it from the saved bytes in a `finally`, with a
  sha256 check, and on `SIGTERM` too;
- refuses to run if the unmutated baseline is red;
- prints `git status` at the end (`DIRTY_AFTER: ''` on every shard).

Tests import the mutated tree through `PYTHONPATH=<tree>/src:<tree>` (checked:
`phenotypic.__file__` and `tests._tiny_run.__file__` resolve inside the mutation worktree).
Logs: `/bigdata/exfab/anguy344/gate-results/guiplan/prb/l1/mut/<jobid>[-<shard>].log`.

The plan names no mutants for these two tasks, so the list below is the lane's own. It
covers every conjunct and step the new tests claim to pin.

**Test sets.**
- `_cli_embed_stage` and CLI mutants: `test_cli_embed_stage.py`, `test_cli_preflight_ordering.py`
  and `test_launch_plan.py`; baseline 142 passed.
- `_launch_plan` and `_run_state` mutants: `test_launch_plan.py` and
  `test_run_state.py::test_recorded_embed_stage_reads_the_config_block`; baseline 21 passed.

`_launch_plan.py`, `_run_state.py` and their tests are byte-identical between `198a9e798` and
`0b2a826c6` (`git diff --stat` empty), so the L and R rows hold at the final SHA.

## Final table (every mutant killed)

| ID | File | Deleted | SHA | Result | Tests that failed |
|---|---|---|---|---|---|
| M1 | `_cli_embed_stage.py` `decide_embed_stage` | `or facts.has_gpu_detector` from adoption's GPU profile | `0b2a826c6` | killed (3) | `test_decide_embed_stage_adopts_with_the_clis_profile_rule[detector-is-the-profile]`, `test_the_cli_adopts_a_gpu_detector_continuation_without_gpu_slurm`, `test_a_gpu_continuation_of_a_detector_pipeline_is_not_refused` |
| M2 | same | `gpu_slurm_given or` from the profile | `0b2a826c6` | killed (1) | `test_decide_embed_stage_adopts_with_the_clis_profile_rule[gpu-slurm-is-the-profile]` |
| M4 | same | the R1 call | `0b2a826c6` | killed (5) | `test_r1_is_refused_before_the_mutating_half[*]` (5 params) |
| M5 | same | the R2 call | `0b2a826c6` | killed (7) | `test_r2_is_refused_before_the_mutating_half[*]` (5), `test_r2_is_a_blocker_in_both_modes[full,measure]` |
| M6 | same | the `continuing` adoption step | `0b2a826c6` | killed (15) | every `test_decide_embed_stage_adopts_with_the_clis_profile_rule` case, the CLI pin, `test_r3_is_refused_before_the_mutating_half[*]` (6), and four launch-plan tests (A1, I10, R3, hint) |
| M7 | `phenotypicCLI.py` `_resolve_embed_stage` | the `pipeline is not None` guard on printing notes | `0b2a826c6` | killed (1) | `test_an_unloadable_pipeline_prints_no_embed_stage_note` |
| L1 | `_launch_plan.py` `_gpu_section_visible` | the Stage-2 clause (full and a `GpuDetector`) | `0b2a826c6` | killed (1) | `test_a_gpu_detector_alone_shows_it_in_full_and_not_in_measure` |
| L2 | same | `mode == "full" and` from that clause | `198a9e798` | killed (1) | `test_a_gpu_detector_alone_shows_it_in_full_and_not_in_measure` |
| L3 | `launch_plan` | `visible and` from `gpu_slurm_given` (I10) | `198a9e798` | killed (1) | `test_hidden_tokens_never_count_as_a_profile` |
| L4 | same | `mode == "full" and` from the continuation read | `198a9e798` | killed (1) | `test_r3_is_never_a_blocker_in_measure` |
| L5 | same | appending the measure output blocker | `198a9e798` | killed (3) | `test_measure_without_a_run_is_blocked[none,missing,empty]` |
| L6 | same | appending the reference-pipeline blocker | `198a9e798` | killed (1) | `test_measure_refuses_a_reference_pipeline_with_the_cli_text` |
| L7 | same | `mode == "full" and` from the `GpuDetector` refusal | `198a9e798` | killed (1) | `test_the_unstageable_detector_refusal_is_full_only` |
| L8b | `pipeline_facts` | the cache (load directly, decorator kept) | `0b2a826c6` | killed (1) | `test_the_pipeline_is_loaded_once_per_file_version` |
| L9 | `launch_plan` | `is_slurm and` from `visible` | `198a9e798` | killed (1) | `test_local_never_shows_it` |
| L10 | same | appending the adoption note to the hint (I9) | `198a9e798` | killed (1) | `test_the_hint_shows_adoption_on_a_pre_282_continuation` |
| L11 | `_measure_output_blocker` | `not _output_holds_a_run(...)` | `198a9e798` | killed (2) | `test_measure_without_a_run_is_blocked[missing,empty]` |
| R1 | `sdk_/_run_state.py` `recorded_embed_stage` | the `config is None` return (no state means no continuation) | `198a9e798` | killed (1) | `test_recorded_embed_stage_reads_the_config_block` |

## Survivors found, and what was done

| ID | SHA | Result | Action |
|---|---|---|---|
| M2 | `198a9e798` | **survived** (142 passed) | A real gap: no test continued a `gpu` run with `--gpu-slurm` as the only profile. `0b2a826c6` adds the `gpu-slurm-is-the-profile` case; M2 is killed at `0b2a826c6` (above) |
| M3 (`not is_slurm or` from the profile) | `198a9e798` | **survived** (142 passed) | **Equivalent:** `adopt_recorded_embed_stage` reads `gpu_profile` only when `is_slurm`. `0b2a826c6` drops the conjunct, and the docstring says the profile is consulted only on SLURM. Behaviour is unchanged (the CLI's old expression had the same redundant conjunct) |
| M7 | n/a | (pinned before running) | `0b2a826c6` adds `test_an_unloadable_pipeline_prints_no_embed_stage_note`; killed at `0b2a826c6` |
| L8 (decorator deleted) | `198a9e798` | killed, but only by the autouse fixture erroring on `cache_clear` (20 errors) | Not a behavioural kill. Replaced by **L8b** (bypass the cache, keep the decorator), killed by the load-once test |
| `not output_dir.is_dir()` in the measure output check | n/a | (would survive) | Redundant: `_output_holds_a_run` is `False` for a missing folder and for a file. Removed before mutation (in `198a9e798`, amended into PB2 T1) |

## Not mutated

- `_cli_reference.refuse_measuring_reference_pipeline` has no conjunct; its text is pinned
  exactly by `test_the_measure_refusal_message_is_the_clis`.
- The O5 and U9 note text, the gate and resolution inside `_resolve_with_notes`: moved
  unchanged out of `resolve_embed_stage_for_config`, and pinned by the existing, unedited
  `test_cli_embed_stage.py` tests (`test_resolution_table`, the U9 and O3 note tests, the
  O5 note test, the gate tests). The plan's proof that the refactor changed nothing is that
  file, green and unedited.
