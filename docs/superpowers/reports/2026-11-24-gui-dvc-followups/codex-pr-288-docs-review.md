# PR 288 documentation and test review

Reviewed head `392e76788e0f32f1a5411e58754230f88247a143` against the GitHub base `853bc5bf764858d49eb27dce100845290d616e9d`.

## Findings

1. **[P2] Restore the live-SLURM harness's existing safety tests.** The new GPU helper test at `tests/unit/gui/run_console/test_slurm_live_harness.py:12` replaces an existing module with 24 test functions. The old coverage has no replacement. It specifically checked that cleanup refuses symlinked or swapped paths, preserves retained evidence, and can reconcile partially recorded jobs. The GPU acceptance test still calls the same cleanup at `tests/integration/gui/test_run_console_slurm_live_gpu.py:144`. Append the new cases or put them in a separate module. [PR diff](https://github.com/exfab/PhenoTypic/pull/288/files)

2. **[P2] Guard the force-commit behind a verified restart.** The local recipe at `docs/source/how_to/pages/dvc.md:493` executes `dvc commit -f` after a failed restart if the commands are pasted into a normal shell. For example, a preflight error preserves the previous results, and force-commit then records those results with the changed pipeline. The SLURM recipe at line 507 has a second route to the same failure. If the old run is still live, `_cli_wait.py:1275` attaches to that run, skips the requested restart, and can return success for the old results. Require a successful local restart before force-committing. For SLURM, drain any earlier generation and verify the waiter followed the new restart before recording results. [DVC commit reference](https://doc.dvc.org/command-reference/commit)

3. **[P3] Correct the GPU profile tutorial for detector-only pipelines.** `docs/source/tutorials/gui/05_run_slurm.md:41` says the GPU section never appears for CPU-pinned embedders or pipelines without an embedder. Full mode with a GPU detector shows it regardless to configure Stage 2 (`_launch_plan.py:209`). The same section at line 48 implies that a full-mode detector alone also activates Stage 4 under Auto. This needs an eligible embedder and is distinct from the detector making the GPU section visible.

4. **[P3] Keep the predicted and submitted live GPU profiles consistent.** In `tests/integration/gui/test_run_console_slurm_live_gpu.py:72`, a configured CPU account is added to the CPU SLURM arguments. When the selected GPU profile is `short_gpu`, the code omits its account for both the probe and GPU overrides (`tests/_support/live_slurm.py:1497`, `:1529`). The real job still inherits the CPU account, while `sbatch --test-only` did not use it. This can give a successful prediction for a job that is later refused with that account. The spec describes `short_gpu` as using no explicit account. Make the probe honor the actual inherited profile or avoid inheriting the CPU account for this case.

## Verification

- GitHub reported PR 286 open and PR 288 mergeable against its exact head. The PR 288 merge commit includes that base as a parent. `git diff --check` completed successfully.
- The reviewed harness diff added 73 lines and deleted 1,190. The previous module declared 24 test functions, including parameterized tests. The new module declares nine. The previous cleanup test names were absent from the exact head's test tree.
- A local call using `GPU_PROFILES["short_gpu"]`, `parse_slurm_args`, and `resolve_stage_slurm_args` confirmed an account-free probe and an effective GPU profile retaining the configured CPU account. The check submitted no jobs.
- The DVC finding follows from the recipe, the documented `dvc commit -f` behavior, and the waiter's attach path. No DVC command or live scheduler test was run for this review.
