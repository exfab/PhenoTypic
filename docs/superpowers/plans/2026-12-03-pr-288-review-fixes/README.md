# PR 288 review fixes implementation plan

**Target.** PR 288 at `392e76788e0f32f1a5411e58754230f88247a143`, stacked on PR 286 at `853bc5bf764858d49eb27dce100845290d616e9d`. Implement on the PR head in an isolated checkout. Confirm the head and base before starting. If either moved, compare the new diff with the review and retain any fixes already present. [PR 288](https://github.com/exfab/PhenoTypic/pull/288)

**Outcome.** Fix all six P2 and three P3 findings. Measure requires a finished, claimable forward output. A run record reports only the outcome of its own invocation. The DVC recipe commits outputs from the verified restart. The GPU tests preserve cleanup coverage and probe the profile they can actually submit. [Review and reproductions](../../reports/2026-11-24-gui-dvc-followups/codex-pr-288-review.md)

**Sequence.** Work through tasks 1–3 in order because they share registry and CLI behavior. Task 4 owns scheduler closure and UI reconciliation. Tasks 5–6 cover documentation and harness coverage. Run the affected checks after each task and the integration gate after all changes are in place. Finding numbers follow the proposed fixes. Source paths abbreviated below are relative to `src/phenotypic/`.

## Execution clusters

| Cluster | Tasks and shape | Shared files and dependencies | Gate |
| --- | --- | --- | --- |
| A | 1, claim seam | Run registry shared with C | Claim tests and diff review before B |
| B | 2, publication seam | Runs after A to verify the CLI on a safely claimed output | CLI exit and GUI status tests before C |
| C | 3, recovery keystone plus owner parsing leaf | Run registry shared with A. Uses B's exit contract | Rehydration and ownership tests, then combined Measure review |
| D | 4, scheduler seam | Owns SLURM lifecycle, waiter, observer and their tests | Scheduler and waiter tests, then independent lifecycle review |
| E | 5, documentation sweep | Uses the waiter's existing interface. Owns the two documentation pages | Exercise the recipe, then build docs |
| F | 6, harness keystone plus test relocation | Owns live harness and profile tests | Collect and run both modules, then review the effective request |

The dependency graph is `A → B → C → Measure review` and `D → lifecycle review`. E and F have disjoint files and can run alongside A and D. All six gates feed a final simplification review and the combined regression. Implementation uses frontier models with high reasoning for the state and scheduler seams, and a mid-tier model with medium reasoning for the bounded harness changes. Frontier review covers the integrated behavior.

## Task 1. Protect unfinished forward outputs

Covers P2 finding 1. Work in `_gui/shell/_runs_registry.py`, `_cli/_cli_staged_orchestration.py`, and `sdk_/_run_state.py` if the evidence reader needs a selective override. Extend `tests/unit/gui/shell/test_runs_registry.py` and use the existing CLI/GUI Measure fixture for the launch-level check.

- [x] Reproduce the claim bug with a two-image forward run. Keep one verified store, remove the other store and its record, and add an active ledgered fence whose scheduler job is terminal. Assert that the Measure claim must fail before a child starts or the owner is replaced. Compare the surviving store and master table with their pre-claim contents.
- [x] Propagate `cli_mode` through `allocate`, `_assert_output_claimable_locked`, and `_foreign_run_conflict`. Keep the existing dead-fence exception for Full and Validate. For Measure, check ownership and scheduler quiescence independently of the forward verdict. `resolve_run_state` can return `complete` before it evaluates liveness, so an old completion proof alone cannot clear an active fence.
- [x] Reuse the fence retirement candidate check to bind scheduler evidence to a generation and its ledger. When the only remaining liveness signal is that verified dead fence, let the existing SDK verdict evaluate the underlying run while excluding exactly that fence. Retain checks for a live GUI owner and any replacement scheduler generation. Revalidate the fence and ledger before accepting the exclusion. Keep the GUI check read-only and leave actual fence retirement to the CLI.
- [x] Require the existing `complete` verdict or confirmation from `run_finished_with_failures`. Cover a complete output, a finished run with some verified stores and terminal failures, and the incomplete reproduction. Cover live jobs, unresolved intents, missing ledger evidence, and a fence replacement as refusals. An inactive fence with jobs still draining also refuses Measure. Confirm Full still resumes the incomplete case. A confirmed all-failed forward run still follows the CLI's existing store requirements.
- [x] Keep the public SDK resolver signature. Use an internal entry point only for the scheduler generation verified by the Measure claim. Rerun the SDK signature guard and its Measure and run-state callers.

## Task 2. Report local Measure publication failures

Covers P2 finding 2 in the proposed fixes. Work in `phenotypicCLI.py` and its aggregate publisher, and add focused cases to `tests/unit/cli/test_measure_pass_completion.py` and `tests/integration/gui/test_run_console_callbacks.py`.

- [x] Start from a completed output and make the required master publication fail during an otherwise successful Measure pass. Inject the write failure at the aggregation boundary so the test works under different user permissions. Assert that the old master and proof survive and that the actual CLI currently returns the wrong exit code.
- [x] In local Measure finalization, return `RunExitCode.ERROR` when a required publication fails. Apply the guard before the success footer and the image-count exit calculation. End stderr with the failed publication reason so the shared exit observer can display it. Use the existing branch that decides whether publication is required. Require fresh TSV and Parquet mirrors before certifying the aggregate. Keep the intended no-publication cases and the best-effort manifest refresh behavior.
- [x] Verify failed publication returns `1` even if there were also terminal image failures. Pin exit `0` for successful publication and exit `3` for a finished pass with terminal image failures. Verify Recent Runs reads `failed` and carries the actionable error. Exercise inline Measure and cover GPU Measure through the existing local Stage 4 fixture or an injected Stage 4 result.

## Task 3. Recover local Measure ownership and parse old records

Covers P2 finding 3 and P3 finding 7 in the proposed fixes. Work in `_gui/shell/_runs_registry.py` and `tests/unit/gui/shell/test_runs_registry.py`.

- [x] Add a recovery case where a completed forward tree has a nonterminal local Measure record and its process is gone. Exercise both startup rehydration and dead-owner release. Add a control for a recorded, terminal Measure outcome.
- [x] Use the Measure record's own persisted exit, when one exists. If its exit is unobserved and the owner is proven dead, use the existing terminal `failed` state with a detail explaining that the outcome could not be verified. Leave `returncode` and `failed_images` unset in that case. Use the same decision in startup and dead-owner repair. Keep the durable repair under the existing ownership lock.
- [x] Preserve the claim and the PID while the owner remains potentially live. Apply the existing dead-owner check at a subsequent claim so a rehydrated in-memory record cannot strand the output after the process exits. Refresh the matching in-memory record after durable repair even if its replacement is refused. Verify the live-to-dead transition and that a competing registry cannot take over a live or unverifiable owner.
- [x] Validate `cli_mode` is a string before using the closed value set. Missing, unsupported, and malformed values use the documented `full` fallback. Test absent, unknown string, array, and object values on otherwise valid owners and confirm a valid `measure` value still round-trips.

## Task 4. Retain SLURM dispatcher failures during cleanup

Covers P2 finding 4 in the proposed fixes. Work in `_cli/_cli_slurm_lifecycle.py`, `_cli/_cli_wait.py`, and `_gui/run_console/_slurm_observer.py`. Extend `tests/unit/cli/test_slurm_lifecycle.py`, `tests/unit/cli/test_cli_wait.py`, and `tests/unit/gui/run_console/test_slurm_observer.py`.

- [x] Pin both the scheduler transition from `COMPLETING` to `CANCELLED` after a dispatch error and the order of writes. The first inactive fence that a reader can observe must already carry the dispatcher failure. Also pin a real user cancellation that wins the close and a failure from an older generation that has lost ownership.
- [x] Publish the generation-scoped dispatcher failure and deactivate the fence in one locked write before scheduler cleanup. Record a durable dispatcher close reason through the existing fence field. Preserve the original submission error if cleanup also fails. If adding cleanup detail after the first write, restrict it to the same dispatcher-owned failure. Reuse the existing job reconciliation after the fence closes. A later dispatcher or finalizer must respect an earlier user cancellation.
- [x] Teach the waiter and observer to distinguish the dispatcher close reason from cancellation. Recheck the bound fence after the scheduler query before choosing a terminal outcome, since it can close during that query. Show `reconciling` while jobs drain and use `finished_run_outcome` once all jobs are terminal, including when a prior observer poll persisted `cancelling`. Preserve the existing process-mode exit `3` rule where it applies, and carry the fence's error in the status detail. Keep existing behavior for legacy fences and the existing waiter test for cancellation followed by a late error.
- [x] Run the clean and unfinished Stage 4 Measure observer tests, the ordinary completion tests, and the existing cancel/recovery tests. Assert that the GUI retains the failure reason and offers a relaunch only after the required scheduler evidence arrives.

## Task 5. Make the DVC recipe and GPU tutorial precise

Covers P2 finding 5 and P3 finding 8 in the proposed fixes. Work in `docs/source/how_to/pages/dvc.md` and `docs/source/tutorials/gui/05_run_slurm.md`.

- [x] For a local DVC restart, capture the old processing identity. Chain successful `--restart`, verification of the new processing identity and current publication, and `uv run dvc commit -f run`. Reuse `run_identity` from `phenotypic.sdk_` and the existing waiter verdict. Keep the Git commit after the DVC step succeeds. A forward CLI exit code alone can miss publication failure.
- [x] For SLURM, drain the earlier run separately when it exists. Submit `--restart` directly and require submission exit `4`. Capture the new scheduler generation and processing identity, wait using the existing wait-only form, then verify that the same generation finished and published for the new identity before committing. Treat exit `3` as an explicit operator decision. Keep other writers out of the output through the commit. If the waiter times out, resume waiting for the captured generation without submitting another restart. Include the identity checks in the recipe so waiting for an older run or switching generations during the wait cannot approve the commit. [DVC commit reference](https://doc.dvc.org/command-reference/commit)
- [x] Validate the shell control flow with a fake submitter/waiter and a commit spy. Check a failed local restart, a missing or stale proof, a successful wait for the old generation, a generation change, a verified successful restart, and exit `3` with and without explicit acceptance. The abort cases must leave the lock file alone. Use disposable output for any real DVC check.
- [x] Correct the SLURM tutorial. In Full mode, a `GpuDetector` can expose the GPU controls for Stage 2 independently of embedder eligibility. Auto uses Stage 4 only for eligible embeddings. In Measure mode, `--gpu-slurm` supplies the GPU profile. Check the wording against detector-only, CPU-pinned, compatible embedder, and Measure cases already covered by `test_launch_plan.py`.

## Task 6. Restore harness coverage and match GPU accounts

Covers P2 finding 6 and P3 finding 9 in the proposed fixes. Work in `tests/unit/gui/run_console/test_slurm_live_harness.py`, a sibling `test_slurm_live_gpu_harness.py`, `tests/_support/live_slurm.py`, and `tests/integration/gui/test_run_console_slurm_live_gpu.py`.

- [x] Restore the 24 original harness test functions from the exact PR base. Move the nine new GPU helper tests into the sibling module. Check collection and execution of both files, including symlink and path-swap checks, evidence retention, and hidden or partially recorded scheduler jobs. Verify the test shard or workflow still collects both modules.
- [x] Read `PHENOTYPIC_TEST_SLURM_ACCOUNT` once before candidate selection and pass that value through to the GUI form state. Keep `short_gpu` account-free as specified. If the CPU override would flow into the GPU profile, exclude `short_gpu` from the test's candidates with an explicit diagnostic. Keep `exfab` eligible with its explicit GPU account. Use the same effective resource flags for the selected probe and its generated submission.
- [x] Parameterize the fake-scheduler tests for an unset CPU account and an explicit CPU account. Check the exact probe and effective submission accounts for each eligible candidate, check the exclusion diagnostic, and confirm the earliest-start selection still uses the eligible profiles only. The unit tests must submit no scheduler jobs.

## Verification gate

- [x] Use `run-phenotypic-test` and `uv` for all pytest runs. Set `QT_QPA_PLATFORM=offscreen` for headless runs. Clear project `addopts` and reapply `-m 'not slow'` for focused captured runs. Run task-level checks first, including each new regression against the original PR head to confirm it detects the reported behavior.
- [x] Run the combined CLI, SDK, and GUI unit files above, `tests/unit/sdk_/test_run_state.py`, `tests/unit/gui/run_console/test_launch_plan.py`, and `tests/integration/cli/test_gui_measure_argv.py` plus `tests/integration/gui/test_run_console_callbacks.py`. Run Ruff on explicit changed Python paths, `git diff --check`, and the GUI ledger checks if their documented assertions change. Build the affected docs using the repository's docs environment.
- [x] Run the full sharded regression once. Reproduce known failures on the original PR and rerun the affected tests after fixing a regression. [Execution results](../../reports/2026-12-03-pr-288-review-fixes/execution-results.md)
- [x] Run the opt-in live GPU acceptance on an available scheduler allocation. The `short_gpu` run passed on the final implementation revision and verified the embedding, GUI completion and scheduler cleanup. [Live acceptance results](../../reports/2026-12-03-pr-288-review-fixes/execution-results.md#first-successful-live-acceptance)
