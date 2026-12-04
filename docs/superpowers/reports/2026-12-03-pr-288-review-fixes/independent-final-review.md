# Independent review of the PR 288 follow-up

Reviewed `392e76788e0f32f1a5411e58754230f88247a143` through `d343ceb59ac06c25849407aeb654a4313ac98019`. Runtime code ends at `c4b963e8f1aeedd4f014a07ef4c75580ade5c5d2`.

## Findings

### P2. A dispatcher failure can release the output while a recovered job is still running

The observer looks up scheduler comments outside the lifecycle lock. `reconcile_observed_intents` then drops *every* result for a token as soon as another same-generation writer moves the token beyond `intent` or `blocked`. A narrower result can therefore suppress an additional concrete job ID. The next observer inventory reads the ledger, no longer sees an unresolved token, and never queries the additional job. It can persist a terminal status and release the output before that job drains. The original observer appended positive matches after its lookup. The new generation check is necessary, and the latest-status guard should apply to confirmations of absence. [Lifecycle reconciliation](../../../../src/phenotypic/_cli/_cli_slurm_lifecycle.py#L911-L943) · [Observer decision](../../../../src/phenotypic/_gui/run_console/_slurm_observer.py#L585-L649) · [Measure claim](../../../../src/phenotypic/_cli/_cli_staged_orchestration.py#L1213-L1243)

**Reproduction.** With the observer test helpers, register a complete forward tree using `_registered_complete_slurm_run`, ledger `chunk-0` as job `701`, and append a `blocked` row for `chunk-1`. Close the generation with `mark_generation_failed(..., closed_by="dispatcher")`. Configure `FakeScheduler` so jobs `701` and `702` are `CANCELLED` and job `703` is `RUNNING`. Replace `find_by_comments` with the following response, which models another reconciler winning the ledger lock while the observer's lookup is in progress.

```python
def find_by_comments(epoch, tokens):
    reconcile_observed_intents(out, epoch, {"chunk-1": ("702",)})
    return SchedulerCommentQueryResult(
        {"chunk-1": ("702", "703")}, live_queue_answered=True
    )
```

One `observe_once()` persisted `failed` and the ledger retained only `701` and `702`. A real `RunRegistry.allocate(mode="local", cli_mode="measure", ...)` then succeeded and replaced the durable owner. Its mocked scheduler probes asked only about `701` and `702`, while the fake scheduler still reported `703` as `RUNNING`.

**Suggested fix.** Under the existing generation lock, merge each newly observed positive ID into that token's per-job history even when another writer already reconciled the token. Deduplicate IDs already recorded, including completed IDs, so positive lookups do not reopen their terminal rows. Keep the latest unresolved status check for `reconciled-no-job`. Add an overlapping-query test that keeps the GUI in `reconciling` and refuses Measure until the second ID ends.

### P2. A transient queue outage can strand a real cancellation

The new requirement for a successful live-queue lookup is appropriate for declaring an unrecorded submission absent. `cancel_generation` applies it only to its first comment lookup. A successful rescan cannot durably clear the unresolved token left by an initial outage. Later GUI polls can clear such a token only on a dispatcher close, so a genuine cancellation can keep its durable owner in `cancelling` and refuse every relaunch. A second Cancel click cannot retry cleanup because the callback's status guard excludes `cancelling`. [Initial query and rescan](../../../../src/phenotypic/_cli/_cli_slurm_lifecycle.py#L828-L885) · [Observer reconciliation](../../../../src/phenotypic/_gui/run_console/_slurm_observer.py#L585-L609) · [Cancellation status](../../../../src/phenotypic/_gui/run_console/_slurm_observer.py#L632-L676) · [Cancel callback](../../../../src/phenotypic/_gui/run_console/_callbacks.py#L2796-L2825)

**Reproduction.** Register a SLURM run with submitted chunk `701` and a `blocked` token `chunk-1` that never received a job. Set the registry status to `cancelling`, call real `cancel_generation` with the following runner, and give the same runner to `SlurmCommandScheduler` in a bound observer.

```python
comment_queue_calls = []

def run_command(command, **kwargs):
    if command[0] == "squeue" and "--jobs" not in command:
        comment_queue_calls.append(command)
        if len(comment_queue_calls) == 1:
            return CompletedProcess(command, 1, "", "transient queue outage")
    if command[0] == "sacct" and "--jobs" in command:
        return CompletedProcess(command, 0, "701|CANCELLED\n", "")
    return CompletedProcess(command, 0, "", "")
```

The first `squeue` comment query fails and `sacct` succeeds with no matching comments. `scancel 701` succeeds. The immediate live-queue rescan and every subsequent observer comment query succeed and return no jobs. After three polls, the reviewed cancellation still reported `unresolved_tokens=('chunk-1',)` and `quiescent=False`, the last ledger row was `blocked`, and the durable owner was `cancelling`. An actual relaunch was refused. With `cancel_generation` loaded from the original PR head and the same fake scheduler and observer, the row became `reconciled-no-job` and the owner reached `cancelled`.

**Suggested fix.** Allow a live-queue absence observed after an inactive cancellation fence to resolve its still-unresolved tokens under the generation lock. Apply that in observer polling so recovery works even if every cancellation rescan ran while the queue was unavailable. Reconcile successful later scans in `cancel_generation` too so its result and journal reflect the evidence it obtained. Keep an accounting-only answer insufficient to declare absence, and test the outage-to-recovery sequence through the owner release.

## Measure ownership and publication

The SDK resolver retains its public call shape. Measure checks the durable owner independently, checks scheduler liveness even over a current forward proof, and uses the internal resolver's generation-specific exception only for a checked active fence. Local Measure recovery uses the persisted invocation exit or verified owner death. A live or unverifiable detached owner continues to block. Local aggregate failures and required mirror-write failures report exit `1` before the success footer. No additional regression was established in these paths beyond the second job's missing ledger evidence described above.

## Dispatcher and waiter

The winning dispatcher failure and close reason are written together before cleanup. The previous winning cancellation is preserved, and stale dispatcher cleanup cannot change another generation. The waiter preserves the documented process-mode exit `3`, and the observer retains the dispatcher reason while known jobs drain. The findings concern how scheduler evidence becomes durable before the observer makes its terminal decision.

## DVC restart gate

All four changed Bash blocks passed syntax validation. A fake waiter and commit spy confirmed one DVC commit on a verified run and no DVC commit when the aggregate check failed, the generation changed during the wait, or exit `3` was unaccepted. The explicit `--accept-failures` case passed the same identity and aggregate checks before committing. No real DVC or Git commit was made.

## Effective SLURM GPU profiles

The unit checks compared the rendered probe directives against the real Stage 4 script generated from GUI arguments. They exercised inherited CPU-account handling, the account-free `short_gpu` profile, the explicit `exfab` account, and rejection of inherited `SBATCH_*` overrides. The ordinary live harness retains separate cleanup tests. No scheduler job or live GPU probe was submitted in this review.

## Local verification

The focused CLI, GUI, and harness selection passed with **86 tests passed and 396 deselected**. Plugin autoload was disabled after the sandbox refused an unrelated plugin's localhost bind and Napari cache write. The two reproductions used the actual lifecycle and owner code with fake scheduler responses. `git diff --check` passed for the committed review range. The focused run did not repeat the full suite or live-cluster acceptance.
