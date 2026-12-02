# PR A regression record (PA7)

**Branch:** `feat/gui-dvc-followups`, rebased onto `b5ae7cec8` (#281's branch with `origin/main`
@ `ff6912134` merged in; the one conflict, `_cli/_cli_failure_tracker.py`, kept #284's
launch-digest memo around #281's store-tree digest body).

## Rebase

`git rebase --onto b5ae7cec8 36b9e840e feat/gui-dvc-followups`: 60 commits, no conflict. The
line delta between the pre-rebase tip and the rebased tip equals `36b9e840e..b5ae7cec8`
exactly (checked by sorted `+/-` line comparison), so the rebase added only `main`'s changes.

## Full sharded regression at `2bd8fa928`

24-shard array `32652851` (short, 8 CPU, `-n 8`, every `test_*.py` under `tests/unit`,
`tests/smoke`, `tests/integration`, `tests/gui`, 931 files) plus the torch lane `32652852`
(50 files, foundation venv), in the detached worktree `prA-final-2bd8fa928`, env synced with
`--extra tune --extra topology`; every shard printed `dirty=0` at start and end.

| | passed | failed | skipped | xfailed |
|---|---|---|---|---|
| total | 18,432 | 1 | 155 | 24 |

The one failure is
`tests/integration/gui/test_run_console_callbacks.py::test_immediate_local_exit_terminalizes_allocated_generation`,
pre-existing (a fixed 10 s deadline on a real subprocess; fails at base, see the orchestrator's
known-issues list and `c2-mutation.md`). The 13 inherited reds from #281 are green.

## After the final review

The whole-branch review (`pr-a-final-review.md`) fixes landed in `c33ebf1a0..4bbfbd4e0`; their
affected surface (81 files, two jobs) is 938 + 985 passed with 0 failed, and mypy stays at the
branch baseline of 487 with none in a changed file (`pr-a-final-review-fixes.md`).

## Live CPU SLURM lane (PA7 T1 Step 5)

- At `2bd8fa928` (jobs `32653231`, `32653893`): the cancellation test passed; a GUI-equivalent
  `submit_slurm` on a 2-image synthetic tree returned exit 4, the record went `submitting →
  queued → running → reconciling → complete`, manifest 2 completed / 0 failed. The ordinary
  test failed on a stale assertion (`marker["schema_version"] == 1`), present on `main` since
  the run proof landed; fixed in `51f2e456a`. Two round-1 submits hit the 120 s submitter
  timeout on a cold GPFS venv (spec R12), not a code path.
- At `51f2e456a` (job `32654959`): `2 passed in 309.84s`, first attempt.
- The harness's active-output guard protected a decoy output (a real local synthetic run): the
  no-active-output sentinel requires `host=bluejay` and an empty queue, which could not be true
  from a compute node while the gate array was queued. No sentinel was written.

## Pre-existing, attributed, not PR A

- `test_run_console_fake_slurm.py::test_ordinary_slurm_submit_and_cancel_is_generation_fenced`
  (e2e): fixed 20 s harness budgets flake on cold or oversubscribed nodes at every SHA
  (`e2e-slurm-attribution.md`).
- `test_streamed_submitter_timeout_stops_pipe_inheriting_descendant`: intermittent, fails at
  the pre-simplify base too (`simplify.md`).
- `test_run_app_owns_one_startable_observer_lifecycle`: order-dependent atexit hook.
