# C4 mutation check: the observer hook and the snapshot badge (#283 PA1 T5–T6)

**Tree:** `feat/gui-dvc-followups` @ `007b27f7d` (T5 `0078f93eb`, T6 `007b27f7d`).
**Harness:** `/bigdata/exfab/anguy344/gate-results/guiplan/c4/mutate.py`, Slurm job
`32633277` (`batch`, log `/bigdata/exfab/anguy344/gate-results/guiplan/c4/mutate-32633277.log`).

**Procedure.** Mutate by deletion, one at a time:
1. Back up each mutated file by full path to `gate-results/guiplan/c4/backups/`.
2. Refuse a red baseline. All five killer tests passed unmutated: `5 passed`, rc 0.
3. Apply one mutant and run its named killer tests.
4. Restore from the saved bytes in a `finally`, then check the sha256.

`git checkout --` was never used. Hashes after the run match the committed blobs:
- `_slurm_observer.py`: `d9c63d8b…ef520`;
- `_snapshot_status.py`: `5ea1a4b2…8f3b6`.

They were also checked independently (`sha256sum -c` against a snapshot taken before the job).

## Mutation table

| # | Mutant (deletion) | Killer test | Result |
|---|---|---|---|
| M1 | **Badge: the arm's currency fall-through is deleted.** The "Run complete · N images failed" return is hoisted above `snapshot_is_current()`. | `test_snapshot_status.py::test_a_refinalized_run_with_failures_reads_changed_on_disk[True-expected0]`, `[False-expected1]` | **killed**: both rows read "Run complete · 1 images failed" where they expect "Changed on disk" |
| M2 | **Observer: `_apply`'s `failed_images=observation.failed_images` carry to `compare_and_set` is deleted.** | `test_slurm_observer.py::test_a_finalizer_closed_fence_with_failures_is_complete_with_failures` | **killed** |
| M3 | Observer: `failed_images=outcome.failed_images` is deleted from the hook's `_Observation`. | same | **killed** |
| M4 | Observer: the hook call at the "inactive, no marker" branch is deleted. The branch returns to the bare `failed`. | `test_slurm_observer.py::test_a_staged_terminal_incomplete_reaches_the_hook` | **killed** |
| M5 | Badge: the conjunct `and failed_images is None` is deleted from the unfinished arm. | `test_snapshot_status.py::test_a_current_run_with_failures_reads_complete_with_n` | **killed**: reads "Run failed · refresh snapshot" |

M1 and M2 are the two mutants the brief requires. M3–M5 are extra conjuncts of the same two changes. None survived.

## Deviation: `finished_run_outcome`'s return type (amends spec PA4 and plan PA1 T5)

Spec PA4 and plan PA1 T5 fixed `finished_run_outcome(output_dir, generation) -> RunExitCode | None`. T5 also requires two things:
- the observer records N (`_Observation(..., failed_images=N)`);
- the observer adds no `resolve_run_state` call. The AST guard `test_the_observer_asks_resolve_run_state_once_and_shallowly` pins exactly one, in `_run_marker_observation`.

Together these left N with no source. N was computed inside `finished_run_outcome`, as `_run_snapshot().finished_with_failures`, and then dropped by the trailing `[0]`.

The team lead approved this resolution:
- `finished_run_outcome` now returns `FinishedRunOutcome(code: RunExitCode | None, failed_images: int | None)`. It is a `NamedTuple` in `_cli/_cli_wait.py`, and both fields come from one snapshot.
- The readers rule keeps its single `_cli` exception. No `resolve_run_state` site is added, and the observer imports no new `_cli` symbol.
- C1's two assertions in `tests/unit/cli/test_cli_wait.py` (`test_an_all_failed_run_exits_3`, `test_an_all_failed_slurm_run_exits_3`) now compare against `FinishedRunOutcome(RunExitCode.COMPLETE_WITH_FAILURES, 2)`.

## Other notes

- **`_pin_completion` also pins the verdict** (`test_snapshot_status.py`). A pinned `failed` `RunState` with `images={}` has no tree, so the real verdict sees no marker and no deliverables. It reads that as D16's all-failed arm and returns `0`. Pinning the verdict to `None` keeps the existing map test's `failed` row meaning "a failed run the verdict does not confirm". The confirmed arm is tested over real trees.
- **Out of scope, reported only:** `run_finished_with_failures` returns `0`, not `None`, for a `failed` state whose `images` mapping is empty. No real disk state can produce it, because `resolve_run_state` reaches `failed` only when some image's verdict is `failed` (`sdk_/_run_state.py:2082-2083`). A synthetic state can, so a `failed == 0 → None` guard in the verdict would make it total.
- **Fixture:** `build_run_with_failures` gains `viewer_bindable=False`. When true it adds `Metadata_ImageName`, which `OutputRoot.discover` requires. The default leaves every other caller's bytes unchanged.
