# C14: simplify pass over PR A (#283 PA6 T3)

**Scope:** `git diff 49a8a82a6..2eebd5faf -- src/ tests/`, quality only. **Commit:**
`fdad413cb`. **Date:** 2026-12-02.

The PR A diff had already been through three deep reviews and their fix rounds, and most of
it is already factored (`_identity_digests_match`, `_source_set_matches`,
`excluded_store_names`, `measurement_deliverable_exists`, `judge_mutation`, `status_label`,
`is_pipeline_config_path`). Six changes were made. Each is small and keeps every conjunct the
mutation reports (`c1`–`c11-mutation.md`, `review-*-fixes.md`) list.

## Changes

| # | File | Change | Why it is behaviour-preserving |
|---|---|---|---|
| 1 | `_gui/run_console/_callbacks.py` | `_complete_submitted` (extracted by PA1, four levels of `if/else`) flattened with early returns. Its two identical "status unknown" arms now call one `_mark_submission_unknown(registry, run_id, generation, detail)`. Its three spellings of `{"submitting", "reconciling", "unknown"}` are now one `_AWAITING_SUBMITTER_STATUSES: frozenset[RunStatus]`. | Same branch order and conditions. Each early `return` returns the value the old code assigned to `completion` in that branch. The two detail strings are byte-identical, including the bind-failure one that used to be split across lines. `compare_and_set` takes `Iterable[RunStatus]`, so a frozenset is the same set. C3 mutants (i) and (j) are in `_complete_slurm_submission` and `resolve_pending_slurm`, neither touched. |
| 2 | `_gui/shell/_runs_registry.py` | `observe_local_exit` and `observe_finished_without_submission` ended with the same 14-line tail: copy, set status/returncode/failed_images/terminal_at/detail, bump the revision, persist-if-current, install. That tail is now `_commit_terminal_locked(run_id, record, *, status, returncode, failed_images, detail)`. | It is the same statements in the same order, called under the same `_lock`. `observe_local_exit` used to copy the record *before* its branch. The branch only reads `record` (`_local_completion_evidence_conflict` and `_confirmed_failed_images` assign nothing to it; checked), so copying after the branch gives the same candidate. The C3 (f)/(g)/(h) arms of `observe_finished_without_submission` are untouched. |
| 3 | `_gui/run_console/_slurm.py` | The exit-2 refusal (new in PA1) and the ambiguous arm built the same `"SLURM submission subprocess exited with code …"` message twice. Both now call `_exit_code_error(returncode, stdout=, stderr=)`. | Identical text. The exit-2 arm still **raises** before reconciliation and the ambiguous arm still **assigns** `ambiguous_error`, so C3 mutants (a) and (d) still apply. |
| 4 | `_gui/run_console/_request_safety.py` | `_ambient_metadata_descriptor_warning` built `Path(raw)` three times and is now `table = Path(raw)`. Its call site is reformatted (the old one was not black-shaped). | The same conditions and the same message. A dict payload whose path is not a string, or a non-dict payload, still falls through to the state message. |
| 5 | `_gui/shell/_source_picker.py` | The `_TABLE_EXTS = INPUT_TABLE_SUFFIXES` alias is gone, and the picker passes `INPUT_TABLE_SUFFIXES`. | The same object. No test referenced the alias (`grep -rn _TABLE_EXTS tests` was empty). |
| 6 | `tests/_output_layout.py`, `tests/unit/gui/results_viewer/test_curation_labels.py`, `tests/unit/gui/test_curation_does_not_unfence_the_run.py` | Two identical `_enforced_descriptors_match` helpers, both added by PA A, became one `enforced_descriptors_match(root, names)` in the shared layout module. | The same reads and the same predicate. Both tests import it, with `test_curation_labels.py` using a function-level import as the rest of that file does. |

## Considered and left alone

- **The three terminal-status sets** (`_runs_registry._TERMINAL_STATUSES` and the two
  `_TERMINAL_RUN_STATUSES` in `run_console/_callbacks.py` and `_slurm_observer.py`). Merging
  them looks like the obvious dedupe, but
  `test_runs_registry.py::test_every_terminal_status_set_in_the_gui_agrees` asserts that at
  least three such sets exist. That test pins "find every copy", so merging them would break
  it.
- **`_snapshot_status._confirmed_failed_images`** has the same shape as
  `_mutation_guard.mutation_failed_images`. Reusing the guard's version would make the
  lightweight badge module import `_mutation_guard`, which imports Flask and `_output_root`.
  That changes the import layering, which this pass may not do.
- **`RunRegistry._confirmed_failed_images`** resolves its own shallow state, unlike the other
  two. It is the only helper of the three that has no caller-held state, so it stays separate.
- **`_source_set_matches` re-sorts** a list that `_verified_work_ids` already sorted. That is
  defensive for any `Sequence`, and C1/C2 mutation-test that function, so it is unchanged.
- **The verdict's checks** (`run_finished_with_failures`) and the guard's two separate
  failed-count checks were deliberately not merged. The guard's comment explains why folding
  them would let one stand in for the other.
- **Dead code from the CSV retirement:** none found. `_atomic_write_csv` was already removed
  in PA5. `MEASUREMENTS_CSV`, `measurements_csv_path` and `BundleLayout.mirror_csv` are the
  legacy read names that Global Constraints keep.

## Gate

Tests ran in the detached worktree
`/bigdata/exfab/anguy344/gate-worktrees/c14-fdad413cb` at `fdad413cb`, after the full
`uv sync --group dev --group test-qt --group docs --extra gui --extra napari --extra tune
--extra topology`.

**Affected surface (69 files):** every test file that imports a changed source module (18,
minus the PLAYWRIGHT-gated `tests/e2e`), every importer of `tests/_output_layout.py`, and the
three startup-import guards. The list is at
`/bigdata/exfab/anguy344/gate-results/guiplan/c14/files.txt`.

- **Slurm job 32649215** (`batch`, 32 CPU, `-n 32`, `-p no:randomly -o addopts= -m "not
  slow"`): `2 failed, 1634 passed, 2 skipped, 2 xfailed, 19 warnings in 175.99s`, with
  `dirty=0` at the start and the end.
  - `test_run_console_callbacks.py::test_immediate_local_exit_terminalizes_allocated_generation`:
    known pre-existing (`known-issues.md`, a 10 s real-subprocess deadline).
  - `test_slurm.py::test_streamed_submitter_timeout_stops_pipe_inheriting_descendant`: the
    descendant's pid file was missing (`FileNotFoundError …/descendant.pid`).
- **A/B on one node, job 32649961** (`c07`, isolation, one tree at a time):

  | Test | Base `2eebd5faf` | `fdad413cb` |
  |---|---|---|
  | `test_immediate_local_exit_terminalizes_allocated_generation` | failed | failed |
  | `test_streamed_submitter_timeout_stops_pipe_inheriting_descendant` | failed (same `descendant.pid` error) | passed |

  The first test fails at the base too. The second also fails at the base, with the same
  error, so it is a timing flake of the process-tree test rather than this change. Job
  32649746 had it failing in isolation at `fdad413cb` on the same node, and change 3 touches
  only the exit-code message, never `_run_submitter_streamed`. Neither failure is caused by
  this pass.
- **mypy, job 32649216:** `Found 487 errors in 159 files (checked 848 source files)`. That
  equals the `49a8a82a6` baseline of 487, and none of the errors is in a file this pass
  changed.
- **ruff** (`uv run ruff check --fix` on the eight changed paths): all checks passed.
