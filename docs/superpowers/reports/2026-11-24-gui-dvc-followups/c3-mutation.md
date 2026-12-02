# C3 mutation check: the cancel/bind paths (PA1 T4)

**Tree:** worktree `gui-followups`, branch `feat/gui-dvc-followups`, at `50d46b248`
(PA1 T4). **Date:** 2026-12-01. **Slurm job:** 32632965 (`batch`), log
`/bigdata/exfab/anguy344/gate-results/guiplan/c3/mutation-32632965.log`.

**Method** (README Conventions): one conjunct deleted at a time, never inverted, except
mutant (b), which is the plan's own substitution (`cancel_inactive=False` → `True`). The
harness (`/bigdata/exfab/anguy344/gate-results/guiplan/c3/mutation_harness.py`, stdlib
only, run with `uv run --no-project python`) refused to start unless
`git status --short` was empty, every target matched `HEAD`, and every named test passed
on the unmutated tree (baseline: `13 passed in 192.13s`). For each mutant it backed the
target up by full path, applied the edit (asserting exactly one occurrence), ran the
must-fail tests with `--junitxml`, restored the target from the saved bytes and
hash-checked it. It never ran `git checkout --`.

- Each run: `env QT_QPA_PLATFORM=offscreen uv run pytest -q --no-header -p no:randomly
  -o addopts= -m "not slow" --junitxml=<file> -n <≤4> <node ids>`.
- A mutant is **killed** only when **every** one of its must-fail tests fails or errors
  (stricter than C2's "any").

**Result: 10 mutants, 10 killed, 0 survived.** After the last restore `git status --short`
was empty and every target hashed as at the start:

| File | sha256 |
|---|---|
| `src/phenotypic/_gui/run_console/_slurm.py` | `418c1b712f303071425b2f80c8618a8204802519e2e15fe92c0e319bc85901e4` |
| `src/phenotypic/_gui/shell/_runs_registry.py` | `36aa2e98cb12477ff76a428abb42e1259e53d75d5d6c8e87fe8504527d30f467` |
| `src/phenotypic/_gui/run_console/_callbacks.py` | `7278f30ede1264c03c08f9cfafbdd057e99bbf95e3bd40240d2765f23cd21aa1` |

## Results

`S` = `tests/unit/gui/run_console/test_slurm.py`, `R` =
`tests/unit/gui/shell/test_runs_registry.py`, `I` =
`tests/integration/gui/test_run_console_callbacks.py`.

| # | Mutant | Must fail | Outcome | Verdict |
|---|---|---|---|---|
| a | exit 4 re-routed through the ambiguous arm: `elif returncode != RunExitCode.SUBMITTED:` → `else:` (`_slurm.py`, `submit_slurm`) | `S::test_exit_4_with_a_durable_job_set_is_not_reconciled` | failed | killed |
| b | exit 4 with no job set reconciles with `cancel_inactive=True` | `S::test_exit_4_with_an_inactive_fence_never_cancels[none]` | failed | killed |
| c | `cancel_inactive=False` falls through to the ledger: the early `if not cancel_inactive: return …` deleted (`_reconcile_submission`) | `S::test_no_stale_binding_to_an_inactive_generation[4]` | failed | killed |
| d | exit 2 reconciles: the usage-error arm deleted, so 2 takes the ambiguous path | `S::test_exit_2_never_reconciles`, `S::test_usage_error_exit_never_cancels_an_inactive_generation`, `S::test_no_stale_binding_to_an_inactive_generation[2]` | all failed | killed |
| e | (extra) the 0/3 arm deleted, so exit 0/3 reads (and binds) the job set | `S::test_finished_without_submitting_binds_nothing[0]`, `[3]` | all failed | killed |
| f | (extra) registry: the `cancelling` → `cancelled` arm of `observe_finished_without_submission` deleted | `R::test_a_cancelling_record_meeting_a_finished_result_is_cancelled[0]`, `I::test_a_cancelling_record_meeting_a_0_3_result_is_cancelled[0]` | all failed | killed |
| g | (extra) registry: `cancelling` deleted from `_FINISHED_WITHOUT_SUBMISSION_FROM` | `R::test_a_cancelling_record_meeting_a_finished_result_is_cancelled[3]` | failed | killed |
| h | (extra) registry: the exit-0 evidence arm deleted, so exit 0 meets the exit-3 verdict | `R::test_finished_without_submission_0_with_completion_evidence_is_complete` | failed | killed |
| i | (extra) callback: `SlurmFinishedWithoutSubmission` deleted from `_complete_slurm_submission`'s accepted types | `I::test_a_0_result_lands_terminal_and_says_so` | failed | killed |
| j | (extra) banner: the `completion.finished` arm of `resolve_pending_slurm` deleted | `I::test_a_0_result_lands_terminal_and_says_so` | failed | killed |

(a)–(d) are the four the plan names (PA1 T4 Step 5). (e)–(j) are the other cancel/bind
and 0/3-arm invariants this task adds, each pinned by a named test.

## Notes

a. **Why (c) needs the intent row and the comment mock.** With the early return
   deleted, the inactive old generation's unresolved `intent` row reaches
   `query_scheduler_comments` (mocked to report nothing, so no test touches the real
   `squeue`) and comes back unresolved; `submit_slurm` then raises `SlurmSubmitPending`
   for the old generation, which the test refuses. Without the row the mutant would be
   invisible: an inactive fence with no ledger rows reconciles to "no jobs" either way.

b. **Why (b) is caught only by the `none` case.** With a durable job set, exit 4 never
   reconciles, so the flag's value is unobservable there; that is the design, not a gap.
   The `durable` case pins the other half of Minor 4: the job set bound is this
   generation's, never the stale versioned one in the metadata.

c. **Not mutated:** the `_CLICK_USAGE_ERROR_EXIT` constant's value and the ambiguous
   arm's own `cancel_inactive=True`. The latter is pinned by
   `S::test_the_timeout_arm_still_cancels_an_inactive_generation`, which passed before
   the change too (it pins behaviour the task keeps, not behaviour it adds).

## Addendum: review-pa1 I-1 (2026-12-02)

The PA1 deep review (`review-pa1.md`, I-1) found that exit `1`, the CLI's live-run refusal,
bound the GUI record to another run's generation. The fix (`47418a71d`) snapshots the fence
generation before the submitter is spawned; `_reconcile_submission(before_launch=...)` returns
no jobs for it, without cancelling or reading its ledger. Mutated in a detached worktree at
`a3d5b748f`, Slurm job 32633972, by
`/bigdata/exfab/anguy344/gate-results/guiplan/pa1/fix-mutants/mutants.py` (same method:
baseline green first, full-path backup, restore from bytes, sha256 checked):

| # | Mutant | Must fail | Outcome | Verdict |
|---|---|---|---|---|
| k | the pre-launch guard deleted: `if before_launch is not None and generation == before_launch: return …` (`_reconcile_submission`) | `S::test_an_ambiguous_exit_never_touches_a_generation_from_before_launch`, all 12 cases (active/inactive × submitted/intent × exit 1/timeout/stream error) | 12 of 12 failed | killed |
| l | the call site stops passing the snapshot: `before_launch=before_launch` deleted (`submit_slurm`) | the same 12 cases | 12 of 12 failed | killed |

Kept, and still green on the fixed tree: `S::test_this_launchs_generation_is_still_reconciled_over_an_old_fence`
(`[open]` binds this launch's generation after exit 1, `[closed]` cancels it after a timeout,
and the older fence is never cancelled), and
`S::test_the_timeout_arm_still_cancels_an_inactive_generation`, now with the fence written by
the launch itself.
