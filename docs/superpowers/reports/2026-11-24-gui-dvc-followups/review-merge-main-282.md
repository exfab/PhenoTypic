# Review: the PR A (#286) x `main` (#282 via #287) merge, `91c7f70e3`

**Reviewer:** an independent agent, read-only on the shared worktree except for this file.
**Reviewed:** merge `91c7f70e3` (parents `57946f8a3` PR A, `dab321874` main), and the resolver's
account `merge-main-282.md` (`7d6c5aaa7`).
**Method:** per-file `git diff 57946f8a3 91c7f70e3` and `git diff dab321874 91c7f70e3` over
all 45 paths both sides changed; a script listing every line each side added that the merge
does not contain; tests and mutants as Slurm jobs on `batch` in two detached worktrees
(`gate-worktrees/rev-m286` at `91c7f70e3`, `gate-worktrees/rev-m286-main` at `dab321874`),
each with the full `uv sync` extras. Logs: `/bigdata/exfab/anguy344/gate-results/rev-m286/`.

## Verdict

The hard part, `_cli_wait.py`, is composed correctly, and its new rebase-gate tests do fail
when their ordering is reverted. **One auto-merged file was half-merged and leaves a red
test the resolver's report missed** (Critical 1). The PA11 active-fence amendment is
recorded, but it admits more than the amendment says (Important 1). Three mutants of
guarded behaviour survive (Important 2).

Counts: **1 Critical, 3 Important, 5 Minor.**

---

## Critical

### C1. `_recipe_state.py`: #282's inline unlink was auto-merged beside PR A's `_retire_old_typed_sibling`, and the merge turns a PR A test red

**Evidence.** `src/phenotypic/_gui/analysis/_recipe_state.py`:
- `:45` and `:48` import `old_typed_config_sibling` twice (#282 `e8cb451bd` added `:45`; PR A
  `98b334fa6` added `:48`). `ruff check` reports `F811` there (job 32676683).
- `:1160-1164`: #282's three lines now sit **inside** the publish `try`:
  ```python
  try:
      atomic_write_text(self.path, payload)
      old_path = old_typed_config_sibling(self.path)
      if old_path is not None:
          old_path.unlink(missing_ok=True)
  except Exception:
      logger.warning("Atomic write failed for %s", ...)
      return False
  self._retire_old_typed_sibling()
  ```
- PR A's `_retire_old_typed_sibling` (`:1182-1205`) runs after it, for the same file. Its
  docstring states the rule (review-pa4-pa5 M-6): a failed unlink is logged, and `save`
  still returns `True`.

The file auto-merged textually. The resolver's table lists it as "compatible", and its test
lists never ran its importers (`gate-results/guiplan/merge282/lists/*` hold no
`test_recipe_state_*` file).

**Measured.** `tests/unit/gui/analysis/test_recipe_state_retires_old_typed.py::test_a_failed_retirement_still_reports_the_publish`:

| Tree | Result | Job |
|---|---|---|
| merge `91c7f70e3` | **FAILED**: `PermissionError: read-only folder` from `_recipe_state.py:1164`; logs "Atomic write failed"; `save()` returns `False` | 32676696, confirmed again in 32677066 |
| main `dab321874` | `tests/unit/gui/analysis/` 59 passed (the file is PR A's, so it is absent) | 32676696 |

So "none is from the merge" in `merge-main-282.md` §Verification is false for this test.

**Failure scenario.** An Analysis-tab save, in a folder holding an old
`pipeline.json.pht-pipe` that cannot be removed (read-only or NFS-locked). The canonical
`pipeline.pht-pipe.json` is published. Then the unlink raises, and `save()`:
- logs "Atomic write failed", which is false;
- returns `False`;
- skips the `seed_mtime_ns`, `seed_source_fingerprint`, `last_json` and `source_payload`
  updates.

The caller then treats a published edit as refused. Per `mutate_and_save`'s contract, it
reloads from disk. The next save's compare-and-swap then runs against a stale seed.

**Fix.** Delete #282's three lines at `:1162-1164` and the duplicate import at `:45`. PR A's
`_retire_old_typed_sibling` already does the work, with the right failure semantics. That
makes the file equal to PR A's, plus nothing: #282's change to this file was exactly those 4
lines. Then re-run `tests/unit/gui/analysis/`.

---

## Important

### I1. The active-fence claim path also admits the *underlying* unfinished states that PR A refuses, and the amendment does not say so

**Evidence.** `src/phenotypic/_gui/shell/_runs_registry.py:1752-1772`. When
`completion == "active"` and the three retire conditions hold, it returns `None`
immediately. It never reaches the `failed` and `incomplete` arms (`:1773-1798`).
`resolve_run_state` reports `active` **in place of** whatever the tree underneath would
read, so nothing about that state is consulted.

#282's own pin does exactly this: `test_a_restored_lifecycle_allows_run_only_after_scheduler_confirms_termination`
(`tests/unit/gui/shell/test_runs_registry.py:402-424`) builds `build_incomplete_run` and
asserts it is **claimable**. Under PR A, the same tree with the fence closed refuses with
"output has incompatible non-GUI processing state …" (`:1794-1798`).

**What the amendment says, and what it leaves out.** Spec PA11's `active` row (as amended)
lists only the fence and scheduler evidence. §2.2's non-goal still reads "**Claiming an
unfinished or live run from the GUI.** It stays refused (PA11)" (`design.md:152`). That is
no longer true for an unfinished run under a dead, ledgered, retirable fence.

**Failure scenarios.** Each is consistent with what the scheduler reports, so the claim is
safe from a second writer. Each is inconsistent with PR A's other refusals:
- **Finalizer killed outside PhenoTypic.** A SLURM run whose finalizer was OOM-killed or
  `scancel`led by hand keeps an active fence over an `incomplete` tree. GUI Run is allowed.
  Close the same fence with the GUI's Cancel (`cancel_generation`), and the GUI now refuses
  with "re-run it from the CLI". The same run is claimable or not depending on who killed it.
- **Restored all-failed tree.** A `dvc checkout` can restore an active fence over an
  all-failed tree that has an earlier master. A forward GUI Run then lands on the R3-I2
  state, which `_foreign_run_conflict` otherwise refuses with its own remedy (`:1777-1789`).
  The relaunch cannot clear that state. The resulting `--retry-failures`/`--overwrite`
  message only appears on the *next* claim, after the GUI has run something.

It does not admit a live or unverifiable run. `live_slurm_job_ids` must be empty, and it
treats `unverified`/`unresolved` as non-empty. The owner check
(`_assert_output_claimable_locked`) runs first. Mutant M10 below confirms the scheduler
condition is pinned.

**Fix.** A user decision, below (U1). Either:
- (a) keep it, and reword §2.2's non-goal and the PA11 row: "an `active` verdict under a
  dead retirable fence is claimable **whatever the tree beneath it**, including an
  unfinished run"; or
- (b) when the retire evidence holds, judge the tree as the gate would with the fence closed.
  That is, evaluate the `failed`/`incomplete` arms on `state.images` and `diagnostics`, and
  return `None` only where those arms would. #282's test then needs a confirmed or
  `complete` tree instead of `build_incomplete_run`.

### I2. Three mutants of guarded behaviour survive

Harness: `gate-results/rev-m286/mutate.py`, job 32676682. Each mutant is applied to the
merge worktree and run against the waiter or claim-gate test set. "Killed" means a test that
passed in the unmutated baseline run now fails. The baseline's only red was the inherited
`test_stage4_measure_failure_supersedes_an_older_migrated_record[local]`. After each mutant,
the file is restored from its bytes and its hash re-checked; `git status` is clean at the
end.

| Mutant | Result | Killed by |
|---|---|---|
| M1: U16 line only when no `published_proof` (the order git auto-placed) | **killed** | `test_the_u16_line_is_not_shadowed_by_the_published_proof_variant`, `test_measure_pass_completion.py::test_a_same_pipeline_stage4_stall_exits_5` |
| M2: no ledger drain (return on decision) | **killed** | `test_the_ledger_drain_keeps_the_composed_rule_3_outcome[1-3]` and `[None-5]`, plus 3 #282 U15 tests |
| M3: rule 3 without the D14 verdict (`published` alone) | **killed** | `test_the_ledger_drain_keeps_the_composed_rule_3_outcome[None-5]`, plus 14 PA4 tests |
| M4: `_published` ignores `terminal_status` | **killed** | `test_finished_run_outcome_is_5_for_a_finalizer_fence_with_terminal_status`, `test_the_u16_line_is_not_shadowed…`, 3 `test_measure_pass_completion.py` cases |
| M5: U16 line ignores `cancelled` (`not cancelled` → `True`, `_cli_wait.py:611`) | **survived** | — |
| M7: claim skips `unledgered_active_fence(...) is None` (`_runs_registry.py:1765`) | **survived** | — |
| M8: claim for every mode (`mode in {...}` → `True`, `:1753`) | **survived** | — |
| M9: claim for any fence kind (`_retirable_active_fence(...) is not None` → `True`) | killed, incidentally | `test_a_run_in_flight_refuses_the_claim`, whose fence has no `mode` |
| M10: claim ignores the scheduler | **killed** | `test_a_restored_lifecycle_…[True]`, `[None]` |

So the rebase-gate tests **do** guard the composition the resolver changed (M1–M4). The
three survivors are guards that no test can fail on:
- **M5, the cancel precedence.** The resolver's account says the reorder "keeps #282's
  cancel-before-terminal precedence". Nothing pins it. The state is real:
  `_cli_slurm_lifecycle.py:944-951` calls `cancel_generation` and then
  `mark_generation_failed(..., terminal_error)`, leaving a closed fence with no `closed_by`
  that carries a `terminal_error`. Without the gate, that run's line would read "this
  submission ended unfinished: Next chunk submission failed…" instead of the cancel line.
- **M7, a submitter between its fence and its first `intent` row** (P2 review I4). The GUI
  would claim the output and its launched CLI would retire the fence under that submitter.
  Locally the CLI never refuses this state, so the GUI condition is the only guard.
- **M8, the mode gate.** A `tune` claim over a restored fence would pass.

**Fix.** Add three tests:
- (M5) `cancel_generation`, then `mark_generation_failed(out, gen, "boom")`, then
  `wait_for_run`. Assert the "cancelled before it published" line, and no "ended
  unfinished".
- (M7) `initialize_slurm_lifecycle(mode="ordinary")` with **no** ledger row. Assert
  `_foreign_run_conflict(out, mode="local")` refuses.
- (M8) the #282 tree with the scheduler answering `False`. Assert `mode="tune"` refuses.

### I3. The resolver's verification did not cover the importers of the auto-merged files

`merge-main-282.md` ran "every test file importing a resolved module" (167 files) and
treated the 18 auto-merged paths as checked by reading. C1 sits in one of those 18 and has a
direct test. I listed test files that import a non-`sdk_` module both sides changed, and
removed the files the resolver ran. That leaves **42 files**
(`gate-results/rev-m286/missed2.txt`). Job 32677477 runs them; see **Addendum** for the
result.

**Fix.** Before PR A merges, run the importers of all 45 both-changed paths. Or simply run
the full sharded regression, which the project's own table puts at the end of an
implementation anyway.

---

## Minor

### m1. The U16 arm of `_unpublished_line` does not compare the fence's generation

`_cli_wait.py:609-620` reads `load_slurm_lifecycle(output_dir)` and acts on any
`terminal_status`/`terminal_error`. Its counterpart in `_published` (`:272-277`) requires
`lifecycle.get("generation") == generation`.

This was inherited from `main`, but the merge moved the arm ahead of the published-proof
arm, so it now outranks more lines. The report is printed only after the U15 drain, and the
live-run guard admits a new invocation as soon as the old fence is closed. A run started
while the trailing controller drains can therefore put another generation's
`terminal_error` on this submission's exit-5 line.

**Fix.** Pass `generation` into `_unpublished_line` and require the same match `_published`
uses.

### m2. `_report_outcome` mixes the frozen snapshot with fresh reads

The outcome and `snapshot` are frozen at the deciding poll (`:857`, `:905`). The exit-5
line's other inputs are read at drain end: `_proof_published_by`,
`measurement_deliverable_exists` (inside `_stale_all_failed`), `_measure_refused` and the
lifecycle. In practice the tree does not change during a drain. Still, the docstring's
"from the poll's own pass, never a fresh resolve" (`:686-689`) holds only for
`excluded_stores`.

**Fix.** Freeze `_proof_published_by(...)` and the stale check into `ended` alongside the
snapshot. At least, say in the docstring which inputs are fresh.

### m3. The GUI imports a private `_cli` helper

`_runs_registry.py:1755-1759` imports `_retirable_active_fence`. `_gui/CLAUDE.md` lists it,
so the reader rule is honoured, but it is an underscore name used across packages.

**Fix.** Rename it to `retirable_active_fence`, or expose a single public
`fence_is_retirable(output_dir) -> bool` that carries all three conditions. The CLI's
`retire_dead_lifecycle_fence` and the GUI then share one predicate, and I1's option (b)
gets one place to live.

### m4. Mutant contamination in my own run, recorded so no one quotes it

Job 32676648 ran `test_measure_pass_completion.py` on `rev-m286` while job 32676682 had
mutant M1 applied in the same worktree. It reported
`test_a_same_pipeline_stage4_stall_exits_5` failing. That result is void: the
mutation-free runs pass it (32676647, and 32677066 after the mutants finished).

### m5. Wording drift in the docs union

The `tracked_state.md` `_foreign_run_conflict` row now says an `active` run is claimable
"only when the CLI's own evidence says its fence is dead". That is accurate, but it omits
I1's consequence: whatever the tree underneath reads is not consulted. Fix it with I1's
decision.

---

## The composed waiter, traced end to end

Real trees, the real `_published`, `_cancelled`, `_run_snapshot` and ledger. Only
`scheduler_job_is_active` is replaced, and the inactive-job memo is cleared per run. Run as
job 32677463 with a throwaway test file (not committed; the job copies it in and removes
it).

| Run | Exit | Lines (after the first poll line) |
|---|---|---|
| S1 local run, 1 failed image, no fence | **3** | `1 image(s) failed terminally.` / `COMPLETE_WITH_FAILURES (exit 3)` |
| S2 SLURM, 1 failed image, fence closed by finalizer, trailing controller `1000` live then ended | **3** | `the run ended (COMPLETE_WITH_FAILURES); waiting for this submission's ledgered jobs to end: active: 1000` / `1 image(s) failed terminally.` / `COMPLETE_WITH_FAILURES (exit 3)` |
| S3 U16 measure pass: proof stamped G, then `mark_generation_failed(..., closed_by=finalizer)`, trailing controller | **5** | `the run ended (ENDED_UNPUBLISHED); waiting …: active: 1000` / `this submission ended unfinished: 1 image(s) of this measure pass were neither republished nor journalled. The finalizer log under …/.phenotypic/logs/slurm names each image.` / `ENDED_UNPUBLISHED (exit 5)` |
| S4a cancelled, one image never attempted | **5** | `1 accepted image(s) have neither a success nor a terminal failure record, so the run did not finish. Re-run the same command to process them.` |
| S4b cancelled, every image resolved | **5** | `this submission was cancelled before it published. Re-run the same command to finish the run.` |
| S5 `--restart`, every image failed beside the old master, finalizer closed, trailing controller | **5** | `the run ended (ENDED_UNPUBLISHED); waiting …: active: 1000` / `output has 2 failed image(s) and a master from an earlier run, so it cannot be read as finished; re-run with --retry-failures until an image verifies, or start over with --overwrite.` |

What this shows:
- D14 rule 3 (S2: the verdict confirms; S5: it refuses) holds **through** the U15 drain.
- U16 outranks the published-proof arm (S3).
- The I-1 line survives the drain (S5).
- A cancel keeps its own line (S4b).

Read alongside `_cli_wait.py`:
- `finished_run_outcome` (`:768-795`) is `_ended_outcome` over one snapshot, so the GUI
  observer and the waiter decide alike.
- With #282's `_published` override, a GUI-observed U16 measure pass would read `failed`, as
  the waiter's `5` does.

## The resolutions, file by file

Checked against both parents with a line-loss script. It lists each side's added lines that
are absent from the merge; every absence was then read.

- **`_cli_wait.py`:** a union, correct. The only #282 line absent is its old `_unpublished_line`
  condition, now `not cancelled and …`. The extra seam `_ledgered_jobs` is listed in the
  module docstring.
- **`_slurm.py`, `test_slurm.py`:** PR A, per the lead. PR A's exit-0/3 test exists
  (`test_slurm.py:1102-1125`).
- **`_callbacks.py` `reference_metadata_requirement`:** PR A's order, per the lead, and it
  keeps #282's `resolve_metadata_snapshot_path`, so a `metadata.tsv` snapshot meets the
  requirement. `BOTH_METADATA_SNAPSHOTS_MESSAGE` names both files, which #282's
  `test_ambiguous_metadata_snapshot_reports_both_paths` asserts. Passed in 32676647.
- **`_directory_browser.py`:** a correct union. `_matches_file_extensions` judges typed
  suffixes first, then `predicate`.
- **`_classifier.py`, the tune files, `_expected_vs_detected.py`, `_measurement_source.py`:**
  equivalent, as the report says:
  - `TUNING_SPEC_TYPED_SUFFIXES` equals `TUNING − PIPELINE` once `LEGACY_JSON_SUFFIX` is
    `.json`;
  - `INPUT_TABLE_SUFFIXES` covers `.csv`/`.tsv`;
  - `declared_measurement_table_path` follows the same record-less rule.
- **`_metadata_context.py`:** PR A's version keeps #282's `delimiter_for(path)` and adds the
  too-many-fields refusal.
- **`_curation_labels.py`, `_output_root.py`:** the fixes the report describes are in place.
  `_output_root.py` no longer has the duplicate `mirror_tsv`.
- **`_cli_completion.py`, `_cli_interactive.py`, `_cli_output_manager.py`,
  `_cli_preflight.py`, `sdk_/*`:** none of #282's lines in these files touch the mirror or
  the CSV.
- **Docs** (`_cli/CLAUDE.md`, `_gui/CLAUDE.md`, `tracked_state.md`, `FEATURES.md`): unioned
  as described. The `\(c)` escapes come from `main`.
- **Not resolved:** `_recipe_state.py` (C1).

## Static checks

- **mypy** (`--no-incremental`) over the 26 `src/**.py` both sides changed, plus
  `_slurm_observer.py`: 6 errors in 1 file on **both** trees, all in `_cli_preflight.py:1010-1020`.
  There are no new errors (job 32676683).
- **ruff** over the same files and the conflicted tests: one error, C1's `F811`.
- **Collection** (`--collect-only` over `tests/unit tests/gui tests/integration tests/smoke`):
  18557 tests collected, no errors.

## Tests on the merge

- **Focused run, job 32676647:** every conflicted unit test file, plus the
  waiter/observer/claim-gate/reference/tune/viewer consumers (20 files): **1 failed, 643
  passed, 5 skipped**. The one failure is the inherited `[local]` red below.
- **The attributed reds, run by node id on both trees:**

  | Test | `dab321874` (32676648) | `91c7f70e3` (32677066) |
  |---|---|---|
  | `test_cli_figures_run_date.py::test_a_staged_step_builds_its_manager_from_the_recorded_call[1]`, `[3]` | FAILED, `no attribute 'ImagePipeline'` | FAILED, same |
  | `test_measure_pass_completion.py::test_stage4_measure_failure_supersedes_an_older_migrated_record[local]` | FAILED in the file and alone, `('pending', …) == ('failed', 'ValueError')` | FAILED, same |

  These three are inherited from `main`. I did not re-run the other two attributed tests:
  the `test_streamed_submitter_timeout_stops_pipe_inheriting_descendant` load flake, and the
  `known-issues.md` timing test.
- **Added by this review:**
  `test_recipe_state_retires_old_typed.py::test_a_failed_retirement_still_reports_the_publish`.
  It is red on the merge and comes from the merge (C1).

## Decisions only the user can make

- **U1 (I1).** Should the GUI claim an output whose restored or orphaned fence is dead
  (retirable, ledgered, scheduler-confirmed ended) **whatever the run underneath reads**,
  incomplete and unconfirmed-failed included?
  - Yes is #282's behaviour, and it matches the CLI, which re-runs over any tree once the
    fence is dead. It requires rewording PR A's §2.2 non-goal.
  - No means the claim path also applies PR A's `failed`/`incomplete` arms, and #282's
    pinning test changes tree.
- **U2.** Should C1's fix also land on `main`? #282's three lines are on `main` today. There,
  the old-sibling cleanup inside the `try` makes a failed unlink report a failed publish,
  without PR A's test to catch it. It is fixed by PR A once PR A merges, so this only matters
  if PR A is delayed.

## Addendum: the 42 importers the resolver did not run (I3)

Job 32677477 ran the 42 files (`missed2.txt`) on the merge: **5 failed, 503 passed, 3
skipped, 8 xfailed**.

| Test | Attribution |
|---|---|
| `tests/unit/gui/analysis/test_recipe_state_retires_old_typed.py::test_a_failed_retirement_still_reports_the_publish` | **From the merge** (C1) |
| `tests/integration/cli/test_lifecycle_publication_races.py::test_stage1_root_replace_holds_generation_lock_until_commit`, `test_stage2_token_replace_holds_generation_lock_until_commit`, `test_stage3_token_delete_holds_generation_lock_until_commit`, `test_stage2_shard_reraises_inactive_without_failure_outcome` | **Inherited from `main`.** Run alone, they fail identically on both trees (job 32677980: 4 failed, 3 passed each). The cause is the same as the two `test_cli_figures_run_date.py` reds: `_cli_staged_slurm_worker` has no `ImagePipeline` attribute for the test to patch (`test_lifecycle_publication_races.py:122`). These four are **not** in `merge-main-282.md`'s list or in `known-issues.md`, so the inherited set from this cause is 6, not 2 |

So the merge's one new red, measured across the focused set, the 42 missed importers and
the analysis directory, is C1. No other file was found to have both sides' changes half-merged.
