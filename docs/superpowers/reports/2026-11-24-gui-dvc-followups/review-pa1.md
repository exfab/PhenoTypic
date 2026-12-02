# Deep review: PA1 (verdict, waiter, status, claim gate, `submit_slurm`, observer, badge) and Lane V (PA2)

**Reviewed:** `49a8a82a6..899b00c89` on `feat/gui-dvc-followups`. **Reviewer:** implementation-test-reviewer (Opus).
**Date:** 2026-12-02.

**Inputs read:**
- the plan: `README.md`, `pa1-verdict-and-exit-codes.md`, `pa2-viewer-tables.md`;
- the spec: §3.1, §3.2, PA1, PA2, PA4, PA11, §9, §10;
- the four mutation reports, `c1` to `c4`;
- root, `_cli/` and `_gui/` `CLAUDE.md`, and `tracked_state.md`;
- every changed source and test file in the range.

## What was run

All of it ran in a detached worktree at `899b00c89`, under
`/bigdata/exfab/anguy344/gate-worktrees/review-pa1`. That worktree has since been removed.

- **Slurm job `32633372`** (`batch`, 16 CPU). Log:
  `/bigdata/exfab/anguy344/gate-results/guiplan/pa1/rev-32633372.log`.
- **Baseline: 1 failed, 1350 passed, 9 skipped, 2 xfailed, in 214.64 s.** The files:
  - `tests/unit/sdk_/test_run_finished_with_failures.py`, `test_run_state.py` and
    `test_run_state_layering.py`;
  - `tests/unit/cli/test_cli_wait.py`;
  - `tests/unit/gui/shell/test_runs_registry.py`, `tests/unit/gui/test_runs_registry_layout.py` and
    `tests/unit/gui/test_snapshot_status.py`;
  - `tests/unit/gui/run_console/` and `tests/unit/gui/results_viewer/`;
  - `tests/integration/gui/test_run_console_callbacks.py`;
  - the three startup-import guards: `tests/unit/ci/test_startup_imports.py`,
    `test_deferred_imports.py` and `tests/unit/gui/shell/test_hub_startup_imports.py`.
- **The one failure is known and pre-existing:**
  `test_immediate_local_exit_terminalizes_allocated_generation`, the 10 s real-subprocess
  deadline listed in `known-issues.md`. The layering test and the three startup-import guards
  passed.
- **Three probes** (`review-probes/probes.py`) and **five reviewer mutants**
  (`review-probes/mutants.py`). The mutants were applied one at a time, restored from saved
  bytes and hash-checked; `git status` was empty at the end. Both scripts are under
  `/bigdata/exfab/anguy344/gate-results/guiplan/pa1/review-probes/`.

| Mutant | Must fail | Result |
|---|---|---|
| MA: `_proof_published_by`'s `execution_epoch != generation` filter deleted (`_cli_wait.py:333`) | anything in `test_cli_wait.py` | **SURVIVED** (130 passed) |
| MB: observer's `COMPLETE` arm disabled (`_slurm_observer.py:1385`), so `COMPLETE` maps to `failed` | anything in `test_slurm_observer.py` | **SURVIVED** (40 passed) |
| MC: the verdict's `measurements_parquet_path(...).exists()` disjunct deleted | anything in `test_run_finished_with_failures.py` | **SURVIVED**, as C1 note e predicted |
| MD: the claim gate's stale-master branch disabled | `test_runs_registry.py` | killed (`test_an_all_failed_restart_beside_an_old_master_names_the_real_remedy`) |
| ME: `_unpublished_line`'s published-proof arm made to yield to `cancelled` (`:514` vs `:536`) | anything in `test_cli_wait.py` | **SURVIVED** |

| Probe | Output |
|---|---|
| P1: `run_finished_with_failures(RunState(completion="failed", images={}), d)` | `0` |
| P2: `status_label("complete_with_failures", None)` | `'complete · None failed'` |
| P3: `submit_slurm` with the submitter exiting `1`, beside **another generation's active fence** with a `submitted` ledger row (job 7777) | **returns** `SlurmSubmitResult(job_id=7777, generation=<the other run's>, reconciled=True)`, 0 cancels |

## Summary

**0 Critical, 3 Important, 9 Minor.**

- **The verdict is correct as specified.** I found no tree in which a killed, stale or
  concurrent run reads as finished, beyond the local-CLI window D17 already accepts. I found
  none in which a genuine run reads as unfinished, beyond the cases the spec chose:
  - D14, an excluded store;
  - R3-I2, stale deliverables;
  - a pre-P4 aggregate proof, which `_valid_aggregate_proof` refuses.
- **The waiter, the claim gate, the status plumbing and the badge** match the spec and are
  well tested.
- **Lane V** is a correct one-call change.
- **The Important findings:**
  - an exit-1 route around the N2 no-stale-binding guarantee. It is pre-existing, but probe P3
    confirms it is reachable from the GUI;
  - two branches whose deletion no test notices (MA, MB);
  - a latent `None` count in the observer's `complete_with_failures` arm, which PB5 makes
    reachable.

## Critical

None.

## Important

### I-1. Exit 1 still binds the GUI record to another run's generation, so N2 holds only for exits 2 and 4

**Evidence:**
- `submit_slurm` classifies every code other than 0, 2, 3 and 4 as ambiguous
  (`run_console/_slurm.py:909`).
- It then reconciles with `cancel_inactive=True` (`:922-924`).
- With an **active** fence, `_reconcile_submission` reads that generation's ledger. With no
  unresolved token, it returns `read_submitted_job_set(output_dir)`. That reader prefers the
  fence on disk (`_generation_for`, `_slurm.py:271`).
- A non-`None` job set is then returned as a result, not raised (`:932-964`).
- The CLI's live-run refusal exits **1**, not 2: `sys.exit(RunExitCode.ERROR)`,
  `phenotypicCLI.py:1149`, in `_refuse_live_slurm_run`.

**Failure scenario:**
1. An output's run is `complete`, and a CLI `--mode measure` resubmission is live over it.
2. The claim gate lets the GUI launch, because `complete` outranks `active`
   (`sdk_/_run_state.py:2073-2081`), and `_foreign_run_conflict` returns `None` for
   `complete`.
3. The GUI's SLURM Run starts; the CLI refuses it with exit 1.
4. `submit_slurm` returns the measure run's job set (probe P3: `generation_is_other=True`).
5. `_complete_submitted` binds the GUI record to that generation and marks it `queued`.
6. The observer then reports the *other* run's completion as this launch's.

The inactive-fence twin has the same harm class that PA1 removed for exit 2. An exit-1 refusal
after an earlier, finished SLURM generation calls `cancel_generation` on it (`:704-710`).
Examples are "Cannot continue - Pipeline contents changed" and the unledgered-fence refusal.

**Status:** pre-existing. Spec PA1 says "any other code: unchanged", so this is not a
regression, and C3's tests are right for what they claim. But spec §9 call 3 ("exit 2 and exit
4 never cancel or bind an old generation") is narrower than "the GUI never binds a stale
generation", and the most common refusal exits 1.

**Suggested fix:** snapshot the fence generation before launching the submitter. After an
ambiguous exit, refuse to bind, or cancel, a reconciliation whose generation equals that
pre-launch snapshot: a generation that existed before this launch is not this launch's. This
keeps the timeout arm's recovery for this launch's own fence. Pin it with P3's tree as a test,
for both the active-fence and the inactive-fence case. This is a scope call; see "Only the user
can decide".

### I-2. The exit-5 variant's generation filter and its precedence are untested

**Evidence:**
- MA (deleting `_cli_wait.py:333`) survived the whole of `test_cli_wait.py`.
- ME (letting `cancelled` win over `published_proof`) survived too.
- Every waiter test that reaches the variant binds `generation is None`, through
  `no_live_jobs_published`, which asserts no fence is on disk. Under that binding, "any marker
  counts" is the spec'd behaviour, so the filter is never exercised.
- No test drives the realistic N3 shape under a bound generation: a SLURM finalizer under
  generation G that excludes an unprojectable store, publishes an aggregate marker with
  `execution_epoch == G`, and leaves the verdict `None`.

**Failure scenario (would go unnoticed):**
1. A SLURM `--retry-failures` resubmission under G2 verifies a previously failed image.
2. Its finalizer is then OOM-killed. G2 published nothing; G1's marker is still on disk.
3. The correct line is "this submission published nothing … see the finalizer log under
   `<logs>`".
4. With the filter regressed, the waiter prints "this submission published, but its published
   outputs no longer cover the run … Re-run the same command". That sends the user away from
   the log that says why the finalizer died, and no test fails.

**Suggested fix:** add two waiter tests built from real writers, with `_published` and
`_cancelled` left unstubbed:
1. **G1's marker, G2 bound and unpublished.** A G2 fence with no live job, beside a marker
   stamped G1 (use `aggregate_measurements(..., execution_epoch="g1")`, as
   `test_cli_wait.py:471` already does), with the verified set grown. Assert the
   "published nothing" line, and that "no longer cover" is absent.
2. **The N3 shape under a bound generation.** `build_run_with_failures(unprojectable_stems=("c",))`
   with the aggregate re-published under G, and G's fence closed by the finalizer. Assert exit
   `5` and "leave out plate/c".

Pin the cancelled/published precedence in either test, whichever the spec intends; the code
currently prefers the published line.

### I-3. The observer's `complete_with_failures` arm can record N = `None`, and its `COMPLETE` arm is untested

**Evidence:**
- `_finished_without_marker_observation` (`_slurm_observer.py:1375-1383`) maps any
  `COMPLETE_WITH_FAILURES` to `complete_with_failures` with
  `failed_images=outcome.failed_images`.
- `decide_wait_outcome` returns `COMPLETE_WITH_FAILURES` on three rules:
  - rule 2: completion `complete`, published, and generation failures (a SLURM
    `--mode measure` resubmission);
  - rule 3: the verdict confirms;
  - rule 4: a process run.
- Only rule 3 carries a count. On rules 2 and 4, `snapshot.finished_with_failures` is `None`.
  The verdict returns `None` for `complete` and for a process run.
- Two outputs then read `None` literally (probe P2 shows the second):
  - the record's detail, "SLURM run finished; None images failed";
  - Recent Runs and the banner, through `status_label`: "complete · None failed".
- `test_recent_runs_renders_every_status` asserts `"None" not in cell.children`, but it always
  passes `failed_images=1` for this status, so it cannot see this.

**Reachability:**
- **Latent today:**
  - the GUI has no measure or process mode;
  - rule 2 needs the observer at the "inactive, no marker" branch with completion `complete`,
    that is, a run proof whose marker is not this generation's.
- **Live after PB5:** PB5 adds measure mode, and measure resubmissions are exactly that shape.
- **MB:** the `COMPLETE` arm (`:1385`) is reached on rule 2 without generation failures. It is
  the arm that would turn such a run `complete`, and its deletion survived every observer test.

**Suggested fix:**
1. Map `COMPLETE_WITH_FAILURES` to `complete_with_failures` only when
   `outcome.failed_images is not None`, and otherwise to `failed` with a detail. Or carry the
   generation-failure count for rule 2 on `FinishedRunOutcome`, which is the number PB5 and D13
   will want anyway.
2. Make `status_label` total: "complete · some failed" when N is `None`.
3. Add an observer test for the `COMPLETE` arm.
4. Add a render test with `failed_images=None`.

## Minor

1. **Add the `failed == 0` guard to the verdict (recommended: yes).**
   - `run_finished_with_failures` returns `0` for `RunState(completion="failed", images={})`
     (probe P1; `_run_state.py:1633-1648`).
   - No real tree reaches it: `resolve_run_state` reaches `failed` only when an image's
     verdict is `failed`, at `:2082`.
   - But the function is exported and documented to return "N, or `None`". `0` is falsy and
     breaks an `if n:` caller.
   - It already forced `_pin_completion` in `test_snapshot_status.py` to monkeypatch the
     verdict, so that a pinned `failed` row did not read as confirmed.
   - The fix is `if failed == 0: return None` right after the count, with one test.
2. **The verdict runs inside the registry's global lock.**
   - `observe_local_exit` and `observe_finished_without_submission` call
     `_confirmed_failed_images` (`_runs_registry.py:880-888`), which runs `resolve_run_state`
     while holding `self._lock` (`:740`, `:829`).
   - A shallow pass with a cold verification cache escalates to a deep pass, which blocks
     every registry call, including the observer and UI callbacks, for its duration.
   - `allocate` already resolves under the same lock, through `_foreign_run_conflict`, so this
     follows precedent. Moving the resolve before `with self._lock` would be safer: the record
     is re-checked under the lock anyway. Low priority.
3. **N, like the existing statuses, goes stale across a CLI continuation of a GUI-owned run.**
   A terminal owner record is never re-observed, so the GUI keeps showing "complete · 1 failed"
   after a later CLI `--retry-failures` fixes the image. It keeps showing `failed` or
   `complete` the same way today. This is inherited, not new; document it in the PA7 tutorial
   text, beside D17.
4. **MC survived, and the claim gate repeats the same disjunction.** No tree holds the mirror
   Parquet without the master (C1 note e, C2 note a). The disjunction is restated in two places,
   the verdict and `_foreign_run_conflict`. A one-line shared helper would keep the two
   existence checks from drifting, which is the same reason spec §9 call 24 shares the digest
   helpers.
5. **One observer test hand-edits the fence.** `test_a_cancelled_fence_with_failures_stays_failed`
   (`test_slurm_observer.py:1541`) sets `lifecycle["active"] = False`, although its section
   header says "every fence is closed by the real closer". The resulting shape (`closed_by`
   unset) equals a cancel, so the test is valid. Use `cancel_generation` with a fake
   `run_command`, as `test_run_finished_with_failures.py::close_fence` does, or correct the
   header.
6. **Lane V left one v1 path in a docstring.** `_measurement_source.py:9` still names
   `attributes.phenotypic.tables.measurements.measurement_columns`, the v1 descriptor location.
   Spec PA2 asks the module's docstrings to stop naming the v1 path. Reword it to "the latest
   measuring run's descriptor (`tables.runs.<n>-<sha12>.measurements`), or a v1 store's flat
   one".
7. **The readers rule is honoured in code, and the docs lag.**
   - `_slurm_observer.py` imports `finished_run_outcome` from `_cli`: the spec-sanctioned
     exception (PA4).
   - `sdk_` gained no `_cli` import; `test_run_state_layering.py` passed.
   - `_gui/CLAUDE.md`'s "19 symbols across 8 modules" table still lacks the new import. This is
     known and assigned to PA6 T1.
   - Separately, "the observer adds no `resolve_run_state` call" holds only syntactically.
     `finished_run_outcome` resolves once (shallow) through `_run_snapshot`, on each terminal
     transition. The AST guard `test_the_observer_asks_resolve_run_state_once_and_shallowly`
     counts only direct calls. The cost is fine (once per run end); the `tracked_state.md` row
     should say "one shallow resolve, inside `_cli_wait`".
8. **The claim gate's process-tree test never reaches step 5.**
   `test_a_process_tree_with_failures_refuses` uses the default tree (`a` verified, `b`
   failed). With no aggregate proof, the verdict's step 3 refuses that tree whether or not step
   5 exists. The verdict's own test covers the all-failed process tree (C1 row 11), and the gate
   delegates to the verdict, so this is redundancy, not a hole. Adding `failed_stems=("a", "b")`
   would make the gate test stand alone.
9. **The report filename differs between documents.** The PA1 gate in the plan names
   `pa1-review.md`; the brief names `review-pa1.md`, which this file follows. PA6's index
   should point at this name.

## Answers to the review focus

1. **The verdict's contract.**
   - **The comparisons:**
     - the digest comparisons are exactly rule 1's clause 2, through the shared helpers;
     - the finalization comparison uses `state.finalization_digests`, both spellings;
     - the source set is the verified set against the aggregate proof's own
       `source_set_digest` and count.
   - **The D16 no-proof arm:**
     - it tests the marker by path;
     - it refuses an other-generation master or mirror;
     - it reads no fence, matching R3-I1.
   - **Killed runs:**
     - a run killed mid-image leaves an unresolved image, so `None`;
     - a run killed mid-finalize leaves the old marker over new master bytes, which
       `_valid_aggregate_proof` refuses;
     - a live fence makes it `active`, so `None`.
   - **Stale or changed runs:** a change in inventory, pipeline, metadata or verified set gives
     `None`.
   - **Concurrent runs:** only the local-CLI window D17 accepts.
   - **The empty-images `0`:** yes, add the guard (Minor 1).
2. **Waiter rule 3, D14 and D15.** The rule is `published and finished_with_failures is not
   None`, and it is pure; C1 row 13 kills its deletion.
   - `excluded_store_names` is the identical predicate factored out of `_advisories`, whose
     wording is unchanged. C1 row 12 and the two `test_run_state.py` pins hold it.
   - The D15 line, its `--restart` remedy and its control test are all present.
   - `--accept-failures` maps only a final `3` (`test_accept_failures_stays_strict`).
   - Gaps: I-2.
3. **The claim gate (PA11).**
   - **Every state in PA11's table stays refused:**
     - an invalid owner (`:1515-1518`);
     - a non-terminal owner with no proof of death (`:1519-1525`);
     - `active`;
     - an unconfirmed `failed` run, through `run_finished_with_failures`;
     - `incomplete`.
   - The stale-master message is correct, and MD shows it is load-bearing.
   - **`failed_images` cannot go stale on any status path.** I checked every writer:
     - `update_status` (`:531`) and `compare_and_set` reset it;
     - `observe_local_exit` and `observe_finished_without_submission` set it;
     - `rehydrate_from_sandbox` (both branches) and `_release_dead_owner_locked` set it.

     Nothing outside the registry assigns a status directly. The cross-invocation case is
     Minor 3.
4. **`submit_slurm`.**
   - Exit 4: correct; the durable case binds this generation (Minor 4 test).
   - Exits 0 and 3: no read, no bind, no cancel.
   - Exit 2: no reconcile.
   - Timeout: still cancels an inactive fence (pinned).
   - `cancel_inactive=False` returns before the ledger; C3 mutant (c) kills its deletion.
   - The 0/3 callback arm and the cancel race (`cancelling` → `cancelled`) are correct and
     tested at both unit and integration level.
   - Gap: I-1, exit 1.
5. **The observer's `FinishedRunOutcome`.** It is sound: the code and N come from one snapshot,
   and the `failed_images` carry through `_apply` is pinned (C4 M2, M3). Defects: I-3. The
   badge's fall-through to the currency check is correct and pinned in both directions (C4 M1,
   M5), and a curated mirror does not move it.
6. **Layering and startup.**
   - `sdk_` → `_cli`: none.
   - Startup guards: green.
   - The observer's module-level `_cli_wait` import pulls in `click`, which is not in
     `HEAVY_STARTUP_MODULES`; the hub guard passed.
7. **Test quality.** The suite is unusually honest: real publishers throughout, one declared
   hand-edit, deletion mutants, restore-from-bytes. Specific notes:
   - **C1 row 3** is killed by an `AttributeError`, not an assertion. Note a explains why that
     is the conjunct's only job; acceptable.
   - **C1 row 8** cannot fail `[valid]`, by construction. The plan's table was wrong, and the
     report says so; the two invalid-marker cases carry the conjunct alone.
   - **C1 7a/7b** honestly record that the verdict cannot isolate the digest from the count;
     rule 1's own test does.
   - **`test_a_killed_retry_that_verified_nothing_stays_confirmed`** is documentation only, and
     is labelled so.
   - **Untested conjuncts that matter:** the `_proof_published_by` filter (MA), the variant's
     precedence over `cancelled` (ME), and the observer's `COMPLETE` arm (MB). See I-2 and I-3.
   - **Redundant:** none that costs anything. C2 M3 to M6 and C3 (e) to (j) each pin a distinct
     line.

## Lane V (PA2)

`_store_and_identity` now stats `declared_measurement_table_path(store)`
(`_measurement_source.py:107-113`). That is the resolver the two readers' layout sits on, so the
identity and the read cannot diverge. `None` is treated as "no table".

- The new tests cover the highest-order run, a newer grid-only run, a v1 store, a zero-row
  table and the v2 route refusal. All passed in the baseline.
- The `tables` allow-list is unchanged, so a v2 payload stays off the wire.
- The only finding is Minor 6.

## Only the user can decide

1. **I-1: should exit 1 stop binding and cancelling old generations?** Spec PA1 deliberately
   left "any other code" unchanged. The pre-launch fence snapshot fixes it without touching the
   timeout recovery, but it is a scope expansion of PR A.
2. **I-3: what should a SLURM run that ends `3` with no run-level N show?** These are rule 2
   (a measure resubmission) and rule 4 (process). The two options are the generation-failure
   count on `FinishedRunOutcome`, or `failed` with a detail. It overlaps PB5/D13, which define
   N "the way the CLI counts it" for measure.
3. **The live SLURM lane** (`test_run_console_slurm_live.py`, `PHENOTYPIC_RUN_LIVE_SLURM=1`) is
   the only end-to-end proof that a real exit 4 lands `queued`. Spec PA1 requires it once,
   after the rebase and before PR A opens. It has not been run in this range.
