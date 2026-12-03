# Deep review: PR B, PB1–PB3 (`54bf3e642..2912a061f`)

**Reviewer:** implementation-test-reviewer, 2026-12-03.
**Scope:** `git diff 54bf3e642..2912a061f`: lanes L1–L4 (`9ac8ca0eb`..`392c4c983`) and J
(`becbf8107`, `b121dbb0c`), read against the plan (README revision 5, the interfaces table and
the Execution amendments, `pb1`–`pb3`), spec PB1–PB5, D6, D13 and §12 "PR B plan review" (with
the blocker-2 scope note), #282 U1–U19, the four lane mutation reports, and the module guides.

**Verdict.** No critical defect. The embed-stage refactor leaves the CLI's behaviour unchanged.
The launch plan matches the CLI's decision for every combination the console can produce.
**Blocker 2 does not regress real staged runs:** a probe built with the real staged finalizer reads
`complete`, and `complete_with_failures` with N, at this head, as it did at PR A's tip (see
"Blocker 2 on real trees"). There are 3 Important findings and 7 Minor ones.

## What I ran (all Slurm, `short`, detached worktree `gate-worktrees/rev-prb` at `2912a061f`, full dev env)

| Job | What | Result |
|---|---|---|
| `32685185_2` | `test_cli_embed_stage`, `test_preflight_embed_stage`, `test_cli_preflight_ordering`, `test_cli_reference`, `test_launch_plan`, `test_run_state`, `test_run_state_layering`, `test_startup_imports`, `test_deferred_imports`, `test_hub_startup_imports` | 528 passed |
| `32685185_3` | `test_state`, `test_form`, `test_gui_measure_argv` (`-n 2`) | 66 passed |
| `32685185_4` | `test_cli_wait`, `test_measure_pass_completion`, `test_slurm_observer`, `test_runs_registry`, `test_runs_registry_layout` | 382 passed, 1 failed: `test_stage4_measure_failure_supersedes_an_older_migrated_record[local]`, which fails the same way in isolation (`32685239`). It is the inherited-from-main entry in `known-issues.md` |
| `32685185_5` | `test_run_console_callbacks`, `test_reference_requirement`, `test_request_safety` | 106 passed, 1 failed: `test_immediate_local_exit_terminalizes_allocated_generation`, which passes in isolation (`32685239`). It is the known timing test |
| `32685209_{0,1}` | throwaway staged-run probe, at head and at `54bf3e642` | 2 passed at each SHA (below) |
| `32685213` | throwaway local-measure exit-3 probe | 1 passed (Important 2) |
| `32685198` | `mypy src/phenotypic`, at head and at base | 493 errors at each SHA. None in any file PR B touched |
| `32685185_0` | Stage-4 variant of the probe | **2 skipped**: `stage4_cpu` needs torch, and the documented dev env has no `torch`/`foundation` extra. The torch-free GpuDetector variant replaced it |

The probe file was never committed; it lived only in my worktree:
`gate-worktrees/rev-prb/tests/unit/cli/test_zz_rev_probe_staged_observer.py`. The logs are in
`/bigdata/exfab/anguy344/gate-results/rev-prb/`.

## Blocker 2 on real trees (focus 4)

**The probe.** A staged forward run with a `FakeGpuDetector` (phases `stage1`–`stage3`, role
`staged`, `stage3_markers_required`, its `detector_slot`), built as follows:
1. A real local staged run builds the tree.
2. It is handed a live SLURM epoch the way the staged submitter publishes one
   (`initialize_orchestration`, a version-2 controller config and the job metadata).
3. It is finalized by the **real `_run_finalize(out, progress_dir, epoch=)`**, then read by
   `wait_for_run` and by a bound `SlurmLifecycleObserver`, with every ledgered job `COMPLETED`.
   The observer reads it twice: once inside the 5 s grace and once after it.

Only the scheduler is faked. At base I ran the same file with `PYTHONPATH` set to the
`54bf3e642` tree. `BASE-IMPORT` confirmed that both the observer and `tests._tiny_run` came from
that tree.

| Tree | Fence after finalize | Waiter | Observer at head | Observer at `54bf3e642` |
|---|---|---|---|---|
| clean run | `active: false`, `closed_by: finalizer`, phase `complete` | `0` | `complete` / "SLURM run finished", both polls | `complete` / "staged orchestration and publication completed" |
| one truncated plate (`tiny_inputs_one_bad`) | `closed_by: finalizer`, phase `terminal_incomplete` | `3` | `complete_with_failures`, N = 1, both polls | identical |

So the two tests L3 moved from `complete` to `failed` describe hand-written trees: the first has a
fence closed without `closed_by`, and both have no run state. A genuine staged run is not
affected. The staged measure pass is covered on real trees by L3's three tests in
`test_measure_pass_completion.py`, all green in `32685185_4`:
- a clean pass reads `complete`;
- a pass with journalled failures reads `complete_with_failures` with the pass wording;
- a U16 leftover reads `failed`, with the finalizer's line.

L3's M13 shows that those tests fail without the new arm.

**One consequence of the move, and it is benign.** `_apply_publication_grace`
(`_slurm_observer.py:805`) can no longer be reached for an inactive fence whose jobs have all
ended. The new arm at `:663` answers before any staged or marker arm. The 30 s grace used to
cover a publication that was not yet visible. I found no window where it matters:
- `_published` accepts the finalizer's own fence close (`closed_by: finalizer`);
- the finalizer job is still `RUNNING` between that close and `publish_run_completion_evidence`,
  so `all_confirmed_inactive` is false there.

No action is needed. A one-line comment at `:663` saying the grace is now only for an active
fence would help the next reader.

## Critical

None.

## Important

### I1. A ticked "Dry-run" box turns into a real, writing measure pass

- **Where:**
  - `_state.py:652-656`: `to_argv` drops `--dry-run` in measure mode.
  - `_form.py:280-294`: `flag_options(measure=True)` disables the box but keeps its value, by
    design.
  - `_callbacks.py:715-746`: `_launch_state` refuses only a stale *Validate*.
- **Failure scenario.** In Full mode the user ticks Dry-run. The Run button then sends
  `--dry-run`, which promises that nothing under `--output` changes (`_cli/CLAUDE.md`, "the
  read-only/mutating split"). The user then switches to Measure. The box stays visibly ticked but
  greyed out. Clicking Run launches a real `--mode measure` with no `--dry-run`, which rewrites
  every store's tables and republishes records. The user asked for no writes and got a full
  rewrite.
- **The tests pin the drop:**
  - `test_state.py:520` (`test_the_measure_argv_carries_only_accepted_flags`) builds the state
    with `dry_run=True` and asserts that no `--dry-run` is sent;
  - `test_gui_measure_argv.py`'s `every_flag` form does the same.
- **Why this differs from Retry and Sample.** Spec PB5's "never send a refused flag" is right for
  `--retry-failures` and `--sample`: dropping either still gives the run the user wanted.
  `--dry-run` inverts the run's write semantics, so dropping it is not a safe default.
- **Fix:** refuse at the seam. In `_launch_state`, add
  `if state.cli_mode == "measure" and state.dry_run: raise ValueError("Measure has no dry run; untick Dry-run to re-measure the output")`.
  Test it through `click_action`: no registry record, no submit. Alternatively, clear
  `dry_run` from the checklist value when switching to Measure; that is weaker, because a preset
  can restore it. **This needs the user's call** (see "Only the user can decide", item 1).

### I2. A local measure pass that exits `3` records "Results saved to: <path>" as its detail

- **Where:**
  - `_runs_registry.py:239`: `_measure_exit_outcome(3, line)` returns `line or …`.
  - `_callbacks.py:749-763`: `_exit_detail` takes the last non-empty line of the merged log.
- **The design relied on an assumption.** The settled spec call (PB5 §12, "the CLI's own last
  output line (its summary), which is better than either fixed wording") assumed that this last
  line states the failures. It does not. The CLI's local completion tail ends with
  `click.echo(f"\nResults saved to: {output_dir}")` (`phenotypicCLI.py:4671`).
- **Measured (`32685213`).** A real `python -m phenotypic --mode measure` subprocess, with
  stderr merged as `LocalRunner` merges it, over a forward run with one failed plate:
  - exit `3`;
  - last line `'Results saved to: …/out'`;
  - the tail just above it reads `Completed: 2/2`, `Failed:    0`.
- **Failure scenario.** Recent Runs shows "complete · some images failed". The banner detail is
  "Results saved to: /…/out", and the CLI's own summary just above it says "Failed: 0". The I3
  forward wording ("the run still has N failed images, which a measure pass does not retry")
  never appears for a local pass. The same tail also becomes the `failed` detail of an
  *unconfirmed* full-mode local exit `3` (`_runs_registry.py`, the `returncode != 0` arm). The
  A5 case the detail was built for (an `Error: …` from a `ClickException`) works, because
  `ClickException` prints last.
- **No test exercises a real CLI tail.** `test_measure_exits_map_by_code_alone` and
  `test_a_failed_local_run_records_the_clis_last_line` inject a hand-written line.
- **Fix, either of:**
  - (a) For exit `3`, ignore the line and use `MEASURE_PASS_FAILURES_DETAIL`. For a non-zero exit
    other than `3`, keep the line, since `Error: …` is last there.
  - (b) Make the CLI's last line on a local exit `3` a failure statement (for example "N image(s)
    of this run failed terminally; a measure pass does not retry them"), so that the "summary"
    assumption holds.

  Either way, add a test that runs the real CLI tail, like the probe. This is item 2 under
  "Only the user can decide".

### I3. The consumer table in `tracked_state.md` now misdescribes the observer's decision (project rule)

- **Where:** `docs/source/contrib_guide/tracked_state.md:516-517`:
  - row 517 still says `_finished_without_marker_observation` decides "At an inactive fence with
    every job inactive and no run proof";
  - row 516 says `_run_marker_observation` decides "Whether a SLURM run is reconciling or done".
- **What changed.** After blocker 2, `finished_run_outcome` decides every finished run, staged
  or not, published or not. Marker and staged evidence now only drive `reconciling` while jobs
  drain. The measure N now comes from `generation_failures`.
- **Why it matters.** `_cli/CLAUDE.md` ("Tracked state…") and `tracked_state.md` itself require
  that a changed consumer is updated *in the same change*. `known-issues.md` lists the
  `_gui/CLAUDE.md` debt for PB4 T1, but not these rows. A row that describes something no longer
  true "carries the authority of documentation while being wrong".
- **Fix:** rewrite rows 516–517 now, or add them explicitly to the PB4 T1 brief:
  - 517: "once the fence is inactive and every ledgered job ended, for every run";
  - 516: "reconciling while jobs drain".

## Minor

### M1. Toggling Full/Measure silently resets an explicit "Include" metadata choice to Omit

- **Where:** `refresh_metadata_preflight` (`_callbacks.py:2005-2031`) now takes
  `RC_RADIO_CLI_MODE` as an input. It always returns `"omit"` and `[]` for the choice and the
  acknowledgement.
- **Why it happens.** The fingerprint has to change, because measure mode builds the preflight
  with `input_dir=None`, so the reset is the safe behaviour.
- **Failure scenario.** A user picks a table, chooses Include and acknowledges. They switch to
  Measure to re-measure with it. The launch silently drops `--metadata`, and the join uses the
  snapshot. The radio does visibly flip back, but nothing says why.
- **Fix:** a toast or help line ("metadata choice reset: the source changed with the mode"). At
  minimum, add a test pinning the reset, so the behaviour is deliberate.

### M2. In measure mode, including metadata always asks the user to acknowledge "Select a valid image source", a control measure hides

- **Where:**
  - `_request_safety.py:441-446`: with no source, a readable table gets
    `compatibility="pending"` and that warning;
  - `:127`: `requires_acknowledgement = can_include and bool(warnings)`.
- **Result.** In measure mode (`input_dir=None`) the preflight shows "Source: (unset)" and
  "Status: pending". It tells the user to select an image source, and Include then demands the
  acknowledgement.
- **Fix:** in measure mode, render a measure-specific status, for example "joined against the
  output's stores at run time; not checked here". Do not require an acknowledgement for the
  pending-source warning alone.

### M3. Hidden fields can still refuse a measure launch

- **Where:** `state_from_controls` (`_state.py:496-581`) validates fields measure mode never
  sends:
  - a stale `input_dir` outside the sandbox gives "input_dir is outside the GUI sandbox";
  - a malformed hidden `sample` gives `ValueError`;
  - a malformed hidden GPU textarea gives "GPU-stage SLURM entries must use …".
- **Failure scenario.** A measure launch is refused, at the seam, for a control the user cannot
  see.
- **Fix:** skip those coercions for fields measure mode never sends, and the GPU tokens while the
  plan hides the section, or name the hidden field in the message.

### M4. The launch plan's blockers go stale when the disk changes under an unchanged form

- **Where:** `show_launch_plan` (`_callbacks.py:2057-2105`) fires only on form inputs, by design
  (no filesystem work on the tick).
- **Failure scenario.** A user points Measure at an output while its forward run is still
  writing its first state. "Measure re-measures an existing output" is shown and Run is
  disabled. After the run finishes, the alert stays until a form value changes. The seam is
  always correct, so this is UX only.
- **Fix:** document it next to the callback, or also trigger the plan on the existing
  recents-refresh store (`RC_STORE_RECENTS_REFRESH`) when a run of the same output finishes.

### M5. `_load_pipeline_facts` narrowed the exception it tolerates around `find_gpu_detectors`

- **Where:** `_launch_plan.py:116-120`.
- **What changed.** The old `_staged_gpu_capability` caught
  `(OSError, ValueError, TypeError, AttributeError, ImportError)` around the whole probe, after
  the specific clause. Now any non-`UnstageableGpuDetectorError` exception from the tree walk
  propagates out of `launch_plan`. The callback then 500s and leaves the alert stale, and the seam
  turns it into a generic toast. The docstring promises "Never raises for a form value".
  `find_gpu_detectors` itself raises only the refusal, so the risk is the walk
  (`walk_operations`, `pipeline_slot_of`'s ambiguity `KeyError`).
- **Fix:** move `find_gpu_detectors` inside the existing broad `try` at `:121-134`, keeping
  `except UnstageableGpuDetectorError` first.

### M6. The detail of a finished staged run changed

- **What changed.** At head a staged forward run reads "SLURM run finished". At `54bf3e642` it
  read "staged orchestration and publication completed" (probe, above). The status is the same.
- **Fix:** note it in the PB4 ledger/tutorial text if any screenshot or doc quotes the old string.

### M7. Small test and robustness gaps

- **No test that the recorded-stage cache invalidates.** If the cache key were reduced to
  `output_dir` alone, no test would fail, because every test uses a fresh `tmp_path`. That would
  mean a long-lived hub keeps a stale `None` after a run writes its state.
  - **Fix:** mirror L8b. Read the plan, rewrite the state's `embed_stage` with a new mtime, read
    it again, and assert a new answer.
- **A state file that exists with no `config` block.** `launch_plan` reads it as "not a
  continuation" (`recorded_embed_stage` returns `None`), while the CLI's `continuing` tests only
  `.is_file()` (`phenotypicCLI.py:3256-3262`). It is an edge case (corrupt or very old state),
  where the CLI exits `1` anyway.
- **R1 runs after the pipeline load.** `_resolve_embed_stage` now loads the pipeline before R1
  (inside `decide_embed_stage`). It used to refuse R1 first. The outcome is identical, because
  `load_pipeline_or_none` without a sha never raises and process mode never defers. The only cost
  is a wasted load on a refused `--mode process --embed-stage gpu`. A one-line comment would
  stop someone from "restoring" the order.

## Verified correct (focus items with no finding)

### 1. `decide_embed_stage` equals the CLI

- **Both call sites.** `_resolve_embed_stage` runs R1 → resolve + gate → R2, and prints notes only
  for a loaded pipeline (pinned by L1's M7). The resume site re-decides from the **same**
  `embed_facts`, so R1, the resolution and R2 repeat silently, and only `adopted_note` is
  printed.
- **The GPU profile is the old rule.** It is `gpu_slurm_given or has_gpu_detector`, read only on
  SLURM, the same as `not is_slurm or has_slurm_gpu_profile(config)`.
- **The facts are equivalent.** `has_slurm_gpu_profile` loaded
  `config.staged_pipeline or load_pipeline_or_none(path)`. The new facts come from the sha-checked
  load when `can_defer`, and that is the same pipeline.
- **The order is unchanged.** `test_cli_preflight_ordering.py` is green.
- **The GUI passes the same arguments for every mode it can produce:**
  - `mode` is `full` or `measure`;
  - `is_slurm` is the execution mode, and a SLURM state always carries a CPU profile;
  - `continuing` is a full mode with a readable state, which matches the CLI because the console
    has no `--restart` or `--overwrite`.
- **U12 is handled.** The U12 "show the section" rule triggers only for a refusal that a
  profile cures. `_a_profile_cures_it` is sound, because R1, the gate, R2 and R3 do not read
  `gpu_slurm_given`.

### 2. Launch plan

- **One cached load.** `lru_cache` on `(path, mtime_ns, size)`, pinned by L8b.
- **Visibility, hint, blockers and Validate** follow the plan's rules, in the CLI's order.
- **Hidden tokens.** They are dropped by `dataclasses.replace` before `_command_digest`. The
  test spies the real submitter and recomputes the digest without the tokens.
  `command_digest` has no reader that compares it; it is only recorded. So the digest change for
  a hidden-token launch (the old code sent and digested those tokens) is correct.
- **No filesystem work on the tick:** `update_run_disabled` reads only `is_open`.
- **The output directory** goes through `_sandboxed_output_dir` in the callback, and through
  `_resolved_output_identity` at the seam.

### 3. Measure mode, end to end

- **The argv** is accepted by the real CLI: 12 forms, through the GUI's own builders, with a
  sentinel below every usage check. The tree is unchanged and no scheduler is reached.
- **Refused flags** are never sent, apart from I1.
- **The two-snapshot rule** applies even with a picked table, using the measure text.
- **The preflight** is built without the hidden input at both sites (J17–J19).
- **`cli_mode`** is persisted, read tolerantly, and shown in Recent Runs and the banner.
- **D13.** A U16 leftover is terminal `failed` with `terminal_error`, and `allocate` succeeds
  afterwards (`test_a_u16_leftover_is_terminal_failed_and_releases_the_output`, plus the
  real-tree test).

### 5. Command digest and presets

- `run_state_to_json` omits both fields at their defaults.
- The pre-PR-B literal JSON and digest are pinned. The literal was computed at `54bf3e642`.
- L2's M1–M4 kill on it.

### 6. Readers rule and layering

- **Observer imports.** The observer imports nothing new from `_cli_wait`, and
  `finished_run_outcome` is its only reader. The fence is read once, which L3's M19 pins.
- **`_launch_plan.py`'s `_cli` imports** (`_cli_embed_stage`, `_cli_reference`,
  `_cli_validation`) are launch-time work, not run-state readers. They are lazy, and the
  startup-import tests are green.
- **`sdk_` imports no `_cli`** (layering test green), and `_cli_embed_stage` imports
  `EMBED_STAGE_CONFIG_KEY` from `sdk_`.

## Mutation tables, read critically (focus 7)

**Every claimed equivalent is genuinely equivalent:**
- **L1 M3** (`not is_slurm or`): `adopt_recorded_embed_stage` reads `gpu_profile` only when
  `is_slurm`.
- **J4:** the stale-Validate refusal runs before the Validate `allocate`, so `cli_mode` there is
  always `full`.
- **J7:** `observe_local_exit` reads `detail` only on a non-zero exit, and measure exit `0` uses a
  fixed wording.
- **J13:** locally, `gpu_slurm_given` affects neither the resolution (`not is_slurm` returns
  `inline` before the profile) nor adoption.
- **J14's removal** is correct for the same reason.

**Gaps that a deletion mutant would survive:**
- the recorded-stage cache key (M7);
- `_gpu_section_visible`'s `except click.UsageError: return False` (deleting it would raise out of
  the callback; no test drives the probe with an explicit `gpu` over a CPU-pinned embedder on
  SLURM through that function and looks for the exception);
- the `requested` fallback to `auto` for an unknown value.

None of these is load-bearing for correctness at the seam.

**The tables do not address I1 or I2.** Both are behaviours the tests pin as intended, not
untested conjuncts. That is the class of false green that mutation testing cannot find.

## Only the user can decide

1. **I1: what a ticked Dry-run should do in measure mode.**
   - Refuse at the seam (recommended).
   - Silently clear the box on the mode switch.
   - Keep the current silent drop, which spec PB5's "never send a refused flag" literally
     permits.
2. **I2: the local measure exit-3 detail.**
   - A fixed wording.
   - A CLI change so that its last line states the failures.
   - Or let the registry ask `run_finished_with_failures` for the forward N. The spec rejected
     that for a measure record (Minor 5), but it is the only source of the I3 forward wording
     for a local pass.
3. **Whether to install the `torch` extra in the review/gate env** so that the Stage-4
   variant of the staged probe (`stage4_cpu`) can run. The documented full dev env skips every
   `stage4_cpu` test silently, which is a coverage hole on a gate that "passes".
