# PR B final whole-branch review (`54bf3e642..ddc5e336b`)

**Reviewer:** implementation-test-reviewer, 2026-12-03.
**Branch:** `feat/gui-prb-stage4-measure`, HEAD `ddc5e336b` (to be stacked on #286).
**Scope:**
- First, in depth, `7f861d58e..ddc5e336b`: the deep-review fixes (`8232d30ce`, `899bc1c62`), PB4 T1
  (`bdd23a4a3`), the live GPU report and the simplify pass (`c9f1ed1f5`).
- Then one end-to-end pass over `54bf3e642..ddc5e336b`.

I did not re-raise anything that `review-prb-pb1-pb3.md`, its fixes report, the lane and J
mutation reports, `prb-c22-ledgers.md`, `live-gpu.md`, `prb-simplify.md` or `known-issues.md`
already fixed or decided.

**Verdict.** No critical defect.
- The I1 and I2 fixes are correct, and their tests can fail (I checked the code paths against
  the fixer's mutation table).
- The simplify pass preserves behaviour.
- The GUI's embed-stage decision is the CLI's own function, called with the CLI's arguments.
- The command digest is unchanged for current users.
- I found **1 Important** finding, a regression introduced in PR B: the exit detail of a
  signal-killed local run is misleading. There are **7 Minor** findings: doc and ledger drift, a
  capture-script race, and a digest inconsistency.

## What I ran

Everything ran as Slurm jobs on `short`, in a detached worktree
`gate-worktrees/rev-prb-final` at `ddc5e336b`. The env was the full dev set (`uv sync --group dev
--group test-qt --group docs --extra gui --extra napari --extra tune --extra topology`, job
`32690575`, `rc=0`). Logs are in `/bigdata/exfab/anguy344/gate-results/guiplan/prb/final-review/`.

| Job | What | Result |
|---|---|---|
| `32690637_0` | surface shard 0 (17 files, `-n 16`) | 402 passed, 1 skipped (`test_measure_stage4.py`: no `torch`) |
| `32690637_1` | surface shard 1 (17 entries incl. `tests/unit/gui/run_console`, `-n 16`) | 762 passed, 4 skipped, **1 failed**: `test_stage4_measure_failure_supersedes_an_older_migrated_record[local]` |
| `32690637_2` | surface shard 2 (16 files, `-n 16`) | 506 passed |
| `32690637_3` | `tests/integration/gui/test_run_console_callbacks.py` (`-n 16`) | 83 passed, **1 failed**: `test_immediate_local_exit_terminalizes_allocated_generation` |
| `32690637_4` | `tests/integration/cli/test_gui_measure_argv.py` (`-n 2`) | 16 passed |
| `32690642` | `check_features_md.py --strict`, `check_workflows_md.py`, `ruff check` (no fix) and `mypy --no-incremental` on the 17 changed `src` modules + the capture script | features: 331 shipping of 512 rows, refs resolve; workflows: 14/14 OK; ruff: all passed; mypy: `Success: no issues found in 17 source files` |
| `32690717` | the two reds in isolation, plus two throwaway probes (below) | `test_immediate_local_exit…` **passes** alone; `test_stage4_measure_failure…[local]` fails identically (`('pending', …) == ('failed', 'ValueError')`). Probes: 2 passed |
| `32690752` | worktree removal (`--time=1:00:00`) | submitted |

**About the surface.** It is J's PB1–PB3 surface (`prb/j/surface.txt`), merged with the simplify
gate list and with every test file that imports `_launch_plan`, `_runs_registry`,
`run_console._state`, `_request_safety`, `_cli_embed_stage`, `_slurm_observer` or
`run_console._callbacks`. I also added `test_check_workflows_md.py` and
`test_run_state_replaces_consistency.py`. That makes 51 files, plus `test_gui_measure_argv.py` at
`-n 2`. The startup-import guards (`test_startup_imports`, `test_deferred_imports`,
`test_hub_startup_imports`) and `test_run_state_layering` are in it, and all are green. `dirty=0`
at the start and end of every job.

**Both reds are known entries in `known-issues.md`:**
- the 10 s local-exit timing test, which is green alone;
- the `[local]` Stage-4 supersede test inherited from main, which is red alone too.

**The probes** (`final-review/probe/test_zz_rev_final_probe.py`) were copied into the tree for the
job, then deleted (`dirty_end=0`). They were never committed.
1. A real `LocalRunner` child prints one progress line, then kills itself with `SIGKILL`. The
   registry recorded `returncode -9`, `failed`, with detail `'Processing plate_03.jpg  [3/10]'`
   (Important 1).
2. Two measure states that differ only in the hidden input folder get different
   `_command_digest`s (Minor 5).

## Critical

None.

## Important

### I1. A local run killed by a signal now records its last progress line as the failure reason

- **Where:**
  - `src/phenotypic/_gui/shell/_runs_registry.py:246-262`: `_error_exit_line` returns the line for
    every return code except `0` and `3`, negative ones included.
  - `src/phenotypic/_gui/run_console/_callbacks.py:811-829`: `_exit_detail` returns the last
    non-empty log line for any non-zero exit.
  - `observe_local_exit` (`_runs_registry.py:851`, the `returncode != 0` arm) then uses
    `line or f"local process exited with status {returncode}"`.
- **What changed.** Altitude A5 (PB3 T4) assumed that an error exit's last line is the reason, an
  `Error: …` from a `ClickException`. I2 narrowed it to exclude `3`. Neither handles a process
  that never got to print a reason:
  - the kernel OOM killer (`-9`);
  - a `SIGSEGV` in a native extension (`-11`);
  - a `kill` from outside the GUI.

  `LocalRunner` uses `Popen` with no shell (`_runner.py:223`), so these arrive as negative codes.
  PR A recorded "local process exited with status -9". PR B records whatever the CLI last
  printed.
- **Failure scenario (measured, probe 1).** A local full run over large plates is OOM-killed
  partway.
  - The banner reads `local | … | failed | Processing plate_03.jpg  [3/10]`, and the failure toast
    reads `Processing plate_03.jpg  [3/10]: <output>` (`_callbacks.py:3054-3055`).
  - The exit status is not shown anywhere else in the UI (`returncode` is recorded but never
    rendered), so the only evidence of the kill is gone.
  - A progress line now presents itself as the failure reason.

  PhenoTypic's own philosophy names memory as the usual constraint (root `CLAUDE.md`,
  "Architecture"), so this is the common local crash, not an edge case. The same applies to a
  measure pass, through `_measure_exit_outcome`'s `line or …` arm.
- **No test covers it.** `test_a_failed_local_run_records_the_clis_last_line` and
  `test_measure_exits_map_by_code_alone` inject a hand-written line with exit `1`.
- **Fix:** record the line only for a positive error exit. A Python exception or `sys.exit(n)` is
  positive; a signal is negative.

  ```python
  def _error_exit_line(returncode: int, detail: str | None) -> str | None:
      if returncode <= 0 or returncode == RunExitCode.COMPLETE_WITH_FAILURES:
          return None
      ...
  ```

  A negative code then keeps "local process exited with status -9". Optionally spell it as
  "killed by signal 9 (SIGKILL); see the log", which `observe_local_exit` and
  `_measure_exit_outcome` would share. Add a registry unit test that passes `-9` with a progress
  line. The probe above can serve as the integration form.
- **Docs to amend with it:**
  - `FEATURES.md:480`;
  - `04_run_local.md:167-171` ("any non-zero code except `3`");
  - spec PB1's A5 sentence.

## Minor

### M1. `FEATURES.md` says a staged measure pass with its own failures reads "some images failed"; it reads "N failed"

- **Where:** `src/phenotypic/_gui/FEATURES.md:481`: "a pass with its own failures reads
  `complete · some images failed`".
- **What the code does.**
  - `measure_failure_detail` (`_slurm_observer.py:1387-1391`) records N = `generation_failures`
    when it is positive.
  - The row's own sibling test
    `test_the_gui_reads_a_staged_pass_with_journalled_failures_with_the_pass_wording`
    (`tests/unit/cli/test_measure_pass_completion.py:432-446`) asserts `failed_images == 1`, which
    is `complete · 1 failed`.
  - `05_run_slurm.md` states it correctly ("`complete · N failed`").
- **Failure scenario.** A reader of the ledger expects no count where the UI shows one. The
  ledger and the tutorial contradict each other.
- **Fix:** "a pass with its own failures reads `complete · N failed`, N being its own journalled
  failures; "some images failed" only when neither count is known".

### M2. The local tutorial attributes the measure two-snapshot refusal to the CLI's text

- **Where:** `docs/source/tutorials/gui/04_run_local.md:136-142`: "Measure mode refuses, before
  anything starts, with the CLI's own text: … an output holding both `metadata.csv` and
  `metadata.tsv`".
- **What the code shows.** That alert is the console's own
  `BOTH_METADATA_SNAPSHOTS_MEASURE_MESSAGE` (`_callbacks.py:367-372`), as `FEATURES.md`'s
  "Reference metadata required" row says. The CLI's text comes from
  `resolve_metadata_snapshot_path`'s `ValueError` (`phenotypicCLI.py:1117-1136`).
- **Fix:** split the bullet: "with the CLI's own text: (reference pipeline, R2); and with the
  console's own text: (two snapshots)".

### M3. The Auto rule in the tutorials is incomplete in two places

- **First place.** `04_run_local.md:87-89`, "A local run is `inline` unless you choose GPU", is
  false for a continuation.
  - `adopt_recorded_embed_stage` makes a local Auto continuation of a run recorded `gpu` adopt
    `gpu` without a profile (`_cli_embed_stage.py:425-436`, "a local auto adopts gpu without a
    profile").
  - The paragraph at `:96-99` names only the pre-Stage-4, `inline` direction.
- **Second place.** `05_run_slurm.md:47`, "Giving a profile is what makes `Embed stage` Auto
  resolve to `gpu` on SLURM", omits the full-mode `GpuDetector` case. There, a `GpuDetector`
  counts as a GPU profile (`resolve_embed_stage`, `_cli_embed_stage.py:259`), so Auto resolves to
  `gpu` with no `--gpu-slurm`.
- **Failure scenario.** A user reading either page predicts `inline` and sees "Auto → gpu".
  Nothing executes wrongly: the hint is the CLI's.
- **Fix, one clause each:**
  - "(a continuation keeps the stage its run recorded)";
  - "or, in Full mode, a `GpuDetector` in the pipeline".

### M4. Two module-guide lines are stale

- **`_callbacks.py` line numbers.** `src/phenotypic/_gui/CLAUDE.md:468` cites `_callbacks.py:1141,1464`
  for `load_slurm_lifecycle` / `cancel_generation`.
  - They are at `:1207,1530` at HEAD.
  - They were already `:1212,1535` in the commit that wrote the numbers (`899bc1c62`), so the
    numbers were wrong when written, not drifted by the simplify pass. Other rows' stale
    `_runs_registry` numbers predate PR B (known-issues, C2).
- **`_load_pipeline_facts`'s clauses.** `src/phenotypic/_cli/CLAUDE.md:695` says
  `_load_pipeline_facts` "asks `find_gpu_detectors` and catches only
  `UnstageableGpuDetectorError`". Since M5 (`8232d30ce`), the walk sits inside the broad `except
  (OSError, ValueError, TypeError, AttributeError, ImportError, KeyError)`, and any of those makes
  the facts `None`.
- **Fix:**
  - correct the two numbers, or drop numbers for "inside the function that uses it", as the
    Launch plan row does;
  - add "(any other walk error means no facts, as an unloadable pipeline)".

### M5. A measure launch's command digest includes the hidden input folder that is never sent

- **Where:**
  - `_state.py:194`: `run_state_to_json` always writes `input_dir`;
  - `_state.py:400-411`: `_hidden_input_dir` keeps a valid hidden folder in a measure state;
  - `_callbacks.py:832-839`: `_command_digest`.
- **Measured (probe 2).** Two measure launches that differ only in a folder the CLI never sees
  get different digests.
- **Why it matters.** It contradicts the I10 principle the same PR states for the GPU section,
  "neither sent nor digested … the command digest describes what was sent" (`FEATURES.md`,
  "Hidden GPU tokens are never sent"). Today it is harmless: `command_digest` has no reader that
  compares it, which the deep review established.
- **Fix:** in `_launch_state`, for a measure state,
  `state = dataclasses.replace(state, input_dir=None)` before the digest, as the GPU tokens are
  dropped. The full-mode digest is untouched, so current users' digests stay byte-identical. Or
  note the exception in `FEATURES.md`.

### M6. The GPU-stages capture can save "Auto → inline" while the tutorial says "Auto → gpu"

- **Where:** `scripts/capture_gui_tutorial_screenshots.py:1322-1329`. After filling the profile,
  the frame waits for the hint to include `'Auto'`.
- **Why the wait is weak.** For a DINO-only pipeline on SLURM with no profile, the hint already
  reads "Auto → inline" before the fill, so the wait passes at once. The frame then depends on
  the 700 ms sleep that follows for the callback round trip.
- **The committed PNG is fine.** `run_slurm/02_gpu_stages.png` shows "Auto → gpu".
- **Failure scenario.** A slower CI capture, or the next regeneration, records "Auto → inline"
  under text that says "the hint then reads `Auto → gpu`" (`05_run_slurm.md:47-48`).
- **Fix:** wait for `includes('Auto → gpu')`.

### M7. The I1 refusal appears only after the click

- **Where:** `full_only_control_in_measure` runs only in `_launch_state`. The launch plan, the
  alert and `update_run_disabled` do not know about it.
- **Failure scenario.** In Measure, a greyed but ticked Dry-run leaves Run enabled. The user
  clicks it and gets a toast. That is safe, since nothing is allocated, but it is the one measure
  refusal the form does not show before the click. Every other one is in `rc-staged-gpu-refusal`
  with Run disabled.
- **The docs are consistent with this.** The tutorial says "Run refuses the launch", and the
  `FEATURES.md` row says "launch seam".
- **Fix (optional; see "Only the user can decide", item 2):** feed the three control values
  into `show_launch_plan`. They are already form inputs. Make the refusal a blocker, so the alert
  shows it and Run disables. The seam check stays as the race guard.

A note, not a finding:
- `_gpu_text_to_parse` (`_callbacks.py:655-678`) loads the raw, client-sent pipeline path
  (`values[0]`) through `launch_plan` before `state_from_controls` applies the sandbox check.
- `show_launch_plan` and `reference_metadata_requirement` already do the same, since PB2.
- Only blocker text leaves the server, so I rate it informational. Resolving `values[0]` through
  `sandbox` before the plan would close it in all three places.

## Verified correct

### Focus 1: the review fixes

- **I1.** `full_only_control_in_measure` (`_state.py:414-439`) is asked in `_launch_state` after
  the stale-Validate check and before the plan's blockers, so it runs before `registry.allocate`.
  - **The tests can fail.** In the fixer's table, the I1-seam, per-arm and mode-gate mutants were
    each killed by `test_the_seam_refuses_a_full_only_control_left_set_in_measure_mode` (3 × local
    and SLURM). That test asserts the message, that no registry record is added, that nothing is
    submitted, and that `runner.start` is never called. The full-mode control test kills the
    mode-gate mutant.
  - **The values stay in state.** The test asserts this through `_state_from_action_controls`.
  - A malformed hidden Sample raises the same `MEASURE_REFUSES_SAMPLE` from `state_from_controls`.
- **I2.** `_error_exit_line` is correct for `0` and `3`:
  - a confirmed full-mode exit `3` has no detail;
  - an unconfirmed one keeps "local process exited with status 3";
  - measure exit `3` has the fixed wording;
  - the real-CLI test pins the measured tail.

  The equivalent mutant (`line or` in `_measure_exit_outcome`'s exit-`3` arm) is genuinely
  equivalent, because the gate is upstream. The gap in Important 1 is a different exit class.
- **M1–M5, M7 are as the fixes report states.**
  - M2's `measure` key enters the fingerprint only when set, so every full-mode fingerprint keeps
    its bytes.
  - M3's GPU half re-asks the plan only for unparseable text. For U12 the section is visible, so
    the text is kept and reported.
  - M5 catches the refusal first.
  - M7's cache test bumps the mtime explicitly.

### Focus 2: the simplify pass is behaviour-preserving

- **`parse_gpu_slurm_lines`** is `_parse_key_value_lines(value, field_name="GPU-stage SLURM")` at
  all four sites. Its tuple input works at the seam (`gpu_slurm_text=state.gpu_slurm_args`),
  because `_parse_key_value_lines` accepts tuples.
- **`_metadata_preflight_children`.** I compared `8232d30ce` with HEAD line by line:
  - full mode: Status (`compatibility`), Source, Source inventory, Ambient, Descriptor with join
    keys, Compatibility, warnings;
  - measure: Status (`MEASURE_PREFLIGHT_STATUS` only when `pending`), Ambient, the short
    Descriptor, warnings;
  - the same colour map and the same `dbc.Alert`.
- **`stage4_unavailable_reason`** has no reference left in `src/`, `tests/` or `docs/source/`,
  only historical plan and spec text. The inlined message is byte-identical.
- **`_EMBED_STAGES` / `_CLI_MODES`** come from `get_args` of module-level `Literal`s, so they are
  the same sets.

### Focus 4: end to end

- **One embed-stage decision.**
  - `launch_plan` calls the CLI's `decide_embed_stage` with the CLI's arguments.
  - Its `continuing` is "full mode with a readable state", which matches the CLI's `continuing`
    (`phenotypicCLI.py:3256-3262`). The console has no `--restart` or `--overwrite`, and measure
    never continues. The no-`config`-block edge case is the deep review's M7, left as is.
  - `gpu_slurm_given` is "the section is visible and its text holds a token", which is exactly
    what `_slurm.py:243-246` then sends as `--gpu-slurm`.
- **Hidden tokens are never sent.** `_launch_state` replaces them with `()` and `gpu_shards=1`
  before `_command_digest`, and Validate uses the same state.
- **The digest is unchanged for current users.** `run_state_to_json` omits `embed_stage`/`cli_mode`
  at their defaults, and the pinned pre-PR-B literal test is in the green surface.
- **Measure argv.**
  - `test_gui_measure_argv.py` (16 passed) runs the real CLI over every form the console can now
    launch.
  - `--dry-run`, `--retry-failures` and `--sample` are refused, not dropped.
  - The input folder is the one deliberate, documented drop.
  - `--metadata`, `--nrows`, `--ncols`, `--image-type`, `--njobs`, `--embed-stage` and the SLURM
    options all pass.
- **Observer.**
  - `finished_run_outcome` decides every SLURM run once the fence is inactive and every job has
    ended.
  - L3's real-tree measure tests are green in shard 1.
  - The live GPU run (`live-gpu.md`, at `ba8f1d98c`) reached `complete` through `reconciling`.
    The simplify pass since then touches no observer code.

### Focus 5: layering

- `_launch_plan.py` imports `_cli` only inside functions.
- `sdk_._run_state` gained `recorded_embed_stage` / `EMBED_STAGE_CONFIG_KEY` with no `_cli`
  import, and `_cli_embed_stage` imports the key from `sdk_`.
- The startup-import, deferred-import, hub-import and run-state-layering guards are green.
- No new `_cli` reader of run state was added: the launch-plan imports are pre-launch decisions,
  and they are listed in the readers table.

### Focus 3: docs that match

These match the code:
- the `tracked_state.md` observer rows;
- the `_gui/CLAUDE.md` paragraph on `FinishedRunOutcome`;
- the `WORKFLOWS.md` rows;
- every `FEATURES.md` Test ref (each named test exists, and `--strict` resolves all 316);
- the measure slot rules, Validate tooltip text, preflight status text and help text in
  `04_run_local.md`.

The exceptions are M1–M4.

## Only the user can decide

1. **Important 1: the wording for a signal-killed local run.**
   - Keep PR A's "local process exited with status -9". This is the smallest change.
   - Name the signal: "killed by signal 9 (SIGKILL); see the log".
   - Or keep the last line, prefixed with the status ("exited with status -9 after: …").

   All three keep the line for a positive error exit, which is the A5 case.
2. **M7: whether the I1 refusal should also be a pre-click blocker** (alert plus Run disabled),
   or stay a click-time refusal as decided. The click-time refusal is safe; a blocker is the
   consistent UX.
3. **Carried over, still open:** the documented gate env has no `torch`. This run skipped 3
   Stage-4 test modules on `torch` (`test_measure_stage4.py`, `test_stage4_slurm_worker.py`, and
   one case of `test_staged_controller_stage4.py`), as every earlier PR B gate did. Only the live
   GPU run, with `--extra foundation`, exercised Stage 4 for real.
