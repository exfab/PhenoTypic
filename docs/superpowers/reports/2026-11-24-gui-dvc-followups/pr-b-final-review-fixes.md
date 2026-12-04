# Fixes for the PR B final whole-branch review

**Review:** `pr-b-final-review.md` (`587a2fa8c`). **Branch:** `feat/gui-prb-stage4-measure`,
worktree `.claude/worktrees/gui-prb`. **Commits:**

| SHA | What |
|---|---|
| `364e5bfb7` | Code and tests: Important 1, M5; the doc and script Minors M1–M4, M6 |
| `437c5d12e` | Spec PB1 (A5) and §12; the plan's execution amendments; both artifacts re-rendered |
| this file's commit | This report |

Every test, the type check, the ledger checks and the mutation run ran as Slurm jobs (`short`).
Ruff ran locally. Logs: `/bigdata/exfab/anguy344/gate-results/guiplan/prb/finalfix/`.

## Important 1: a signal-killed local run names the signal (lead decision)

- `_runs_registry.py`:
  - `_error_exit_line` returns `None` for `returncode <= 0` as well as for `3`. So the CLI's last
    line is the detail of a **positive** error exit only.
  - The new `_signal_exit_detail(returncode)` returns `None` for `returncode >= 0`. For a negative
    code it returns "local process was killed by signal N (<NAME>)":
    - the name comes from `signal.Signals(N).name`;
    - `SIGKILL` reads "SIGKILL; often out of memory";
    - a number `signal` does not name reads "unknown signal".
  - Both local arms ask for it, between the line and the old fixed wording:
    - `observe_local_exit`'s full-mode `returncode != 0` arm: `line or _signal_exit_detail(rc) or
      "local process exited with status N"`;
    - `_measure_exit_outcome`'s `failed` arm: the same, ending in "measure pass exited with
      status N".
  - `observe_finished_without_submission` needs no change. It receives only the submitter's `0`
    or `3` and passes no line.
  - The helper carries a doctest for `-9`, `-200` and `1`.
- `_callbacks.py` `_exit_detail`: behaviour unchanged. Its docstring now gives the
  negative-exit rule.
- **Tests:**
  - `tests/unit/gui/shell/test_runs_registry.py::test_a_signal_killed_local_run_names_the_signal_not_its_last_line`:
    `-9`, `-11`, `-15` and `-200`, each × full and measure. Each passes a progress line as the
    detail and asserts the exact signal wording.
  - `tests/integration/gui/test_run_console_callbacks.py::test_a_signal_killed_local_run_never_records_its_progress_line[full|measure]`:
    the review's probe 1, driven through `click_action`.
    - A real `LocalRunner` child prints `Processing plate_03.jpg  [3/10]`, sleeps 0.5 s, then
      sends itself `SIGKILL`.
    - The test asserts `returncode == -9`, that the line is in the runner's log tail, and the
      detail "local process was killed by signal 9 (SIGKILL; often out of memory)".
    - The measure case launches against the real `finished_output` fixture. The test is skipped
      on Windows.
- **Docs:**
  - `FEATURES.md`'s exit-detail row now says "a positive code" and adds the signal sentence.
  - `04_run_local.md`, "What a failed run says": "a positive code other than `3`", plus the
    signal paragraph.
  - Spec PB1's A5 sentence is amended a third time, in place; §12 is amended too.

## M5: a measure digest leaves out the hidden input folder (the condition held)

- **Path taken: the code change, not the note.**
  - `_launch_state` now ends with `if state.cli_mode == "measure": state =
    dataclasses.replace(state, input_dir=None)`. This comes after the GPU-token drop and before
    `_command_digest` reads the state.
  - A full state is returned untouched, so no full-mode launch's digest can change.
  - `to_argv` never sent `--input` in measure, and its `missing` check exempts measure from
    `input_dir`. The metadata re-check runs earlier, inside `_state_from_action_controls`, and
    ignores the input in measure (M2). So no consumer after the seam reads the field.
- **What pins it:**
  - The existing `test_state.py::test_defaults_leave_the_json_and_the_digest_unchanged` still
    asserts `PRE_PR_B_DIGEST` for the pre-PR-B full state. It passed in shard B and in the
    mutation baseline.
  - New: `test_run_console_callbacks.py::test_a_measure_digest_leaves_out_the_hidden_input_folder[measure|full]`.
    - It launches through `click_action` with the SLURM submit spy.
    - Measure: the state handed to the submitter has `input_dir is None`, and the record's
      `command_digest` equals the digest of the form state without its input.
    - Full, the control: the submitter gets the form state unchanged, and the record's digest
      is the digest with the input.
    - Both cases first assert that the two digests differ, so the input would have mattered.
- `FEATURES.md`'s CLI-mode row says so; `_launch_state`'s docstring lists the drop.

## M7: the I1 refusal stays at click time (lead decision)

No code change. It is recorded in the spec's §12 table ("PR B final review") and in the plan's
execution amendments.

## Minors

| | Fix |
|---|---|
| **M1** | `FEATURES.md`'s observer row: a pass with its own failures reads `complete · N failed`, N being its own journalled failures. It reads `complete · some images failed` only when neither its own count nor the forward run's is known, which is `measure_failure_detail`'s rule |
| **M2** | `04_run_local.md`: the refusal list now names two sources. The reference pipeline and the GPU-over-a-pinned-embedder refusals keep "the CLI's own text". The two-snapshot refusal moves to its own sentence, "with the console's own text" |
| **M3** | `04_run_local.md`: "A local run is `inline` unless you choose GPU, or it continues a run recorded as `gpu`: a continuation keeps the stage its run recorded." `05_run_slurm.md`: "In Full mode a `GpuDetector` in the pipeline counts as a GPU profile too, so Auto resolves to `gpu` there with no profile entered." |
| **M4** | `_gui/CLAUDE.md`'s SLURM lifecycle row now names `_callbacks.py`'s functions (`_persist_scheduler_binding`, `_cancel_bound_generation`, each import inside the function) in place of line numbers. `_cli/CLAUDE.md`: `_load_pipeline_facts` asks `find_gpu_detectors` inside the same broad `try`, catching `UnstageableGpuDetectorError` first ("any other walk error means no facts, as an unloadable pipeline") |
| **M6** | `scripts/capture_gui_tutorial_screenshots.py` `_frame_run_slurm_gpu_stages` now waits for `includes('Auto → gpu')`, with a comment saying why. No frame changes, so nothing was recaptured; the committed `run_slurm/02_gpu_stages.png` already shows "Auto → gpu" (review) |

## Failing tests seen first (TDD)

**Job `32690812`**, the three new tests, run before any `src` edit: **11 failed, 1 passed.**
- All 8 unit cases failed. Example: `'Processing plate_03.jpg  [3/10]' == 'local process was
  killed by signal 9 (SIGKILL; often out of memory)'`. This is the review's measured case.
- Both integration signal cases failed the same way, through a real SIGKILLed child.
- `test_a_measure_digest_leaves_out_the_hidden_input_folder[measure]` failed: the submitted
  state's `input_dir` was the hidden folder, not `None`.
- The one pass is the full-mode digest control, which was already green.

## Commands and results

| Job | What | Result |
|---|---|---|
| local | `uv run ruff check` on the 5 changed `.py` files | `All checks passed!` |
| `32690902` | `mypy --no-incremental` on `_runs_registry.py`, `run_console/_callbacks.py` and the capture script; a doctest of `_runs_registry`; `check_features_md.py --strict`; `check_workflows_md.py -v` | mypy: `Found 2 errors in 1 file (checked 3 source files)`, both in the capture script (`:992` return-value, `:1317` arg-type). These are lines this change does not touch, so the two `src` modules are clean. Doctest: `TestResults(failed=1, attempted=13)`. The failure is the `RunRegistry` class example (`update_status` returns `True`), not the new helper. Features: `331 shipping of 512 rows`, refs resolve (316 named tests). Workflows: `WORKFLOWS.md OK -- 14 workflows, 14 capture functions, 14 dispatched` |
| `32690903` (shard A) | `test_run_console_callbacks.py`, `-n 16` | **1 failed, 87 passed**: `test_immediate_local_exit_terminalizes_allocated_generation` |
| `32690904` (shard B) | the other 19 non-e2e importers of `_runs_registry`, `run_console._callbacks`, `run_console._app` or the capture script (list in `importers.txt`); `tests/unit/gui/run_console`; `tests/unit/gui/shell`; the three startup-import guards. `-n 16` | **1 failed, 993 passed, 2 skipped**: `test_stage4_measure_failure_supersedes_an_older_migrated_record[local]` |
| `32691026` | the mutation run, in a detached worktree at `364e5bfb7` (below); first, the shard-A red alone | the timing test alone: **1 passed in 7.70s**; baseline **291 passed** |
| `32691184` | the worktree's removal (`--time=01:00:00`), plus the capture script's mypy at both SHAs in that tree | `Found 15 errors` at `587a2fa8c` and at `364e5bfb7`, identical. The tree's mypy treats `phenotypic` as untyped. Removed; `no fixprbfinal worktrees left` |
| `32691223` | the capture script's mypy at both SHAs (`git show` copies, `--config-file pyproject.toml`) | `Found 15 errors` at both, identical |

**Both reds are known entries in `known-issues.md`,** the same two the final review hit:
- the 10 s local-exit timing test, which is green alone (`32691026`) and green in the
  mutation baseline;
- the `[local]` Stage-4 supersede test inherited from main.

**The shards ran in the working tree before the commit.** They started at HEAD `587a2fa8c`
with `dirty=11` and ended with `dirty_end=11`. Nothing under `src/` or `tests/` was edited
between the run and `364e5bfb7`; the only later edits were spec, plan and HTML. The mutation
baseline at `364e5bfb7` is the clean-tree check of the three core files.

**The pre-existing items:**
- The doctest failure is at `587a2fa8c` too: job `32691026` checked out the review's
  `_runs_registry.py` and got `TestResults(failed=1, attempted=10)`. The three new examples
  bring the count to 13.
- The capture script's mypy output is identical at both SHAs under two invocations. The review's
  `Success: no issues found in 17 source files` covered 17 files, so the script was not among
  them.
- Neither is fixed here.

## Mutation check

**How it ran:**
- **Where:** job `32691026`, in the detached worktree
  `/bigdata/exfab/anguy344/gate-worktrees/fixprbfinal-364e5bfb7` at `364e5bfb7`.
  `phenotypic` was imported from that tree, so the job printed `phenotypic from
  …/fixprbfinal-364e5bfb7/src/phenotypic/__init__.py`.
- **Tests:** `test_run_console_callbacks.py`, `test_runs_registry.py` and `test_state.py`, at
  `-n 16`.
- **Restore:** before the first mutant, `_runs_registry.py` and `run_console/_callbacks.py` were
  copied to `finalfix/mut/backup/` and hashed. Each mutant was undone from those bytes, and
  `sha256sum -c` passed after every one. `dirty_end=0`.
- The harness is `finalfix/mut/{mutants.py,apply.py,run_mutants.sh}`.

| Mutant | Change | Result |
|---|---|---|
| **guard-le0** | the `<= 0` guard removed: `_error_exit_line` back to `in (0, 3)` | **killed**, 10 failed: all 8 unit cases and both integration cases |
| wording-full | `_signal_exit_detail` removed from `observe_local_exit`'s full arm | **killed**, 5 failed: the 4 full unit cases and `[full]` integration |
| wording-measure | `_signal_exit_detail` removed from `_measure_exit_outcome` | **killed**, 5 failed: the 4 measure unit cases and `[measure]` integration |
| sigkill-note | the "; often out of memory" branch deleted | **killed**, 4 failed: both `-9` unit cases and both integration cases |
| unknown-signal | the `ValueError` fallback removed | **killed**, 2 failed: both `-200` cases |
| number-sign | `number = returncode` (not negated) | **killed**, 10 failed |
| m5-digest | the measure `input_dir=None` drop deleted | **killed**, 1 failed: `test_a_measure_digest_leaves_out_the_hidden_input_folder[measure]` |

## Spec, plan and artifacts

- **Spec PB1's A5 sentence** gains "Amended a third time (§12, PR B final review, Important 1)",
  with the positive-exit rule and the exact signal wording.
- **Spec §12:**
  - the Altitude A5 row records the narrowing;
  - a new "PR B final review" table records Important 1, M5, M7 (the I1 refusal stays at click
    time) and the in-place Minors.
- **Spec PB5's local-exit bullets** keep their earlier dated I2 amendment ("non-zero, not
  `3`"), and the §12 row now qualifies it. I did not edit that bullet, because the brief named
  PB1's A5 sentence and §12.
- **The plan README's execution amendments** have four new rows.
- **Both HTMLs** were re-rendered with the commands in the brief and the README, and each is
  `cmp`-identical to a fresh render into the scratchpad (`design-cmp-ok`, `plan-cmp-ok`).

## Deviations

1. **The helper is private**, `_signal_exit_detail`, matching `_error_exit_line`.
2. **The unit test also covers `-11` and `-15`,** beyond the brief's SIGKILL and unknown-number
   cases.
3. **M2's split** keeps the GPU-over-a-pinned-embedder refusal under "the CLI's own text". It
   is `decide_embed_stage`'s R2, the CLI's text.
4. **The local tutorial's signal paragraph** adds one hint: `SIGKILL` is often the
   out-of-memory killer, and fewer workers use less memory.
