# PB3 · `--mode measure` in the run console (D6), and the wiring

**Spec:** PB5, §3.4; D10, D13; review I3, C3, Minors 5, 18 (as amended in §12, "PR B plan
review")

Anchors re-found by name at `7d6c5aaa7`.

---

**Goal:** A Full/Measure selector launches `--mode measure` with exactly the flags the CLI
accepts; the registry records the CLI mode; the observer shows every SLURM run's outcome as
`phenotypic-wait` would, a staged measure pass included; one callback and the launch seam
read PB2's launch plan.

**Depends on:** PB0. T1 is lane **L2** (after PB1 T2), T2 and T3 are lane **L3** (Wave 1).
T4 is **J** (Wave 2): it needs every Wave-1 task.

### Task 1: the `cli_mode` field and the measure argv (L2, C18)

**Files:**
- Modify: `src/phenotypic/_gui/run_console/_state.py`: `RunConsoleState.cli_mode`;
  `run_state_to_json` omits it at `"full"` (PB1 T2's rule); `run_state_from_json` reads it
  tolerantly; `to_argv` (`:515-610`); `state_from_controls(..., cli_mode="full")`.
- Modify: `_ids.py` (`RC_RADIO_CLI_MODE = "rc-radio-cli-mode"`, beside `RC_RADIO_MODE`,
  `:105`); `_form.py` (the selector beside `rc-radio-mode`; `debounce=True` on the GPU
  textarea `RC_INPUT_GPU_SLURM`, efficiency 2).
- Test: `tests/unit/gui/run_console/test_state.py`, `test_form.py`; new
  `tests/integration/cli/test_gui_measure_argv.py`.

**Interfaces** (cross-lane):
- Produces:
  - `RunConsoleState.cli_mode: Literal["full", "measure"] = "full"`, in the command digest only
    when not `"full"`;
  - `to_argv(state)` for measure: `["--mode", "measure", "--pipeline", p, "--output", o]` plus
    `--metadata`, `--nrows`, `--ncols`, `--image-type`, `--njobs`, `--embed-stage` when set;
    never `--input`, `--dry-run`, `--retry-failures`, `--sample`, `--restart`, `--overwrite`.
    `to_argv` does not require `input_dir` in measure mode, and the input stays in state
    (Review Focus 5);
  - `ids.RC_RADIO_CLI_MODE`.

- [ ] **Step 1: Write the failing tests.**

```python
REFUSED = {"--input", "--dry-run", "--retry-failures", "--sample", "--restart", "--overwrite"}

def test_the_measure_argv_carries_only_accepted_flags():
    argv = to_argv(full_state(cli_mode="measure", retry_failures=True, dry_run=True, advanced_args={"sample": 2}))
    assert argv[:2] == ["--mode", "measure"] and not REFUSED & set(argv)

def test_switching_cli_mode_keeps_the_input_slot():                         # Review Focus 5
    s = full_state(input_dir="/p/in"); s2 = replace(replace(s, cli_mode="measure"), cli_mode="full")
    assert s2.input_dir == "/p/in" and "--input" in to_argv(s2)

# test_an_old_preset_loads_with_both_defaults (PB1 T2) gains: assert run_state_from_json(OLD_PRESET).cli_mode == "full"
```

And the argv acceptance test (Minor 18), in `test_gui_measure_argv.py`:
```python
# Module-scoped: one finished forward run (tests/_tiny_run.py's builders under tmp_path_factory;
# the shared finished_tiny_run, tests/_tiny_run.py:323, is function-scoped) with NO lifecycle
# fence, since _refuse_live_slurm_run (phenotypicCLI.py:3368) runs for measure too.
@pytest.fixture(scope="module")
def finished_tiny_run_for_argv(tmp_path_factory): ...

FORMS = {"minimal": dict(), "every_flag": dict(metadata=..., nrows=8, ncols=12, image_type="...", workers=2)}

@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("embed_stage", ["auto", "gpu", "inline"])
@pytest.mark.parametrize("exec_mode", ["local", "slurm"])
def test_every_measure_argv_parses(form, embed_stage, exec_mode, finished_tiny_run_for_argv, monkeypatch):
    monkeypatch.setenv("PHENOTYPIC_STAGE4_DEVICE", "cpu")
    state = measure_state(finished_tiny_run_for_argv, exec_mode=exec_mode, embed_stage=embed_stage, **FORMS[form])
    argv = to_argv(state) if exec_mode == "local" else _build_subprocess_argv(state)[3:]   # the GUI's own builders
    class Reached(Exception): ...
    monkeypatch.setattr("phenotypic.phenotypicCLI.scan_store_outputs", lambda *_: (_ for _ in ()).throw(Reached()))
    before = tree_digest(finished_tiny_run_for_argv)
    result = CliRunner().invoke(phenotypic_cli, argv)                         # phenotypicCLI.py:2671
    assert isinstance(result.exception, Reached) and result.exit_code != 2, result.output
    assert tree_digest(finished_tiny_run_for_argv) == before                 # nothing above the sentinel writes
```
`scan_store_outputs` is imported at `phenotypicCLI.py:171` and called at `:3545`; every
measure usage check sits above it (`:2821-2835`, `:3109-3149`, `:3169-3171`, `:3247-3250`,
`:3359`). A SLURM form that reaches the scheduler above the sentinel is stubbed in this module;
a write above it is stop 4.
- [ ] **Step 2: Run; they fail. Step 3: Implement.**
- [ ] **Step 4: Run** `$PT tests/unit/gui/run_console/test_state.py
  tests/unit/gui/run_console/test_form.py tests/integration/cli/test_gui_measure_argv.py`; all
  pass.
- [ ] **Step 5: Commit.**

### Task 2: the registry records a measure run (L3, C19)

**Files:**
- Modify: `src/phenotypic/_gui/shell/_runs_registry.py`: `RunRecord.cli_mode` (`:303+`) and
  its serialisation; `allocate` (`:440-491`); `observe_local_exit` (`:724-793`);
  `observe_finished_without_submission` (`:795-872`).
- Modify: `src/phenotypic/_gui/run_console/_recent_runs.py` (`RecentRunRow`, `:37+`) and
  `_layout.py` (the Mode cell, `:171`): Recent Runs shows `measure` beside the execution
  mode, in the Mode cell, not through `status_label`.
- Listed for the shared-files table, edited in **T4 (J)**: `run_console/_callbacks.py` (the
  three `allocate` calls pass `cli_mode=`; both exit callbacks pass `detail=`; the banner).
- Test: `tests/unit/gui/shell/test_runs_registry.py`, `tests/unit/gui/test_runs_registry_layout.py`.

**Interfaces** (cross-lane):
- Produces:
  - `RunRecord.cli_mode: Literal["full", "measure"] = "full"`, read tolerantly;
  - `RunRegistry.allocate(*, ..., cli_mode: Literal["full", "measure"] = "full")`;
  - `RunRegistry.observe_local_exit(run_id, generation, returncode, *, detail: str | None = None)`:
    *detail* is the CLI's last output line, the status detail of **every** non-zero exit,
    full mode too (altitude A5: a local `--embed-stage gpu` on a host with no CUDA shows the
    CLI's `ClickException` line, not "local process exited with status 1"); without it, today's
    text.
  - **One shared measure mapping**, applied in both `observe_local_exit` and
    `observe_finished_without_submission` when `record.cli_mode == "measure"`, after the
    `cancelling` arm and before every evidence arm, committing through
    `_commit_terminal_locked` (`:874`): `0` → `complete` ("measure pass complete"); `3` →
    `complete_with_failures` with `failed_images=None` and the CLI's line as detail (or
    "measure pass complete with failures; see the log"); anything else → `failed` with the
    line. It never calls `_local_completion_evidence_conflict` (`:922`) or
    `_confirmed_failed_images` (`:911`) (spec PB5, Minor 5: a measure pass's success is a
    question only its exit code answers).

- [ ] **Step 1: Record the local-N finding** (decided, not a stop). A local measure pass has
  no per-pass failure count on disk: its terminal-failure rows carry the forward run's
  `processing_generation` (or `"local-unfenced"`) with `measure_pass="local"`
  (`_cli/_cli_execution_strategies.py:165-184`), and measure keeps no processing state of its
  own. So a local exit `3` gets the spec's fallback: the CLI's own last line, N `None`
  ("complete · some images failed").
- [ ] **Step 2: Write the failing tests.**

```python
def test_a_measure_record_round_trips_cli_mode(): ...
def test_an_old_owner_record_loads_as_full(): ...
@pytest.mark.parametrize("observe", ["local_exit", "finished_without_submission"])
@pytest.mark.parametrize("rc,status", [(0, "complete"), (3, "complete_with_failures"), (1, "failed")])
def test_measure_exits_map_by_code_alone(observe, rc, status, monkeypatch, tmp_path):
    for name in ("_local_completion_evidence_conflict", "_confirmed_failed_images"):
        spy_on(monkeypatch, f"...RunRegistry.{name}")
    rec = observe_measure(tmp_path, how=observe, rc=rc, detail="the CLI's last line")
    assert rec.status == status and all(s.call_count == 0 for s in spies)
def test_a_full_run_nonzero_exit_shows_the_clis_last_line(tmp_path):        # A5
    assert observe_full(tmp_path, rc=1, detail="Error: no CUDA device").status_detail.endswith("no CUDA device")
def test_recent_runs_shows_measure_beside_the_execution_mode(): ...
```
- [ ] **Step 3: Run; they fail. Step 4: Implement.**
- [ ] **Step 5: Run** `$PT tests/unit/gui/shell/test_runs_registry.py
  tests/unit/gui/test_runs_registry_layout.py`; all pass.
- [ ] **Step 6: Commit.**

### Task 3: one outcome for every finished SLURM run (L3, C19; D13, blocker 2)

**The bug** (altitude D3, verified at `7d6c5aaa7`). A staged (GPU Stage-4) SLURM measure pass
that finished reads `failed` in the GUI:
- the measure controller keeps the forward run's staged-completion marker
  (`keep_completion_marker=stage3_role == "measure"`, `_cli/_cli_staged_slurm.py:889`); the
  measure finalizer sets the orchestration phase `"complete"` and writes no staged-completion
  marker of its own (`_cli/_cli_checkpoint_handler.py:387-434`);
- so `_staged_terminal_observation` (`run_console/_slurm_observer.py:1147-1236`) returns
  `reconciling` (`staged_completion_matches` fails, `:1184`), and `_observe_record` returns it
  (`:654-659`) before it reaches `if inactive:` (`:667`);
- after `reconciliation_grace_seconds` (30 s, `:350`), `_apply_publication_grace` (`:797`)
  makes it terminal `failed`. `finished_run_outcome` is never asked.

U16 (`"terminal_incomplete"`) and a non-GPU measure pass are not affected.

**The fix.** Once the fence is inactive and every ledgered job is terminal,
`finished_run_outcome` decides, for **every** run, staged or not: in `_observe_record`, the
`inactive and all_confirmed_inactive` arm moves above the staged and marker
`complete`/`reconciling` arms (`:654-666`), below the `cancelling` arm and the explicit
`failed` evidence arm (`:621-653`), which stay where they are. Staged and marker evidence still
drive `reconciling` while jobs drain. A measure pass never depends on the staged-completion
marker.

**Files:**
- Modify: `src/phenotypic/_cli/_cli_wait.py`: `FinishedRunOutcome` (`:753-765`) gains
  fields; `_ended_outcome` (`:726-750`) reads the fence once and hands it to `_published`
  (`:230`) and `_cancelled` (`:306`) (an optional `lifecycle=` keyword each);
  `finished_run_outcome` (`:768-795`) fills the new fields from that one snapshot and that one
  read.
- Modify: `src/phenotypic/_gui/run_console/_slurm_observer.py`: `_observe_record`
  (`:540-720`), `_finished_without_marker_observation` (`:1350-1412`).
- Test: `tests/unit/cli/test_cli_wait.py`, `tests/unit/gui/run_console/test_slurm_observer.py`,
  `tests/unit/cli/test_measure_pass_completion.py` (the real staged measure trees).

**Interfaces** (cross-lane):
- Produces: `FinishedRunOutcome(code, failed_images, generation_failures: int = 0, cancelled: bool = False, terminal_error: str | None = None)`.
  The defaults keep PR A's two-field constructions valid. `terminal_error` is the fence's
  `terminal_error` when the same generation's fence carries a `terminal_status`, else `None`.
- The observer uses these fields and imports nothing private from `_cli_wait` and re-reads no
  fence (README readers rule: `finished_run_outcome` is its one `_cli` reader).
- `measure_failure_detail(generation_failures: int, forward_failed: int | None) -> tuple[int | None, str]`
  (private to `_slurm_observer.py`): spec PB5's two wordings (I3): a positive pass count gives
  "N images failed to re-measure; their previous measurements and embeddings are kept";
  otherwise the forward N gives "measure pass complete; the run still has N failed images, which
  a measure pass does not retry"; with neither, "some".

**The mapping** in `_finished_without_marker_observation`:
- status is unchanged from PR A: `COMPLETE` → `complete`, `COMPLETE_WITH_FAILURES` →
  `complete_with_failures`, anything else → `failed`, terminal (D13; R2-M4's cancelled
  reading stays pinned);
- detail: `terminal_error` when set, for any run (A4: it also covers a forward fence closed
  failed by a chunk-submission failure, `mark_generation_failed`,
  `_cli/_cli_slurm_lifecycle.py:722`, with no `closed_by`); else "cancelled before it
  published" when `cancelled`; else, for `record.cli_mode == "measure"`, "measure pass
  complete" or `measure_failure_detail(...)`; else PR A's text.

So D13 needs no measure arm: the U16 fence's `terminal_error` (`unfinished_measure_line`)
already ends "re-run the same command".

- [ ] **Step 1: Write the failing tests.**

```python
# test_cli_wait.py
def test_finished_run_outcome_carries_the_seams_from_one_read(tmp_path): ...  # failures, cancelled, terminal_error

# test_measure_pass_completion.py: the GUI and the waiter read the same real trees
# (_finalize_and_wait, :48, drives the real _run_finalize; only the scheduler is replaced)
def test_the_gui_reads_a_clean_staged_measure_pass_complete(tmp_path, finished_tiny_run, monkeypatch):   # blocker 2
    tree = staged_measure_tree(tmp_path, finished_tiny_run, republish_all=True)   # as test_every_image_republished_exits_0, :120
    assert _finalize_and_wait(tree, monkeypatch)[0] is RunExitCode.COMPLETE
    got = observe_bound_gui_record(tree, scheduler_all_completed=True, past_grace=True)
    assert got.status == "complete" and got.status_detail == "measure pass complete"   # failed at 7d6c5aaa7
def test_the_gui_reads_a_staged_pass_with_journalled_failures_with_the_pass_wording(...):  # the :132 tree
    assert got.status == "complete_with_failures" and got.status_detail.startswith("1 images failed to re-measure")

# test_slurm_observer.py
def test_a_clean_pass_over_a_forward_run_with_failures_uses_the_forward_wording(tmp_path):     # I3
    assert "0 images failed" not in detail_of(observe_measure(tmp_path, pass_failures=0, forward_failed=2))
def test_a_u16_leftover_is_terminal_failed_and_releases_the_output(tmp_path):                  # C3, D13
    reg, rec = u16_measure_record(tmp_path)          # mark_generation_failed(closed_by=finalizer)
    obs = _bound_observer(reg, ...); obs.observe_once()
    got = reg.get(rec.run_id)
    assert got.status == "failed" and "re-run the same command" in got.status_detail
    assert obs.tracked_generation_counts() == (0, 0)
    assert reg.allocate(mode="slurm", output_dir=rec.output_dir, rel_path=rec.rel_path,
                        command_digest="x", status="submitting")
def test_a_forward_chunk_submission_failure_shows_its_terminal_error(tmp_path): ...           # A4
def test_a_cancelled_measure_fence_says_cancelled(tmp_path): ...
```
The U16 test is a regression pin: its status, polling and `allocate` assertions likely pass
before the change; its detail assertion does not.
- [ ] **Step 2: Run; the new ones fail.**
- [ ] **Step 3: Implement.** An existing `test_slurm_observer.py` test whose answer changes is
  named in the commit message with the waiter's answer for the same tree; a change the waiter
  would not give is stop 4.
- [ ] **Step 4: Run** `$PT tests/unit/cli/test_cli_wait.py
  tests/unit/cli/test_measure_pass_completion.py tests/unit/gui/run_console/test_slurm_observer.py`;
  all pass.
- [ ] **Step 5: Commit.**

### Task 4: the run-console wiring (J, C21; Wave 2, one Opus agent)

**Files:**
- Modify: `src/phenotypic/_gui/run_console/_callbacks.py` (every PR B change to it; no other
  task edits it).
- Test: `tests/integration/gui/test_run_console_callbacks.py`,
  `tests/unit/gui/run_console/test_reference_requirement.py`,
  `tests/unit/gui/run_console/test_request_safety.py`.

**What it wires:**
1. **Controls.** `_action_control_states` (`:448-475`) and `_action_control_outputs`
   (`:478-507`) gain `RC_RADIO_EMBED_STAGE` and `RC_RADIO_CLI_MODE`;
   `_state_from_action_controls` (`:510-557`, 24 → 26 values) passes `embed_stage=` and
   `cli_mode=` to `state_from_controls`; `_state_from_preset_controls` and
   `_controls_from_run_state` (`:560-642`) follow. `sync_form_state` (`:1983-2073`) adds both
   fields and parses the GPU textarea with `_parse_key_value_lines(gpu_slurm,
   field_name="GPU-stage SLURM")`, keeping the stripped lines on a `ValueError` (the seam
   re-validates).
2. **One launch-plan callback** replaces `show_staged_gpu_controls` (`:1930-1960`). Inputs,
   only: `RC_STORE_PIPELINE_PATH`, `RC_RADIO_MODE`, `RC_RADIO_EMBED_STAGE`,
   `RC_RADIO_CLI_MODE`, `RC_STORE_OUTPUT_DIR` (through `_sandboxed_output_dir`, `:297`) and
   `RC_INPUT_GPU_SLURM` (debounced, PB3 T1). Outputs, all from one `launch_plan(...)`:
   `RC_STAGED_GPU_SECTION.style`, `RC_STAGED_GPU_REFUSAL.children`/`is_open`
   (`blockers[0]`), `RC_EMBED_STAGE_HINT.children`, the embed radio's disabled state with the
   help "This pipeline has no embedder; nothing runs in Stage 4", and `RC_BTN_VALIDATE`'s
   `disabled` with the tooltip "Measure has no dry run (the CLI refuses --dry-run with --mode
   measure)". `_staged_gpu_capability` (`:261-284`) is deleted. `update_run_disabled`
   (`:2941-2970`) keeps reading only the alerts' `is_open`.
3. **Measure slot rules** (a callback on `RC_RADIO_CLI_MODE` alone): the input slot hidden,
   `--retry-failures` and `sample` disabled; the input value stays in the form.
4. **The reference requirement.** `reference_metadata_requirement` (`:319-381`) gains
   `cli_mode: str = "full"`. In measure mode the reference-columns half is skipped (the
   measure reference refusal is a launch-plan blocker), and the two-snapshot check runs **even
   when a table is picked**, as the CLI's does (`phenotypicCLI.py:3247-3250`), with a measure
   text that drops the "or pick a metadata table" remedy
   (`BOTH_METADATA_SNAPSHOTS_MEASURE_MESSAGE`). The console's own text, not the resolver's
   (PA4–PA5 amendment). Full mode is unchanged. `show_reference_metadata_requirement`
   (`:1962-1980`) gains `RC_RADIO_CLI_MODE`. `_pipeline_reference_columns` (`:287-294`) reads
   `pipeline_facts(path).reference_columns`, so a pipeline file is loaded once per version.
5. **The metadata re-check in measure mode** (simplify note). The seam's
   `recheck_metadata_selection(input_dir=values[1], ...)` (`:525`) and
   `refresh_metadata_preflight` (`:1882`) build the preflight against the hidden input folder.
   In measure mode both pass `input_dir=None`, so their fingerprints agree and no stale or
   missing input folder refuses a measure launch. Step 1 reads `build_metadata_preflight`'s
   handling of `None` first; if it cannot build a no-input preflight, stop 4.
6. **The launch seam** (`click_action`, `:2087+`). In place of `_staged_gpu_capability`
   (`:2127-2129`): `plan = launch_plan(...)` from the state; a blocker raises it; `validate`
   with `not plan.validate_allowed` raises the tooltip's text; when `not
   plan.gpu_section_visible`, `state = dataclasses.replace(state, gpu_slurm_args=(),
   gpu_shards=1)` **before** `_command_digest`, so the digest describes what was sent.
   `reference_metadata_requirement(..., cli_mode=state.cli_mode)`.
7. **The registry.** The three `registry.allocate(...)` calls (`:2156, 2268, 2362`) pass
   `cli_mode=state.cli_mode`; both local exit callbacks (`:2173-2178`, `:2280-2285`) pass
   `detail=` the last non-empty line of the run's output for a non-zero exit (stderr is
   merged into stdout, `_runner.py:226`). Read it with the runner's existing
   `snapshot_log(run_id, generation=..., tail=...)` (`_runner.py:369`), the buffer the log
   tail already shows, not a second file reader; if that buffer can lag the exit callback,
   read the tail of `handle.stdout_log_path` instead and say so in the commit. The banner
   (`:2711`) shows `measure` beside the execution mode.

- [ ] **Step 1: Write the failing tests.**

```python
def test_one_callback_writes_the_whole_plan(): ...                 # section, alert, hint, radio, Validate
def test_the_seam_refuses_a_racing_click_before_allocating(): ...  # a blocker, and no registry record
def test_the_seam_refuses_a_stale_validate_in_measure_mode(): ...
def test_hidden_gpu_tokens_are_never_sent_nor_digested(): ...      # argv and the record's command_digest
def test_the_input_slot_is_hidden_in_measure_and_its_value_kept(): ...
def test_measure_with_both_snapshots_is_refused_even_with_a_picked_table(tmp_path):
    assert reference_metadata_requirement(pipe, "/t.tsv", both_snapshots(tmp_path), cli_mode="measure") \
        == BOTH_METADATA_SNAPSHOTS_MEASURE_MESSAGE
def test_the_reference_alert_stays_closed_for_a_reference_pipeline_in_measure(): ...
def test_a_measure_launch_ignores_the_hidden_input_folder(tmp_path): ...   # (5)
def test_a_measure_launch_records_cli_mode(): ...
def test_a_failed_local_run_records_the_clis_last_line(): ...      # A5
```
- [ ] **Step 2: Run; they fail. Step 3: Implement.**
- [ ] **Step 4: Run** the three test files; all pass.
- [ ] **Step 5: Commit.**

### PB1–PB3 gate (once, after T4)

- **The affected surface, once**, at the PB3 SHA in a detached worktree (README gate shape):
  the test files that `grep -rlE --include='*.py'
  "run_console|_runs_registry|_slurm_observer|_cli_embed_stage|_cli_reference" tests` names
  (45 at `7d6c5aaa7`), minus `tests/e2e/` (PB4 T1's Playwright lane) and the three helper
  modules (`tests/_support/live_slurm.py`, `tests/_tiny_run.py`, `tests/unit/cli/conftest.py`),
  plus: `tests/unit/cli/test_cli_wait.py`, `tests/unit/cli/test_measure_pass_completion.py`,
  `tests/unit/cli/test_preflight_embed_stage.py`, `tests/unit/sdk_/test_run_state.py`,
  `tests/unit/sdk_/test_run_state_layering.py`, `tests/unit/ci/test_startup_imports.py`,
  `tests/unit/ci/test_deferred_imports.py`, and the new `test_launch_plan.py` and
  `test_gui_measure_argv.py`. That list includes `test_runs_registry_layout.py`,
  `test_private_package.py`, `test_measure_stage4.py`, `test_dvc_layout_guards.py`,
  `test_package_contents.py`, `test_cli_reference*.py`, `test_metadata_snapshot_suffix.py`
  and `test_gpu_detection_tree_wide.py`. It never pulls in every importer of
  `tests/unit/cli/conftest.py`. On Slurm, a small array.
- `uv run mypy src/phenotypic`: no new errors over the branch baseline.
- **Deep review** (`implementation-test-reviewer`, Opus) over PB1–PB3. Report:
  `pb1-pb3-review.md`.
