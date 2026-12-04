# PB2 · One launch plan: visibility, the Auto hint and every pre-launch refusal

**Spec:** PB2, PB3, PB5's static refusals (as amended in §12, "PR B plan review")

Anchors re-found by name at `7d6c5aaa7`.

---

**Goal:** One Dash-free, pure function answers every question the form asks before a launch:
the stage, the Auto hint, whether the GPU section and the embed control show, what blocks Run,
and whether Validate is allowed. One callback writes all of it (PB3 T4), and the launch seam
asks the same function.

**Depends on:** PB1 T1 (same lane). **Wave 1, lane L1.** It replaces the planned
`_gpu_section_visible`, `embed_stage_hint` and `_launch_refusal`, and PR A's
`_staged_gpu_capability` (`run_console/_callbacks.py:261-284`); the old PB1 T2 and PB2 T1 are
this one task (old clusters C17 and C18 are one).

### Task 1: `launch_plan`, the recorded-stage reader, the reference message (L1, C17)

**Files:**
- Create: `src/phenotypic/_gui/run_console/_launch_plan.py`. Dash-free: it imports no `dash`
  and no `_callbacks`; `_cli` imports sit inside the functions that use them (lazy entry
  points, root `CLAUDE.md` Gotchas).
- Modify: `src/phenotypic/sdk_/_run_state.py` and `sdk_/__init__.py`: `recorded_embed_stage`
  and `RecordedEmbedStage`, built on `_read_state_config` (`_run_state.py:138-163`, plain JSON,
  no event-log replay). Never `load_processing_state` (`_cli_state_management.py:249`), which
  migrates legacy files and replays the event log. The key string `"embed_stage"` moves here
  as `EMBED_STAGE_CONFIG_KEY`, and `_cli_embed_stage.EMBED_STAGE_CONFIG_KEY` (`:83`) imports
  it (`sdk_` never imports `_cli`; the reverse is allowed).
- Modify: `docs/source/contrib_guide/tracked_state.md`, Known consumers (`:495+`): a row for
  `recorded_embed_stage` (reads the `config` block's `embed_stage`; no depth; decides the U12
  adoption and R3 in the run console's launch plan), in the same commit.
- Modify: `src/phenotypic/_cli/_cli_reference.py` and `src/phenotypic/phenotypicCLI.py`: move
  **only** the message function `_refuse_measuring_reference_pipeline` (`phenotypicCLI.py:764-781`)
  into `_cli_reference.py` as the public `refuse_measuring_reference_pipeline(paths)`;
  `phenotypicCLI.py` imports it at its one call site (`:3169-3171`).
  `_reference_operation_paths_for` (`:742-761`) stays where it is. No `tests/` file names
  either helper (grep at `7d6c5aaa7`), so no re-export is left behind.
- Test (new): `tests/unit/gui/run_console/test_launch_plan.py`; `tests/unit/sdk_/test_run_state.py`
  (the reader); `tests/unit/cli/test_cli_reference.py` (the moved message, one assertion).

**Interfaces** (cross-lane; the names are fixed here):
- Consumes: PB1 T1's `embed_stage_facts`, `decide_embed_stage`; `find_gpu_detectors` and
  `UnstageableGpuDetectorError` (`_cli/_cli_validation.py:370, 169`);
  `load_pipeline_or_none` (`_cli_embed_stage.py:485`), **without** `submitted_sha256=`;
  `reference_operation_paths(pipeline, "measure")` (`_cli_reference.py:269`);
  `_output_holds_a_run` (`shell/_runs_registry.py:248`); `_parse_key_value_lines`
  (`run_console/_state.py:331`) with `field_name="GPU-stage SLURM"`;
  `resolve_processing_state_path` (`sdk_/_io_constants.py:1507`).
- Produces:
  - `RecordedEmbedStage(NamedTuple)`: `stage: str | None` (`None`: a state written before
    #282, which the CLI reads as `inline`).
  - `recorded_embed_stage(output_dir: Path) -> RecordedEmbedStage | None`: `None` when the
    output holds no readable `processing_state.json`, so the launch is not a continuation.
  - `refuse_measuring_reference_pipeline(paths: Sequence[str]) -> NoReturn` in
    `_cli_reference.py`, raising the CLI's `click.UsageError`, text unchanged.
  - `PipelineFacts(NamedTuple)`: `embed: EmbedStageFacts`, `gpu_detector_refusal: str | None`,
    `measure_reference_paths: tuple[str, ...]`,
    `reference_columns: tuple[tuple[str, tuple[str, ...]], ...]`.
  - `pipeline_facts(path_value: object) -> PipelineFacts | None`: stats the file and calls an
    `lru_cache(maxsize=8)` keyed on `(path, st_mtime_ns, st_size)`, which loads the pipeline
    **once** per file version and caches only the frozen facts. `None` for no path, an
    unreadable file or a pipeline that does not load (the CLI's validation reports those).
  - `LaunchPlan(NamedTuple)`: `stage: EmbedStage | None`, `hint: str`,
    `gpu_section_visible: bool`, `embed_control_enabled: bool`, `blockers: tuple[str, ...]`,
    `validate_allowed: bool`.
  - `launch_plan(*, pipeline_path: object, cli_mode: object, exec_mode: object, embed_stage: object, gpu_slurm_text: object, output_dir: Path | None) -> LaunchPlan`.
    `output_dir` is already resolved inside the sandbox by the caller
    (`_sandboxed_output_dir`, `_callbacks.py:297`), because the form store is
    client-writable. The recorded stage is cached the same way, keyed on the stat of
    `resolve_processing_state_path(output_dir)`.

**The rules** (`launch_plan`):
- `embed_control_enabled`: the pipeline has an in-scope embedder.
- `validate_allowed`: `cli_mode == "full"`.
- `gpu_section_visible`: `exec_mode == "slurm"` and either `cli_mode == "full"` and
  `facts.embed.has_gpu_detector` (today's rule, Stage 2), or
  `decide_embed_stage(..., gpu_slurm_given=True, continuing=False).stage == "gpu"` (a
  `UsageError` there counts as hidden; the refusal itself comes from the call below).
- `gpu_slurm_given`: the section is visible **and** `_parse_key_value_lines(gpu_slurm_text,
  field_name="GPU-stage SLURM")` is non-empty. A `ValueError` counts as not given; the
  seam's `state_from_controls` reports the same text at launch, as it does today. So the CLI
  never counts a GPU profile the user cannot see (I10).
- `stage`, `hint`: `decide_embed_stage(facts.embed, embed_stage, mode=cli_mode,
  is_slurm=exec_mode == "slurm", gpu_slurm_given=..., recorded=..., continuing=...)` with
  `continuing = cli_mode == "full" and recorded is not None` (spec PB3 [call]: the console
  has no `--restart` or `--overwrite`; measure is never a continuation, §3.4). Under `auto`
  the hint is `"Auto → <stage>"`, then the notes and the adoption note; otherwise the notes
  alone, or `""`.
- `blockers`, in the CLI's order, each a complete display line:
  - full: `gpu_detector_refusal`; then the decision's `UsageError` (R2, the gate, R3, U12);
  - measure: the output (`None`, missing, or not `_output_holds_a_run`) →
    `"Measure re-measures an existing output; choose a folder a previous run wrote"`;
    `measure_reference_paths` → `refuse_measuring_reference_pipeline`'s message; the
    decision's `UsageError` (R2). The unstageable-`GpuDetector` refusal is never a measure
    blocker (`uses_staged_gpu_strategy` returns `False` for measure,
    `_cli_execution_strategies.py:1549-1552`).

  A pipeline refusal reads `"This pipeline cannot be run: <the CLI's message>"`, the alert's
  existing prefix; the output line stands alone. The alert shows `blockers[0]`, as the CLI
  would stop at the first.

  The two-snapshot refusal is **not** here: it stays in `reference_metadata_requirement` for
  every mode (PB3 T4).

- [ ] **Step 1: Write the failing tests** (`test_launch_plan.py`; fixtures are pipelines
  saved with `ImagePipeline.to_json` and trees built with the real writers).

```python
def test_a_dino_only_pipeline_shows_the_section_on_slurm(dino_file):
    assert launch_plan(**form(dino_file, exec_mode="slurm")).gpu_section_visible
def test_a_cpu_pinned_dino_pipeline_hides_it(dino_cpu_file): ...
def test_local_never_shows_it(dino_file): ...
def test_a_gpu_detector_alone_shows_it_in_full_and_not_in_measure(detector_file, finished_run): ...  # the only test of the rule's cli_mode half (simplify 11)

def test_hidden_tokens_never_count_as_a_profile(dino_cpu_file):                 # I10
    plan = launch_plan(**form(dino_cpu_file, exec_mode="slurm", gpu_slurm_text="partition=exfab"))
    assert not plan.gpu_section_visible and plan.stage == "inline"

def test_the_hint_shows_adoption_on_a_pre_282_continuation(dino_file, continuation_recorded):   # I9
    out = continuation_recorded(None)
    plan = launch_plan(**form(dino_file, exec_mode="slurm", gpu_slurm_text="partition=exfab", output_dir=out))
    assert plan.hint.startswith("Auto → inline") and "this run was started with --embed-stage inline" in plan.hint

def test_a_gpu_continuation_of_a_detector_pipeline_is_not_refused(detector_pinned_dino_file, continuation_recorded):  # A1
    # a GpuDetector + a CPU-pinned DINO: auto resolves inline, so adoption's profile rule decides
    plan = launch_plan(**form(detector_pinned_dino_file, exec_mode="slurm", gpu_slurm_text="", output_dir=continuation_recorded("gpu")))
    assert plan.blockers == () and plan.stage == "gpu"

def test_r2_is_a_blocker_in_both_modes(dino_cpu_file, finished_run): ...        # "pinned to device='cpu'"
def test_r3_is_a_blocker_on_a_full_continuation(dino_file, continuation_recorded):
    assert "this run was started with --embed-stage gpu" in launch_plan(**form(dino_file, embed_stage="inline",
                                                                       output_dir=continuation_recorded("gpu"))).blockers[0]
def test_r3_is_never_a_blocker_in_measure(dino_file, continuation_recorded): ...
def test_the_unstageable_detector_refusal_is_full_only(nested_domain_detector_file, finished_run): ...
@pytest.mark.parametrize("output", ["none", "missing", "empty"])               # one test (simplify 11)
def test_measure_without_a_run_is_blocked(dino_file, tmp_path, output):
    out = {"none": None, "missing": tmp_path / "new", "empty": empty_dir(tmp_path)}[output]
    assert launch_plan(**form(dino_file, cli_mode="measure", output_dir=out)).blockers[0].startswith("Measure re-measures")
def test_measure_refuses_a_reference_pipeline_with_the_cli_text(reference_file, finished_run):
    assert "--mode measure cannot re-measure a pipeline that reads reference metadata" in \
        launch_plan(**form(reference_file, cli_mode="measure", output_dir=finished_run)).blockers[0]
def test_validate_is_allowed_only_in_full(): ...
def test_an_unreadable_pipeline_has_no_pipeline_blockers(tmp_path): ...
def test_the_pipeline_is_loaded_once_per_file_version(dino_file, monkeypatch):  # one load, cached facts
    spy = count_calls(monkeypatch, "phenotypic._cli._cli_embed_stage.load_pipeline_or_none")
    for mode in ("local", "slurm"): launch_plan(**form(dino_file, exec_mode=mode))
    assert spy.count == 1
    touch(dino_file); launch_plan(**form(dino_file)); assert spy.count == 2

def test_recorded_embed_stage_reads_the_config_block(tmp_path): ...            # sdk_ test_run_state.py:
    # None with no state; RecordedEmbedStage(None) for a pre-#282 state; ("gpu") when recorded;
    # and it never calls load_processing_state (monkeypatched to raise)
```
- [ ] **Step 2: Run; they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `$PT tests/unit/gui/run_console/test_launch_plan.py
  tests/unit/sdk_/test_run_state.py tests/unit/sdk_/test_run_state_layering.py
  tests/unit/cli/test_cli_reference.py tests/unit/ci/test_startup_imports.py
  tests/unit/gui/shell/test_hub_startup_imports.py`; all pass.
- [ ] **Step 5: Commit.**
