# PB1 · One embed-stage decision; the `--embed-stage` control

**Spec:** PB1, PB2 (as amended in §12, "PR B plan review"); review I9, I10

Anchors re-found by name at `7d6c5aaa7`.

---

**Goal:** One public function decides where a run embeds, and the CLI and the GUI both call
it. The form carries the control that feeds it.

**Depends on:** PB0. **Wave 1:** T1 is lane **L1**, T2 is lane **L2**; they share no file.

### Task 1: `decide_embed_stage` (L1, C17)

**Files:**
- Modify: `src/phenotypic/_cli/_cli_embed_stage.py`:
  - add `EmbedderFact`, `EmbedStageFacts`, `embed_stage_facts` and `decide_embed_stage`
    (below);
  - re-express `_cpu_pinned_key` (`:109`), `_unstageable_embedder` (`:124`) and the body of
    `refuse_unstageable_embedders` (`:190-226`) over the facts. The public
    `refuse_unstageable_embedders(pipeline, requested, resolved)` and
    `resolve_embed_stage_for_config(config, pipeline)` (`:392-470`) keep their signatures and
    their output, as wrappers over the same steps;
  - delete `has_slurm_gpu_profile` (`:350-360`). Its one caller is the adoption site below,
    and `decide_embed_stage` owns that rule now.
- Modify: `src/phenotypic/phenotypicCLI.py`:
  - `_resolve_embed_stage` (`:902-942`, called `:3359`) calls `decide_embed_stage(...,
    recorded=None, continuing=False)` and prints its `notes`. The pipeline load
    (`load_pipeline_or_none(..., submitted_sha256=...)`, `:930-935`) and
    `config.staged_pipeline` are unchanged.
  - The resume block's adoption (`:3409-3427`) calls `decide_embed_stage(...,
    recorded=resume_state.config.get(EMBED_STAGE_CONFIG_KEY), continuing=True)` and prints only
    its `adopted_note`. Its facts come from the pipeline `has_slurm_gpu_profile` loaded
    (`config.staged_pipeline`, else `load_pipeline_or_none(config.pipeline_json)`), so the
    decision is unchanged.
  - Both calls keep their place, so R1/R2 stay above `_refuse_live_slurm_run` (`:3368`) and
    R3/U12 stay inside `if config.resume:` (`:3371`). `test_cli_preflight_ordering.py`
    pins that order.
- Test: `tests/unit/cli/test_cli_embed_stage.py`.

**Interfaces** (cross-lane; the names are fixed here):
- Consumes: `resolve_embed_stage` (`:132-174`), `refuse_embed_stage_for_process` (`:177`),
  `adopt_recorded_embed_stage` (`:284-347`), `stage4_supported`'s rule (`:363-382`: Stage 4
  runs in `full` and `measure`), `find_gpu_detectors` (through `_has_gpu_detector`, `:473`).
- Produces:
  - `EmbedderFact(NamedTuple)`: `key: str`, `cls: str`, `cpu_pinned: bool`, `stage4: bool`.
  - `EmbedStageFacts(NamedTuple)`: `embedders: tuple[EmbedderFact, ...]` (root `meas`, in
    order, as `pipeline_embedders`), `has_gpu_detector: bool`. Frozen, so the GUI caches it
    (PB2) instead of a mutable `ImagePipeline`.
  - `embed_stage_facts(pipeline: ImagePipeline | None) -> EmbedStageFacts`. `None` gives no
    embedders and no detector, which resolves `inline` with no note, as
    `resolve_embed_stage_for_config(config, None)` does today.
  - `EmbedStageDecision(NamedTuple)`: `stage: EmbedStage`, `notes: tuple[str, ...]` (U9, O3,
    O5 and the gate's note, verbatim), `adopted_note: str | None` (U12's).
  - `decide_embed_stage(facts: EmbedStageFacts, requested: EmbedStageRequest, *, mode: RunMode, is_slurm: bool, gpu_slurm_given: bool, recorded: str | None, continuing: bool) -> EmbedStageDecision`.
    `RunMode` is `_cli_preflight.RunMode`, not the registry's. In the CLI's order:
    1. R1 (`refuse_embed_stage_for_process`);
    2. resolution, with the Stage-4 gate and the notes of `resolve_embed_stage_for_config`;
    3. R2;
    4. when `continuing`: `adopt_recorded_embed_stage(recorded, requested, stage,
       is_slurm=is_slurm, stage4_available=mode in ("full", "measure"),
       gpu_profile=not is_slurm or gpu_slurm_given or facts.has_gpu_detector)`. This is the
       CLI's GPU-profile rule (`has_slurm_gpu_profile`): a `GpuDetector` counts in any mode.

    Raises `click.UsageError` with the CLI's own message for R1, the gate, R2, R3 and U12.

- [ ] **Step 1: Write the failing tests.**

```python
# The existing table (test_cli_embed_stage.py:39-56) becomes a module constant; both tests use it.
@pytest.mark.parametrize(RESOLUTION_FIELDS, RESOLUTION_TABLE)
def test_resolution_table(...): ...                                   # unchanged body

@pytest.mark.parametrize(RESOLUTION_FIELDS, RESOLUTION_TABLE)
def test_the_decision_resolves_as_the_table(requested, mode, slurm, detector, gpu_slurm, embedders, cpu_pinned, expected):
    facts = EmbedStageFacts(embedders=(EmbedderFact("emb", "MeasureDinoEmbedding", cpu_pinned, True),) if embedders else (),
                            has_gpu_detector=detector)
    got = decide_embed_stage(facts, requested, mode=mode, is_slurm=slurm, gpu_slurm_given=gpu_slurm,
                             recorded=None, continuing=False)
    assert got.stage == expected

def test_a_gpu_continuation_of_a_detector_pipeline_needs_no_gpu_slurm():      # altitude A1
    facts = EmbedStageFacts(embedders=(EmbedderFact("dino", "MeasureDinoEmbedding", False, True),), has_gpu_detector=True)
    got = decide_embed_stage(facts, "auto", mode="full", is_slurm=True, gpu_slurm_given=False,
                             recorded="gpu", continuing=True)
    assert got.stage == "gpu"

def test_u12_still_refuses_a_gpu_continuation_with_no_profile_at_all():
    facts = EmbedStageFacts(embedders=(EmbedderFact("dino", "MeasureDinoEmbedding", False, True),), has_gpu_detector=False)
    with pytest.raises(click.UsageError, match="re-run with the run's --gpu-slurm options"):
        decide_embed_stage(facts, "auto", mode="full", is_slurm=True, gpu_slurm_given=False, recorded="gpu", continuing=True)

def test_the_adoption_note_is_separate_from_the_resolution_notes():          # the CLI prints them at two sites
    got = decide_embed_stage(dino_facts(), "auto", mode="full", is_slurm=True, gpu_slurm_given=True,
                             recorded=None, continuing=True)
    assert got.stage == "inline" and got.adopted_note.startswith("this run was started with --embed-stage inline")

def test_the_cli_adopts_a_gpu_detector_continuation_without_gpu_slurm(tmp_path, ...):
    # CliRunner, a full SLURM continuation recorded gpu, a FakeGpuDetector+DINO pipeline
    # (tests._fakes.register_fake_gpu), no --gpu-slurm: not exit 2. A regression pin for the
    # refactor: it passes before the change too.
```

Not written (simplify findings 2, 11): a pipeline-vs-config equivalence test (the table now
drives both), a separate "measure ignores a detector alone" test (table row 6), and a second
copy of the verbatim CPU-pin note (pinned at `test_cli_embed_stage.py:97`).
- [ ] **Step 2: Run; the new ones fail.**
- [ ] **Step 3: Implement.** Every existing test in the file stays green **unedited**,
  apart from the table's move into a constant.
- [ ] **Step 4: Run** `$PT tests/unit/cli/test_cli_embed_stage.py
  tests/unit/cli/test_preflight_embed_stage.py tests/unit/cli/test_cli_preflight_ordering.py`;
  all pass.
- [ ] **Step 5: Commit.**

### Task 2: the `embed_stage` field, argv and form chrome (L2, C18)

**Files:**
- Modify: `src/phenotypic/_gui/run_console/_state.py`:
  - `RunConsoleState.embed_stage` (`:70-113`);
  - `run_state_to_json` (`:121-148`) **omits a field at its default** (`embed_stage="auto"`,
    and PB3 T1's `cli_mode="full"`), so the command digest (`_callbacks.py:_command_digest`,
    which hashes this JSON) and every saved preset of a current launch are unchanged, as spec
    PB1 promises;
  - `run_state_from_json` (`:151-196`) reads it tolerantly;
  - `to_argv` (`:515-610`);
  - `state_from_controls` (`:364-512`) gains `embed_stage: object = "auto"` (and PB3 T1's
    `cli_mode`), keyword-only with defaults, so `_callbacks.py` keeps working until PB3 T4;
  - the `gpu_shards` docstring (`:100`, "whole-GPU Stage-2 shard tasks") names Stage 2 and
    Stage 4.
- Modify: `_ids.py` (`RC_RADIO_EMBED_STAGE = "rc-radio-embed-stage"`,
  `RC_EMBED_STAGE_HINT = "rc-embed-stage-hint"`, beside `RC_STAGED_GPU_*` at `:138-145`, and
  their rows in the exported-names list at `:296-317`); the comments at `:136-137` (the
  section is shown when the CLI would use a GPU stage, not only for a `GpuDetector`) and
  `:143-144` (the alert carries every launch-plan refusal).
- Modify: `_form.py`: the radio and the hint slot in the always-visible options beside
  `--retry-failures`; the section header "Staged GPU detection" (`:518`) becomes "GPU
  stages"; the shards help "One resident model per whole-GPU shard." (`:560`) covers Stage 2
  and Stage 4.
- Test: `tests/unit/gui/run_console/test_state.py`, `test_form.py`.

**Interfaces** (cross-lane):
- Produces:
  - `RunConsoleState.embed_stage: Literal["auto", "gpu", "inline"] = "auto"`;
  - `to_argv` emits `--embed-stage <v>` only when `v != "auto"`;
  - `state_from_controls(..., embed_stage: object = "auto", cli_mode: object = "full")`;
  - `ids.RC_RADIO_EMBED_STAGE`, `ids.RC_EMBED_STAGE_HINT`.
- No `gpu_section_shown` field (spec PB2, amended): PB3 T4's seam drops hidden GPU flags with
  `dataclasses.replace`, and `_slurm.py:_build_subprocess_argv` (`:234-247`) is untouched.

- [ ] **Step 1: Write the failing tests.**

```python
def test_auto_emits_no_flag(): assert "--embed-stage" not in to_argv(state(embed_stage="auto"))
def test_gpu_and_inline_emit_the_flag(): assert to_argv(state(embed_stage="gpu"))[-2:] == ["--embed-stage", "gpu"]
def test_an_old_preset_loads_as_auto(): assert run_state_from_json(OLD_PRESET).embed_stage == "auto"

def test_defaults_leave_the_json_and_the_digest_unchanged():                   # reuse 14
    s = state()                                                                 # embed_stage/cli_mode at defaults
    assert run_state_to_json(s) == PRE_PR_B_JSON                                # the dict main writes today, literal
    assert "embed_stage" in run_state_to_json(replace(s, embed_stage="gpu"))

def test_the_section_header_and_the_shards_help_name_both_stages():
    html = render_form()
    assert "GPU stages" in html and "Staged GPU detection" not in html
```
- [ ] **Step 2: Run; they fail. Step 3: Implement. Step 4: Run the two files; all pass. Step 5: Commit.**
