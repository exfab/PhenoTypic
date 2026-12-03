# PR B PB4 Task 1 (C22): ledgers, tutorial text and frames

**Branch:** `feat/gui-prb-stage4-measure`, worktree `.claude/worktrees/gui-prb`, content commit `bdd23a4a3`, from
`ba8f1d98c`. Nothing pushed.

## `FEATURES.md` (22 new `✅ shipping` rows, 2 edited)

All new rows sit after "Reference metadata required" in the Run console table. Each Test ref
names a test PR B added; `check_features_md.py --strict` resolves all 316 named refs.

| Row | Test ref |
|---|---|
| Embed-stage control | `test_state.py::test_gpu_and_inline_emit_the_flag` |
| Embed-stage Auto hint | `test_run_console_callbacks.py::test_one_callback_writes_the_whole_plan` |
| Embed-stage hint on a continuation | `test_launch_plan.py::test_the_hint_shows_adoption_on_a_pre_282_continuation` |
| GPU stages section visibility | `test_launch_plan.py::test_a_dino_only_pipeline_shows_the_section_on_slurm` |
| GPU section: U12 show rule | `test_launch_plan.py::test_a_u12_refusal_shows_the_section_so_its_profile_can_be_entered` |
| Hidden GPU tokens are never sent | `test_run_console_callbacks.py::test_hidden_gpu_tokens_are_never_sent_nor_digested` |
| Stage-4 refusals | `test_launch_plan.py::test_r2_is_a_blocker_in_both_modes` |
| R3 is full-mode only | `test_launch_plan.py::test_r3_is_never_a_blocker_in_measure` |
| CLI-mode radio | `test_form.py::test_the_cli_mode_radio_sits_beside_the_execution_mode` |
| Measure: argv carries only accepted flags | `test_state.py::test_the_measure_argv_carries_only_accepted_flags` |
| Measure: form slot rules | `test_run_console_callbacks.py::test_the_input_slot_is_hidden_in_measure_and_its_value_kept` |
| Measure: output without a run | `test_run_console_callbacks.py::test_a_measure_output_without_a_run_disables_run_with_the_message` |
| Measure: full-only controls refused, never dropped | `test_run_console_callbacks.py::test_the_seam_refuses_a_full_only_control_left_set_in_measure_mode` |
| Measure: reference-metadata pipelines refused | `test_launch_plan.py::test_measure_refuses_a_reference_pipeline_with_the_cli_text` |
| Measure: two metadata snapshots | `test_run_console_callbacks.py::test_the_seam_refuses_two_snapshots_with_the_measure_text` |
| Measure: metadata help and preflight | `test_run_console_callbacks.py::test_a_measure_preflight_needs_no_source_acknowledgement` |
| Measure: Validate disabled | `test_run_console_callbacks.py::test_the_seam_refuses_a_stale_validate_in_measure_mode` |
| Measure runs shown as "· measure" | `test_runs_registry.py::test_recent_runs_shows_measure_beside_the_execution_mode` |
| Measure: local exit mapping | `test_runs_registry.py::test_measure_exits_map_by_code_alone` |
| Exit detail line of a failed local run | `test_run_console_callbacks.py::test_a_failed_local_run_records_the_clis_last_line` |
| Observer reads a finished staged run through the waiter's verdict | `test_measure_pass_completion.py::test_the_gui_reads_a_clean_staged_measure_pass_complete` |
| U16 leftover is terminal | `test_slurm_observer.py::test_a_u16_leftover_is_terminal_failed_and_releases_the_output` |

Edited: "Unstageable GPU pipeline refusal" now covers R2, R3, U12 and the measure refusals (and
says the detector refusal is full-mode only); "Reference metadata required" no longer says the
CLI's `--mode measure` refusal "still applies" (the console now refuses it itself).

## `WORKFLOWS.md`

`run_local` names the Embed-stage control and hint, the Full / Measure radio and its slot
rules; `run_slurm` names the "GPU stages" section, Stage-4 refusals, SLURM measure and the
terminal U16 `failed`. No new workflow row.

## Tutorials

- `04_run_local.md`: form paragraph; new sections "Embed stage", "Measure mode" (form rules,
  the refusals, the six "cannot do" items, local exit mapping, frame `04_measure_mode.png`) and
  "What a failed run says" (exit detail); Recent Runs mode text. PR A paragraphs untouched.
- `05_run_slurm.md`: GPU row, Validate paragraph, new "GPU stages" (frame `02_gpu_stages.png`)
  and "Measure mode on SLURM" sections. PR A paragraphs untouched.
- No heading-anchor links: `conf.py` sets no `myst_heading_anchors`, so sections are
  referred to by name.

## Capture script

- New `--only WORKFLOW` (repeatable). It skips the standalone viewer and analysis captures. The
  14 `_capture_*` dispatch calls are each guarded by `_selected(...)`; `check_workflows_md.py`
  still reports 14 defined, 14 dispatched.
- `_frame_run_local_measure` (not `_capture_*`, which the workflow gate counts): binds the
  tutorial pipeline and the CLI's `results` output through the stores, sets CLI mode to
  Measure, waits (60 s) for Validate to disable, and saves `run_local/04_measure_mode.png`.
- `_frame_run_slurm_gpu_stages`: writes a DINO-only pipeline
  (`MeasureDinoEmbedding(size="small")`) to the dataset dir, binds it, waits for the GPU
  section, enters `partition=gpu` / `mem=32G`, and saves `run_slurm/02_gpu_stages.png` at a
  2000 px viewport so the hint ("Auto → gpu") and the section are both in frame. The pipeline
  file is deleted afterwards.
- The pipeline load behind the launch plan takes longer than the 8 s the neighbouring waits
  use (a first attempt timed out at 8 s with Validate mid-load), hence 60 s.

## Frames

Slurm `batch`, `--dataset-dir /tmp/phenotypic-tutorial`, `FONTCONFIG_FILE` from
`gate-results/guiplan/final-fix/fonts.conf` (PR A's recipe). Script and logs:
`/bigdata/exfab/anguy344/gate-results/guiplan/prb/c22/` (`capture.sbatch`, `capture-<job>.log`).

| Job | Result |
|---|---|
| 32688250 | Full capture. Failed at `browse` (the `_BROWSE_SETTLED_JS` 180 s wait timed out), before `run_local`. Not investigated: browse is outside PR B's frames. Its two regenerated PNGs were reverted |
| 32688604 | `--only run_local --only run_slurm`: 8 s Validate wait timed out |
| 32688647 | Same, with diagnostics (removed): the UI was in Measure and Validate was mid-load |
| 32688673 | Succeeded. Gpu frame was scrolled and cropped the hint |
| 32688765 | Succeeded. Viewport 1400 cut the GPU section |
| **32688783** | **Final.** exit 0, all six frames written |

Committed (6): `run_local/01_run_console_form.png`, `02_input_picker_modal.png`,
`03_recent_runs_panel.png`, new `04_measure_mode.png`; `run_slurm/01_slurm_mode.png`, new
`02_gpu_stages.png`. No other PNG is committed. Per the lead's brief this departs from the
skill's "commit the whole regenerated set"; `--only` means no other PNG was regenerated by the
final run.

**Inspection.** Each of the six was opened with the Read tool at the final SHA of the file:
- 01 form: CLI mode and Embed stage rows present, (none) pickers;
- 02 modal: path `/tmp/phenotypic-tutorial`;
- 03: as 01 (it was already identical to 01 in structure);
- 04 measure: Measure selected, input picker absent, Dry-run / Retry disabled, Embed stage
  disabled with "This pipeline has no embedder; nothing runs in Stage 4", measure metadata
  help, Validate disabled;
- slurm 01: new rows, `Source: /tmp/phenotypic-tutorial/plates`;
- slurm 02: `dino_embedding.pht-pipe.json`, hint "Auto → gpu", "GPU stages" section with the
  profile and the shards help "...in Stage 2 (detection) and Stage 4 (embedding)".

None shows a user name, `/rhome`, `/bigdata` or a worktree path; `strings` over the six PNGs
finds none of them either. All paths shown are `/tmp/phenotypic-tutorial`; the sidebar shows
the folder and file emoji.

Known blemish left alone: Recent Runs shows `results` as mode `unknown` (the CLI-launched run
has no GUI owner record), as on `main`.

## Gates

- `check_features_md.py --strict`: exit 0 (316 named-test refs, 331 shipping rows, 0 in progress).
- `check_workflows_md.py -v`: exit 0 (14 workflows, 14 capture functions, 14 dispatched).
- `ruff check scripts/capture_gui_tutorial_screenshots.py`: clean.

## Not done

- Plan Step 4 (Playwright run-console specs): not in this brief; not run.
- No docs build (`sphinx-build`): the pages were not rendered; image paths follow the existing
  `../../_static/gui_images/...` pattern.
- The full `browse` capture failure (32688250) is unexplained.
