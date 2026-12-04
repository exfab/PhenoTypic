# PR B simplify pass (C24, PB4 T3 step 1)

**Scope:** `git diff 54bf3e642..2559e9b0d -- src/ tests/`, the code PR B added or changed.
Quality only: no behaviour change. **Commit:** `c9f1ed1f5`.

## Changes

| # | Where | Change | Why it changes no behaviour |
|---|---|---|---|
| 1 | `_cli/_cli_embed_stage.py` | Deleted `stage4_unavailable_reason(config)` and inlined its one-line private twin `_stage4_unavailable_reason(mode)` into `_resolve_with_notes` | Dead since PB1: its only caller was the old body of `resolve_embed_stage_for_config`, which `decide_embed_stage` replaced. No caller in `src/`, `tests/` or `docs/source/` (grep, and at `54bf3e642` its one caller was that body). The note and refusal text, `Stage 4 in --mode {mode} is not available`, is byte-identical |
| 2 | `_gui/run_console/_state.py` | New `parse_gpu_slurm_lines(value)`, the one spelling of `_parse_key_value_lines(value, field_name="GPU-stage SLURM")`. Used by `state_from_controls`, the form sync (`sync_form_state`), the seam's hidden-text check (`_gpu_text_to_parse`) and the launch plan (`_gpu_slurm_given`) | The same call with the same field name at all four sites, so every parse and every error text is unchanged. It is a named wrapper, not a new normaliser (Revision 5, "No new token normaliser"). `_callbacks.py` and `_launch_plan.py` no longer import a private name across modules; the launch plan's import stays inside its function (lazy layering unchanged) |
| 3 | `_gui/run_console/_state.py` | `_EMBED_STAGES` and `_CLI_MODES` are `frozenset(get_args(...))` of the `EmbedStageChoice` and `CliMode` literals beside them | Same sets, one spelling per file. The registry's own `CliMode` was **not** merged into `_state`'s: `_state` does not import `shell._runs_registry` today, and adding it would change the import layering |
| 4 | `_gui/run_console/_callbacks.py` | `_metadata_preflight_children` renders both modes through one path; the per-mode descriptor lines move to `_metadata_descriptor_lines(report, measure=)` | The measure branch had re-spelled the Status, Ambient-metadata and warnings lines and the alert. Children, in order, are unchanged: full is Status, Source, Source inventory, Ambient metadata, (Descriptor with join keys, Compatibility), warnings; measure is Status (`MEASURE_PREFLIGHT_STATUS` when `pending`), Ambient metadata, (Descriptor), warnings. Same colour map |
| 5 | `_gui/run_console/_assets/run_console.css` | Layout polish (C22 frame note): `.run-console-mode-row` is a two-column grid (`max-content 1fr`), so "CLI mode" sits on its own labelled row with its radios, under "Mode"; its labels lose the bottom margin so they centre on the radios. `.run-console-flags-row` keeps the old flex rule | Pure CSS. The DOM is unchanged: both radios stay direct children of the mode row (`test_the_cli_mode_radio_sits_beside_the_execution_mode`), and no id or class changed. Checked by rendering the run console in headless Chromium at 1400 and 1000 px wide: two rows, "MODE ◉ Local ○ SLURM" and "CLI MODE ◉ Full ○ Measure". **No PNG regenerated**; `run_slurm/02_gpu_stages.png` still shows the old wrap until the next capture |

## Looked at, left as is

- **The interface table's names** (`EmbedStageFacts`, `decide_embed_stage`, `launch_plan`,
  `pipeline_facts`, `recorded_embed_stage`, `refuse_measuring_reference_pipeline`,
  `FinishedRunOutcome`, `RunRegistry.allocate`/`observe_local_exit`, the ids): untouched.
- **`_launch_plan._EMBED_STAGE_REQUESTS`** repeats `_state._EMBED_STAGES`. Sharing it would
  mean a module-level import of `_state` from the Dash-free plan, or importing the CLI's
  `EmbedStageRequest` at runtime; neither is worth the layering change.
- **`_exit_detail`'s `returncode == 0` guard** is redundant with `_error_exit_line` (J7,
  equivalent mutant), but it saves reading the log buffer on every clean exit. Kept.
- **`_holds_both_metadata_snapshots`** vs the full-mode `try` in
  `reference_metadata_requirement`: the full arm also returns `None` when one snapshot exists,
  so the two are not the same question. Kept apart.
- **`_cli_wait._ended_outcome`'s `fence` kwargs dict**: deliberate, so the waiter loop keeps
  the two-argument seams tests replace.
- **`stage4_supported`, `refuse_unstageable_embedders`, `resolve_embed_stage_for_config`**:
  still called (`_cli_preflight.py`, `test_cli_embed_stage.py`,
  `test_staged_controller_stage4.py`), and the unedited `test_cli_embed_stage.py` is PB1's
  proof that nothing else changed.
- **Tests**: no test edited. The mutation reports' conjuncts all live in code this pass did
  not restructure, except J31 (the form sync's parse), which now goes through
  `parse_gpu_slurm_lines` and stays pinned by
  `test_the_form_sync_parses_gpu_lines_as_the_seam_does` (passed below).
- **Removed `_staged_gpu_capability` / `show_staged_gpu_controls`**: no residue in `src/` or
  `tests/` (grep). Docstring references in `_cli_validation.py` already point at
  `_launch_plan._load_pipeline_facts`.

## Gate

Detached worktree `gate-worktrees/prb-simp-c9f1ed1f5` at `c9f1ed1f5`, full dev env
(`uv sync --group dev --group test-qt --group docs --extra gui --extra napari --extra tune
--extra topology`, job 32690423). `dirty=0` at start and end of both jobs.

- **Job 32690425** (`short`, 16 CPU, `-n 16`), every test file importing a changed module plus
  the three startup-import guards (list in
  `gate-results/guiplan/prb/simplify/gate-files.txt`):
  **`1058 passed, 3 skipped in 79.49s`**. No failure, so no known issue applied.
- **Job 32690426** (`-n 2`), `tests/integration/cli/test_gui_measure_argv.py`:
  **`16 passed, 6 warnings in 20.79s`**.

Logs: `/bigdata/exfab/anguy344/gate-results/guiplan/prb/simplify/`. Worktree removed by job
32690476.

**Lint and types:** `uv run ruff check --fix` on the four changed Python files: all checks
passed. `uv run mypy --no-incremental` on the same four: `Success: no issues found in 4 source
files`.
