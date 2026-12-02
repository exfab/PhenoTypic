# PR A final review: fixes (#283)

**Review:** `pr-a-final-review.md` (committed at `e31f2a601`). **Date:** 2026-12-02.
**Worktree:** `.claude/worktrees/gui-followups`, branch `feat/gui-dvc-followups`.

## Commits

| SHA | What |
|---|---|
| `c33ebf1a0` | I-1, Minors 5, 7, 8, 9: waiter line, `_measure_refused`, Cancel toast, Excel note, flow tests |
| `622435cc1` | I-3, Minors 1, 2, 3, 6: tutorials, `FEATURES.md`, `tracked_state.md` |
| `02f7f8448` | I-2, Minor 4: capture script and all 49 recaptured PNGs |
| `3c1a883da` | Spec §12 "PR A final review" table, PA4 step 4, §8; plan README Execution amendments; both HTMLs re-rendered |

## Finding by finding

| Finding | Fix | Pinned by |
|---|---|---|
| **I-1** | Exit stays `5`. `_report_outcome` passes `stale_failed=_stale_all_failed(output_dir, snapshot)` to `_unpublished_line`. The new arm sits after the "published proof" arm and before the cancelled and generic arms. It fires when `completion == "failed"`, `accepted > 0`, `failed == accepted` and `measurement_deliverable_exists(output_dir)` (the claim gate's own check). It prints "output has N failed image(s) and a master from an earlier run, so it cannot be read as finished; re-run with --retry-failures until an image verifies, or start over with --overwrite." The waiter's `--help`, its module docstring, `_cli/CLAUDE.md` (exit table and waiter bullet) and `dvc.md` (exit-5 list and exit table) list the line | `test_an_all_failed_restart_beside_an_old_master_exits_5_naming_the_real_remedy`: a once-published tree, `restart_and_fail_everything` (real `clear_machine_state` and failure journal), then `finish_slurm_generation_all_failed` (real `aggregate_measurements` and `_publish_run_completion_marker`). It asserts `_published` is `True`, `finished_run_outcome` is `(5, None)`, the line names the remedy, and the line contains neither "Re-run the same command", "published nothing" nor "finalizer failed" |
| **I-2** | Recaptured, not restored. See "Screenshots" | 49 frames read |
| **I-3** | `05_run_slurm.md` now says: with a verified image, Run submits a recompile job; it re-finalizes, so `measurements.{parquet,tsv}` are rewritten without curation; the labels are kept and re-applied at the next curation save; curate after it finishes. Only a complete or all-failed run submits nothing. `FEATURES.md`'s no-submission row now says "a no-op re-run of a complete or all-failed run, or a recompile that ran locally". No other page repeated the claim (`grep` for "submit nothing", "no job appears") | Docs |
| **Minor 1** | `CurationLabels._write_curated_mirror` | — |
| **Minor 2** | "a timeout, a stream error, or an unclassified code such as `1`" | — |
| **Minor 3** | The seven new Known-consumers rows cite by function name, as the observer rows do | — |
| **Minor 4** | `_seed_error_triage_labels` writes `write_tsv(full, measurements_tsv_path(...))` and unlinks a cached `measurements.csv` | The recapture ran it |
| **Minor 5** | `f"{run_id} is already {status_label(record.status, record.failed_images)}"` | `test_cancelling_a_finished_run_names_its_status_label` |
| **Minor 6** | "no measured rows (with `--metadata`, their metadata rows remain, flagged `QC_MetadataOnly`)" in `04_run_local.md`, `05_run_slurm.md`, `06_view_results.md` and `FEATURES.md` | — |
| **Minor 7** | One sentence in the README generator's TSV paragraph and in the DVC how-to: Excel opens a `.tsv` through its import dialog, not by double-click on every platform | README tests in the surface run |
| **Minor 8** | `_measure_refused` returns `bool \| None`. It reads the config's text and hands that to `from_json`, never the path. It returns `None` when the pipeline cannot be read or loaded, and the line then names both remedies ("could not be loaded to check"). This fails closed | `test_a_reference_metadata_pipeline_under_a_deep_output_gets_the_restart_remedy` (config path ≥ 256 characters); `test_an_unloadable_pipeline_names_both_remedies[unparseable, missing]` |
| **Minor 9** | Two flow tests, with the existing fakes | `test_a_relaunch_that_fixes_the_last_image_reads_complete_everywhere` (registry: a new generation claimed into a confirmed output, `b` verified, re-finalized, run proof, exit `0`. Result: `complete`, `failed_images None`, `status_label` "complete", owner record's N `None`, the real `OutputRoot` badge "Current"). `test_a_slurm_relaunch_that_submits_a_recompile_reads_complete_with_failures` (observer: the first generation lands `complete_with_failures`. The relaunch passes `allocate`, gets a `recompile`-mode fence, its finalizer republishes the proof under its generation and closes the fence as the finalizer. Result: the relaunch record is `complete_with_failures`, N 1) |

`restart_and_fail_everything` moved from `test_run_finished_with_failures.py` into
`tests/_output_layout.py`, so the verdict tests and the waiter test share one builder.

## Screenshots (I-2): recaptured

- **Path:** recaptured. Slurm job **32654001** (`batch`, 8 CPU, 32 GB, 10 min 43 s, exit 0)
  ran `capture_gui_tutorial_screenshots.py --dataset-dir /tmp/phenotypic-tutorial`. Script:
  `gate-results/guiplan/final-fix/capture.sbatch`.
- **Root:** `main`'s frames (`b5ae7cec8`) carry `/Users/alex/.codex/worktrees/...`, and the
  review's frames carry the HPCC worktree path. The new `--dataset-dir` option builds, runs
  and serves the fixture from the path as given, never resolved. The default is unchanged,
  for CI.
- **Icons:** the sidebar's folder and file icons are emoji (`shell/_sidebar.py:387, 404`).
  The capture node has no emoji font: `fc-list` lists none. The job set `FONTCONFIG_FILE` to
  a config that adds Noto Color Emoji 2.057
  (`gate-results/guiplan/final-fix/fonts/NotoColorEmoji.ttf`, sha256 `15671215…cc44`, from
  `googlefonts/noto-emoji` `2D/fonts/`). Nothing in the repository depends on it.
- **Browse spinner:** `_BROWSE_SETTLED_JS` is now a fatal `wait_for_function` (180 s). It
  waits until every filmstrip item has a loaded thumbnail, the loading overlay is hidden, and
  the viewport has a canvas. Before, it waited best-effort for one thumbnail and a canvas
  element.
- **Scatter 05 (and 02):** each now waits for `_SCATTER_HAS_POINTS_JS` after the roles are
  bound. The empty plot was the shot taken before the round trip replaced the default
  capture-order axis. The cause was the capture script, not PR A or `main`.
- **Collapsed plate (view_results/03):** the shot scrolls the Details toggle to about
  y = 620, so the plate stays above the table's first rows.
- **Read:** all **49** regenerated PNGs, every one, compared with `b5ae7cec8` wherever a frame
  looked different. Every frame that shows a path shows `/tmp/phenotypic-tutorial`. No frame
  shows `anguy344`, `/rhome`, `/bigdata` or a worktree path: setup, file_explorer,
  run_local, run_slurm, view_results, scatter and analysis show paths. The sidebar shows
  📁/📄 icons and `pipeline.pht-pipe.json`. Browse 02 shows the plate with three thumbnails
  "Ready". Scatter 01, 02 and 05 show the faceted Solidity × Circularity plot. view_results/03
  shows the plate, its Layers panel and the table.
- **Not regressions, left as they are:**
  - The table's "Aa" case toggles look empty at thumbnail scale. A 4× crop shows the same
    faint "Aa" in both the new frame and `main`'s.
  - Two frames are unpainted at `main` too. They are recorded in spec §8:
    - `view_results/06_colony_camera.png` shows empty Colony tiles;
    - `browse/02_viewer.png` has no OpenSeadragon zoom buttons, which hide when the pointer
      is not over the viewer.
- Gates: `check_workflows_md.py -v` exit 0 ("14 workflows, 14 capture functions, 14
  dispatched"); `check_features_md.py --strict` exit 0 ("309 shipping of 490 rows").

## Tests

All on Slurm (`batch`), `env QT_QPA_PLATFORM=offscreen uv run pytest -q --no-header -p
no:randomly -o addopts= -m "not slow" -n <cpus> -rfE`, logs under
`/bigdata/exfab/anguy344/gate-results/guiplan/final-fix/`.

| Job | Scope | Summary |
|---|---|---|
| 32653694 (red, before the fixes) | the 6 new tests + `test_run_finished_with_failures.py` | `5 failed, 31 passed`. Failing: `test_cancelling_a_finished_run_names_its_status_label` ("out is already complete_with_failures"), `test_an_all_failed_restart_beside_an_old_master_exits_5_naming_the_real_remedy` (the generic "published nothing … finalizer" line), `test_a_reference_metadata_pipeline_under_a_deep_output_gets_the_restart_remedy` (the `--mode measure` remedy), `test_an_unloadable_pipeline_names_both_remedies[missing, unparseable]` (the `--mode measure` remedy only). The two flow tests passed red: they pin existing behaviour |
| 32654021 (green, touched files) | `test_cli_wait.py`, `test_run_console_callbacks.py`, `test_slurm_observer.py`, `test_runs_registry.py`, `test_capture_tutorial_script.py`, `test_run_finished_with_failures.py`, five `test_readme_*.py` | `2 failed, 454 passed in 180.41s`. The two are `known-issues.md`'s: `test_immediate_local_exit_terminalizes_allocated_generation` (10 s timing) and `test_run_app_owns_one_startable_observer_lifecycle` (atexit order). Both pass in the surface run below |
| 32654471 (surface, GUI half, HEAD `02f7f8448`, `dirty=0`) | 54 files: every `tests/{gui,unit/gui,integration/gui}` importer of `_cli_wait`/`finished_run_outcome`, `run_console._callbacks`, the README generator or `tests/_output_layout`, plus the hub startup-import guard | **`938 passed, 2 xfailed, 8 warnings in 102.38s`** |
| 32654472 (surface, the rest, `dirty=0`) | 27 files: the same importer rule outside the GUI, plus `tests/unit/ci/test_startup_imports.py` and `test_deferred_imports.py` | **`985 passed, 2 skipped in 206.70s`** |
| 32654473 (gates) | ledger gates; `uv run mypy src/phenotypic` | both ledger gates exit 0; mypy `Found 487 errors in 159 files`, **none in `_cli_wait.py`, `run_console/_callbacks.py` or `_cli_readme_generator.py`** (the only source files changed) |

The surface list is `gate-results/guiplan/final-fix/surface.txt`, derived with `grep -rl`
over `tests/`. `tests/e2e` (not in `testpaths`, `PLAYWRIGHT=1`) was not run. Its three
importers of `tests/_output_layout.py` use helpers this change did not touch, because the
change only adds `restart_and_fail_everything`.

## Mutation check

Slurm job **32654247** (`batch`, 16 CPU, 17 min) ran in the detached worktree
`gate-worktrees/fixprA-622435cc1` at `622435cc1` after a full `uv sync`. The harness is
`gate-results/guiplan/final-fix/mutate.py`. It works like this:

- It refuses a red baseline or a dirty tree.
- Each mutant replaces one snippet, which must occur exactly once, and runs the test file.
- It then restores the file from the bytes saved under `mutant-backups/` and checks the sha256.

Baseline: `138 passed`. `dirty=0` at start and end.

| Mutant | Change | Killed by | Restored |
|---|---|---|---|
| M1 | delete the I-1 arm in `_unpublished_line` | `test_an_all_failed_restart_beside_an_old_master_exits_5_naming_the_real_remedy` | sha ok |
| M2 | delete `measurement_deliverable_exists` in `_stale_all_failed` | `test_a_cancelled_slurm_then_local_all_failed_run_waiter_binds_the_stale_fence` | sha ok |
| M3 | delete the `failed == accepted` conjunct | `test_the_variant_needs_a_published_proof` | sha ok |
| M4 | reintroduce `from_json(<path>)` in `_measure_refused` | `test_a_reference_metadata_pipeline_under_a_deep_output_gets_the_restart_remedy` | sha ok |
| M5 | fail open (`return False` in the `except`) | `test_an_unloadable_pipeline_names_both_remedies` (both cases) | sha ok |
| M6 | the raw status in the Cancel toast | `test_cancelling_a_finished_run_names_its_status_label` | sha ok |

**ALL KILLED.** The `afterany` cleanup job 32654248 (`batch`, 1 h) removes the worktree.
