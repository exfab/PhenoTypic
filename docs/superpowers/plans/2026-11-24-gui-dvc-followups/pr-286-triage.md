# PR #286 triage plan

The fixes in sections B and C address the three checks that failed at `853bc5bf764858d49eb27dce100845290d616e9d`. The five application fixes landed in `64bc246ca` and received follow-up changes. Both Linux `cli-packaging` jobs had the same 13 inherited fixture failures. The screenshot smoke job timed out after a Browse HTTP 422 that a duplicate-request race reproduced locally. [PR #286](https://github.com/exfab/PhenoTypic/pull/286)

## A. Landed application fixes and regression tests

| Priority and area | Files and interfaces | Regression gate |
| --- | --- | --- |
| P1 · SLURM fence retirement | `_cli_staged_orchestration.py`, `_fence_retirement_candidate`, `retire_dead_lifecycle_fence`, CLI reset guard | Verify the exact generation and ledger whose scheduler checks passed. Close it under the lifecycle lock. Tests replace ordinary and staged generations during the scheduler query, add a job to the same generation, and verify that CLI `--restart` and `--overwrite` stop before clearing a replacement fence. |
| P2 · Finalizer drain | `_slurm_observer.py`, `SlurmLifecycleObserver` | A finalizer-owned close reconciles while jobs drain. Poll a finished-with-failures run once with its finalizer still running and again after completion. Check both the terminal status and failed-image count. |
| P2 · Tutorial dataset ownership | `capture_gui_tutorial_screenshots.py`, `build_tutorial_dataset` | Initialize empty destinations. Reuse a marked fixture or a verified legacy fixture. Test empty initialization, legacy reuse, and refusal of unrelated files with and without `--force`. |
| P2 · Legacy SLURM dashboard | `_dashboard/_generator.py`, `CurationLabels._write_curated_mirror` | On successful TSV publication, update the legacy download command atomically before retiring the CSV. Test using generated dashboard HTML with the old command, confirm file permissions survive, and check that a dashboard write error leaves curated data and labels usable. |
| P3 · Measurement schema cache | `_schema_cache.py`, `MeasurementSchema.columns_for` | Key the cache by Parquet and selected mirror identities. Add an older restored TSV after caching CSV columns and verify immediate use of the TSV. |

## B. Inherited CI fixture repairs

Both Linux `cli-packaging` jobs failed on the same 13 cases at `853bc5bf`. The CI triage subagent reproduced all 13 on the earlier PR head `54bf3e642` and merge base `dab321874`, then verified both fixture repairs in memory. The affected tests and staged worker are unchanged between the two PR heads. Keep these repairs in a test-only commit. [Linux Python 3.11](https://github.com/exfab/PhenoTypic/actions/runs/47250683524/job/144765428637), [Linux Python 3.12](https://github.com/exfab/PhenoTypic/actions/runs/47250683524/job/144765428708)

### B1. Update the staged-worker test stubs (12 cases)

The worker loads pipelines through `_load_forward_pipeline(pipeline_path, output_dir, epoch)`. The tests still monkeypatch the removed worker-module `ImagePipeline` attribute. Patch `_load_forward_pipeline` in the two unit tests and the integration helper below. Keep their split stubs, worker calls, and assertions. [Pipeline loader change](https://github.com/exfab/PhenoTypic/commit/4b424eb12)

| Cases | Test repairs |
| --- | --- |
| 6 | `tests/unit/cli/test_cli_durable_writes_transport.py` · `test_staged_stage_step_hands_the_flag_to_its_output_manager`. Have the loader stub return the existing sentinel for stages 1 and 3 under each of the three durability settings. |
| 2 | `tests/unit/cli/test_cli_figures_run_date.py` · `test_a_staged_step_builds_its_manager_from_the_recorded_call`. Have the loader stub return the existing sentinel for stages 1 and 3. |
| 4 | `tests/integration/cli/test_lifecycle_publication_races.py` · `_use_harness_plan`. Have the loader stub return `run.plan` and remove the unused `SimpleNamespace` import. The tests cover Stage 1 root replacement, Stage 2 token replacement, Stage 3 token deletion, and Stage 2 inactive-generation propagation. |

### B2. Write the controller fixture (1 case)

In `tests/integration/cli/test_embed_stage_refusals.py::test_a_slurm_detector_dino_run_resolves_gpu_and_finishes_through_stage4`, the stubbed submission strategy never writes `controller.json`. Take `recorded_pipeline_sha256(config)` from the launch configuration and assert it is set. Atomically write `epoch` and `pipeline_sha256` to the fixture controller JSON, then pass that path to `initialize_orchestration`. Run the real worker pipeline loader. Keep the existing deferred-record, embedding, and model-revision assertions. [Production submitter](https://github.com/exfab/PhenoTypic/blob/54bf3e6429f130d2925d694f26f1f37441d6e26a/src/phenotypic/_cli/_cli_staged_slurm.py#L834)

## C. Browse screenshot smoke failure

The screenshot job completed processing all three plates. Browse requested the first plate's Deep Zoom Image (DZI) manifest and got HTTP 422. The server published its tiles a few seconds later, but the viewer made no second manifest request, and the capture's 180-second readiness check expired. The server logs do not identify which request woke the waiter. A local Flask probe reproduced the same HTTP 422 by submitting a duplicate selection while the manifest request waited for preparation. The replacement preparation was still queued when the first request returned. [Screenshot job and log artifacts](https://github.com/exfab/PhenoTypic/actions/runs/47250683509)

1. **Fix duplicate selection in `BrowsePreparationManager.replace_selected`.** While holding the manager's condition lock, reuse the in-flight record for the same client, selection generation, and image revision. `preview.png` and `image.dzi` both use this path. A duplicate must preserve the completion event that the first request is waiting on. A changed selection must still supersede queued work, an older generation must still be rejected, and a completed failure must remain retryable. Preserve selected-image priority and real render errors. [Preparation manager](https://github.com/exfab/PhenoTypic/blob/853bc5bf764858d49eb27dce100845290d616e9d/src/phenotypic/_gui/browse/_preparation.py#L174), [DZI route](https://github.com/exfab/PhenoTypic/blob/853bc5bf764858d49eb27dce100845290d616e9d/src/phenotypic/_gui/browse/_tile_routes.py#L511)
2. **Add deterministic tests at the manager and route boundaries.** In `tests/gui/browse/test_preparation.py`, queue the same selection twice and assert that it retains the original event, does one normalization, and releases both waiters with a ready DZI. In `tests/gui/browse/test_tile_routes.py`, use separate Flask clients and synchronization events to queue `image.dzi` and `preview.png` before the worker can start. The DZI request must wait until preparation is released and then return HTTP 200. Keep the stale-generation, changed-source, and render-failure cases as controls.
3. **Make the screenshot failure diagnostic.** Keep the strict wait for loaded thumbnails and an open viewer. On timeout in `_capture_browse`, report the filmstrip item and loaded-thumbnail counts and the viewer overlay text, then fail the job. Verify the existing capture still produces `browse/02_viewer.png` with an image and all three thumbnails. [Capture readiness check](https://github.com/exfab/PhenoTypic/blob/853bc5bf764858d49eb27dce100845290d616e9d/scripts/capture_gui_tutorial_screenshots.py#L1017)

## Execution order and merge gates

1. Start from the latest PR head. Land the two CLI fixture repairs together in one test-only commit and land the Browse repair and regressions in a separate commit. The paths do not overlap.
2. For the CLI commit, run the four affected test files plus `tests/unit/cli/test_stage4_slurm_worker.py` with Torch installed and the conventional pytest entry point so the spawned data worker can start. All 13 prior failures must pass.
3. For the Browse commit, first reproduce the failure in the new route test on the PR head, then pass it with the fix. Run the Browse preparation and tile-route tests, the screenshot harness tests, Ruff on the changed Python files, and both GUI ledger checks. Run screenshot smoke on Linux with the workflow's Pillow fallback and inspect the regenerated Browse frame.
4. Push the combined revision and require both Linux `cli-packaging` jobs, screenshot smoke, and GUI integration to pass on that same revision. Review the remaining PR checks, including Windows platform I/O, packaging, docs, and the GUI ledgers. Before merge, exercise an ordinary SLURM run with one failed image and a staged continuation on a cluster if available. Confirm agreement between the GUI and `phenotypic-wait`, and verify that concurrent retirement preserves the newer fence.

### CI repair verification

- The CLI fixture and Stage 4 worker suite passed **103 tests** on macOS with Python 3.12. This includes the 13 cases from both Linux jobs.
- The Browse and screenshot harness suite passed **136 tests**, including four Chromium tests. Both new race regressions failed against the previous application code and passed with the shared preparation fix.
- On a cold cache with the Pillow backend, Chromium received HTTP 200 for the first plate's DZI manifest. `browse/02_viewer.png` showed the rendered plate and all three thumbnails marked Ready. Ruff and both GUI ledger checks passed.

### Focused application suite

The five application fixes passed **671 focused tests** on macOS with Python 3.12 at `64bc246ca`, including 12 new regression cases. Ruff and both GUI ledger checks passed for that revision.

Use a checkout that preserves the repository's LF line endings. The v1 fixture records exact byte digests for JSON outputs, so a checkout that converts those files to CRLF cannot verify the fixture. Run the following inside the project with the GUI dependencies installed.

```bash
QT_QPA_PLATFORM=offscreen PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  uv run --no-sync python -m pytest -q -o addopts= -m 'not slow' \
  tests/unit/cli/test_dvc_outs_at_submission.py \
  tests/unit/cli/test_cli_wait.py \
  tests/unit/cli/test_deliverables_tsv.py \
  tests/unit/cli/test_tsv_cutover_old_tree.py \
  tests/unit/cli/test_cli_progress_dashboard.py \
  tests/unit/sdk_/test_run_finished_with_failures.py \
  tests/unit/gui/run_console/test_slurm.py \
  tests/unit/gui/run_console/test_slurm_observer.py \
  tests/unit/gui/shell/test_runs_registry.py \
  tests/unit/gui/test_schema_cache.py \
  tests/unit/gui/test_snapshot_status.py \
  tests/unit/gui/test_tsv_metadata_pickers.py \
  tests/unit/gui/test_pipeline_pickers_hide_tune_specs.py \
  tests/unit/gui/test_capture_tutorial_script.py \
  tests/unit/gui/results_viewer/test_measurement_source.py \
  tests/unit/gui/results_viewer/test_curation_labels.py \
  tests/gui/results_viewer/test_mutation_guard.py
```
