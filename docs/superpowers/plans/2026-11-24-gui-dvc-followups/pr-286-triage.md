# PR #286 triage plan

The implementation is based on PR head `54bf3e6429f130d2925d694f26f1f37441d6e26a`. The merge base is `dab321874bf757e3d706f4ba248abf862f3a2a82`. The application fixes and the inherited CI fixture repairs can land independently. Keep the CI changes test-only so their results can be attributed to the fixture corrections. [PR #286](https://github.com/exfab/PhenoTypic/pull/286)

## A. Application fixes and regression tests

| Priority and area | Files and interfaces | Regression gate |
| --- | --- | --- |
| P1 · SLURM fence retirement | `_cli_staged_orchestration.py`, `_fence_retirement_candidate`, `retire_dead_lifecycle_fence`, CLI reset guard | Verify the exact generation and ledger whose scheduler checks passed. Close it under the lifecycle lock. Tests replace ordinary and staged generations during the scheduler query, add a job to the same generation, and verify that CLI `--restart` and `--overwrite` stop before clearing a replacement fence. |
| P2 · Finalizer drain | `_slurm_observer.py`, `SlurmLifecycleObserver` | A finalizer-owned close reconciles while jobs drain. Poll a finished-with-failures run once with its finalizer still running and again after completion. Check both the terminal status and failed-image count. |
| P2 · Tutorial dataset ownership | `capture_gui_tutorial_screenshots.py`, `build_tutorial_dataset` | Initialize empty destinations. Reuse a marked fixture or a verified legacy fixture. Test empty initialization, legacy reuse, and refusal of unrelated files with and without `--force`. |
| P2 · Legacy SLURM dashboard | `_dashboard/_generator.py`, `CurationLabels._write_curated_mirror` | On successful TSV publication, update the legacy download command atomically before retiring the CSV. Test using generated dashboard HTML with the old command, confirm file permissions survive, and check that a dashboard write error leaves curated data and labels usable. |
| P3 · Measurement schema cache | `_schema_cache.py`, `MeasurementSchema.columns_for` | Key the cache by Parquet and selected mirror identities. Add an older restored TSV after caching CSV columns and verify immediate use of the TSV. |

## B. Inherited CI fixture repairs

Both Linux `cli-packaging` jobs failed on the same 13 cases. The CI triage subagent reproduced all 13 on the PR head and the merge base. The affected test files and staged worker are byte-identical between those commits. The subagent verified both repairs in memory on the PR head and all 13 cases passed. [Linux Python 3.11](https://github.com/exfab/PhenoTypic/actions/runs/47079904133/job/144161028557), [Linux Python 3.12](https://github.com/exfab/PhenoTypic/actions/runs/47079904133/job/144161028691)

### B1. Update the staged-worker test stubs (12 cases)

The worker loads pipelines through `_load_forward_pipeline(pipeline_path, output_dir, epoch)`. The tests still monkeypatch the removed worker-module `ImagePipeline` attribute. Patch `_load_forward_pipeline` in the two unit tests and the integration helper below. Keep their split stubs, worker calls, and assertions. [Pipeline loader change](https://github.com/exfab/PhenoTypic/commit/4b424eb12)

| Cases | Test repairs |
| --- | --- |
| 6 | `tests/unit/cli/test_cli_durable_writes_transport.py` · `test_staged_stage_step_hands_the_flag_to_its_output_manager`. Have the loader stub return the existing sentinel for stages 1 and 3 under each of the three durability settings. |
| 2 | `tests/unit/cli/test_cli_figures_run_date.py` · `test_a_staged_step_builds_its_manager_from_the_recorded_call`. Have the loader stub return the existing sentinel for stages 1 and 3. |
| 4 | `tests/integration/cli/test_lifecycle_publication_races.py` · `_use_harness_plan`. Have the loader stub return `run.plan` and remove the unused `SimpleNamespace` import. The tests cover Stage 1 root replacement, Stage 2 token replacement, Stage 3 token deletion, and Stage 2 inactive-generation propagation. |

### B2. Write the controller fixture (1 case)

In `tests/integration/cli/test_embed_stage_refusals.py::test_a_slurm_detector_dino_run_resolves_gpu_and_finishes_through_stage4`, the stubbed submission strategy never writes `controller.json`. Take `recorded_pipeline_sha256(config)` from the launch configuration and assert it is set. Atomically write `epoch` and `pipeline_sha256` to the fixture controller JSON, then pass that path to `initialize_orchestration`. Run the real worker pipeline loader. Keep the existing deferred-record, embedding, and model-revision assertions. [Production submitter](https://github.com/exfab/PhenoTypic/blob/54bf3e6429f130d2925d694f26f1f37441d6e26a/src/phenotypic/_cli/_cli_staged_slurm.py#L834)

## Execution order and merge gates

1. Run the focused application suite across the lifecycle and waiter, run console, results viewer, measurement outputs and pickers, and screenshot harness. Run Ruff on changed Python paths and validate both GUI ledgers.
2. Apply B1 and B2 in parallel with final application review or in one separate test-only commit. Each touches independent test files. Run the four affected test files plus `tests/unit/cli/test_stage4_slurm_worker.py` with Torch available. Verify the Stage 4 test uses the conventional pytest entry point so its spawned data worker can start.
3. Integrate the application and CI changes. Require Linux `cli-packaging` on Python 3.11 and 3.12, the GUI ledgers and Playwright integration, and the screenshot smoke job on the resulting revision. The previous CI run passed Windows platform I/O, packaging integrity, the docs build, and the GUI jobs. Review those results again for the integrated revision.
4. Before merge, exercise an ordinary SLURM run with one failed image and a staged continuation on a cluster if available. Confirm the GUI and `phenotypic-wait` agree and the new generation remains active when a dead generation is retired concurrently. The deterministic regressions cover the races locally.

### Focused application suite

The five application fixes passed **671 focused tests** on macOS with Python 3.12, including 12 new regression cases. Ruff and both GUI ledger checks passed. The Linux CI reruns and live SLURM check remain merge gates.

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
