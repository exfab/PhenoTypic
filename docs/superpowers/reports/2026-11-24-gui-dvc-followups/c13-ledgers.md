# C13: ledgers, tutorials, screenshots (#283 PA6 T2)

Commits: `2716a5add` (ledgers, tutorial text, `_gui/CLAUDE.md`), `a9d83ac9c` (49 PNGs). The e2e assertion fix is in the commit that adds this report.

## FEATURES.md

Every `.json.pht-*` mention became the canonical `.pht-*.json` name (19 rows, including the five unmounted tune rows).

Rows changed: metadata store, metadata picker, CSV metadata panel, reference metadata picker, metadata handoff, reference metadata required (both snapshots, the two-snapshot refusal), curation on-disk format (`measurements.{tsv,parquet}`, legacy CSV retired), colony measurement picker (latest measuring run), dead launch generations (keeps N), unfinished run, run status layout resolve, column-aware analyzer params (`measurements.{parquet,tsv}`), CLI named analysis emit (test ref renamed to `test_writes_tsv_and_parquet_when_model_configured`, a stale ref the gate caught).

New rows (all `✅ shipping`, each with a Test ref added by PA1-PA5):

| Row | Test ref |
|---|---|
| Run finished with failures is its own status | `test_runs_registry.py::test_exit_3_with_confirming_evidence_is_complete_with_failures` |
| SLURM finish without a submission (exit 0/3) | `test_runs_registry.py::test_finished_without_submission_3_confirmed_is_complete_with_failures` |
| Relaunch a run with failures | `test_runs_registry.py::test_a_confirmed_run_with_failures_is_claimable` |
| Pipeline-config listing predicate | `test_pipeline_pickers_hide_tune_specs.py::test_every_pipeline_picker_hides_a_tune_spec` |
| Curated TSV mirror | `test_curation_labels.py::test_curation_writes_a_tsv_that_reads_back_as_the_parquet` |
| Curation of a run with failures | `test_mutation_guard.py::test_the_guard_authorizes_a_confirmed_run` |
| Run-complete badge for a run with failures | `test_snapshot_status.py::test_a_current_run_with_failures_reads_complete_with_n` |
| TSV metadata pickers | `test_tsv_metadata_pickers.py::test_each_mounted_picker_lists_a_tsv` |

`WORKFLOWS.md`: unchanged. No row names a changed state or file.

## Pages changed

- `docs/source/tutorials/gui/04_run_local.md`: status list, a section on `complete · N failed` (vs `failed`, `--retry-failures`, N7, R3-I2, D17 and the exact curation sentence).
- `05_run_slurm.md`: the same for SLURM, plus the no-submission case.
- `06_view_results.md`: the badge, curating a run with failures, "curate after the last re-run", D17 and the exact sentence.
- `01_setup.md`: `measurements.tsv`, the metadata table may be `.tsv`, canonical pipeline name. `08_analysis.md`, `index.md`, `04`, `05`: canonical pipeline name.
- `src/phenotypic/_gui/CLAUDE.md`: new section "Run console: never run one output from the CLI and the GUI at once" (the file has no run-console section; it sits beside "What `RunState` cannot answer").

## Gates

```
[features-check] refs RESOLVE (not run): 294 named-test, 4 file-only, 11 manual
[features-check] 309 shipping of 490 rows, 0 in progress          (exit 0)
WORKFLOWS.md OK -- 14 workflows, 14 capture functions, 14 dispatched   (exit 0)
```

## Screenshots

Slurm job 32645333 (`batch`, 8 CPU, 32 GB): `capture_gui_tutorial_screenshots.py`, exit 0, 49 PNGs regenerated (all 49 tracked ones), all committed. Read `view_results/02_viewer_loaded.png`, `run_local/03_recent_runs_panel.png` and `build_pipeline/02_builder_chain.png`: rendered, the Plate surface painted (WebGL), the sidebar shows `pipeline.pht-pipe.json`.

## Playwright (`tests/e2e/gui`, `-n 0`, `-m "not slow and not ci_flaky"`)

Job 32645331 at `2716a5add`: 3 failed, 86 passed, 60 skipped, 14 errors (11:37).

| Result | Attribution |
|---|---|
| `test_run_console.py::test_metadata_preflight_shows_ambient_descriptor_but_defaults_to_omit` | **Ours, fixed.** C10 (`f39022086`) changed the picker text to "Selected table: ..."; the e2e test still expected "Selected CSV:". Assertion updated; passes in job 32645777 |
| 14 errors in `builder/test_linear_port_map.py` | Load flake: `Live server did not respond within 20 s`. All pass when run alone (job 32645777) |
| `test_run_console_fake_slurm.py::test_process_export_finalizer_waits_for_successful_chunk`, `..._runs_after_failed_chunk_without_marker` | **Pre-existing.** The submit subprocess exits 4. Both fail alone at HEAD (32645777) and at base `0ff07b1dc` (detached worktree, job 32645778) |
| `test_run_console_fake_slurm.py::test_ordinary_slurm_submit_and_cancel_is_generation_fenced` (error) | Not attributable to this change, but not a clean pass either. Alone at HEAD: job 32646201 failed (owner stuck in `submitting` for the 20 s window), 32646506 errored (`Live server did not respond within 20 s`), 32646748 errored then failed the `submitting` way. At base `0ff07b1dc` (detached worktree, jobs 32646505/32646747): the live-server error 2 of 2 runs (32646505 itself hit a worktree I had half-deleted, ignore it). So the live-server mode is at base too; the `submitting` stall was seen only at HEAD, in the same fake-SLURM harness whose two `process_export_finalizer` tests also fail at base with exit 4. Recommend the lead treat the three fake-SLURM tests as one pre-existing family |

Detached worktrees `c13-base` and `c13-base2` are removed by the `afterany` Slurm job 32647194 (1 h).
