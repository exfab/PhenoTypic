# C7 sweep: tests over the retired `measurements.csv` mirror (#283 PA3 T2)

**Tree:** `feat/gui-dvc-followups`, from `74342440b`. **Plan:** `pa3-tsv-and-csv-retirement.md` Task 2.

## Counts measured

Pass-1 greps run over `tests/`, `__pycache__` excluded, `tests/fixtures/tables_v1/` untouched.

| Set | Plan | Measured |
|---|---|---|
| files naming the CSV (`measurements\.csv\|measurements_csv\|MEASUREMENTS_CSV\|mirror_csv`) | 30 | **30** |
| files calling or importing `write_measurements_mirror` | 28 | **32** (includes the helper's own file, `tests/_output_layout.py`, and `tests/_tiny_run.py`) |
| union | 56 | **58** |
| `.py` importers of `tests/_output_layout.py` | 62 | **65** |

Edit kinds (plan): **K1** "the CSV exists after a finalize" becomes "it does not, and the TSV does"
(a read of the CSV becomes a read of the TSV); **K2** an old-tree test passes `csv=True` and checks the
fallback or retirement; **K3** the test's subject is not the mirror, so it drops the CSV expectation.
**K0** means the hit needs no edit: it is already a negative assertion, a docstring, a legacy-name
test the plan keeps, or it follows the helper's flipped default.

## Table (Step 1, written before any edit)

### Helpers

| File:line | Hit | Kind | Edit |
|---|---|---|---|
| `tests/_output_layout.py:86` | `csv: bool = True` | K3 | default `False`; docstring says so |
| `tests/_output_layout.py:677` | `publish_complete_run_over_outputs` requires a `"measurements CSV"` core file | K3 | drop it from `core`; the aggregate proof certifies no CSV (`_cli_completion.py:1200`) |
| `tests/_output_layout.py:655,1085` | docstrings name `measurements.{tsv,csv,parquet}` / `{csv,parquet}` | K3 | docstrings |
| `tests/_tiny_run.py:346` | `old_tree_with_measurements_csv` | K2 | none: already builds an old tree |
| `tests/conftest.py:33` | imports that fixture | K0 | none |

### K1: finalize's CSV becomes the TSV

| File:line | Edit |
|---|---|
| `tests/unit/cli/test_cli_v2.py:2627,2733,2803,2848,2899,3004,3042,3115,3251` (9 reads of `measurements_csv_path`; `TestAggregateMeasurements`) | `pd.read_csv(measurements_tsv_path(...), sep="\t")`; assertions unchanged |
| `tests/unit/cli/test_cli_recompile_slurm.py:731,747` | CSV `.exists()` becomes `not exists()` plus TSV `exists()`; the `pl.read_csv` becomes a TSV read (`separator="\t"`) |
| `tests/unit/cli/test_cli_reference_e2e.py:449,718` (and the third red, located by the gate) | read `measurements.tsv` with `sep="\t"` |

### K3: fixtures that seed or expect a CSV the subject does not care about

| File:line | Edit |
|---|---|
| `tests/gui/results_viewer/test_complete_run_fixture.py:105` | the "missing core file" test unlinks the TSV and matches `measurements TSV` |
| `tests/unit/cli/test_cli_completion.py:138,209` | drop the CSV from the seeded core-path tuples |
| `tests/unit/cli/test_cli_migrate_authority.py:1054` | same |
| `tests/unit/cli/test_recompile_manifest_completion.py:138` | same |
| `tests/unit/cli/test_cli_output_freshness.py:149` | a stray deliverable beside the config: write the TSV |
| `tests/integration/cli/test_deliverables_byte_stable.py:23` | comment only: `.csv` now covers `error_analysis.csv` and `metadata.csv` |

### K2: already old-tree or fallback tests

`tests/unit/cli/test_tsv_cutover_old_tree.py` (all hits), `tests/unit/cli/test_deliverables_tsv.py:100-112`
(`csv=True`), `tests/unit/gui/test_schema_cache.py:63,147` (explicit CSV fallback): no edit.

### K0: no edit needed

Already negative assertions: `test_cli_output_manager.py:418-423`, `test_metadata_namespace_compat.py:286,331,367`,
`test_cli_progress_dashboard.py:865`, `test_deliverables_tsv.py:27-28,62,73`, `test_readme_output_structure.py:47-54`,
`test_finalize_run.py:511`, `test_cli_migrate_authority.py:1655,1675`, `test_cli_chunk_writer.py:46`,
`test_promote_time_metadata.py:213`, `test_migrate_state.py:860,894` (the last four name `master_measurements.csv`).

**Correction (review-pa3 I-1, fixed in `review-pa3-fixes.md`).** K0 "already negative" was wrong for
`test_metadata_namespace_compat.py:286,331,367` and `test_cli_migrate_authority.py:1675`. Their job was to
guard the mirror's *next* write after a refusal, and after PA8 that write is the TSV: no code can create
`measurements.csv`, so the assertions could no longer fail. They now assert on `measurements_tsv_path`.
Legacy read names the plan keeps: `tests/unit/sdk_/test_io_constants.py`, `test_gui_sdk_imports.py:92`
(C8 edits it), `gui_sdk_signatures.json`, `test_delimited.py:163`.
Docstrings: `test_snapshot_status.py:21,276` (a curation save still writes the CSV until C8; left alone),
`test_expected_vs_detected_optional_metadata.py:13,233` (builds its own `measurements.csv` file),
`test_measure_grid_quality.py:8`.
Helper callers with the default `write_measurements_mirror(root, df)` and no CSV read: the 32 files
`tests/e2e/gui/*` (9), `tests/gui/results_viewer/error_tab/*` (2), `tests/integration/gui/*` (8),
`tests/unit/gui/results_viewer/*` (8), `test_runs_registry.py`, `test_snapshot_status.py`,
`test_run_finished_with_failures.py`: they follow the flipped default; the gate decides whether any needs more.

## Final state and gate result

Edits landed in `ef6bde150` (the helper default, 13 K1 reads, the K3 fixtures). The third
`test_cli_reference_e2e.py` red needed no separate edit: the two read edits covered all three.
K3 edits to the fixtures that seed core paths removed only the CSV entry; no assertion was dropped.
Docstring-only K0 files (`test_snapshot_status.py`, `test_measure_grid_quality.py`,
`test_expected_vs_detected_optional_metadata.py`) are unchanged. `ruff check --fix` on the changed
files: clean.

**Gate** (Slurm `32634141`, `batch`, 32 CPU, detached worktree at `ef6bde150`, `dirty_end=0`,
log `/bigdata/exfab/anguy344/gate-results/guiplan/c7/32634141.log`): the 81 non-e2e files that import
`tests/_output_layout.py` or are in the union, run with `-n 32 -m "not slow"`:

`1 failed, 1989 passed, 2 skipped, 3 xfailed in 326.91s`

| Red | Attribution |
|---|---|
| `tests/integration/gui/test_run_console_callbacks.py::test_immediate_local_exit_terminalizes_allocated_generation` | pre-existing 10 s subprocess deadline under load, in `known-issues.md` (fails at base `6da353a5f`); not about the CSV. Not re-run alone. |

The 13 inherited reds (`TestAggregateMeasurements` x9, the recompile finalizer test, the 3 reference
e2e tests) are green. Not run: `tests/e2e/gui/*` (Playwright, needs `PLAYWRIGHT=1`); those nine files
only call the helper with its default, and none reads the CSV.

## Verify pass (orchestrator, Opus)

Read `74342440b..ef6bde150` against the Step 1 table. The only assertion lines changed are the
recompile finalizer's (CSV exists → CSV absent and TSV present, kind 1). The `TestAggregateMeasurements`
reads switch file and delimiter only; every downstream assertion is byte-for-byte unchanged. The
core-path tuples in `test_cli_completion`, `test_cli_migrate_authority`,
`test_recompile_manifest_completion` and `publish_complete_run_over_outputs` drop the CSV because the
aggregate proof no longer certifies it (C6's `required_paths`), so the tests still bind every
certified file. No assertion is weakened beyond its edit kind. Verdict: accepted.
