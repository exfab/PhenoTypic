# C12: docs and the exit-5 surfaces (#283 PA6 T1)

Commits: `8bf1ea686` (docs, help text, one GUI string), `25d42c87e` (Measurements reference extension).

## Sites changed

| File | Change |
|---|---|
| `CLAUDE.md` (Output layout) | `measurements.{tsv,parquet}`; two CSVs stay (`metadata.<ext>`, `error_analysis.csv`); no writer of `measurements.csv`; sweep refuses two names |
| `src/phenotypic/_cli/CLAUDE.md` | exit-5 row and the waiter's rule 3 (currency, excluded-store line, D14/D16); `--accept-failures` maps only `3` (D15); R15 line; the "GUI reads `4` as failed" bullet restated as fixed; output inventory `measurements.{tsv,parquet}`; the "Two generated CSVs" paragraph; `_KEPT_CSV_STEMS` sentence |
| `src/phenotypic/_gui/CLAUDE.md` | constants block (`MEASUREMENTS_TSV` added, `PIPELINE_JSON` canonical name, CSV marked legacy); mirror state row and the currency paragraph name `_write_curated_mirror`; readers rule gains `run_finished_with_failures`, `measurement_deliverable_exists`, `finished_run_outcome`; `pipeline.pht-pipe.json` |
| `docs/source/contrib_guide/tracked_state.md` | stale line refs replaced by function names; `measurement_deliverable_exists` on the claim-gate row (the PA1/PA5 rows were already present) |
| `docs/source/how_to/pages/dvc.md` | "until #283" caveat removed; curated edits reach the TSV; R17 (curate once after upgrading); R16; D11 (curate after the last `dvc repro`); D17; exit-5 table row and the `3`/`5` text (N3, D14, D16); `--accept-failures` and `5`; R15 line |
| `src/phenotypic/_cli/_cli_wait.py`, `src/phenotypic/sdk_/_exit_codes.py` | `--help` exit-5 line and `ENDED_UNPUBLISHED` docstring |
| `docs/source/api_reference/cli_reference.rst`, `how_to/pages/{reference_metadata,migrate_ome_zarr,rembi_metadata,generate_reports}.md` | `measurements.csv` to `.tsv` / retired; `generate_reports.md` tree now the real layout |
| `docs/source/tutorials/pages/cli_modes.md`, `how_to/pages/serialize_pipelines.md`, `api_reference/core/image_pipeline_methods.rst`, notebooks `04`, `06` (JSON text) | legacy `.json.pht-pipe` to canonical `.pht-pipe.json` |
| `docs/source/_extensions/measurements_ref.py` | the Measurements reference names `measurements.tsv` (was rendered as `measurements.csv` on 14 pages) |
| `src/phenotypic/schema/_shared/_metadata_match.py`, `_gui/_snapshot_status.py`, `sdk_/ngff_.py` | docstring/comment fixes |
| `src/phenotypic/_gui/shell/_app.py`, `_binding_ui.py`, `tests/unit/gui/shell/test_binding_ui.py` | "Consistency: failed." for a confirmed run now reads "complete, N images failed" (payload carries `failed_images`); new test pins both arms |

## Docs build

Slurm `batch`, 16 CPU, `-D nbsphinx_execute=never`, detached worktrees. Base `0ff07b1dc` and `8bf1ea686`: 703 WARNING lines each, 27 ERROR lines each, identical after normalizing worktree paths except text of the one pre-existing `generate_reports.md:17` lexing warning (same warning, new tree content). Delta: 0 new warnings. Re-build at `25d42c87e`: 703 warnings, 27 errors, so 0 new; the Measurements reference HTML holds no `measurements.csv`. I read the rendered `dvc`, `generate_reports`, `cli_modes` and `tracked_state` pages for the changed text.

Tests (Slurm, `batch`, `-n 16`, offscreen): `tests/unit/gui/shell/test_binding_ui.py`, `tests/unit/docs/test_measurements_ref_extension.py`, `tests/unit/cli/test_cli_wait.py`, `tests/unit/test_docs_preflight_codes.py`: 184 passed. `ruff check` on the changed `.py` files passes.

## Left, and why

- `docs/source/tutorials/gui/*.md`, `FEATURES.md`, `WORKFLOWS.md`: Task 2 (C13).
- `docs/source/tutorials/notebooks/07_measuring_and_exporting.ipynb`: its only `.csv` names are the reader's own `colony_measurements.csv`; nothing stale, not edited.
- `measurements_ref.py` still says `.csv` for `measurements_by_feature/`, `measurements_by_category/` and model tables, which are TSV since #281; `tests/unit/docs/test_measurements_ref_extension.py:449` pins the category name. Pre-existing and outside the `measurements.csv` retirement; left.
- `_gui/analysis/__init__.py` and `__main__.py` mention `analysis.{csv,parquet}`; not touched.
- `sdk_/_io_constants.py` legacy names and `_run_state.py` proof descriptors: spec keeps them as legacy read names.
