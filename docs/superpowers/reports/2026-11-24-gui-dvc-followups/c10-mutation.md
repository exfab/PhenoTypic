# C10 · PA4 Task 2, TSV-capable pickers and readers: mutation check and gates

**Commit under test:** `f39022086` (`feat(gui): metadata pickers and readers take a .tsv; ...`), branch
`feat/gui-dvc-followups`, parent `796cc7450`.

## Red first

Slurm job `32639436` (batch): the new tests over the `796cc7450` source, **14 failed, 34 passed**.
Each failed for the intended reason: `.tsv` not listed by the shared and tune pickers, `read_metadata_csv_table`
parsing a TSV as one column, the payload and preflight refusing `.tsv`, `reference_metadata_requirement` ignoring
`metadata.tsv` (and returning `None` when both snapshots exist), `_load_layout` refusing `.tsv`, no
`SETUP_METADATA_SUFFIXES`. Two later-added tests (the tune callback picker, the MergeMetadata default dropped, below)
were not in that run.

## Gates

- **Affected surface** (202 files by `grep -rlE` over `tests/` excluding `e2e`/`migration`, plus the three startup-import
  guards and `test_gui_sdk_imports.py`; list `gate-results/guiplan/c10/surface.txt`), job `32640419`:
  **1 failed, 2912 passed, 7 skipped**. The failure is
  `tests/integration/gui/test_run_console_callbacks.py::test_immediate_local_exit_terminalizes_allocated_generation`, in `known-issues.md`.
- **Lint:** `ruff check --fix` on every changed path: clean.
- **mypy** (job `32640420`) on the nine changed source modules: the only errors in them are
  `_reference_metadata.py:70, 100` (`SandboxRoot.from_path(object)`), on lines this change does not touch. No new errors.
- `gui_sdk_signatures` guard (`test_gui_sdk_imports.py`) passes unchanged.

## Mutation table

Harness `gate-results/guiplan/c10/mut/mutate.py`, log `mut/32640809.log`, detached worktree
`gate-worktrees/c10-f39022086` at `f39022086` (`dirty=0` before and after; baseline 13 passed). Exact-anchor
replacement, restore from saved bytes, SHA-256 compared per mutant. An `afterany` job removes the worktree.

| # | File | Mutant | Tests that must fail | Failed | Result | Summary |
|---|---|---|---|---|---|---|
| M1 | `_callbacks.py` | deletion: reference_metadata_requirement's TSV resolution (back to the .csv path) | test_the_reference_requirement_is_met_by_a_tsv_snapshot, test_both_snapshots_show_the_resolvers_message | 2/2 | killed | 2 failed in 21.36s |
| M2 | `_callbacks.py` | deletion: the resolver's ValueError becoming the alert text | test_both_snapshots_show_the_resolvers_message | 1/1 | killed | 1 failed in 21.63s |
| M3 | `_metadata_context.py` | deletion: Browse panel's delimiter_for use | test_read_metadata_csv_table_reads_a_tsv_like_its_csv, test_an_excel_tsv_reads_like_its_csv | 2/2 | killed | 2 failed in 21.17s |
| M4 | `_metadata_context.py` | deletion: payload validation accepting .tsv | test_an_excel_tsv_passes_the_run_console_preflight | 1/1 | killed | 1 failed in 20.85s |
| M5 | `_source_picker.py` | deletion: the shared picker's .tsv | test_each_mounted_picker_lists_a_tsv | 1/1 | killed | 1 failed in 21.89s |
| M6 | `_reference_metadata.py` | deletion: the reference table's .tsv | test_the_reference_table_picker_accepts_a_tsv | 1/1 | killed | 1 failed in 21.07s |
| M7 | `_request_safety.py` | deletion: the refusal naming both suffixes | test_a_txt_table_is_refused_naming_both_suffixes | 1/1 | killed | 1 failed in 21.97s |
| M8 | `_expected_vs_detected.py` | deletion: the QC layout reader's .tsv | test_the_qc_layout_reads_a_tsv | 1/1 | killed | 1 failed in 21.01s |
| M9 | `_setup_authoring.py` | deletion: the tune setup suffixes' .tsv | test_the_tune_setup_suffixes_come_from_the_sdk_set, test_the_tune_setup_payload_accepts_a_tsv, test_the_tune_setup_picker_modal_lists_a_tsv, test_the_tune_setup_metadata_picker_callback_lists_a_tsv | 4/4 | killed | 4 failed in 22.05s |
| M10 | `_layout.py` | deletion: the tune layout modal's .tsv | test_the_tune_setup_picker_modal_lists_a_tsv | 1/1 | killed | 1 failed in 22.40s |
| M11 | `_callbacks.py` | deletion: the tune callback picker's .tsv | test_the_tune_setup_metadata_picker_callback_lists_a_tsv | 1/1 | killed | 1 failed in 22.63s |

**11 of 11 killed.** M1 and M3 are the two the cluster brief names.

## Deviations

- **`MergeMetadata`'s default is not changed (spec PA9 row, plan `_instantiate(..., output_dir=)`).** The anchor
  is wrong: `phenotypic.post.MergeMetadata` has fields `columns`, `label`, `delimiter` and **no `metadata_path`**.
  `_POST_DEFAULTS["MergeMetadata"] = {"metadata_path": "metadata.csv", "on": ...}` (`analysis/_callbacks.py:95`) therefore
  fails validation, and `_instantiate` already returns `None` (logged) whenever the GUI adds `MergeMetadata`. Resolving a
  snapshot name into a parameter that does not exist cannot work, so I implemented, tested, then reverted it (patch kept at
  `gate-results/guiplan/c10/analysis_callbacks_attempt.patch`). Needs a spec decision: drop the PA9 row and the
  `test_merge_metadata_defaults_to_the_tsv_snapshot` test, or fix the pre-existing broken default separately.
- **Rows carry canonical headers:** the plan's Excel test asserts `rows[0]["Note"]`; `read_metadata_csv_table` normalises
  through the metadata boundary, so the key is `Metadata_Note`. The BOM and the quoted tab are asserted as specified.
- **Preflight comparison:** the Excel TSV preflight test compares the TSV's verdict, row count, match count, join columns and
  warnings with those of the byte-equivalent CSV (both carry the same "measurement-level column" warning for `Note`).
- **Refusal text:** `_ambient_metadata_descriptor_warning` names ".csv or .tsv" for a descriptor whose path suffix is
  neither, since the resolver returns `unavailable` without detail; the plan's `metadata_preflight_message` helper does not exist.
- **Tests live in one new file** `tests/unit/gui/test_tsv_metadata_pickers.py` rather than being appended to the seven
  files named in the plan (the QC test is appended to its named file).
- Existing `reference_metadata_requirement` text now says "metadata table (.csv or .tsv)"; `REFUSED_TABLE_MESSAGE` names
  `.csv, .tsv or .parquet`; tune Setup's refusal says "CSV, TSV or Parquet".
