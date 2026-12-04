# C8 · PA3 Task 3, curation writes the TSV: mutation check and gates

**Commit under test:** `0dc393a48` (`feat(gui): curation writes measurements.tsv and retires the legacy CSV`).
Branch `feat/gui-dvc-followups`, parent `a5ee49d12`.

## Red before the fix

Slurm job `32635288` (batch, 16 CPU), run on the working tree with the new tests in place and
the old source: **17 failed, 97 passed**. Each failure was for the intended reason:

| Test | Failure at `a5ee49d12` source |
|---|---|
| `test_curation_writes_a_tsv_that_reads_back_as_the_parquet` | `FileNotFoundError`: no `measurements.tsv` |
| `test_curation_retires_a_pre_pa8_csv` | the CSV still exists |
| `test_the_csv_is_retired_only_after_the_tsv_lands` | the module has no `write_tsv` |
| `test_a_failed_tsv_write_leaves_no_text_mirror` | the module has no `write_tsv` |
| `test_a_column_tsv_cannot_hold_fails_the_write_and_removes_both` | the CSV still exists |
| `test_save_refuses_an_external_tsv_rewrite` | `stale is False`: the TSV was not fingerprinted |
| `test_curation_labels_names_the_tsv_mirror` | no `measurements_tsv` attribute |
| `test_an_old_gui_curated_tree_is_repaired_by_the_next_curation` | the final assertion: the TSV still held the uncurated `('a', 1)` and `('b', 2)`. Its pre-repair assertions held |
| `TestTsvFirstTextMirror` (3 tests) | the CSV was read where a TSV existed, or `[]` came back for a TSV-only tree or bundle |
| `test_filtered_state_writes_a_tsv` and 3 renamed tests | no `tsv_path` attribute |
| `test_a_tsv_publication_during_discovery_forces_a_retry` | `2 == 4`: no retry |
| `test_the_walk_finds_the_gui_imports_the_spec_names` | `MEASUREMENTS_TSV` is not imported by `_gui/` |

`test_a_cli_retirement_during_discovery_forces_a_retry` was green before the fix, by design.
It guards that `mirror_csv` stays fingerprinted beside the new `mirror_tsv`, so a naive swap
fails it (mutant M8).

## Mutation table

The harness is at `/bigdata/exfab/anguy344/gate-results/guiplan/c8/mut/mutate.py`; the log is
`mut/32635759.log` (Slurm job `32635759`, batch, 16 CPU). It ran in the detached worktree
`/bigdata/exfab/anguy344/gate-worktrees/c8-0dc393a48` at `0dc393a48`, which printed `dirty=0` at
the start and at the end. The baseline of the 13 target tests was green (`13 passed`); the
harness refuses a red one.

Each mutant was applied by exact-anchor replacement, the anchor matching once. The file was
restored from its saved bytes and its SHA-256 compared before the next mutant. A mutant counts
as killed only when **every** listed test failed. An `afterany` job (`32635761`) removes the
worktree.

| # | File | Mutant | Tests that must fail | Failed | Result |
|---|---|---|---|---|---|
| M1 | `_curation_labels.py` | deletion: the CSV retirement after a successful TSV write | `test_curation_retires_a_pre_pa8_csv`, `test_the_csv_is_retired_only_after_the_tsv_lands`, `test_an_old_gui_curated_tree_is_repaired_by_the_next_curation` | 3/3 | killed |
| M2 | `_curation_labels.py` | deletion: the failed-write unlink call (I7) | `test_a_failed_tsv_write_leaves_no_text_mirror`, `test_a_column_tsv_cannot_hold_fails_the_write_and_removes_both` | 2/2 | killed |
| M3 | `_curation_labels.py` | deletion: the CSV from the failed-write unlink (I7) | the same two | 2/2 | killed |
| M4 | `_curation_labels.py` | deletion: the TSV from the failed-write unlink (I7) | `test_a_failed_tsv_write_leaves_no_text_mirror` | 1/1 | killed |
| M5 | `_curation_labels.py` | reorder: the CSV retired before the TSV write | `test_the_csv_is_retired_only_after_the_tsv_lands` | 1/1 | killed |
| M6 | `_curation_labels.py` | deletion: `mirror_tsv` from `_source_fingerprint` | `test_save_refuses_an_external_tsv_rewrite` | 1/1 | killed |
| M7 | `_output_root.py` | deletion: `mirror_tsv` from `_consumed_state_snapshot_paths` (Minor 11) | `test_a_tsv_publication_during_discovery_forces_a_retry` | 1/1 | killed |
| M8 | `_output_root.py` | deletion: `mirror_csv` from `_consumed_state_snapshot_paths` (Minor 11) | `test_a_cli_retirement_during_discovery_forces_a_retry` | 1/1 | killed |
| M9 | `_schema_cache.py` | substitution: `measurements_table_path()` replaced by `mirror_csv` | `test_the_schema_cache_prefers_the_tsv_and_falls_back`, `test_a_tsv_only_tree_reads_without_parquet` | 2/2 | killed |
| M10 | `_filtered_state.py` | deletion: `FilteredMeasurements`' TSV write | `test_filtered_state_writes_a_tsv`, `test_remove_then_load_round_trip` | 2/2 | killed |
| M11 | `_config.py` | deletion: `MEASUREMENTS_TSV` from the re-export import (N6) | `test_the_walk_finds_the_gui_imports_the_spec_names` | 1/1 | killed |

**11 of 11 killed.**

Two mutants are not deletions:
- **M5 is a reorder.** "Retire the CSV regardless of the TSV write" by deletion means deleting
  the `return` after the failed-write unlink. That mutant is **equivalent**:
  `remove_stale_csv_sibling` returns `False` when the TSV is missing, and the failure path has
  already unlinked the TSV. No test can kill it, so it is not in the table. The reorder is the
  real hazard: a crash between the unlink and the write.
- **M9 is a substitution.** The TSV-first rule lives in `BundleLayout.measurements_table_path`
  (sdk_, PA1/PA3 T1 territory), and `_schema_cache` only calls it.

## Independent reader

`test_curation_writes_a_tsv_that_reads_back_as_the_parquet` reads `measurements.tsv` with
`pandas.read_csv(sep="\t", dtype=str, keep_default_na=False)` and the Parquet with
`pyarrow.parquet.read_table`. A null is rendered as `""`. The two readers agree cell by cell,
the curated row included. The frame carries a comma inside a text cell and a null, so neither a
comma-delimited read nor a writer that drops nulls can agree.

Three other tests use the same pair:
- `test_an_old_gui_curated_tree_is_repaired_by_the_next_curation`: keys and row count;
- `test_filtered_state_writes_a_tsv`: columns and row count;
- `test_a_column_tsv_cannot_hold_fails_the_write_and_removes_both`: Parquet columns.

## Gates

- **Task files plus the affected surface** (82 files): Slurm job `32635632` (batch, 32 CPU) on
  `0dc393a48`'s tree: **975 passed, 9 skipped, 2 xfailed**, no failure. The file list is in
  `/bigdata/exfab/anguy344/gate-results/guiplan/c8/surface_files.txt`. It is every test that
  imports `_output_root`, `_curation_labels`, `_filtered_state`, `_schema_cache` or
  `_mutation_guard` (`grep -rlE`, `tests/e2e` excluded: none there import them), plus all of
  `tests/gui/results_viewer/` and `tests/unit/gui/results_viewer/`. It also includes
  `test_snapshot_status.py`, `test_curation_does_not_unfence_the_run.py`,
  `test_gui_sdk_imports.py` and `test_schema_cache.py`.
- **ruff** (`check --fix` on the 12 changed paths): all checks passed.
- **mypy** on the five changed modules: one error at `0dc393a48` and the same one at `a5ee49d12`
  (`_schema_cache.py`, the pre-existing `dict.get` overload on `ColumnSource`; its line moved
  124 → 129). No new error.

## Deviations and notes

- **Review Focus 2 test shape.** The plan's sketch asserts
  `text_mirror_keys(out) == parquet_keys(out)` *before* the repair. On an old-GUI-curated tree
  the TSV-first text mirror is the uncurated TSV, so that assertion cannot hold before a repair.
  The test pins the spec's statement instead:
  - before the repair, the hazard is on disk (the TSV holds a curated-out key), and the GUI's row
    reader (`OutputRoot.discover(...).master_df`) shows the Parquet's keys, not the TSV's;
  - after one more curation, the TSV-first text mirror holds exactly the Parquet's keys and row
    count, the old label survives, and the CSV is gone.

  The old GUI's CSV writer is deleted, so the fixture reproduces its two writes. Today's curation
  writes the Parquet and labels. The CSV is written from that Parquet by polars `write_csv` (the
  deleted `_atomic_write_csv`'s writer). The finalize-era TSV bytes are put back. The fixture's
  docstring says so.
- **`FilteredMeasurements.csv_path` is renamed `tsv_path`.** The spec says "nothing else
  changes". A field named `csv_path` that points at a `.tsv` would mislead, and only tests
  construct the class. Its three test references follow. It does not retire a legacy CSV and
  does not apply the I7 unlink; both stay with `CurationLabels`, per the spec's one-writer-swap
  call.
- **The I7 path, reached for real.** Besides the patched `write_tsv`, a nested (list) column makes
  polars refuse the TSV (`ComputeError: CSV format does not support nested data`), and curation
  then removes both text files. `test_curation_does_not_unfence_the_run.py`'s comment on scalar
  columns is updated to say so.
- **Retirement failures are logged, not raised.** If `remove_stale_csv_sibling` raises `OSError`
  after a good TSV, the write logs and continues: readers resolve the TSV first. The same holds
  for an unlink failure on the I7 path.
- **`gui_sdk_signatures.json`** was regenerated by walking `_gui/`'s current sdk_ imports, the
  same walk as `test_gui_sdk_imports.py`, and recording each non-class callable's
  `inspect.signature`. The procedure reproduced the committed baseline exactly at `a5ee49d12`,
  apart from three names PA1/PA2 had added without regenerating it:
  `declared_measurement_table_path`, `measurement_deliverable_exists` and
  `run_finished_with_failures`. After this change it drops `measurements_csv_path` and adds
  `measurements_tsv_path`, `read_delimited`, `remove_stale_csv_sibling` and `write_tsv`. No
  existing signature changed.
- **Docstrings flagged by C7:**
  - `test_snapshot_status.py:21` now says curation writes `measurements.tsv` and retires the CSV;
  - `:276` is historical ("used to hash seven deliverables"), so it keeps its list and notes that
    `measurements.tsv` has joined the consumed-state set;
  - `test_gui_sdk_imports.py:92` asserts `MEASUREMENTS_TSV` only (N6).
- **Out of scope, not edited:**
  - `src/phenotypic/_gui/_snapshot_status.py:13` still lists `measurements.csv` among the
    deliverables the badge "no longer" re-hashes. That is historical, but it is now one name
    short.
  - `_gui/CLAUDE.md:255`'s constants table lists `MEASUREMENTS_CSV` and not `MEASUREMENTS_TSV`.

  Both belong to PA6 T1's docs pass.
