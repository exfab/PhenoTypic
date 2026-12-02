# Fixes for the PA3 deep review (#283, C6–C8)

**Review:** `review-pa3.md` (committed at `e664633ca`). **Branch:** `feat/gui-dvc-followups`, from
`796cc7450`.

**Commits:**
- `be45f9c31`: code and tests (I-1, M-1 to M-7);
- the docs commit that adds this file: the two lead decisions in the plan and the spec, the PA6
  additions, the `c6-mutation.md` and `c7-sweep.md` notes, and both re-rendered HTMLs.

Every finding is fixed or recorded. No finding was declined.

## Finding by finding

| Finding | Fix | Where | Test, or why none |
|---|---|---|---|
| **I-1** Four negative assertions could no longer fail | Each `assert not measurements_csv_path(...).exists()` now asserts on `measurements_tsv_path`, the mirror's first write since PA8. A comment at each site says why. The Parquet assertion beside each stays. The unused `measurements_csv_path` imports go. `c7-sweep.md` gains the correction the review asked for | `test_metadata_namespace_compat.py:286-288, 333-335, 371-373`; `test_cli_migrate_authority.py:1673-1675` | Mutants F1 and F2 below. Each is killed **by the TSV line**: the Parquet assertion stays green under both, because neither mutant writes the Parquet |
| *(found with I-1)* A stale parametrize comment | "2-4 are the mirror seeds: measurements.tsv, .csv and .parquet" now names the TSV, the Parquet and the CSV retirement, which are entries 2-4 today | `test_cli_migrate_authority.py:1683-1684` | Comment only |
| **M-1** `_GUI_WRITTEN_PROOF_DESCRIPTORS`'s comment stated the pre-C8 contract | The comment is rewritten. The proof fences `master_parquet`, `measurements_tsv` and `measurements_parquet`, and curation rewrites the last two. `measurements_csv` stays only for proofs written before PA8; neither name may be pruned. It names the tests that pin the entries, and says the CLI's reader enforces every descriptor (D11). The `:846,848` line numbers are gone | `sdk_/_run_state.py:1307-1349` | Comment only. R1 (review) and C6 mutant (a) already pin the entries |
| **M-2** Nothing tested the schema cache's text-mirror invalidation (R2 survived) | Two tests, each on **one** `MeasurementSchema` instance with the Parquet unreadable. A TSV that appears after a cached CSV read is picked up. A rewritten CSV on a CSV-only tree is picked up. Each step's mtime is set with `os.utime` | `tests/unit/gui/test_schema_cache.py::TestTsvFirstTextMirror::test_a_new_tsv_invalidates_the_cached_csv_columns`, `::test_a_rewritten_csv_invalidates_the_cache` | Mutants F3 (R2), F4 and F5 |
| **M-3** `FilteredMeasurements` is a second TSV writer with a weaker contract | **Documented, not changed.** The spec's Global Constraint allows this class "a one-writer swap only". A shared `publish_text_mirror` helper would change its behaviour, so that is out of scope. The `_save_locked` docstring now says it never retires a legacy CSV, and that a failed TSV write leaves the old TSV. It also says to adopt `_write_curated_mirror`'s publication order before wiring the class into a surface | `results_viewer/_filtered_state.py:559-565` | Docstring only |
| **M-4** "A pre-PA8 proof still validates" holds for only one proof reader | One paragraph in the test docstring and one in `c6-mutation.md`. The claim covers `_run_state._valid_aggregate_proof`, the reader behind `aggregate_proof_is_current`. `valid_aggregate_snapshot` still refuses any curated tree. **Also fixed now, not left to PA6:** the "equivalent for today's four deliverable files" sentence in `run_proof_is_current`'s docstring now says the two readers are not equivalent, and why | `tests/unit/cli/test_deliverables_tsv.py:98-102`; `sdk_/_run_state.py:1248-1253`; `c6-mutation.md` | Docstrings only |
| **M-5** `_schema_cache` built a `BundleLayout` that misstated a standalone bundle | **The smallest correct change.** `MeasurementSchema` keeps the caller's layout in a `_layout` field, which `from_layout` sets. For a full run, `__post_init__` builds it once from `output_root`. `columns_for` resolves every path through it, so it no longer rebuilds a layout on each call. `_deliverables_base` is gone; only `from_layout` set it | `_gui/_schema_cache.py:65-108, 141-143` | `test_a_standalone_bundle_resolves_the_tsv_inside_it` now also asserts `schema._layout is layout`. Mutant F6. The two other `from_layout` callers' tests pass (`test_mutation_guard.py`, `test_standalone_bundle.py`). mypy shows no new error in the file: its one error, `call-overload` on `dict.get`, predates this change and is in the review's baseline |
| **M-6** The byte-stability test's comment was wrong, and its PA8 premise was implicit | The comment now says `.csv` covers `metadata.csv`, the `--metadata` startup snapshot, which only the metadata test writes. It also says finalize writes no CSV. `_assert_identical_deliverables` asserts `"measurements.csv"` is absent from both runs' digests | `tests/integration/cli/test_deliverables_byte_stable.py:22-25, 129-131` | Both tests passed (job `32639470`). No mutant: the absence is also pinned by `test_a_finalize_writes_no_measurements_csv` |
| **M-7** Text that still states the pre-PA3 contract | **Fixed now:** `_snapshot_status.py:11-16` (the deliverables list names the TSV, and the CSV as legacy); `tests/_output_layout.py:63` (the TSV is the file a human opens) and `:91` (summary line). **Left to PA6 T1, now listed in `pa6-docs-ledgers-simplify.md`:** `_cli/CLAUDE.md`'s sweep sentence (drop `measurements` from the refused stems), `_gui/CLAUDE.md:255`'s constants table (add `MEASUREMENTS_TSV`), and the root `CLAUDE.md` Output layout, which PA6 already listed | as named | Text only |

### Two lead decisions, recorded and not changed

Both follow the spec. Each is in the plan README's "Execution amendments", in spec §7 as a risk
row, and in a new "PA3 deep review" table in spec §12.

1. **Finalize keeps the old text mirror on a failed TSV write, while curation unlinks it.** After
   a failed finalize, the text table can show an earlier run's rows. The run is not published, so
   no PhenoTypic reader trusts it. **Spec R16.**
2. **An old-GUI-curated tree shows the uncurated `measurements.tsv` to DVC and humans until the
   next curation or re-run.** This is option (a). PhenoTypic's readers use the Parquet. **Spec R17.**
   PA6 T1's DVC how-to bullet now carries this line: after upgrading, curate once (or re-run) a
   tree curated by an older GUI.

Both HTMLs are re-rendered: `artifacts/2026-11-24-gui-dvc-followups/design.html` and `plan.html`.

## Mutation checks

**Harness:** `/bigdata/exfab/anguy344/gate-results/guiplan/pa3/mut/fix_mutate.py`, run by
`fix_mutate.sbatch`.
- **Where:** Slurm job `32639487` (`batch`, 8 CPU, 32 GB), in a detached worktree at `be45f9c31`
  (`/bigdata/exfab/anguy344/gate-worktrees/fixpa3-be45f9c31`), synced with every extra.
- **Clean tree:** `dirty=0` at the start, after the sync and at the end.
- **Baseline:** the 7 killer tests unmutated: `7 passed`.
- **Restore:** each mutant was restored from its saved bytes, and its sha256 checked.
- **Cleanup:** an `afterany` job, `32639488` (1 h), removes the worktree.
- **Output:** log `fix-mut-32639487.log`; results `fix_mutants.json`.

| # | Kind | Mutant | Killer tests | Result |
|---|---|---|---|---|
| F1 | reorder (insertion) | `write_tsv(master_df, measurements_tsv_path(output_dir))` runs right after `migrate_legacy_qc`, before the metadata join and normalisation, in `finalize_post_master_outputs` | the three `test_metadata_namespace_compat.py::test_finalize_*_alias_conflict_aborts_before_mirror_publication` | **killed** (`3 failed`), each at `assert not measurements_tsv_path(output_dir).exists()` |
| F2 | deletion | the `commit_guard` wrapper around the mirror TSV write in `_seed_measurements` (`tsv_published = write_mirror_tsv()`) | `test_cli_migrate_authority.py::test_measurement_mirror_does_not_swallow_generation_rejection` | **killed** (`1 failed`), at `assert not measurements_tsv_path(run).exists()` |
| F3 | deletion (review R2) | both text mirrors dropped from the schema-cache sentinel | `test_a_new_tsv_invalidates_the_cached_csv_columns`, `test_a_rewritten_csv_invalidates_the_cache` | **killed** (`2 failed`) |
| F4 | deletion | `mirror_tsv` only, from the sentinel | `test_a_new_tsv_invalidates_the_cached_csv_columns` | **killed** (`1 failed`) |
| F5 | deletion | `mirror_csv` only, from the sentinel | `test_a_rewritten_csv_invalidates_the_cache` | **killed** (`1 failed`) |
| F6 | deletion | `_layout=layout` from `MeasurementSchema.from_layout` | `test_a_standalone_bundle_resolves_the_tsv_inside_it` | **killed** (`1 failed`: `[] == ['t']`) |

**How the I-1 mutants were chosen.** The brief asked to show each new assertion "fails when the TSV
writer is mutated away". Deleting the writer cannot make an `assert not ….exists()` fail: with no
TSV written, the assertion still holds. So F1 and F2 mutate what the assertions guard, the TSV
write landing before the refusal:
- **F1 moves the write ahead of the integrity check.** This is the review's failure scenario, and
  a reorder, said so in the table.
- **F2 deletes the guard around the write.**

Under both, the Parquet is never written, so only the new TSV line can kill them. The old CSV line
would pass both: no code writes `measurements.csv`.

## Tests

The worktree is shared with C10, so these runs saw C10's uncommitted edits to other files. None of
the files run here is one C10 touches.

```
sbatch --partition=batch --cpus-per-task=16 --mem=48G --time=01:00:00 \
  --output=/bigdata/exfab/anguy344/gate-results/guiplan/pa3/fix-%j.log \
  --chdir=<worktree> --wrap='env QT_QPA_PLATFORM=offscreen uv run pytest -q --no-header \
  -p no:randomly -o addopts= -m "not slow" -n 16 -rfE <files>'
```

The job (`32639470`) ran 11 files:
- the five changed test files;
- the three the brief named, `test_cli_output_manager.py`, `test_schema_cache.py` and
  `test_deliverables_byte_stable.py`;
- the other `MeasurementSchema.from_layout` callers' tests, `tests/gui/results_viewer/test_mutation_guard.py`
  and `tests/unit/gui/analysis/test_standalone_bundle.py`;
- the tests of the files whose docstrings changed, `tests/gui/results_viewer/test_filtered_state.py`,
  `tests/unit/gui/test_curation_does_not_unfence_the_run.py` and `tests/unit/gui/test_snapshot_status.py`.

Result: **`218 passed, 1 xfailed, 2 warnings in 137.33s`**, 0 failed.

**mypy:** job `32639736` ran `uv run mypy src/phenotypic/_gui/_schema_cache.py`. It reports one
error in the file, the `call-overload` that predates this change (in `rev-mypy-3f9c67e09.txt`), and
none new.

**ruff:** `uv run ruff check --fix` on the ten changed code and test files: `All checks passed!`

## Deviations

- **M-4 and M-7: two sites fixed here, not in PA6.** The review assigned them to PA6. The
  `_run_state.py:1247-1251` sentence is in a file I was already editing for M-1. The
  `_snapshot_status.py:13` docstring is a one-line fix.
- **The CLAUDE.md sites stay with PA6 T1.** `pa6-docs-ledgers-simplify.md` now names the two
  sites PA6 did not already list.
- **F1 is a reorder, not a deletion.** The plan's convention is deletion. The review's failure
  scenario is an ordering change, and no deletion leaves the Parquet unwritten while publishing the
  TSV. C6's b2 is the precedent.
