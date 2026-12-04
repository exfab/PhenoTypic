# Deep review: PA3, the TSV mirror and the retirement of `measurements.csv` (#283, C6–C8)

**Reviewed:** `fc2f67511` (C6), `ef6bde150` (C7), `0dc393a48` (C8), plus the reports `c6-mutation.md`,
`c7-sweep.md` and `c8-mutation.md`, on `feat/gui-dvc-followups`.

The brief named the range `74342440b..3f9c67e09`, but C6 (`fc2f67511`, with its report `22ad5b9f7`) is an
**ancestor** of `74342440b`, so that range leaves it out. I reviewed C6 from its own commit diff.
PA4 commits that landed after `3f9c67e09` (`b2e09fcf1`, `ff51fa9b5`) are out of scope.

**Verdict:** no Critical findings, 1 Important, 7 Minor. The implementation does what PA5 and PA8
specify:
- **One writer path.** Every finalize path reaches the single `_seed_measurements` call.
- **No CSV writer.** No PhenoTypic code writes `measurements.csv` any more.
- **Retirement order.** The CSV is retired only after this call's TSV write succeeded, and inside
  `commit_guard` when one is given.
- **Curation.** It writes the Parquet, then the TSV, then retires the CSV. A failed TSV write unlinks
  both text files (I7).
- **Metadata snapshot.** `metadata.csv` is neither swept nor rewritten.

The Important finding is a set of test assertions the sweep left vacuous: they can no longer fail.

## Evidence I produced

All runs used a detached worktree at `3f9c67e09`
(`/bigdata/exfab/anguy344/gate-worktrees/rev-pa3`). It was synced with every extra
(`--group dev --group test-qt --group docs --extra gui --extra napari --extra tune --extra topology`,
Slurm `32637356`). Every job printed `dirty=0` at its start and `dirty_end=0` at its end. Logs are in
`/bigdata/exfab/anguy344/gate-results/guiplan/pa3/`.

| Job | What | Result |
|---|---|---|
| `32637357` | `tests/unit/cli/`, 145 files | **4251 passed**, 37 skipped, 12 xfailed, 0 failed |
| `32637358` | `tests/integration/cli/`, 28 files, including `test_deliverables_byte_stable.py` (not slow-marked, so it ran) | **161 passed**, 19 skipped, 4 xfailed, 0 failed |
| `32637359` | the other 160 files: non-e2e importers of `tests/_output_layout.py`, `tests/unit/sdk_/`, `tests/gui/results_viewer/`, `tests/unit/gui/results_viewer/`, `test_schema_cache.py`, `test_curation_does_not_unfence_the_run.py`, `test_snapshot_status.py` | **2806 passed**, 16 skipped, 7 xfailed, 0 failed |
| `32637434` | the lazy-import guards (`test_startup_imports.py`, `test_deferred_imports.py`, `test_hub_startup_imports.py`), because `_schema_cache` and `_curation_labels` gained module-level sdk_ imports | **251 passed** |
| `32637412` | `uv run mypy src/phenotypic` | 487 errors. Normalised by file and message, the set is **identical** to `mypy-base-49a8a82a6.txt`: 0 new, 0 gone |
| `32637377` | three extra mutants (harness `pa3/mut/rev_mutate.py`; restored from saved bytes, sha256-checked; baseline 16 passed) | 2 killed, 1 survived (table below) |

The gate is the plan's PA3 gate: every non-e2e importer of `tests/_output_layout.py`, plus `tests/unit/cli/`,
`tests/integration/cli/`, `tests/unit/sdk_/`, `tests/gui/results_viewer/` and
`tests/unit/gui/results_viewer/`. That is 333 files, all green. `tests/e2e/` was not run (it needs
`PLAYWRIGHT=1`), and no file there names the CSV mirror (grep below).

| # | Mutant | Killer tests | Result |
|---|---|---|---|
| R1 | Deletion: `"measurements_tsv"` from `_GUI_WRITTEN_PROOF_DESCRIPTORS` (`sdk_/_run_state.py:1335-1337`). C8 makes this entry load-bearing: curation now rewrites the TSV | `test_curation_does_not_unfence_the_run.py::test_curating_a_run_leaves_it_discoverable`, `test_deliverables_tsv.py::test_a_curation_does_not_stale_the_proof` | **killed** (2 failed) |
| R2 | Deletion: both text mirrors from the schema-cache sentinel (`_schema_cache.py:144`, `_max_mtime_ns(parquet_path, *text_mirrors)` becomes `_max_mtime_ns(parquet_path)`) | `tests/unit/gui/test_schema_cache.py` (12 tests) | **SURVIVED** (12 passed). See M-2 |
| R3 | Substitution: `default=False` becomes `default=True` on the finalize TSV write (`_cli_output_manager.py:994-999`), so a failed TSV write reports success | `test_a_seed_with_a_failed_tsv_write_keeps_the_csv`, `test_a_failed_tsv_write_keeps_the_old_csv` | **killed** (2 failed) |

The worktree is removed by Slurm job `32638037` (`git worktree remove --force`, falling back to `rm -rf`,
then `git worktree prune`).

## Focus-by-focus findings

### 1. Every finalize path

`_seed_measurements` has exactly one caller, `finalize_post_master_outputs` (`_cli_output_manager.py:1228`).
That function has exactly one caller, `finalize_run` (`_cli_finalize_run.py:952`). The paths into
`finalize_run`:

| Path | Route | Guard |
|---|---|---|
| full, measure, recompile (local) | `aggregate_master_csv` → `aggregate_measurements` → `finalize_run` (`_cli_output_manager.py:1611`) | none: unguarded retirement, after the TSV (allowed by PA8) |
| recompile SLURM finalizer | `_cli_recompile_worker.py:1009, 1011` → `finalize_run` | the generation guard |
| full-run `--mode migrate` | `_publish_migration_aggregate` → `aggregate_measurements(..., commit_guard=commit_guard)` (`_cli_migrate.py:1065-1071`) | the migrate guard |
| forward SLURM finalizer, K-array | index K runs the same finalize. Indices `0..K-1` publish nothing: `_cli_finalize_fanout.py` has no `write_tsv`, `write_csv`, `deliverables_dir` or `measurements_*` reference | guard on K |
| `--wait` in-process aggregation | `phenotypicCLI.py:4274` → `aggregate_master_csv`, no guard. The finalizer later writes the same bytes: the first writer retires the CSV, the second finds none to retire | none (allowed) |

**No path still writes the CSV.** The only `.write_csv(` calls left in `src/` are `_error_tab/_publication.py:588`
(`error_analysis.csv`, kept by D18) and `sdk_/_delimited.py:200` (the TSV writer itself). No `to_csv` or
`sink_csv` targets the mirror. The migrate metadata rewriter (`_metadata_migration.py:2925-2943`) touches
only discovered metadata targets (pipeline, HDF, per-image Parquets, the standalone master), never the
mirror.

**A stale CSV can sit beside a fresh TSV** only if the unlink raises `OSError`. That case is logged
(`_cli_output_manager.py:1012-1017`, `_curation_labels.py:876-884`), and every reader resolves the TSV
first, so it is harmless. M-3 is the exception: the test-only `FilteredMeasurements` writer.

**What the tests cover.** Recompile and measure are tested end to end (`test_tsv_cutover_old_tree.py:212-249`),
and both guard variants are pinned at unit level (`:268-317`). No end-to-end test covers full-run migrate
or the SLURM finalizer retiring the CSV. Both are covered structurally (one call site), and the guard is
pinned with the SLURM finalizer's real `generation_publication_guard`. I accept this.

### 2. The aggregate proof

- `required_paths` (`_cli_completion.py:1207-1211`) is `{master_parquet, measurements_tsv, measurements_parquet}`
  plus the summaries. Red #7 is green.
- `_GUI_WRITTEN_PROOF_DESCRIPTORS` still names `measurements_csv`, so a pre-PA8 proof validates after its
  CSV goes: C6's mutant (a) is killed by `test_a_pre_pa8_proof_still_validates_after_the_csv_goes`, and my
  R1 kills the TSV entry. See M-4 for which reader that claim covers.
- **Byte stability.** `test_identical_runs_give_identical_deliverables` and its metadata/two-dataset twin
  passed. They compare every `.parquet`, `.tsv` and `.csv` under `deliverables/` across the two runs, so a
  CSV in only one run would show as a key difference. M-6 covers the stale comment there.

### 3. Curation

- **Order.** `_write_curated_mirror` (`_curation_labels.py:844-892`) writes the Parquet (a failure raises),
  then the TSV, then retires the CSV. On a TSV failure it unlinks both text files and returns. C8's
  M1–M6 kill each conjunct.
- **Fingerprints.** `_source_fingerprint` (`:765-775`) covers `mirror_tsv`, and
  `_consumed_state_snapshot_paths` (`_output_root.py:1119-1140`) covers both text mirrors.
- **Review Focus #2: C8's changed assertion is sound.** The plan's sketch asserted, *before* the repair,
  that the TSV-first text mirror's keys equal the Parquet's. On an old-GUI-curated tree that is
  unsatisfiable by construction: the TSV is the uncurated file. C8 pins the claim that can actually hold:
  - the hazard is on disk;
  - the row reader (`OutputRoot.discover().master_df`, which reads only `mirror_parquet`,
    `_output_root.py:467-472`) shows the Parquet's keys;
  - the old label survives a reload;
  - one more curation leaves the TSV holding exactly the Parquet's keys, and the CSV gone.

  The fixture reproduces the deleted writer faithfully: polars `write_csv` from the curated Parquet, with
  the finalize-era TSV bytes put back.
- **Who reads the text mirror.** No PhenoTypic code reads its rows. Every GUI and analysis reader reads
  Parquet:
  - `_output_root.py:468`;
  - `_curation_labels.py:397`;
  - `analysis/_callbacks.py:588, 907`;
  - `_qc_tab/_rebuild.py:233, 392`;
  - `_qc_tab/review/_data.py:73`.

  The dashboard only prints a `wget …/measurements.tsv` line (`_dashboard/_generator.py:1019`).
  `_schema_cache` reads only the header (`nrows=0`). So within PhenoTypic, no reader can show an
  uncurated TSV's rows. Outside it (DVC `plots:`, a human), the uncurated TSV stays visible until the next
  curation or re-finalize. See "Only the user can decide", item 2.

### 4. `_KEPT_CSV_STEMS == {"error_analysis", "metadata"}`

`_delimited.py:148` holds exactly that set, and the refusal fires only directly in `deliverables/`. Its
callers:
- `_cli_output_manager.py:837`: analysis TSVs;
- `_cli_output_manager.py:1013`: the mirror;
- `_cli_output_manager.py:1515`: the splits;
- `_curation_labels.py:877`: the mirror;
- `emit_canonical_metadata_view`: `metadata.canonical.tsv`, whose stem is `metadata.canonical`.

None of them can reach `deliverables/metadata.tsv`. `test_refinalize_old_tree_replaces_generated_csv`
and `test_finalize_into_an_old_folder_keeps_the_csvs_that_stay` pin `metadata.csv` byte-unchanged across a
re-finalize, and nothing in PA3 writes it.

### 5. The test sweep

- **No assertion in the C7 diff was weakened** beyond its edit kind. I agree with the verify pass.
- **No CSV-dependent test escaped into `tests/e2e/` or `tests/integration/`.** A
  `git grep 'measurements\.csv|measurements_csv|MEASUREMENTS_CSV|mirror_csv'` over `tests/` at
  `3f9c67e09` finds no e2e hit: the `csv_path` hits there are metadata tables. In `tests/integration/`
  the only hit is a comment.
- **But four "K0: already negative" assertions are no longer negative tests** (I-1).

### 6. `measurements.csv` in `src/`, classified

| Kind | Sites |
|---|---|
| **Writer** | none |
| **Unlink** (retirement, I7) | `_cli_output_manager.py:1013`, `_curation_labels.py:877, 888` |
| **Legacy read** | `measurements_table_path` / `BundleLayout.measurements_table_path` fallback (`_io_constants.py:1713-1727, 3380-3387`); `_schema_cache.py:143, 150` (sentinel and header read); `_output_root.py:1135` (fingerprint); `_run_state.py:1336` (proof skip set) |
| **Legacy names kept** (PA8) | `MEASUREMENTS_CSV` (`_io_constants.py:415`), `measurements_csv_path` (`:1699`), `BundleLayout.mirror_csv` (`:3372`), their `sdk_/__init__.py` exports, `_gui/_config.py:68, 137` re-export |
| **Docs and comments** | `_cli_completion.py:1182-1200`, `_cli_readme_generator.py:145`, `_delimited.py:147`, `_filtered_state.py:13`, `_output_root.py:1129`, `_curation_labels.py:850, 854`, `_config.py:464, 469`, `_schema_cache.py:11, 44, 62`. **Stale:** `_snapshot_status.py:13`, `_cli/CLAUDE.md:1659-1669`, `_gui/CLAUDE.md:255`, `_run_state.py:1306-1334` (M-1, M-7) |

## Critical

None.

## Important

### I-1. Four negative assertions the sweep classed "K0" can no longer fail; the TSV they should name is unchecked

**Evidence.** These assertions were left as they were:
- `tests/unit/cli/test_metadata_namespace_compat.py:286, 331, 367`:
  `assert not measurements_csv_path(output_dir).exists()`, after
  `finalize_post_master_outputs` raises a metadata-integrity `ValueError`;
- `tests/unit/cli/test_cli_migrate_authority.py:1674`, the same assertion after a rejecting guard aborts
  `_seed_measurements` (`test_measurement_mirror_does_not_swallow_generation_rejection`).

`c7-sweep.md` lists them as "already negative assertions" (K0).

**Why they no longer test anything.**
- **Before PA3**, each was one of two or three "no mirror file was published" checks. `_seed_measurements`
  wrote the TSV, then the CSV, then the Parquet, so the CSV check caught a regression that published part
  of the mirror before refusing.
- **After C6**, no code path can create `measurements.csv`, so the assertion passes whatever the code
  does. The **TSV is now the first file `_seed_measurements` writes**, and none of the four tests checks
  it. Only the Parquet assertion beside each still guards anything.

**Failure scenario.** A change moves the metadata-integrity check, or the guard check, to after the TSV
write and before the Parquet (for example, by splitting `_seed_measurements` into a text step and a
Parquet step). The TSV then holds a frame that integrity refused, or one written outside the fence. All
four tests stay green: the CSV can never exist, and the Parquet was correctly not written.

**Fix.** Swap the vacuous assertion for the file that is now published first. Keep the CSV assertion only
if it reads as documentation:

```python
# test_metadata_namespace_compat.py:286, 331, 367 and test_cli_migrate_authority.py:1674
assert not measurements_tsv_path(output_dir).exists()   # the mirror's first write (PA8)
assert not measurements_parquet_path(output_dir).exists()
```

Then add a line to `c7-sweep.md`: K0 "already negative" was applied to assertions whose job was to guard
the *next* write, and that job moved to the TSV.

## Minor

### M-1. `_GUI_WRITTEN_PROOF_DESCRIPTORS`'s comment says the opposite of what C8 made true, and PA6 will not find it

**Evidence.** `sdk_/_run_state.py:1306-1334` says:
- "``CurationLabels._write_curated_mirror`` rewrites two of them … (``_curation_labels.py:846,848``)";
- `measurements_tsv` "is listed … one change early: no GUI code writes it until #283 … Until then it is
  recorded and, like its two siblings, unenforced."

After C8 the facts are different:
- curation rewrites the TSV and the Parquet;
- the CSV entry exists **only** so that pre-PA8 proofs still validate;
- the cited line numbers are gone;
- R1 shows the TSV entry is load-bearing.

PA6's docs grep (`pa6-docs-ledgers-simplify.md:37`) covers `CLAUDE.md` files and `docs/source`, not `.py`
comments, so PA6 will not reach this one.

**Failure scenario.** A later reader takes "one change early" at its word, decides the TSV entry is
speculative, and prunes it, or prunes `measurements_csv` as dead because no writer produces it. Either
one unfences every curated run (R1), or every curated pre-PA8 run (C6 mutant a).

**Fix.** Rewrite the paragraph to say:
- the proof records `master_parquet`, `measurements_tsv` and `measurements_parquet`;
- curation rewrites the last two;
- `measurements_csv` is kept only for proofs written before PA8;
- the two tests that pin these entries.

Drop the line numbers. Add this site to PA6 T1's list.

### M-2. The schema cache's text-mirror invalidation is untested (R2 survived)

**Evidence.** Deleting both text mirrors from the sentinel (`_schema_cache.py:143-144`) leaves all 12
tests in `tests/unit/gui/test_schema_cache.py` green. `test_invalidates_when_mtime_advances` touches only
the Parquet.

**Failure scenario.** A refactor drops the text mirrors from the sentinel. A session on a tree whose
Parquet is missing or unreadable then caches the CSV's columns, and keeps serving them after curation or
finalize writes a TSV with different columns. The dropdowns go stale until a restart.

**Fix.** Add one test:
1. Break the Parquet (the existing `_break_parquet` helper).
2. Write a CSV and read its columns through **one** `MeasurementSchema` instance.
3. Write a TSV with other columns, with a later `os.utime`.
4. Assert that the same instance returns the TSV's columns.

### M-3. `FilteredMeasurements` is a second TSV writer with a weaker contract

**Evidence.** `_filtered_state.py:584-600` writes the Parquet, then `write_tsv`. It never retires a legacy
CSV, and on a TSV failure it leaves the previous `measurements.tsv` in place. That is the exact hazard I7
removes from `CurationLabels`: a TSV-first reader shows rows from before the curation. This follows the
spec's "one-writer swap, nothing else changes" call, and C8 records it as a deviation. Only tests
construct the class (`_gui/CLAUDE.md` calls it "constants module only … do not extend it").

**Failure scenario.** Somebody wires `FilteredMeasurements` back into a surface. On a pre-PA8 tree it then
leaves a stale CSV and, after a failed write, an uncurated TSV, and no test says so.

**Fix (cheap).** Move the three-step publication into one helper beside `remove_stale_csv_sibling`, for
example `publish_text_mirror(frame, layout)` in `_curation_labels.py`, and call it from both writers.
Alternatively, add a docstring line to `_save_locked` stating that it does neither, so the gap is
explicit.

### M-4. "A pre-PA8 proof still validates" is true of one proof reader; the CLI's reader enforces every descriptor

**Evidence.** `test_a_pre_pa8_proof_still_validates_after_the_csv_goes`
(`test_deliverables_tsv.py:90-121`) asserts `aggregate_proof_is_current`, the sdk reader that skips
`_GUI_WRITTEN_PROOF_DESCRIPTORS`. The CLI's `valid_aggregate_snapshot` (`_cli_completion.py:1272-1302`)
hashes **every** descriptor, the mirror included. Its consumers:
- continuation, through `valid_run_completion` (`:1351, :1464`);
- `phenotypic-wait`'s fallback (`_cli_wait.py:260`);
- the dashboard manifest (`_dashboard/_manifest_builder.py:765`);
- migrate's validation (`_cli_migrate.py:1093`).

This is **not a PA3 regression**. Any curation already rewrote the Parquet, which that reader enforces,
and a finalize republishes a proof without `measurements_csv`. Separately, `_run_state.py:1247-1251`
calls the two readers "equivalent for today's four deliverable files", which has been false since O-3.

**Failure scenario.** A reader of `c6-mutation.md` or of the I7 row in the plan concludes that a curated
pre-PA8 tree is still "complete" to the CLI. It is not: the next forward continuation re-finalizes (D11).

**Fix.** One sentence in the test docstring and in `c6-mutation.md`: the claim covers
`_run_state._valid_aggregate_proof`, the GUI and run-state reader; `valid_aggregate_snapshot` still
refuses any curated tree, by O-3's design. Correct `_run_state.py:1247-1251` in PA6.

### M-5. `_schema_cache` builds a `BundleLayout` that misstates a standalone bundle

**Evidence.** `_schema_cache.py:140-142` builds `BundleLayout(deliverables_base=deliverables, output_root=self.output_root)`.
For a standalone bundle, `from_layout` set `output_root` to the bundle itself (`:96-100`), so this layout
claims an output root the bundle does not have. It is harmless today, because `mirror_tsv`, `mirror_csv`
and `measurements_table_path()` use only `deliverables_base`. It is also rebuilt on every call.

**Failure scenario.** A later edit reads an output-root-relative property from this layout (for example
`resolved_pipeline_config_path` or the `.phenotypic` paths) and silently resolves inside the bundle.

**Fix.** Keep the caller's layout in `from_layout`, with a `_layout: BundleLayout | None` field, and use
it. For the full-run case, build the layout once with `BundleLayout.detect(output_root)`.

### M-6. The byte-stability test's comment is wrong, and the CSV's absence there is implicit

**Evidence.** `tests/integration/cli/test_deliverables_byte_stable.py:23-24` says `.csv` "covers the two CSVs
finalize still writes, `error_analysis.csv` and `metadata.csv`". Finalize writes neither: the GUI writes
the error table, and the metadata file is the startup snapshot, which these runs (no `--metadata` in the
first test) do not even produce. PA8 says this test "keeps comparing, with the CSV gone from both runs",
but nothing in it asserts that. The absence is pinned elsewhere (`test_a_finalize_writes_no_measurements_csv`).

**Fix.** Correct the comment. Add `assert "measurements.csv" not in digests_a` in
`_assert_identical_deliverables`, so this test states its own PA8 premise.

### M-7. Text that still states the pre-PA3 contract

All of these are owed to PA6 except where noted.
- **`src/phenotypic/_cli/CLAUDE.md:1659-1669`.** It says `measurements.csv` "stays because the GUI's
  curation rewrites it … until #283", and that the sweep "raises on the stems `measurements`,
  `error_analysis` and `metadata`". Both are false at `3f9c67e09`. PA6 lists `:1659`.
- **Owed to PA6 T1** (`known-issues.md`):
  - `_gui/_snapshot_status.py:13`;
  - `_gui/CLAUDE.md:255`;
  - root `CLAUDE.md` Output layout (`measurements.{csv,parquet}`).
- **Test helpers:**
  - `tests/_output_layout.py:63` says "``measurements.csv`` is" the file a human opens;
  - `:91`, `write_measurements_mirror`'s summary line, still reads `measurements.{tsv,csv,parquet}`.
  - Trivial; fix them with I-1.

## Only the user can decide

1. **Asymmetry between finalize and curation when a TSV write fails.**
   - **Curation** unlinks both text files (I7), because both predate the write and a TSV-then-CSV reader
     would show rows from before it.
   - **Finalize** keeps them (PA8: "a TSV publish failure keeps the CSV").

   After a failed finalize TSV write, the Parquet and master are fresh while the text mirror (old TSV, or
   old CSV on a pre-#281 tree) shows a **previous finalization's** rows. That can mean another pipeline or
   another `--metadata`. I7's reasoning applies word for word. The spec chose this explicitly, so it is
   not an implementation defect.

   **Decision:** keep it, or have `_seed_measurements` unlink both text files on a failed TSV write as
   curation does.
2. **An old-GUI-curated tree shows the uncurated TSV to non-PhenoTypic readers until someone curates
   again.** `measurements_table_path` prefers the TSV, which is the *uncurated* file, over the curated
   CSV. DVC `plots:` and a user opening `measurements.tsv` see rows that were curated out. No PhenoTypic
   reader is affected (Focus 3).

   **Options:**
   - **(a)** accept, and document "curate once, or re-run, after upgrading";
   - **(b)** have the viewer's `CurationLabels.load` rewrite the TSV from the Parquet when a CSV is newer
     than the TSV;
   - **(c)** have `measurements_table_path` prefer the newer file.

   I recommend (a): the window closes at the next curation or finalize, and (b)/(c) add a GUI write
   without a user action, or a mtime heuristic.
