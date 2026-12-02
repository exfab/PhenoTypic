# Review · PA4 and PA5 (C9, C10, C11): implementation and tests

**Reviewer:** implementation-test-reviewer, deep phase review (#283 PR A).
**Commits reviewed:** `b2e09fcf1`, `ff51fa9b5` (C9, PA4 T1); `f39022086` (C10, PA4 T2);
`af1c5d969`, `0ff07b1dc` (C11, PA5 T1); `97fb6a8e5` (the withdrawn MergeMetadata row).
**Range read:** `git diff 243b1ea99..0ff07b1dc` plus `git show` for each C9 commit.

## Verdict

**0 Critical, 1 Important, 6 Minor**, plus 2 out-of-scope observations.

Curation cannot write to an unconfirmed, stale or live run through any path I could build. Every
GUI write goes through `OutputMutationGuard.authorize`: the Colony radial, the QC tab, the Error
tab through `mutation_snapshot_is_safe`, Analysis runs and the Analysis recipe's
`publication_guard`. `authorize` judges the verdict at bind, on the fresh deep state and on the
verified deep state, and compares N twice. The suffix predicate is correct for every canonical,
legacy and upper-case name I checked. `RecipeState` cannot remove a plain `pipeline.json`.
`deliverables/metadata.csv` has no GUI writer. The `run_is_complete` rename is complete.

The one Important finding is the R TSV case that Review Focus 3 names. The Browse reader misreads
it silently, the CLI refuses it, and the test that claims to cover "Excel/R" covers only Excel.

## Evidence run for this review

- **Gate**, Slurm job `32642653` (batch, 32 CPU, node c19), in the detached worktree
  `gate-worktrees/rev-pa45` at `0ff07b1dc`, `dirty=0` before and after. It ran `tests/unit/gui`,
  `tests/integration/gui`, `tests/gui`,
  `tests/unit/analysis/test_expected_vs_detected_optional_metadata.py`,
  `tests/unit/sdk_/test_io_constants.py`, `tests/unit/sdk_/test_gui_sdk_imports.py`,
  `tests/unit/ci/test_startup_imports.py` and `tests/unit/ci/test_deferred_imports.py`, with
  `-m "not slow" -n 32 -p no:randomly -o addopts=`. Result: **3593 passed, 14 skipped,
  2 xfailed, 0 failed** in 159.70 s. Log: `gate-results/guiplan/pa45/rev-32642653.log`.
  None of the PA4/PA5 test files has a skip condition: I grepped them, and the probe below ran
  the D11 test.
- **Mutation probes**, Slurm job `32642916` in the same worktree. Each mutant was restored from
  its saved bytes and its SHA-256 checked. The tree was `dirty 0` before and after, and the
  baseline was 2 passed. Harness: `gate-results/guiplan/pa45/mut_probe.py`; log:
  `mut-32642916.log`.
  - MP1, the CLI skips `reemit_error_deliverables`' write: **SURVIVED** the D11 test (see M-5).
  - MP2, `reference_metadata_requirement` swallows the two-snapshot `ValueError`: killed, as
    C10's M2 reports.
- **R TSV probe** (I-1), in the same worktree, on the file R's default
  `write.table(df, "plates.tsv", sep="\t")` writes:
  - `read_metadata_csv_table` returned `Metadata_ImageName = '1'`, `Metadata_Strain = 'plate1'`.
  - The CLI's `_cli/_metadata_join.read_metadata_csv` raised `ComputeError: found more fields than
    defined in 'Schema'`.
  - `sdk_.read_delimited` (pandas) read the file correctly, using an implicit index.
- **Cleanup:** Slurm job `32643054` removes the worktree (`git worktree remove --force`, falling back
  to `rm -rf`, then `git worktree prune`).

## Critical

None.

## Important

### I-1. Browse's metadata reader misreads an R-written TSV without warning, while the CLI refuses it; the "Excel/R" test does not cover R

- **Evidence.** `src/phenotypic/_gui/shell/_metadata_context.py:772-783`:
  `read_metadata_csv_table` reads rows with `csv.reader(..., delimiter=delimiter_for(path))`, then
  cuts each row to the header width with `row[:width]` and pads short rows. R's default
  `write.table(..., sep="\t")` writes row names. Its header has one field fewer than each data row:
  `"Metadata_ImageName"\t"Strain"`, then `"1"\t"plate1"\t"WT"`.
  - The cut shifts every column one place left and drops the last one (probe above).
  - The CLI's reader, `_cli/_metadata_join.py:133-161`, is polars `read_csv`, and it refuses the
    same file.
  - `ExpectedVsDetectedCount._load_layout` now reads through `read_delimited`, which is pandas.
    It reads the file a third way, with the row names as an index.

  For CSV the mechanism predates PA9. R's `write.csv` writes a leading `""` header field, so the
  common CSV path never hits it. PA9 makes the common R TSV path (`write.table` with
  `sep="\t"`) reachable from the picker, so the misread is now easy to hit.
- **The test does not pin it.** The module docstring in `tests/unit/gui/test_tsv_metadata_pickers.py:3-5`
  says "The Excel/R case (Review Focus 3) is a BOM plus a quoted field holding a tab". That case
  is Excel's. No test writes R's default output.
- **Failure scenario.**
  1. A user exports plate metadata from R with `write.table(sep="\t")` and picks it in the shared
     metadata picker.
  2. `metadata_payload_from_path` accepts the file.
  3. Browse's metadata panel looks up each stem against image names `"1"`, `"2"`, … and shows no
     metadata for any image, with no reason given.
  4. The run console preflight reads the same file with polars, fails, and blocks with "Ambient
     metadata table cannot be read". The user therefore sees "table accepted" in one place and
     "table unreadable" in another.
- **Fix.** Make the Browse reader agree with the CLI: refuse a data row longer than the header.
  For example, raise `ValueError` naming the line and the column counts. `metadata_payload_from_path`
  then logs it and returns `None`, as it does for other unreadable tables. Keep the short-row
  padding only if the CLI also accepts short rows. If it does not, refuse those too. Add a test
  that writes R's default `write.table` output and asserts the Browse reader and the preflight give
  the same verdict. If the user prefers to accept R row names, that is a decision for all three
  readers together, never for one alone (see "Only the user can decide" 3).

## Minor

### M-1. The two-snapshot refusal blocks Run in every mode and under `--overwrite`, where the CLI proceeds

- **Evidence.** `src/phenotypic/_gui/run_console/_callbacks.py:331-337` returns the resolver's
  `ValueError` text whenever both `deliverables/metadata.csv` and `metadata.tsv` exist. It does
  so before it checks whether the pipeline reads reference metadata at all. The CLI refuses
  only in `not overwrite and (mode == "measure" or (mode == "full" and metadata_csv is None))`
  (`phenotypicCLI.py:3082-3086`).
- **Effect.**
  - Run and Validate are refused (`_callbacks.py:2111-2115`) for a `--mode process` run. That run
    never reads the deliverables snapshot.
  - They are also refused for an `--overwrite` run, which deletes the snapshot first.
  - The text appears in the "reference metadata required" alert even for a pipeline with no
    `RefMetadata` operation. The function's own docstring ("Why Run must wait for a metadata
    table") no longer describes it.
  - In the other direction, `--mode measure` with a picked table passes the GUI and is refused by
    the CLI. The GUI is safe there, but it does not match the CLI.

  The state is rare: an interrupted suffix switch. Picking a table heals it in full mode.
- **Fix.** Pass the mode and the overwrite flag in and apply the CLI's condition, or keep the
  conservative refusal and say so in the docstring and the alert text. The test
  `test_both_snapshots_show_the_resolvers_message` uses a reference pipeline only. Add a case with a
  non-reference pipeline, which pins whichever behaviour is chosen.

### M-2. Discovery asks the verdict twice, and each answer hashes every enforced deliverable in full

- **Evidence.**
  - `_output_root.py:441-447` computes `run_failed_images = mutation_failed_images(...)`.
  - Immediately after, `load_or_scan_processing_inventory` calls
    `run_permits_mutation(run_state, layout.output_root)` (`_processing_inventory.py:100-106`).
  - For a `failed` run, each call reaches `_valid_aggregate_proof`, which hashes every enforced
    descriptor with no cache (`sdk_/_run_state.py:1385-1392` → `fenced_artifact_path` →
    `_digest_file`): `master_parquet`, `metrics_json`, `schema_json` and every embedding table.
  - `core_readable` has already hashed them once (`_output_root.py:371`).

  So a bind of a confirmed run hashes the master three times. This also breaks the "one producer
  per derived value" rule (`_cli/CLAUDE.md`). The two answers may disagree if the proof changes
  between them, but I checked both directions and both fail closed:
  - N bound and the inventory `read_only_bounded`: the exhaustiveness check refuses.
  - The inventory exhaustive and N `None`: the bound check refuses.
- **Fix.** Compute the verdict once in `_discover_snapshot` and pass the result in. Either give
  `load_or_scan_processing_inventory` a `reusable: bool` parameter or pass `run_failed_images`.
  This also removes `_processing_inventory`'s function-level import (M-3). `authorize`'s two hashes
  per write (fresh and verified) are inherent in the design and are not part of this finding.

### M-3. The predicate's home forces two upward function-level imports

- **Evidence.**
  - `run_permits_mutation` and `mutation_failed_images` are pure functions of
    `(RunState, Path)` over `sdk_`. They live in `_mutation_guard.py`, which imports
    `flask.request` at module scope.
  - `_output_root.py:439-443` imports from `_mutation_guard` inside the function, and so does
    `_processing_inventory.py:100-104`, because `_mutation_guard` imports `_output_root`. Both
    sites carry a comment saying why, so this is not undocumented.
  - The startup-import guards pass (gate above).
- **Risk.** A third consumer copies the pattern, or someone "tidies" one of the imports to module
  scope and creates an import cycle.
- **Fix.**
  - Move both functions into `_output_root.py`, or into a new flask-free module that both import,
    and re-export them from `_mutation_guard`. Both function-level imports then go.
  - Separately, `tune/_layout.py:273` adds an uncommented function-level import of
    `SETUP_METADATA_SUFFIXES` from `_setup_authoring`. No cycle exists there. Either import it at
    module scope or add a comment saying why it is lazy.

### M-4. PA10 makes a lost-update race between curation and a local CLI re-finalize reachable; R14/D17 name only claim and launch

- **Evidence.**
  - `CurationLabels._publish_if_current` (`_curation_labels.py:778-818`) compares the master and
    mirror fingerprints and then writes, both under `curation_labels.lock`.
  - The CLI's finalize writes the master and the mirror without that lock. Only its
    `errors/` re-emit goes through `_publish_if_current`.
  - The curated mirror is built from the session's in-memory frame
    (`_curation_labels.py:861`).

  Before PA10 the window existed only for a re-run that re-finalized a complete run (for example
  after a new metadata snapshot). Now every plain re-run of a confirmed `failed` run
  re-finalizes (§3.2).
- **Failure scenario.**
  1. A curation write passes its compare.
  2. A local `--retry-failures` run that repaired image `b` publishes a fresh master and mirror.
  3. The GUI's writer then replaces the mirror with the old frame minus the labels, so `b`'s rows
     are missing.
  4. The verdict stays confirmed, because the proof skips the mirror descriptors. Every
     later viewer session reads that mirror as `master_df`, so the loss lasts until the next
     finalize.

  This sits inside the window D17 accepts ("don't run the same output from the CLI and the GUI at
  once"), so it is Minor. The register does not say so, though.
- **Fix.** Either add curation to R14's text and to the PA7/PA8 paragraph, or take the CLI's
  aggregate publication lock around `_write_curated_mirror`. With the lock, the compare and the
  write are atomic against a local finalize, which closes the window at finalize granularity.
  User decision 1.

### M-5. The D11 test does not pin the CLI's re-emit of `errors/`

- **Evidence.** `tests/unit/gui/results_viewer/test_curation_labels.py:1082` asserts only
  `layout.errors_dir.is_dir()`. MP1 deletes the CLI's `write_error_partitions()` and
  `_write_error_analysis` call (`_cli/_cli_error_outputs.py:60-63`), and **the test still
  passes**. The GUI's earlier write left `errors/` in place.

  Spec PA10 says the re-run "re-emits `errors/` and `error_analysis.*` from
  `curation_labels.parquet`". The plan's pseudo-code asked only for `is_dir()`, so C11 matches the
  plan.

  The re-emit itself is unit-tested in `tests/unit/cli/test_cli_error_outputs.py`. What is missing
  is the end-to-end claim for a run that finished with failures.
- **Fix.** After the re-run, assert something only the re-emit produces. For example: the
  `error_analysis` deliverable exists (a GUI mark does not write it), or `errors/*.parquet` has a
  newer `mtime_ns` than it had before the re-run.

### M-6. `RecipeState` and `QcRecipe` disagree on a failed retirement

- **Evidence.** When the unlink after the publish fails, `RecipeState._retire_old_typed_sibling`
  (`analysis/_recipe_state.py:1178-1199`) logs the failure and `save()` returns `True`.
  `QcRecipe` returns `False` there (C9 report, "Deviations"). Both write the same
  `deliverables/pipeline.pht-pipe.json`. The divergence is documented and harmless: resolvers
  prefer the canonical name. But two writers of one file now report the same disk state
  differently.
- **Fix.** Pick one rule and apply it to both writers. Logging and returning `True` is the better
  rule, since the edit did reach disk.

## Out-of-scope observations (not counted)

- **A plain-`.json` tuning spec is still offered as a pipeline.** `TUNING_CONFIG_SUFFIXES` includes
  `.json`, and the classifier's peek matches the `pipe_cfgs` a spec embeds. So `search.json` is
  listed and classified `has_pipeline_json`. No suffix test can tell the two apart. Only a content
  peek for a tuning spec's top-level keys could. The canonical and legacy typed spellings are all
  refused (C9's 17-case table, M1-M5).
- **Pre-existing, and the inverse of M-1:** a deliverables snapshot satisfies
  `reference_metadata_requirement` even with `--overwrite` checked. The CLI refuses `--overwrite`
  without `--metadata` for a reference pipeline (`_refuse_unusable_reference_table`). The GUI
  shows no alert and the CLI refuses at launch.

## Focus-by-focus answers

1. **Suffixes.**
   - No canonical or legacy tune, op or colour-checker name passes `is_pipeline_config_path`
     (`sdk_/_io_constants.py:167-206`). The legacy forms end in no pipeline suffix. `ff51fa9b5`'s
     removal of their redundant exclusion is correct, and the parametrised test still refuses all
     three legacy forms and the upper-case ones.
   - No real pipeline is hidden. `pipeline.json`, `.json.pht-pipe` and upper case all pass, because
     `has_config_suffix` lowercases both sides.
   - Every mounted listing surface uses the predicate: both builder Load wrappers, the run console's
     picker, the hand-off banner and the classifier.
   - `RecipeState`'s cleanup derives the old name with `old_typed_config_sibling(self.path)`, where
     `self.path` is always `pipeline_json_path(...)`, the canonical name (`_recipe_state.py:910,
     1011`). For a plain name that function returns `None`, so `pipeline.json` cannot be removed.
     Two tests pin this.
2. **TSV pickers.**
   - The Excel case passes: BOM and a quoted tab, through both Browse and the preflight. The R case
     fails (I-1).
   - With both snapshots present, the resolver's text is shown and Run disabled (MP2 kills its
     removal), but more widely than the CLI refuses (M-1).
   - No GUI module writes `deliverables/metadata.*`. A grep finds only
     `resolve_metadata_snapshot_path` reads and the dead MergeMetadata default.
3. **Curation of a run with failures.**
   - The bound check reads `run_failed_images`, frozen with `run_state`.
   - The fresh and verified checks read through `_judge_mutation`, which returns `(permits, N)` from
     one verdict. That deviation is sound: two calls would hash the proof twice, and the two answers
     could describe different instants.
   - N is compared bound against fresh and fresh against verified, each with its own message, so
     neither comparison can stand in for the other.
   - Deleting any one permission check opens no write, because a later check still refuses. C11's
     tests match each check's own message, so each deletion is still caught.
   - **The race with a CLI re-run:**
     - A local re-finalize rewrites the master, which `snapshot_is_current` re-stats.
     - A repair that is not yet re-finalized flips the verdict's source set.
     - A SLURM run trips `active_run_is_currently_running`.
     - The window left is between compare and write (M-4).
   - **D11:** labels survive and `errors/` exists. The mirror is reseeded uncurated, Parquet and TSV
     together, and the reseed is checked by an independent reader. The stale session publishes
     nothing. After a refresh, the next guarded write re-applies the labels.
   - **R17:** the old GUI refused every `failed` run, so no old-GUI-curated failed tree can exist.
     PA5 does not interact with R17.
   - **D17:** accepted as recorded, with the curation addendum in M-4.
   - **Wrongful refusals:**
     - I found none for a confirmed run.
     - A curation write leaves the verdict, identity, diagnostics and every enforced descriptor
       unchanged (tested over the fixture and over a real CLI run). The same binding therefore
       re-authorizes, as it does for a complete run.
     - An all-failed run (D16) cannot bind at all, because `core_readable` requires a marker. That
       is correct: it has nothing to curate.
4. **The rename.**
   - `git grep run_is_complete` over `src/`, `tests/` and `docs/source/` finds nothing.
   - The remaining hits are the plan, spec and artifact HTML describing the rename, and the
     unrelated historical `current_run_is_complete`.
   - `tracked_state.md`'s three new rows cite lines I checked against `0ff07b1dc`: `:370`, `:445`,
     `:710`, `:72`, `:191`, `:225` and `:106` are all exact.
5. **Function-level imports.** All three were found (M-3). The startup-import guards pass in the
   gate above.
6. **Test quality.**
   - The mutation reports hold up. C9 killed 18 of 18 and C10 11 of 11. C11 killed 7 of 7, by
     message, which is honest.
   - Conjuncts left unpinned:
     - the R TSV case (I-1);
     - the two-snapshot refusal for a non-reference pipeline, process mode and `--overwrite` (M-1);
     - the end-to-end re-emit (M-5, MP1 survives);
     - a confirmed run relaunched with a live owner (D10). Structurally it is refused, because
       completion becomes `active` and the verdict is `None`, but no test pins it;
     - "same N, different failed set". Other checks catch it (a repaired image's store changes the
       inventory and the proof's source set), but no test names it.

## Only the user can decide

1. **Curation against a local CLI re-finalize (M-4).** Accept the window and add curation to
   R14/D17's text and to the tutorial and DVC how-to sentence, or have curation take the CLI's
   aggregate publication lock around its mirror write. The lock is a small code change, and it
   closes the window at finalize granularity.
2. **The two-snapshot refusal (M-1).** Mirror the CLI's mode and `--overwrite` conditions, which
   needs the mode and flags passed in, or keep the conservative refusal with corrected wording.
3. **R row-named TSVs (I-1).** Refuse them in every reader, which is what the CLI does today, or
   accept R's row names as pandas does. Accepting is a behaviour change to the CLI's
   `read_metadata_csv` and to the snapshot validation, and so outside PR A. Refusing is local to the
   Browse reader.
