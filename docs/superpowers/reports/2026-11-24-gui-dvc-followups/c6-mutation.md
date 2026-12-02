# C6 mutation check: the CLI retires `measurements.csv` (#283 PA3 T1)

**Tree:** `feat/gui-dvc-followups` @ `fc2f67511` (the T1 commit).
**Harness:** `/bigdata/exfab/anguy344/gate-results/guiplan/c6/mut/mutate.py`, Slurm job
`32633551` (`batch`, node `c07`, log `/bigdata/exfab/anguy344/gate-results/guiplan/c6/mut/mut-32633551.log`,
JSON `.../c6/mut/mutants.json`).

**Procedure.**
1. The mutants ran in a **detached worktree** at `fc2f67511`
   (`/bigdata/exfab/anguy344/gate-worktrees/c6-fc2f67511`). The shared checkout, and the PA1 file
   `sdk_/_run_state.py` in it, were never mutated. The job printed `dirty=0` at start and at end,
   and `phenotypic` imported from the detached tree's `src/`. An `afterany` job (`32633552`)
   removed the worktree.
2. For each mutant, the harness saved the file's bytes and applied one edit (exactly one
   occurrence, asserted). It ran the named killer tests, then restored the saved bytes in a
   `finally` and checked the sha256. It never used `git checkout --`.
3. **Control.** The six killer tests, unmutated, after the four mutants: `6 passed`.

Committed blob hashes, which match the shared checkout:
- `_cli/_cli_output_manager.py` `63467932…650e98`;
- `sdk_/_run_state.py` `7ffb2a3b…2c15a3`.

## Mutation table

| # | Mutant | Killer tests | Result |
|---|---|---|---|
| a | **Deletion:** `"measurements_csv"` dropped from `_GUI_WRITTEN_PROOF_DESCRIPTORS` (`sdk_/_run_state.py`) | `test_deliverables_tsv.py::test_a_pre_pa8_proof_still_validates_after_the_csv_goes` | **killed** (`1 failed`) |
| b1 | **Deletion:** `if not tsv_published: return` removed from `_seed_measurements`, so the CSV is retired whether or not the TSV write succeeded | `test_tsv_cutover_old_tree.py::test_a_failed_tsv_write_keeps_the_old_csv` (recompile end to end), `::test_a_seed_with_a_failed_tsv_write_keeps_the_csv` | **killed** (`2 failed`) |
| b2 | **Reorder (not a deletion):** the retirement block is moved ahead of the TSV write | `::test_a_finalize_retires_an_old_csv_after_the_tsv` (recompile end to end), `::test_with_no_guard_the_retirement_still_follows_the_tsv`, `::test_the_retirement_runs_inside_the_commit_guard` | **killed** (`3 failed`) |
| b3 | **Deletion:** the `commit_guard` wrapper around the retirement is removed (`retire_stale_csv()` called bare) | `::test_the_retirement_runs_inside_the_commit_guard` | **killed** (`1 failed`) |

Mutants **a** and **b1/b2** are the plan's (PA3 T1 Step 6: the pre-PA8 descriptor, and the CSV
retired "before, or regardless of, the TSV write"). "Before" cannot be expressed as a deletion,
so b2 is a reorder, which the table says. **b3** is an extra: it is the guard conjunct of M5.
None survived.

**Scope of mutant a (review-pa3 M-4).** "A pre-PA8 proof still validates" holds for
`_run_state._valid_aggregate_proof`, the GUI and run-state reader behind `aggregate_proof_is_current`,
which skips `_GUI_WRITTEN_PROOF_DESCRIPTORS`. The CLI's `valid_aggregate_snapshot` hashes every
descriptor and still refuses any curated tree, by O-3's design, so the next forward continuation of
such a tree re-finalizes (D11).

**Why b1 is killable.** Both killer tests use a #281-era tree that already holds a
`measurements.tsv` beside the `.csv`. On a pre-#281 tree with no `.tsv`,
`remove_stale_csv_sibling` would return `False` for want of a TSV, and b1 would survive the test
by accident.
