# C11 · PA5 Task 1, curation of a run that finished with failures: mutation check and gates

**Commit under test:** `af1c5d969` (`feat(gui): curate a run that finished with failures through
run_permits_mutation (#283 PA5 T1)`), branch `feat/gui-dvc-followups`, parent `97fb6a8e5`.

## Red first

Slurm job `32641341` (batch), the new tests over the `97fb6a8e5` source plus the four renamed test
references: **16 failed, 74 passed**. Each failed for the intended reason:

- `OutputRoot` had no `run_permits_mutation` (the four renamed references and the new tests) and no
  `run_failed_images`; `OutputMutationReceipt` had no `failed_images`; `_mutation_guard` had no
  `run_finished_with_failures` to monkeypatch;
- the guard refused a confirmed run with `curation blocked: run state is failed.`
  (`test_the_guard_authorizes_a_confirmed_run`, the curation-fence test, and the D11 re-run test at its
  first guarded write);
- `output_mutations_disabled` was `True` for a confirmed run;
- the flip-at-each-resolve tests never reached a deep resolve, because the bound check refused first.

`test_a_verdict_that_flips_between_bind_and_write_is_refused` passed before the change (the old guard
refused every failed run). Its value is as a regression pin, and M2 below shows it fails once the
fresh check goes.

## Green

Job `32641436`: the six task files (`test_mutation_guard.py`, `test_output_discovery_contracts.py`, both
`test_output_root.py`, `test_curation_does_not_unfence_the_run.py`, `test_curation_labels.py`):
**130 passed**. That includes the D11 test, a real `run_cli` over `tiny_inputs_one_bad`, twice.

## Gates

- **Affected surface**, job `32641718` in the detached worktree `gate-worktrees/c11-af1c5d969`
  (`dirty=0` at start and end): the 70 files from `grep -rlE "_mutation_guard|_output_root|_curation_labels|_qc_tab"`
  over `tests/` (excluding `e2e`/`migration`) plus every `tests/gui/results_viewer/` test file
  (list `gate-results/guiplan/c11/surface.txt`), together with the plan's Step 4 directories
  `tests/unit/gui/results_viewer`, `tests/unit/gui/analysis` and `tests/gui`:
  **1793 passed, 9 skipped, 7 xfailed**. No failure, known or new.
- **Lint:** `ruff check --fix` on the three source modules and five test files: clean.
- **mypy** (job `32641437`) on `_mutation_guard.py`, `_output_root.py`, `_processing_inventory.py`:
  20 errors, all in modules this change does not touch (`_grid_inference_mixin.py`, `image_metrics.py`,
  `_reference_metadata.py`, ...); none in the three changed modules.

## Mutation table

Harness `gate-results/guiplan/c11/mut/mutate.py`, log `mut/32641719.log`, detached worktree
`gate-worktrees/c11-af1c5d969` at `af1c5d969` (`dirty 0` before and after; baseline **10 passed**).
Each mutant **deletes** one check or disjunct by exact-anchor replacement, then is restored from the
saved bytes, with the SHA-256 compared. The `afterany` job `32641720` removes the worktree.

| # | File | Mutant | Tests that must fail | Failed | Result | Summary |
|---|---|---|---|---|---|---|
| M1 | `_mutation_guard.py` | deletion: the bound `run_permits_mutation` check (authorize, bind) | test_the_guard_refuses_an_unresolved_failed_run, test_the_guard_refuses_a_stale_publication | 2/2 | killed | 2 failed in 23.66s |
| M2 | `_mutation_guard.py` | deletion: the fresh `run_permits_mutation` check (authorize, fresh deep state) | test_a_verdict_that_flips_between_bind_and_write_is_refused, test_a_verdict_that_flips_at_each_deep_resolve_is_refused[fresh] | 2/2 | killed | 2 failed in 23.57s |
| M3 | `_mutation_guard.py` | deletion: the verified `run_permits_mutation` conjunct (authorize, verified deep state) | test_a_verdict_that_flips_at_each_deep_resolve_is_refused[verified] | 1/1 | killed | 1 failed in 23.39s |
| M4 | `_mutation_guard.py` | deletion: the bound-vs-fresh failed-count check | test_a_fresh_verdict_whose_n_differs_refuses | 1/1 | killed | 1 failed in 23.40s |
| M5 | `_mutation_guard.py` | deletion: the fresh-vs-verified failed-count check | test_a_verified_verdict_whose_n_differs_refuses | 1/1 | killed | 1 failed in 23.47s |
| M6 | `_output_root.py` | deletion: `OutputRoot.run_permits_mutation`'s confirmed-run disjunct | test_the_guard_authorizes_a_confirmed_run, test_persistent_controls_are_enabled_for_a_confirmed_run | 2/2 | killed | 2 failed in 23.67s |
| M7 | `_processing_inventory.py` | deletion: the inventory reuse rule's confirmed-run arm (back to complete only) | test_a_confirmed_run_gets_an_exhaustive_reusable_inventory | 1/1 | killed | 1 failed in 22.71s |

**7 of 7 killed.** M1 to M3 are the three the plan names (bind `:121`, fresh `:140`, verified `:170` at
the old line numbers). M4 to M7 cover the rest of what this change added.

**How M1 to M3 are killed.** Each is killed by the refusal **message**, not by a write going through. With
one permission check deleted, a later check still refuses, under its own message:

- M1: the exhaustive-inventory check (`this read-only binding does not carry an exhaustive processing
  inventory`). The inventory and the bound check use the same predicate, so an unconfirmed run at bind
  also gets a `read_only_bounded` inventory;
- M2: the bound-vs-fresh N check (`the failed image count changed from 2 to None after this snapshot was bound`);
- M3: the fresh-vs-verified N check (`... from 2 to None while processing artifacts were verified`).

So deleting any one of the three checks opens no write. The tests match each check's own message so that
each mutant is still visible. The plan names this outcome for the flip test: "the message names the
completion".

## Deviations

- **`authorize` reads the fresh and verified verdicts through `_judge_mutation`, not by calling
  `run_permits_mutation` directly.** The guard needs two answers about one instant: whether the write is
  permitted, and N for the receipt and the comparisons. Calling `run_permits_mutation` and then
  `run_finished_with_failures` again would read and hash the aggregate proof twice at each point, and the
  two reads could describe two different instants (N1). `_judge_mutation(state, output_dir)` returns
  `(permits, N)` from one verdict, and the public `run_permits_mutation` is defined as its first
  element. The bound check is `self.output_root.run_permits_mutation`, as planned. M2 and M3 delete the
  `fresh_permits` and `verified_permits` checks, which are the plan's two `run_permits_mutation` calls.
- **The bound N is recorded at discovery** as a new `OutputRoot.run_failed_images` field (default
  `None`). The `OutputRoot.run_permits_mutation` property reads it and does not re-ask the verdict at
  authorize time, where it would judge a bind-time state against the proof as it stands now. It is
  computed in `_discover_snapshot` beside the inventory, so a discovery retry recomputes it with the
  re-resolved state.
- **Function-local imports.** `_output_root.py` and `_processing_inventory.py` import
  `mutation_failed_images` and `run_permits_mutation` from `_mutation_guard` inside the function. A
  module-level import would be circular: `_mutation_guard` imports `_output_root`, which imports
  `_processing_inventory`.
- **A second N comparison**, fresh against verified, with its own message, beyond the plan's bound
  against fresh. Spec PA10 item 1 says any change of the verdict between the points refuses. Folding
  this comparison into the verified block's conjunction would let it stand in for the verified permission
  check, and M3 would survive.
- **Plan pseudo-code adapted to the real helpers:** `run_cli(inputs, out)`, not `run_cli(argv)`;
  `publish_verified_image` for `publish_image_success_for`; unresolved and stale trees built with
  `build_run_with_failures(unresolved_stems=...)` and `bump_metadata_snapshot_digest` (no
  `drop_success_record` helper exists).
- **Enforced descriptors.** The fixture tree's proof carries no `metrics_json` or `schema_json`
  (`publish_aggregate_snapshot` lists them only when the files exist). The curation-fence test therefore
  asserts **every** enforced descriptor in that tree (`master_parquet`), read from the marker. The plan's
  literal set, `{"master_parquet", "metrics_json", "schema_json"}`, is asserted in the D11 test, whose
  real CLI run publishes both summaries, right after its first curation write. That assertion was added in
  the follow-up commit that carries this report. It was re-run alone (job `32642171`,
  `test_curation_labels.py`: **43 passed**), and it does not affect the mutation table, whose mutants none
  of the D11 test's assertions target.
- **Extra pins**, beyond the plan's list: a complete run's receipt has `failed_images is None`; the
  inventory is persisted and reused on a second bind (`cache_hit`); an unconfirmed failed run stays
  `read_only_bounded`; after a curation write the guard authorizes the same run again; and in the D11
  test, a write from the session bound before the re-run publishes nothing (re-review C4 note). The D11
  test reads the mirror through `pyarrow` and through `pandas` (`sep="\t"`, `dtype=str`) and requires the
  Parquet and the TSV to agree.

## Out of scope, observed

- `shell/_binding_ui.py:233-245` prints the binding notice "Consistency: failed." for a confirmed run
  that the viewer now lets the user curate. It is informational text, not a write gate. It is left for
  PA6's wording pass.
