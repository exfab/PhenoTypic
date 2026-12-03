# PR A (#286) x `main` (#282 via #287): the merge

**Merge commit:** `91c7f70e3`. Parents: `57946f8a3` (PR A, backed up as
`prA-pre-main282-merge`) and `dab321874` (`origin/main`, #287, holding #282). It is one
`git merge --no-ff`, not a rebase: #282 merged to `main` first, so spec §1 step 4's
obligation (R13) is met here, in PR A, instead of in #282.

**Rules applied (the lead's brief):**
1. Where both sides fixed the same behaviour, PR A's spec'd version is kept after #282's was read.
2. Every #282 addition PR A lacked is kept.
3. `_cli_wait.py` keeps PA4's rule-3 composition alongside #282's drain and U15/U16 rules.
4. In tests, PR A's stronger assertions are kept, plus #282's extra cases.
5. Docs are unioned.

## Conflicted files (27)

| File | Resolution | Notes |
|---|---|---|
| `src/phenotypic/_cli/_cli_wait.py` | **union** | `wait_for_run` keeps #282's U15 frozen-outcome drain (`ended`, `_ledgered_jobs`) and decides each poll through PR A's `_ended_outcome`, so rule 3 composes `run_finished_with_failures` (D14). `generation=` reaches `_report_outcome`. **Composition fix:** git auto-placed #282's U16 "this submission ended unfinished: `<terminal_error>`" branch *after* PR A's `published_proof` arm. The SLURM measure finalizer stamps the aggregate proof with the epoch before `mark_generation_failed(..., closed_by=FENCE_CLOSED_BY_FINALIZER)`, so the D14 gap wording would have hidden the finalizer's reason. That breaks `test_measure_pass_completion.py::test_a_same_pipeline_stage4_stall_exits_5`, which asserts "ended unfinished". The U16 branch now comes first, gated on `not cancelled`, which keeps #282's cancel-before-terminal precedence |
| `tests/unit/cli/test_cli_wait.py` | **union** + new tests | PR A's PA4 block and #282's U15 drain block. New rebase-gate tests: `test_finished_run_outcome_is_5_for_a_finalizer_fence_with_terminal_status`, `test_the_u16_line_is_not_shadowed_by_the_published_proof_variant`, and `test_the_ledger_drain_keeps_the_composed_rule_3_outcome[1-3, None-5]` |
| `src/phenotypic/_gui/run_console/_slurm.py` | **PR A** | **Behaviour disagreement.** #282 (`e8cb451bd`) treated exit `0` like `4`. PR A (spec PA1 table, user-approved) returns `SlurmFinishedWithoutSubmission` for `0`/`3`. Lead confirmed PR A |
| `tests/unit/gui/run_console/test_slurm.py` | **PR A** | #282's `{SUBMITTED, COMPLETE}` parametrization of `test_submit_slurm_returns_array_job_id` pinned the behaviour above and is dropped. #282's duplicate `RunExitCode` import is dropped |
| `src/phenotypic/_gui/run_console/_callbacks.py` | **PR A** | **Behaviour disagreement.** #282 checked the deliverables snapshot before the picked table, so two snapshots plus a picked table refused with the resolver's raw text. Git auto-merged that block in ahead of PR A's. It is removed: PR A checks the picked table first and gives `BOTH_METADATA_SNAPSHOTS_MESSAGE` (M-1, a lead decision). #282's two new `test_reference_requirement.py` tests hold under PR A's order |
| `src/phenotypic/_gui/run_console/_request_safety.py` | **PR A** | Wording only; PR A also names a bad suffix |
| `src/phenotypic/_gui/builder/_directory_browser.py` | **union** | #282's `_matches_file_extensions` (a typed config judged by its full suffix, for every `directory_tree` caller, the unmounted tune pickers included) **and** PR A's `predicate`. The comment and docstring now describe both |
| `src/phenotypic/_gui/shell/_classifier.py` | **PR A** | `is_pipeline_config_path`; equivalent to #282's for `PIPELINE_EXTS` |
| `tests/unit/gui/shell/test_classifier.py` | **union** | PR A's parametrized typed-suffix test, and #282's `test_tuning_spec_with_an_embedded_pipeline_is_not_a_pipeline` |
| `src/phenotypic/_gui/results_viewer/_curation_labels.py` | **PR A** | Import list and the fingerprint (no `mirror_csv`). **Auto-merge fix:** #282's `write_tsv(curated, mirror_tsv)` *before* the Parquet is removed, because it broke PR A's Parquet-first, failed-TSV-unlinks semantics (PA5, I7). The file now equals PR A's |
| `src/phenotypic/_gui/results_viewer/_measurement_source.py` | **PR A** | `declared_measurement_table_path` follows the same rule as #282's `latest_measurement_run` (`record_less_measurement_table`). #282's unused import is dropped |
| `src/phenotypic/_gui/shell/_metadata_context.py` | **PR A** | R row-name refusal (review-pa4-pa5 I-1). #282's auto-merged "No metadata table selected" labels are kept |
| `src/phenotypic/_gui/shell/_source_picker.py` | **PR A** | #282's auto-merged modal title "Pick metadata table" is kept |
| `src/phenotypic/_gui/tune/_setup_authoring.py` | **union** | One suffix definition, #282's `_config.TUNE_METADATA_SUFFIXES`, which `SETUP_METADATA_SUFFIXES` aliases. #282's `_PIPELINE_SUFFIXES` accepts a legacy `.json.pht-tune` (G6). PR A's `TUNING_SPEC_TYPED_SUFFIXES` loader. #282's message "CSV, TSV, or Parquet" (matches the placeholder and `tuning.md`) |
| `src/phenotypic/_gui/tune/_layout.py`, `tune/_callbacks.py` | **#282** | `TUNE_METADATA_SUFFIXES` from `_config` at module scope; PR A's import of `SETUP_METADATA_SUFFIXES` is dropped (spec §12 M-3 updated) |
| `src/phenotypic/_gui/tune/_validation.py` | **PR A** | Equivalent suffix sets |
| `src/phenotypic/analysis/qc/_expected_vs_detected.py` | **PR A** | Equivalent. #282's duplicate private `read_delimited` import is dropped. #282's `test_supervised_scorer.py` TSV test is kept |
| `tests/e2e/gui/test_tune_setup_run.py` | **PR A** | `*.setup.pht-tune.json` glob. #282's auto-merged canonical file names are kept |
| `tests/unit/gui/results_viewer/test_measurement_join_migration_run.py`, `test_measurement_routes.py`, `test_measurement_source.py` | **PR A** | The same reds fixed both ways; PR A's use `declared_measurement_table_path` |
| `tests/unit/gui/test_curation_does_not_unfence_the_run.py` | **PR A** + #282's extra assertion | `required_outputs` is `{master_parquet, measurements_tsv, measurements_parquet}` (PA8 retires the CSV). #282's "four artifacts / three mirror files" docstrings are reverted. #282's TSV-reads-back-as-the-Parquet assertion is kept |
| `src/phenotypic/_cli/CLAUDE.md` | **union** | The exit-5 row names #282's U7/U15/U16 causes and PR A's D14 and stale-master cases. One sentence on the U16 line's precedence |
| `src/phenotypic/_gui/CLAUDE.md` | **PR A** | Constants block. Also the staged-orchestration readers row (below) |
| `src/phenotypic/_gui/FEATURES.md` | **union** | #282's relabelled "Metadata CSV store" / "Metadata table picker" rows plus PR A's "TSV metadata pickers" row. PR A's curation, curated-TSV, failures-curation, badge, Colony picker and reference-metadata rows. #282's Tune Setup rows and its "Run analysis button" row (TSV, which `_emit_analysis_outputs` writes) |
| `docs/source/contrib_guide/tracked_state.md` | **union** | PR A's GUI consumer rows, #282's `_cli_wait` `terminal_status` row, and #282's three staged-controller / Stage-4 rows. The `_run_snapshot` row notes the U16 line's precedence. The `_foreign_run_conflict` row gains the active-fence branch |

## Auto-merged files touched by both sides

`git diff --name-only $(git merge-base 57946f8a3 dab321874) dab321874`, intersected with PR
A's files, gives 45 paths. The 18 that merged cleanly were read:

| File | Finding |
|---|---|
| `_gui/results_viewer/_output_root.py` | **Fixed:** `_consumed_state_snapshot_paths` listed `mirror_tsv` twice (#282 appended it; PR A had already added it) |
| `_gui/shell/_runs_registry.py` | #282's `_foreign_run_conflict(mode=)` active-fence claim path merged into PR A's rewritten gate. Kept as a **PA11 amendment** (below) |
| `_gui/analysis/_recipe_state.py`, `_gui/_config.py` | #282's old-typed-sibling cleanup and `TUNE_METADATA_SUFFIXES`; compatible. **Wrong for `_recipe_state.py`** (review C1): #282's inline unlink landed inside PR A's publish `try`, beside `_retire_old_typed_sibling`; removed in `51303c695` |
| `_cli/_cli_completion.py`, `_cli_interactive.py`, `_cli_output_manager.py`, `_cli_preflight.py`, `sdk_/__init__.py`, `sdk_/_io_constants.py`, `sdk_/ngff_.py` | #282's Stage-4 / measure additions are disjoint from PR A's. The proof's `required_paths` stays PR A's (no CSV). No #282 line writes or reads `measurements.csv` |
| `CLAUDE.md`, `docs/source/api_reference/cli_reference.rst` | Stage-4 text; compatible |
| `tests/e2e/gui/builder/test_preview_redraw_paths.py`, `tests/e2e/gui/test_qc_tab.py`, `tests/unit/gui/shell/test_runs_registry.py`, `tests/unit/gui/tune/test_setup_authoring.py`, `tests/unit/gui/tune/test_validation.py` | #282's added cases kept. They pass under PR A's code (see verification) |

## PA11 amendment: the active-fence claim path (lead's call, option a)

- **Origin.** #282 `e8cb451bd` ("Restore GUI compatibility with the new run artifacts").
- **Test.** `tests/unit/gui/shell/test_runs_registry.py::test_a_restored_lifecycle_allows_run_only_after_scheduler_confirms_termination`. It is parametrized over the scheduler answer {False, True, None}: the output is claimable only for False, and the lifecycle file stays byte-identical.

**What it allows.** `_foreign_run_conflict(output_dir, mode=)` returns `None` for
`completion == "active"` only when all of these hold:
- `mode` is `local`, `slurm` or `validate`;
- the owner check in `_assert_output_claimable_locked` already passed. It runs first, so a non-terminal GUI owner with no proof of death still refuses: every GUI SLURM launch, and a live pid;
- `_retirable_active_fence`: the fence is active, its mode is `ordinary`, `recompile` or `staged-*`, and it has no `owner_kind`;
- `unledgered_active_fence` is `None`: the generation has a ledger row;
- `live_slurm_job_ids` is empty: the scheduler reports every ledgered job ended, nothing is `unverified`, and no `intent`/`blocked` token is unresolved.

It is the evidence the forward CLI's `retire_dead_lifecycle_fence` accepts: a fence restored by `dvc checkout`, or a finalizer killed outside PhenoTypic. The GUI writes nothing; its launched CLI retires the fence. It never claims a generation the scheduler reports live or cannot verify.

**Residual, which the CLI shares.** A submitter that has written an `intent` row but whose `sbatch` has not reached `squeue` is not seen. The GUI's own launch then retires the fence and mints a new generation, and the late submitter is fenced out by the generation compare.

**Recorded in:**
- spec PA11's `active` row and a new §12 table;
- the plan README's Execution amendments;
- `_gui/CLAUDE.md`'s readers table;
- `tracked_state.md`'s `_foreign_run_conflict` row.

## What was kept from #282 that PR A lacked

- Stage 4 and `--embed-stage`.
- Measure-mode recovery (U16–U18, the measure-done marker).
- The waiter's ledger drain (U15).
- The Ubuntu 24.04 Playwright pin (`744238c01`).
- In Tune: export, run-root and winner canonical names, with old-sibling cleanup.
- TSV ground truth in the expected-count scorer (`30182daff`).
- DINO model and processor pinning (`937ad697b`).
- The restored-fence claim path.
- A legacy `.json.pht-tune` accepted in Tune Setup.
- Typed-suffix filtering for every `directory_tree` caller.

## Verification

- **Environment:** `uv sync --group dev --group test-qt --group docs --extra gui --extra napari --extra tune --extra topology` (no change).
- **Lint and ledgers:**
  - `uv run ruff check` on every resolved `.py` and `_output_root.py`: All checks passed (after renaming one `l` in a new test).
  - `scripts/check_features_md.py --strict`: exit 0 ("309 shipping of 490 rows").
  - `scripts/check_workflows_md.py -v`: exit 0 ("14 workflows, 14 capture functions, 14 dispatched").
- **Tests** ran as Slurm jobs on the merge tree, each `pytest -q -p no:randomly -o addopts= -m "not slow" -n 32 -rfE`. Logs are in `/bigdata/exfab/anguy344/gate-results/guiplan/merge282/`, file lists in `lists/`.
  - **Coverage:**
    - every conflicted test file;
    - every test file importing a resolved module (167 files);
    - all of `tests/unit/cli` matching `stage4|embed_stage|measure` (126 files), with `test_cli_wait.py` in full;
    - the 13 inherited reds by node id;
    - the three startup-import guards.
  - `tests/e2e/gui/test_tune_setup_run.py` skips without `PLAYWRIGHT=1` (its module-level skip aborted the first `gui_00` collection, so `gui_00` was re-run without it). Spec §6 drops the tune e2e specs from the gate.

  | Job | Shard | Result |
  |---|---|---|
  | 32675143 | cli_00 (65 files) | 2 failed, 1552 passed, 7 xfailed |
  | 32675144 | cli_01 (62 files) | 1 failed, 2706 passed, 41 skipped, 5 xfailed |
  | 32675685 | gui_00b (67 files) | 1 failed, 1142 passed |
  | 32675146 | gui_01 (72 files) | 1 failed, 1316 passed, 5 skipped, 2 xfailed |
  | 32675147 | 13 reds + 3 startup guards | **264 passed** |

- **Every red attributed** (none is from the merge):

  | Test | Attribution |
  |---|---|
  | `tests/unit/cli/test_cli_figures_run_date.py::test_a_staged_step_builds_its_manager_from_the_recorded_call[1]`, `[3]` | **Inherited from `main`.** Fails identically alone at `dab321874` (job 32675689) and on the merge (32675686): `module 'phenotypic._cli._cli_staged_slurm_worker' has no attribute 'ImagePipeline'` |
  | `tests/unit/cli/test_measure_pass_completion.py::test_stage4_measure_failure_supersedes_an_older_migrated_record[local]` | **Inherited from `main`.** Fails identically alone, file-wide, at `dab321874` (32676126: 1 failed, 17 passed) and on the merge (32676125: 1 failed, 17 passed): `assert ('pending', '...ation failed') == ('failed', 'ValueError')` |
  | `tests/unit/gui/run_console/test_slurm.py::test_streamed_submitter_timeout_stops_pipe_inheriting_descendant` | Load flake: passes alone on the merge (32675686) |
  | `tests/integration/gui/test_run_console_callbacks.py::test_immediate_local_exit_terminalizes_allocated_generation` | Known pre-existing timing issue (`known-issues.md`: a 10 s deadline on a real subprocess) |

- **Inherited reds** (added by the merge-review fixes, `review-merge-main-282-fixes.md`). Each
  fails identically at `dab321874` alone, so `main` carries it, and each is in
  `gate-results/guiplan/known-issues.md`:

  | Test | Cause | Evidence |
  |---|---|---|
  | `tests/integration/cli/test_lifecycle_publication_races.py`: `test_stage1_root_replace_holds_generation_lock_until_commit`, `test_stage2_token_replace_holds_generation_lock_until_commit`, `test_stage3_token_delete_holds_generation_lock_until_commit`, `test_stage2_shard_reraises_inactive_without_failure_outcome` | `_cli_staged_slurm_worker` has no `ImagePipeline` attribute to patch (`:122`) | job 32677980: 4 failed, 3 passed on each tree. The verification above missed them: this file imports no resolved module |
  | `tests/unit/cli/test_cli_figures_run_date.py::test_a_staged_step_builds_its_manager_from_the_recorded_call[1]`, `[3]` | the same missing attribute | 32675689 (`dab321874`), 32675686 |
  | `tests/unit/cli/test_measure_pass_completion.py::test_stage4_measure_failure_supersedes_an_older_migrated_record[local]` | `('pending', …) == ('failed', 'ValueError')` | 32676126 (`dab321874`), 32676125 |

  The **"none is from the merge"** line above was wrong for one test,
  `test_recipe_state_retires_old_typed.py::test_a_failed_retirement_still_reports_the_publish`,
  which the auto-merged `_recipe_state.py` turned red (review C1, fixed in `51303c695`).
- **mypy** over the 17 resolved modules: `Success: no issues found in 17 source files` on both the merge tree (32675687) and `dab321874` (32675690), each with `--no-incremental`. A first incremental run on the merge tree (32675148) reported 18 errors, all in modules neither side changed (`_grid_inference_mixin.py`, `util/image_metrics.py`, …). They came from the worktree's stale `.mypy_cache`; the clean re-run clears them. No new errors.
- **Artifacts:** `design.html` and `plan.html` were re-rendered with the README's commands. Each is `cmp`-identical to a fresh render.
