# Fixes for the review of the #286 x `main` merge (`91c7f70e3`)

**Review:** `review-merge-main-282.md` (`b5728b9c0`). **Branch:** `feat/gui-dvc-followups`.
**Commits:**

| SHA | What |
|---|---|
| `51303c695` | Code and tests: C1, the coexisting-duplicate sites, I2's three tests, m1, m2, m3; the module docs |
| `d617f1eed` | Spec, plan README and both artifacts for I1 (user decision); `merge-main-282.md`'s inherited reds |
| `55a0158db` | N7 under I1: spec, `_gui/CLAUDE.md`, the SLURM run tutorial; spec re-rendered |
| this file's commit | This report |

All verification ran as Slurm jobs in detached worktrees at `51303c695`
(`gate-worktrees/fixm286-51303c695` for tests, `fixm286-51303c695-mut` for mutants only),
synced with `--group dev --group test-qt --group docs --extra gui --extra napari --extra
tune --extra topology`. Logs: `/bigdata/exfab/anguy344/gate-results/guiplan/fixm286/`
(`jobs.txt` maps names to job ids).

## C1 (Critical): fixed

`_gui/analysis/_recipe_state.py` now equals PR A's `57946f8a3` byte for byte
(`git diff 57946f8a3 -- <file>` is empty): #282's inline unlink inside the publish `try` and
the duplicate `old_typed_config_sibling` import are gone; `_retire_old_typed_sibling` does
the work. `test_recipe_state_retires_old_typed.py::test_a_failed_retirement_still_reports_the_publish`
passes in the surface run (shard s05, job 32679214, whose five reds are all inherited; see below). Ruff reports no
F811 (job 32679221: `All checks passed!` over the 97 changed `src` files and the five edited
test files).

## Coexisting duplicates: the sweep

Method: for each of the 45 paths both sides changed, `git diff 57946f8a3 91c7f70e3` (the
#282 lines the merge brought into PR A's files) and `git diff dab321874 91c7f70e3` (the
reverse), read hunk by hunk; `ruff --select F811,F601,F602,F401,F841` over every
both-changed `.py`; a script listing every line (over 40 characters) that occurs twice in
the merge but twice in neither parent; and a grep for each helper both sides could have
written (`old_typed_config_sibling`, `_retire_old_typed`, `publish_typed_config`, the
metadata and tuning suffix constants).

| Site | Both sides' versions | Action |
|---|---|---|
| `_recipe_state.py` save | #282's inline unlink + PR A's `_retire_old_typed_sibling`, and two imports | **Fixed** (C1) |
| Publish-then-retire-old-typed-sibling | PR A's `RecipeState`/`QcRecipe` log a failed unlink and report success (review-pa4-pa5 M-6); #282's GUI Tune `_export.publish_typed_config` raised it, so a winner, export or space spec that was published reported a failure (C1's class of bug) | **Fixed:** `publish_typed_config` logs, as PR A's rule says. New test `test_export.py::test_a_failed_retirement_still_reports_the_export`, mutation-proven below |
| Tune Setup metadata suffixes | #282's `_config.TUNE_METADATA_SUFFIXES` and PR A's `SETUP_METADATA_SUFFIXES`, which the resolver had made an alias | **Fixed:** alias removed; `_setup_authoring.py` and `test_tsv_metadata_pickers.py` use the one constant, now documented in `_config.py`. Spec §12 M-3 updated |
| `test_validation.py` | #282 added `spec_path_issue("tuning_spec.pht-tune.json") is None` to `test_tuning_spec_path_is_deployable`; PR A's `test_canonical_tuning_spec_path_is_deployable` asserts the same | **Fixed:** #282's duplicate line dropped |
| `_directory_browser.py` | #282's `_matches_file_extensions` (typed suffix first, every `directory_tree` caller) and PR A's `predicate=is_pipeline_config_path` (pipeline pickers) | **Kept, not a duplicate.** They agree on every pipeline picker (equal by construction for `PIPELINE_EXTS`), and #282's also covers pickers PR A's does not (a Tune spec picker no longer lists `x.pht-pipe.json` through `.json`). The resolver's union stands |
| `_output_root.py` | `mirror_tsv` listed twice | Already fixed by the resolver |
| `_cli_wait._published` | two `terminal_status` checks | Both are `main`'s own (`dab321874`), not the merge's |

Not from the merge, recorded only: `tune/_tune_cli/_run.py::_publish_typed_config` and
`_auto_space.py` (both at the merge base) still raise on a failed unlink after the publish.
They are CLI writers neither side touched.

## I1: user decision, kept

The user decided (2026-12-03) to keep #282's active-fence claim path, including an
unfinished run under a fence the scheduler confirms dead. Recorded in:
- spec §2.2's non-goal, PA11's `active` and `incomplete` rows, D10 (a dated note), PA11's N7
  paragraph, and a §12 row "user decision, 2026-12-03";
- the plan README's Execution amendments;
- `_gui/CLAUDE.md` (readers row and the run-console N7 sentence), `tracked_state.md`'s
  `_foreign_run_conflict` row (also review m5), and `_foreign_run_conflict`'s docstring;
- `docs/source/tutorials/gui/05_run_slurm.md`: a SLURM run killed outside PhenoTypic is
  accepted again once the console has recorded it ended and SLURM reports every job ended.
  The observer marks such a record `failed` (terminal) once the jobs are terminal
  (`_slurm_observer.py`, the "scheduler reported terminal failure" and grace arms).

**One fact for the lead, not changed.** The claim path's mode gate admits `local`, `slurm`
and `validate`, and a Tune deploy allocates with `mode="slurm" if slurm else "local"`
(`_gui/tune/_deploy.py:46-53`). So the gate does not tell tuning apart from a forward run,
though `_foreign_run_conflict`'s docstring said it did ("to distinguish a forward run from
tuning"). The docstring now says what it does; the only values it refuses are `unknown` and
`None`, which no `allocate` caller passes today. M8's test therefore pins those values. The
review's "a `tune` claim would pass" is true of the code before and after this change. The
spec's §12 row says so.

## I2: three tests, each mutation-proven

| Mutant | Where | Test | Result (job 32679220) |
|---|---|---|---|
| M5 `not cancelled` → `True` | `_cli_wait._unpublished_line` | `test_cli_wait.py::test_a_cancel_keeps_its_line_over_a_later_terminal_error` (`cancel_generation`, then `mark_generation_failed(..., "boom")`; asserts the cancel line, no "ended unfinished", no "boom") | **KILLED**; in the wider waiter set it is the only new failure |
| M7 `unledgered_active_fence(...) is None` → `True` | `fence_is_retirable` (m3 moved the check here) | `test_runs_registry.py::test_an_unledgered_active_fence_refuses_the_claim` (`initialize_slurm_lifecycle(mode="ordinary")`, no ledger row; refuses for `local`, `slurm`, `validate`) | **KILLED**; also kills `test_dvc_outs_at_submission.py::test_an_active_fence_with_no_ledger_rows_is_not_retired`, since the CLI now shares the predicate |
| M8 mode gate → `True` | `_runs_registry._foreign_run_conflict` | `test_runs_registry.py::test_a_dead_fence_opens_the_output_only_to_a_forward_launch_mode[unknown, None]` (the #282 tree with the scheduler answering `False`; `slurm` is claimable, the others refuse) | **KILLED** (both cases) |
| m1 drop the generation compare | `_cli_wait._unpublished_line` | `test_cli_wait.py::test_the_u16_line_needs_this_submissions_own_fence` | **KILLED** |
| Export retirement raises (`except OSError` → `except LookupError`) | `_gui/tune/_export.publish_typed_config` | `test_export.py::test_a_failed_retirement_still_reports_the_export` | **KILLED** |

Harness: `fixm286/mutate.py`, in the mutation worktree only, which no test job used. It
refuses on a red named-test baseline (all five were green), backs each file up by full path
(in memory and under `fixm286/mut-backups/`), restores from the saved bytes, checks the
sha256 after each mutant, and ended with `git status after restore: clean`. No
`git checkout --`. The wider-set baseline's one red was the inherited
`test_stage4_measure_failure_supersedes_an_older_migrated_record[local]`.

## Minors

- **m1, fixed.** `_unpublished_line(generation=)` requires the fence's `generation` to equal
  the bound one before it repeats a `terminal_error`, as `_published` does. Test and mutant
  above.
- **m2, fixed.** `_ended_unpublished_explanation` builds the exit-5 line at the poll that
  decides the outcome, and `wait_for_run` freezes it in `ended` beside the outcome and
  snapshot; `_report_outcome` only prints it. Test
  `test_cli_wait.py::test_the_exit_5_line_is_read_at_the_deciding_poll` (a proof that
  appears during the U15 drain does not change the line). `_cli/CLAUDE.md` updated.
- **m3, fixed.** One public predicate, `_cli_staged_orchestration.fence_is_retirable`,
  carries all three conditions. `retire_dead_lifecycle_fence` and the GUI claim gate both
  call it; the GUI no longer imports `_retirable_active_fence`, `unledgered_active_fence` or
  `live_slurm_job_ids`. `_gui/CLAUDE.md`'s readers table names it.
- **m4.** Nothing to fix (a void result in the reviewer's own run).
- **m5, fixed** with I1 (`tracked_state.md`).

## I3, I4: the inherited reds

`known-issues.md` now lists, as inherited from `main`:
- the 4 `test_lifecycle_publication_races.py` cases, the 2 `test_cli_figures_run_date.py`
  cases and 6 `test_cli_durable_writes_transport.py` cases (found by this surface), all one
  cause: `_cli_staged_slurm_worker` has no `ImagePipeline` attribute to patch;
- `test_measure_pass_completion.py::test_stage4_measure_failure_supersedes_an_older_migrated_record[local]`;
- `test_measure_dino_embedding_sizes.py::test_load_dino_backbone_passes_the_compute_dtype`,
  as an environment gap: `huggingface_hub` comes only from the `foundation` extra, which the
  documented full dev env omits.

`merge-main-282.md` gains an "Inherited reds" section and a correction to its
`_recipe_state.py` row.

## Verification

**Surface** (`fixm286/surface.txt`, 971 entries): derived by `fixm286/derive_surface.py`
from `git diff --name-only` against **both** parents (374 changed paths): every test file
whose AST imports a changed module, every changed test file, and every test under a changed
`conftest.py`. The merge changed the root `tests/conftest.py` (#282's 17 fixture
re-exports), so the rule reaches every one of the **958** test files in `testpaths`
(e2e and `tests/migration` excluded, as outside `testpaths`). Plus the 13 inherited reds by
node id and the 3 startup-import guards (`merge282/lists/reds_guards`).
`test_cli_wait.py` is in the 958.

Each job: `env QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg uv run --no-sync pytest -q
--no-header -p no:randomly -p no:cacheprovider -o addopts= -m "not slow" -n 32 -rfE <files>`,
32 CPUs, 96 GB. Shards s00-s02 ran on `batch`; s03-s08, `smoke_op` and `reds_guards` were
moved to `short` while pending (batch predicted a 2-4 h queue; `short` started at once, same
2 h limit).

| Job | Shard | Result |
|---|---|---|
| 32679209 | s00 (106 files) | 4 failed, 2686 passed, 59 skipped |
| 32679210 | s01 (106) | 1780 passed, 42 skipped |
| 32679211 | s02 (107) | 2 failed, 2104 passed, 2 skipped, 3 xfailed |
| 32679212 | s03 (107) | 1603 passed, 21 skipped, 2 xfailed |
| 32679213 | s04 (106) | 6 failed, 1889 passed, 2 skipped, 6 xfailed |
| 32679214 | s05 (106) | 5 failed, 1795 passed, 31 skipped |
| 32679215 | s06 (106) | 1 failed, 2022 passed, 15 skipped, 3 xfailed |
| 32679216 | s07 (107) | 1 failed, 1848 passed, 8 skipped, 3 xfailed |
| 32679217 | s08 (106) | 1755 passed, 26 skipped, 7 xfailed |
| 32679218 | `tests/smoke/test_operation.py` | 216 passed |
| 32679219 | 13 inherited reds + 3 startup guards | **264 passed** |

Total over the shards: **19 failed, 17,698 passed**, 206 skipped, 24 xfailed; and 264 passed
for the reds and guards.

**Every red, attributed:**

| Test | Count | Attribution | Evidence |
|---|---|---|---|
| `test_lifecycle_publication_races.py` (4), `test_cli_figures_run_date.py::...[1]`, `[3]`, `test_cli_durable_writes_transport.py::test_staged_stage_step_hands_the_flag_to_its_output_manager[*]` (6) | 12 | Inherited from `main`: no `ImagePipeline` on `_cli_staged_slurm_worker` | Job 32679458 runs them alone on both trees (`PYTHONPATH` at each worktree's `src`, the import path printed): identical failures at `dab321874` |
| `test_measure_pass_completion.py::test_stage4_measure_failure_supersedes_an_older_migrated_record[local]` | 1 | Inherited from `main` | 32679458, both trees |
| `test_measure_dino_embedding_sizes.py::test_load_dino_backbone_passes_the_compute_dtype` | 1 | Environment (`huggingface_hub`, `foundation` extra) | 32679458, both trees |
| `test_run_console_callbacks.py::test_immediate_local_exit_terminalizes_allocated_generation` | 1 | Pre-existing timing issue in `known-issues.md` (a 10 s deadline on a real subprocess) | Alone, serially, 5 times on each of `51303c695`, `dab321874` and `57946f8a3`: **15 of 15 passed** (32679582) |
| `test_startup_imports.py::test_importing_image_loads_no_deferred_runtime_module`, `::test_operation_subpackage_loads_no_deferred_runtime_library[phenotypic.tune]`, `[phenotypic.util]` | 3 | Load: each is a `subprocess.TimeoutExpired` after 180 s on `import phenotypic` in a just-synced venv beside 31 workers, not an assertion | Alone: passed (32679636: 19 passed); the same file passed whole in `reds_guards` |
| `test_cli_terminal_failures.py::test_concurrent_process_appends_do_not_lose_records` | 1 | Known load flake (`exitcode is None`) | Alone: passed (32679636) |

No red is from this change or from the merge.

**Static** (job 32679221, then 32679402 for the parents):
- `ruff check` over the 97 changed `src` files and the 5 edited test files: `All checks
  passed!`; F811 is gone.
- `mypy --no-incremental` over the 97 changed `src` files: 40 errors in 12 files, none in a
  file this change edited. The same 40 (file and message) occur at `dab321874` and at the
  merge `91c7f70e3`; none is in neither parent. The parent runs used the fixm286 venv's
  `mypy` from each parent's worktree, which also reports errors in imported unlisted modules
  (469-475 in all); only the listed files are compared.

**Artifacts:** `design.html` and `plan.html` re-rendered with the commands in the brief and
the plan README; each `cmp`-identical to a fresh render (checked at this report's commit).
