# C9 · PA4 Task 1, typed config suffixes and pipeline pickers: mutation check and gates

**Commits under test:** `b2e09fcf1` (`feat(gui): one suffix predicate for every pipeline surface; reds
#1-6 green`) and `ff51fa9b5` (`refactor(sdk_): is_pipeline_config_path excludes only the canonical
non-pipeline suffixes`). Branch `feat/gui-dvc-followups`, parent `3f9c67e09`.

## Inherited reds #1–6 before the fix

Slurm job `32637211` (batch, 8 CPU) at `3f9c67e09`, clean tree: **6 failed in 48.14s**.

| # | Test | Failure |
|---|---|---|
| 1 | `tests/unit/gui/tune/test_validation.py::test_tuning_spec_path_is_deployable` | `spec_path_issue("tuning_spec.json.pht-tune")` returned the Deploy issue |
| 2 | `tests/unit/gui/tune/test_setup_authoring.py::test_write_authored_setup_spec_preserves_existing_spec_search_space` | the legacy spec loaded as an `ImagePipeline` |
| 3 | `tests/unit/gui/tune/test_setup_authoring.py::test_existing_spec_replaces_scorer_only_when_requested` | same cause |
| 4 | `tests/integration/gui/tune/test_setup_view.py::test_existing_spec_controls_preserve_seed_budget_and_storage` | the Deploy issue names `.json.pht-tune` |
| 5 | `tests/integration/gui/tune/test_setup_view.py::test_existing_spec_trial_override_preserves_authored_strategy` | same |
| 6 | `tests/integration/gui/tune/test_setup_view.py::test_existing_grid_spec_never_emits_trial_override` | `command.issues == ('Deploy needs an authored .json.pht-tune spec. …',)` |

## New tests before the fix

Slurm job `32637337` (batch, 16 CPU), the new tests in place over the `3f9c67e09` source:
**42 failed, 281 passed, 1 error**. Each failure was for the intended reason:

| Test | Failure at `3f9c67e09` source |
|---|---|
| `test_io_constants.py::test_is_pipeline_config_path` (17 cases) | `is_pipeline_config_path` does not exist |
| `test_directory_tree_filters.py` (collection error) | the same import; its two new tests drive `directory_tree(predicate=…)` |
| `test_pipeline_pickers_hide_tune_specs.py::test_every_pipeline_picker_hides_a_tune_spec` (3) | `s.pht-tune.json`, `o.pht-op.json`, `k.pht-cc.json` listed beside the pipelines |
| `…::test_the_run_console_handoff_offers_set_as_pipeline_only_for_a_pipeline` (3 of 6) | "Set as pipeline" enabled for the tune, op and cc names; the three pipeline cases passed, by design |
| `test_classifier.py::test_a_tune_spec_holding_pipe_cfgs_is_not_a_pipeline` (3 of 4) | `has_pipeline_json is True`; the legacy `s.json.pht-tune` case passed, since its name was never a pipeline suffix |
| `test_validation.py::test_tuning_spec_typed_suffixes_derive_from_the_sdk_set` | no `TUNING_SPEC_TYPED_SUFFIXES` |
| `test_validation.py::test_the_deploy_message_names_the_canonical_suffix` | the message names `.json.pht-tune` |
| `test_setup_authoring.py::test_the_preset_writer_uses_the_canonical_suffix` | the preset ended `.setup.json.pht-tune` |
| `test_setup_authoring.py::test_write_authored_setup_spec_uses_path_backed_qc_scorer` | its suffix assertion, flipped to `.setup.pht-tune.json` (see Deviations) |
| `test_setup_authoring.py::test_load_pipeline_or_spec_reads_both_typed_tune_names_as_a_spec[existing.json.pht-tune]` | loaded as an `ImagePipeline`; the canonical case passed |
| `test_recipe_state_retires_old_typed.py` (3 of 5) | the old `pipeline.json.pht-pipe` survived the save; for the failed-retirement test, `old_typed_config_sibling` is not a module attribute |
| `test_capture_tutorial_script.py` (2) | `PIPELINE_JSON` is `pipeline.json.pht-pipe`; the old-typed residue survives a reused dataset |

Two tests were green before the fix, by design: `test_recipe_save_never_removes_a_plain_pipeline_json`
and `test_a_failed_recipe_publish_keeps_the_old_file` guard what the retirement must not do.

## After the fix

- **Touched files** (the nine test files above plus `test_gui_sdk_imports.py`): Slurm job
  `32637833` (batch, 16 CPU) on the working tree: **336 passed in 54.55s**. Reds #1–6 are in it.
- **Affected surface:** 163 test files, found by `grep -rlE` over `tests/` (excluding `e2e`
  and `migration`) for importers of the builder, run console, shell, tune and analysis packages,
  `_directory_browser`, `_modal_browser`, `_recipe_state`, `_classifier` and the capture script.
  Added to them: `test_io_constants.py`, `test_gui_sdk_imports.py`, `tests/unit/ci/test_startup_imports.py`,
  `test_deferred_imports.py` and `tests/unit/gui/shell/test_hub_startup_imports.py`. The list is
  `/bigdata/exfab/anguy344/gate-results/guiplan/c9/mut/surface.txt`. Slurm job `32637978` (batch, 16 CPU),
  in the detached worktree `/bigdata/exfab/anguy344/gate-worktrees/c9-ff51fa9b5` at `ff51fa9b5`
  (`dirty=0` before and after; `phenotypic` imported from that worktree):
  **1 failed, 2774 passed, 7 skipped in 213.43s**. The one failure is
  `tests/integration/gui/test_run_console_callbacks.py::test_immediate_local_exit_terminalizes_allocated_generation`,
  already in `known-issues.md` as PRE-EXISTING timing (a 10 s deadline on a real subprocess).
- **Playwright** (plan Step 5), `PLAYWRIGHT=1 … -m "not slow and not ci_flaky"
  tests/e2e/gui/test_run_console.py tests/e2e/gui/builder`, on the working tree at `ff51fa9b5`:
  - job `32637981` with `-n 4`: 10 passed, 60 skipped, **20 errors**. Each error is
    `Live server did not respond … within 20.0s` at fixture setup: four hubs booting at once on a
    loaded node.
  - job `32638196`, serial: **28 passed**, 60 skipped, 1 failed, 1 error.
    - The error is a hub boot timeout at setup of `test_preview_redraw_paths.py`. The hub's
      log stops at "Composing GUI hub…"; the other hubs in that run composed in 6.9 to 14.4 s.
    - The failure is `test_validate_exit_reaches_terminal_registry_state`: the owner stayed
      `running`. That is the owner-state timeout class `known-issues.md` lists for
      `test_run_console_action_lifecycle.py`.
  - job `32638823`: `test_preview_redraw_paths.py` **passed**, with its fixture now named
    `preview-redraw.pht-pipe.json`. The validate test hit the hub boot timeout again.
  - job `32638887` (`intel`, node `i32`) ran the validate test twice at each of two trees:
    - the base `3f9c67e09`, as a detached worktree with `PYTHONPATH` pointing at its `src`;
    - the head (`e664633ca`, which is `ff51fa9b5` plus a reviewer's report).

    Base: **failed, then passed**. Head: **passed, passed**. The validate failure is a
    pre-existing load flake, not this change.
  - The run-console and builder lanes have no other failure.
- **Lint:** `uv run ruff check` over every changed `.py` file: all checks passed.
- **mypy** on the ten changed source modules: 34 errors in 6 files. The 16 in changed files are
  all in `builder/_callbacks.py`, at lines 1437 to 8085. None is in a hunk this change touched
  (51, 146-150, 4030-4050, 7039). The other changed modules report none. **No new errors.**
- **`gui_sdk_signatures.json`** was regenerated with the same walk as `test_gui_sdk_imports.py`,
  recording each non-class callable's `inspect.signature`. It added exactly
  `phenotypic.sdk_.is_pipeline_config_path` and `phenotypic.sdk_.old_typed_config_sibling`, now
  imported by `_gui/`. Nothing was removed and no signature changed.

## Mutation table

The harness is at `/bigdata/exfab/anguy344/gate-results/guiplan/c9/mut/mutate.py`, and the log is
`mut/32637978.log` (the same job as the surface run, after it). It ran in the detached worktree at
`ff51fa9b5`, which printed `dirty=0` at the start and at the end. The baseline of the 36 target
tests was green (`36 passed`); the harness refuses a red one.

Each mutant was applied by exact-anchor replacement, the anchor matching once. The file was
restored from its saved bytes and its SHA-256 compared before the next mutant. A mutant counts
as killed only when **every** listed test failed. An `afterany` job (`32637979`) removes the
worktree.

M1–M5 delete one branch of `is_pipeline_config_path`, M6 the run console picker's use of the
predicate (both requested). M7–M18 cover the remaining call sites and the tune and recipe fixes.

| # | File | Mutant | Tests that must fail | Failed | Result |
|---|---|---|---|---|---|
| M1 | `_io_constants.py` | deletion: the tuning family from the exclusion | `test_is_pipeline_config_path[x.pht-tune.json-False]`, `[P.PHT-TUNE.JSON-False]`, `test_a_tune_spec_holding_pipe_cfgs_is_not_a_pipeline[s.pht-tune.json]`, `test_every_pipeline_picker_hides_a_tune_spec[run_console_pipeline_tree]`, `test_the_run_console_handoff_…[s.pht-tune.json-False]`, `test_the_pipeline_browser_hides_a_tune_spec` | 6/6 | killed |
| M2 | `_io_constants.py` | deletion: the operation family from the exclusion | `test_is_pipeline_config_path[x.pht-op.json-False]`, `test_a_tune_spec_…[o.pht-op.json]`, `test_every_pipeline_picker_…[builder_initial_tree_body]`, `test_the_run_console_handoff_…[o.pht-op.json-False]` | 4/4 | killed |
| M3 | `_io_constants.py` | deletion: the colour-checker family from the exclusion | `test_is_pipeline_config_path[x.pht-cc.json-False]`, `[X.PHT-CC.JSON-False]`, `test_a_tune_spec_…[k.pht-cc.json]`, `test_every_pipeline_picker_…[builder_render_tree_body]`, `test_the_run_console_handoff_…[k.pht-cc.json-False]` | 5/5 | killed |
| M4 | `_io_constants.py` | deletion: the legacy `.json.pht-pipe` read | `test_is_pipeline_config_path[p.json.pht-pipe-True]`, `[P.JSON.PHT-PIPE-True]`, `test_every_pipeline_picker_…[run_console_pipeline_tree]`, `test_the_run_console_handoff_…[b.json.pht-pipe-True]` | 4/4 | killed |
| M5 | `_io_constants.py` | deletion: the plain `.json` case | `test_is_pipeline_config_path[pipeline.json-True]`, `[metrics.JSON-True]`, `test_every_pipeline_picker_…[run_console_pipeline_tree]`, `test_the_run_console_handoff_…[c.json-True]` | 4/4 | killed |
| M6 | `run_console/_form.py` | deletion: the run console picker's predicate (I4) | `test_every_pipeline_picker_hides_a_tune_spec[run_console_pipeline_tree]` | 1/1 | killed |
| M7 | `builder/_callbacks.py` | deletion: the Load picker's predicate (`render_load_picker` → `_render_tree_body`) | `…[builder_render_tree_body]` | 1/1 | killed |
| M8 | `builder/_modal_browser.py` | deletion: the JSON page's predicate (`_json_page` → `_initial_tree_body`) | `…[builder_initial_tree_body]` | 1/1 | killed |
| M9 | `builder/_callbacks.py` | deletion: `_render_tree_body` forwarding `predicate` | `…[builder_render_tree_body]` | 1/1 | killed |
| M10 | `builder/_modal_browser.py` | deletion: `_initial_tree_body` forwarding `predicate` | `…[builder_initial_tree_body]` | 1/1 | killed |
| M11 | `builder/_directory_browser.py` | deletion: `directory_tree`'s predicate conjunct | `test_the_pipeline_browser_hides_a_tune_spec`, `test_a_file_must_pass_both_the_extensions_and_the_predicate`, `…[run_console_pipeline_tree]` | 3/3 | killed |
| M12 | `shell/_classifier.py` | deletion: the classifier's suffix test | `test_a_tune_spec_…[s.pht-tune.json]`, `[o.pht-op.json]` | 2/2 | killed |
| M13 | `run_console/_callbacks.py` | deletion: the hand-off banner's suffix arm | `test_the_run_console_handoff_…[a.pht-pipe.json-True]`, `[c.json-True]` | 2/2 | killed |
| M14 | `analysis/_recipe_state.py` | deletion: `RecipeState.save`'s retire call | `test_recipe_save_retires_the_old_typed_pipeline`, `test_recipe_save_retires_only_the_old_typed_twin_beside_a_plain_one` | 2/2 | killed |
| M15 | `analysis/_recipe_state.py` | substitution: `except OSError` → `except ZeroDivisionError`, which deletes the logged-not-raised path | `test_a_failed_retirement_still_reports_the_publish` | 1/1 | killed |
| M16 | `tune/_validation.py` | deletion: the validator's legacy typed tune suffix (back to `(CONFIG_SUFFIX_TUNING,)`) | reds #1, #4, #5, #6 | 4/4 | killed |
| M17 | `tune/_setup_authoring.py` | deletion: the loader's legacy typed tune suffix | reds #2, #3, `test_load_pipeline_or_spec_reads_both_typed_tune_names_as_a_spec[existing.json.pht-tune]` | 3/3 | killed |
| M18 | `tune/_validation.py` | deletion: `- {LEGACY_JSON_SUFFIX}` from the derived tune set | `test_tuning_spec_typed_suffixes_derive_from_the_sdk_set`, `test_load_pipeline_or_spec_reads_a_plain_json_as_a_pipeline`, `test_the_deploy_message_names_the_canonical_suffix` | 3/3 | killed |

**18 of 18 killed**; every restore hash-checked.

## Deviations and notes

- **The legacy non-pipeline suffixes are not in the exclusion set** (`ff51fa9b5`). The plan's
  Produces line has the predicate exclude `.json.pht-op`, `.json.pht-cc` and `.json.pht-tune` as
  well. None of them ends in a pipeline suffix, so `PIPELINE_CONFIG_SUFFIXES` already refuses
  them. Excluding them again was a branch no input reaches, an equivalent mutant. The behaviour
  the plan states holds: the parametrised test pins all three legacy names (and an upper-case
  one) as refused. `b2e09fcf1` carried the redundant exclusion, and `ff51fa9b5` removes it.
- **A pre-existing test pinned the old preset name.**
  `test_write_authored_setup_spec_uses_path_backed_qc_scorer` asserted `.json.pht-tune`, the
  legacy name spec PA6 retires. Its suffix assertion now reads `.setup.pht-tune.json`; nothing
  else in it changed.
- **Each picker test drives the real entry point**, not the shared tree:
  - the builder's `render_load_picker` callback, from `create_app`'s `callback_map`;
  - `_modal_browser._json_page`;
  - `run_console._form.render_pipeline_tree`.

  That is why M6–M10 each fail exactly one case. The plan's ids `builder_render_tree_body` and
  `builder_initial_tree_body` are kept and name the wrapper each path goes through. The fixture
  folder holds all three pipeline spellings, which must stay listed. That is the "legacy-name
  read test per mounted surface family" spec PA6 asks for, for the picker family.
- **`RecipeState` retirement** uses the public `old_typed_config_sibling(self.path)`, not the
  private `_pipeline_config_candidates_in`; for the canonical `pipeline.pht-pipe.json` both give
  `pipeline.json.pht-pipe`. A failed unlink after the publish is logged and the save still
  returns `True` (pinned, M15). `QcRecipe` instead returns `False` there; this mirrors C8's
  "retirement failures are logged, not raised".
- **Capture script:** `PIPELINE_JSON` is `pipeline.pht-pipe.json`. The run-slurm readiness wait
  takes the name as a Playwright `arg`, so it is spelled once. A reused dataset now also drops
  its `pipeline.json.pht-pipe` residue, beside the plain names it already dropped. The script
  itself was not run: capture is a PA6 step.
- **E2E fixtures:** `test_preview_redraw_paths.py` and the tune e2e's pipeline fixture and preset
  glob use canonical names, and `test_qc_tab.py`'s docstring is corrected. The tune e2e module
  is skip-marked (tune unmounted). It keeps its `existing.json.pht-tune` fixture as the
  legacy-name read for the tune family.
- **Out of scope, not edited:** `_gui/CLAUDE.md:257` (`PIPELINE_JSON # "pipeline.json.pht-pipe"`),
  `FEATURES.md` (about 19 `.json.pht-*` mentions, e.g. `:123, 433, 486, 604-622`) and
  `docs/source/tutorials/gui/`. These are the spec PA6 docs row, which the plan gives to PA6
  (docs and ledgers). The tune pickers at `tune/_callbacks.py:310, 1243` and `tune/_layout.py:273`
  still offer only the canonical tune suffix beside the pipeline suffixes. That is the §8
  follow-up (tune unmounted); D8's metadata pickers are C10.
