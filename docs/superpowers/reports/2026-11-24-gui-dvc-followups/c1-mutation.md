# C1 mutation check: the verdict (PA1 T1) and waiter rule 3 (PA1 T2)

**Tree:** worktree `gui-followups`, branch `feat/gui-dvc-followups`, at `85a26d57d`
(T1 `62376b6f0`, T2 `85a26d57d`). **Date:** 2026-12-01.

**Method** (README Conventions): one conjunct deleted at a time, never inverted. Row 9
is the one rewrite, and the plan names it. The harness
backed up each target by full path, applied one mutant, ran that mutant's named tests,
restored the target from the saved bytes and hash-checked it. It refused to start unless
both targets matched `HEAD` and `git status --short` was empty, and unless all 22
named tests passed on the unmutated tree (baseline: `22 passed in 436.48s`). It never
ran `git checkout --`.

- Harness: a stdlib script, run with `uv run --no-project python mutation_harness.py
  <results dir>` from the worktree root, detached (`setsid nohup`) so no tool timeout
  could kill it mid-mutant.
- Each run: `env QT_QPA_PLATFORM=offscreen uv run pytest -q --no-header -p no:randomly
  -o addopts= -m "not slow" --junitxml=<file> [-n ≤4] <node ids>`; outcomes read from
  the JUnit XML.
- A mutant is **killed** when at least one of its must-fail tests fails or errors.

**Result: 16 mutants, 16 killed, 0 survived.** After the last restore,
`git status --short` was empty and both targets hashed as at the start:

| File | sha256 |
|---|---|
| `src/phenotypic/sdk_/_run_state.py` | `7ffb2a3b3c68ab787713398b0d2c6652cec489b7de40a08974e7b052c42c15a3` |
| `src/phenotypic/_cli/_cli_wait.py` | `d77df84ded883023b3102f5acf10821ced6b09ff6288edb4e14d3b980ef04dea` |

## Results

`V` = `tests/unit/sdk_/test_run_finished_with_failures.py`,
`R` = `tests/unit/sdk_/test_run_state.py`, `W` = `tests/unit/cli/test_cli_wait.py`,
`R1[x]` = `R::test_each_of_rule_ones_comparisons_is_load_bearing[x]`.

| # | Mutant (deleted) | Must fail | Outcome | Verdict |
|---|---|---|---|---|
| 1 | step 1, `completion != "failed"` | `V::test_a_live_run_returns_none` | failed (`assert 1 is None`) | killed |
| 2 | step 2, the unresolved-image check | `V::test_an_unresolved_image_beside_a_current_proof_returns_none`; `V::test_an_all_failed_run_with_an_unresolved_image_returns_none` | failed; failed | killed |
| 3 | step 3, `proof is None` | `V::test_no_aggregate_proof_with_a_verified_image_returns_none` | failed (`AttributeError: 'NoneType' object has no attribute 'get'`, see note a) | killed |
| 4 | inventory digest, in the shared `_identity_digests_match` | `V::test_a_new_image_that_failed_returns_none`; `R1[inventory_digest]` | failed; failed | killed |
| 5 | scientific digest, in the shared `_identity_digests_match` | `V::test_an_edited_pipeline_returns_none`; `R1[scientific_config_digest]` | failed; failed | killed |
| 6 | the verdict's finalization-digest check | `V::test_a_killed_metadata_change_returns_none` | failed | killed |
| 7 | source-set digest **and** count, in the shared `_source_set_matches` (body `return True`) | `V::test_a_retry_that_verified_one_image_returns_none`; `V::test_an_unprojectable_store_returns_none_and_is_named`; `V::test_a_late_image_returns_none_and_names_no_store`; `R1[source_set_digest]`; `R1[source_image_count]` | all five failed | killed |
| 7a | source-set digest only (extra) | `R1[source_set_digest]` | failed; `V::…retry…` passed, as expected (note b) | killed |
| 7b | source-image count only (extra) | `R1[source_image_count]` | failed; `V::…retry…` passed, as expected (note b) | killed |
| 8 | step 4, the marker-by-path check | `V::test_an_all_failed_run_beside_any_marker_returns_none[valid]`, `[wrong_version]`, `[empty_outputs]` | **passed**, failed, failed (note c) | killed |
| 9 | step 4 marker check rewritten through `_valid_aggregate_proof` (the plan's "absent vs invalid" mutant) | `[wrong_version]`, `[empty_outputs]` | failed; failed | killed |
| 10 | step 4, the other-generation deliverable check | `V::test_an_all_failed_restart_beside_an_old_master_returns_none` | failed | killed |
| 11 | step 5, `process_only_layer` | `V::test_a_process_run_returns_none` | failed (`assert 2 is None`, the all-failed process tree, note d) | killed |
| 12 | `excluded_store_names`' `projectable is False` clause | `V::test_a_late_image_returns_none_and_names_no_store`; `R::test_a_master_that_merely_predates_an_image_claims_no_exclusion` | failed; failed | killed |
| 13 | waiter rule 3's `finished_with_failures is not None` conjunct | `W::test_failed_published_but_not_current_is_5` | failed | killed |
| 14 | the exit-5 variant's `_measure_refused(output_dir)` conjunct (extra) | `W::test_a_plain_pipeline_keeps_the_measure_remedy` | failed | killed |

Rows 4, 5 and 7 change the helpers rule 1 and the verdict share, and each also fails a
rule-1 test, so the two arms cannot drift.

## Notes

a. **Step 3 is killed by a crash, not an assertion.** With the `proof is None` line
   deleted, the next line calls `proof.get`. Any spelling where step 3's deletion
   reaches a digest comparison instead (for example `proof or {}`) would make the
   comparisons refuse for it, so the check's only independent job is to avoid
   dereferencing `None`.

b. **The verdict cannot isolate the source-set digest from the count** (PA1 T1 says
   so): both move with the verified set, so deleting either one alone leaves the other
   to refuse. Rows 7a and 7b show that rule 1's own parametrised test isolates each half
   through the shared helper. The verdict-side test passing under 7a and 7b is the
   expected result, not a survivor.

c. **`[valid]` cannot fail under row 8, by construction.** A valid aggregate proof
   enforces `master_parquet`, so a valid marker beside zero verified images always has
   `master_measurements.parquet` on disk, and the deliverable clause (row 10) refuses
   it. Both clauses refuse that tree. The marker clause on its own is pinned by
   `[wrong_version]` and `[empty_outputs]`, whose deliverables `write_marker` removes.
   The plan's table lists `[valid]` as a must-fail; it is recorded here as passing.

d. **Row 11 needed a second tree in `test_a_process_run_returns_none`.** The plan's tree
   (`a` verified, `b` failed, process) has a verified image and no aggregate proof, so
   step 3 refuses it whether or not step 5 exists, and the deletion would survive. The
   test now also builds a process tree in which every image failed. Such a tree has no
   proof and no deliverable, so only step 5 refuses it, and that assertion is what killed
   the mutant (`assert 2 is None`). This is the N4 case that matters: without step 5, an
   all-failed process tree would be confirmed.

e. **Not separately pinned:** the two arms of the deliverable disjunction (master **or**
   mirror Parquet). Finalize writes both together, so no realistic tree holds one
   without the other, and deleting one arm alone is covered by the other.
