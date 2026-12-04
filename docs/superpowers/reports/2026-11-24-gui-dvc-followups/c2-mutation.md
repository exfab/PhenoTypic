# C2 mutation check: the claim gate and the N reset (PA1 T3)

**Tree:** worktree `gui-followups`, branch `feat/gui-dvc-followups`, at `39a3fc10a`
(PA1 T3). **Date:** 2026-12-01. **Slurm job:** 32632791 (`batch`), log
`/bigdata/exfab/anguy344/gate-results/guiplan/c2/32632791.log`.

**Method** (README Conventions): one conjunct deleted at a time, never inverted. The
harness (`/bigdata/exfab/anguy344/gate-results/guiplan/c2/mutation_harness.py`, stdlib
only, run with `uv run --no-project python`) refused to start unless
`git status --short` was empty, the target matched `HEAD`, and every named test passed
on the unmutated tree (baseline: `6 passed in 39.41s`). For each mutant it backed the
target up by full path, applied the deletion (asserting exactly one occurrence), ran
the must-fail tests with `--junitxml`, restored the target from the saved bytes and
hash-checked it. It never ran `git checkout --`.

- Each run: `env QT_QPA_PLATFORM=offscreen uv run pytest -q --no-header -p no:randomly
  -o addopts= -m "not slow" --junitxml=<file> -n 1 <node id>`.
- A mutant is **killed** when its must-fail test fails or errors.

**Result: 6 mutants, 6 killed, 0 survived.** After the last restore `git status --short`
was empty and the target hashed as at the start:

| File | sha256 |
|---|---|
| `src/phenotypic/_gui/shell/_runs_registry.py` | `4d23223cb0cfb17e1f186d375f40999a35eb7e7d93d370837e91c4dbc2929e5e` |

## Results

`R` = `tests/unit/gui/shell/test_runs_registry.py`.

| # | Mutant (deleted) | Must fail | Outcome | Verdict |
|---|---|---|---|---|
| M1 | the PA11 condition in `_foreign_run_conflict` (`if run_finished_with_failures(state, output_dir) is not None: return None`), so a confirmed run falls to the `failed` refusal | `R::test_a_confirmed_run_with_failures_is_claimable` | failed | killed |
| M2 | the `failed_images` reset in `compare_and_set` (`if candidate.status != "complete_with_failures": … None`) | `R::test_n_never_survives_a_status_change_on_one_record[compare_and_set]` | failed | killed |
| M3 | (extra) `candidate.failed_images = failed_images` in `observe_local_exit`, so an exit 0 on the same record keeps the old N | `R::test_n_never_survives_a_status_change_on_one_record[observe_local_exit_0]` | failed | killed |
| M4 | (extra) the reset in the legacy `update_status` | `R::test_update_status_also_drops_n` | failed | killed |
| M5 | (extra) the R3-I2 message's every-image-failed conjunct, so a run with a verified image and a master gets the stale-deliverables remedy | `R::test_a_failed_image_beside_an_unresolved_image_refuses` | failed | killed |
| M6 | (extra) `failed_images=failed_images` on the record `_release_dead_owner_locked` persists (I3) | `R::test_a_dead_owner_release_keeps_n` | failed | killed |

M1 and M2 are the two the plan names (PA1 T3 Step 5). M3 to M6 are the other
invariants this task adds, each pinned by one test.

## Notes

a. **Not separately pinned:** the R3-I2 message's existence disjunction (master **or**
   mirror Parquet). Deleting it would give an all-failed run with an aggregate marker
   but no deliverables the stale-deliverables message instead of the unfinished-run
   one; both refuse, and the verdict's own marker-by-path clause is pinned in PA1 T1
   (C1 report, rows 8 and 9). The two arms of the disjunction match the verdict's step
   4, which C1's note e covers the same way.

b. **`observe_local_exit`'s `record.mode == "local"` conjunct** is not mutated: a
   validate dry-run never exits 3, so no realistic test can tell it apart.
