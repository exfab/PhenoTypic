# PR A whole-branch final review (#283)

**Scope:** `b5ae7cec8..2bd8fa928` (PR A's 60 commits), read against the spec
(`specs/2026-11-24-gui-dvc-followups/design.md`: D1–D18, §3, R1–R17, §12), the plan README
(Global Constraints, Review Focus, Execution amendments), every report in this folder, and
`main`'s changes through `b5ae7cec8` (#284, #279/#280, #285). **Date:** 2026-12-02.

**Verdict:** no Critical finding. **3 Important, 9 Minor.** The code paths across phases
agree; the Important findings are one waiter message that sends users round a no-op, a
regenerated screenshot set with visible regressions, and one tutorial sentence that contradicts
spec §3.1. Findings already fixed or decided in the phase reports are not re-raised.

## What I ran

- Slurm job **32653229** (`batch`, 8 CPU, 32 GB), own detached worktree
  `gate-worktrees/rev-prA` at `2bd8fa928`, full `uv sync` (all groups and extras), log
  `/bigdata/exfab/anguy344/gate-results/guiplan/rev-prA/probe-32653229.log`:
  - two throwaway probes (written only in that worktree, never committed): `2 passed`. Their
    printed output is quoted under I-1 and in "Checked and sound";
  - the eight files closest to the cross-phase seams (`test_cli_wait.py`,
    `test_run_finished_with_failures.py`, `test_slurm_observer.py`, `test_slurm.py`,
    `test_runs_registry.py`, `test_snapshot_status.py`, `tests/gui/results_viewer/test_mutation_guard.py`,
    `test_curation_does_not_unfence_the_run.py`), `-n 8 -p no:randomly -o addopts= -m "not slow"`:
    **`442 passed, 8 warnings in 178.38s`**.
- Worktree removal: Slurm job 32653496 (`batch`, 1 h).
- I viewed 7 of the 49 regenerated PNGs against their `b5ae7cec8` versions (I-2).

## Critical

None.

## Important

### I-1. An all-failed run beside an earlier generation's master exits 5 with a line that sends the user round a no-op

**Evidence.**
- `run_finished_with_failures`' no-proof arm returns `None` when a master or mirror Parquet is
  on disk beside zero verified images (`sdk_/_run_state.py:1679-1684`). That is the R3-I2
  state: `--restart` clears `.phenotypic/` but keeps `deliverables/`, and every image then
  fails.
- The waiter's `_published` is `True` for it (the finalizer closes the fence
  `closed_by: "finalizer"`), so rule 3 fails only on the verdict and the outcome is `5`.
  `_proof_published_by` finds no marker (the restart deleted it), so `_unpublished_line`
  falls through to its generic arm (`_cli/_cli_wait.py:542-547`).
- Probe (job 32653229), on `build_run_with_failures(failed_stems=("a","b"))` +
  `finish_slurm_generation_all_failed` + a master file left on disk:

  ```
  PROBE1 outcome FinishedRunOutcome(code=<RunExitCode.ENDED_UNPUBLISHED: 5>, failed_images=None) published True proof None
  PROBE1 line phenotypic-wait: no job is alive and this submission published nothing, so its finalizer failed or never ran; see the finalizer log under …/.phenotypic/logs/slurm for why. Re-run the same command once that cause is fixed.
  ```

**Failure scenario.** A DVC stage runs `--restart` over an output, every image fails, and
`phenotypic-wait` exits 5. The finalizer did not fail, and spec PA4 step 4 says a plain re-run
"leaves it so": the user re-runs the same command, gets the same 5 and the same line, and
loops. The GUI gives the right remedy for the same tree (`_runs_registry.py:1755-1767`:
"re-run with --retry-failures from the CLI until an image verifies, or start over with
--overwrite"), so the two surfaces now disagree on what to do. Before PR A this tree exited `3`
(rule 3 had no verdict), so the `5` itself is new in this PR. The spec decides the verdict (D16,
Review Focus 1) but never the waiter's wording for this case, and `dvc.md:217-226` and
`_cli/CLAUDE.md`'s waiter bullet describe only "published nothing", "never attempted" and
"no longer covers".

**Fix.** In `_report_outcome` (`_cli_wait.py:550+`), before the generic arm: when
`snapshot.completion == "failed"`, `snapshot.verified == 0`, `snapshot.unresolved == 0`, and
`measurement_deliverable_exists(output_dir)` or the aggregate marker exists, print the R3-I2
remedy (the claim gate's sentence, minus "from the CLI"). Both values come from the
snapshot or a stat, so the decision stays pure. Add one test beside
`test_an_all_failed_slurm_run_exits_3` (the probe above is that test), and one bullet in
`dvc.md`'s exit-5 list and in `_cli/CLAUDE.md`.

### I-2. The regenerated tutorial screenshots carry visible regressions

`a9d83ac9c`/`09c626677` regenerated and committed all 49 PNGs. C13 read three of them
(`c13-ledgers.md`, "Screenshots"). Four of the seven I viewed are worse than at `b5ae7cec8`:

| Frame | At `b5ae7cec8` | At `2bd8fa928` |
|---|---|---|
| `browse/02_viewer.png` (625,852 → 57,475 bytes) | the plate in the viewer | a loading spinner, "Loading plate_001.tif…"; two of three thumbnails "Queued" |
| every frame with the sidebar (`file_explorer/02_sidebar_expanded.png`, `browse/02`, `scatter/01`, `scatter/05`, …) | folder and file icons | an empty box (▯) where each icon was, which looks like a missing icon or emoji font on the capture node |
| `view_results/03_measurement_table.png` (183,424 → 100,789 bytes) | the plate with its Layers panel above the table | a near-empty dark strip; the table's filter icons are also boxes |
| `scatter/05_style_sizing.png` | a faceted Shape_Solidity × Shape_Circularity plot under the Style panel | an empty plot: "(1 / 1) — 234 rows excluded, no value to plot", x = `Computed_FrameIndex` |

**Failure scenario.** The published GUI tutorials show a Browse viewer that never loads, a
Scatter section whose sizing step plots nothing, and an icon-less file tree. G9 requires the
screenshots to match the shipped chrome, and these show something else.

**Fix.** Recapture on a node whose Chromium has the icon/emoji fonts, with the existing
wait conditions checked for Browse (wait for the OSD canvas) and the Scatter state (05 inherits
the x-axis a previous step chose). Then review **every** PNG against its base before
committing, not a sample. If a full recapture cannot be made good, restore the unaffected
frames from `b5ae7cec8` and regenerate only those whose content PR A changed (the
`pipeline.pht-pipe.json` name). I have not established whether the scatter change comes from
PR A, from `main`, or from the capture script, so check it before recapturing.

### I-3. The SLURM tutorial says relaunching a finished run with failures submits nothing; it submits a recompile

`docs/source/tutorials/gui/05_run_slurm.md:84-85`: "Launching the same output again can
submit nothing at all: when the run is already finished (with or without failed images), the
console records the result and no job appears."

**Evidence.** Spec §3.1 (review C4) and the code: a run with failures and at least one
verified image has `startup_state.completion != "complete"`, so
`publication_refresh_required` is set (`phenotypicCLI.py:3788-3795`). With nothing left to
process, a SLURM continuation goes to `_handle_recompile_slurm` (`:3930-3950`), which submits
and exits `4`. Only an all-failed run, or the recompile's local fallbacks, exits 0/3 without a
job.

**Failure scenario.** A user presses Run on a `complete · N failed` SLURM output expecting a
no-op. A recompile job is queued, its finalizer reseeds the mirror without curation (D11),
and the user's curated rows reappear. The tutorial's own "curate after the last re-run" line
does not connect to this, because the same page told them no re-run happened.

**Fix.** Reword: "When the run is complete, a relaunch submits nothing and the console records
the result. When it finished with failed images, Run submits a recompile, which re-finalizes the
output: curate after it finishes." `FEATURES.md:592` already says it correctly ("a no-op
re-run, or a recompile that completed"), so the two would then agree.

## Minor

1. **`FEATURES.md:358` names the wrong class.** "Curated TSV mirror" cites
   `FilteredMeasurements._write_curated_mirror`. The method is
   `CurationLabels._write_curated_mirror` (`results_viewer/_curation_labels.py:844`);
   `FilteredMeasurements` is the constants module `_gui/CLAUDE.md` says not to extend.
   *Fix:* rename in the row.
2. **`FEATURES.md:592` calls exit `4` ambiguous.** "An ambiguous exit (`4` or an
   unclassified code) never binds, cancels or reconciles a fence generation that predates the
   launch." Per PA1, `4` is `SUBMITTED` and binds; the ambiguous arms are a timeout, a stream
   error and any other code. *Fix:* "An ambiguous exit (a timeout, a stream error, or an
   unclassified code such as `1`)".
3. **`tracked_state.md`'s new Known-consumers rows already cite stale lines.** At `2bd8fa928`:
   `_runs_registry.py:1302` → the resolve is at `:1332`; `:1713` → `:1743`; `:887` →
   `_confirmed_failed_images` at `:910`/`:917`; `_output_root.py:445` → `:447`; `:710` →
   `:713`; `_mutation_guard.py:72` → `:76`; `:191, :225` → `:195, :229`;
   `_snapshot_status.py:141` → `:168`. The simplify pass (`_commit_terminal_locked`) and the
   later fixes moved them. The page says a wrong row "carries the authority of documentation
   while being wrong". *Fix:* re-cite after the rebase, or cite by function name only, as the
   two observer rows already do.
4. **The capture script still writes `measurements.csv`, and leaves the fixture's TSV and
   Parquet disagreeing.** `scripts/capture_gui_tutorial_screenshots.py:452`
   (`full.write_csv(measurements_csv_path(OUTPUT_DIR))`). Step 2's `mark_many` writes a
   curated TSV through `_write_curated_mirror`; step 3 restores the full Parquet and writes a
   full CSV, so the tutorial dataset ends with a curated `measurements.tsv`, a full
   `measurements.parquet` and a retired-name `measurements.csv` (present on disk under
   `docs/source/_static/gui_images/_dataset/results/deliverables/`; ignored by git). D1 says
   no PhenoTypic writer produces the CSV. *Fix:* `write_tsv(full, measurements_tsv_path(OUTPUT_DIR))`
   in place of the CSV write.
5. **The Cancel toast prints the raw status.** `run_console/_callbacks.py:2482`:
   `f"{run_id} is already {record.status}"` renders "is already complete_with_failures".
   `status_label` exists for exactly this. Listed in `known-issues.md` as out of scope for C2
   and never picked up. *Fix:* `status_label(record.status, record.failed_images)`.
6. **"The failed images have no rows" is not true with `--metadata`.** `04_run_local.md:109`,
   `05_run_slurm.md:79`, `06_view_results.md:97` and `FEATURES.md:591`. With a metadata join,
   a failed image's metadata rows survive in the mirror as phantoms (`QC_MetadataOnly=true`,
   null measurements; spec PA10 says so). A user filtering the mirror for a failed plate finds
   rows. *Fix:* "have no measured rows (with `--metadata`, their metadata rows remain, flagged
   `QC_MetadataOnly`)".
7. **R6's mitigation is missing.** The spec says "The README and the how-to pages say so"
   (Excel opens a `.tsv` by import, not by double-click on every platform). `grep -i excel`
   over `_cli_readme_generator.py`, `dvc.md` and the GUI tutorials finds nothing. *Fix:* one
   sentence in the README paragraph at `_cli_readme_generator.py:141-150`.
8. **`_measure_refused` can pick the wrong remedy silently.** `_cli_wait.py:338-358` swallows
   every exception and returns `False`, so the exit-5 line then says "Re-measure those stores
   with `--mode measure`". `ImagePipeline.from_json(Path)` treats a path of 256 or more
   characters as JSON text (`known-issues.md`, dbg-e2e), which is exactly the deep-output case.
   For a pipeline that reads reference metadata, measure mode then refuses the remedy the line
   gave. *Fix:* load with `from_json(path.read_text(...))`, or print both remedies when the
   pipeline cannot be loaded.
9. **Review Focus 4 is pinned only in part, and the SLURM relaunch path has no observer
   test.**
   - `test_a_retry_that_fixes_every_image_clears_failed_images`
     (`test_runs_registry.py:2249`) is a `compare_and_set` on the **same** generation and
     asserts `status_label`, not the badge its docstring names. No test allocates a new
     generation into a confirmed output, observes a clean exit 0, and checks `complete`,
     `failed_images is None` and the badge, which is what Review Focus 4 says is pinned.
   - Every observer test closes an `ordinary`-mode fence. No test drives the path I-3
     describes, a relaunch that submits a `recompile`-mode generation, to
     `complete_with_failures` (`_cli_recompile_worker.py:189, 836` stamp `closed_by` and
     `execution_epoch`, so it should work).

   *Fix:* one registry test for each.

## Checked and sound

- **End-to-end flows across phases.** SLURM: `submit_slurm` classifies 4 → bind; the observer's
  inactive/no-marker branch calls `finished_run_outcome(output_dir, generation.hex)`. Fence
  generations are `uuid4().hex` (`new_slurm_generation`, `new_orchestration_epoch`), so the
  `.hex` comparison in `_published`/`_cancelled`/`_generation_failures` matches. 3 + N →
  `compare_and_set(failed_images=N)` → badge (fresh shallow verdict) → curation (guard compares
  the bound and fresh N) → claim gate (terminal owner passes, `_foreign_run_conflict` returns
  `None` on the verdict) → relaunch on a new generation from `allocate` → `complete` (N reset by
  `compare_and_set`). Local: the runner calls `on_exit` after `process.wait()`
  (`_runner.py:460-466`), so the child is reaped and the owner pid no longer reads `active` when
  `observe_local_exit` resolves. Process and measure modes are not reachable from PR A's GUI;
  the observer maps their rule-2/rule-4 `3` to `complete_with_failures` with `None`, rendered
  "some images failed".
- **The simplify pass (`fdad413cb`).** `_commit_terminal_locked` is the old tail statement for
  statement; moving `replace(record)` after the branch is safe because no branch assigns to
  `record`. `_complete_submitted` keeps the branch order, the expected-status set and both
  detail strings; `_mark_submission_unknown` is the two identical arms.
- **Observer resolve count.** Probe 2: the terminal tick makes one `resolve_run_state`, shallow
  (`['shallow']`), through `_cli_wait._run_snapshot`. The AST guard cannot see it, and
  `tracked_state.md` already says so.
- **The rebase.** #284's digest memo applies only inside a SLURM CLI launch
  (`phenotypicCLI.py:3166-3175`) and changes no digest value; PR A computes no work id. `main`
  added no `measurements.csv` reader (`git diff 36b9e840e b5ae7cec8` touches 21 files, none a
  mirror reader). The bactersam prefab and example data add no typed config a GUI picker lists.
- **Readers rule and layering.** The only new `_cli` import under `_gui/` is
  `finished_run_outcome` in `_slurm_observer.py`, the documented exception. `sdk_` gains no
  import of `_cli`. `_cli_wait`'s module-level imports are stdlib, `click` and
  `phenotypic.sdk_`.

## Only the user can decide

1. **I-1's exit code.** Keep `5` with a dedicated line (recommended: a stale master beside
   zero verified images is not a finished run, which D16 already decides for the GUI), or
   return it to `3` as before PR A. Either way the line must stop saying the finalizer failed.
2. **Screenshots (I-2): recapture before the PR opens, or ship and follow up.** Also: the
   regenerated frames show the sandbox root
   `/bigdata/exfab/anguy344/PhenoTypic/.claude/worktrees/gui-followups/…` (home page, Results
   header). The base frames showed another personal path. Whether an HPCC username and worktree
   path belong in published docs images is your call; a neutral `--root` such as `/data/tutorial`
   at capture time would remove it.
