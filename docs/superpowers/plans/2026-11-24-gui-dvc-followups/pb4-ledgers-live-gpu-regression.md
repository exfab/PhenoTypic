# PB4 · Ledgers, the live GPU launch, simplify and the full regression

**Spec:** PB4; D7; §6 (as amended in §12, "PR B plan review")

---

**Goal:** PR B's chrome is in the ledgers and tutorials; one real GPU Stage-4 launch from the
GUI succeeds; the branch passes one full regression on its final SHA.

**Depends on:** PB3 and its gate (**Wave 3**). PB4 T2's harness may be written in Wave 1 as
the optional lane **L4**; it is run only in Wave 3.

### Task 1: ledgers, frames, tutorial text (C22)

**Files:**
- `src/phenotypic/_gui/FEATURES.md`: rows for the Embed-stage control, the Auto hint, the GPU
  section (`rc-staged-gpu-section`, `rc-input-gpu-slurm`, `rc-input-gpu-shards`), the
  launch-plan refusals, the measure selector, disabled Validate and the measure form rules;
  update "Unstageable GPU pipeline refusal" (`:459`) to cover R2, R3, U12 and the measure
  refusals.
- `src/phenotypic/_gui/WORKFLOWS.md:40-41` (`run_local`, `run_slurm`): name measure mode and
  Stage 4.
- `src/phenotypic/_gui/CLAUDE.md`, "Importing readers" (`:454+`): survivor-table rows for the
  GUI's new imports of `_cli_embed_stage` (PB1 T1, PB2 T1) and `_cli_reference` (PB2 T1), and
  the `sdk_` reader `recorded_embed_stage`.
- `scripts/capture_gui_tutorial_screenshots.py`: one frame in `_capture_run_slurm` (`:1138`)
  of the GPU section for a DINO-only pipeline with Auto → GPU; one frame in
  `_capture_run_local` (`:1111`) of the selector set to Measure.
- **All the tutorial text, here and nowhere else** (simplify 14):
  - `docs/source/tutorials/gui/05_run_slurm.md`: the GPU row (`:22`, "unless your pipeline
    needs a GPU detector") and the Validate paragraph (`:40-46`) name Stage 4 and the "GPU
    stages" section; a measure-mode section;
  - `docs/source/tutorials/gui/04_run_local.md`: a measure-mode section.

  Each measure section lists spec PB5's refusals and its six "cannot do" items.

- [ ] **Step 1: Edit.**
- [ ] **Step 2:** `check_features_md.py --strict` and `check_workflows_md.py -v` exit 0.
- [ ] **Step 3: Recapture only the frames that change**: `run_local/` and `run_slurm/`.
  Either add an `--only <workflow>` selector to the capture script (and use it), or run the
  full script and commit only those two folders. Reuse PR A's recipe
  (`reports/2026-11-24-gui-dvc-followups/pr-a-final-review-fixes.md`, "Path" and "Icons"):
  `--dataset-dir /tmp/phenotypic-tutorial` and the run-only `FONTCONFIG_FILE` emoji font, as a
  `batch` job. Read every committed frame: no user name, home or worktree path.
- [ ] **Step 4: Playwright** run-console specs pass (`PLAYWRIGHT=1 $PT tests/e2e/gui -k
  run_console -m "not slow and not ci_flaky"`).
- [ ] **Step 5: Commit.**

### Task 2: the live GPU-stage launch (C20 writes, C23 runs; **stop 3**)

**Files** (L4, Wave 1, optional: written and unit-checked, never run):
- Modify: `tests/_support/live_slurm.py`: admit one bounded GPU profile under
  `PHENOTYPIC_RUN_LIVE_SLURM_GPU=1` (today it admits bounded CPU-only resources,
  `tests/integration/gui/test_run_console_slurm_live.py:1-9`).
- Create: `tests/integration/gui/test_run_console_slurm_live_gpu.py`, marked `slow`, skipped
  unless `PHENOTYPIC_RUN_LIVE_SLURM_GPU=1` and `sbatch` is on PATH.

**The case** reuses #282's live smoke (`docs/superpowers/plans/2026-11-12-gpu-embedding-staging/live_smoke.sh`):
its `nodet` pipeline (`MeasureDinoEmbedding(size="small")`, no `GpuDetector`, so Stage 4
comes from `--gpu-slurm` alone under `--embed-stage auto`), pinned to the cached revision
`ed25f3a31f01632728cabb09d1542f84ab7b0056` with `HF_HUB_OFFLINE=1`; one 96×96 TIFF; launched
through `submit_slurm` with the form state the GUI builds:
- `--slurm partition=batch mem=8G time=00:30:00 cpus_per_task=2` (or `intel`);
- `--gpu-slurm` `time=00:30:00 mem=8G cpus_per_task=2` plus either `partition=exfab
  account=exfab` or `partition=short_gpu constraint=gpu_latest`, whichever starts sooner.
  Never `preempt`.

```python
def test_a_gui_launched_stage4_run_completes():
    result = submit_slurm(gui_state_for_dino_only(...), sandbox_root=..., record_generation=gen)
    assert isinstance(result, SlurmSubmitResult)                     # exit 4
    assert registry.get(run_id).status == "queued"
    wait_until_terminal(observer, run_id, timeout_s=3 * 3600)
    assert registry.get(run_id).status == "complete"
    entry = embedding_entry(store_of(out), "dinov2-vits14/rgb/objects")
    assert entry["model"]["device_name"]                              # GPU recorded
```

- [ ] **Step 1 (L4):** write the harness change and the test; `$PT
  tests/unit/gui/run_console/test_slurm_live_harness.py` passes and the new test skips without
  the flag. Commit.
- [ ] **Step 2 (Wave 3): measure.** `sbatch --test-only` with the real request shape (1 GPU,
  2 CPU, 8G, 0:30) on `exfab` (`--account=exfab`) and on `short_gpu --constraint=gpu_latest`;
  print both predicted starts.
- [ ] **Step 3: Ask the user** with the predicted starts; wait for the go-ahead.
- [ ] **Step 4: Submit the pytest as a small batch job** (`batch`, 2 CPU, 8G, walltime covering
  the GPU queue), not in the interactive allocation; logs under
  `/bigdata/exfab/anguy344/gate-results/guiplan/live-gpu/`.
- [ ] **Step 5: Record** job ids, partition, GPU model and the assertions in
  `reports/2026-11-24-gui-dvc-followups/live-gpu.md`; commit it.

### Task 3: simplify, review, one full regression, PR (C24)

In this order (simplify 13, efficiency 9):
- [ ] **Step 1: Simplify.** `code-simplifier` (Opus) over PR B's `src/` diff; apply.
- [ ] **Step 2: The affected surface**, once, after simplify: PB3's gate list, re-derived at
  the new SHA.
- [ ] **Step 3: Whole-branch review** (`implementation-test-reviewer`, Opus), scoped to the
  diff since the reviewed PB3 SHA, plus simplify's diff and PB4. Report:
  `pr-b-final-review.md`.
- [ ] **Step 4: Fix** its high-signal findings; each fix runs its own test files.
- [ ] **Step 5: One full sharded regression** on the final SHA (the `run_unit_suite.sbatch`
  recipe, detached worktree). Result in `pr-b-regression.md`. A later commit voids it.
- [ ] **Step 6: User go-ahead,** then push and open PR B against `main`.
