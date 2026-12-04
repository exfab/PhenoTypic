# PR B live GPU launch (D7, PB4 T2)

**Result:** `tests/integration/gui/test_run_console_slurm_live_gpu.py::test_a_gui_launched_stage4_run_completes`
— `1 passed in 2593.24s` on the first attempt, at `ba8f1d98c` (user-approved stop 3, 2026-12-03).

- **Source:** detached worktree at `ba8f1d98c`, `clean=true`; env = full dev set plus `--extra
  foundation` (torch 2.11.0+cu130, transformers 5.12.1), `HF_HUB_OFFLINE=1`,
  `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`; pinned `facebook/dinov2-small` revision `ed25f3a3…` from cache.
- **Guards:** the active-output guard protected a decoy (a real local synthetic run); a separate
  empty latest-results folder; an empty live root; no sentinel written.
- **Partitions:** GPU `exfab` (`--account=exfab`; `--test-only` predicted it before `short_gpu`),
  CPU `short`, pytest wrapper `batch`. Never `preempt`.
- **Jobs:** wrapper 32688274; controllers 32688626_0, 32688636_0, 32688643_0, 32688936_0;
  stage3 32688637_0; **stage4 32688644_0 on gpu12, `gres/gpu:ada6000=1`, 5:04**; finalizer
  32688938_0. All `COMPLETED 0:0`; harness cleanup `active_after=<none> quiescent=True`.
- **GUI record:** `queued` after submit, then running ↔ queued per controller round (three times),
  `reconciling`, `complete`. The status steps back to `queued` while the next role's job pends;
  recorded as a UX follow-up, not a failure.
- **Store (`embeddings["dinov2-vits14/rgb/objects"]`):** `model.device_name` = NVIDIA RTX 6000 Ada
  Generation, `compute` = {cuda, capability 8.9, cuda 13.0, torch 2.11.0+cu130,
  `physical_batch` 64, stage `stage4`}, `compute_dtype` float32, stored float16, dim 384. The key
  path the harness asserts exists in a real store.

Logs and scripts: `/bigdata/exfab/anguy344/gate-results/guiplan/prb/live-gpu/`.
