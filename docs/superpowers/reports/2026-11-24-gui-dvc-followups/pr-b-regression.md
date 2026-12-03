# PR B regression record (PB4 T3)

**Branch:** `feat/gui-prb-stage4-measure`, stacked on #286 (`feat/gui-dvc-followups` @ `54bf3e642`).
Final commit gated: `890638b97`.

## Full sharded regression, plus the torch lane

24-shard array `32691344` (`short`, every `test_*.py` under `tests/unit`, `tests/smoke`,
`tests/integration`, `tests/gui`: 961 files) and the torch lane `32691345` (19 files that need
torch, foundation venv, torch 2.11.0+cu130), in the detached worktree `prB-final-890638b97`; every
shard printed `dirty=0` at start and end.

| | passed | failed | skipped | xfailed |
|---|---|---|---|---|
| total | 18,433 | 18 | 212 | 24 |

Every failure is attributed; none comes from PR B:

- **13 inherited from `main`** (the `cli-packaging` lane is red on `main` with the same 13):
  `test_embed_stage_refusals::test_a_slurm_detector_dino_run_resolves_gpu_and_finishes_through_stage4`,
  4 `test_lifecycle_publication_races`, 6 `test_cli_durable_writes_transport[*]`, 2
  `test_cli_figures_run_date[1|3]` (no `ImagePipeline` attribute on `_cli_staged_slurm_worker`).
- **1 inherited:** `test_measure_pass_completion::...supersedes_an_older_migrated_record[local]`.
- **1 environment:** `test_measure_dino_embedding_sizes::test_load_dino_backbone_passes_the_compute_dtype`
  (`huggingface_hub` only ships with the `foundation` extra).
- **3 timing/load flakes:** `test_immediate_local_exit_terminalizes_allocated_generation`,
  `test_streamed_submitter_timeout_stops_pipe_inheriting_descendant`, and
  `test_runner.py::test_ring_buffer_drops_oldest_under_flood` (passes 5/5 alone at both
  `54bf3e642` and `890638b97` on one exclusive node, job 32694139; `_runner.py` and its test are
  unchanged by PR B).

## Browser e2e

Exclusive node, after a warm-up pass (job 32691375): 101 passed, 2 failed, 60 skipped. The two
failures, `test_builder_preview_viv::test_the_objmap_channel_hides_the_image_layer` and
`test_viv_facade_renders::test_the_served_level_is_reported_from_the_loader`, fail identically at
the base `54bf3e642` and at `890638b97` on the same node in 3 of 3 rounds each (job 32694139): the
node's WebGL rendering, not PR B.

## Live GPU launch (D7)

Passed on the first attempt; see `live-gpu.md`.
