"""Opt-in live GPU acceptance: a GUI-launched DINO-only Stage-4 run.

Gated by ``PHENOTYPIC_RUN_LIVE_SLURM_GPU=1`` on top of the ordinary live
guards. Run it as a small ``batch`` job, never inside an interactive
allocation. The pipeline is #282's ``nodet`` smoke (no ``GpuDetector``), so
Stage 4 comes from ``--gpu-slurm`` alone. The model is pinned and the hub is
offline.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from uuid import UUID

import pytest

from phenotypic._gui.run_console._slurm import SlurmSubmitResult
from phenotypic._gui.run_console._state import RunConsoleState
from phenotypic.sdk_ import run_completion_marker_path
from tests._support.live_slurm import (
    ACCOUNT_ENV,
    GPU_CPUS,
    GPU_MEM,
    GPU_WALLTIME,
    cleanup_case,
    choose_gpu_profile,
    dino_hf_cache_snapshot,
    dino_only_pipeline_json,
    predicted_gpu_starts,
    prepared_case,
    require_live_gpu_environment,
    validate_retained_case_evidence,
)
from tests.integration.gui.test_run_console_slurm_live import (
    _require_job_set,
    _submit_from_gui,
    _wait_for_terminal,
)

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("PHENOTYPIC_RUN_LIVE_SLURM_GPU") != "1",
        reason="set PHENOTYPIC_RUN_LIVE_SLURM_GPU=1 for the live GPU run",
    ),
    pytest.mark.skipif(
        any(
            shutil.which(tool) is None
            for tool in ("sbatch", "squeue", "sacct", "scancel")
        ),
        reason="requires sbatch, squeue, sacct, and scancel",
    ),
]

_GPU_TERMINAL_TIMEOUT_SECONDS = 3 * 3600.0


def _gpu_state(
    *,
    pipeline_path: Path,
    input_dir: Path,
    output_dir: Path,
    partition: str,
    gpu_tokens: tuple[str, ...],
    cpu_account: str | None,
) -> RunConsoleState:
    """The form state the GUI builds for a bounded CPU + GPU-stage run."""
    return RunConsoleState(
        pipeline_path=str(pipeline_path),
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        mode="slurm",
        advanced_args={"image_type": "Image", "workers": 1},
        slurm_args={
            "partition": partition,
            "time": GPU_WALLTIME,
            "mem": GPU_MEM,
            "cpus_per_task": GPU_CPUS,
            "extra": {"slurm_account": cpu_account} if cpu_account else {},
        },
        gpu_slurm_args=gpu_tokens,
        gpu_shards=1,
    )


def test_a_gui_launched_stage4_run_completes(monkeypatch) -> None:
    """One 96x96 TIFF, DINO-only, GPU stage on the earlier-starting partition."""
    root, partition, forbidden = require_live_gpu_environment()
    dino_hf_cache_snapshot()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    cpu_account = os.environ.get(ACCOUNT_ENV, "").strip() or None
    profile = choose_gpu_profile(predicted_gpu_starts(cpu_account=cpu_account))
    assert profile.partition != "preempt"
    with prepared_case(root, forbidden) as (
        case_root,
        pipeline_path,
        output_dir,
    ):
        pipeline_path.write_text(dino_only_pipeline_json(), encoding="utf-8")
        submitted_ids: tuple[str, ...] = ()
        scheduler_generation: UUID | None = None
        try:
            state = _gpu_state(
                pipeline_path=pipeline_path,
                input_dir=case_root / "input",
                output_dir=output_dir,
                partition=partition,
                gpu_tokens=profile.gpu_slurm_tokens,
                cpu_account=cpu_account,
            )
            registry, record, result, observer = _submit_from_gui(
                state, sandbox_root=root
            )
            assert isinstance(result, SlurmSubmitResult)
            jobs = _require_job_set(result)
            scheduler_generation = jobs.generation
            submitted_ids = jobs.all_ids
            assert registry.get(record.run_id).status == "queued"
            terminal = _wait_for_terminal(
                observer,
                registry,
                record.run_id,
                timeout=_GPU_TERMINAL_TIMEOUT_SECONDS,
            )
            assert terminal.status == "complete", terminal.status_detail
            assert run_completion_marker_path(output_dir).is_file()
            from tests._tiny_run import run_entry

            stores = sorted(output_dir.glob("results/*/zarr/*.ome.zarr"))
            assert len(stores) == 1, stores
            embeddings = run_entry(stores[0])["embeddings"]
            entry = embeddings["dinov2-vits14/rgb/objects"]
            assert entry["model"]["device_name"]  # a GPU was recorded
            print(
                f"LIVE_SLURM_GPU partition={profile.partition} "
                f"device={entry['model']['device_name']} "
                f"generation={jobs.generation.hex}"
            )
        finally:
            evidence_name = cleanup_case(
                case_root,
                output_dir,
                scheduler_generation,
                iter(submitted_ids),
                forbidden=forbidden,
            )
            validate_retained_case_evidence(
                case_root,
                evidence_name,
                scheduler_generation=scheduler_generation,
            )
