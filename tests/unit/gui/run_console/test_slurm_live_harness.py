"""The live GPU harness's pure parts: request shape, choice, safety."""

from __future__ import annotations

import subprocess

import pytest

from tests._support import live_slurm as ls


def test_exfab_test_only_shape() -> None:
    argv = ls.GPU_PROFILES["exfab"].test_only_argv
    assert argv == (
        "sbatch",
        "--test-only",
        "--partition=exfab",
        "--gres=gpu:1",
        "--cpus-per-task=2",
        "--mem=8G",
        "--time=00:30:00",
        "--account=exfab",
        "--wrap=true",
    )


def test_short_gpu_test_only_shape() -> None:
    argv = ls.GPU_PROFILES["short_gpu"].test_only_argv
    assert "--constraint=gpu_latest" in argv
    assert "--partition=short_gpu" in argv
    assert not any(a.startswith("--account") for a in argv)
    assert "--gres=gpu:1" in argv and "--time=00:30:00" in argv


def test_gpu_tokens_carry_the_bounded_shape() -> None:
    exfab = ls.GPU_PROFILES["exfab"].gpu_slurm_tokens
    assert {
        "slurm_partition=exfab",
        "slurm_account=exfab",
        "slurm_gpus_per_node=1",
        "time=30",
        "slurm_cpus_per_task=2",
        "mem_gb=8",
    } == set(exfab)
    short = ls.GPU_PROFILES["short_gpu"].gpu_slurm_tokens
    assert "slurm_constraint=gpu_latest" in short
    assert "slurm_qos=short_gpu" in short
    assert "slurm_account=exfab" not in short


def test_preempt_is_never_a_candidate() -> None:
    assert "preempt" not in ls.GPU_PARTITIONS
    assert all(
        "preempt" not in " ".join(p.test_only_argv)
        for p in ls.GPU_PROFILES.values()
    )
    assert all(
        "preempt" not in " ".join(p.gpu_slurm_tokens)
        for p in ls.GPU_PROFILES.values()
    )


def test_parse_predicted_start() -> None:
    text = (
        "sbatch: Job 12 to start at 2026-12-03T10:15:00 using 2 "
        "processors on nodes gpu12 in partition exfab"
    )
    assert ls.parse_predicted_start(text) == "2026-12-03T10:15:00"
    assert ls.parse_predicted_start("error") is None


def test_predicted_starts_use_runner_and_pick_earlier() -> None:
    calls = []
    outs = {
        "exfab": "to start at 2026-12-03T12:00:00 ",
        "short_gpu": "to start at 2026-12-03T10:00:00 ",
    }

    def fake(argv, **kw):
        calls.append(argv)
        part = next(
            a.split("=")[1] for a in argv if a.startswith("--partition=")
        )
        return subprocess.CompletedProcess(argv, 0, "", outs[part])

    starts = ls.predicted_gpu_starts(fake)
    assert [a[0:2] for a in calls] == [("sbatch", "--test-only")] * 2
    assert ls.choose_gpu_profile(starts).partition == "short_gpu"


def test_choose_fails_without_any_start() -> None:
    with pytest.raises(pytest.fail.Exception):
        ls.choose_gpu_profile({"exfab": None, "short_gpu": None})


def test_gpu_flag_gates_the_environment(monkeypatch) -> None:
    monkeypatch.delenv(ls.LIVE_GPU_FLAG_ENV, raising=False)
    with pytest.raises(pytest.skip.Exception):
        ls.require_live_gpu_environment()


def test_pipeline_pins_the_dino_revision() -> None:
    text = ls.dino_only_pipeline_json()
    assert ls.DINO_PINNED_REVISION in text
    assert "MeasureDinoEmbedding" in text
