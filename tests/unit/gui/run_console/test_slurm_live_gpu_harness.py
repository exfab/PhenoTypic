"""The live GPU harness's pure parts: request shape, choice, safety."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from phenotypic._cli._cli_staged_slurm import generate_staged_scripts
from phenotypic._cli._cli_utils import parse_slurm_args
from phenotypic._gui.run_console._slurm import _build_subprocess_argv
from tests._support import live_slurm as ls
from tests._tiny_run import staged_script_kwargs
from tests.integration.gui.test_run_console_slurm_live_gpu import _gpu_state


def _resource_flags(script: str) -> dict[str, str]:
    """Read effective directives, with the last value winning for each flag."""
    prefix = "#SBATCH --"
    flags = {}
    for line in script.splitlines():
        if line.startswith(prefix):
            name, _, value = line.removeprefix(prefix).partition("=")
            if name not in {"job-name", "output", "error", "array"}:
                flags[name] = value
    return flags


def test_exfab_test_only_shape() -> None:
    flags = _resource_flags(ls.GPU_PROFILES["exfab"].test_only_script)
    assert flags == {
        "partition": "exfab",
        "gpus-per-node": "1",
        "cpus-per-task": "2",
        "mem": "8G",
        "time": "00:30:00",
        "account": "exfab",
    }


def test_short_gpu_test_only_shape() -> None:
    flags = _resource_flags(ls.GPU_PROFILES["short_gpu"].test_only_script)
    assert flags == {
        "partition": "short_gpu",
        "gpus-per-node": "1",
        "cpus-per-task": "2",
        "mem": "8G",
        "time": "00:30:00",
        "constraint": "gpu_latest",
        "qos": "short_gpu",
    }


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
        "preempt" not in p.test_only_script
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


@pytest.mark.parametrize(
    ("override", "value"),
    [
        ("SBATCH_PARTITION", "preempt"),
        ("SBATCH_ACCOUNT", "other"),
        ("SBATCH_GRES", "gpu:8"),
    ],
)
def test_scheduler_overrides_fail_before_probing(
    monkeypatch: pytest.MonkeyPatch, override: str, value: str
) -> None:
    monkeypatch.setenv(override, value)
    calls = []

    def fake(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    with pytest.raises(pytest.fail.Exception, match=override):
        ls.predicted_gpu_starts(fake, cpu_account=None)

    assert calls == []
    assert os.environ[override] == value


@pytest.mark.parametrize(
    ("cpu_account", "gpu_accounts", "earliest"),
    [
        (None, {"exfab": "exfab", "short_gpu": None}, "short_gpu"),
        ("cpu-project", {"exfab": "exfab"}, "exfab"),
    ],
)
def test_predicted_starts_use_runner_and_pick_earlier(
    cpu_account: str | None,
    gpu_accounts: dict[str, str | None],
    earliest: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    probes: dict[str, dict[str, str]] = {}
    predictions = {
        "exfab": "to start at 2026-12-03T12:00:00 ",
        "short_gpu": "to start at 2026-12-03T10:00:00 ",
    }

    def fake(argv, *, input, **kwargs):
        assert argv == ("sbatch", "--test-only")
        flags = _resource_flags(input)
        partition = flags["partition"]
        assert partition not in probes
        probes[partition] = flags
        return subprocess.CompletedProcess(argv, 0, "", predictions[partition])

    starts = ls.predicted_gpu_starts(fake, cpu_account=cpu_account)
    assert starts.keys() == probes.keys() == gpu_accounts.keys()
    assert ls.choose_gpu_profile(starts).partition == earliest
    diagnostic = capsys.readouterr().out
    if cpu_account:
        assert "excluding short_gpu" in diagnostic
        assert "would inherit the CPU account" in diagnostic
        assert ls.ACCOUNT_ENV in diagnostic
    else:
        assert diagnostic == ""

    for partition, expected_account in gpu_accounts.items():
        sandbox = tmp_path / partition
        state = _gpu_state(
            pipeline_path=sandbox / "p.json",
            input_dir=sandbox / "input",
            output_dir=sandbox / "out",
            partition="batch",
            gpu_tokens=ls.GPU_PROFILES[partition].gpu_slurm_tokens,
            cpu_account=cpu_account,
        )
        argv = _build_subprocess_argv(state)
        cpu_args = parse_slurm_args(
            [value for flag, value in zip(argv, argv[1:]) if flag == "--slurm"]
        )
        gpu_args = parse_slurm_args(
            [value for flag, value in zip(argv, argv[1:]) if flag == "--gpu-slurm"]
        )
        assert cpu_args.get("slurm_account") == cpu_account
        scripts = generate_staged_scripts(
            **staged_script_kwargs(
                sandbox,
                cpu_slurm_args=cpu_args,
                gpu_slurm_args=gpu_args,
                detector_slot=None,
                phases=["stage3", "stage4"],
                stage3_role="single_pass",
            )
        )
        submitted = _resource_flags(scripts["stage4"].read_text(encoding="utf-8"))
        assert submitted == probes[partition]
        assert submitted.get("account") == expected_account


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
