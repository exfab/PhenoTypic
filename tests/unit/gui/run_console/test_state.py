"""Unit tests for ``phenotypic._gui.run_console._state``.

The Run console form's per-session state lives behind a tiny mutable
dataclass plus a JSON round-trip pair. The argv translator is shared
across local + SLURM modes — it's the single source of truth for CLI
flags, so it gets the most coverage here.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from phenotypic._gui.run_console._callbacks import _command_digest
from phenotypic._gui.run_console._state import (
    RunConsoleState,
    run_state_from_json,
    run_state_to_json,
    state_from_controls,
    to_argv,
)
from phenotypic._gui.shell._metadata_context import metadata_payload_from_path
from phenotypic._gui.shell._sandbox import SandboxRoot


# ---------------------------------------------------------------------------
# JSON round-trip
# ---------------------------------------------------------------------------

def test_default_state_round_trips_cleanly() -> None:
    state = RunConsoleState()
    payload = run_state_to_json(state)
    assert run_state_from_json(payload) == state


def test_full_state_round_trips_cleanly() -> None:
    state = RunConsoleState(
        pipeline_path="/p/pipeline.json",
        input_dir="/p/in",
        output_dir="/p/out",
        metadata_csv="/p/layout.csv",
        mode="slurm",
        dry_run=True,
        retry_failures=True,
        advanced_args={"sample": 4, "nrows": 8, "ncols": 12, "image_type": "tif"},
        slurm_args={
            "partition": "compute",
            "time": "01:00:00",
            "mem": "16G",
            "cpus_per_task": 4,
            "gpus": 1,
            "extra": {"qos": "bench"},
        },
        gpu_slurm_args=(
            "slurm_partition=gpu",
            "slurm_gpus_per_node=1",
        ),
        gpu_shards=3,
    )
    assert run_state_from_json(run_state_to_json(state)) == state


def test_from_json_tolerates_missing_fields() -> None:
    """Older preset files (saved before fields were added) still load."""
    state = run_state_from_json({"pipeline_path": "/p.json"})
    assert state.pipeline_path == "/p.json"
    assert state.input_dir is None
    assert state.mode == "local"  # defaulted
    assert state.dry_run is False
    assert not hasattr(state, "save_inspect")


def test_from_json_normalises_extras_to_strings() -> None:
    state = run_state_from_json(
        {"slurm_args": {"extra": {"qos": "bench", "priority": 5}}}
    )
    extras = state.slurm_args["extra"]
    assert extras == {"qos": "bench", "priority": "5"}


def test_from_json_rejects_unknown_mode_with_default() -> None:
    """Unknown ``mode`` strings degrade to ``"local"`` rather than raising."""
    state = run_state_from_json({"mode": "kubernetes"})
    assert state.mode == "local"


def test_empty_string_path_coerced_to_none() -> None:
    state = run_state_from_json({"pipeline_path": "   ", "input_dir": ""})
    assert state.pipeline_path is None
    assert state.input_dir is None


def test_from_json_tolerates_legacy_gpu_profile_shapes() -> None:
    state = run_state_from_json(
        {
            "gpu_slurm_args": {
                "slurm_partition": "gpu",
                "slurm_account": "lab",
            },
            "gpu_shards": "invalid",
        }
    )
    assert state.gpu_slurm_args == (
        "slurm_partition=gpu",
        "slurm_account=lab",
    )
    assert state.gpu_shards == 1


# ---------------------------------------------------------------------------
# Raw controls
# ---------------------------------------------------------------------------


def _raw_controls(sandbox: SandboxRoot) -> dict[str, object]:
    return {
        "pipeline_path": "pipeline.json",
        "input_dir": "images",
        "output_dir": "output",
        "mode": "slurm",
        "flags": ["dry_run", "retry_failures"],
        "sample": 2,
        "nrows": 8,
        "ncols": 12,
        "image_type": "gridimage",
        "workers": 4,
        "log_level": "INFO",
        "slurm_partition": "compute",
        "slurm_time": "10",
        "slurm_mem": "16G",
        "slurm_cpus": 4,
        "slurm_gpus": 0,
        "slurm_extra": "account=lab\nqos=normal",
        "metadata_payload": None,
        "sandbox": sandbox,
        "gpu_slurm": "slurm_partition=gpu\ntime=01:30:00",
        "gpu_shards": 2,
    }


def test_state_from_controls_uses_raw_visible_values(tmp_path) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "pipeline.json").write_text("{}", encoding="utf-8")
    sandbox = SandboxRoot.from_path(tmp_path)
    controls = _raw_controls(sandbox)

    state = state_from_controls(**controls)

    assert state.pipeline_path == str(tmp_path / "pipeline.json")
    assert state.input_dir == str(tmp_path / "images")
    assert state.output_dir == str(tmp_path / "output")
    assert state.mode == "slurm"
    assert state.dry_run is True
    assert state.retry_failures is True
    assert state.advanced_args == {
        "sample": 2,
        "nrows": 8,
        "ncols": 12,
        "image_type": "GridImage",
        "workers": 4,
        "log_level": "INFO",
    }
    assert state.slurm_args == {
        "partition": "compute",
        "time": "00:10:00",
        "mem": "16G",
        "cpus_per_task": 4,
        "gpus": 0,
        "extra": {"account": "lab", "qos": "normal"},
    }
    assert state.gpu_slurm_args == (
        "slurm_partition=gpu",
        "time=01:30:00",
    )
    assert state.gpu_shards == 2


def test_state_from_controls_resolves_metadata_payload(tmp_path) -> None:
    metadata = tmp_path / "layout.csv"
    metadata.write_text("Metadata_ImageName\nplate_a\n", encoding="utf-8")
    sandbox = SandboxRoot.from_path(tmp_path)
    controls = _raw_controls(sandbox)
    controls["mode"] = "local"
    controls["metadata_payload"] = metadata_payload_from_path(
        sandbox, metadata
    )

    state = state_from_controls(**controls)

    assert state.metadata_csv == str(metadata)


def test_state_from_controls_rejects_empty_slurm_profile(tmp_path) -> None:
    sandbox = SandboxRoot.from_path(tmp_path)
    controls = _raw_controls(sandbox)
    for key in (
        "slurm_partition",
        "slurm_time",
        "slurm_mem",
        "slurm_cpus",
        "slurm_gpus",
        "slurm_extra",
    ):
        controls[key] = None

    with pytest.raises(ValueError, match="nonempty CPU SLURM profile"):
        state_from_controls(**controls)


def test_state_from_controls_rejects_path_escape(tmp_path) -> None:
    sandbox = SandboxRoot.from_path(tmp_path)
    controls = _raw_controls(sandbox)
    controls["pipeline_path"] = tmp_path.parent / "outside.json"

    with pytest.raises(ValueError, match="outside the GUI sandbox"):
        state_from_controls(**controls)


# ---------------------------------------------------------------------------
# to_argv
# ---------------------------------------------------------------------------

def test_to_argv_emits_required_explicit_path_options() -> None:
    state = RunConsoleState(
        pipeline_path="/p.json",
        input_dir="/in",
        output_dir="/out",
    )
    assert to_argv(state) == [
        "--mode",
        "full",
        "--pipeline",
        "/p.json",
        "--input",
        "/in",
        "--output",
        "/out",
    ]


def test_to_argv_includes_metadata_when_selected() -> None:
    state = RunConsoleState(
        pipeline_path="/p.json",
        input_dir="/in",
        output_dir="/out",
        metadata_csv="/layout.csv",
    )
    argv = to_argv(state)
    assert argv[argv.index("--metadata") + 1] == "/layout.csv"


def test_to_argv_omits_metadata_when_unset() -> None:
    state = RunConsoleState(
        pipeline_path="/p.json",
        input_dir="/in",
        output_dir="/out",
    )
    argv = to_argv(state)
    assert "--metadata" not in argv


def test_to_argv_includes_dry_run_flag() -> None:
    state = RunConsoleState(
        pipeline_path="/p.json", input_dir="/in", output_dir="/out", dry_run=True,
    )
    argv = to_argv(state)
    assert "--dry-run" in argv


def test_to_argv_includes_retry_failures_flag() -> None:
    state = RunConsoleState(
        pipeline_path="/p.json",
        input_dir="/in",
        output_dir="/out",
        retry_failures=True,
    )
    argv = to_argv(state)
    assert "--retry-failures" in argv


def test_legacy_resume_preset_is_ignored() -> None:
    state = run_state_from_json(
        {
            "resume": True,
            "pipeline_path": "/p.json",
            "input_dir": "/in",
            "output_dir": "/out",
        }
    )
    assert "--resume" not in to_argv(state)


def test_legacy_save_inspect_preset_is_ignored() -> None:
    state = run_state_from_json({"save_inspect": True})
    assert not hasattr(state, "save_inspect")


def test_to_argv_threads_advanced_args() -> None:
    state = RunConsoleState(
        pipeline_path="/p.json",
        input_dir="/in",
        output_dir="/out",
        advanced_args={
            "sample": 2,
            "nrows": 8,
            "ncols": 12,
            "image_type": "jpg",
            "workers": 4,
        },
    )
    argv = to_argv(state)
    # Skip the first 8 (mode + path options + output); the rest is
    # ``--flag value`` pairs in unspecified order.
    tail = argv[8:]
    pair_dict: dict[str, str] = {}
    for i in range(0, len(tail), 2):
        pair_dict[tail[i]] = tail[i + 1]
    assert pair_dict["--sample"] == "2"
    assert pair_dict["--nrows"] == "8"
    assert pair_dict["--ncols"] == "12"
    assert pair_dict["--image-type"] == "jpg"
    # ``workers`` maps to the CLI's ``--njobs``.
    assert pair_dict["--njobs"] == "4"


def test_to_argv_skips_unset_advanced_args() -> None:
    state = RunConsoleState(
        pipeline_path="/p.json",
        input_dir="/in",
        output_dir="/out",
        advanced_args={"sample": None, "image_type": ""},
    )
    argv = to_argv(state)
    assert "--sample" not in argv
    assert "--image-type" not in argv


def test_to_argv_does_not_emit_log_level() -> None:
    """``log_level`` is intentionally not forwarded — CLI lacks the flag."""
    state = RunConsoleState(
        pipeline_path="/p.json",
        input_dir="/in",
        output_dir="/out",
        advanced_args={"log_level": "DEBUG"},
    )
    argv = to_argv(state)
    assert "--log-level" not in argv


def test_to_argv_does_not_inject_slurm_flags() -> None:
    """SLURM argv extension is the SLURM runner's responsibility, not state's."""
    state = RunConsoleState(
        pipeline_path="/p.json",
        input_dir="/in",
        output_dir="/out",
        mode="slurm",
        slurm_args={"partition": "compute"},
    )
    argv = to_argv(state)
    assert "--slurm" not in argv


def test_to_argv_raises_on_missing_required_fields() -> None:
    state = RunConsoleState(input_dir="/in")
    with pytest.raises(ValueError) as exc:
        to_argv(state)
    msg = str(exc.value)
    assert "pipeline_path" in msg
    assert "output_dir" in msg


# ---------------------------------------------------------------------------
# --embed-stage (PB1 T2)
# ---------------------------------------------------------------------------

#: A launch state as the console builds one before PR B: every field it had.
_PRE_PR_B_FIELDS: dict[str, object] = {
    "pipeline_path": "/p/pipeline.pht-pipe.json",
    "input_dir": "/p/in",
    "output_dir": "/p/out",
    "metadata_csv": "/p/layout.tsv",
    "mode": "slurm",
    "retry_failures": True,
    "advanced_args": {"nrows": 8, "ncols": 12},
    "slurm_args": {
        "partition": "intel",
        "time": "01:00:00",
        "extra": {"qos": "normal"},
    },
    "gpu_slurm_args": ("slurm_partition=gpu",),
    "gpu_shards": 2,
}

#: ``run_state_to_json`` of that state at ``54bf3e642``, before PR B, literally.
PRE_PR_B_JSON: dict[str, object] = {
    "pipeline_path": "/p/pipeline.pht-pipe.json",
    "input_dir": "/p/in",
    "output_dir": "/p/out",
    "metadata_csv": "/p/layout.tsv",
    "mode": "slurm",
    "dry_run": False,
    "retry_failures": True,
    "advanced_args": {"nrows": 8, "ncols": 12},
    "slurm_args": {
        "partition": "intel",
        "time": "01:00:00",
        "extra": {"qos": "normal"},
    },
    "gpu_slurm_args": ["slurm_partition=gpu"],
    "gpu_shards": 2,
}

#: ``_command_digest`` of that state at ``54bf3e642``: a current launch's digest.
PRE_PR_B_DIGEST = (
    "sha256:fd195588523100c0a697ebc51330f7e72022a83e5a513335142e09be320a09c2"
)


def _argv_state(**overrides: object) -> RunConsoleState:
    fields: dict[str, object] = {
        "pipeline_path": "/p.json",
        "input_dir": "/in",
        "output_dir": "/out",
    }
    fields.update(overrides)
    return RunConsoleState(**fields)  # type: ignore[arg-type]


def test_auto_emits_no_flag() -> None:
    assert RunConsoleState().embed_stage == "auto"
    assert "--embed-stage" not in to_argv(_argv_state(embed_stage="auto"))


@pytest.mark.parametrize("stage", ["gpu", "inline"])
def test_gpu_and_inline_emit_the_flag(stage: str) -> None:
    argv = to_argv(_argv_state(embed_stage=stage, advanced_args={"workers": 2}))
    assert argv[-2:] == ["--embed-stage", stage]
    assert argv.count("--embed-stage") == 1


def test_an_old_preset_loads_with_both_defaults() -> None:
    state = run_state_from_json(PRE_PR_B_JSON)
    assert state.embed_stage == "auto"
    assert state.cli_mode == "full"


def test_an_unknown_embed_stage_in_a_preset_loads_as_auto() -> None:
    assert run_state_from_json({"embed_stage": "cuda"}).embed_stage == "auto"
    assert run_state_from_json({"embed_stage": None}).embed_stage == "auto"


def test_defaults_leave_the_json_and_the_digest_unchanged() -> None:
    state = RunConsoleState(**_PRE_PR_B_FIELDS)  # type: ignore[arg-type]
    assert run_state_to_json(state) == PRE_PR_B_JSON
    assert _command_digest(state) == PRE_PR_B_DIGEST

    gpu = replace(state, embed_stage="gpu")
    assert run_state_to_json(gpu)["embed_stage"] == "gpu"
    assert _command_digest(gpu) != PRE_PR_B_DIGEST
    assert run_state_from_json(run_state_to_json(gpu)) == gpu

    measure = replace(state, cli_mode="measure")
    assert run_state_to_json(measure)["cli_mode"] == "measure"
    assert _command_digest(measure) != PRE_PR_B_DIGEST
    assert run_state_from_json(run_state_to_json(measure)) == measure


@pytest.mark.parametrize("stage", ["auto", "gpu", "inline"])
def test_state_from_controls_reads_the_embed_stage(tmp_path, stage: str) -> None:
    controls = _raw_controls(SandboxRoot.from_path(tmp_path))
    assert state_from_controls(**controls).embed_stage == "auto"
    assert state_from_controls(**controls, embed_stage=stage).embed_stage == stage


def test_state_from_controls_refuses_an_unknown_embed_stage(tmp_path) -> None:
    controls = _raw_controls(SandboxRoot.from_path(tmp_path))
    with pytest.raises(ValueError, match="embed_stage"):
        state_from_controls(**controls, embed_stage="cuda")


# ---------------------------------------------------------------------------
# --mode measure (PB3 T1)
# ---------------------------------------------------------------------------

#: Flags the CLI refuses with ``--mode measure`` (spec §3.4, PB5).
REFUSED = {
    "--input",
    "--dry-run",
    "--retry-failures",
    "--sample",
    "--restart",
    "--overwrite",
}


def _full_state(**overrides: object) -> RunConsoleState:
    fields: dict[str, object] = {
        "pipeline_path": "/p.json",
        "input_dir": "/in",
        "output_dir": "/out",
        "metadata_csv": "/layout.tsv",
        "advanced_args": {
            "sample": 2,
            "nrows": 8,
            "ncols": 12,
            "image_type": "GridImage",
            "workers": 3,
            "log_level": "INFO",
        },
    }
    fields.update(overrides)
    return RunConsoleState(**fields)  # type: ignore[arg-type]


def test_cli_mode_defaults_to_full() -> None:
    assert RunConsoleState().cli_mode == "full"
    assert to_argv(_argv_state())[:2] == ["--mode", "full"]


def test_the_measure_argv_carries_only_accepted_flags() -> None:
    """``to_argv`` never sends a flag measure refuses (spec PB5).

    This is the argv builder's own guarantee, not the console's behaviour
    for such a state: the launch seam refuses a measure state with Dry-run,
    Retry or Sample still set before it builds an argv (review I1,
    ``test_the_seam_refuses_a_full_only_control_left_set_in_measure_mode``).
    """
    argv = to_argv(
        _full_state(
            cli_mode="measure",
            retry_failures=True,
            dry_run=True,
            embed_stage="gpu",
        )
    )
    assert argv[:2] == ["--mode", "measure"] and not REFUSED & set(argv)
    assert argv == [
        "--mode", "measure",
        "--pipeline", "/p.json",
        "--output", "/out",
        "--metadata", "/layout.tsv",
        "--nrows", "8",
        "--ncols", "12",
        "--image-type", "GridImage",
        "--njobs", "3",
        "--embed-stage", "gpu",
    ]


def test_a_measure_argv_needs_no_input_folder() -> None:
    state = _full_state(cli_mode="measure", input_dir=None)
    assert to_argv(state)[:6] == [
        "--mode", "measure", "--pipeline", "/p.json", "--output", "/out",
    ]
    with pytest.raises(ValueError, match="input_dir"):
        to_argv(replace(state, cli_mode="full"))
    with pytest.raises(ValueError, match="output_dir"):
        to_argv(replace(state, output_dir=None))


def test_switching_cli_mode_keeps_the_input_slot() -> None:            # Review Focus 5
    state = _full_state(input_dir="/p/in")
    measure = replace(state, cli_mode="measure")
    assert measure.input_dir == "/p/in" and "--input" not in to_argv(measure)
    back = replace(measure, cli_mode="full")
    assert back.input_dir == "/p/in"
    argv = to_argv(back)
    assert argv[argv.index("--input") + 1] == "/p/in"


def test_an_unknown_cli_mode_in_a_preset_loads_as_full() -> None:
    assert run_state_from_json({"cli_mode": "process"}).cli_mode == "full"
    assert run_state_from_json({"cli_mode": ["measure"]}).cli_mode == "full"


@pytest.mark.parametrize("cli_mode", ["full", "measure"])
def test_state_from_controls_reads_the_cli_mode(tmp_path, cli_mode: str) -> None:
    controls = _raw_controls(SandboxRoot.from_path(tmp_path))
    assert state_from_controls(**controls).cli_mode == "full"
    state = state_from_controls(**controls, cli_mode=cli_mode)
    assert state.cli_mode == cli_mode
    assert state.input_dir == str(tmp_path / "images")       # kept in measure too


def test_state_from_controls_refuses_an_unknown_cli_mode(tmp_path) -> None:
    controls = _raw_controls(SandboxRoot.from_path(tmp_path))
    with pytest.raises(ValueError, match="cli_mode"):
        state_from_controls(**controls, cli_mode="process")


# ---------------------------------------------------------------------------
# Mutability sanity
# ---------------------------------------------------------------------------

def test_state_is_mutable() -> None:
    """Match builder convention — frozen would force replace() everywhere."""
    state = RunConsoleState()
    state.pipeline_path = "/p.json"
    state.advanced_args["sample"] = 3
    assert state.pipeline_path == "/p.json"
    assert state.advanced_args == {"sample": 3}
