"""Every ``--mode measure`` argv the run console can build passes the real CLI's checks.

Spec PB5 and review Minor 18 (PB3 T1). The argv comes from the GUI's own
builders: :func:`~phenotypic._gui.run_console._state.to_argv` for a local
launch, and :func:`~phenotypic._gui.run_console._slurm._build_subprocess_argv`
(less its ``python -m phenotypic`` head) for a SLURM one. It is handed to
``phenotypic_cli`` through Click's ``CliRunner``.

**The stopping point.** ``scan_store_outputs`` is the first thing measure
mode does after every usage check: the measure refusals, the reference and
two-snapshot refusals, ``--embed-stage``'s R1 and R2, the live-SLURM fence
check and the Stage-4 environment all sit above it. It is patched to raise a
sentinel, so reaching it proves the argv was accepted, and nothing the
measure pass does is run. The CLI's outermost handler turns any exception into
"Unexpected error" and exit 1, so the sentinel records that it was called
rather than relying on ``result.exception``.

**Read-only above the sentinel.** One module-scoped finished forward run
serves every case, so the test also proves, with a digest of the whole output
tree before and after, that nothing above the sentinel writes into it; and a
fake scheduler on ``PATH`` proves that nothing above it reaches SLURM.

The forward run has no lifecycle fence (a local run), since
``_refuse_live_slurm_run`` runs for measure too. The measure pipeline adds an
unpinned ``MeasureDinoEmbedding``, so ``--embed-stage gpu`` resolves to a real
Stage 4 rather than to O5's "nothing to embed" note, and a local ``gpu`` runs
the Stage-4 device check, which ``PHENOTYPIC_STAGE4_DEVICE=cpu`` answers
without CUDA or torch.
"""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path

import pytest
from click.testing import CliRunner

from phenotypic._gui.run_console._slurm import _build_subprocess_argv
from phenotypic._gui.run_console._state import RunConsoleState, to_argv
from phenotypic.phenotypicCLI import phenotypic_cli
from tests._tiny_run import pipeline_with_dino, run_cli, tree_digest, write_tiny_inputs

#: Flags the CLI refuses with ``--mode measure`` (spec §3.4).
REFUSED = {"--input", "--dry-run", "--retry-failures", "--sample", "--restart", "--overwrite"}

#: The scheduler commands a SLURM launch could reach; each is faked on ``PATH``.
SCHEDULER_COMMANDS = ("sbatch", "squeue", "scontrol", "sacct", "scancel", "sinfo")

#: Two forms: the minimum a measure launch needs, and every control set.
#: ``every_flag`` also sets the controls measure must never send (Dry-run,
#: Retry terminal failures, sample): the form keeps them, the argv drops them.
FORMS: dict[str, dict[str, object]] = {
    "minimal": {},
    "every_flag": {
        "metadata": True,
        "dry_run": True,
        "retry_failures": True,
        "advanced_args": {
            "sample": 1,
            "nrows": 8,
            "ncols": 12,
            "image_type": "GridImage",
            "workers": 2,
            "log_level": "DEBUG",
        },
        "slurm_extra": {"qos": "normal"},
        "gpu_slurm_args": ("slurm_partition=gpu", "slurm_gpus_per_node=1"),
        "gpu_shards": 2,
    },
}


@dataclass(frozen=True)
class ArgvRun:
    """The finished forward run and the files a measure form points at."""

    inputs: Path
    output: Path
    measure_pipeline: Path
    metadata: Path


@pytest.fixture(scope="module")
def finished_tiny_run_for_argv(tmp_path_factory) -> ArgvRun:
    """One finished local forward run, with no lifecycle fence, shared by every case.

    Module-scoped: the shared ``finished_tiny_run`` is function-scoped, and the
    measure checks under test never write (asserted by each case).
    """
    root = tmp_path_factory.mktemp("gui_measure_argv")
    inputs = write_tiny_inputs(root / "in")
    output = root / "out"
    result = run_cli(inputs, output)
    assert result.exit_code == 0, result.output

    measure_pipeline = root / "measure_dino.pht-pipe.json"
    measure_pipeline.write_text(pipeline_with_dino().to_json() or "", encoding="utf-8")
    metadata = root / "layout.tsv"
    metadata.write_text(
        "Metadata_ImageName\tMetadata_Strain\nplate_1\tBY4741\nplate_2\tS288C\n",
        encoding="utf-8",
    )
    return ArgvRun(inputs=inputs, output=output, measure_pipeline=measure_pipeline, metadata=metadata)


@pytest.fixture
def scheduler_calls(tmp_path: Path, monkeypatch) -> Path:
    """Fake every scheduler command on ``PATH``; each call is logged and fails."""
    bin_dir = tmp_path / "fake_scheduler"
    bin_dir.mkdir()
    log = tmp_path / "scheduler_calls.log"
    for name in SCHEDULER_COMMANDS:
        script = bin_dir / name
        script.write_text(f'#!/bin/sh\necho "{name} $*" >> "{log}"\nexit 1\n', encoding="utf-8")
        script.chmod(script.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    return log


def measure_state(
    run: ArgvRun, *, exec_mode: str, embed_stage: str, form: dict[str, object]
) -> RunConsoleState:
    """The state the console would hold for this measure form.

    The input folder stays in state, as it does when the form switches to
    Measure (Review Focus 5); the argv must still never carry it.
    """
    slurm_args: dict[str, object] = {}
    if exec_mode == "slurm":
        slurm_args = {"partition": "intel", "time": "01:00:00", "mem": "8G", "cpus_per_task": 2}
        if form.get("slurm_extra"):
            slurm_args["extra"] = dict(form["slurm_extra"])  # type: ignore[call-overload]
    return RunConsoleState(
        pipeline_path=str(run.measure_pipeline),
        input_dir=str(run.inputs),
        output_dir=str(run.output),
        metadata_csv=str(run.metadata) if form.get("metadata") else None,
        mode="slurm" if exec_mode == "slurm" else "local",
        dry_run=bool(form.get("dry_run")),
        retry_failures=bool(form.get("retry_failures")),
        advanced_args=dict(form.get("advanced_args") or {}),  # type: ignore[call-overload]
        slurm_args=slurm_args,
        gpu_slurm_args=tuple(form.get("gpu_slurm_args") or ()),  # type: ignore[arg-type]
        gpu_shards=int(form.get("gpu_shards") or 1),  # type: ignore[call-overload]
        embed_stage=embed_stage,  # type: ignore[arg-type]
        cli_mode="measure",
    )


class Reached(Exception):
    """Raised by the patched ``scan_store_outputs``: every usage check passed."""


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("embed_stage", ["auto", "gpu", "inline"])
@pytest.mark.parametrize("exec_mode", ["local", "slurm"])
def test_every_measure_argv_parses(
    form: str,
    embed_stage: str,
    exec_mode: str,
    finished_tiny_run_for_argv: ArgvRun,
    scheduler_calls: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("PHENOTYPIC_STAGE4_DEVICE", "cpu")
    # A gpu run setdefaults the cuBLAS variable process-wide; pin it here so
    # monkeypatch restores the worker's environment afterwards.
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    run = finished_tiny_run_for_argv
    state = measure_state(run, exec_mode=exec_mode, embed_stage=embed_stage, form=FORMS[form])
    argv = to_argv(state) if exec_mode == "local" else _build_subprocess_argv(state)[3:]
    assert argv[:2] == ["--mode", "measure"] and not REFUSED & set(argv), argv
    assert ("--embed-stage" in argv) is (embed_stage != "auto"), argv

    reached: list[Path] = []

    def scan_store_outputs(output_dir: Path, *_args: object, **_kwargs: object) -> None:
        reached.append(Path(output_dir))
        raise Reached

    monkeypatch.setattr("phenotypic.phenotypicCLI.scan_store_outputs", scan_store_outputs)
    before = tree_digest(run.output)
    result = CliRunner().invoke(phenotypic_cli, argv)

    assert reached == [run.output] and result.exit_code != 2, (argv, result.output)
    assert tree_digest(run.output) == before                 # nothing above the sentinel writes
    assert not scheduler_calls.exists(), scheduler_calls.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "refused", [["--input", "IN"], ["--dry-run"], ["--retry-failures"], ["--sample", "1"]]
)
def test_a_refused_flag_stops_above_the_sentinel(
    refused: list[str], finished_tiny_run_for_argv: ArgvRun, scheduler_calls: Path, monkeypatch
) -> None:
    """Control: the sentinel sits below the measure refusals, so reaching it means something."""
    run = finished_tiny_run_for_argv
    state = measure_state(run, exec_mode="local", embed_stage="auto", form=FORMS["minimal"])
    extra = [str(run.inputs) if token == "IN" else token for token in refused]
    reached: list[Path] = []
    monkeypatch.setattr(
        "phenotypic.phenotypicCLI.scan_store_outputs", lambda output_dir, *_a, **_k: reached.append(output_dir)
    )
    result = CliRunner().invoke(phenotypic_cli, [*to_argv(state), *extra])
    assert result.exit_code == 2 and reached == [], result.output
