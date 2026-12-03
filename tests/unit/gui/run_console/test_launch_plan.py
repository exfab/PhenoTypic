"""The run console's launch plan: one Dash-free answer to every pre-launch question.

#283 PR B, PB2 T1 (spec PB2, PB3, PB5's static refusals, as amended in §12):
the stage and the Auto hint, the GPU section's and the embed control's
state, what blocks Run, and whether Validate is allowed, all from one
cached pipeline load and the CLI's own ``decide_embed_stage``.

Fixtures are pipelines serialized by ``ImagePipeline.to_json`` and output
trees built by ``tests._output_layout``'s real publishers. A continuation is
such a tree whose recorded ``embed_stage`` is set (or removed, a pre-#282
state) in the state file the real writer wrote. Torch-free: nothing loads
an embedder.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable

import pytest

import phenotypic
from phenotypic import ImagePipeline
from phenotypic._gui.run_console import _launch_plan
from phenotypic._gui.run_console._launch_plan import launch_plan
from phenotypic.detect import OtsuDetector
from phenotypic.enhance import SubtractBlank
from phenotypic.measure import MeasureDinoEmbedding, MeasureSize, MeasureSymZones
from tests._fakes.fake_gpu_detector import FakeGpuDetector

MEASURE_NEEDS_A_RUN = "Measure re-measures an existing output; choose a folder a previous run wrote"
PREFIX = "This pipeline cannot be run: "


@pytest.fixture(autouse=True)
def _fresh_caches(monkeypatch: pytest.MonkeyPatch):
    """The two caches are module globals; a leaked entry would answer for another test."""
    monkeypatch.setattr(phenotypic, "FakeGpuDetector", FakeGpuDetector, raising=False)
    _launch_plan._pipeline_facts_cached.cache_clear()
    _launch_plan._recorded_stage_cached.cache_clear()
    yield
    _launch_plan._pipeline_facts_cached.cache_clear()
    _launch_plan._recorded_stage_cached.cache_clear()


def _save(tmp_path: Path, name: str, pipeline: ImagePipeline) -> Path:
    # write_text, not to_json(path): the latter appends ``.pht-pipe``.
    path = tmp_path / f"{name}.pht-pipe.json"
    path.write_text(pipeline.to_json(), encoding="utf-8")
    return path


@pytest.fixture
def dino_file(tmp_path: Path) -> Path:
    return _save(tmp_path, "dino", ImagePipeline(
        ops={"det": OtsuDetector()}, meas={"size": MeasureSize(), "dino": MeasureDinoEmbedding()}))


@pytest.fixture
def dino_cpu_file(tmp_path: Path) -> Path:
    return _save(tmp_path, "dino-cpu", ImagePipeline(
        ops={"det": OtsuDetector()}, meas={"size": MeasureSize(), "dino": MeasureDinoEmbedding(device="cpu")}))


@pytest.fixture
def detector_file(tmp_path: Path) -> Path:
    return _save(tmp_path, "detector", ImagePipeline(
        ops=[FakeGpuDetector(threshold=0.3)], meas={"size": MeasureSize()}))


@pytest.fixture
def detector_pinned_dino_file(tmp_path: Path) -> Path:
    return _save(tmp_path, "detector-pinned-dino", ImagePipeline(
        ops=[FakeGpuDetector(threshold=0.3)],
        meas={"size": MeasureSize(), "dino": MeasureDinoEmbedding(device="cpu")}))


@pytest.fixture
def nested_domain_detector_file(tmp_path: Path) -> Path:
    from phenotypic.detect import FilamentousFungiDetector

    return _save(tmp_path, "domain", ImagePipeline(
        ops={"fungi": FilamentousFungiDetector(inoculum_detector=FakeGpuDetector())},
        meas={"size": MeasureSize()}))


@pytest.fixture
def reference_file(tmp_path: Path) -> Path:
    """A measurer whose private detector blank-subtracts: ``--mode measure`` refuses it."""
    private = ImagePipeline(ops={"sb": SubtractBlank(), "det": OtsuDetector()})
    return _save(tmp_path, "reference", ImagePipeline(
        ops={"det": OtsuDetector()}, meas={"zones": MeasureSymZones(center_detector=private)}))


@pytest.fixture
def finished_run(tmp_path: Path) -> Path:
    from tests._output_layout import build_complete_run

    return build_complete_run(tmp_path / "finished")


@pytest.fixture
def continuation_recorded(tmp_path: Path) -> Callable[[str | None], Path]:
    """A finished run whose state records *stage*, or no stage at all (``None``: pre-#282)."""
    from phenotypic.sdk_ import resolve_processing_state_path
    from tests._output_layout import build_complete_run

    def _build(stage: str | None) -> Path:
        out = build_complete_run(tmp_path / f"recorded-{stage}")
        path = resolve_processing_state_path(out)
        state = json.loads(path.read_text(encoding="utf-8"))
        if stage is None:
            state["config"].pop("embed_stage", None)
        else:
            state["config"]["embed_stage"] = stage
        path.write_text(json.dumps(state), encoding="utf-8")
        return out

    return _build


def form(pipeline: Path | None = None, **overrides: Any) -> dict[str, Any]:
    """``launch_plan``'s keywords for a form, local full Auto by default."""
    values: dict[str, Any] = {
        "pipeline_path": None if pipeline is None else str(pipeline),
        "cli_mode": "full",
        "exec_mode": "local",
        "embed_stage": "auto",
        "gpu_slurm_text": "",
        "output_dir": None,
    }
    values.update(overrides)
    return values


# ---------------------------------------------------------------------------
# The GPU section and the embed control
# ---------------------------------------------------------------------------


def test_a_dino_only_pipeline_shows_the_section_on_slurm(dino_file: Path) -> None:
    plan = launch_plan(**form(dino_file, exec_mode="slurm"))
    assert plan.gpu_section_visible
    assert plan.embed_control_enabled


def test_a_cpu_pinned_dino_pipeline_hides_it(dino_cpu_file: Path) -> None:
    plan = launch_plan(**form(dino_cpu_file, exec_mode="slurm"))
    assert not plan.gpu_section_visible
    assert plan.embed_control_enabled


def test_local_never_shows_it(dino_file: Path, detector_file: Path) -> None:
    assert not launch_plan(**form(dino_file, exec_mode="local", embed_stage="gpu")).gpu_section_visible
    assert not launch_plan(**form(detector_file, exec_mode="local")).gpu_section_visible


def test_a_gpu_detector_alone_shows_it_in_full_and_not_in_measure(detector_file: Path, finished_run: Path) -> None:
    """The only test of the rule's ``cli_mode`` half: in measure only ``--gpu-slurm`` is a profile."""
    assert launch_plan(**form(detector_file, exec_mode="slurm")).gpu_section_visible
    measure = launch_plan(**form(detector_file, exec_mode="slurm", cli_mode="measure", output_dir=finished_run))
    assert not measure.gpu_section_visible
    assert not measure.embed_control_enabled           # no embedder: nothing runs in Stage 4


def test_hidden_tokens_never_count_as_a_profile(dino_cpu_file: Path) -> None:
    """I10: tokens left in a hidden section are never a GPU profile."""
    plan = launch_plan(**form(dino_cpu_file, exec_mode="slurm", gpu_slurm_text="partition=exfab"))
    assert not plan.gpu_section_visible and plan.stage == "inline"


def test_a_u12_refusal_shows_the_section_so_its_profile_can_be_entered(
    dino_cpu_file: Path, continuation_recorded
) -> None:
    """L1's I10 gap, the lead's call: U12 asks for ``--gpu-slurm``, so the section shows.

    A CPU-pinned DINO and no ``GpuDetector``: Auto resolves inline even with a
    profile, so the Stage-4 rule hides the section; a SLURM continuation
    recorded ``gpu`` then adopts ``gpu`` only with a profile (U12).
    """
    out = continuation_recorded("gpu")
    refused = launch_plan(**form(dino_cpu_file, exec_mode="slurm", output_dir=out))
    assert refused.gpu_section_visible
    assert refused.blockers and "re-run with the run's --gpu-slurm options" in refused.blockers[0]

    entered = launch_plan(**form(dino_cpu_file, exec_mode="slurm", gpu_slurm_text="partition=exfab",
                                 output_dir=out))
    assert entered.gpu_section_visible
    assert entered.blockers == () and entered.stage == "gpu"

    # A local continuation adopts gpu with no profile: nothing to show.
    assert not launch_plan(**form(dino_cpu_file, exec_mode="local", output_dir=out)).gpu_section_visible


def test_a_refusal_a_profile_cannot_cure_keeps_the_section_hidden(
    dino_cpu_file: Path, continuation_recorded
) -> None:
    """Control for the U12 rule: R3 (an explicit flag against the record) is not cured by a profile."""
    plan = launch_plan(**form(dino_cpu_file, exec_mode="slurm", embed_stage="inline",
                              output_dir=continuation_recorded("gpu")))
    assert plan.blockers and "this run was started with --embed-stage gpu" in plan.blockers[0]
    assert not plan.gpu_section_visible


# ---------------------------------------------------------------------------
# The stage and the Auto hint
# ---------------------------------------------------------------------------


def test_the_hint_shows_adoption_on_a_pre_282_continuation(dino_file: Path, continuation_recorded) -> None:
    """I9: the hint states what the CLI will run, adoption included."""
    out = continuation_recorded(None)
    plan = launch_plan(**form(dino_file, exec_mode="slurm", gpu_slurm_text="partition=exfab", output_dir=out))
    assert plan.stage == "inline" and plan.blockers == ()
    assert plan.hint.startswith("Auto → inline")
    assert "this run was started with --embed-stage inline" in plan.hint


def test_a_gpu_continuation_of_a_detector_pipeline_is_not_refused(
    detector_pinned_dino_file: Path, continuation_recorded
) -> None:
    """A1: a GpuDetector and a CPU-pinned DINO; auto resolves inline, so adoption's profile rule decides."""
    plan = launch_plan(**form(detector_pinned_dino_file, exec_mode="slurm", gpu_slurm_text="",
                              output_dir=continuation_recorded("gpu")))
    assert plan.blockers == () and plan.stage == "gpu"
    assert plan.hint.startswith("Auto → gpu")


def test_an_explicit_choice_shows_only_the_notes(dino_file: Path) -> None:
    plan = launch_plan(**form(dino_file, embed_stage="inline"))
    assert plan.stage == "inline" and plan.hint == ""
    plan = launch_plan(**form(_no_embedder(dino_file.parent), embed_stage="gpu"))
    assert plan.stage == "inline"
    assert plan.hint == "--embed-stage gpu: the pipeline has no embedder, so nothing runs in Stage 4"


def _no_embedder(tmp_path: Path) -> Path:
    return _save(tmp_path, "size-only", ImagePipeline(ops={"det": OtsuDetector()}, meas={"size": MeasureSize()}))


# ---------------------------------------------------------------------------
# Blockers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cli_mode", ["full", "measure"])
def test_r2_is_a_blocker_in_both_modes(dino_cpu_file: Path, finished_run: Path, cli_mode: str) -> None:
    output = finished_run if cli_mode == "measure" else None
    plan = launch_plan(**form(dino_cpu_file, cli_mode=cli_mode, embed_stage="gpu", output_dir=output))
    assert len(plan.blockers) == 1
    assert plan.blockers[0].startswith(PREFIX) and "pinned to device='cpu'" in plan.blockers[0]
    assert plan.stage is None


def test_r3_is_a_blocker_on_a_full_continuation(dino_file: Path, continuation_recorded) -> None:
    plan = launch_plan(**form(dino_file, embed_stage="inline", output_dir=continuation_recorded("gpu")))
    assert plan.blockers[0].startswith(PREFIX)
    assert "this run was started with --embed-stage gpu" in plan.blockers[0]


def test_r3_is_never_a_blocker_in_measure(dino_file: Path, continuation_recorded) -> None:
    """Measure is never a continuation (spec §3.4): no R3, no U12."""
    plan = launch_plan(**form(dino_file, cli_mode="measure", embed_stage="inline",
                              output_dir=continuation_recorded("gpu")))
    assert plan.blockers == () and plan.stage == "inline"


def test_the_unstageable_detector_refusal_is_full_only(nested_domain_detector_file: Path, finished_run: Path) -> None:
    full = launch_plan(**form(nested_domain_detector_file))
    assert len(full.blockers) == 1
    assert full.blockers[0].startswith(PREFIX) and "only composition primitives" in full.blockers[0]
    measure = launch_plan(**form(nested_domain_detector_file, cli_mode="measure", output_dir=finished_run))
    assert measure.blockers == ()


@pytest.mark.parametrize("output", ["none", "missing", "empty"])
def test_measure_without_a_run_is_blocked(dino_file: Path, tmp_path: Path, output: str) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    out = {"none": None, "missing": tmp_path / "new", "empty": empty}[output]
    plan = launch_plan(**form(dino_file, cli_mode="measure", output_dir=out))
    assert plan.blockers[0] == MEASURE_NEEDS_A_RUN
    assert launch_plan(**form(dino_file, cli_mode="full", output_dir=out)).blockers == ()


def test_measure_refuses_a_reference_pipeline_with_the_cli_text(reference_file: Path, finished_run: Path) -> None:
    plan = launch_plan(**form(reference_file, cli_mode="measure", output_dir=finished_run))
    assert plan.blockers[0].startswith(PREFIX)
    assert "--mode measure cannot re-measure a pipeline that reads reference metadata" in plan.blockers[0]
    assert launch_plan(**form(reference_file, cli_mode="full", output_dir=None)).blockers == ()


def test_validate_is_allowed_only_in_full() -> None:
    assert launch_plan(**form(cli_mode="full")).validate_allowed
    assert not launch_plan(**form(cli_mode="measure")).validate_allowed


def test_an_unreadable_pipeline_has_no_pipeline_blockers(tmp_path: Path) -> None:
    broken = tmp_path / "broken.pht-pipe.json"
    broken.write_text("{ not json", encoding="utf-8")
    plan = launch_plan(**form(broken, exec_mode="slurm", embed_stage="gpu"))
    assert plan.blockers == () and plan.stage is None and plan.hint == ""
    assert not plan.gpu_section_visible and not plan.embed_control_enabled


# ---------------------------------------------------------------------------
# One load per file version
# ---------------------------------------------------------------------------


def test_the_pipeline_is_loaded_once_per_file_version(dino_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from phenotypic._cli import _cli_embed_stage

    real = _cli_embed_stage.load_pipeline_or_none
    calls: list[object] = []

    def _counting(*args: Any, **kwargs: Any):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(_cli_embed_stage, "load_pipeline_or_none", _counting)
    for mode in ("local", "slurm"):
        launch_plan(**form(dino_file, exec_mode=mode))
    assert len(calls) == 1
    stat = dino_file.stat()
    os.utime(dino_file, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    launch_plan(**form(dino_file))
    assert len(calls) == 2


def test_the_recorded_stage_is_reread_when_the_state_changes(dino_file: Path, continuation_recorded) -> None:
    """Review M7: the recorded-stage cache follows the state file, not the folder alone.

    A long-lived hub must not keep an old answer after a run rewrites its
    state: the second plan reads the new recorded stage.
    """
    from phenotypic.sdk_ import resolve_processing_state_path

    out = continuation_recorded("inline")
    keywords = form(dino_file, exec_mode="slurm", gpu_slurm_text="partition=exfab", output_dir=out)
    assert launch_plan(**keywords).stage == "inline"

    path = resolve_processing_state_path(out)
    state = json.loads(path.read_text(encoding="utf-8"))
    state["config"]["embed_stage"] = "gpu"
    path.write_text(json.dumps(state), encoding="utf-8")
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

    assert launch_plan(**keywords).stage == "gpu"


def test_a_pipeline_whose_tree_walk_raises_has_no_facts(
    dino_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review M5: only the refusal is a fact; any other walk error is the CLI's to report."""
    from phenotypic._cli import _cli_validation

    def _ambiguous(*_args: Any, **_kwargs: Any) -> None:
        raise KeyError("an ambiguous pipeline slot")

    monkeypatch.setattr(_cli_validation, "find_gpu_detectors", _ambiguous)
    plan = launch_plan(**form(dino_file, exec_mode="slurm"))
    assert plan.blockers == () and plan.stage is None
