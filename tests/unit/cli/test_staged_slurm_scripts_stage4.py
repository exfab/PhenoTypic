"""The Stage-4 SLURM scripts, config v2, the no-detector plan, dispatch and U5 (#282 P5 T2).

Shared env: nothing here loads a backbone or imports torch. The fake
scheduler is the ``submissions`` fixture (``tests/unit/cli/conftest.py``).
"""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime
from pathlib import Path

import pytest

from phenotypic._cli import _cli_embed_stage as embed_stage_module
from phenotypic._cli._cli_embed_stage import (
    pin_embed_revisions,
    recorded_embed_revisions,
    resolve_embed_revisions,
)
from phenotypic._cli._cli_execution_strategies import (
    AutonomousSLURMStrategy,
    create_execution_strategy,
    uses_staged_controller,
)
from phenotypic._cli._cli_staged_controller import _load_controller_config
from phenotypic._cli._cli_staged_slurm import (
    StagedSlurmStrategy,
    _write_staged_job_metadata,
    generate_staged_scripts,
)
from phenotypic._cli._cli_staged_orchestration import (
    load_orchestration_state,
    load_staged_manifest,
)
from phenotypic.sdk_ import RunExitCode
from tests._tiny_run import (
    STAGED_V2,
    dino_pipeline_path,
    output_manager_for,
    pipeline_sha,
    pipeline_with_dino,
    read_job_metadata,
    staged_script_kwargs,
    submit_staged_no_detector,
)

COMMIT = "c" * 40


def _end_submitted_run(out: Path) -> None:
    """The fake scheduler's jobs ended: close the epoch's fence, as a cancel would.

    ``submissions`` ledgers no job, so the fence would otherwise read as a
    submitter still preparing and refuse the next invocation.
    """
    from phenotypic._cli._cli_staged_orchestration import deactivate_orchestration

    assert deactivate_orchestration(out, "failed")


# ---------------------------------------------------------------------------
# Scripts and the v2 controller config
# ---------------------------------------------------------------------------


def test_stage4_script_is_one_unchunked_gpu_array(tmp_path):
    scripts = generate_staged_scripts(**staged_script_kwargs(
        tmp_path, phases=STAGED_V2, n_shards=3, array_limit=1,
        gpu_slurm_args={"slurm_partition": "exfab", "slurm_account": "exfab"}))
    text = scripts["stage4"].read_text(encoding="utf-8")
    assert "#SBATCH --array=0-2" in text and "--gpus-per-node=1" in text
    assert "#SBATCH --partition=exfab" in text and "#SBATCH --account=exfab" in text
    # The prelude exports the deterministic workspace on its own line, before Python.
    assert "\nexport CUBLAS_WORKSPACE_CONFIG=:4096:8\n" in text
    assert text.index("export CUBLAS_WORKSPACE_CONFIG") < text.index("_cli_staged_slurm_worker")
    assert "--stage 4" in text and "--index $SLURM_ARRAY_TASK_ID" in text
    assert f"--worklist {(tmp_path / 'out' / '.phenotypic' / 'slurm_scripts' / 'stage4_worklist.json').absolute()}" in text
    assert "--republish" not in text
    # Never chunked: array_limit=1 split the two-image Stage 1/3 into chunks, not Stage 4.
    assert len(scripts["stage3"]) == 2 and isinstance(scripts["stage4"], Path)


def test_the_stage4_profile_pins_no_gpu_type_and_carries_the_users_flags(tmp_path):
    """U6: shards may land on any GPU model; a constraint comes only from --gpu-slurm."""
    plain = generate_staged_scripts(**staged_script_kwargs(tmp_path / "a", n_shards=2))
    assert "--constraint" not in plain["stage4"].read_text(encoding="utf-8")
    pinned = generate_staged_scripts(**staged_script_kwargs(
        tmp_path / "b", n_shards=2,
        gpu_slurm_args={"slurm_partition": "short_gpu", "slurm_constraint": "gpu_latest",
                        "slurm_time": "01:55:00"}))
    text = pinned["stage4"].read_text(encoding="utf-8")
    assert "#SBATCH --partition=short_gpu" in text and "#SBATCH --constraint=gpu_latest" in text
    assert "#SBATCH --mem=8G" in text           # inherited from --slurm
    assert "#SBATCH --time=01:55:00" in text    # the GPU profile's delta wins
    assert "--constraint" not in pinned["stage3"][0].read_text(encoding="utf-8")


def test_the_v2_config_is_one_the_controller_loads(tmp_path):
    scripts = generate_staged_scripts(**staged_script_kwargs(tmp_path, n_shards=3))
    config = _load_controller_config(scripts["controller_config"])
    assert config["version"] == 2 and config["phases"] == STAGED_V2
    assert config["stage4_script"] == str(scripts["stage4"].absolute())
    assert config["stage4_worklist"].endswith("stage4_worklist.json")
    assert config["n_shards"] == 3 and config["stage3_role"] == "staged"
    assert config["pipeline_sha256"] is None and "republish" not in config
    assert config["detector_slot"] and config["stage1_scripts"] and config["stage2_script"]


def test_a_detector_run_that_embeds_inline_has_no_stage4(tmp_path):
    scripts = generate_staged_scripts(**staged_script_kwargs(
        tmp_path, phases=["stage1", "stage2", "stage3"]))
    config = _load_controller_config(scripts["controller_config"])
    assert config["phases"] == ["stage1", "stage2", "stage3"]
    assert "stage4" not in scripts and "stage4_script" not in config
    assert not (scripts["controller_config"].parent / "stage4.sh").exists()


def test_the_no_detector_plan_has_no_stage1_or_stage2(tmp_path):
    scripts = generate_staged_scripts(**staged_script_kwargs(
        tmp_path, phases=["stage3", "stage4"], stage3_role="single_pass", detector_slot=None,
        drop_originals=True, pipeline_identity={"source_path": "/src/p.json", "sha256": "e" * 64}))
    config = json.loads(scripts["controller_config"].read_text(encoding="utf-8"))
    assert config["version"] == 2 and config["phases"] == ["stage3", "stage4"]
    assert "stage1_scripts" not in config and "detector_slot" not in config and "republish" not in config
    assert "stage1" not in scripts and "stage2" not in scripts
    assert config["stage3_role"] == "single_pass"
    stage3 = scripts["stage3"][0].read_text(encoding="utf-8")
    # The single-pass role reads the input as Stage 1 does.
    assert "--stage3-role single_pass" in stage3 and "--drop-originals" in stage3
    assert "--provenance-pipeline-sha256" in stage3
    _load_controller_config(scripts["controller_config"])


def test_a_staged_stage3_names_no_role(tmp_path):
    scripts = generate_staged_scripts(**staged_script_kwargs(tmp_path, drop_originals=True))
    stage3 = scripts["stage3"][0].read_text(encoding="utf-8")
    assert "--stage3-role" not in stage3 and "--drop-originals" not in stage3


@pytest.mark.parametrize("phases, role, slot", [
    (["stage3", "stage4"], "staged", None),
    (STAGED_V2, "single_pass", "slot"),
    (STAGED_V2, "staged", None),
])
def test_a_role_or_slot_that_does_not_fit_the_phases_is_refused(tmp_path, phases, role, slot):
    with pytest.raises(ValueError):
        generate_staged_scripts(**staged_script_kwargs(
            tmp_path, phases=phases, stage3_role=role, detector_slot=slot))


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def _slurm_config(make_exec_config, tmp_path, **overrides):
    return make_exec_config(
        pipeline_json=dino_pipeline_path(tmp_path), input_path=tmp_path, output_dir=tmp_path / "out",
        slurm_args={"slurm_partition": "intel"}, force_local=False, **overrides)


@pytest.mark.parametrize("embed_stage, strategy", [("inline", AutonomousSLURMStrategy), ("gpu", StagedSlurmStrategy)])
def test_slurm_dispatch_follows_the_resolved_embed_stage(make_exec_config, tmp_path, embed_stage, strategy):
    config = dataclasses.replace(_slurm_config(make_exec_config, tmp_path), embed_stage=embed_stage)
    assert uses_staged_controller(config) is (embed_stage == "gpu")
    assert isinstance(create_execution_strategy(config, output_manager_for(config)), strategy)


@pytest.mark.parametrize("embed_stage, label", [("inline", "SLURM (autonomous)"),
                                                ("gpu", "SLURM (staged controller)")])
def test_the_dry_run_names_the_backend_the_run_takes(make_exec_config, tmp_path, capsys, embed_stage, label):
    """Smoke F7, review M1: the preview's label follows the same predicate as the dispatch."""
    from phenotypic._cli._cli_interactive import _display_execution_backend

    config = dataclasses.replace(_slurm_config(make_exec_config, tmp_path), embed_stage=embed_stage)
    assert _display_execution_backend(config) == "slurm"
    assert f"Selected backend: {label}" in capsys.readouterr().out


def test_a_local_gpu_run_does_not_take_the_controller(make_exec_config, tmp_path):
    config = make_exec_config(pipeline_json=dino_pipeline_path(tmp_path), input_path=tmp_path,
                              embed_stage="gpu")
    assert not uses_staged_controller(config)


# ---------------------------------------------------------------------------
# The no-detector submission, end to end through the fake scheduler
# ---------------------------------------------------------------------------


def test_a_no_detector_submission_writes_the_two_phase_plan(tmp_path, monkeypatch, submissions):
    monkeypatch.setattr(embed_stage_module, "_hub_commit", lambda hf_id: COMMIT)
    result = submit_staged_no_detector(tmp_path, n_shards=3)
    assert result.exit_code == RunExitCode.SUBMITTED, result.output
    assert submissions == ["staged"]
    out = tmp_path / "out"
    metadata = read_job_metadata(out)
    assert metadata["embed_stage"] == "gpu"
    config = _load_controller_config(Path(load_orchestration_state(out)["controller_config"]))
    assert config["phases"] == ["stage3", "stage4"] and config["n_shards"] == 3
    assert config["pipeline_sha256"] == pipeline_sha(dino_pipeline_path(tmp_path))
    state = load_orchestration_state(out)
    assert state["phase"] == "stage3"
    # Stage-3 markers are this run's completion contract too (review I2): the
    # flag is not inverted to steer the finalizer, which reads the recorded
    # detector slot instead, and there is none.
    assert state["stage3_markers_required"] is True
    assert "detector_slot" not in config
    stage4 = Path(config["stage4_script"]).read_text(encoding="utf-8")
    assert "#SBATCH --partition=exfab" in stage4 and "#SBATCH --account=exfab" in stage4
    assert "#SBATCH --array=0-2" in stage4
    assert any(path.endswith("stage4.sh") for path in metadata["chunk_scripts"])


@pytest.mark.parametrize("gpu_detector", [False, True])
def test_submission_uses_verified_pipeline_for_plan_and_revisions(
    tmp_path, tiny_inputs, monkeypatch, submissions, gpu_detector
):
    from phenotypic import ImagePipeline
    from phenotypic._cli import _cli_staged_slurm
    from phenotypic._cli._cli_stage2_token import staged_detector_slot
    from phenotypic.measure import MeasureDinoEmbedding
    from tests._tiny_run import run_cli, with_stage4_dino_objects

    path = with_stage4_dino_objects(tmp_path, fake_gpu=gpu_detector)
    submitted = path.read_bytes()
    other_pipeline = ImagePipeline.from_json(
        with_stage4_dino_objects(tmp_path, fake_gpu=not gpu_detector)
    )
    replacement = ImagePipeline(
        ops=other_pipeline.get_ops(),
        meas=[MeasureDinoEmbedding(size="small")],
    ).to_json()
    assert replacement is not None

    def temporarily_edit(original):
        def invoke(*args, **kwargs):
            path.write_text(replacement, encoding="utf-8")
            try:
                return original(*args, **kwargs)
            finally:
                path.write_bytes(submitted)
        return invoke

    monkeypatch.setattr(
        embed_stage_module,
        "pin_embed_revisions",
        temporarily_edit(embed_stage_module.pin_embed_revisions),
    )
    monkeypatch.setattr(
        _cli_staged_slurm, "_staged_plan", temporarily_edit(_cli_staged_slurm._staged_plan)
    )
    models = []
    monkeypatch.setattr(
        embed_stage_module, "_hub_commit", lambda hf_id: models.append(hf_id) or COMMIT
    )
    out = tmp_path / "out"
    result = run_cli(
        tiny_inputs,
        out,
        pipeline=path,
        slurm=True,
        extra=["--gpu-slurm", "partition=exfab", "--skip-validation"],
    )
    assert result.exit_code == RunExitCode.SUBMITTED, result.output
    assert submissions == ["staged"]
    controller = _load_controller_config(
        Path(load_orchestration_state(out)["controller_config"])
    )
    if gpu_detector:
        assert controller["phases"] == STAGED_V2
        assert controller["detector_slot"] == staged_detector_slot(path)
    else:
        assert controller["phases"] == ["stage3", "stage4"]
        assert "detector_slot" not in controller
    assert controller["pipeline_sha256"] == pipeline_sha(path)
    assert models == ["facebook/dinov2-base"]
    assert read_job_metadata(out)["embed_revisions"] == {"facebook/dinov2-base": COMMIT}


def test_pipeline_edit_during_manifest_hashing_refuses_to_submit(
    tmp_path, monkeypatch, submissions
):
    from phenotypic._cli import _cli_staged_slurm

    path = dino_pipeline_path(tmp_path)
    hash_entries = _cli_staged_slurm._staged_manifest_entries

    def edit_after_hashing(*args):
        entries = hash_entries(*args)
        path.write_bytes(path.read_bytes() + b"\n")
        return entries

    monkeypatch.setattr(_cli_staged_slurm, "_staged_manifest_entries", edit_after_hashing)
    monkeypatch.setattr(embed_stage_module, "_hub_commit", lambda hf_id: COMMIT)
    result = submit_staged_no_detector(tmp_path)

    assert result.exit_code == 2, result.output
    assert "restore the submitted bytes before resuming" in result.output
    assert submissions == []
    assert load_orchestration_state(tmp_path / "out") is None


def test_verified_pipeline_rejects_a_json_string_pointing_to_another_file(tmp_path):
    from phenotypic._cli._cli_staged_orchestration import load_staged_pipeline

    target = dino_pipeline_path(tmp_path)
    pointer = tmp_path / "pointer.json"
    pointer.write_text(json.dumps(str(target)), encoding="utf-8")

    with pytest.raises(ValueError, match="must contain a JSON object"):
        load_staged_pipeline(pointer, pipeline_sha(pointer))


def test_revisions_are_resolved_once_and_recorded(tmp_path, monkeypatch, submissions):
    calls = []
    monkeypatch.setattr(embed_stage_module, "_hub_commit", lambda hf_id: calls.append(hf_id) or COMMIT)
    result = submit_staged_no_detector(tmp_path, n_shards=3)
    assert result.exit_code == RunExitCode.SUBMITTED, result.output
    assert calls == ["facebook/dinov2-base"]
    assert read_job_metadata(tmp_path / "out")["embed_revisions"] == {"facebook/dinov2-base": COMMIT}
    assert recorded_embed_revisions(tmp_path / "out") == {"facebook/dinov2-base": COMMIT}


def test_a_continuation_reuses_the_recorded_revision(tmp_path, monkeypatch, submissions):
    monkeypatch.setattr(embed_stage_module, "_hub_commit", lambda hf_id: COMMIT)
    first = submit_staged_no_detector(tmp_path, n_shards=3)
    assert first.exit_code == RunExitCode.SUBMITTED, first.output
    _end_submitted_run(tmp_path / "out")
    monkeypatch.setattr(embed_stage_module, "_hub_commit", lambda hf_id: pytest.fail("re-resolved"))
    again = submit_staged_no_detector(tmp_path, n_shards=3)                    # the same command again
    assert again.exit_code == RunExitCode.SUBMITTED, again.output
    assert "Continuing" in again.output
    assert read_job_metadata(tmp_path / "out")["embed_revisions"] == {"facebook/dinov2-base": COMMIT}
    assert recorded_embed_revisions(tmp_path / "out") == {"facebook/dinov2-base": COMMIT}


def test_a_continuation_resolves_a_revision_first_recorded_offline(tmp_path, monkeypatch, submissions):
    """Review M10: a recorded None was the offline fallback, never a pin, so an online re-run pins it."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(embed_stage_module, "_hub_commit", lambda hf_id: pytest.fail("asked the hub offline"))
    first = submit_staged_no_detector(tmp_path, n_shards=3)
    assert first.exit_code == RunExitCode.SUBMITTED, first.output
    assert recorded_embed_revisions(tmp_path / "out") == {"facebook/dinov2-base": None}
    _end_submitted_run(tmp_path / "out")
    monkeypatch.delenv("HF_HUB_OFFLINE")
    monkeypatch.setattr(embed_stage_module, "_hub_commit", lambda hf_id: COMMIT)
    again = submit_staged_no_detector(tmp_path, n_shards=3)
    assert again.exit_code == RunExitCode.SUBMITTED, again.output
    assert "Continuing" in again.output
    assert read_job_metadata(tmp_path / "out")["embed_revisions"] == {"facebook/dinov2-base": COMMIT}
    assert recorded_embed_revisions(tmp_path / "out") == {"facebook/dinov2-base": COMMIT}


def test_a_continuation_resolves_missing_pins_in_an_older_empty_record(
    tmp_path, monkeypatch, submissions
):
    from phenotypic._cli._cli_state_management import (
        load_processing_state,
        save_processing_state,
    )

    monkeypatch.setattr(embed_stage_module, "_hub_commit", lambda hf_id: COMMIT)
    result = submit_staged_no_detector(tmp_path)
    assert result.exit_code == RunExitCode.SUBMITTED, result.output
    out = tmp_path / "out"
    _end_submitted_run(out)
    state = load_processing_state(out)
    state.config[embed_stage_module.EMBED_REVISIONS_CONFIG_KEY] = {}
    save_processing_state(state, out)

    again = submit_staged_no_detector(tmp_path)
    assert again.exit_code == RunExitCode.SUBMITTED, again.output
    assert recorded_embed_revisions(out) == {"facebook/dinov2-base": COMMIT}


def test_auto_never_adopts_gpu_onto_the_cpu_profile(tmp_path, monkeypatch, submissions):
    """U12 edge: a recorded-gpu no-detector SLURM run re-run without --gpu-slurm.

    ``auto`` would adopt ``gpu``, but this continuation has no GPU profile,
    so its Stage 4 would go out on the ``--slurm`` CPU profile. It is one
    usage line naming ``--gpu-slurm``, before anything is submitted, and
    ``--skip-validation`` (which skips ``PF-GPU-PARTITION``) cannot bypass it.
    """
    from tests._tiny_run import run_cli

    monkeypatch.setattr(embed_stage_module, "_hub_commit", lambda hf_id: COMMIT)
    first = submit_staged_no_detector(tmp_path, n_shards=2)
    assert first.exit_code == RunExitCode.SUBMITTED, first.output
    assert read_job_metadata(tmp_path / "out")["embed_stage"] == "gpu"
    _end_submitted_run(tmp_path / "out")
    again = run_cli(tmp_path / "in", tmp_path / "out", pipeline=dino_pipeline_path(tmp_path), slurm=True,
                    extra=["--skip-validation"])
    assert again.exit_code == 2, again.output
    errors = [line for line in again.output.splitlines() if line.startswith("Error:")]
    assert len(errors) == 1 and "--gpu-slurm" in errors[0] and "CPU profile" in errors[0], again.output
    assert submissions == ["staged"]                       # the refused re-run submitted nothing


def test_a_restart_resolves_again(tmp_path, monkeypatch, submissions):
    monkeypatch.setattr(embed_stage_module, "_hub_commit", lambda hf_id: COMMIT)
    assert submit_staged_no_detector(tmp_path).exit_code == RunExitCode.SUBMITTED
    _end_submitted_run(tmp_path / "out")
    monkeypatch.setattr(embed_stage_module, "_hub_commit", lambda hf_id: "d" * 40)
    result = submit_staged_no_detector(tmp_path, extra=["--restart"])
    assert result.exit_code == RunExitCode.SUBMITTED, result.output
    assert read_job_metadata(tmp_path / "out")["embed_revisions"] == {"facebook/dinov2-base": "d" * 40}


def test_offline_revision_falls_back_with_one_warning(monkeypatch, capsys):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(embed_stage_module, "_hub_commit", lambda hf_id: pytest.fail("asked the hub offline"))
    assert resolve_embed_revisions(pipeline_with_dino()) == {"facebook/dinov2-base": None}
    err = capsys.readouterr().err
    assert err.count("resolves on its own") == 1 and "facebook/dinov2-base" in err


def test_a_hub_error_falls_back_with_one_warning(monkeypatch, capsys):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    def _down(hf_id):
        raise OSError("network is unreachable")

    monkeypatch.setattr(embed_stage_module, "_hub_commit", _down)
    assert resolve_embed_revisions(pipeline_with_dino()) == {"facebook/dinov2-base": None}
    err = capsys.readouterr().err
    assert err.count("resolves on its own") == 1 and "network is unreachable" in err


def test_a_pinned_embedder_and_a_shared_model_are_asked_once(monkeypatch):
    from phenotypic import ImagePipeline
    from phenotypic.measure import MeasureDinoEmbedding

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    calls = []
    monkeypatch.setattr(embed_stage_module, "_hub_commit", lambda hf_id: calls.append(hf_id) or COMMIT)
    pipe = ImagePipeline(meas={
        "a": MeasureDinoEmbedding(), "b": MeasureDinoEmbedding(name="second", pooling="crop_mean"),
        "pinned": MeasureDinoEmbedding(size="small", revision="a" * 40),
    })
    assert resolve_embed_revisions(pipe) == {"facebook/dinov2-base": COMMIT}
    assert calls == ["facebook/dinov2-base"]


def test_an_inline_run_pins_nothing(make_exec_config, tmp_path, monkeypatch):
    monkeypatch.setattr(embed_stage_module, "_hub_commit", lambda hf_id: pytest.fail("an inline run asked"))
    config = _slurm_config(make_exec_config, tmp_path)
    pin_embed_revisions(config, tmp_path / "out")
    assert config.embed_revisions is None


# ---------------------------------------------------------------------------
# The submitter reuses the identities a continuation's split built
# ---------------------------------------------------------------------------


def test_the_submitter_reuses_precomputed_entries(make_exec_config, tmp_path, monkeypatch, submissions):
    """Review I4: an entry the CLI's split built is not hashed again by the submitter."""
    from phenotypic._cli import _cli_staged_slurm
    from phenotypic._cli._cli_staged_orchestration import StagedManifestEntry
    from phenotypic._cli._cli_types import Dataset

    image = tmp_path / "in" / "ds" / "plate_1.tif"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"x")
    entry = StagedManifestEntry("ds", image.name, "plate_1", str(image), work_id="w-precomputed")
    monkeypatch.setattr(_cli_staged_slurm, "staged_manifest_entry",
                        lambda *a, **k: pytest.fail("hashed the input again"))
    monkeypatch.setattr(_cli_staged_slurm, "_staged_manifest_entries",
                        lambda *a, **k: pytest.fail("hashed the input again"))
    config = dataclasses.replace(
        _slurm_config(make_exec_config, tmp_path), embed_stage="gpu",
        gpu_slurm_args={"slurm_partition": "exfab"},
        staged_manifest_entries={("ds", image): entry})
    out = tmp_path / "out"
    StagedSlurmStrategy(config, output_manager_for(config)).execute(
        [Dataset(name="ds", images=[image], input_dir=image.parent, output_dir=out)], out)
    manifest = load_staged_manifest(out / ".phenotypic" / "slurm_scripts" / "staged_manifest.json")
    assert [e.work_id for e in manifest] == ["w-precomputed"]


def test_manifest_work_id_uses_submitted_pipeline_bytes(make_exec_config, tmp_path):
    from phenotypic._cli._cli_identity import mint_run_identity
    from phenotypic._cli._cli_staged_slurm import staged_manifest_entry
    from phenotypic._core._provenance import pipeline_source_identity

    config = _slurm_config(make_exec_config, tmp_path)
    config.embed_stage = "gpu"
    config.pipeline_identity = pipeline_source_identity(config.pipeline_json)
    image = config.input_path / "plate.tif"
    image.parent.mkdir(parents=True, exist_ok=True)
    image.write_bytes(b"image")
    before = staged_manifest_entry(config, "dataset", image)
    before_generation = mint_run_identity(dataclasses.replace(config), restart=False)
    with config.pipeline_json.open("ab") as handle:
        handle.write(b"\n")
    after = staged_manifest_entry(config, "dataset", image)

    assert after.work_id == before.work_id
    assert mint_run_identity(
        dataclasses.replace(config), restart=False
    ).processing_generation == before_generation.processing_generation


def test_the_submitter_hashes_the_missing_entries_on_threads(make_exec_config, tmp_path, monkeypatch, submissions):
    """P6 review M8: entries the CLI did not build are each ``staged_manifest_entry``'s, hashed on threads."""
    import threading

    from phenotypic._cli import _cli_staged_slurm, _cli_utils
    from phenotypic._cli._cli_types import Dataset

    images = []
    for name in ("plate_1.tif", "plate_2.tif", "plate_3.tif"):
        image = tmp_path / "in" / "ds" / name
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(name.encode())
        images.append(image)
    seen: dict = {"images": [], "main_thread": []}
    real_entry, real_count = _cli_staged_slurm.staged_manifest_entry, _cli_utils.resolve_local_worker_count

    def _entry(config, dataset_name, image):
        seen["images"].append(image)
        seen["main_thread"].append(threading.current_thread() is threading.main_thread())
        return real_entry(config, dataset_name, image)

    def _count(n_jobs, work_items):
        seen["n_jobs"] = real_count(n_jobs, work_items)
        return seen["n_jobs"]

    monkeypatch.setattr(_cli_staged_slurm, "staged_manifest_entry", _entry)
    monkeypatch.setattr(_cli_utils, "resolve_local_worker_count", _count)
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
    config = dataclasses.replace(
        _slurm_config(make_exec_config, tmp_path), embed_stage="gpu",
        gpu_slurm_args={"slurm_partition": "exfab"}, n_jobs=-1)
    out = tmp_path / "out"
    StagedSlurmStrategy(config, output_manager_for(config)).execute(
        [Dataset(name="ds", images=images, input_dir=images[0].parent, output_dir=out)], out)
    assert sorted(seen["images"]) == images and seen["n_jobs"] == 3   # once each; min(allocation, images)
    assert not any(seen["main_thread"])                               # on the pool, not serially
    manifest = load_staged_manifest(out / ".phenotypic" / "slurm_scripts" / "staged_manifest.json")
    expected = [real_entry(config, "ds", image).work_id for image in images]
    assert [e.work_id for e in manifest] == expected                  # the same identity, in order


def test_the_job_metadata_records_the_revisions(make_exec_config, tmp_path):
    config = dataclasses.replace(_slurm_config(make_exec_config, tmp_path), embed_stage="gpu",
                                 embed_revisions={"facebook/dinov2-base": COMMIT})
    out = tmp_path / "out"
    _write_staged_job_metadata(
        datasets=[], output_dir=out, config=config,
        scripts={"stage3": [Path("s3.sh")], "stage4": Path("s4.sh"), "finalizer": Path("f.sh"),
                 "controller": Path("c.sh")},
        job_ids=[], start_time=datetime.now(), epoch="e")
    metadata = read_job_metadata(out)
    assert metadata["embed_revisions"] == {"facebook/dinov2-base": COMMIT}
    assert metadata["chunk_scripts"] == ["c.sh", "s3.sh", "s4.sh", "f.sh"]
