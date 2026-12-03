"""Pure integration coverage for GUI scheduler startup wiring.

These tests inject both scheduler-facing dependencies. They never call
``sbatch``, ``squeue``, ``sacct``, or ``scancel``.
"""

from __future__ import annotations

import re
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

import phenotypic._gui.builder as builder_package
import phenotypic._gui.run_console as run_console_package
from phenotypic._cli import _cli_preload
from phenotypic._cli._cli_slurm_lifecycle import (
    CancellationResult,
    append_lifecycle_entry,
    initialize_slurm_lifecycle,
)
from phenotypic._gui._config import CFG_RUN_REGISTRY
from phenotypic._gui.run_console._app import SLURM_OBSERVER_EXTENSION
from phenotypic._gui.run_console._request_safety import (
    build_metadata_preflight,
    confirm_output_target,
)
from phenotypic._gui.run_console._slurm import (
    SlurmSubmitResult,
    SubmittedJobSet,
)
from phenotypic._gui.run_console._slurm_observer import (
    SchedulerCommentQueryResult,
    SchedulerQueryResult,
    SlurmLifecycleObserver,
)
from phenotypic._gui.run_console._state import RunConsoleState
from phenotypic._gui.shell._app import compose_hub
from phenotypic._gui.shell._runs_registry import RunRecord, RunRegistry
from phenotypic._gui.shell._sandbox import SandboxRoot
from phenotypic.sdk_ import JobMetadataKey, atomic_write_json, job_metadata_path


class InMemoryScheduler:
    """Scheduler client whose observations are ordinary Python mappings."""

    def __init__(self) -> None:
        self.states: dict[str, str] = {}
        self.queries: list[tuple[str, ...]] = []

    def query(self, job_ids: Sequence[str]) -> SchedulerQueryResult:
        """Return configured states without starting a subprocess."""
        normalized = tuple(str(item) for item in job_ids)
        self.queries.append(normalized)
        return SchedulerQueryResult(
            states={
                job_id: self.states[job_id]
                for job_id in normalized
                if job_id in self.states
            }
        )

    def find_by_comments(
        self,
        scheduler_epoch: str,
        tokens: Sequence[str],
    ) -> SchedulerCommentQueryResult:
        """Return no unresolved comments for the bounded fixture."""
        del scheduler_epoch, tokens
        return SchedulerCommentQueryResult(matches={})


def _callback_spec_by_name(
    app: Any,
    name: str,
) -> tuple[str, dict[str, Any]]:
    """Return a callback-map key and spec by Python function name."""
    return next(
        (key, spec)
        for key, spec in app.callback_map.items()
        if (callback := spec.get("callback")) is not None
        and callback.__wrapped__.__name__ == name
    )


def _outputs_from_key(output_key: str) -> list[dict[str, str]]:
    """Decode Dash's hashed multi-output callback key."""
    outputs: list[dict[str, str]] = []
    for segment in re.split(r"\.\.\.", output_key.strip(".")):
        component_property = segment.strip(".").split("@", 1)[0]
        component_id, prop = component_property.rsplit(".", 1)
        outputs.append({"id": component_id, "property": prop})
    return outputs


def _post_callback(
    shell_app: Any,
    run_app: Any,
    *,
    callback_name: str,
    input_values: Sequence[object],
    state_values: Sequence[object],
    changed_property: str,
) -> Any:
    """Dispatch one callback through the mounted Dash HTTP endpoint."""
    output_key, spec = _callback_spec_by_name(run_app, callback_name)
    assert len(spec["inputs"]) == len(input_values)
    assert len(spec["state"]) == len(state_values)
    response = shell_app.server.test_client().post(
        "/run/_dash-update-component",
        json={
            "output": output_key,
            "outputs": _outputs_from_key(output_key),
            "inputs": [
                {
                    "id": dependency["id"],
                    "property": dependency["property"],
                    "value": value,
                }
                for dependency, value in zip(
                    spec["inputs"],
                    input_values,
                    strict=True,
                )
            ],
            "state": [
                {
                    "id": dependency["id"],
                    "property": dependency["property"],
                    "value": value,
                }
                for dependency, value in zip(
                    spec["state"],
                    state_values,
                    strict=True,
                )
            ],
            "changedPropIds": [changed_property],
        },
    )
    assert response.status_code == 200, response.get_data(as_text=True)
    return response.get_json()["response"]


def _slurm_action_controls(
    sandbox: SandboxRoot,
    *,
    pipeline: Path,
    images: Path,
    output: Path,
) -> tuple[object, ...]:
    """Build the exact authoritative Run callback state tuple."""
    preflight = build_metadata_preflight(
        sandbox,
        str(images),
        None,
    )
    confirmation = confirm_output_target(sandbox, str(output))
    return (
        str(pipeline),
        str(images),
        str(output),
        "slurm",
        [],
        None,
        None,
        None,
        None,
        None,
        None,
        "test-partition",
        "00:05:00",
        "2G",
        1,
        0,
        None,
        None,
        1,
        None,
        "omit",
        [],
        preflight.to_json(),
        confirmation.to_json(),
        "auto",
        "full",
    )


def _write_mock_submission(
    state: RunConsoleState,
    *,
    record_generation: UUID,
    lifecycle_mode: str,
    job_id: str,
) -> SlurmSubmitResult:
    """Publish scheduler-shaped durable evidence without scheduler commands."""
    assert state.output_dir is not None
    output_dir = Path(state.output_dir)
    scheduler_generation = uuid4()
    initialize_slurm_lifecycle(
        output_dir,
        generation=scheduler_generation.hex,
        mode=lifecycle_mode,
    )
    role = "controller-initial" if lifecycle_mode == "staged" else "chunk"
    metadata: dict[str, object] = {
        JobMetadataKey.GUI_RECORD_GENERATION: str(record_generation),
        "slurm_generation": scheduler_generation.hex,
        "slurm_job_ids": {
            role: {
                "job_id": job_id,
                "role": role,
                "generation": scheduler_generation.hex,
            }
        },
        "chunk_job_ids": (
            {} if lifecycle_mode == "staged" else {"0": job_id}
        ),
    }
    if lifecycle_mode == "staged":
        metadata[JobMetadataKey.ORCHESTRATION_EPOCH] = (
            scheduler_generation.hex
        )
    atomic_write_json(job_metadata_path(output_dir), metadata)
    append_lifecycle_entry(
        output_dir,
        generation=scheduler_generation.hex,
        token=role,
        role=role,
        status="submitted",
        job_id=job_id,
    )
    jobs = SubmittedJobSet(
        primary_id=job_id,
        all_ids=(job_id,),
        roles={role: (job_id,)},
        generation=scheduler_generation,
    )
    return SlurmSubmitResult(
        job_id=job_id,
        output_dir=output_dir,
        stdout="",
        stderr="",
        returncode=0,
        submitted_jobs=jobs,
    )


@pytest.mark.parametrize(
    ("lifecycle_mode", "job_id"),
    (("ordinary", "8101"), ("staged", "8201")),
)
def test_hub_preloads_and_wires_generation_fenced_scheduler_actions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lifecycle_mode: str,
    job_id: str,
) -> None:
    """The real hub seam shares one injected submitter and observer."""
    sandbox = SandboxRoot.from_path(tmp_path)
    pipeline = tmp_path / "pipeline.json"
    images = tmp_path / "images"
    output = tmp_path / f"{lifecycle_mode}-output"
    pipeline.write_text('{"operations": []}', encoding="utf-8")
    images.mkdir()
    (images / "plate.tif").write_bytes(b"one-image")
    output.mkdir()

    startup_events: list[str] = []
    command_invocations: list[Sequence[str]] = []
    submitted_record_generations: list[UUID] = []
    cancellation_calls: list[tuple[Path, str]] = []
    captured_run_apps: list[Any] = []
    scheduler = InMemoryScheduler()

    def trap_scheduler_subprocess(
        command: Sequence[str],
        *_args: object,
        **_kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        command_invocations.append(command)
        raise AssertionError(f"unexpected scheduler subprocess: {command!r}")

    def preload() -> None:
        startup_events.append("preload")

    original_builder_create = builder_package.create_app

    def create_builder_after_preload(*args: object, **kwargs: object) -> Any:
        assert startup_events == ["preload"]
        return original_builder_create(*args, **kwargs)

    original_run_create = run_console_package.create_app

    def capture_run_app(*args: object, **kwargs: object) -> Any:
        app = original_run_create(*args, **kwargs)
        captured_run_apps.append(app)
        return app

    def mock_submitter(
        state: RunConsoleState,
        *,
        sandbox_root: Path,
        record_generation: UUID,
    ) -> SlurmSubmitResult:
        assert sandbox_root == sandbox.root
        submitted_record_generations.append(record_generation)
        return _write_mock_submission(
            state,
            record_generation=record_generation,
            lifecycle_mode=lifecycle_mode,
            job_id=job_id,
        )

    def mock_canceller(
        output_dir: Path,
        scheduler_epoch: str,
    ) -> CancellationResult:
        cancellation_calls.append((output_dir, scheduler_epoch))
        return CancellationResult((job_id,), (), False)

    monkeypatch.setattr(
        _cli_preload,
        "preload_custom_operation_modules",
        preload,
    )
    monkeypatch.setattr(
        builder_package,
        "create_app",
        create_builder_after_preload,
    )
    monkeypatch.setattr(
        run_console_package,
        "create_app",
        capture_run_app,
    )
    monkeypatch.setattr(subprocess, "run", trap_scheduler_subprocess)

    shell_app, _viewer = compose_hub(
        sandbox,
        start_idle_thread=False,
        start_slurm_observer=False,
        slurm_scheduler=scheduler,
        slurm_submitter=mock_submitter,
        slurm_canceller=mock_canceller,
    )

    assert startup_events == ["preload"]
    assert len(captured_run_apps) == 1
    registry = shell_app.server.config[CFG_RUN_REGISTRY]
    observer = shell_app.server.extensions[SLURM_OBSERVER_EXTENSION]
    assert isinstance(registry, RunRegistry)
    assert isinstance(observer, SlurmLifecycleObserver)
    assert observer.registry is registry
    assert observer.scheduler is scheduler

    action_response = _post_callback(
        shell_app,
        captured_run_apps[0],
        callback_name="click_action",
        input_values=(0, 1),
        state_values=(
            *_slurm_action_controls(
                sandbox,
                pipeline=pipeline,
                images=images,
                output=output,
            ),
            0,
        ),
        changed_property="rc-btn-run.n_clicks",
    )
    receipt = action_response["rc-store-active-run-receipt"]["data"]
    action_result = action_response["rc-store-action-result"]["data"]
    run_id = receipt["run_id"]
    assert action_result["outcome"] == "accepted"
    assert action_result["receipt"] == receipt

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        record = registry.get(run_id)
        if record is not None and record.status == "queued":
            break
        time.sleep(0.01)
    else:
        pytest.fail("injected submitter did not publish a queued generation")

    assert isinstance(record, RunRecord)
    assert record.generation is not None
    assert submitted_record_generations == [record.generation]
    assert receipt["generation"] == str(record.generation)
    binding = observer.proven_binding(record)
    assert binding is not None
    assert binding.record_generation == record.generation
    assert binding.scheduler_generation != record.generation
    assert record.lifecycle_epoch == binding.scheduler_epoch

    scheduler.states[job_id] = "RUNNING"
    assert observer.observe_once(run_id) == 1
    running = registry.get(run_id)
    assert running is not None
    assert running.generation == record.generation
    assert running.status == "running"
    assert running.scheduler_ids == (job_id,)
    assert scheduler.queries == [(job_id,)]

    cancel_response = _post_callback(
        shell_app,
        captured_run_apps[0],
        callback_name="click_cancel",
        input_values=(1,),
        state_values=(receipt, 0),
        changed_property="rc-btn-cancel.n_clicks",
    )
    assert cancel_response["rc-store-recents-refresh"]["data"] == 1
    cancelling = registry.get(run_id)
    assert cancelling is not None
    assert cancelling.generation == record.generation
    assert cancelling.status == "cancelling"
    assert cancellation_calls == [(output, binding.scheduler_epoch)]

    replacement = RunRecord(
        run_id=run_id,
        generation=uuid4(),
        mode="slurm",
        output_dir=output,
        rel_path=output.name,
        status="running",
        command_digest="replacement-generation",
    )
    registry.register(replacement, persist=False)
    stale_response = _post_callback(
        shell_app,
        captured_run_apps[0],
        callback_name="click_cancel",
        input_values=(2,),
        state_values=(receipt, 1),
        changed_property="rc-btn-cancel.n_clicks",
    )
    assert (
        "no longer current"
        in stale_response["rc-toast"]["children"].lower()
    )
    assert registry.get(run_id) is replacement
    assert cancellation_calls == [(output, binding.scheduler_epoch)]
    assert command_invocations == []
