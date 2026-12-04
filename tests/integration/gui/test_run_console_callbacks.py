"""Phase 6 regression tests for the Run console callback wiring.

Targets the bugs found in the Phase 6 post-impl review:

* H3: Local re-run on the same output dir would `RuntimeError` because
  the prior handle was never reaped (`runner.reap` is caller-driven).
  The Run callback now reaps before starting.
* C2: Validate runs registered with ``mode="local"`` blocked subsequent
  Local runs via the concurrency cap. They now register as
  ``mode="validate"`` and ``_local_run_active`` excludes them.
* H4: ``refresh_recents`` previously took ``RC_INTERVAL_LOG.n_intervals``
  as an Input, walking the sandbox every second. It now subscribes
  only to ``RC_STORE_RECENTS_REFRESH``.

These tests poke the implementation directly (not through Dash's
``/_dash-update-component`` round trip) where possible, since Dash's
callback dispatch isn't the seam that breaks. The aim is fast unit-ish
coverage for the post-review fixes.
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import Future
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from dash import no_update

import phenotypic._gui.run_console._app as app_module
import phenotypic._gui.run_console._callbacks as callbacks_module
from phenotypic._gui.run_console._callbacks import (
    _SlurmLogTailCache,
    _action_control_states,
    _local_run_active,
    _resolved_output_identity,
    _run_receipt,
    _state_from_action_controls,
    _track_pending_slurm,
)
from phenotypic._gui.run_console._state import RunConsoleState
from phenotypic._gui.run_console._slurm import SlurmSubmitResult
from phenotypic._gui.run_console._slurm import (
    SlurmFinishedWithoutSubmission,
    SlurmSubmitPending,
    SubmittedJobSet,
)
from phenotypic._gui.run_console._slurm_observer import SlurmLifecycleObserver
from phenotypic._gui.run_console._runner import LocalRunner
from phenotypic._gui.run_console._app import create_app
from phenotypic._gui.run_console._request_safety import (
    build_metadata_preflight,
    confirm_output_target,
)
from phenotypic._gui.shell._runs_registry import RunRecord, RunRegistry
from phenotypic._gui.shell._sandbox import SandboxRoot
from phenotypic._cli._cli_slurm_lifecycle import (
    CancellationResult,
    append_lifecycle_entry,
    initialize_slurm_lifecycle,
    lifecycle_state_path,
    load_slurm_lifecycle,
)
from phenotypic.sdk_ import atomic_write_json, job_metadata_path


def _durable_submission(
    output_dir: Path,
    *,
    job_id: str = "701",
    role: str = "controller-initial",
) -> SubmittedJobSet:
    """Write one exact lifecycle generation and return its typed job set."""
    generation = uuid4()
    initialize_slurm_lifecycle(
        output_dir,
        generation=generation.hex,
        mode="ordinary",
    )
    atomic_write_json(
        job_metadata_path(output_dir),
        {
            "slurm_generation": generation.hex,
            "slurm_job_ids": {
                role: {
                    "job_id": job_id,
                    "role": role,
                    "generation": generation.hex,
                }
            },
            "chunk_job_ids": {},
        },
    )
    append_lifecycle_entry(
        output_dir,
        generation=generation.hex,
        token=role,
        role=role,
        status="submitted",
        job_id=job_id,
    )
    return SubmittedJobSet(
        primary_id=job_id,
        all_ids=(job_id,),
        roles={role: (job_id,)},
        generation=generation,
    )


@pytest.fixture()
def runner() -> LocalRunner:
    return LocalRunner()


@pytest.fixture()
def registry() -> RunRegistry:
    return RunRegistry()


def test_resolved_output_identity_uses_posix_registry_path(
    tmp_path: Path,
) -> None:
    sandbox = SandboxRoot.from_path(tmp_path)
    output_dir = tmp_path / "nested" / "run"

    resolved, rel_path = _resolved_output_identity(
        RunConsoleState(output_dir=str(output_dir)),
        sandbox=sandbox,
    )

    assert resolved == output_dir
    assert rel_path == "nested/run"


def _callback_by_name(app: Any, name: str) -> Any:
    """Return one unwrapped Dash callback by its Python function name."""
    return next(
        callback.__wrapped__
        for spec in app.callback_map.values()
        if (callback := spec.get("callback")) is not None
        and callback.__wrapped__.__name__ == name
    )


def _guard_action_controls(
    sandbox: SandboxRoot,
    controls: tuple[Any, ...],
    *,
    metadata_choice: str = "omit",
    acknowledgement: list[str] | None = None,
    embed_stage: str = "auto",
    cli_mode: str = "full",
) -> tuple[Any, ...]:
    """Add current output and metadata receipts to the legacy control prefix.

    The preflight is built as the form builds it: without the input folder
    in measure mode (``refresh_metadata_preflight``).
    """
    assert len(controls) == 20
    preflight = build_metadata_preflight(
        sandbox,
        controls[1],
        controls[19],
        measure=cli_mode == "measure",
    )
    confirmation = confirm_output_target(sandbox, controls[2])
    return (
        *controls,
        metadata_choice,
        acknowledgement or [],
        preflight.to_json(),
        confirmation.to_json(),
        embed_stage,
        cli_mode,
    )


# ---------------------------------------------------------------------------
# H3: rerun the same output dir
# ---------------------------------------------------------------------------


def test_local_runner_reap_unblocks_rerun(
    runner: LocalRunner,
    tmp_path: Path,
) -> None:
    """Reaping a completed handle drops it so the same run_id can re-start.

    Reap must present the retained generation, so a stale caller cannot drop
    a later same-id handle before the replacement starts.
    """
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    argv = [sys.executable, "-c", "print('first')"]
    first_generation = uuid4()
    handle = runner.start(
        "plate-0",
        argv,
        output_dir=output_dir,
        generation=first_generation,
    )
    handle.process.wait(timeout=5.0)

    # Without reap, start() would refuse the second invocation.
    with pytest.raises(RuntimeError):
        runner.start(
            "plate-0",
            argv,
            output_dir=output_dir,
            generation=first_generation,
        )

    # Reaping drops the prior handle.
    rc = runner.reap("plate-0", generation=first_generation)
    assert rc == 0
    second_generation = uuid4()
    handle2 = runner.start(
        "plate-0",
        argv,
        output_dir=output_dir,
        generation=second_generation,
    )
    handle2.process.wait(timeout=5.0)
    runner.reap("plate-0", generation=second_generation)


# ---------------------------------------------------------------------------
# C2: validate runs do not block Local runs
# ---------------------------------------------------------------------------


def test_local_run_active_excludes_validate_records(
    runner: LocalRunner,
    registry: RunRegistry,
    tmp_path: Path,
) -> None:
    """``_local_run_active`` ignores ``mode="validate"`` records.

    Previously a long-running dry-run probe registered as
    ``mode="local"`` would block the Run button via the concurrency cap.
    The fix tags validate records distinctly so the cap only considers
    real Local runs.
    """
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    validate_generation = uuid4()
    handle = runner.start(
        "validate-1",
        [sys.executable, "-c", "import time; time.sleep(2)"],
        output_dir=output_dir,
        generation=validate_generation,
    )
    registry.register(
        RunRecord(
            run_id="validate-1",
            mode="validate",
            output_dir=output_dir,
            rel_path="out",
            generation=validate_generation,
            status="running",
        )
    )
    local_generation = uuid4()
    try:
        assert (
            runner.is_running(
                "validate-1",
                generation=validate_generation,
            )
            is True
        )
        assert _local_run_active(runner, registry) is False
        registry.register(
            RunRecord(
                run_id="local-1",
                mode="local",
                output_dir=output_dir,
                rel_path="out",
                generation=local_generation,
                status="running",
            )
        )
        assert _local_run_active(runner, registry) is False
        runner.start(
            "local-1",
            [sys.executable, "-c", "import time; time.sleep(2)"],
            output_dir=output_dir,
            generation=local_generation,
        )
        assert _local_run_active(runner, registry) is True
    finally:
        runner.stop(
            "validate-1",
            generation=validate_generation,
            grace_seconds=0.1,
        )
        runner.stop(
            "local-1",
            generation=local_generation,
            grace_seconds=0.1,
        )
        runner.reap("validate-1", generation=validate_generation)
        runner.reap("local-1", generation=local_generation)
        del handle


# ---------------------------------------------------------------------------
# Async SLURM submit infrastructure
# ---------------------------------------------------------------------------


def test_slurm_future_terminalizes_stable_record_without_browser_poll(
    tmp_path: Path,
) -> None:
    """The future callback updates its allocated generation immediately."""
    registry = RunRegistry()
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    record = registry.allocate(
        mode="slurm",
        output_dir=output_dir,
        rel_path="out",
        command_digest="digest",
        status="submitting",
    )
    assert record.generation is not None
    jobs = _durable_submission(output_dir)
    observer = SlurmLifecycleObserver(registry)
    future: Future[SlurmSubmitResult] = Future()
    _track_pending_slurm(
        record.run_id,
        record.generation,
        future,
        registry=registry,
        observer=observer,
    )

    future.set_result(
        SlurmSubmitResult(
            job_id="701",
            output_dir=output_dir,
            stdout="",
            stderr="",
            returncode=0,
            submitted_jobs=jobs,
        )
    )

    updated = registry.get(record.run_id)
    assert updated is not None
    assert updated.status == "queued"
    assert updated.scheduler_ids == ("701",)
    assert updated.primary_scheduler_id == "701"


def test_slurm_future_cannot_update_replaced_generation(
    tmp_path: Path,
) -> None:
    """A late callback cannot write through a stale launch generation."""
    registry = RunRegistry()
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    current = RunRecord(
        run_id="out",
        generation=uuid4(),
        mode="slurm",
        output_dir=output_dir,
        rel_path="out",
        status="submitting",
        command_digest="current",
    )
    registry.register(current)
    stale_generation = uuid4()
    jobs = _durable_submission(output_dir, job_id="702")
    observer = SlurmLifecycleObserver(registry)
    future: Future[SlurmSubmitResult] = Future()
    _track_pending_slurm(
        "out",
        stale_generation,
        future,
        registry=registry,
        observer=observer,
    )

    future.set_result(
        SlurmSubmitResult(
            "702",
            output_dir,
            "",
            "",
            0,
            submitted_jobs=jobs,
        )
    )

    unchanged = registry.get("out")
    assert unchanged is not None
    assert unchanged.generation == current.generation
    assert unchanged.status == "submitting"
    assert unchanged.scheduler_ids == ()


def test_slurm_future_failure_preserves_diagnostic_record(
    tmp_path: Path,
) -> None:
    """Submission failures terminalize instead of deleting their run row."""
    registry = RunRegistry()
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    record = registry.allocate(
        mode="slurm",
        output_dir=output_dir,
        rel_path="out",
        command_digest="digest",
        status="submitting",
    )
    assert record.generation is not None
    observer = SlurmLifecycleObserver(registry)
    future: Future[SlurmSubmitResult] = Future()
    _track_pending_slurm(
        record.run_id,
        record.generation,
        future,
        registry=registry,
        observer=observer,
    )

    future.set_exception(RuntimeError("scheduler unavailable"))

    failed = registry.get(record.run_id)
    assert failed is not None
    assert failed.status == "failed"
    assert failed.status_detail == "RuntimeError: scheduler unavailable"


def test_pending_timeout_binds_generation_and_remains_nonterminal(
    tmp_path: Path,
) -> None:
    """An unresolved timeout is observer-owned, not a submission failure."""
    registry = RunRegistry()
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    record = registry.allocate(
        mode="slurm",
        output_dir=output_dir,
        rel_path="out",
        command_digest="digest",
        status="submitting",
    )
    assert record.generation is not None
    scheduler_generation = uuid4()
    initialize_slurm_lifecycle(
        output_dir,
        generation=scheduler_generation.hex,
        mode="ordinary",
    )
    append_lifecycle_entry(
        output_dir,
        generation=scheduler_generation.hex,
        token="controller-initial",
        role="controller-initial",
        status="intent",
    )
    observer = SlurmLifecycleObserver(registry)
    future: Future[SlurmSubmitResult] = Future()
    _track_pending_slurm(
        record.run_id,
        record.generation,
        future,
        registry=registry,
        observer=observer,
    )

    future.set_exception(
        SlurmSubmitPending(
            output_dir=output_dir,
            generation=scheduler_generation,
            unresolved_tokens=("controller-initial",),
            submitted_jobs=None,
            scheduler_available=False,
            returncode=-1,
        )
    )

    updated = registry.get(record.run_id)
    assert updated is not None
    assert updated.status == "unknown"
    assert updated.terminal_at is None
    assert "remains recoverable" in (updated.status_detail or "")
    assert (record.run_id, record.generation) in observer._bindings  # noqa: SLF001


# #283 PA1 T4: the submitter finished in-process (exit 0/3), nothing queued.


def _finish_without_submission(
    tmp_path: Path,
    *,
    build: str,
    returncode: int,
    cancelling: bool = False,
) -> tuple[RunRegistry, RunRecord, SubmittedJobSet, Any]:
    """Launch a SLURM record, let the "CLI" write its tree, then land 0/3.

    A previous, finished generation's durable job set and its inactive fence
    are on disk beside the tree, so a callback that bound or cancelled it
    would be visible.
    """
    from tests._output_layout import build_complete_run, build_run_with_failures

    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    output_dir = tmp_path / "run"
    record = registry.allocate(
        mode="slurm",
        output_dir=output_dir,
        rel_path="run",
        command_digest="digest",
        status="submitting",
    )
    assert record.generation is not None
    if build == "complete":
        build_complete_run(tmp_path)
    else:
        build_run_with_failures(tmp_path)
    previous = _durable_submission(output_dir, job_id="777")
    fence = load_slurm_lifecycle(output_dir)
    assert fence is not None
    atomic_write_json(lifecycle_state_path(output_dir), {**fence, "active": False})
    if cancelling:
        assert registry.compare_and_set(
            record.run_id, record.generation, status="cancelling"
        )
    app = create_app(
        sandbox,
        registry=registry,
        start_slurm_observer=False,
    )
    observer = SlurmLifecycleObserver(registry)
    cancel_calls: list[tuple[Any, ...]] = []

    def canceller(*args: Any) -> CancellationResult:
        cancel_calls.append(args)
        raise AssertionError("a finished-in-process launch cancels nothing")

    future: Future[Any] = Future()
    _track_pending_slurm(
        record.run_id,
        record.generation,
        future,
        registry=registry,
        observer=observer,
        slurm_canceller=canceller,
    )
    future.set_result(
        SlurmFinishedWithoutSubmission(
            returncode=returncode,
            output_dir=output_dir,
            stdout="",
            stderr="",
        )
    )
    landed = registry.get(record.run_id)
    assert landed is not None
    assert cancel_calls == []
    assert (record.run_id, record.generation) not in observer._bindings  # noqa: SLF001
    assert landed.scheduler_ids == ()
    assert landed.lifecycle_epoch == record.lifecycle_epoch
    assert landed.lifecycle_epoch != previous.generation.hex
    banner = _callback_by_name(app, "resolve_pending_slurm")(
        1, _run_receipt(record), 0
    )
    return registry, landed, previous, banner


def test_a_0_result_lands_terminal_and_says_so(tmp_path: Path) -> None:
    from phenotypic._gui.shell._runs_registry import (
        FINISHED_WITHOUT_SUBMISSION_DETAIL,
    )

    _, landed, _, banner = _finish_without_submission(
        tmp_path, build="complete", returncode=0
    )

    assert landed.status == "complete"
    assert landed.returncode == 0
    is_open, children, icon, _header, _refresh = banner
    assert is_open is True
    assert FINISHED_WITHOUT_SUBMISSION_DETAIL in children
    assert icon == "primary"


def test_a_3_result_lands_complete_with_failures(tmp_path: Path) -> None:
    from phenotypic._gui.shell._runs_registry import (
        FINISHED_WITHOUT_SUBMISSION_DETAIL,
    )

    _, landed, _, banner = _finish_without_submission(
        tmp_path, build="with_failures", returncode=3
    )

    assert (landed.status, landed.failed_images) == (
        "complete_with_failures",
        1,
    )
    _is_open, children, _icon, _header, _refresh = banner
    assert FINISHED_WITHOUT_SUBMISSION_DETAIL in children
    assert "complete · 1 failed" in children


@pytest.mark.parametrize("returncode", [0, 3])
def test_a_cancelling_record_meeting_a_0_3_result_is_cancelled(
    tmp_path: Path, returncode: int
) -> None:
    _, landed, _, _ = _finish_without_submission(
        tmp_path,
        build="with_failures",
        returncode=returncode,
        cancelling=True,
    )

    assert landed.status == "cancelled"
    assert landed.terminal_at is not None


@pytest.mark.parametrize("lifecycle_mode", ["ordinary", "staged"])
def test_slurm_cancel_fences_exact_epoch_and_stays_cancelling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lifecycle_mode: str,
) -> None:
    """Ordinary and staged Cancel share the observer-owned semantics."""
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    record = registry.allocate(
        mode="slurm",
        output_dir=output_dir,
        rel_path="out",
        command_digest="digest",
        status="running",
    )
    assert record.generation is not None
    scheduler_generation = uuid4()
    initialize_slurm_lifecycle(
        output_dir,
        generation=str(scheduler_generation),
        mode=lifecycle_mode,
    )
    observer = SlurmLifecycleObserver(registry)
    atomic_write_json(
        job_metadata_path(output_dir),
        {
            "gui_record_generation": str(record.generation),
            "slurm_generation": str(scheduler_generation),
            "slurm_job_ids": {},
            "chunk_job_ids": {},
        },
    )
    assert observer.reconcile_durable_binding(record) is True
    calls: list[tuple[Path, str]] = []

    def fake_cancel(output: Path, generation: str, **_kwargs: object) -> Any:
        calls.append((output, generation))
        return CancellationResult(("801",), (), False)

    monkeypatch.setattr(
        "phenotypic._cli._cli_slurm_lifecycle.cancel_generation",
        fake_cancel,
    )
    app = create_app(
        sandbox,
        registry=registry,
        slurm_observer=observer,
        start_slurm_observer=False,
    )

    response = _callback_by_name(app, "click_cancel")(
        1,
        _run_receipt(record),
        0,
    )

    assert calls == [(output_dir, str(scheduler_generation))]
    updated = registry.get(record.run_id)
    assert updated is not None
    assert updated.status == "cancelling"
    assert updated.terminal_at is None
    assert response[-1] == 1


def test_cancel_before_new_epoch_never_adopts_stale_output_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Early Cancel waits for the submitter's exact new durable generation."""
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    stale_generation = uuid4()
    initialize_slurm_lifecycle(
        output_dir,
        generation=stale_generation.hex,
        mode="ordinary",
    )
    stale_state_path = (
        output_dir / ".phenotypic" / "progress" / "slurm_lifecycle.json"
    )
    stale_state = __import__("json").loads(
        stale_state_path.read_text(encoding="utf-8")
    )
    stale_state["active"] = False
    atomic_write_json(stale_state_path, stale_state)
    atomic_write_json(
        job_metadata_path(output_dir),
        {
            "gui_record_generation": str(uuid4()),
            "slurm_generation": stale_generation.hex,
            "slurm_job_ids": {},
            "chunk_job_ids": {},
        },
    )
    record = registry.allocate(
        mode="slurm",
        output_dir=output_dir,
        rel_path="out",
        command_digest="new-command",
        status="submitting",
    )
    assert record.generation is not None
    observer = SlurmLifecycleObserver(registry)
    future: Future[Any] = Future()
    assert future.set_running_or_notify_cancel() is True
    _track_pending_slurm(
        record.run_id,
        record.generation,
        future,
        registry=registry,
        observer=observer,
    )
    calls: list[str] = []

    def fake_cancel(
        _output: Path,
        generation: str,
        **_kwargs: object,
    ) -> CancellationResult:
        calls.append(generation)
        return CancellationResult(("9901", "9902"), (), False)

    monkeypatch.setattr(
        "phenotypic._cli._cli_slurm_lifecycle.cancel_generation",
        fake_cancel,
    )
    app = create_app(
        sandbox,
        registry=registry,
        slurm_observer=observer,
        start_slurm_observer=False,
    )

    response = _callback_by_name(app, "click_cancel")(
        1,
        _run_receipt(record),
        0,
    )

    assert calls == []
    assert response[-1] == 1
    cancelling = registry.get(record.run_id)
    assert cancelling is not None and cancelling.status == "cancelling"
    assert cancelling.lifecycle_epoch == str(record.generation)
    assert cancelling.lifecycle_epoch != stale_generation.hex

    scheduler_generation = uuid4()
    initialize_slurm_lifecycle(
        output_dir,
        generation=scheduler_generation.hex,
        mode="ordinary",
    )
    atomic_write_json(
        job_metadata_path(output_dir),
        {
            "gui_record_generation": str(record.generation),
            "slurm_generation": scheduler_generation.hex,
            "slurm_job_ids": {
                "chunk-0": {
                    "job_id": "9901",
                    "role": "chunk",
                    "generation": scheduler_generation.hex,
                },
                "finalizer": {
                    "job_id": "9902",
                    "role": "finalizer",
                    "generation": scheduler_generation.hex,
                },
            },
            "chunk_job_ids": {"0": "9901"},
        },
    )
    jobs = SubmittedJobSet(
        primary_id="9901",
        all_ids=("9901", "9902"),
        roles={"chunk": ("9901",), "finalizer": ("9902",)},
        generation=scheduler_generation,
    )
    future.set_result(
        SlurmSubmitResult(
            job_id="9901",
            output_dir=output_dir,
            stdout="",
            stderr="",
            returncode=0,
            submitted_jobs=jobs,
        )
    )

    assert calls == [scheduler_generation.hex]
    assert stale_generation.hex not in calls
    bound = registry.get(record.run_id)
    assert bound is not None
    assert bound.status == "cancelling"
    assert bound.lifecycle_epoch == scheduler_generation.hex


def test_stale_cancel_receipt_cannot_stop_replacement_generation(
    tmp_path: Path,
) -> None:
    """A stale browser receipt cannot stop a newer run with the same run id."""
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    runner = LocalRunner()
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    predecessor = registry.allocate(
        mode="local",
        output_dir=output_dir,
        rel_path="out",
        command_digest="first",
        status="complete",
    )
    stale_receipt = _run_receipt(predecessor)
    replacement = registry.allocate(
        mode="local",
        output_dir=output_dir,
        rel_path="out",
        command_digest="second",
        status="queued",
    )
    assert replacement.generation is not None
    handle = runner.start(
        replacement.run_id,
        [sys.executable, "-c", "import time; time.sleep(30)"],
        output_dir=output_dir,
        generation=replacement.generation,
    )
    registry.compare_and_set(
        replacement.run_id,
        replacement.generation,
        expected_statuses={"queued"},
        status="running",
        pid=handle.process.pid,
    )
    app = create_app(
        sandbox,
        registry=registry,
        runner=runner,
        start_slurm_observer=False,
    )

    try:
        response = _callback_by_name(app, "click_cancel")(
            1,
            stale_receipt,
            0,
        )

        assert "no longer current" in response[1]
        assert runner.is_running(
            replacement.run_id,
            generation=replacement.generation,
        )
        current = registry.get(replacement.run_id)
        assert current is not None and current.status == "running"
    finally:
        runner.stop(
            replacement.run_id,
            generation=replacement.generation,
            grace_seconds=0.1,
        )


def test_cancelling_a_finished_run_names_its_status_label(
    tmp_path: Path,
) -> None:
    """The Cancel toast reads "complete · 2 failed", not the raw literal.

    PR A final review Minor 5: the toast printed ``record.status`` and so
    rendered ``complete_with_failures``; ``status_label`` is the one spelling.
    """
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    record = registry.allocate(
        mode="local",
        output_dir=output_dir,
        rel_path="out",
        command_digest="digest",
        status="running",
    )
    assert record.generation is not None
    registry.compare_and_set(
        record.run_id,
        record.generation,
        expected_statuses={"running"},
        status="complete_with_failures",
        failed_images=2,
    )
    app = create_app(
        sandbox,
        registry=registry,
        start_slurm_observer=False,
    )

    response = _callback_by_name(app, "click_cancel")(
        1,
        _run_receipt(record),
        0,
    )

    assert f"{record.run_id} is already complete · 2 failed" in response[1]
    assert "complete_with_failures" not in response[1]


def test_cancel_disabled_tracks_exact_generation_terminal_state(
    tmp_path: Path,
) -> None:
    """Terminal publication disables Cancel without clearing the receipt."""
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    record = registry.allocate(
        mode="local",
        output_dir=output_dir,
        rel_path="out",
        command_digest="digest",
        status="running",
    )
    assert record.generation is not None
    receipt = _run_receipt(record)
    app = create_app(
        sandbox,
        registry=registry,
        start_slurm_observer=False,
    )
    callback = _callback_by_name(app, "update_cancel_disabled")

    assert callback(0, receipt) is False
    registry.compare_and_set(
        record.run_id,
        record.generation,
        expected_statuses={"running"},
        status="complete",
    )
    assert callback(1, receipt) is True


def test_run_app_owns_one_startable_observer_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The app starts, stores, and registers cleanup for the exact observer."""

    class ObserverSpy:
        def __init__(self) -> None:
            self.starts = 0
            self.stops = 0

        def start(self) -> None:
            self.starts += 1

        def stop(self, *, timeout: float = 5.0) -> None:
            del timeout
            self.stops += 1

        def bind_generation(self, **_kwargs: object) -> None:
            return None

        def reconcile_durable_bindings(self) -> int:
            return 0

    observer = ObserverSpy()
    cleanup_callbacks: list[Any] = []
    monkeypatch.setattr(
        app_module.atexit,
        "register",
        lambda callback: cleanup_callbacks.append(callback),
    )
    app = create_app(
        SandboxRoot.from_path(tmp_path),
        slurm_observer=observer,  # type: ignore[arg-type]
        start_slurm_observer=True,
    )

    assert app.server.extensions["phenotypic_slurm_observer"] is observer
    assert observer.starts == 1
    assert cleanup_callbacks == [observer.stop]
    cleanup_callbacks[0]()
    assert observer.stops == 1


# ---------------------------------------------------------------------------
# A pipeline the staged engine refuses is explained, and cannot be launched
# ---------------------------------------------------------------------------

#: The container the refusal must name.
_REFUSED_CONTAINER = "TwoKFilamentousDetector"


@pytest.fixture()
def gpu_pipelines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Path]:
    """Refused, valid-GPU and corrupt pipeline files, written as a user would.

    ``pipeline.to_json()`` returns the text; ``pipeline.to_json(path)`` writes
    to a *different* file (``path`` + ``.json.pht-pipe``) and returns None.
    """
    import phenotypic
    from phenotypic import ImagePipeline
    from phenotypic.detect import TwoKFilamentousDetector
    from tests._fakes.fake_gpu_detector import FakeGpuDetector

    monkeypatch.setattr(
        phenotypic, "FakeGpuDetector", FakeGpuDetector, raising=False
    )
    root = tmp_path / "pipelines"
    root.mkdir()
    refused = root / "refused.json"
    refused.write_text(
        ImagePipeline(
            ops={
                _REFUSED_CONTAINER: TwoKFilamentousDetector(
                    branch_base=FakeGpuDetector()
                )
            }
        ).to_json(),
        encoding="utf-8",
    )
    valid = root / "valid_gpu.json"
    valid.write_text(
        ImagePipeline(ops={"FakeGpuDetector": FakeGpuDetector()}).to_json(),
        encoding="utf-8",
    )
    corrupt = root / "corrupt.json"
    corrupt.write_text('{"operations": [', encoding="utf-8")
    return {"refused": refused, "valid": valid, "corrupt": corrupt}


def _run_disabled_after_selecting(
    app: Any, pipeline: Path, mode: str
) -> tuple[dict[str, str], Any, bool, bool]:
    """Select ``pipeline``, then feed the alert state into the Run gate.

    Chains the two callbacks the way Dash does, so the Run assertion is about
    what the selection produced -- not about a value the test made up.
    """
    section, message, is_open, *_rest = _callback_by_name(
        app, "show_launch_plan"
    )(str(pipeline), mode, "auto", "full", None, None)
    run_disabled = _callback_by_name(app, "update_run_disabled")(
        0, None, mode, is_open, False
    )
    return section, message, is_open, run_disabled


@pytest.mark.parametrize("mode", ["slurm", "local"])
def test_a_refused_pipeline_is_explained_and_run_is_disabled(
    tmp_path: Path, gpu_pipelines: dict[str, Path], mode: str
) -> None:
    """The refusal is mode-independent: the CLI refuses on both paths."""
    app = create_app(SandboxRoot.from_path(tmp_path))

    section, message, is_open, run_disabled = _run_disabled_after_selecting(
        app, gpu_pipelines["refused"], mode
    )

    assert is_open is True
    assert _REFUSED_CONTAINER in str(message)
    assert "only composition primitives" in str(message)
    assert run_disabled is True
    assert section == {"display": "none"}


def test_a_valid_gpu_pipeline_shows_its_section_and_leaves_run_enabled(
    tmp_path: Path, gpu_pipelines: dict[str, Path]
) -> None:
    """Without this control, "always disable Run" passes the test above."""
    app = create_app(SandboxRoot.from_path(tmp_path))

    section, message, is_open, run_disabled = _run_disabled_after_selecting(
        app, gpu_pipelines["valid"], "slurm"
    )

    assert section == {"display": "block"}
    assert is_open is False
    assert not message
    assert run_disabled is False


def test_a_corrupt_pipeline_stays_silent_rather_than_claiming_a_refusal(
    tmp_path: Path, gpu_pipelines: dict[str, Path]
) -> None:
    """Pins the ``except`` ordering from the other side.

    The refusal is a ``ValueError``, and so is a JSON decode error. If the
    handlers were reordered, or the refusal branch widened to ``ValueError``,
    an unreadable file would start showing refusal chrome and blocking Run.
    """
    app = create_app(SandboxRoot.from_path(tmp_path))

    section, message, is_open, run_disabled = _run_disabled_after_selecting(
        app, gpu_pipelines["corrupt"], "slurm"
    )

    assert section == {"display": "none"}
    assert is_open is False
    assert not message
    assert run_disabled is False


def _slurm_action_controls(
    sandbox: SandboxRoot, tmp_path: Path, pipeline: Path
) -> tuple[Any, ...]:
    images = tmp_path / "images"
    output = tmp_path / "output"
    images.mkdir(exist_ok=True)
    output.mkdir(exist_ok=True)
    return _guard_action_controls(
        sandbox,
        (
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
            "compute",
            None,
            None,
            None,
            None,
            None,
            None,
            1,
            None,
        ),
    )


def test_run_action_refuses_the_pipeline_before_allocating_or_submitting(
    tmp_path: Path,
    gpu_pipelines: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A disabled button is browser-side; the launch seam must refuse too.

    A click that races a pipeline change reaches ``click_action`` with the
    refused path even though the button is about to disable.
    """
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    app = create_app(sandbox, registry=registry)
    monkeypatch.setattr(
        callbacks_module._SLURM_EXECUTOR,
        "submit",
        lambda *args, **kwargs: pytest.fail("submitter was invoked"),
    )
    controls = _slurm_action_controls(
        sandbox, tmp_path, gpu_pipelines["refused"]
    )

    response = _callback_by_name(app, "click_action")(0, 1, *controls, 0)

    assert _REFUSED_CONTAINER in response[1]
    assert registry.list() == []


def test_run_action_refuses_a_reference_pipeline_without_a_metadata_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A click racing the alert still reaches ``click_action``; it must refuse."""
    from phenotypic import ImagePipeline
    from phenotypic.enhance import SubtractBlank

    pipeline = tmp_path / "reference.json"
    pipeline.write_text(
        ImagePipeline(ops={"sb": SubtractBlank()}).to_json(), encoding="utf-8"
    )
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    app = create_app(sandbox, registry=registry)
    monkeypatch.setattr(
        callbacks_module._SLURM_EXECUTOR,
        "submit",
        lambda *args, **kwargs: pytest.fail("submitter was invoked"),
    )
    controls = _slurm_action_controls(sandbox, tmp_path, pipeline)

    response = _callback_by_name(app, "click_action")(0, 1, *controls, 0)

    assert "Metadata_BlankImage" in response[1]
    assert registry.list() == []


def test_run_action_lets_a_reference_pipeline_with_a_metadata_table_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Control for the test above: with a table included, the seam passes.

    Without it, a regression that leaves ``state.metadata_csv`` unset at the
    seam would make every reference pipeline unrunnable with the suite green.
    """
    from phenotypic import ImagePipeline
    from phenotypic._gui.shell._metadata_context import metadata_payload_from_path
    from phenotypic.enhance import SubtractBlank
    from phenotypic.schema import IMAGE

    pipeline = tmp_path / "reference.json"
    pipeline.write_text(
        ImagePipeline(ops={"sb": SubtractBlank()}).to_json(), encoding="utf-8"
    )
    metadata = tmp_path / "blank_map.csv"
    metadata.write_text(
        f"{IMAGE.IMAGE_NAME},BlankImage\nt01,t00\n", encoding="utf-8"
    )
    sandbox = SandboxRoot.from_path(tmp_path)
    app = create_app(sandbox, registry=RunRegistry())
    submitted: list[Any] = []

    def _spy(*args: Any, **kwargs: Any) -> Any:
        submitted.append(args[1])
        raise RuntimeError("submit spy reached")

    monkeypatch.setattr(callbacks_module._SLURM_EXECUTOR, "submit", _spy)
    controls = _slurm_action_controls(sandbox, tmp_path, pipeline)
    (tmp_path / "images" / "t01.tif").write_bytes(b"one-image")
    controls = _guard_action_controls(
        sandbox,
        (*controls[:19], metadata_payload_from_path(sandbox, metadata)),
        metadata_choice="include",
        acknowledgement=["acknowledge"],
    )

    response = _callback_by_name(app, "click_action")(0, 1, *controls, 0)

    assert "submit spy reached" in response[1]
    assert "Metadata_BlankImage" not in response[1]
    assert len(submitted) == 1
    assert Path(submitted[0].metadata_csv).resolve() == metadata.resolve()


def test_run_action_lets_a_reference_pipeline_continue_on_its_metadata_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A full-mode continuation reads ``deliverables/metadata.csv``; so must the seam.

    The control is ``test_run_action_refuses_a_reference_pipeline_without_a_metadata_table``:
    the same pipeline and form, with an output that has no snapshot.
    """
    from phenotypic import ImagePipeline
    from phenotypic.enhance import SubtractBlank
    from phenotypic.sdk_ import metadata_csv_deliverable_path

    pipeline = tmp_path / "reference.json"
    pipeline.write_text(
        ImagePipeline(ops={"sb": SubtractBlank()}).to_json(), encoding="utf-8"
    )
    sandbox = SandboxRoot.from_path(tmp_path)
    app = create_app(sandbox, registry=RunRegistry())
    submitted: list[Any] = []

    def _spy(*args: Any, **kwargs: Any) -> Any:
        submitted.append(args[1])
        raise RuntimeError("submit spy reached")

    monkeypatch.setattr(callbacks_module._SLURM_EXECUTOR, "submit", _spy)
    controls = _slurm_action_controls(sandbox, tmp_path, pipeline)
    snapshot = metadata_csv_deliverable_path(tmp_path / "output")
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text("ImageName,BlankImage\nt01,t00\n", encoding="utf-8")

    response = _callback_by_name(app, "click_action")(0, 1, *controls, 0)

    assert "submit spy reached" in response[1]
    assert "Metadata_BlankImage" not in response[1]
    # No table is passed: the CLI falls back to the snapshot itself.
    assert len(submitted) == 1 and submitted[0].metadata_csv is None


def test_run_action_lets_a_valid_gpu_pipeline_through_to_submission(
    tmp_path: Path,
    gpu_pipelines: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Control for the test above: the launch guard is not a blanket refusal."""
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    app = create_app(sandbox, registry=registry)
    submitted: list[Any] = []

    def _spy(*args: Any, **kwargs: Any) -> Any:
        submitted.append(args)
        raise RuntimeError("submit spy reached")

    monkeypatch.setattr(callbacks_module._SLURM_EXECUTOR, "submit", _spy)
    controls = _slurm_action_controls(sandbox, tmp_path, gpu_pipelines["valid"])

    response = _callback_by_name(app, "click_action")(0, 1, *controls, 0)

    assert len(submitted) == 1
    assert "submit spy reached" in response[1]
    assert _REFUSED_CONTAINER not in response[1]


def test_run_console_callbacks_share_no_output_without_allow_duplicate(
    tmp_path: Path,
) -> None:
    """Dash only rejects this in the browser, so building the app is not enough.

    ``insert_callback`` refuses an identical callback id at registration, but
    two *different* output lists that both name ``rc-btn-run.disabled`` pass
    registration and are rejected later by dash-renderer, which then drops the
    callbacks. Scan the registered outputs directly instead.
    """
    from collections import Counter

    from phenotypic._gui.run_console import _ids as ids
    from tests._dash_layout import dangling_callback_outputs

    app = create_app(SandboxRoot.from_path(tmp_path))
    targets: Counter[str] = Counter()
    for key in app.callback_map:
        for segment in key.strip(".").split("..."):
            if "@" in segment or "." not in segment:
                continue  # allow_duplicate output, or a no-output callback
            targets[segment.strip(".")] += 1

    duplicated = {target for target, count in targets.items() if count > 1}
    assert duplicated == set()
    assert targets[f"{ids.RC_BTN_RUN}.disabled"] == 1
    assert targets[f"{ids.RC_STAGED_GPU_REFUSAL}.is_open"] == 1
    assert targets[f"{ids.RC_STAGED_GPU_REFUSAL}.children"] == 1
    assert not {
        output
        for output in dangling_callback_outputs(app)
        if output[0] == ids.RC_STAGED_GPU_REFUSAL
    }


def test_terminal_no_dashboard_surfaces_detail_and_manual_refresh(
    tmp_path: Path,
) -> None:
    """Terminal output remains diagnosable and can be checked on demand."""
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    record = registry.allocate(
        mode="slurm",
        output_dir=output_dir,
        rel_path="out",
        command_digest="digest",
        status="failed",
    )
    assert record.generation is not None
    registry.compare_and_set(
        record.run_id,
        record.generation,
        status_detail="finalizer exited before dashboard publication",
    )
    app = create_app(sandbox, registry=registry)
    callback = _callback_by_name(app, "poll_dashboard")

    receipt = _run_receipt(record)
    missing = callback(1, 0, "out", receipt)

    assert missing[1] == {"display": "none"}
    assert "finalizer exited" in missing[3]
    assert missing[4] is True

    dashboard = output_dir / "deliverables" / "dashboard.html"
    dashboard.parent.mkdir(parents=True)
    dashboard.write_text("<html></html>", encoding="utf-8")
    refreshed = callback(1, 1, "out", receipt)

    assert refreshed[0].endswith("/runs/out/deliverables/dashboard.html")
    assert refreshed[1] == {"display": "block"}
    assert refreshed[4] is True


def test_terminal_slurm_generation_evicts_reader_and_retains_polling(
    tmp_path: Path,
) -> None:
    """Terminal transitions evict readers while the UI keeps its receipt."""
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    log_path = output_dir / "worker.log"
    log_path.write_text("running\n", encoding="utf-8")
    record = registry.allocate(
        mode="slurm",
        output_dir=output_dir,
        rel_path="out",
        command_digest="digest",
        status="running",
    )
    assert record.generation is not None
    registry.compare_and_set(
        record.run_id,
        record.generation,
        log_paths=(log_path,),
    )
    record = registry.get(record.run_id)
    assert record is not None
    cache = _SlurmLogTailCache()

    assert "running" in cache.read(record)
    assert cache.tracked_generations == 1

    registry.compare_and_set(
        record.run_id,
        record.generation,
        status="complete",
    )
    terminal = registry.get(record.run_id)
    assert terminal is not None
    assert "running" in cache.read(terminal)
    assert cache.tracked_generations == 0

    app = create_app(
        sandbox,
        registry=registry,
        start_slurm_observer=False,
    )
    response = _callback_by_name(app, "resolve_pending_slurm")(
        1,
        _run_receipt(record),
        0,
    )
    assert response == (no_update,) * 5


def test_slurm_log_cache_is_globally_bounded_and_prunes_other_runs(
    tmp_path: Path,
) -> None:
    """Reading one run evicts terminal and superseded generations globally."""
    registry = RunRegistry()
    records: list[RunRecord] = []
    for index in range(3):
        output_dir = tmp_path / f"out-{index}"
        output_dir.mkdir()
        log_path = output_dir / "worker.log"
        log_path.write_text(f"run-{index}\n", encoding="utf-8")
        record = RunRecord(
            run_id=f"run-{index}",
            generation=uuid4(),
            mode="slurm",
            output_dir=output_dir,
            rel_path=output_dir.name,
            status="running",
            log_paths=(log_path,),
        )
        registry.register(record, persist=False)
        records.append(record)

    cache = _SlurmLogTailCache(registry, max_generations=2)
    for record in records:
        assert record.run_id in cache.read(record)
    assert cache.tracked_generations == 2
    assert (records[0].run_id, records[0].generation) not in cache._readers  # noqa: SLF001

    records[1].status = "complete"
    registry.register(records[1], persist=False)
    replacement = RunRecord(
        run_id=records[2].run_id,
        generation=uuid4(),
        mode="slurm",
        output_dir=records[2].output_dir,
        rel_path=records[2].rel_path,
        status="running",
        log_paths=records[2].log_paths,
    )
    registry.register(replacement, persist=False)

    assert records[0].run_id in cache.read(records[0])
    assert cache.tracked_generations == 1
    assert set(cache._readers) == {  # noqa: SLF001
        (records[0].run_id, records[0].generation)
    }


def test_slurm_log_callback_reads_incrementally(
    tmp_path: Path,
) -> None:
    """Scheduler log polling appends new bytes without rereading old content."""
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    log_path = output_dir / ".phenotypic" / "logs" / "gui" / "stdout.log"
    log_path.parent.mkdir(parents=True)
    log_path.write_text("alpha\n", encoding="utf-8")
    record = registry.allocate(
        mode="slurm",
        output_dir=output_dir,
        rel_path="out",
        command_digest="digest",
        status="submitting",
    )
    assert record.generation is not None
    app = create_app(sandbox, registry=registry)
    callback = _callback_by_name(app, "update_log_tail")

    receipt = _run_receipt(record)
    first, _banner = callback(1, receipt)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write("beta\n")
    second, _banner = callback(2, receipt)

    assert "alpha" in first
    assert second.count("alpha") == 1
    assert "beta" in second


def _slurm_record_with_unknown_count(
    tmp_path: Path,
) -> tuple[SandboxRoot, RunRegistry, RunRecord]:
    """A SLURM record the observer ended ``complete_with_failures``, no N.

    What a rule-2 ``--mode measure`` resubmission or a rule-4 process run
    that exits 3 leaves (review I-3): the waiter's code carries no run-level
    count.
    """
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    record = registry.allocate(
        mode="slurm",
        output_dir=output_dir,
        rel_path="out",
        command_digest="digest",
        status="submitting",
    )
    assert record.generation is not None
    assert registry.compare_and_set(
        record.run_id,
        record.generation,
        status="complete_with_failures",
        failed_images=None,
        status_detail="SLURM run finished; some images failed",
    )
    landed = registry.get(record.run_id)
    assert landed is not None
    assert (landed.status, landed.failed_images) == (
        "complete_with_failures",
        None,
    )
    return sandbox, registry, landed


def test_the_banner_renders_an_unknown_count_without_a_number(
    tmp_path: Path,
) -> None:
    """Review I-3: the status banner never prints ``None``."""
    sandbox, registry, record = _slurm_record_with_unknown_count(tmp_path)
    app = create_app(sandbox, registry=registry)

    _text, banner = _callback_by_name(app, "update_log_tail")(
        1, _run_receipt(record)
    )

    assert "status=complete · some images failed" in banner
    assert "None" not in banner


def test_the_no_dashboard_message_renders_an_unknown_count_without_a_number(
    tmp_path: Path,
) -> None:
    """Review I-3: the third ``status_label`` surface."""
    sandbox, registry, record = _slurm_record_with_unknown_count(tmp_path)
    app = create_app(sandbox, registry=registry)

    result = _callback_by_name(app, "poll_dashboard")(
        1, None, record.rel_path, _run_receipt(record)
    )

    message = result[3]
    assert "Run status: complete · some images failed." in message
    assert "None" not in message


def test_recents_redraw_uses_registry_revision_without_rescan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lifecycle changes redraw cached registry rows without a sandbox walk."""
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    app = create_app(sandbox, registry=registry)
    publish = _callback_by_name(app, "publish_registry_revision")
    refresh = _callback_by_name(app, "refresh_recents")
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    registry.allocate(
        mode="local",
        output_dir=output_dir,
        rel_path="out",
        command_digest="digest",
        status="running",
    )
    monkeypatch.setattr(
        registry,
        "rehydrate_from_sandbox",
        lambda *_args, **_kwargs: pytest.fail("unexpected sandbox rescan"),
    )

    revision = publish(1, 0)
    rows, _presets = refresh(revision)

    assert revision == registry.revision
    assert rows


def test_action_callbacks_capture_raw_controls_not_aggregate_store(
    tmp_path: Path,
) -> None:
    """Run, Validate, and Save Preset have the full raw control contract."""
    sandbox = SandboxRoot.from_path(tmp_path)
    app = create_app(sandbox)
    expected = [
        dependency.component_id for dependency in _action_control_states()
    ]
    for action_id in (
        "rc-btn-run",
        "rc-btn-validate",
        "rc-btn-save-preset",
    ):
        callback = next(
            spec
            for spec in app.callback_map.values()
            if spec.get("callback") is not None
            if any(item["id"] == action_id for item in spec["inputs"])
        )
        state_ids = [item["id"] for item in callback["state"]]
        assert "rc-store-form-state" not in state_ids
        start = state_ids.index(expected[0])
        assert state_ids[start : start + len(expected)] == expected


def test_preset_round_trip_restores_all_controls_for_raw_run(
    tmp_path: Path,
    gpu_pipelines: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Save and Load preserve every control consumed by the Run callback."""
    from phenotypic._gui.shell._metadata_context import (
        metadata_payload_from_path,
    )
    from phenotypic.schema import IMAGE

    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    app = create_app(sandbox, registry=registry)
    pipeline = tmp_path / "pipeline.json"
    images = tmp_path / "images"
    output = tmp_path / "output"
    metadata = tmp_path / "metadata.csv"
    # A GpuDetector pipeline, so the GPU section shows and its tokens are
    # sent (a hidden section's tokens never are).
    pipeline = gpu_pipelines["valid"]
    images.mkdir()
    (images / "plate_a.tif").write_bytes(b"one-image")
    output.mkdir()
    metadata.write_text(
        f"{IMAGE.IMAGE_NAME},Treatment\nplate_a,control\n",
        encoding="utf-8",
    )
    metadata_payload = metadata_payload_from_path(sandbox, metadata)
    control_prefix = (
        str(pipeline),
        str(images),
        str(output),
        "slurm",
        ["dry_run"],
        7,
        8,
        12,
        "GridImage",
        3,
        "DEBUG",
        "compute",
        "02:30:00",
        "32G",
        8,
        2,
        "account=lab\nqos=normal",
        "slurm_partition=gpu\nslurm_account=lab",
        4,
        metadata_payload,
    )
    controls = _guard_action_controls(
        sandbox,
        control_prefix,
        metadata_choice="include",
        embed_stage="inline",
    )

    save_callback = next(
        spec["callback"].__wrapped__
        for spec in app.callback_map.values()
        if spec["inputs"] and spec["inputs"][0]["id"] == "rc-btn-save-preset"
    )
    load_callback = next(
        spec["callback"].__wrapped__
        for spec in app.callback_map.values()
        if spec["inputs"]
        and spec["inputs"][0]["id"] == "rc-dropdown-load-preset"
    )
    run_callback = _callback_by_name(app, "click_action")

    save_response = save_callback(1, "full-slurm", *controls)
    assert save_response[1] == "Saved preset full-slurm"

    preset = tmp_path / ".phenotypic-gui" / "presets" / "full-slurm.json"
    load_response = load_callback(str(preset))
    loaded_controls = tuple(load_response[:24])

    assert loaded_controls[:19] == control_prefix[:19]
    assert loaded_controls[19] == "omit"
    assert loaded_controls[20:22] == (None, None)
    assert loaded_controls[22:] == ("inline", "full")

    captured_states = []

    def _capture_submit(*args: object, **kwargs: object) -> Future[Any]:
        state = args[1]
        captured_states.append(state)
        future: Future[Any] = Future()
        future.set_result(
            SlurmSubmitResult(
                job_id="901",
                output_dir=Path(state.output_dir),
                stdout="",
                stderr="",
                returncode=0,
            )
        )
        return future

    monkeypatch.setattr(
        callbacks_module._SLURM_EXECUTOR,
        "submit",
        _capture_submit,
    )
    reauthorized = _guard_action_controls(
        sandbox,
        (*loaded_controls[:19], metadata_payload),
        metadata_choice="include",
        embed_stage=loaded_controls[22],
        cli_mode=loaded_controls[23],
    )
    run_response = run_callback(0, 1, *reauthorized, 0)

    assert "SLURM submitting" in run_response[1]
    assert len(captured_states) == 1
    raw_run_state = captured_states[0]
    assert raw_run_state.advanced_args == {
        "sample": 7,
        "nrows": 8,
        "ncols": 12,
        "image_type": "GridImage",
        "workers": 3,
        "log_level": "DEBUG",
    }
    assert raw_run_state.slurm_args == {
        "partition": "compute",
        "time": "02:30:00",
        "mem": "32G",
        "cpus_per_task": 8,
        "gpus": 2,
        "extra": {"account": "lab", "qos": "normal"},
    }
    assert raw_run_state.gpu_slurm_args == (
        "slurm_partition=gpu",
        "slurm_account=lab",
    )
    assert raw_run_state.gpu_shards == 4
    assert raw_run_state.metadata_csv == str(metadata)
    assert raw_run_state.embed_stage == "inline"


def test_load_legacy_preset_uses_visible_control_defaults(
    tmp_path: Path,
) -> None:
    """A preset missing newer fields clears them to layout-safe defaults."""
    sandbox = SandboxRoot.from_path(tmp_path)
    app = create_app(sandbox)
    preset = tmp_path / "legacy.json"
    preset.write_text("{}", encoding="utf-8")
    load_callback = next(
        spec["callback"].__wrapped__
        for spec in app.callback_map.values()
        if spec["inputs"]
        and spec["inputs"][0]["id"] == "rc-dropdown-load-preset"
    )

    response = load_callback(str(preset))

    assert response[:5] == (None, None, None, "local", [])
    assert response[5:18] == (None,) * 13
    assert response[18] == 1
    assert response[19] == "omit"
    assert response[20:22] == (None, None)
    assert response[22:24] == ("auto", "full")
    assert response[25] == "Loaded preset legacy"


def test_raw_mode_at_action_time_is_authoritative(tmp_path: Path) -> None:
    """Derived-store lag cannot change the execution mode selected at click."""
    sandbox = SandboxRoot.from_path(tmp_path)
    pipeline = tmp_path / "pipeline.json"
    images = tmp_path / "images"
    output = tmp_path / "output"
    pipeline.write_text('{"operations": []}', encoding="utf-8")
    images.mkdir()
    output.mkdir()
    base = (
        str(pipeline),
        str(images),
        str(output),
        "local",
        [],
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        1,
        None,
    )

    local = _state_from_action_controls(
        _guard_action_controls(sandbox, base),
        sandbox=sandbox,
    )
    slurm_values = list(base)
    slurm_values[3] = "slurm"
    slurm_values[11] = "compute"
    slurm = _state_from_action_controls(
        _guard_action_controls(sandbox, tuple(slurm_values)),
        sandbox=sandbox,
    )

    assert local.mode == "local"
    assert slurm.mode == "slurm"
    assert slurm.slurm_args["partition"] == "compute"


def test_run_action_shows_stale_output_confirmation_error(
    tmp_path: Path,
) -> None:
    """A changed typed output is rejected visibly before durable allocation."""
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    app = create_app(sandbox, registry=registry)
    pipeline = tmp_path / "pipeline.json"
    images = tmp_path / "images"
    pipeline.write_text('{"operations": []}', encoding="utf-8")
    images.mkdir()
    (images / "plate_a.tif").write_bytes(b"one-image")
    controls = _guard_action_controls(
        sandbox,
        (
            str(pipeline),
            str(images),
            str(tmp_path / "confirmed-output"),
            "local",
            [],
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            1,
            None,
        ),
    )
    stale_controls = list(controls)
    stale_controls[2] = str(tmp_path / "changed-after-confirm")
    callback = _callback_by_name(app, "click_action")

    response = callback(0, 1, *stale_controls, 0)

    assert "stale" in response[1]
    assert registry.list() == []


def test_validate_action_shows_changed_source_fingerprint_error(
    tmp_path: Path,
) -> None:
    """A changed source snapshot is rejected visibly before validation spawn."""
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    app = create_app(sandbox, registry=registry)
    pipeline = tmp_path / "pipeline.json"
    images = tmp_path / "images"
    pipeline.write_text('{"operations": []}', encoding="utf-8")
    images.mkdir()
    image = images / "plate_a.tif"
    image.write_bytes(b"one-image")
    controls = _guard_action_controls(
        sandbox,
        (
            str(pipeline),
            str(images),
            str(tmp_path / "validation-output"),
            "local",
            [],
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            1,
            None,
        ),
    )
    image.write_bytes(b"changed-source")
    callback = _callback_by_name(app, "click_action")

    response = callback(1, 0, *controls, 0)

    assert "changed after preflight" in response[1]
    assert registry.list() == []


def test_empty_slurm_profile_never_invokes_submitter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SLURM validation fails before executor submission or durable claim."""
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    app = create_app(sandbox, registry=registry)
    pipeline = tmp_path / "pipeline.json"
    images = tmp_path / "images"
    output = tmp_path / "output"
    pipeline.write_text('{"operations": []}', encoding="utf-8")
    images.mkdir()
    output.mkdir()
    controls = _guard_action_controls(
        sandbox,
        (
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
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            1,
            None,
        ),
    )
    monkeypatch.setattr(
        callbacks_module._SLURM_EXECUTOR,
        "submit",
        lambda *args, **kwargs: pytest.fail("submitter was invoked"),
    )
    callback = _callback_by_name(app, "click_action")

    response = callback(0, 1, *controls, 0)

    assert "nonempty CPU SLURM profile" in response[1]
    assert registry.list() == []


def test_immediate_local_exit_terminalizes_allocated_generation(
    tmp_path: Path,
) -> None:
    """A process that exits before the Dash response still becomes terminal."""
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    runner = LocalRunner()
    app = create_app(sandbox, registry=registry, runner=runner)
    pipeline = tmp_path / "invalid-pipeline.json"
    images = tmp_path / "images"
    output = tmp_path / "output"
    pipeline.write_text('{"operations": "invalid"}', encoding="utf-8")
    images.mkdir()
    output.mkdir()
    controls = _guard_action_controls(
        sandbox,
        (
            str(pipeline),
            str(images),
            str(output),
            "local",
            [],
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            1,
            None,
        ),
    )
    callback = _callback_by_name(app, "click_action")

    response = callback(0, 1, *controls, 0)
    run_id = response[4]
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        record = registry.get(run_id)
        if record is not None and record.status in {"complete", "failed"}:
            break
        time.sleep(0.02)
    else:
        pytest.fail("local exit observer did not terminalize the run")

    assert record is not None
    assert record.generation is not None
    assert record.status == "failed"
    assert record.returncode not in {None, 0}


def test_local_record_is_durable_before_spawn_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Popen-boundary failures retain a failed generation owner."""
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    runner = LocalRunner()
    app = create_app(sandbox, registry=registry, runner=runner)
    pipeline = tmp_path / "pipeline.json"
    images = tmp_path / "images"
    output = tmp_path / "output"
    pipeline.write_text('{"operations": []}', encoding="utf-8")
    images.mkdir()
    output.mkdir()
    controls = _guard_action_controls(
        sandbox,
        (
            str(pipeline),
            str(images),
            str(output),
            "local",
            [],
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            1,
            None,
        ),
    )

    def fail_after_claim(*args, **kwargs):
        claimed = registry.get("output")
        assert claimed is not None
        assert claimed.status == "queued"
        assert claimed.generation is not None
        raise OSError("Popen failed")

    monkeypatch.setattr(runner, "start", fail_after_claim)
    callback = _callback_by_name(app, "click_action")

    callback(0, 1, *controls, 0)

    failed = registry.get("output")
    assert failed is not None
    assert failed.status == "failed"
    assert failed.status_detail == "OSError: Popen failed"


# ---------------------------------------------------------------------------
# Shared descriptor consumption
# ---------------------------------------------------------------------------


def test_run_console_has_no_passive_shared_authority_writer(
    tmp_path: Path,
) -> None:
    """Run may consume shell descriptors but never publish either authority."""
    from phenotypic._gui.shell._ids import (
        SHELL_METADATA_CSV_STORE,
        SHELL_SOURCE_IMAGE_ROOT_STORE,
    )

    sandbox = SandboxRoot.from_path(tmp_path)
    app = create_app(sandbox)
    outputs = [str(spec["output"]) for spec in app.callback_map.values()]

    assert not any(
        SHELL_SOURCE_IMAGE_ROOT_STORE in output for output in outputs
    )
    assert not any(SHELL_METADATA_CSV_STORE in output for output in outputs)


def test_shared_source_initializes_empty_run_input(tmp_path: Path) -> None:
    from phenotypic._gui.run_console._callbacks import (
        _input_dir_from_shared_source,
    )
    from phenotypic._gui.shell._source_context import source_payload_from_path

    plates = tmp_path / "plates"
    plates.mkdir()
    sandbox = SandboxRoot.from_path(tmp_path)
    payload = source_payload_from_path(sandbox, plates, source="manual")

    assert _input_dir_from_shared_source(sandbox, payload, None) == str(
        plates.resolve()
    )


def test_shared_source_does_not_overwrite_non_empty_run_input(
    tmp_path: Path,
) -> None:
    from phenotypic._gui.run_console._callbacks import (
        _input_dir_from_shared_source,
    )
    from phenotypic._gui.shell._source_context import source_payload_from_path

    plates = tmp_path / "plates"
    existing = tmp_path / "existing"
    plates.mkdir()
    existing.mkdir()
    sandbox = SandboxRoot.from_path(tmp_path)
    payload = source_payload_from_path(sandbox, plates, source="manual")

    assert (
        _input_dir_from_shared_source(sandbox, payload, str(existing)) is None
    )


def test_form_state_omits_ambient_metadata_until_explicit_include(
    tmp_path: Path,
) -> None:
    from phenotypic._gui.run_console._callbacks import _form_inputs_to_state
    from phenotypic._gui.shell._metadata_context import (
        metadata_payload_from_path,
    )
    from phenotypic.schema import IMAGE

    csv_path = tmp_path / "layout.csv"
    csv_path.write_text(f"{IMAGE.IMAGE_NAME},Treatment\nplate_a,control\n")
    sandbox = SandboxRoot.from_path(tmp_path)
    payload = metadata_payload_from_path(sandbox, csv_path)

    omitted = _form_inputs_to_state(
        "/p.json",
        "/in",
        "/out",
        "local",
        [],
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        metadata_payload=payload,
        sandbox=sandbox,
    )
    included = _form_inputs_to_state(
        "/p.json",
        "/in",
        "/out",
        "local",
        [],
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        metadata_payload=payload,
        metadata_choice="include",
        sandbox=sandbox,
    )

    assert omitted["metadata_csv"] is None
    assert included["metadata_csv"] == str(csv_path.resolve())


# ---------------------------------------------------------------------------
# Validate checks the SLURM profile Run submits (spec 2026-09-24-cli-preflight §11)
# ---------------------------------------------------------------------------


def _cluster_tokens(argv: list[str]) -> list[tuple[str, str]]:
    flags = {"--slurm", "--gpu-slurm", "--gpu-shards"}
    return [(token, argv[i + 1]) for i, token in enumerate(argv) if token in flags]


def test_slurm_validate_forwards_the_run_cluster_options(
    tmp_path: Path,
    gpu_pipelines: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate dry-runs the same --slurm/--gpu-slurm/--gpu-shards as Run.

    A GpuDetector pipeline, so the GPU section shows and its options are
    sent at all (a hidden section's never are).
    """
    from phenotypic._gui.run_console._slurm import _build_subprocess_argv

    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    runner = LocalRunner()
    app = create_app(sandbox, registry=registry, runner=runner)
    pipeline = gpu_pipelines["valid"]
    images = tmp_path / "images"
    output = tmp_path / "output"
    images.mkdir()
    output.mkdir()
    values: list[Any] = ["" for _ in range(20)]
    values[:5] = [str(pipeline), str(images), str(output), "slurm", []]
    values[5:11] = [None] * 6
    values[11:17] = ["gpu-short", "01:00:00", "8G", 2, None, None]
    values[17] = "partition=gpu\ngres=gpu:a100:1"
    values[18] = 2
    values[19] = None
    controls = _guard_action_controls(sandbox, tuple(values))
    started: list[list[str]] = []

    def record_start(run_id, argv, **kwargs):
        started.append(list(argv))
        raise OSError("stop after recording argv")

    monkeypatch.setattr(runner, "start", record_start)
    callback = _callback_by_name(app, "click_action")

    callback(1, 0, *controls, 0)

    (argv,) = started
    run_state = _state_from_action_controls(controls, sandbox=sandbox)
    run_argv = _build_subprocess_argv(run_state)
    assert "--dry-run" in argv and "--dry-run" not in run_argv
    assert _cluster_tokens(argv) == _cluster_tokens(run_argv)
    assert ("--slurm", "partition=gpu-short") in _cluster_tokens(argv)
    assert ("--gpu-shards", "2") in _cluster_tokens(argv)
    assert ("--gpu-slurm", "partition=gpu") in _cluster_tokens(argv)


def test_local_validate_carries_no_cluster_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    runner = LocalRunner()
    app = create_app(sandbox, registry=registry, runner=runner)
    pipeline = tmp_path / "pipeline.json"
    images = tmp_path / "images"
    output = tmp_path / "output"
    pipeline.write_text('{"operations": []}', encoding="utf-8")
    images.mkdir()
    output.mkdir()
    values: list[Any] = [None] * 20
    values[:5] = [str(pipeline), str(images), str(output), "local", []]
    values[11] = "ignored-partition"
    values[18] = 1
    controls = _guard_action_controls(sandbox, tuple(values))
    started: list[list[str]] = []

    def record_start(run_id, argv, **kwargs):
        started.append(list(argv))
        raise OSError("stop after recording argv")

    monkeypatch.setattr(runner, "start", record_start)

    _callback_by_name(app, "click_action")(1, 0, *controls, 0)

    (argv,) = started
    assert "--dry-run" in argv
    assert _cluster_tokens(argv) == []


def test_slurm_validate_with_an_empty_slurm_form_is_refused_like_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review E12 asked for this refusal; it already holds, from the form-state
    validation (``_state.py``), before any argv is built. Pinned here so
    Validate can never dry-run a local run for an empty SLURM form."""
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    runner = LocalRunner()
    app = create_app(sandbox, registry=registry, runner=runner)
    pipeline = tmp_path / "pipeline.json"
    images = tmp_path / "images"
    output = tmp_path / "output"
    pipeline.write_text('{"operations": []}', encoding="utf-8")
    images.mkdir()
    output.mkdir()
    values: list[Any] = [None] * 20
    values[:5] = [str(pipeline), str(images), str(output), "slurm", []]
    values[18] = 1
    controls = _guard_action_controls(sandbox, tuple(values))
    started: list[list[str]] = []
    monkeypatch.setattr(runner, "start", lambda run_id, argv, **kwargs: started.append(argv))

    response = _callback_by_name(app, "click_action")(1, 0, *controls, 0)

    assert started == []
    assert "SLURM mode requires a nonempty CPU SLURM profile" in response[1]
    assert registry.list() == []


# ---------------------------------------------------------------------------
# #283 PR B, PB3 T4: the launch plan, measure mode and the exit detail, wired
# ---------------------------------------------------------------------------


def _save_pipeline(root: Path, name: str, pipeline: Any) -> Path:
    path = root / f"{name}.pht-pipe.json"
    path.write_text(pipeline.to_json(), encoding="utf-8")
    return path


@pytest.fixture()
def plan_pipelines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Path]:
    """A DINO pipeline, a plain one, and a GpuDetector-only one, as a user saves them."""
    import phenotypic
    from phenotypic import ImagePipeline
    from phenotypic.detect import OtsuDetector
    from phenotypic.measure import MeasureDinoEmbedding, MeasureSize
    from tests._fakes.fake_gpu_detector import FakeGpuDetector

    monkeypatch.setattr(
        phenotypic, "FakeGpuDetector", FakeGpuDetector, raising=False
    )
    root = tmp_path / "plan-pipelines"
    root.mkdir()
    return {
        "dino": _save_pipeline(root, "dino", ImagePipeline(
            ops={"det": OtsuDetector()},
            meas={"size": MeasureSize(), "dino": MeasureDinoEmbedding()},
        )),
        "plain": _save_pipeline(root, "plain", ImagePipeline(
            ops={"det": OtsuDetector()}, meas={"size": MeasureSize()},
        )),
        "detector": _save_pipeline(root, "detector", ImagePipeline(
            ops=[FakeGpuDetector(threshold=0.3)], meas={"size": MeasureSize()},
        )),
    }


@pytest.fixture()
def finished_output(tmp_path: Path) -> Path:
    """A forward run whose deep verdict is ``complete``, built by the real publishers."""
    from tests._output_layout import build_complete_run

    return build_complete_run(tmp_path / "finished")


def _plan_controls(
    sandbox: SandboxRoot,
    pipeline: Path,
    images: Path,
    output: Path,
    *,
    exec_mode: str = "slurm",
    cli_mode: str = "measure",
    gpu_slurm: str | None = None,
    gpu_shards: int = 1,
    flags: list[str] | None = None,
    sample: object = None,
) -> tuple[Any, ...]:
    images.mkdir(exist_ok=True)
    values: list[Any] = [None] * 20
    values[:5] = [str(pipeline), str(images), str(output), exec_mode, flags or []]
    values[5] = sample
    if exec_mode == "slurm":
        values[11] = "compute"
    values[17] = gpu_slurm
    values[18] = gpu_shards
    return _guard_action_controls(sandbox, tuple(values), cli_mode=cli_mode)


def _spy_submitter(
    monkeypatch: pytest.MonkeyPatch,
) -> list[RunConsoleState]:
    """Capture the state the seam hands the submitter, then stop."""
    submitted: list[RunConsoleState] = []

    def _spy(*args: Any, **kwargs: Any) -> Any:
        submitted.append(args[1])
        raise RuntimeError("submit spy reached")

    monkeypatch.setattr(callbacks_module._SLURM_EXECUTOR, "submit", _spy)
    return submitted


def test_one_callback_writes_the_whole_plan(
    tmp_path: Path,
    plan_pipelines: dict[str, Path],
    finished_output: Path,
) -> None:
    """Section, alert, hint, embed control and Validate, from one launch plan."""
    app = create_app(SandboxRoot.from_path(tmp_path))
    show = _callback_by_name(app, "show_launch_plan")

    out = show(str(plan_pipelines["dino"]), "slurm", "auto", "measure",
               str(finished_output), "")
    assert out[0] == {"display": "block"}          # Stage 4 would run on a GPU
    assert out[1:3] == ("", False)
    assert out[3].startswith("Auto → ")
    assert [option["disabled"] for option in out[4]] == [False, False, False]
    assert out[5] is True
    assert out[6] == callbacks_module.MEASURE_HAS_NO_DRY_RUN

    # A GpuDetector alone in SLURM measure: no Stage 2, no embedder.
    out = show(str(plan_pipelines["detector"]), "slurm", "auto", "measure",
               str(finished_output), "")
    assert out[0] == {"display": "none"}
    assert out[3] == callbacks_module.NO_EMBEDDER_HELP
    assert [option["disabled"] for option in out[4]] == [True, True, True]

    # Full mode: Validate is back, with no tooltip; the detector shows Stage 2.
    out = show(str(plan_pipelines["detector"]), "slurm", "auto", "full", None, "")
    assert out[0] == {"display": "block"}
    assert (out[5], out[6]) == (False, None)

    # No pipeline: no "has no embedder" claim.
    assert show(None, "local", "auto", "full", None, "")[3] == ""


@pytest.mark.parametrize("output", ["missing", "empty"])
def test_a_measure_output_without_a_run_disables_run_with_the_message(
    tmp_path: Path, plan_pipelines: dict[str, Path], output: str
) -> None:
    from phenotypic._gui.run_console._launch_plan import MEASURE_NEEDS_A_RUN

    app = create_app(SandboxRoot.from_path(tmp_path))
    target = tmp_path / "out"
    if output == "empty":
        target.mkdir()

    _section, message, is_open, *_rest = _callback_by_name(
        app, "show_launch_plan"
    )(str(plan_pipelines["plain"]), "local", "auto", "measure", str(target), "")
    run_disabled = _callback_by_name(app, "update_run_disabled")(
        0, None, "local", is_open, False
    )

    assert (message, is_open) == (MEASURE_NEEDS_A_RUN, True)
    assert run_disabled is True


def test_the_launch_plan_callback_reads_only_its_named_inputs(
    tmp_path: Path,
) -> None:
    from phenotypic._gui.run_console import _ids as ids

    app = create_app(SandboxRoot.from_path(tmp_path))
    spec = next(
        spec
        for spec in app.callback_map.values()
        if (callback := spec.get("callback")) is not None
        and callback.__wrapped__.__name__ == "show_launch_plan"
    )

    assert spec["inputs"] == [
        {"id": ids.RC_STORE_PIPELINE_PATH, "property": "data"},
        {"id": ids.RC_RADIO_MODE, "property": "value"},
        {"id": ids.RC_RADIO_EMBED_STAGE, "property": "value"},
        {"id": ids.RC_RADIO_CLI_MODE, "property": "value"},
        {"id": ids.RC_STORE_OUTPUT_DIR, "property": "data"},
        {"id": ids.RC_INPUT_GPU_SLURM, "property": "value"},
    ]
    assert spec.get("state", []) == []


def test_the_seam_refuses_a_racing_click_before_allocating(
    tmp_path: Path,
    plan_pipelines: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A measure click over an output that holds no run, racing the alert."""
    from phenotypic._gui.run_console._launch_plan import MEASURE_NEEDS_A_RUN

    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    app = create_app(sandbox, registry=registry)
    submitted = _spy_submitter(monkeypatch)
    empty = tmp_path / "empty"
    empty.mkdir()
    controls = _plan_controls(
        sandbox, plan_pipelines["plain"], tmp_path / "images", empty
    )

    response = _callback_by_name(app, "click_action")(0, 1, *controls, 0)

    assert MEASURE_NEEDS_A_RUN in response[1]
    assert registry.list() == [] and submitted == []


def test_the_seam_refuses_a_stale_validate_in_measure_mode(
    tmp_path: Path,
    plan_pipelines: dict[str, Path],
    finished_output: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    runner = LocalRunner()
    app = create_app(sandbox, registry=registry, runner=runner)
    monkeypatch.setattr(
        runner, "start", lambda *a, **k: pytest.fail("Validate was started")
    )
    controls = _plan_controls(
        sandbox, plan_pipelines["plain"], tmp_path / "images", finished_output,
        exec_mode="local",
    )
    # The layout's Recent Runs scan registers the finished output as found.
    before = [(r.run_id, r.generation, r.mode) for r in registry.list()]

    response = _callback_by_name(app, "click_action")(1, 0, *controls, 0)

    assert callbacks_module.MEASURE_HAS_NO_DRY_RUN in response[1]
    assert [(r.run_id, r.generation, r.mode) for r in registry.list()] == before


def test_hidden_gpu_tokens_are_never_sent_nor_digested(
    tmp_path: Path,
    plan_pipelines: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """I10 at the seam: the hidden section's tokens leave neither argv nor digest."""
    from phenotypic._gui.run_console._slurm import _build_subprocess_argv

    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    app = create_app(sandbox, registry=registry)
    submitted = _spy_submitter(monkeypatch)
    output = tmp_path / "output"
    output.mkdir()
    controls = _plan_controls(
        sandbox, plan_pipelines["plain"], tmp_path / "images", output,
        cli_mode="full", gpu_slurm="partition=gpu\ngres=gpu:1", gpu_shards=3,
    )

    response = _callback_by_name(app, "click_action")(0, 1, *controls, 0)

    assert "submit spy reached" in response[1]
    (sent,) = submitted
    assert (sent.gpu_slurm_args, sent.gpu_shards) == ((), 1)
    argv = _build_subprocess_argv(sent)
    assert "--gpu-slurm" not in argv and "--gpu-shards" not in argv
    (record,) = registry.list()
    without_tokens = _state_from_action_controls(
        _plan_controls(
            sandbox, plan_pipelines["plain"], tmp_path / "images", output,
            cli_mode="full",
        ),
        sandbox=sandbox,
    )
    assert record.command_digest == callbacks_module._command_digest(
        without_tokens
    )


def test_the_input_slot_is_hidden_in_measure_and_its_value_kept(
    tmp_path: Path, plan_pipelines: dict[str, Path], finished_output: Path
) -> None:
    from dataclasses import replace

    from phenotypic._gui.run_console._state import to_argv

    sandbox = SandboxRoot.from_path(tmp_path)
    app = create_app(sandbox)
    rules = _callback_by_name(app, "apply_measure_slot_rules")

    style, options, sample_disabled, help_style = rules("measure")
    assert style == {"display": "none"}
    assert {o["value"]: o["disabled"] for o in options} == {
        "dry_run": True,
        "retry_failures": True,
    }
    assert sample_disabled is True
    assert help_style == {"display": "block"}

    style, options, sample_disabled, help_style = rules("full")
    assert style == {} and not any(o["disabled"] for o in options)
    assert sample_disabled is False and help_style == {"display": "none"}

    images = tmp_path / "images"
    state = _state_from_action_controls(
        _plan_controls(sandbox, plan_pipelines["plain"], images, finished_output,
                       exec_mode="local"),
        sandbox=sandbox,
    )
    assert state.cli_mode == "measure" and state.input_dir == str(images)
    assert "--input" not in to_argv(state)
    assert "--input" in to_argv(replace(state, cli_mode="full"))


def test_a_measure_launch_ignores_the_hidden_input_folder(
    tmp_path: Path,
    plan_pipelines: dict[str, Path],
    finished_output: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The displayed preflight and the seam's re-check both skip the hidden input."""
    sandbox = SandboxRoot.from_path(tmp_path)
    app = create_app(sandbox, registry=RunRegistry())
    images = tmp_path / "images"
    images.mkdir()
    (images / "plate_a.tif").write_bytes(b"one image")
    refresh = _callback_by_name(app, "refresh_metadata_preflight")
    assert refresh(str(images), None, "measure")[1]["source_state"] == "unset"
    assert refresh(str(images), None, "full")[1]["source_state"] == "resolved"

    controls = {
        mode: _plan_controls(sandbox, plan_pipelines["plain"], images,
                             finished_output, cli_mode=mode)
        for mode in ("measure", "full")
    }
    (images / "late.tif").write_bytes(b"an image added after the preflight")
    _spy_submitter(monkeypatch)
    click = _callback_by_name(app, "click_action")

    assert "submit spy reached" in click(0, 1, *controls["measure"], 0)[1]
    # Control: full mode does read the input, so the same change refuses.
    assert "Source or metadata changed" in click(0, 1, *controls["full"], 0)[1]


@pytest.mark.parametrize("cli_mode", ["measure", "full"])
def test_a_measure_digest_leaves_out_the_hidden_input_folder(
    tmp_path: Path,
    plan_pipelines: dict[str, Path],
    finished_output: Path,
    monkeypatch: pytest.MonkeyPatch,
    cli_mode: str,
) -> None:
    """Final review M5: the command digest describes what was sent.

    Measure never sends the input folder, so it is neither sent nor digested,
    as the hidden GPU tokens are not (I10). Full mode sends it, and its
    digest is the one ``test_defaults_leave_the_json_and_the_digest_unchanged``
    pins: the seam hands the full state through untouched.
    """
    from dataclasses import replace

    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    app = create_app(sandbox, registry=registry)
    submitted = _spy_submitter(monkeypatch)
    controls = _plan_controls(
        sandbox, plan_pipelines["plain"], tmp_path / "images", finished_output,
        cli_mode=cli_mode,
    )
    form_state = _state_from_action_controls(controls, sandbox=sandbox)
    assert form_state.input_dir is not None  # the slot holds a folder

    response = _callback_by_name(app, "click_action")(0, 1, *controls, 0)

    assert "submit spy reached" in response[1]
    (sent,) = submitted
    (record,) = registry.list()
    with_input = callbacks_module._command_digest(form_state)
    without_input = callbacks_module._command_digest(
        replace(form_state, input_dir=None)
    )
    assert with_input != without_input
    if cli_mode == "measure":
        assert sent.input_dir is None
        assert record.command_digest == without_input
    else:
        assert sent == form_state
        assert record.command_digest == with_input


@pytest.mark.parametrize("exec_mode", ["slurm", "local"])
def test_a_measure_launch_records_cli_mode(
    tmp_path: Path,
    plan_pipelines: dict[str, Path],
    finished_output: Path,
    monkeypatch: pytest.MonkeyPatch,
    exec_mode: str,
) -> None:
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    runner = LocalRunner()
    app = create_app(sandbox, registry=registry, runner=runner)
    _spy_submitter(monkeypatch)

    def _stop_after_allocate(*args: Any, **kwargs: Any) -> Any:
        raise OSError("start spy reached")

    monkeypatch.setattr(runner, "start", _stop_after_allocate)
    controls = _plan_controls(
        sandbox, plan_pipelines["plain"], tmp_path / "images", finished_output,
        exec_mode=exec_mode,
    )

    response = _callback_by_name(app, "click_action")(0, 1, *controls, 0)

    assert "spy reached" in response[1]
    record = registry.get(response[4])
    assert record is not None and record.mode == exec_mode
    assert record.cli_mode == "measure"


def test_the_seam_refuses_two_snapshots_with_the_measure_text(
    tmp_path: Path,
    plan_pipelines: dict[str, Path],
    finished_output: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The seam passes ``cli_mode`` to the reference requirement."""
    from phenotypic.sdk_ import metadata_snapshot_path

    for suffix in (".csv", ".tsv"):
        metadata_snapshot_path(finished_output, suffix).write_text(
            "ImageName\n", encoding="utf-8"
        )
    sandbox = SandboxRoot.from_path(tmp_path)
    app = create_app(sandbox, registry=RunRegistry())
    submitted = _spy_submitter(monkeypatch)
    controls = _plan_controls(
        sandbox, plan_pipelines["plain"], tmp_path / "images", finished_output
    )

    response = _callback_by_name(app, "click_action")(0, 1, *controls, 0)

    assert callbacks_module.BOTH_METADATA_SNAPSHOTS_MEASURE_MESSAGE in response[1]
    assert submitted == []


@pytest.mark.parametrize("action", ["run", "validate"])
def test_a_failed_local_run_records_the_clis_last_line(
    tmp_path: Path,
    plan_pipelines: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    """Altitude A5: the CLI's last line, not "local process exited with status 1"."""
    script = (
        "import sys; print('starting'); "
        "print('Error: no CUDA device is visible', file=sys.stderr); "
        "print('   '); sys.exit(1)"
    )
    argv = [sys.executable, "-u", "-c", script]
    monkeypatch.setattr(callbacks_module, "_local_argv_for", lambda state: argv)
    monkeypatch.setattr(callbacks_module, "_validate_argv_for", lambda state: argv)
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    app = create_app(sandbox, registry=registry, runner=LocalRunner())
    output = tmp_path / "output"
    output.mkdir()
    controls = _plan_controls(
        sandbox, plan_pipelines["plain"], tmp_path / "images", output,
        exec_mode="local", cli_mode="full",
    )
    clicks = (0, 1) if action == "run" else (1, 0)

    run_id = _callback_by_name(app, "click_action")(*clicks, *controls, 0)[4]
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        record = registry.get(run_id)
        if record is not None and record.status == "failed":
            break
        time.sleep(0.02)
    else:
        pytest.fail("the local exit observer did not record the failure")

    assert record.returncode == 1
    assert record.status_detail == "Error: no CUDA device is visible"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals only")
@pytest.mark.parametrize("cli_mode", ["full", "measure"])
def test_a_signal_killed_local_run_never_records_its_progress_line(
    tmp_path: Path,
    plan_pipelines: dict[str, Path],
    finished_output: Path,
    monkeypatch: pytest.MonkeyPatch,
    cli_mode: str,
) -> None:
    """Final review Important 1, the review's probe 1 driven through the seam.

    A real ``LocalRunner`` child prints one progress line and then kills
    itself with ``SIGKILL``, as the kernel's OOM killer would. The line is
    not a reason; the detail names the signal.
    """
    script = (
        "import os, signal, time; "
        "print('Processing plate_03.jpg  [3/10]', flush=True); "
        "time.sleep(0.5); os.kill(os.getpid(), signal.SIGKILL)"
    )
    argv = [sys.executable, "-u", "-c", script]
    monkeypatch.setattr(callbacks_module, "_local_argv_for", lambda state: argv)
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    runner = LocalRunner()
    app = create_app(sandbox, registry=registry, runner=runner)
    controls = _plan_controls(
        sandbox, plan_pipelines["plain"], tmp_path / "images", finished_output,
        exec_mode="local", cli_mode=cli_mode,
    )

    response = _callback_by_name(app, "click_action")(0, 1, *controls, 0)
    run_id = response[4]
    assert run_id, response[1]
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        record = registry.get(run_id)
        if record is not None and record.status == "failed":
            break
        time.sleep(0.05)
    else:
        pytest.fail("the local exit observer did not record the failure")

    assert record.cli_mode == cli_mode
    assert record.returncode == -9
    # The progress line did reach the log tail; it is just not the reason.
    assert "Processing plate_03.jpg  [3/10]" in [
        line.strip()
        for line in runner.snapshot_log(run_id, generation=record.generation, tail=50)
    ]
    assert record.status_detail == (
        "local process was killed by signal 9 (SIGKILL; often out of memory)"
    )


@pytest.mark.parametrize("mode", ["slurm", "local"])
def test_the_banner_shows_measure_beside_the_execution_mode(
    tmp_path: Path, mode: str
) -> None:
    from tests._output_layout import build_complete_run

    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    output = build_complete_run(tmp_path / "out")
    record = registry.allocate(
        mode=mode,  # type: ignore[arg-type]
        output_dir=output,
        rel_path="out",
        command_digest="digest",
        status="submitting" if mode == "slurm" else "queued",
        cli_mode="measure",
    )
    app = create_app(sandbox, registry=registry)

    _text, banner = _callback_by_name(app, "update_log_tail")(
        1, _run_receipt(record)
    )

    assert banner.startswith(f"{mode} · measure | out | ")


def test_the_form_sync_parses_gpu_lines_as_the_seam_does(tmp_path: Path) -> None:
    app = create_app(SandboxRoot.from_path(tmp_path))
    sync = _callback_by_name(app, "sync_form_state")
    prefix = [None, None, None, "slurm", [], *([None] * 12)]

    payload = sync(*prefix, " partition = gpu \n\n qos=x ", 2, None, "omit",
                   "gpu", "measure")
    assert payload["gpu_slurm_args"] == ["partition=gpu", "qos=x"]
    assert (payload["embed_stage"], payload["cli_mode"]) == ("gpu", "measure")

    # A malformed line: the stripped lines stay; the seam reports the error.
    payload = sync(*prefix, "partition=gpu\n bad ", 2, None, "omit", "auto", "full")
    assert payload["gpu_slurm_args"] == ["partition=gpu", "bad"]


# ---------------------------------------------------------------------------
# PB1-PB3 deep review fixes (review-prb-pb1-pb3.md): I1, I2, M1, M3
# ---------------------------------------------------------------------------


_FULL_ONLY_CONTROLS = {
    "dry_run": {"flags": ["dry_run"]},
    "retry_failures": {"flags": ["retry_failures"]},
    "sample": {"sample": 2},
}


def _full_only_refusal(control: str) -> str:
    from phenotypic._gui.run_console import _state as state_module

    return {
        "dry_run": state_module.MEASURE_REFUSES_DRY_RUN,
        "retry_failures": state_module.MEASURE_REFUSES_RETRY_FAILURES,
        "sample": state_module.MEASURE_REFUSES_SAMPLE,
    }[control]


@pytest.mark.parametrize("exec_mode", ["slurm", "local"])
@pytest.mark.parametrize("control", sorted(_FULL_ONLY_CONTROLS))
def test_the_seam_refuses_a_full_only_control_left_set_in_measure_mode(
    tmp_path: Path,
    plan_pipelines: dict[str, Path],
    finished_output: Path,
    monkeypatch: pytest.MonkeyPatch,
    control: str,
    exec_mode: str,
) -> None:
    """Review I1: a box ticked in Full is refused in Measure, never dropped.

    Dropping ``--dry-run`` would turn a no-writes request into a full
    re-measure, so nothing measure cannot send is ever silently ignored.
    No record is allocated and nothing is started or submitted.
    """
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    runner = LocalRunner()
    app = create_app(sandbox, registry=registry, runner=runner)
    submitted = _spy_submitter(monkeypatch)
    monkeypatch.setattr(
        runner, "start", lambda *a, **k: pytest.fail("a measure run was started")
    )
    controls = _plan_controls(
        sandbox, plan_pipelines["plain"], tmp_path / "images", finished_output,
        exec_mode=exec_mode, **_FULL_ONLY_CONTROLS[control],  # type: ignore[arg-type]
    )
    before = [(r.run_id, r.generation, r.status) for r in registry.list()]

    response = _callback_by_name(app, "click_action")(0, 1, *controls, 0)

    assert _full_only_refusal(control) in response[1]
    assert [(r.run_id, r.generation, r.status) for r in registry.list()] == before
    assert submitted == []
    # The value stays in state (Review Focus 5): only the launch refuses it.
    state = _state_from_action_controls(controls, sandbox=sandbox)
    assert state.cli_mode == "measure"
    assert (state.dry_run, state.retry_failures, state.advanced_args.get("sample")) == (
        control == "dry_run",
        control == "retry_failures",
        2 if control == "sample" else None,
    )


@pytest.mark.parametrize("control", sorted(_FULL_ONLY_CONTROLS))
def test_a_full_only_control_still_launches_in_full_mode(
    tmp_path: Path,
    plan_pipelines: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    control: str,
) -> None:
    """Control for I1: the refusal is measure's alone."""
    sandbox = SandboxRoot.from_path(tmp_path)
    app = create_app(sandbox, registry=RunRegistry())
    submitted = _spy_submitter(monkeypatch)
    output = tmp_path / "output"
    output.mkdir()
    controls = _plan_controls(
        sandbox, plan_pipelines["plain"], tmp_path / "images", output,
        cli_mode="full", **_FULL_ONLY_CONTROLS[control],  # type: ignore[arg-type]
    )

    response = _callback_by_name(app, "click_action")(0, 1, *controls, 0)

    assert "submit spy reached" in response[1]
    assert len(submitted) == 1


def test_a_measure_launch_ignores_a_hidden_input_outside_the_sandbox(
    tmp_path: Path,
    plan_pipelines: dict[str, Path],
    finished_output: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review M3: measure never sends the input folder, so it never refuses for it."""
    sandbox = SandboxRoot.from_path(tmp_path)
    app = create_app(sandbox, registry=RunRegistry())
    submitted = _spy_submitter(monkeypatch)
    outside = tmp_path.parent / f"{tmp_path.name}-not-in-the-sandbox"
    click = _callback_by_name(app, "click_action")

    def _controls(cli_mode: str) -> tuple[Any, ...]:
        return _plan_controls(
            sandbox, plan_pipelines["plain"], outside, finished_output,
            cli_mode=cli_mode,
        )

    assert "submit spy reached" in click(0, 1, *_controls("measure"), 0)[1]
    assert submitted[0].input_dir is None
    # Control: full mode sends it, so the same value refuses.
    assert "outside the GUI sandbox" in click(0, 1, *_controls("full"), 0)[1]


def test_a_malformed_hidden_sample_names_the_measure_remedy(
    tmp_path: Path,
    plan_pipelines: dict[str, Path],
    finished_output: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review M3: a disabled Sample the user cannot edit in Measure says how to clear it."""
    from phenotypic._gui.run_console._state import MEASURE_REFUSES_SAMPLE

    sandbox = SandboxRoot.from_path(tmp_path)
    app = create_app(sandbox, registry=RunRegistry())
    submitted = _spy_submitter(monkeypatch)
    controls = _plan_controls(
        sandbox, plan_pipelines["plain"], tmp_path / "images", finished_output,
        sample="0",
    )

    response = _callback_by_name(app, "click_action")(0, 1, *controls, 0)

    assert MEASURE_REFUSES_SAMPLE in response[1]
    assert submitted == []


@pytest.mark.parametrize("cli_mode", ["measure", "full"])
def test_a_malformed_hidden_gpu_section_never_refuses(
    tmp_path: Path,
    plan_pipelines: dict[str, Path],
    finished_output: Path,
    monkeypatch: pytest.MonkeyPatch,
    cli_mode: str,
) -> None:
    """Review M3: tokens of a hidden GPU section are never parsed into a refusal."""
    sandbox = SandboxRoot.from_path(tmp_path)
    app = create_app(sandbox, registry=RunRegistry())
    submitted = _spy_submitter(monkeypatch)
    output = finished_output if cli_mode == "measure" else tmp_path / "output"
    output.mkdir(exist_ok=True)
    click = _callback_by_name(app, "click_action")

    def _controls(pipeline: str) -> tuple[Any, ...]:
        return _plan_controls(
            sandbox, plan_pipelines[pipeline], tmp_path / "images", output,
            cli_mode=cli_mode, gpu_slurm="partition=gpu\nnot a token",
        )

    assert "submit spy reached" in click(0, 1, *_controls("plain"), 0)[1]
    assert submitted[0].gpu_slurm_args == ()
    # Control: where the section is shown, the same text is the user's to fix.
    response = click(0, 1, *_controls("dino" if cli_mode == "measure" else "detector"), 0)
    assert "GPU-stage SLURM entries must use" in response[1]


def test_switching_the_cli_mode_resets_the_metadata_choice(tmp_path: Path) -> None:
    """Review M1: the source changes with the mode, so Include is reset on purpose."""
    from phenotypic._gui.run_console._form import MEASURE_METADATA_HELP

    app = create_app(SandboxRoot.from_path(tmp_path))
    refresh = _callback_by_name(app, "refresh_metadata_preflight")
    images = tmp_path / "images"
    images.mkdir()

    for cli_mode in ("measure", "full"):
        _children, _payload, choice, acknowledgement, _style = refresh(
            str(images), None, cli_mode
        )
        assert (choice, acknowledgement) == ("omit", [])
    assert "resets" in MEASURE_METADATA_HELP


def test_a_measure_preflight_needs_no_source_acknowledgement(
    tmp_path: Path,
) -> None:
    """Review M2: measure joins against the output's stores; no source warning."""
    from phenotypic._gui.shell._metadata_context import metadata_payload_from_path

    sandbox = SandboxRoot.from_path(tmp_path)
    app = create_app(sandbox)
    refresh = _callback_by_name(app, "refresh_metadata_preflight")
    metadata = tmp_path / "layout.csv"
    metadata.write_text("Metadata_ImageName,Strain\nplate_1,BY4741\n", encoding="utf-8")
    payload = metadata_payload_from_path(sandbox, metadata)

    children, report, *_rest, style = refresh(None, payload, "measure")
    assert report["warnings"] == [] and style == {"display": "none"}
    assert "Select a valid image source" not in str(children)
    assert "run time" in str(children)
    # Control: full mode with no source still asks for one.
    _children, report, *_rest, style = refresh(None, payload, "full")
    assert any("Select a valid image source" in w for w in report["warnings"])
    assert style == {"display": "block"}


def _wait_for_terminal(registry: RunRegistry, run_id: str, *, timeout: float) -> RunRecord:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        record = registry.get(run_id)
        if record is not None and record.terminal_at is not None:
            return record
        time.sleep(0.1)
    pytest.fail(f"run {run_id} did not reach a terminal status in {timeout} s")


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX directory permissions")
def test_a_local_measure_publication_failure_reports_failed(
    tmp_path: Path, finished_tiny_run: Path, tiny_inputs: Path
) -> None:
    """The real local CLI and its GUI observer report the failed master write."""
    from phenotypic.sdk_ import master_measurements_parquet_path

    out = finished_tiny_run
    master = master_measurements_parquet_path(out)
    original = master.read_bytes()
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    app = create_app(sandbox, registry=registry, runner=LocalRunner())
    controls = _plan_controls(
        sandbox, tmp_path / "tiny_run.pht-pipe.json", tiny_inputs, out,
        exec_mode="local",
    )

    deliverables = master.parent
    original_mode = deliverables.stat().st_mode & 0o777
    deliverables.chmod(0o555)
    try:
        if os.access(deliverables, os.W_OK):
            pytest.skip("test process can bypass directory permissions")
        response = _callback_by_name(app, "click_action")(0, 1, *controls, 0)
        run_id = response[4]
        assert isinstance(run_id, str), response[1]
        record = _wait_for_terminal(registry, run_id, timeout=300.0)
    finally:
        deliverables.chmod(original_mode)

    assert (record.status, record.returncode) == ("failed", 1)
    assert record.status_detail == (
        "Error: Measure finalization failed. Could not publish master measurements."
    )
    assert master.read_bytes() == original


def test_measure_click_refuses_partial_output_under_a_dead_slurm_fence(
    tmp_path: Path,
    finished_tiny_run: Path,
    tiny_inputs: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The launch callback refuses Measure before starting a child or replacing the owner."""
    from phenotypic._cli import _cli_staged_orchestration
    from phenotypic._cli._cli_slurm_lifecycle import (
        append_lifecycle_entry,
        initialize_slurm_lifecycle,
    )
    from phenotypic.sdk_ import gui_launch_owner_path, image_record_path

    out = finished_tiny_run
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    runner = LocalRunner()
    monkeypatch.setattr(runner, "start", lambda *a, **k: pytest.fail("Measure started"))
    app = create_app(sandbox, registry=registry, runner=runner)

    image_record_path(out, "ds", "plate_2").unlink()
    generation = uuid4().hex
    initialize_slurm_lifecycle(out, generation=generation, mode="ordinary")
    append_lifecycle_entry(
        out, generation=generation, token="array", role="array",
        status="submitted", job_id="12345",
    )
    monkeypatch.setattr(_cli_staged_orchestration, "scheduler_job_is_active", lambda _: False)
    controls = _plan_controls(
        sandbox, tmp_path / "tiny_run.pht-pipe.json", tiny_inputs, out,
        exec_mode="local",
    )

    response = _callback_by_name(app, "click_action")(0, 1, *controls, 0)

    assert "Measure requires a finished forward run" in response[1]
    assert not gui_launch_owner_path(out).exists()


def test_a_real_local_measure_exit_3_never_records_the_results_saved_line(
    tmp_path: Path,
    tiny_inputs_one_bad: Path,
) -> None:
    """Review I2, measured: the real CLI's last line on exit 3 is not a detail.

    A forward run with one truncated plate, then a GUI-launched local
    ``--mode measure`` through the real ``python -m phenotypic``. The CLI
    exits ``3`` and its last line is its completion tail, "Results saved to:
    <output>" (``phenotypicCLI.py``), which states no failure. The record
    carries the shared mapping's fixed wording instead.
    """
    from tests._tiny_run import run_cli

    from phenotypic._gui.shell._runs_registry import MEASURE_PASS_FAILURES_DETAIL

    out = tmp_path / "out"
    forward = run_cli(tiny_inputs_one_bad, out)
    assert forward.exit_code == 3, forward.output
    pipeline = tmp_path / "tiny_run.pht-pipe.json"
    sandbox = SandboxRoot.from_path(tmp_path)
    registry = RunRegistry()
    runner = LocalRunner()
    app = create_app(sandbox, registry=registry, runner=runner)
    controls = _plan_controls(
        sandbox, pipeline, tiny_inputs_one_bad, out, exec_mode="local"
    )

    response = _callback_by_name(app, "click_action")(0, 1, *controls, 0)
    run_id = response[4]
    assert isinstance(run_id, str), response[1]
    record = _wait_for_terminal(registry, run_id, timeout=300.0)
    assert record.generation is not None
    lines = [
        line.strip()
        for line in runner.snapshot_log(run_id, generation=record.generation, tail=50)
        if line.strip()
    ]

    assert record.returncode == 3, lines
    assert lines[-1] == f"Results saved to: {out}"     # the measured case
    assert (record.cli_mode, record.status) == ("measure", "complete_with_failures")
    assert record.status_detail == MEASURE_PASS_FAILURES_DETAIL
