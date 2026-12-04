"""Deterministic tests for the Dash-free SLURM lifecycle observer."""

from __future__ import annotations

import ast
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from phenotypic._cli._cli_slurm_lifecycle import (
    append_lifecycle_entry,
    initialize_slurm_lifecycle,
    lifecycle_state_path,
    read_lifecycle_ledger,
)
from phenotypic._cli._cli_staged_orchestration import (
    orchestration_state_path,
    staged_completion_path,
)
from phenotypic._cli._cli_staged_resume import write_stage3_completion_marker
from phenotypic._gui.run_console._slurm_observer import (
    _all_stage3_markers_exist,
    discover_log_files,
    IncrementalLogReader,
    SchedulerCommentQueryResult,
    SchedulerQueryResult,
    SlurmLifecycleObserver,
)
from phenotypic._gui.shell._runs_registry import RunRecord, RunRegistry
from phenotypic.sdk_ import (
    atomic_write_json,
    job_metadata_path,
    run_completion_marker_path,
)


class FakeScheduler:
    """Mutable scheduler state used to model controller transitions."""

    def __init__(
        self,
        states: Mapping[str, str] | None = None,
        *,
        available: bool = True,
        comment_matches: Mapping[str, tuple[str, ...]] | None = None,
        comments_available: bool = True,
    ) -> None:
        self.states = dict(states or {})
        self.available = available
        self.comment_matches = dict(comment_matches or {})
        self.comments_available = comments_available
        self.queries: list[tuple[str, ...]] = []
        self.comment_queries: list[tuple[object, tuple[str, ...]]] = []

    def query(self, job_ids: Sequence[str]) -> SchedulerQueryResult:
        self.queries.append(tuple(job_ids))
        return SchedulerQueryResult(
            states={
                job_id: self.states[job_id]
                for job_id in job_ids
                if job_id in self.states
            },
            available=self.available,
            detail=None if self.available else "fake scheduler unavailable",
        )

    def find_by_comments(
        self,
        generation: object,
        tokens: Sequence[str],
    ) -> SchedulerCommentQueryResult:
        self.comment_queries.append((generation, tuple(tokens)))
        return SchedulerCommentQueryResult(
            matches={
                token: self.comment_matches[token]
                for token in tokens
                if token in self.comment_matches
            },
            available=self.comments_available,
            detail=(
                None
                if self.comments_available
                else "fake comment query unavailable"
            ),
        )


def _registered_slurm_run(tmp_path: Path) -> tuple[RunRegistry, RunRecord]:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    registry = RunRegistry()
    record = RunRecord(
        run_id="out",
        generation=__import__("uuid").uuid4(),
        mode="slurm",
        output_dir=output_dir,
        rel_path="out",
        status="submitting",
    )
    registry.register(record)
    initialize_slurm_lifecycle(
        output_dir,
        generation=record.generation.hex,
        mode="ordinary",
    )
    return registry, record


def _publish_run_proof(output_dir: Path, *, generation: str) -> None:
    """Re-publish the run proof so its ``generation`` is *generation*.

    The observer matches ``marker["generation"]`` against the bound scheduler
    generation, and ``build_complete_run`` publishes with the epoch
    ``"local"``. The existing proof is **unlinked first**: the publisher's
    idempotence check compares only the stable digests, none of which change
    with the epoch, so publishing over it would return the old generation
    untouched and the test would silently assert the wrong thing.
    """
    from phenotypic._cli._cli_completion import (
        publish_run_completion_evidence,
    )

    run_completion_marker_path(output_dir).unlink(missing_ok=True)
    publish_run_completion_evidence(output_dir, execution_epoch=generation)


def _registered_complete_slurm_run(
    tmp_path: Path,
    *,
    stems: Sequence[str] = ("a", "b"),
) -> tuple[RunRegistry, RunRecord]:
    """Register a SLURM record over a tree whose shallow verdict is complete.

    ``_run_marker_observation``'s publication half now asks
    ``resolve_run_state``, which wants an accepted inventory in
    ``processing_state.json``, a per-image record for every entry in it, an
    aggregate proof, and a run proof binding to both. A hand-written marker
    beside a hand-written ``manifest.json`` -- what these tests used while
    ``_manifest_is_complete`` was the fallback -- reads ``incomplete``.

    ``build_complete_run`` publishes all of it through the **real**
    publishers, so the fixture cannot keep passing after the proof format
    changes underneath it.
    """
    from tests._output_layout import build_complete_run

    output_dir = build_complete_run(tmp_path, stems=stems)
    registry = RunRegistry()
    record = RunRecord(
        run_id=output_dir.name,
        generation=uuid4(),
        mode="slurm",
        output_dir=output_dir,
        rel_path=output_dir.name,
        status="submitting",
    )
    registry.register(record)
    assert record.generation is not None
    initialize_slurm_lifecycle(
        output_dir,
        generation=record.generation.hex,
        mode="ordinary",
    )
    _publish_run_proof(output_dir, generation=record.generation.hex)
    return registry, record


def _write_jobs(
    record: RunRecord, jobs: Mapping[str, tuple[str, str]]
) -> None:
    assert record.generation is not None
    metadata_path = job_metadata_path(record.output_dir)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "slurm_generation": record.generation.hex,
        "chunk_job_ids": {},
        "slurm_job_ids": {
            token: {
                "job_id": job_id,
                "role": role,
                "generation": record.generation.hex,
            }
            for token, (job_id, role) in jobs.items()
        },
    }
    metadata_path.write_text(json.dumps(payload), encoding="utf-8")
    for token, (job_id, role) in jobs.items():
        append_lifecycle_entry(
            record.output_dir,
            generation=record.generation.hex,
            token=token,
            role=role,
            status="submitted",
            job_id=job_id,
        )


def _bound_observer(
    registry: RunRegistry,
    record: RunRecord,
    scheduler: FakeScheduler,
    **kwargs: Any,
) -> SlurmLifecycleObserver:
    """Construct an observer with the explicit lifecycle binding S3 supplies."""
    assert record.generation is not None
    observer = SlurmLifecycleObserver(registry, scheduler, **kwargs)
    observer.bind_generation(
        run_id=record.run_id,
        record_generation=record.generation,
        scheduler_generation=record.generation,
    )
    return observer


def test_unbound_observer_refuses_to_infer_scheduler_generation(
    tmp_path: Path,
) -> None:
    registry, record = _registered_slurm_run(tmp_path)
    assert record.generation is not None
    registry.compare_and_set(
        record.run_id,
        record.generation,
        status="running",
    )
    record = registry.get(record.run_id)
    assert record is not None
    _write_jobs(record, {"chunk-0": ("91", "chunk")})
    scheduler = FakeScheduler({"91": "RUNNING"})

    SlurmLifecycleObserver(registry, scheduler).observe_once()

    updated = registry.get(record.run_id)
    assert updated is not None
    assert updated.status == "unknown"
    assert "not explicitly bound" in (updated.status_detail or "")
    assert scheduler.queries == []


def test_unbound_observer_does_not_race_active_submitter(
    tmp_path: Path,
) -> None:
    """The submit future owns status until it can publish the exact binding."""
    registry, record = _registered_slurm_run(tmp_path)
    scheduler = FakeScheduler()

    SlurmLifecycleObserver(registry, scheduler).observe_once()

    updated = registry.get(record.run_id)
    assert updated is not None
    assert updated.status == "submitting"
    assert "awaiting explicit" in (updated.status_detail or "")
    assert scheduler.queries == []


def test_restart_binding_retries_when_lifecycle_appears_late(
    tmp_path: Path,
) -> None:
    """A restart window heals only after all durable identities agree."""
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    gui_generation = uuid4()
    scheduler_generation = uuid4()
    registry = RunRegistry()
    record = RunRecord(
        run_id="out",
        generation=gui_generation,
        mode="slurm",
        output_dir=output_dir,
        rel_path="out",
        status="submitting",
    )
    registry.register(record)
    atomic_write_json(
        job_metadata_path(output_dir),
        {
            "gui_record_generation": gui_generation.hex,
            "slurm_generation": scheduler_generation.hex,
            "slurm_job_ids": {},
        },
    )
    observer = SlurmLifecycleObserver(registry, FakeScheduler())

    assert observer.reconcile_durable_bindings() == 0
    initialize_slurm_lifecycle(
        output_dir,
        generation=scheduler_generation.hex,
        mode="ordinary",
    )
    assert observer.reconcile_durable_bindings() == 1

    updated = registry.get(record.run_id)
    assert updated is not None
    assert updated.lifecycle_epoch == scheduler_generation.hex
    assert (record.run_id, gui_generation) in observer._bindings  # noqa: SLF001


def test_restart_binding_rejects_stale_old_lifecycle(
    tmp_path: Path,
) -> None:
    """A prior launch cannot be attached to a newer GUI owner record."""
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    old_gui_generation = uuid4()
    current_gui_generation = uuid4()
    old_scheduler_generation = uuid4()
    registry = RunRegistry()
    record = RunRecord(
        run_id="out",
        generation=current_gui_generation,
        mode="slurm",
        output_dir=output_dir,
        rel_path="out",
        status="unknown",
    )
    registry.register(record)
    initialize_slurm_lifecycle(
        output_dir,
        generation=old_scheduler_generation.hex,
        mode="ordinary",
    )
    atomic_write_json(
        job_metadata_path(output_dir),
        {
            "gui_record_generation": old_gui_generation.hex,
            "slurm_generation": old_scheduler_generation.hex,
            "slurm_job_ids": {},
        },
    )
    observer = SlurmLifecycleObserver(registry, FakeScheduler())

    assert observer.reconcile_durable_bindings() == 0
    observer.observe_once()

    updated = registry.get(record.run_id)
    assert updated is not None
    assert updated.status == "unknown"
    assert (record.run_id, current_gui_generation) not in observer._bindings  # noqa: SLF001


def test_binding_rejects_mismatched_scheduler_epoch(tmp_path: Path) -> None:
    registry, record = _registered_slurm_run(tmp_path)
    assert record.generation is not None
    observer = SlurmLifecycleObserver(registry, FakeScheduler())

    with pytest.raises(ValueError, match="lifecycle epoch"):
        observer.bind_generation(
            run_id=record.run_id,
            record_generation=record.generation,
            scheduler_generation=uuid4(),
        )


def test_marker_must_match_explicit_scheduler_generation_not_gui_generation(
    tmp_path: Path,
) -> None:
    from tests._output_layout import build_complete_run

    output_dir = build_complete_run(tmp_path)
    gui_generation = uuid4()
    scheduler_generation = uuid4()
    registry = RunRegistry()
    record = RunRecord(
        run_id=output_dir.name,
        generation=gui_generation,
        mode="slurm",
        output_dir=output_dir,
        rel_path=output_dir.name,
        status="submitting",
        scheduler_ids=("88",),
        primary_scheduler_id="88",
    )
    registry.register(record)
    initialize_slurm_lifecycle(
        output_dir,
        generation=scheduler_generation.hex,
        mode="ordinary",
    )
    metadata_path = job_metadata_path(output_dir)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        metadata_path,
        {
            "slurm_generation": scheduler_generation.hex,
            "slurm_job_ids": {
                "finalizer": {
                    "job_id": "99",
                    "role": "finalizer",
                    "generation": scheduler_generation.hex,
                }
            },
        },
    )
    append_lifecycle_entry(
        output_dir,
        generation=scheduler_generation.hex,
        token="finalizer",
        role="finalizer",
        status="submitted",
        job_id="99",
    )
    observer = SlurmLifecycleObserver(
        registry,
        FakeScheduler({"88": "RUNNING", "99": "COMPLETED"}),
    )
    observer.bind_generation(
        run_id=record.run_id,
        record_generation=gui_generation,
        scheduler_generation=scheduler_generation,
    )

    _publish_run_proof(output_dir, generation=gui_generation.hex)
    observer.observe_once()
    assert registry.get(record.run_id).status == "reconciling"  # type: ignore[union-attr]

    _publish_run_proof(output_dir, generation=scheduler_generation.hex)
    observer.observe_once()
    assert registry.get(record.run_id).status == "complete"  # type: ignore[union-attr]
    scheduler = observer.scheduler
    assert isinstance(scheduler, FakeScheduler)
    assert scheduler.queries == [("99",), ("99",)]


def test_observer_recovers_unresolved_intent_by_exact_comment(
    tmp_path: Path,
) -> None:
    registry, record = _registered_slurm_run(tmp_path)
    assert record.generation is not None
    append_lifecycle_entry(
        record.output_dir,
        generation=record.generation.hex,
        token="chunk-0",
        role="chunk",
        status="intent",
    )
    scheduler = FakeScheduler(
        {"701": "PENDING"},
        comment_matches={"chunk-0": ("701",)},
    )

    _bound_observer(registry, record, scheduler).observe_once()

    updated = registry.get(record.run_id)
    assert updated is not None
    assert updated.status == "queued"
    assert updated.scheduler_ids == ("701",)
    rows = read_lifecycle_ledger(record.output_dir)
    assert rows[-1]["status"] == "recovered"
    assert rows[-1]["job_id"] == "701"


def test_empty_comment_query_retains_submitting(tmp_path: Path) -> None:
    registry, record = _registered_slurm_run(tmp_path)
    assert record.generation is not None
    append_lifecycle_entry(
        record.output_dir,
        generation=record.generation.hex,
        token="chunk-0",
        role="chunk",
        status="intent",
    )

    _bound_observer(registry, record, FakeScheduler()).observe_once()

    assert registry.get(record.run_id).status == "submitting"  # type: ignore[union-attr]


def test_unavailable_comment_query_retains_unknown(tmp_path: Path) -> None:
    registry, record = _registered_slurm_run(tmp_path)
    assert record.generation is not None
    append_lifecycle_entry(
        record.output_dir,
        generation=record.generation.hex,
        token="chunk-0",
        role="chunk",
        status="intent",
    )

    _bound_observer(
        registry,
        record,
        FakeScheduler(comments_available=False),
    ).observe_once()

    updated = registry.get(record.run_id)
    assert updated is not None
    assert updated.status == "unknown"
    assert "comment query unavailable" in (updated.status_detail or "")


def test_controller_only_submission_is_queued(tmp_path: Path) -> None:
    registry, record = _registered_slurm_run(tmp_path)
    _write_jobs(record, {"controller-initial": ("101", "controller-initial")})
    scheduler = FakeScheduler({"101": "PENDING"})

    assert _bound_observer(registry, record, scheduler).observe_once() == 1

    updated = registry.get(record.run_id)
    assert updated is not None
    assert updated.status == "queued"
    assert updated.primary_scheduler_id == "101"


def test_unchanged_observation_does_not_bump_registry_revision(
    tmp_path: Path,
) -> None:
    registry, record = _registered_slurm_run(tmp_path)
    _write_jobs(record, {"controller-initial": ("111", "controller-initial")})
    observer = _bound_observer(
        registry, record, FakeScheduler({"111": "PENDING"})
    )

    assert observer.observe_once() == 1
    revision = registry.revision
    assert observer.observe_once() == 0
    assert registry.revision == revision


def test_one_completed_job_does_not_hide_concurrent_running_job(
    tmp_path: Path,
) -> None:
    registry, record = _registered_slurm_run(tmp_path)
    _write_jobs(
        record,
        {
            "chunk-0": ("201", "chunk"),
            "finalizer": ("202", "finalizer"),
        },
    )
    scheduler = FakeScheduler({"201": "FAILED", "202": "RUNNING"})

    _bound_observer(registry, record, scheduler).observe_once()

    updated = registry.get(record.run_id)
    assert updated is not None
    assert updated.status == "running"


def test_one_failed_job_does_not_terminalize_unresolved_peer(
    tmp_path: Path,
) -> None:
    registry, record = _registered_slurm_run(tmp_path)
    _write_jobs(
        record,
        {
            "chunk-0": ("211", "chunk"),
            "finalizer": ("212", "finalizer"),
        },
    )

    _bound_observer(
        registry, record, FakeScheduler({"211": "FAILED"})
    ).observe_once()

    updated = registry.get(record.run_id)
    assert updated is not None
    assert updated.status == "unknown"


def test_scheduler_unavailable_is_unknown_not_failed(tmp_path: Path) -> None:
    registry, record = _registered_slurm_run(tmp_path)
    _write_jobs(record, {"chunk-0": ("301", "chunk")})

    _bound_observer(
        registry, record, FakeScheduler(available=False)
    ).observe_once()

    updated = registry.get(record.run_id)
    assert updated is not None
    assert updated.status == "unknown"
    assert "unavailable" in (updated.status_detail or "")


def test_cancellation_waits_for_every_recovered_id(tmp_path: Path) -> None:
    registry, record = _registered_slurm_run(tmp_path)
    _write_jobs(
        record,
        {
            "chunk-0": ("401", "chunk"),
            "dispatcher-1": ("402", "dispatcher"),
        },
    )
    state = json.loads(
        lifecycle_state_path(record.output_dir).read_text(encoding="utf-8")
    )
    state["active"] = False
    atomic_write_json(lifecycle_state_path(record.output_dir), state)
    scheduler = FakeScheduler({"401": "CANCELLED", "402": "RUNNING"})
    observer = _bound_observer(registry, record, scheduler)

    observer.observe_once()
    assert registry.get(record.run_id).status == "cancelling"  # type: ignore[union-attr]

    scheduler.states["402"] = "CANCELLED"
    observer.observe_once()
    assert registry.get(record.run_id).status == "cancelled"  # type: ignore[union-attr]


def test_completed_jobs_enter_grace_before_failed(tmp_path: Path) -> None:
    registry, record = _registered_slurm_run(tmp_path)
    _write_jobs(record, {"chunk-0": ("501", "chunk")})
    now = [10.0]
    observer = _bound_observer(
        registry,
        record,
        FakeScheduler({"501": "COMPLETED"}),
        reconciliation_grace_seconds=5.0,
        monotonic=lambda: now[0],
    )

    observer.observe_once()
    assert registry.get(record.run_id).status == "reconciling"  # type: ignore[union-attr]

    now[0] = 16.0
    observer.observe_once()
    assert registry.get(record.run_id).status == "failed"  # type: ignore[union-attr]
    assert observer.tracked_generation_counts == (0, 0)


def test_generation_marker_and_current_evidence_complete_run(
    tmp_path: Path,
) -> None:
    """A matched proof over a tree that still verifies completes the run."""
    registry, record = _registered_complete_slurm_run(tmp_path)
    assert record.generation is not None
    _write_jobs(
        record,
        {
            "chunk-0": ("601", "chunk"),
            "finalizer": ("602", "finalizer"),
        },
    )
    lifecycle = json.loads(
        lifecycle_state_path(record.output_dir).read_text(encoding="utf-8")
    )
    lifecycle["active"] = False
    atomic_write_json(lifecycle_state_path(record.output_dir), lifecycle)

    _bound_observer(
        registry,
        record,
        FakeScheduler({"601": "COMPLETED", "602": "COMPLETED"}),
    ).observe_once()

    assert registry.get(record.run_id).status == "complete"  # type: ignore[union-attr]


def test_inactive_fence_with_published_ordinary_run_reconciles_finalizer(
    tmp_path: Path,
) -> None:
    """Publication before finalizer exit is not mistaken for cancellation."""
    registry, record = _registered_complete_slurm_run(tmp_path)
    assert record.generation is not None
    _write_jobs(
        record,
        {
            "chunk-0": ("613", "chunk"),
            "finalizer": ("614", "finalizer"),
        },
    )
    lifecycle = json.loads(
        lifecycle_state_path(record.output_dir).read_text(encoding="utf-8")
    )
    lifecycle["active"] = False
    atomic_write_json(lifecycle_state_path(record.output_dir), lifecycle)
    scheduler = FakeScheduler({"613": "COMPLETED", "614": "RUNNING"})
    now = [10.0]
    observer = _bound_observer(
        registry,
        record,
        scheduler,
        reconciliation_grace_seconds=5.0,
        monotonic=lambda: now[0],
    )

    observer.observe_once()
    updated = registry.get(record.run_id)
    assert updated is not None
    assert updated.status == "reconciling"
    assert "awaiting terminal jobs and finalizer" in (
        updated.status_detail or ""
    )

    now[0] = 20.0
    observer.observe_once()
    assert registry.get(record.run_id).status == "reconciling"  # type: ignore[union-attr]

    scheduler.states["614"] = "COMPLETED"
    observer.observe_once()
    assert registry.get(record.run_id).status == "complete"  # type: ignore[union-attr]


def test_explicit_cancellation_precedes_visible_publication(
    tmp_path: Path,
) -> None:
    """A user cancellation remains authoritative during publication races."""
    registry, record = _registered_slurm_run(tmp_path)
    assert record.generation is not None
    _write_jobs(
        record,
        {
            "chunk-0": ("615", "chunk"),
            "finalizer": ("616", "finalizer"),
        },
    )
    atomic_write_json(
        run_completion_marker_path(record.output_dir),
        {
            "generation": record.generation.hex,
            "status": "complete",
            "finalizer_succeeded": True,
        },
    )
    lifecycle = json.loads(
        lifecycle_state_path(record.output_dir).read_text(encoding="utf-8")
    )
    lifecycle["active"] = False
    atomic_write_json(lifecycle_state_path(record.output_dir), lifecycle)
    assert registry.compare_and_set(
        record.run_id,
        record.generation,
        status="cancelling",
    )

    _bound_observer(
        registry,
        record,
        FakeScheduler({"615": "COMPLETED", "616": "RUNNING"}),
    ).observe_once()

    assert registry.get(record.run_id).status == "cancelling"  # type: ignore[union-attr]


def test_explicit_cancellation_survives_active_lifecycle_window(
    tmp_path: Path,
) -> None:
    """The observer cannot overwrite cancellation before fence deactivation."""
    registry, record = _registered_slurm_run(tmp_path)
    assert record.generation is not None
    _write_jobs(record, {"chunk-0": ("617", "chunk")})
    assert registry.compare_and_set(
        record.run_id,
        record.generation,
        status="cancelling",
    )

    _bound_observer(
        registry,
        record,
        FakeScheduler({"617": "RUNNING"}),
    ).observe_once()

    updated = registry.get(record.run_id)
    assert updated is not None
    assert updated.status == "cancelling"
    assert "awaiting inactive fence" in (updated.status_detail or "")


def test_missing_finalizer_scheduler_row_does_not_expire_grace(
    tmp_path: Path,
) -> None:
    """Absent accounting evidence remains reconciliation, not timeout failure."""
    registry, record = _registered_complete_slurm_run(tmp_path)
    assert record.generation is not None
    _write_jobs(
        record,
        {
            "chunk-0": ("618", "chunk"),
            "finalizer": ("619", "finalizer"),
        },
    )
    lifecycle = json.loads(
        lifecycle_state_path(record.output_dir).read_text(encoding="utf-8")
    )
    lifecycle["active"] = False
    atomic_write_json(lifecycle_state_path(record.output_dir), lifecycle)
    scheduler = FakeScheduler({"618": "COMPLETED"})
    now = [10.0]
    observer = _bound_observer(
        registry,
        record,
        scheduler,
        reconciliation_grace_seconds=5.0,
        monotonic=lambda: now[0],
    )

    observer.observe_once()
    now[0] = 20.0
    observer.observe_once()
    assert registry.get(record.run_id).status == "reconciling"  # type: ignore[union-attr]

    scheduler.states["619"] = "COMPLETED"
    observer.observe_once()
    assert registry.get(record.run_id).status == "complete"  # type: ignore[union-attr]


def test_inactive_fence_does_not_hide_failed_ordinary_finalizer(
    tmp_path: Path,
) -> None:
    """Exact finalizer failure outranks an ambiguous inactive lifecycle fence."""
    registry, record = _registered_slurm_run(tmp_path)
    assert record.generation is not None
    _write_jobs(
        record,
        {
            "chunk-0": ("620", "chunk"),
            "finalizer": ("621", "finalizer"),
        },
    )
    atomic_write_json(
        run_completion_marker_path(record.output_dir),
        {
            "generation": record.generation.hex,
            "status": "complete",
            "finalizer_succeeded": True,
        },
    )
    lifecycle = json.loads(
        lifecycle_state_path(record.output_dir).read_text(encoding="utf-8")
    )
    lifecycle["active"] = False
    atomic_write_json(lifecycle_state_path(record.output_dir), lifecycle)

    _bound_observer(
        registry,
        record,
        FakeScheduler({"620": "COMPLETED", "621": "FAILED"}),
    ).observe_once()

    updated = registry.get(record.run_id)
    assert updated is not None
    assert updated.status == "failed"
    assert "621=FAILED" in (updated.status_detail or "")


def test_visible_marker_cannot_hide_failed_finalizer_window(
    tmp_path: Path,
) -> None:
    """A marker written before finalizer exit cannot publish false success."""
    registry, record = _registered_slurm_run(tmp_path)
    assert record.generation is not None
    _write_jobs(
        record,
        {
            "chunk-0": ("603", "chunk"),
            "finalizer": ("604", "finalizer"),
        },
    )
    atomic_write_json(
        run_completion_marker_path(record.output_dir),
        {
            "generation": record.generation.hex,
            "status": "complete",
            "finalizer_succeeded": True,
        },
    )
    scheduler = FakeScheduler({"603": "COMPLETED", "604": "RUNNING"})
    observer = _bound_observer(registry, record, scheduler)

    observer.observe_once()
    updated = registry.get(record.run_id)
    assert updated is not None
    assert updated.status == "reconciling"

    scheduler.states["604"] = "FAILED"
    observer.observe_once()
    updated = registry.get(record.run_id)
    assert updated is not None
    assert updated.status == "failed"
    assert "604=FAILED" in (updated.status_detail or "")


def test_ordinary_marker_without_current_evidence_fails_after_grace(
    tmp_path: Path,
) -> None:
    """A generation-matched marker over a tree that cannot be verified.

    Renamed from ``..._missing_manifest_...``: ``manifest.json`` is no longer
    read here (spec §4.2 demotes it), so the thing this tree is missing is
    what ``resolve_run_state`` needs -- an accepted inventory, per-image
    records, an aggregate proof. Absent all of it the verdict is
    ``incomplete``, and a marker alone must not publish success.
    """
    registry, record = _registered_slurm_run(tmp_path)
    assert record.generation is not None
    _write_jobs(record, {"finalizer": ("611", "finalizer")})
    atomic_write_json(
        run_completion_marker_path(record.output_dir),
        {
            "generation": record.generation.hex,
            "status": "complete",
            "finalizer_succeeded": True,
        },
    )
    now = [10.0]
    observer = _bound_observer(
        registry,
        record,
        FakeScheduler({"611": "COMPLETED"}),
        reconciliation_grace_seconds=5.0,
        monotonic=lambda: now[0],
    )

    observer.observe_once()
    assert registry.get(record.run_id).status == "reconciling"  # type: ignore[union-attr]
    now[0] = 16.0
    observer.observe_once()
    updated = registry.get(record.run_id)
    assert updated is not None
    assert updated.status == "failed"
    assert "grace expired" in (updated.status_detail or "")


def _hashes_during_one_publication_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    stems: Sequence[str],
) -> int:
    """Count ``sha256`` constructions in one warm observation of a run.

    The warm-up call is what a previous tick would have been: it is the
    verification cache's cold pass, and counting it would measure the cache
    miss rather than the steady state the observer actually lives in.
    """
    import hashlib

    from phenotypic.sdk_ import clear_verification_cache, resolve_run_state

    clear_verification_cache()
    registry, record = _registered_complete_slurm_run(tmp_path, stems=stems)
    _write_jobs(record, {"finalizer": ("701", "finalizer")})
    observer = _bound_observer(
        registry, record, FakeScheduler({"701": "COMPLETED"})
    )
    resolve_run_state(record.output_dir, depth="shallow")

    calls = 0
    real_sha256 = hashlib.sha256

    def _counted(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return real_sha256(*args, **kwargs)

    monkeypatch.setattr(hashlib, "sha256", _counted)
    observer.observe_once()
    monkeypatch.undo()

    updated = registry.get(record.run_id)
    assert updated is not None
    # Without this the whole measurement is vacuous: an observation that
    # never reached the publication check hashes nothing, and two zeroes
    # compare equal.
    assert updated.status == "complete", updated.status_detail
    return calls


def test_the_publication_check_hashes_a_constant_number_of_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audit §4: the tick's hashing must not grow with the image count.

    What this replaced walked every accepted image on **every** tick --
    ``valid_run_completion`` -> ``_all_accepted_images_succeeded`` ->
    ``_walk_current_success`` -> ``valid_image_success``, which re-hashes each
    image's declared artifacts -- and then re-validated the aggregate on top.
    ``resolve_run_state(depth="shallow")`` re-stats a warm cache entry
    instead, so the only hashing left is over the run-level aggregate's
    deliverables: a fixed handful, whatever N is.

    **Two tree sizes rather than one bound.** A fixed bound on a single tree
    cannot tell "constant" from "small", which is why
    ``build_complete_run`` takes ``stems`` at all. Equality is the assertion:
    ``<=`` would also pass for a run that hashed nothing because
    ``resolve_run_state`` was never reached, and the non-zero assertion below
    closes the same hole from the other side. The shape is P1 Task 6's --
    ``tests/unit/sdk_/test_run_state.py::
    test_shallow_reuse_is_independent_of_the_image_count`` makes the same
    claim about the reader; this one makes it about the **tick**, which is
    where the repeated cost actually lands.

    **No absolute figure is asserted, and none should be.** The plan's
    original ``<= 8`` came from a per-``stat`` cost that was measured to be
    wrong by two-and-a-half orders of magnitude and, worse, was the cost of a
    different operation. What survives that refutation is the shape --
    per-image hashing removed from a repeating poll -- and the shape is what
    this test pins.
    """
    small = _hashes_during_one_publication_check(
        tmp_path / "small", monkeypatch, stems=("a", "b")
    )
    large = _hashes_during_one_publication_check(
        tmp_path / "large", monkeypatch, stems=("a", "b", "c", "d", "e")
    )

    assert small > 0, (
        "the observation hashed nothing at all, so it never reached the "
        "run-level proof -- the count is not measuring what it claims"
    )
    assert small == large, (
        f"a 2-image tree hashed {small} files and a 5-image tree {large}: "
        "the publication check is linear in the image count again"
    )


def _resolve_run_state_call_sites() -> list[tuple[str, ast.Call]]:
    """Return ``(enclosing function, call)`` for every ``resolve_run_state``.

    Derived from the module's AST, never from ``grep``: a text search
    measures spellings, so it counts the import line and any mention in a
    comment or docstring, and it cannot say which function a call sits in.
    """
    from phenotypic._gui.run_console import _slurm_observer

    source = Path(_slurm_observer.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    functions = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    sites: list[tuple[str, ast.Call]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        called = (
            func.id
            if isinstance(func, ast.Name)
            else getattr(func, "attr", None)
        )
        if called != "resolve_run_state":
            continue
        # The innermost enclosing `def`, so a call inside a nested function
        # is attributed to that function rather than to both.
        enclosing = [
            candidate
            for candidate in functions
            if candidate.lineno
            <= node.lineno
            <= (candidate.end_lineno or candidate.lineno)
        ]
        enclosing.sort(key=lambda candidate: candidate.lineno)
        sites.append(
            (enclosing[-1].name if enclosing else "<module>", node)
        )
    return sites


def test_the_observer_asks_resolve_run_state_once_and_shallowly() -> None:
    """Spec §11's observer row, and §2.2 / DEFERRED D-1's scope fence.

    The row reads "1 x ``resolve_run_state(shallow)``". This fires when:

    * a second call appears anywhere in the module -- including one added to
      ``_staged_terminal_observation`` or to the poll loop, which is the
      scope creep §2.2 and D-1 fence off;
    * the one call leaves ``_run_marker_observation``, the only site where
      the run proof rule 1 requires is present by construction;
    * ``depth="shallow"`` is dropped or becomes ``"deep"``, which would put a
      full re-verification of every image on the 2-second tick.
    """
    sites = _resolve_run_state_call_sites()

    assert [name for name, _ in sites] == ["_run_marker_observation"]
    depths = [
        keyword.value.value
        for _, call in sites
        for keyword in call.keywords
        if keyword.arg == "depth"
    ]
    assert depths == ["shallow"]


def test_the_decision_tree_and_grace_window_are_untouched() -> None:
    """Spec §2.2, DEFERRED D-1: scope creep should fail CI, not review.

    The observer's decision tree, its reconciliation grace window and its
    ``squeue``/``sacct`` state ranking are out of scope for the consumer
    migration, and ``manifest.json`` is out of the evidence set (§4.2).

    Each assertion below fails on a real edit rather than reading as one:
    the module-level check fails **today**, before this task deletes
    ``_manifest_is_complete``, and the two grace assertions fail if the
    publication grace is dropped from the decision tree -- which is what
    "just return the observation directly" looks like when someone
    simplifies this method.
    """
    import inspect

    from phenotypic._gui.run_console import _slurm_observer

    assert not hasattr(_slurm_observer, "_manifest_is_complete")

    source = inspect.getsource(
        _slurm_observer.SlurmLifecycleObserver._observe_record
    )
    assert "_apply_publication_grace" in source
    assert "_clear_grace" in source


def test_staged_missing_publication_markers_fails_after_grace(
    tmp_path: Path,
) -> None:
    registry, record = _registered_slurm_run(tmp_path)
    assert record.generation is not None
    orchestration_path = orchestration_state_path(record.output_dir)
    orchestration_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        orchestration_path,
        {
            "epoch": record.generation.hex,
            "phase": "complete",
        },
    )
    now = [20.0]
    observer = _bound_observer(
        registry,
        record,
        FakeScheduler(),
        reconciliation_grace_seconds=5.0,
        monotonic=lambda: now[0],
    )

    observer.observe_once()
    assert registry.get(record.run_id).status == "reconciling"  # type: ignore[union-attr]
    now[0] = 26.0
    observer.observe_once()
    assert registry.get(record.run_id).status == "failed"  # type: ignore[union-attr]


def test_observer_prunes_superseded_terminal_generation_state(
    tmp_path: Path,
) -> None:
    """A replacement registry owner evicts the prior generation next cycle."""
    registry, record = _registered_slurm_run(tmp_path)
    assert record.generation is not None
    observer = _bound_observer(registry, record, FakeScheduler())
    old_key = (record.run_id, record.generation)
    observer._reconciling_since[old_key] = 1.0  # noqa: SLF001
    assert observer.tracked_generation_counts == (1, 1)
    assert registry.compare_and_set(
        record.run_id,
        record.generation,
        status="failed",
    )
    replacement = RunRecord(
        run_id=record.run_id,
        generation=uuid4(),
        mode="local",
        output_dir=record.output_dir,
        rel_path=record.rel_path,
        status="running",
    )
    registry.register(replacement, persist=False)

    observer.observe_once()

    assert observer.tracked_generation_counts == (0, 0)


def test_an_inactive_fence_over_staged_evidence_follows_the_waiter(
    tmp_path: Path,
) -> None:
    """Staged evidence no longer outranks the waiter once every job ended.

    Was ``test_exact_staged_completion_precedes_inactive_fence``, which read
    ``complete`` ("staged orchestration and publication completed") from a
    hand-written orchestration state, Stage-3 marker and staged-completion
    marker over a tree with no run state at all. #282 PB5's blocker 2 makes
    ``finished_run_outcome`` decide every run once the fence is inactive and
    every job has ended, and for this tree the waiter exits ``5``: nothing
    in the run state was published, and the fence was closed without
    ``closed_by``. The observer now agrees with it.
    """
    from phenotypic._cli._cli_wait import finished_run_outcome
    from phenotypic.sdk_ import RunExitCode

    registry, record = _registered_slurm_run(tmp_path)
    assert record.generation is not None
    atomic_write_json(
        job_metadata_path(record.output_dir),
        {
            "slurm_generation": record.generation.hex,
            "datasets": {
                "plate": {"total": 1, "images": ["image.tif"]},
            },
            "slurm_job_ids": {},
        },
    )
    atomic_write_json(
        orchestration_state_path(record.output_dir),
        {
            "epoch": record.generation.hex,
            "phase": "complete",
        },
    )
    write_stage3_completion_marker(
        record.output_dir,
        "plate",
        "image.tif",
        "image",
    )
    atomic_write_json(
        staged_completion_path(record.output_dir),
        {"epoch": record.generation.hex},
    )
    state = json.loads(
        lifecycle_state_path(record.output_dir).read_text(encoding="utf-8")
    )
    state["active"] = False
    atomic_write_json(lifecycle_state_path(record.output_dir), state)

    _bound_observer(registry, record, FakeScheduler()).observe_once()

    updated = registry.get(record.run_id)
    assert updated is not None
    assert (
        finished_run_outcome(record.output_dir, record.generation.hex).code
        is RunExitCode.ENDED_UNPUBLISHED
    )
    assert (updated.status, updated.status_detail) == (
        "failed",
        "cancelled before it published",
    )


def test_stage3_inventory_uses_canonical_direct_store_stem(
    tmp_path: Path,
) -> None:
    output = tmp_path / "out"
    atomic_write_json(
        job_metadata_path(output),
        {
            "datasets": {
                "single_image": {
                    "total": 1,
                    "images": ["p01.ome.zarr"],
                }
            }
        },
    )
    write_stage3_completion_marker(
        output,
        "single_image",
        "p01.ome.zarr",
        "p01",
    )

    assert _all_stage3_markers_exist(output)


def test_inactive_fence_with_staged_publication_reconciles_finalizer(
    tmp_path: Path,
) -> None:
    """Staged publication waits for the scheduler without false cancellation.

    Once the finalizer ends, #282 PB5's blocker 2 hands the decision to the
    waiter. This hand-written staged evidence sits over a tree with no run
    state, which the waiter reads ``5``, so the last observation is now
    ``failed`` (it was ``complete``, from the staged evidence alone).
    """
    from phenotypic._cli._cli_wait import finished_run_outcome
    from phenotypic.sdk_ import RunExitCode

    registry, record = _registered_slurm_run(tmp_path)
    assert record.generation is not None
    _write_jobs(
        record,
        {
            "stage3-0": ("801", "stage3"),
            "finalizer": ("802", "finalizer"),
        },
    )
    metadata = json.loads(
        job_metadata_path(record.output_dir).read_text(encoding="utf-8")
    )
    metadata["datasets"] = {
        "plate": {"total": 1, "images": ["image.tif"]},
    }
    atomic_write_json(job_metadata_path(record.output_dir), metadata)
    atomic_write_json(
        orchestration_state_path(record.output_dir),
        {
            "epoch": record.generation.hex,
            "phase": "complete",
        },
    )
    write_stage3_completion_marker(
        record.output_dir,
        "plate",
        "image.tif",
        "image",
    )
    atomic_write_json(
        staged_completion_path(record.output_dir),
        {"epoch": record.generation.hex},
    )
    lifecycle = json.loads(
        lifecycle_state_path(record.output_dir).read_text(encoding="utf-8")
    )
    lifecycle["active"] = False
    atomic_write_json(lifecycle_state_path(record.output_dir), lifecycle)
    scheduler = FakeScheduler({"801": "COMPLETED", "802": "RUNNING"})
    observer = _bound_observer(registry, record, scheduler)

    observer.observe_once()
    updated = registry.get(record.run_id)
    assert updated is not None
    assert updated.status == "reconciling"
    assert "staged publication is visible" in (updated.status_detail or "")

    scheduler.states["802"] = "COMPLETED"
    observer.observe_once()
    assert (
        finished_run_outcome(record.output_dir, record.generation.hex).code
        is RunExitCode.ENDED_UNPUBLISHED
    )
    assert registry.get(record.run_id).status == "failed"  # type: ignore[union-attr]


def test_inactive_fence_does_not_hide_failed_staged_finalizer(
    tmp_path: Path,
) -> None:
    """Exact staged finalizer failure outranks an inactive lifecycle fence."""
    registry, record = _registered_slurm_run(tmp_path)
    assert record.generation is not None
    _write_jobs(
        record,
        {
            "stage3-0": ("803", "stage3"),
            "finalizer": ("804", "finalizer"),
        },
    )
    metadata = json.loads(
        job_metadata_path(record.output_dir).read_text(encoding="utf-8")
    )
    metadata["datasets"] = {
        "plate": {"total": 1, "images": ["image.tif"]},
    }
    atomic_write_json(job_metadata_path(record.output_dir), metadata)
    atomic_write_json(
        orchestration_state_path(record.output_dir),
        {
            "epoch": record.generation.hex,
            "phase": "complete",
        },
    )
    write_stage3_completion_marker(
        record.output_dir,
        "plate",
        "image.tif",
        "image",
    )
    atomic_write_json(
        staged_completion_path(record.output_dir),
        {"epoch": record.generation.hex},
    )
    lifecycle = json.loads(
        lifecycle_state_path(record.output_dir).read_text(encoding="utf-8")
    )
    lifecycle["active"] = False
    atomic_write_json(lifecycle_state_path(record.output_dir), lifecycle)

    _bound_observer(
        registry,
        record,
        FakeScheduler({"803": "COMPLETED", "804": "FAILED"}),
    ).observe_once()

    updated = registry.get(record.run_id)
    assert updated is not None
    assert updated.status == "failed"
    assert "804=FAILED" in (updated.status_detail or "")


def test_incremental_logs_handle_multiple_sources_and_rotation(
    tmp_path: Path,
) -> None:
    gui_log = tmp_path / "submitter.log"
    scheduler_log = tmp_path / "scheduler.log"
    gui_log.write_text("submitted\n", encoding="utf-8")
    scheduler_log.write_text("queued\n", encoding="utf-8")
    reader = IncrementalLogReader(byte_budget=64, line_budget=4)

    first = reader.read({"GUI submitter": gui_log, "SLURM": scheduler_log})
    assert "== GUI submitter ==" in first.text
    assert "submitted" in first.text
    assert "== SLURM ==" in first.text
    assert "queued" in first.text
    assert first.bytes_read <= 64
    assert first.lines_read <= 4
    assert reader.read({"GUI submitter": gui_log, "SLURM": scheduler_log}).text == ""

    gui_log.write_text("rotated\n", encoding="utf-8")
    rotated = reader.read({"GUI submitter": gui_log})
    assert gui_log in rotated.reset_paths
    assert "cursor reset" in rotated.text
    assert "rotated" in rotated.text


def test_log_discovery_fences_generation_scoped_submitter_logs(
    tmp_path: Path,
) -> None:
    current = uuid4()
    previous = uuid4()
    gui_dir = tmp_path / ".phenotypic" / "logs" / "gui"
    gui_dir.mkdir(parents=True)
    current_log = gui_dir / f"submitter.{current.hex}.stdout.log"
    previous_log = gui_dir / f"submitter.{previous.hex}.stdout.log"
    legacy_log = gui_dir / "submitter.stdout.log"
    for path in (current_log, previous_log, legacy_log):
        path.write_text(path.name, encoding="utf-8")

    discovered = discover_log_files(
        tmp_path,
        record_generation=current,
    )

    assert current_log in discovered
    assert legacy_log in discovered
    assert previous_log not in discovered


# ---------------------------------------------------------------------------
# #283 PA1 Task 5: the "inactive, no marker" branch asks the waiter's
# ``finished_run_outcome`` (spec PA4). Every tree is built by the real
# publishers (``build_run_with_failures``), and every fence is closed by the
# real closer: the finalizer's own, or a cancel that leaves ``closed_by``
# unset.
# ---------------------------------------------------------------------------


def _registered_slurm_run_with_failures(
    tmp_path: Path,
    *,
    failed_stems: Sequence[str] = ("b",),
) -> tuple[RunRegistry, RunRecord]:
    """Register a SLURM record, fenced at its generation, over a failed run.

    The tree is the one a run that ended with terminal failures leaves: no
    run proof, and, when an image verified, an aggregate proof over it.
    """
    from tests._output_layout import build_run_with_failures

    output_dir = build_run_with_failures(tmp_path, failed_stems=failed_stems)
    registry = RunRegistry()
    record = RunRecord(
        run_id=output_dir.name,
        generation=uuid4(),
        mode="slurm",
        output_dir=output_dir,
        rel_path=output_dir.name,
        status="submitting",
    )
    registry.register(record)
    assert record.generation is not None
    initialize_slurm_lifecycle(
        output_dir,
        generation=record.generation.hex,
        mode="ordinary",
    )
    _write_jobs(
        record,
        {
            "chunk-0": ("901", "chunk"),
            "finalizer": ("902", "finalizer"),
        },
    )
    return registry, record


def _close_fence_as_the_finalizer(record: RunRecord) -> None:
    """The ordinary finalizer over a run with failures: no run proof, and
    the fence closed ``closed_by: "finalizer"``, terminal-incomplete."""
    from phenotypic._cli._cli_checkpoint_handler import (
        _publish_run_completion_marker,
    )
    from phenotypic._cli._cli_slurm_lifecycle import (
        FENCE_CLOSED_BY_FINALIZER,
        load_slurm_lifecycle,
    )

    assert record.generation is not None
    assert (
        _publish_run_completion_marker(
            record.output_dir, record.generation.hex
        )
        is False
    )
    lifecycle = load_slurm_lifecycle(record.output_dir)
    assert lifecycle is not None
    assert lifecycle["active"] is False
    assert lifecycle["closed_by"] == FENCE_CLOSED_BY_FINALIZER
    assert not run_completion_marker_path(record.output_dir).exists()


def test_a_finalizer_closed_fence_with_failures_is_complete_with_failures(
    tmp_path: Path,
) -> None:
    """Spec PA4: ``COMPLETE_WITH_FAILURES`` gives the new status and its N."""
    registry, record = _registered_slurm_run_with_failures(tmp_path)
    _close_fence_as_the_finalizer(record)
    observer = _bound_observer(
        registry,
        record,
        FakeScheduler({"901": "COMPLETED", "902": "COMPLETED"}),
    )

    observer.observe_once()

    updated = registry.get(record.run_id)
    assert updated is not None
    assert (updated.status, updated.failed_images) == (
        "complete_with_failures",
        1,
    )
    # Terminal: the observer stops tracking the generation.
    assert observer.tracked_generation_counts == (0, 0)


def test_an_all_failed_finalizer_closed_fence_is_complete_with_failures(
    tmp_path: Path,
) -> None:
    """D16 on SLURM, seen live: N is every accepted image."""
    registry, record = _registered_slurm_run_with_failures(
        tmp_path, failed_stems=("a", "b")
    )
    _close_fence_as_the_finalizer(record)

    _bound_observer(
        registry,
        record,
        FakeScheduler({"901": "COMPLETED", "902": "COMPLETED"}),
    ).observe_once()

    updated = registry.get(record.run_id)
    assert updated is not None
    assert (updated.status, updated.failed_images) == (
        "complete_with_failures",
        2,
    )


def test_finalizer_closed_fence_reconciles_until_the_scheduler_job_exits(
    tmp_path: Path,
) -> None:
    registry, record = _registered_slurm_run_with_failures(tmp_path)
    _close_fence_as_the_finalizer(record)
    scheduler = FakeScheduler({"901": "COMPLETED", "902": "RUNNING"})
    observer = _bound_observer(registry, record, scheduler)

    observer.observe_once()
    draining = registry.get(record.run_id)
    assert draining is not None and draining.status == "reconciling"
    assert draining.terminal_at is None

    scheduler.states["902"] = "COMPLETED"
    observer.observe_once()
    finished = registry.get(record.run_id)
    assert finished is not None
    assert (finished.status, finished.failed_images) == ("complete_with_failures", 1)


def test_a_slurm_relaunch_that_submits_a_recompile_reads_complete_with_failures(
    tmp_path: Path,
) -> None:
    """PR A final review Minor 9 and I-3, spec §3.1 (review C4).

    Relaunching a finished SLURM run with failures and a verified image has
    nothing left to process, so the CLI submits a recompile (exit ``4``),
    whose fence is ``recompile``-mode. Its finalizer republishes the aggregate
    proof under its own generation and closes the fence
    ``closed_by: "finalizer"`` (``_cli_recompile_worker.py``); no run proof,
    since an image failed. The relaunch's record must then read
    ``complete_with_failures`` with the same N, as the first generation did.
    """
    from phenotypic._cli._cli_completion import publish_aggregate_snapshot
    from phenotypic._cli._cli_slurm_lifecycle import (
        FENCE_CLOSED_BY_FINALIZER,
        deactivate_generation,
        load_slurm_lifecycle,
    )

    registry, first = _registered_slurm_run_with_failures(tmp_path)
    _close_fence_as_the_finalizer(first)
    _bound_observer(
        registry,
        first,
        FakeScheduler({"901": "COMPLETED", "902": "COMPLETED"}),
    ).observe_once()
    landed = registry.get(first.run_id)
    assert landed is not None
    assert (landed.status, landed.failed_images) == ("complete_with_failures", 1)

    # The relaunch passes the claim gate (D10) on a new GUI generation.
    relaunch = registry.allocate(
        mode="slurm",
        output_dir=first.output_dir,
        rel_path=first.rel_path,
        command_digest="relaunch",
        status="submitting",
    )
    assert relaunch.generation is not None
    assert relaunch.generation != first.generation
    generation = relaunch.generation.hex
    initialize_slurm_lifecycle(
        relaunch.output_dir, generation=generation, mode="recompile"
    )
    _write_jobs(relaunch, {"finalizer": ("903", "finalizer")})
    # The recompile finalizer: finalize_run republishes the proof under this
    # generation, then the worker closes the fence as the finalizer.
    publish_aggregate_snapshot(
        relaunch.output_dir,
        source_work_ids=["work-a"],
        execution_epoch=generation,
    )
    deactivate_generation(
        relaunch.output_dir, generation, closed_by=FENCE_CLOSED_BY_FINALIZER
    )
    lifecycle = load_slurm_lifecycle(relaunch.output_dir)
    assert lifecycle is not None
    assert (lifecycle["mode"], lifecycle["active"]) == ("recompile", False)
    assert not run_completion_marker_path(relaunch.output_dir).exists()

    _bound_observer(
        registry, relaunch, FakeScheduler({"903": "COMPLETED"})
    ).observe_once()

    updated = registry.get(relaunch.run_id)
    assert updated is not None
    assert updated.generation == relaunch.generation
    assert (updated.status, updated.failed_images) == (
        "complete_with_failures",
        1,
    )


@pytest.mark.parametrize("failed_stems", [("b",), ("a", "b")])
def test_a_cancelled_fence_with_failures_stays_failed(
    tmp_path: Path,
    failed_stems: tuple[str, ...],
) -> None:
    """R2-M4, pinned: the live reading reports the cancel.

    A cancel closes the fence with ``closed_by`` unset, so this generation
    did not publish and ``finished_run_outcome`` is ``ENDED_UNPUBLISHED``.
    The all-failed row is the accepted disagreement: after a GUI restart the
    bare verdict reads the same tree ``complete_with_failures``
    (``test_rehydration_confirms_a_cancelled_all_failed_slurm_run``).

    The detail says so (#282 PB5, altitude A4: ``FinishedRunOutcome
    .cancelled``); it read PR A's "terminal-incomplete" text before.
    """
    import subprocess

    from phenotypic._cli._cli_slurm_lifecycle import (
        cancel_generation,
        load_slurm_lifecycle,
    )

    registry, record = _registered_slurm_run_with_failures(
        tmp_path, failed_stems=failed_stems
    )
    assert record.generation is not None
    # The real closer (review Minor 5): a cancel deactivates the fence and
    # leaves ``closed_by`` unset. ``run_command`` stands in for scancel and
    # squeue, so nothing reaches the node's scheduler.
    cancel_generation(
        record.output_dir,
        record.generation.hex,
        run_command=lambda c, **k: subprocess.CompletedProcess(c, 0, "", ""),
    )
    lifecycle = load_slurm_lifecycle(record.output_dir)
    assert lifecycle is not None
    assert lifecycle["active"] is False
    assert lifecycle.get("closed_by") is None

    _bound_observer(
        registry,
        record,
        FakeScheduler({"901": "CANCELLED", "902": "CANCELLED"}),
    ).observe_once()

    updated = registry.get(record.run_id)
    assert updated is not None
    assert (updated.status, updated.failed_images) == ("failed", None)
    assert updated.status_detail == "cancelled before it published"


def test_a_staged_terminal_incomplete_reaches_the_hook(
    tmp_path: Path,
) -> None:
    """Minor 16: the staged finalizer's close phase is not a failure phase.

    ``_cli_checkpoint_handler.py`` closes a staged run with failures through
    ``deactivate_orchestration(..., "terminal_incomplete",
    closed_by=FENCE_CLOSED_BY_FINALIZER)``. Were that phase in
    ``_STAGED_FAILURE_PHASES``, ``_staged_terminal_observation`` would return
    ``failed`` before the hook is reached.
    """
    from phenotypic._cli._cli_slurm_lifecycle import FENCE_CLOSED_BY_FINALIZER
    from phenotypic._cli._cli_staged_orchestration import (
        deactivate_orchestration,
        load_orchestration_state,
    )

    registry, record = _registered_slurm_run_with_failures(tmp_path)
    assert record.generation is not None
    atomic_write_json(
        orchestration_state_path(record.output_dir),
        {"epoch": record.generation.hex, "phase": "stage3"},
    )
    assert deactivate_orchestration(
        record.output_dir,
        "terminal_incomplete",
        closed_by=FENCE_CLOSED_BY_FINALIZER,
    )
    orchestration = load_orchestration_state(record.output_dir)
    assert orchestration is not None
    assert orchestration["phase"] == "terminal_incomplete"

    _bound_observer(
        registry,
        record,
        FakeScheduler({"901": "COMPLETED", "902": "COMPLETED"}),
    ).observe_once()

    updated = registry.get(record.run_id)
    assert updated is not None
    assert (updated.status, updated.failed_images) == (
        "complete_with_failures",
        1,
    )


def _registered_measure_resubmission(
    tmp_path: Path, *, journal_a_failure: bool
) -> tuple[RunRegistry, RunRecord]:
    """A SLURM ``--mode measure`` resubmission G over a complete forward run.

    Review I-3, rule 2. The forward run's proof was published by an earlier
    epoch (``"local"``). G's finalizer re-publishes nothing (the proof's
    digests are unchanged, so the publisher keeps the old one) and closes
    G's fence ``closed_by: "finalizer"``. So the observer sees an inactive
    fence and no marker of G's, and asks ``finished_run_outcome``: completion
    ``complete``, published by G. With *journal_a_failure*, G's measure
    worker journalled one terminal failure under G, outside the forward
    inventory: the waiter's code is 3, with no run-level N.
    """
    from phenotypic._cli._cli_checkpoint_handler import (
        _publish_run_completion_marker,
    )
    from phenotypic._cli._cli_failure_tracker import (
        MEASURE_FAILURE_STAGE,
        append_terminal_failure,
    )
    from phenotypic._cli._cli_slurm_lifecycle import (
        FENCE_CLOSED_BY_FINALIZER,
        load_slurm_lifecycle,
    )
    from tests._output_layout import build_complete_run

    output_dir = build_complete_run(tmp_path)
    registry = RunRegistry()
    record = RunRecord(
        run_id=output_dir.name,
        generation=uuid4(),
        mode="slurm",
        output_dir=output_dir,
        rel_path=output_dir.name,
        status="submitting",
    )
    registry.register(record)
    assert record.generation is not None
    generation = record.generation.hex
    initialize_slurm_lifecycle(output_dir, generation=generation, mode="measure")
    _write_jobs(
        record,
        {"chunk-0": ("901", "chunk"), "finalizer": ("902", "finalizer")},
    )
    if journal_a_failure:
        assert append_terminal_failure(
            output_dir,
            work_id="measure-work-a",
            dataset="plate",
            relative_image_path="a.tif",
            failed_stage=MEASURE_FAILURE_STAGE,
            exception=ValueError("no colonies to measure"),
            attempt_id="attempt",
            lifecycle_epoch=generation,
        )
    assert _publish_run_completion_marker(output_dir, generation) is True
    lifecycle = load_slurm_lifecycle(output_dir)
    assert lifecycle is not None
    assert lifecycle["closed_by"] == FENCE_CLOSED_BY_FINALIZER
    marker = json.loads(
        run_completion_marker_path(output_dir).read_text(encoding="utf-8")
    )
    # Not G's marker, so the observer takes the "inactive, no marker" branch.
    assert marker["generation"] != generation
    return registry, record


def test_a_finished_measure_resubmission_is_complete(tmp_path: Path) -> None:
    """Review I-3 / mutant MB: ``COMPLETE`` gives ``complete``.

    The arm was reached by no test, so mapping ``COMPLETE`` to ``failed``
    survived every observer test.
    """
    registry, record = _registered_measure_resubmission(
        tmp_path, journal_a_failure=False
    )

    _bound_observer(
        registry,
        record,
        FakeScheduler({"901": "COMPLETED", "902": "COMPLETED"}),
    ).observe_once()

    updated = registry.get(record.run_id)
    assert updated is not None
    assert (updated.status, updated.failed_images) == ("complete", None)
    assert updated.status_detail == "SLURM run finished"


def test_a_measure_resubmission_with_failures_has_no_count(
    tmp_path: Path,
) -> None:
    """Review I-3, lead's call: ``complete_with_failures`` with N unknown.

    The waiter's rule 2 carries no run-level count, so the record keeps
    ``failed_images=None`` and its detail says so in words. Before the fix
    the detail read "SLURM run finished; None images failed".
    """
    registry, record = _registered_measure_resubmission(
        tmp_path, journal_a_failure=True
    )

    _bound_observer(
        registry,
        record,
        FakeScheduler({"901": "COMPLETED", "902": "COMPLETED"}),
    ).observe_once()

    updated = registry.get(record.run_id)
    assert updated is not None
    assert (updated.status, updated.failed_images) == (
        "complete_with_failures",
        None,
    )
    assert updated.status_detail == "SLURM run finished; some images failed"


# ---------------------------------------------------------------------------
# #282 PB5 / PB3 T3: one outcome for every finished SLURM run.
#
# The observer's detail comes from ``FinishedRunOutcome`` (altitude A4):
# the fence's ``terminal_error`` for any run (D13, A4), "cancelled before it
# published" for a cancel, and for a ``--mode measure`` record the pass's own
# wording (I3). Trees are built by the real writers; only the scheduler is
# faked.
# ---------------------------------------------------------------------------


def _registered_measure_pass(
    tmp_path: Path,
    *,
    forward_failed: Sequence[str] = (),
    pass_failures: int = 0,
    close: str = "finalizer",
    terminal_error: str | None = None,
    cli_mode: str = "measure",
) -> tuple[RunRegistry, RunRecord]:
    """A SLURM pass G over a forward run, its jobs ended and its fence closed.

    *forward_failed* names the forward run's failed stems (none: a complete
    forward run). *pass_failures* journals that many ``MEASURE_FAILURE_STAGE``
    rows under G, outside the forward inventory. *close* is who closed G's
    fence: ``"finalizer"`` (``closed_by: finalizer``), ``"failed"``
    (``mark_generation_failed`` with *terminal_error*, by the finalizer when
    *close* is ``"finalizer-failed"``) or ``"cancel"`` (``cancel_generation``,
    ``closed_by`` unset).
    """
    import subprocess

    from phenotypic._cli._cli_failure_tracker import (
        MEASURE_FAILURE_STAGE,
        append_terminal_failure,
    )
    from phenotypic._cli._cli_slurm_lifecycle import (
        FENCE_CLOSED_BY_FINALIZER,
        cancel_generation,
        deactivate_generation,
        mark_generation_failed,
    )
    from tests._output_layout import build_complete_run, build_run_with_failures

    output_dir = (
        build_run_with_failures(tmp_path, failed_stems=tuple(forward_failed))
        if forward_failed
        else build_complete_run(tmp_path)
    )
    registry = RunRegistry()
    record = RunRecord(
        run_id=output_dir.name,
        generation=uuid4(),
        mode="slurm",
        output_dir=output_dir,
        rel_path=output_dir.name,
        status="submitting",
        cli_mode=cli_mode,  # type: ignore[arg-type]
    )
    registry.register(record)
    assert record.generation is not None
    generation = record.generation.hex
    initialize_slurm_lifecycle(output_dir, generation=generation, mode="measure")
    _write_jobs(
        record,
        {"chunk-0": ("951", "chunk"), "finalizer": ("952", "finalizer")},
    )
    for index in range(pass_failures):
        assert append_terminal_failure(
            output_dir,
            work_id=f"measure-work-{index}",
            dataset="plate",
            relative_image_path=f"m{index}.tif",
            failed_stage=MEASURE_FAILURE_STAGE,
            exception=ValueError("no colonies to measure"),
            attempt_id="attempt",
            lifecycle_epoch=generation,
        )
    if close == "finalizer":
        assert deactivate_generation(
            output_dir, generation, closed_by=FENCE_CLOSED_BY_FINALIZER
        )
    elif close == "finalizer-failed":
        assert mark_generation_failed(
            output_dir,
            generation,
            terminal_error or "",
            closed_by=FENCE_CLOSED_BY_FINALIZER,
        )
    elif close == "failed":
        assert mark_generation_failed(output_dir, generation, terminal_error or "")
    else:
        cancel_generation(
            output_dir,
            generation,
            run_command=lambda c, **k: subprocess.CompletedProcess(c, 0, "", ""),
        )
    return registry, record


def _observe_ended(registry: RunRegistry, record: RunRecord) -> RunRecord:
    """Observe once with every job ended; return the record."""
    _bound_observer(
        registry,
        record,
        FakeScheduler({"951": "COMPLETED", "952": "COMPLETED"}),
    ).observe_once()
    got = registry.get(record.run_id)
    assert got is not None
    return got


def _waiter_code(record: RunRecord) -> object:
    """``phenotypic-wait``'s code for the same tree and generation."""
    from phenotypic._cli._cli_wait import finished_run_outcome

    assert record.generation is not None
    return finished_run_outcome(record.output_dir, record.generation.hex).code


def test_a_clean_measure_pass_reads_measure_pass_complete(tmp_path: Path) -> None:
    from phenotypic.sdk_ import RunExitCode

    registry, record = _registered_measure_pass(tmp_path)
    got = _observe_ended(registry, record)

    assert _waiter_code(record) is RunExitCode.COMPLETE
    assert (got.status, got.failed_images) == ("complete", None)
    assert got.status_detail == "measure pass complete"


def test_a_clean_pass_over_a_forward_run_with_failures_uses_the_forward_wording(
    tmp_path: Path,
) -> None:
    """I3: no pass failure, so N is the forward run's, in its own wording."""
    from phenotypic.sdk_ import RunExitCode

    registry, record = _registered_measure_pass(
        tmp_path, forward_failed=("b", "c")
    )
    got = _observe_ended(registry, record)

    assert _waiter_code(record) is RunExitCode.COMPLETE_WITH_FAILURES
    assert (got.status, got.failed_images) == ("complete_with_failures", 2)
    detail = got.status_detail or ""
    assert "0 images failed" not in detail
    assert detail == (
        "measure pass complete; the run still has 2 failed images, which a "
        "measure pass does not retry"
    )


@pytest.mark.parametrize("forward_failed", [(), ("b",)])
def test_a_pass_with_its_own_failures_uses_the_pass_wording(
    tmp_path: Path, forward_failed: tuple[str, ...]
) -> None:
    """I3: a positive pass count is N, whatever the forward run carries."""
    from phenotypic.sdk_ import RunExitCode

    registry, record = _registered_measure_pass(
        tmp_path, forward_failed=forward_failed, pass_failures=2
    )
    got = _observe_ended(registry, record)

    assert _waiter_code(record) is RunExitCode.COMPLETE_WITH_FAILURES
    assert (got.status, got.failed_images) == ("complete_with_failures", 2)
    assert got.status_detail == (
        "2 images failed to re-measure; their previous measurements and "
        "embeddings are kept"
    )


@pytest.mark.parametrize(
    ("generation_failures", "forward_failed", "expected"),
    [
        (
            3,
            5,
            (
                3,
                "3 images failed to re-measure; their previous measurements "
                "and embeddings are kept",
            ),
        ),
        (
            0,
            5,
            (
                5,
                "measure pass complete; the run still has 5 failed images, "
                "which a measure pass does not retry",
            ),
        ),
        (
            0,
            None,
            (
                None,
                "some images failed to re-measure; their previous "
                "measurements and embeddings are kept",
            ),
        ),
    ],
)
def test_measure_failure_detail_has_both_wordings(
    generation_failures: int,
    forward_failed: int | None,
    expected: tuple[int | None, str],
) -> None:
    from phenotypic._gui.run_console._slurm_observer import (
        measure_failure_detail,
    )

    assert measure_failure_detail(generation_failures, forward_failed) == expected


def test_a_u16_leftover_is_terminal_failed_and_releases_the_output(
    tmp_path: Path,
) -> None:
    """C3, D13: a U16 fence is ``failed``, terminal, with its own reason.

    The status, the eviction and the ``allocate`` hold before the change
    (a regression pin); the detail did not: it read PR A's
    "terminal-incomplete" text, not the finalizer's ``terminal_error``.
    """
    from phenotypic._cli._cli_staged_controller import unfinished_measure_line
    from phenotypic.sdk_ import RunExitCode

    reason = unfinished_measure_line(1)
    registry, record = _registered_measure_pass(
        tmp_path, close="finalizer-failed", terminal_error=reason
    )
    observer = _bound_observer(
        registry,
        record,
        FakeScheduler({"951": "COMPLETED", "952": "COMPLETED"}),
    )
    observer.observe_once()
    got = registry.get(record.run_id)
    assert got is not None

    assert _waiter_code(record) is RunExitCode.ENDED_UNPUBLISHED
    assert got.status == "failed"
    assert got.status_detail == reason
    assert "re-run the same command" in (got.status_detail or "")
    assert observer.tracked_generation_counts == (0, 0)
    assert registry.allocate(
        mode="slurm",
        output_dir=record.output_dir,
        rel_path=record.rel_path,
        command_digest="x",
        status="submitting",
    )


def test_a_forward_chunk_submission_failure_shows_its_terminal_error(
    tmp_path: Path,
) -> None:
    """A4: a forward fence closed failed by ``mark_generation_failed`` with no
    ``closed_by`` reads as a cancel to the waiter; its reason still wins."""
    from phenotypic.sdk_ import RunExitCode

    reason = "chunk 2 submission failed; sbatch: error: QOSMaxSubmitJobPerUserLimit"
    registry, record = _registered_measure_pass(
        tmp_path, close="failed", terminal_error=reason, cli_mode="full"
    )
    got = _observe_ended(registry, record)

    assert _waiter_code(record) is RunExitCode.ENDED_UNPUBLISHED
    assert (got.status, got.status_detail) == ("failed", reason)


@pytest.mark.parametrize("cli_mode", ["measure", "full"])
def test_a_cancelled_fence_says_cancelled(tmp_path: Path, cli_mode: str) -> None:
    from phenotypic.sdk_ import RunExitCode

    registry, record = _registered_measure_pass(
        tmp_path, close="cancel", cli_mode=cli_mode
    )
    got = _observe_ended(registry, record)

    assert _waiter_code(record) is RunExitCode.ENDED_UNPUBLISHED
    assert (got.status, got.status_detail) == (
        "failed",
        "cancelled before it published",
    )


@pytest.mark.parametrize("closed_by", ["finalizer", "dispatcher"])
def test_a_process_run_the_waiter_reads_3_still_shows_its_terminal_error(
    tmp_path: Path, closed_by: str,
) -> None:
    """A4, any run: the waiter's rule 4 gives a process run ``3`` without a
    publication, so a fence its finalizer closed failed still reads
    ``complete_with_failures``; the fence's reason is the detail."""
    from phenotypic._cli._cli_slurm_lifecycle import (
        mark_generation_failed,
    )
    from phenotypic.sdk_ import RunExitCode
    from tests._output_layout import build_run_with_failures

    output_dir = build_run_with_failures(tmp_path, process_only_layer="rgb")
    registry = RunRegistry()
    record = RunRecord(
        run_id=output_dir.name,
        generation=uuid4(),
        mode="slurm",
        output_dir=output_dir,
        rel_path=output_dir.name,
        status="submitting",
    )
    registry.register(record)
    assert record.generation is not None
    initialize_slurm_lifecycle(
        output_dir, generation=record.generation.hex, mode="ordinary"
    )
    _write_jobs(
        record,
        {"chunk-0": ("951", "chunk"), "finalizer": ("952", "finalizer")},
    )
    reason = "the process finalizer could not publish its outputs"
    assert mark_generation_failed(
        output_dir,
        record.generation.hex,
        reason,
        closed_by=closed_by,
    )

    got = _observe_ended(registry, record)

    assert _waiter_code(record) is RunExitCode.COMPLETE_WITH_FAILURES
    assert (got.status, got.status_detail) == ("complete_with_failures", reason)


@pytest.mark.parametrize(
    ("first_state", "prior_cancelling", "recovered_job"),
    [
        ("COMPLETING", False, False),
        ("COMPLETING", True, False),
        ("CANCELLED", False, False),
        ("CANCELLED", False, True),
    ],
)
def test_dispatch_failure_drains_before_relaunch(
    tmp_path, monkeypatch, first_state, prior_cancelling, recovered_job
):
    from phenotypic._cli._cli_slurm_lifecycle import mark_generation_failed

    registry, record = _registered_complete_slurm_run(tmp_path)
    _write_jobs(record, {"chunk-0": ("701", "chunk")})
    scheduler = FakeScheduler({"701": first_state})
    observer = _bound_observer(registry, record, scheduler)
    query = scheduler.query
    reason = "sbatch refused the continuation"

    def close_during_query(job_ids):
        closed = mark_generation_failed(
            record.output_dir, record.generation.hex, reason, closed_by="dispatcher"
        )
        if closed and recovered_job:
            append_lifecycle_entry(
                record.output_dir, generation=record.generation.hex, token="chunk-1",
                role="chunk", status="recovered", job_id="702",
            )
        return query(job_ids)

    monkeypatch.setattr(scheduler, "query", close_during_query)
    if prior_cancelling:
        registry.compare_and_set(record.run_id, record.generation, status="cancelling")
    claim = dict(
        mode="slurm", output_dir=record.output_dir, rel_path=record.rel_path,
        command_digest="retry",
    )
    observer.observe_once()
    if first_state == "COMPLETING" or recovered_job:
        draining = registry.get(record.run_id)
        assert draining.status == "reconciling"
        assert draining.terminal_at is None
        assert reason in draining.status_detail
        with pytest.raises(RuntimeError, match="nonterminal"):
            registry.allocate(**claim)
        scheduler.states.update({"701": "CANCELLED", "702": "CANCELLED"})
        observer.observe_once()

    finished = registry.get(record.run_id)
    assert (finished.status, finished.status_detail) == ("failed", reason)
    assert finished.terminal_at is not None
    assert registry.allocate(**claim).generation != record.generation


@pytest.mark.parametrize("late_job", [False, True])
def test_dispatch_cleanup_recovers_blocked_token_after_queue_outage(tmp_path, late_job):
    import subprocess

    from phenotypic._cli._cli_slurm_lifecycle import mark_generation_failed
    from phenotypic._gui.run_console._slurm_observer import SlurmCommandScheduler

    registry, record = _registered_slurm_run(tmp_path)
    generation = record.generation.hex
    _write_jobs(record, {"chunk-0": ("701", "chunk")})
    append_lifecycle_entry(
        record.output_dir, generation=generation, token="chunk-1", role="chunk", status="blocked"
    )
    queue_available = False
    job_state = "COMPLETING"

    def scheduler_command(command, **kwargs):
        is_queue = command[0] == "squeue"
        if "--jobs" in command:
            output = f"701|CANCELLED\n702|{job_state}\n"
        elif is_queue and not queue_available:
            return subprocess.CompletedProcess(command, 1, "", "queue unavailable")
        elif is_queue and late_job:
            output = f"702|phenotypic:{generation}:chunk-1\n"
        else:
            output = ""
        return subprocess.CompletedProcess(command, 0, output, "")

    observer = _bound_observer(registry, record, SlurmCommandScheduler(run_command=scheduler_command))
    mark_generation_failed(record.output_dir, generation, "sbatch failed", closed_by="dispatcher")
    observer.observe_once()
    assert registry.get(record.run_id).status == "reconciling"
    assert read_lifecycle_ledger(record.output_dir)[-1]["status"] == "blocked"
    queue_available = True
    observer.observe_once()
    if late_job:
        assert registry.get(record.run_id).status == "reconciling"
        assert read_lifecycle_ledger(record.output_dir)[-1]["job_id"] == "702"
        job_state = "CANCELLED"
        observer.observe_once()
    else:
        assert read_lifecycle_ledger(record.output_dir)[-1]["status"] == "reconciled-no-job"
    finished = registry.get(record.run_id)
    assert (finished.status, finished.status_detail) == ("failed", "sbatch failed")


@pytest.mark.parametrize("close", ["dispatcher", "cancel"])
def test_preclose_comment_query_cannot_clear_an_intent(tmp_path, monkeypatch, close):
    from phenotypic._cli._cli_slurm_lifecycle import deactivate_generation, mark_generation_failed

    registry, record = _registered_slurm_run(tmp_path)
    generation = record.generation.hex
    _write_jobs(record, {"chunk-0": ("701", "chunk")})
    append_lifecycle_entry(
        record.output_dir, generation=generation, token="chunk-1", role="chunk", status="intent"
    )
    scheduler = FakeScheduler({"701": "CANCELLED", "702": "RUNNING"})

    if close == "cancel":
        registry.compare_and_set(record.run_id, record.generation, status="cancelling")
    draining_status = "cancelling" if close == "cancel" else "reconciling"

    def close_during_lookup(epoch, tokens):
        if close == "cancel":
            closed = deactivate_generation(record.output_dir, epoch)
        else:
            closed = mark_generation_failed(record.output_dir, epoch, "dispatch failed", closed_by="dispatcher")
        return SchedulerCommentQueryResult(
            matches={} if closed else {"chunk-1": ("702",)}, live_queue_answered=True
        )

    monkeypatch.setattr(scheduler, "find_by_comments", close_during_lookup)
    observer = _bound_observer(registry, record, scheduler)
    observer.observe_once()
    assert registry.get(record.run_id).status == draining_status
    assert read_lifecycle_ledger(record.output_dir)[-1]["status"] == "intent"
    observer.observe_once()
    assert registry.get(record.run_id).status == draining_status
    assert read_lifecycle_ledger(record.output_dir)[-1]["job_id"] == "702"
    scheduler.states["702"] = "CANCELLED"
    observer.observe_once()
    assert registry.get(record.run_id).status == ("cancelled" if close == "cancel" else "failed")


def test_overlapping_comment_lookups_keep_every_live_job(tmp_path, monkeypatch):
    from phenotypic._cli import _cli_staged_orchestration as orchestration
    from phenotypic._cli._cli_slurm_lifecycle import (
        mark_generation_failed,
        reconcile_observed_intents,
    )

    registry, record = _registered_complete_slurm_run(tmp_path)
    generation = record.generation.hex
    _write_jobs(record, {"chunk-0": ("701", "chunk")})
    append_lifecycle_entry(
        record.output_dir, generation=generation, token="chunk-1", role="chunk", status="blocked"
    )
    reason = "sbatch refused the continuation"
    mark_generation_failed(record.output_dir, generation, reason, closed_by="dispatcher")
    scheduler = FakeScheduler({"701": "CANCELLED", "702": "CANCELLED", "703": "RUNNING"})

    def overlapping_lookup(epoch, tokens):
        reconcile_observed_intents(record.output_dir, epoch, {"chunk-1": ("702",)})
        return SchedulerCommentQueryResult({"chunk-1": ("702", "703")}, live_queue_answered=True)

    monkeypatch.setattr(scheduler, "find_by_comments", overlapping_lookup)
    monkeypatch.setattr(
        orchestration, "scheduler_job_is_active", lambda job: scheduler.states[job] == "RUNNING"
    )
    observer = _bound_observer(registry, record, scheduler)
    claim = dict(
        mode="local",
        cli_mode="measure",
        output_dir=record.output_dir,
        rel_path=record.rel_path,
        command_digest="measure",
    )
    observer.observe_once()
    draining = registry.get(record.run_id)
    assert (draining.status, set(draining.scheduler_ids)) == ("reconciling", {"701", "702", "703"})
    assert reason in draining.status_detail
    with pytest.raises(RuntimeError, match="nonterminal"):
        registry.allocate(**claim)
    assert RunRegistry._foreign_run_conflict(record.output_dir, mode="local", cli_mode="measure")
    scheduler.states["703"] = "CANCELLED"
    observer.observe_once()
    finished = registry.get(record.run_id)
    assert (finished.status, finished.status_detail) == ("failed", reason)
    assert registry.allocate(**claim).generation != record.generation


@pytest.mark.parametrize("recover_in_cleanup", [True, False])
def test_cancel_recovers_empty_postclose_queue_and_releases_owner(tmp_path, recover_in_cleanup):
    import subprocess

    from phenotypic._cli._cli_slurm_lifecycle import cancel_generation
    from phenotypic._gui.run_console._slurm_observer import SlurmCommandScheduler

    registry, record = _registered_complete_slurm_run(tmp_path)
    generation = record.generation.hex
    _write_jobs(record, {"chunk-0": ("701", "chunk")})
    append_lifecycle_entry(
        record.output_dir, generation=generation, token="chunk-1", role="chunk", status="blocked"
    )
    calls = 0
    recovered = False

    def command(args, **kwargs):
        nonlocal calls
        if args[0] == "squeue" and "--jobs" not in args:
            calls += 1
            if not recovered and (calls == 1 or not recover_in_cleanup):
                return subprocess.CompletedProcess(args, 1, "", "queue unavailable")
        output = "701|CANCELLED\n" if args[0] == "sacct" and "--jobs" in args else ""
        return subprocess.CompletedProcess(args, 0, output, "")

    registry.compare_and_set(record.run_id, record.generation, status="cancelling")
    cleanup = cancel_generation(record.output_dir, generation, run_command=command)
    assert cleanup.quiescent == recover_in_cleanup
    assert cleanup.unresolved_tokens == (() if recover_in_cleanup else ("chunk-1",))
    observer = _bound_observer(registry, record, SlurmCommandScheduler(run_command=command))
    claim = dict(
        mode="slurm",
        output_dir=record.output_dir,
        rel_path=record.rel_path,
        command_digest="retry",
    )
    if not recover_in_cleanup:
        observer.observe_once()
        assert registry.get(record.run_id).status == "cancelling"
        with pytest.raises(RuntimeError, match="nonterminal"):
            registry.allocate(**claim)
    recovered = True
    observer.observe_once()
    observer.observe_once()
    assert [row["status"] for row in read_lifecycle_ledger(record.output_dir)].count(
        "reconciled-no-job"
    ) == 1
    assert registry.get(record.run_id).status == "cancelled"
    assert registry.allocate(**claim).generation != record.generation


@pytest.mark.parametrize("close", ["cancel", "dispatcher"])
@pytest.mark.parametrize("append_during", ["by_id_query", "owner_cas"])
def test_terminal_owner_rechecks_same_generation_job_evidence(
    tmp_path, monkeypatch, close, append_during
):
    from phenotypic._cli._cli_slurm_lifecycle import (
        deactivate_generation,
        lifecycle_lock_path,
        mark_generation_failed,
        reconcile_observed_intents,
    )
    from phenotypic.sdk_._file_locking import ArtifactLockTimeout, exclusive_path_lock

    registry, record = _registered_complete_slurm_run(tmp_path)
    generation = record.generation.hex
    _write_jobs(record, {"chunk-0": ("701", "chunk")})
    if close == "cancel":
        registry.compare_and_set(record.run_id, record.generation, status="cancelling")
        deactivate_generation(record.output_dir, generation)
    else:
        mark_generation_failed(record.output_dir, generation, "submit failed", closed_by=close)
    scheduler = FakeScheduler({"701": "CANCELLED", "702": "RUNNING"})
    # Probe the real interprocess lock at the two ends of the decision.
    lifecycle_lock = lifecycle_lock_path(record.output_dir)
    query = scheduler.query
    persist = registry._persist_record_locked

    def query_without_lock(job_ids):
        with exclusive_path_lock(lifecycle_lock, timeout=0):
            pass
        return query(job_ids)

    def persist_with_lock(candidate):
        if candidate.terminal_at is not None:
            with pytest.raises(ArtifactLockTimeout), exclusive_path_lock(lifecycle_lock, timeout=0):
                pass
        persist(candidate)

    monkeypatch.setattr(scheduler, "query", query_without_lock)
    monkeypatch.setattr(registry, "_persist_record_locked", persist_with_lock)
    observer = _bound_observer(registry, record, scheduler)
    target, method = (
        (scheduler, "query")
        if append_during == "by_id_query"
        else (registry, "_persist_candidate_if_current_locked")
    )
    original = getattr(target, method)

    def late_append(*args, **kwargs):
        reconcile_observed_intents(record.output_dir, generation, {"chunk-0": ("702",)})
        return original(*args, **kwargs)

    monkeypatch.setattr(target, method, late_append)
    observer.observe_once()
    assert observer.tracked_generation_counts[0] == 1
    claim = dict(
        mode="slurm",
        output_dir=record.output_dir,
        rel_path=record.rel_path,
        command_digest="retry",
    )
    with pytest.raises(RuntimeError, match="nonterminal"):
        RunRegistry().allocate(**claim)
    observer.observe_once()
    draining = registry.get(record.run_id)
    assert draining.status == ("cancelling" if close == "cancel" else "reconciling")
    assert set(draining.scheduler_ids) == {"701", "702"}
    scheduler.states["702"] = "CANCELLED"
    observer.observe_once()
    assert registry.get(record.run_id).status == ("cancelled" if close == "cancel" else "failed")
    assert RunRegistry().allocate(**claim).generation != record.generation


@pytest.mark.parametrize(
    "first_ids,terminal_id", [(("701",), "701"), (("701",), None), (("701", "702"), None)]
)
def test_terminal_row_is_interpreted_before_later_recovery(tmp_path, first_ids, terminal_id):
    from phenotypic._cli._cli_slurm_lifecycle import (
        mark_generation_failed,
        reconcile_observed_intents,
    )
    from phenotypic._cli._cli_staged_orchestration import ledgered_jobs_of_generation

    registry, record = _registered_complete_slurm_run(tmp_path)
    generation = record.generation.hex
    args = dict(generation=generation, role="chunk", token="chunk-0")
    for job_id in first_ids:
        append_lifecycle_entry(record.output_dir, **args, status="recovered", job_id=job_id)
    append_lifecycle_entry(record.output_dir, **args, status="terminal", job_id=terminal_id)
    mark_generation_failed(
        record.output_dir, generation, "dispatcher failed", closed_by="dispatcher"
    )
    reconcile_observed_intents(record.output_dir, generation, {"chunk-0": (*first_ids, "703")})
    scheduler = FakeScheduler({"703": "RUNNING"})
    observer = _bound_observer(registry, record, scheduler)
    observer.observe_once()
    assert registry.get(record.run_id).status == "reconciling"
    scheduler.states["703"] = "CANCELLED"
    observer.observe_once()
    liveness = ledgered_jobs_of_generation(
        record.output_dir, generation, is_active=lambda job: False if job == "703" else None
    )
    if len(first_ids) == 2:
        assert registry.get(record.run_id).status == "reconciling"
        assert set(liveness.unverified) == set(first_ids)
        scheduler.states.update({job: "CANCELLED" for job in first_ids})
        observer.observe_once()
    else:
        assert not liveness
    assert registry.get(record.run_id).status == "failed"


@pytest.mark.parametrize("succeeded", [False, True])
def test_finalizer_wins_after_cancel_request(tmp_path, succeeded):
    from phenotypic._cli._cli_slurm_lifecycle import deactivate_generation, mark_generation_failed
    from phenotypic.sdk_ import RunExitCode

    registry, record = _registered_complete_slurm_run(tmp_path)
    generation = record.generation.hex
    registry.compare_and_set(record.run_id, record.generation, status="cancelling")
    _write_jobs(record, {"finalizer": ("702", "finalizer")})
    reason = "finalizer could not publish"
    if succeeded:
        deactivate_generation(record.output_dir, generation, closed_by="finalizer")
    else:
        mark_generation_failed(record.output_dir, generation, reason, closed_by="finalizer")
    scheduler = FakeScheduler({"702": "RUNNING"})
    observer = _bound_observer(registry, record, scheduler)
    observer.observe_once()
    assert registry.get(record.run_id).status == "reconciling"
    if not succeeded:
        # Earlier stage failure text cannot replace the finalizer's exact error.
        atomic_write_json(
            orchestration_state_path(record.output_dir), {"epoch": generation, "phase": "failed"}
        )
    observer.observe_once()
    assert registry.get(record.run_id).status == "reconciling"
    scheduler.states["702"] = "COMPLETED" if succeeded else "FAILED"
    observer.observe_once()
    finished = registry.get(record.run_id)
    assert finished.status == ("complete" if succeeded else "failed")
    assert _waiter_code(record) == (
        RunExitCode.COMPLETE if succeeded else RunExitCode.ENDED_UNPUBLISHED
    )
    if not succeeded:
        assert finished.status_detail == reason


def test_bound_cancel_signals_job_found_in_later_poll(tmp_path):
    import subprocess

    from phenotypic._cli._cli_slurm_lifecycle import cancel_generation
    from phenotypic._gui.run_console._slurm_observer import SlurmCommandScheduler

    registry, record = _registered_complete_slurm_run(tmp_path)
    generation = record.generation.hex
    append_lifecycle_entry(
        record.output_dir, generation=generation, token="chunk-1", role="chunk", status="blocked"
    )
    visible = False
    signals = []

    def scheduler_command(command, **kwargs):
        if command[0] == "scancel":
            signals.extend(command[1:])
            output = ""
        elif "--jobs" in command:
            state = "CANCELLED" if "703" in signals else "RUNNING"
            output = f"703|{state}"
        elif command[0] == "squeue":
            if not visible:
                return subprocess.CompletedProcess(command, 1, "", "outage")
            output = f"703|phenotypic:{generation}:chunk-1" if not signals else ""
        else:
            output = ""
        return subprocess.CompletedProcess(command, 0, output, "")

    registry.compare_and_set(record.run_id, record.generation, status="cancelling")
    cleanup = cancel_generation(record.output_dir, generation, run_command=scheduler_command)
    assert cleanup.unresolved_tokens == ("chunk-1",) and not cleanup.quiescent
    visible = True
    observer = _bound_observer(
        registry, record, SlurmCommandScheduler(run_command=scheduler_command)
    )
    observer.observe_once()
    assert signals == ["703"]
    assert registry.get(record.run_id).status == "cancelling"
    assert read_lifecycle_ledger(record.output_dir)[-1]["job_id"] == "703"
    claim = dict(
        mode="slurm",
        output_dir=record.output_dir,
        rel_path=record.rel_path,
        command_digest="retry",
    )
    with pytest.raises(RuntimeError, match="nonterminal"):
        RunRegistry().allocate(**claim)
    observer.observe_once()
    assert registry.get(record.run_id).status == "cancelled"
    assert RunRegistry().allocate(**claim).generation != record.generation


def test_published_run_retains_failure_of_finalizer_job_after_drain(tmp_path):
    from phenotypic._cli._cli_slurm_lifecycle import deactivate_generation

    registry, record = _registered_complete_slurm_run(tmp_path)
    _write_jobs(record, {"chunk-0": ("701", "chunk"), "finalizer": ("702", "finalizer")})
    deactivate_generation(record.output_dir, record.generation.hex, closed_by="finalizer")
    scheduler = FakeScheduler({"701": "RUNNING", "702": "FAILED"})
    observer = _bound_observer(registry, record, scheduler)

    observer.observe_once()
    assert registry.get(record.run_id).status == "reconciling"
    scheduler.states["701"] = "COMPLETED"
    observer.observe_once()
    finished = registry.get(record.run_id)
    assert finished.status == "failed"
    assert "702=FAILED" in finished.status_detail


@pytest.mark.parametrize("mode", ["local", "validate"])
def test_relaunch_checks_job_learned_after_terminal_owner(tmp_path, monkeypatch, mode):
    from phenotypic._cli import _cli_staged_orchestration as orchestration
    from phenotypic._cli._cli_slurm_lifecycle import (
        lifecycle_lock_path,
        mark_generation_failed,
        reconcile_observed_intents,
    )
    from phenotypic.sdk_._file_locking import ArtifactLockTimeout, exclusive_path_lock

    registry, record = _registered_complete_slurm_run(tmp_path)
    generation = record.generation.hex
    _write_jobs(record, {"chunk-0": ("701", "chunk")})
    append_lifecycle_entry(
        record.output_dir, generation=generation, token="chunk-1", role="chunk", status="blocked"
    )
    mark_generation_failed(record.output_dir, generation, "submit failed", closed_by="dispatcher")
    scheduler = FakeScheduler({"701": "COMPLETED"})
    monkeypatch.setattr(
        scheduler,
        "find_by_comments",
        lambda *_: SchedulerCommentQueryResult({}, live_queue_answered=True),
    )
    _bound_observer(registry, record, scheduler).observe_once()
    terminal = registry.get(record.run_id)
    assert terminal.status == "failed" and terminal.scheduler_ids == ("701",)
    reconcile_observed_intents(record.output_dir, generation, {"chunk-1": ("702",)})
    new_registry = RunRegistry()
    claim = dict(
        mode=mode,
        output_dir=record.output_dir,
        rel_path=record.rel_path,
        command_digest="relaunch",
    )
    lock = lifecycle_lock_path(record.output_dir)
    states = {"702": True, "703": False}

    def active(job):
        with exclusive_path_lock(lock, timeout=0):
            pass
        if not states[job] and job == "702":
            reconcile_observed_intents(record.output_dir, generation, {"chunk-1": ("703",)})
        return states[job]

    monkeypatch.setattr(orchestration, "scheduler_job_is_active", active)
    with pytest.raises(RuntimeError, match="SLURM"):
        new_registry.allocate(**claim)
    states["702"] = False
    with pytest.raises(RuntimeError, match="changed"):
        new_registry.allocate(**claim)
    persist = new_registry._persist_record_locked

    def persist_under_lifecycle_lock(candidate):
        with pytest.raises(ArtifactLockTimeout), exclusive_path_lock(lock, timeout=0):
            pass
        persist(candidate)

    monkeypatch.setattr(new_registry, "_persist_record_locked", persist_under_lifecycle_lock)
    assert new_registry.allocate(**claim).generation != record.generation
