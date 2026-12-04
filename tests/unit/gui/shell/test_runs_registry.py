"""Unit tests for ``phenotypic._gui.shell._runs_registry``.

Coverage:

    * Basic CRUD: register / get / list / update_status / remove.
    * Concurrent updates serialise via the registry's :class:`threading.Lock`
      — many threads racing on ``update_status`` produce a deterministic
      final state.
    * ``rehydrate_from_sandbox`` walks a fake CLI-output layout and
      registers a record per discovered output dir.
    * Status comes from ``resolve_run_state``; mode and the SLURM job-id
      hint come from ``job_metadata.json``, with sane fallbacks.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import List
from uuid import uuid4

import pytest

import phenotypic._gui.shell._runs_registry as runs_registry_module
from phenotypic._cli._cli_update_state import append_event
from phenotypic._gui._config import DELIVERABLES_DIRNAME
from phenotypic._gui.shell._runs_registry import (
    CliMode,
    RunRecord,
    RunRegistry,
)
from phenotypic._gui.shell._sandbox import SandboxRoot
from phenotypic.sdk_ import (
    event_log_path,
    job_metadata_path,
    manifest_json_path,
    run_completion_marker_path,
    slurm_lifecycle_path,
    terminal_failures_jsonl_path,
)
from tests._output_layout import build_complete_run, build_incomplete_run


def _write_master_marker(out: Path) -> None:
    """Drop an empty ``deliverables/master_measurements.parquet`` marker.

    The shell classifier identifies a CLI output by this file (under
    ``deliverables/``) plus a root-level ``results/`` dir.
    """
    deliverables = out / DELIVERABLES_DIRNAME
    deliverables.mkdir(parents=True, exist_ok=True)
    (deliverables / "master_measurements.parquet").write_bytes(b"")


def _write_local_terminal_manifest(
    output: Path,
    *,
    start_time: float | str,
    gui_generation: object | None = None,
    is_complete: bool = True,
    completed: int = 1,
    failed: int = 0,
    total: int = 1,
    execution_mode: str = "local",
) -> None:
    """Write canonical local publication evidence for lifecycle tests."""
    path = manifest_json_path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    start_text = (
        start_time
        if isinstance(start_time, str)
        else datetime.fromtimestamp(start_time).isoformat(
            timespec="milliseconds"
        )
    )
    payload = {
        "execution_mode": execution_mode,
        "start_time": start_text,
        "is_complete": is_complete,
        "completed": completed,
        "failed": failed,
        "total_images": total,
    }
    if gui_generation is not None:
        payload["gui_record_generation"] = str(gui_generation)
    path.write_text(json.dumps(payload), encoding="utf-8")


# ---------------------------------------------------------------------------
# CRUD
# ---------------------------------------------------------------------------

def test_register_get_list_remove(tmp_path: Path) -> None:
    reg = RunRegistry()
    rec = RunRecord(
        run_id="r1",
        mode="local",
        output_dir=tmp_path / "r1",
        rel_path="r1",
    )
    reg.register(rec)
    assert reg.get("r1") is rec
    assert reg.list() == [rec]
    assert reg.remove("r1") is True
    assert reg.get("r1") is None
    assert reg.remove("r1") is False  # idempotent


def test_register_replaces_on_same_id(tmp_path: Path) -> None:
    reg = RunRegistry()
    a = RunRecord(run_id="x", mode="local", output_dir=tmp_path, rel_path="x")
    b = RunRecord(run_id="x", mode="slurm", output_dir=tmp_path, rel_path="x")
    reg.register(a)
    reg.register(b)
    assert reg.get("x") is b


def test_update_status_returns_false_for_unknown() -> None:
    reg = RunRegistry()
    assert reg.update_status("missing", "complete") is False


def test_update_pid_and_slurm_job_id(tmp_path: Path) -> None:
    reg = RunRegistry()
    reg.register(
        RunRecord(
            run_id="r", mode="local",
            output_dir=tmp_path, rel_path="r",
        )
    )
    assert reg.update_pid("r", 4242) is True
    assert reg.get("r").pid == 4242  # type: ignore[union-attr]
    assert reg.update_slurm_job_id("r", "8675309") is True
    assert reg.get("r").slurm_job_id == "8675309"  # type: ignore[union-attr]


def test_allocate_persists_durable_generation_owner(tmp_path: Path) -> None:
    reg = RunRegistry()
    output = tmp_path / "run"
    record = reg.allocate(
        mode="local",
        output_dir=output,
        rel_path="run",
        command_digest="sha256:abc",
        status="running",
    )

    owner_path = (
        output / ".phenotypic" / "progress" / "gui_launch_owner.json"
    )
    payload = json.loads(owner_path.read_text(encoding="utf-8"))
    assert payload["generation"] == str(record.generation)
    assert payload["run_id"] == "run"
    assert payload["rel_path"] == "run"
    assert payload["command_digest"] == "sha256:abc"
    assert payload["lifecycle_epoch"] == str(record.generation)
    assert payload["status"] == "running"
    assert reg.revision == 1


def test_allocate_rejects_second_nonterminal_generation(
    tmp_path: Path,
) -> None:
    reg = RunRegistry()
    output = tmp_path / "run"
    first = reg.allocate(
        mode="local",
        output_dir=output,
        rel_path="run",
        command_digest="one",
        status="running",
    )

    try:
        with pytest.raises(RuntimeError, match="nonterminal"):
            reg.allocate(
                mode="slurm",
                output_dir=output,
                rel_path="run",
                command_digest="two",
            )
    finally:
        reg.compare_and_set(
            "run",
            first.generation,  # type: ignore[arg-type]
            status="cancelled",
        )


def test_allocate_rejects_durable_owner_from_another_registry(
    tmp_path: Path,
) -> None:
    output = tmp_path / "run"
    first_registry = RunRegistry()
    first_registry.allocate(
        mode="slurm",
        output_dir=output,
        rel_path="run",
        command_digest="one",
        status="queued",
    )

    second_registry = RunRegistry()
    with pytest.raises(RuntimeError, match="durable nonterminal"):
        second_registry.allocate(
            mode="local",
            output_dir=output,
            rel_path="run",
            command_digest="two",
        )
    assert second_registry.list() == []


def test_allocate_refuses_invalid_existing_owner(tmp_path: Path) -> None:
    output = tmp_path / "run"
    owner_path = (
        output / ".phenotypic" / "progress" / "gui_launch_owner.json"
    )
    owner_path.parent.mkdir(parents=True)
    owner_path.write_text("{broken", encoding="utf-8")

    with pytest.raises(RuntimeError, match="invalid generation owner"):
        RunRegistry().allocate(
            mode="local",
            output_dir=output,
            rel_path="run",
            command_digest="digest",
        )


def test_two_registries_atomically_compete_for_one_output(
    tmp_path: Path,
) -> None:
    output = tmp_path / "run"
    registries = (RunRegistry(), RunRegistry())
    barrier = threading.Barrier(2)
    successes: list[RunRecord] = []
    failures: list[BaseException] = []
    result_lock = threading.Lock()

    def _allocate(registry: RunRegistry, digest: str) -> None:
        barrier.wait()
        try:
            record = registry.allocate(
                mode="local",
                output_dir=output,
                rel_path="run",
                command_digest=digest,
                status="running",
            )
            with result_lock:
                successes.append(record)
        except BaseException as exc:
            with result_lock:
                failures.append(exc)

    threads = [
        threading.Thread(target=_allocate, args=(registry, f"digest-{index}"))
        for index, registry in enumerate(registries)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(successes) == 1
    assert len(failures) == 1
    assert isinstance(failures[0], RuntimeError)
    payload = json.loads(
        (
            output
            / ".phenotypic"
            / "progress"
            / "gui_launch_owner.json"
        ).read_text(encoding="utf-8")
    )
    assert payload["generation"] == str(successes[0].generation)


# ---------------------------------------------------------------------------
# Claimability -- P6 Task 4
#
# One `resolve_run_state` call replaced three conflict predicates. The trees
# below are built by `tests._output_layout`'s real publishers rather than by
# hand-written JSON: the predicates these tests retired were pinned by
# hand-built `processing_state.json` fixtures carrying a `datasets.*.completed`
# shape P3 stopped writing, so those fixtures had already stopped describing
# any tree this build produces.
# ---------------------------------------------------------------------------

_RETIRED_CLAIMABILITY_MEMBERS = (
    "_processing_state_conflict",
    "_publication_evidence_conflict",
    "_orchestration_state_conflict",
    "_latest_event_states",
    "_read_status_from_manifest",
    "_string_set",
)


def test_the_retired_claimability_predicates_are_gone() -> None:
    """§11: three conflict predicates + two readers -> one resolve call.

    ``_string_set`` goes with them: it validated the
    ``datasets.*.{completed,failed}`` lists only ``_processing_state_conflict``
    read, and P3 stopped writing those keys.

    Fires if any of the six is reintroduced under its old name on the class or
    at module scope -- which is what a partial revert looks like.
    """
    for gone in _RETIRED_CLAIMABILITY_MEMBERS:
        assert not hasattr(RunRegistry, gone), gone
        assert not hasattr(runs_registry_module, gone), gone


def test_a_finished_run_can_be_claimed(tmp_path: Path) -> None:
    """A run whose proof covers its current inventory is not in anyone's way."""
    output = build_complete_run(tmp_path)

    record = RunRegistry().allocate(
        mode="local",
        output_dir=output,
        rel_path="run",
        command_digest="digest",
    )
    assert record.generation is not None


def test_an_empty_directory_can_be_claimed(tmp_path: Path) -> None:
    """The existence gate's whole job.

    ``resolve_run_state`` reports ``incomplete`` for a directory holding no
    run, which is the same verdict it reports for an unfinished one -- so a
    claimability rule reading the verdict alone would refuse every fresh
    output directory the GUI ever creates.
    """
    output = tmp_path / "fresh"
    output.mkdir()

    record = RunRegistry().allocate(
        mode="local",
        output_dir=output,
        rel_path="fresh",
        command_digest="digest",
    )
    assert record.generation is not None


def test_an_unfinished_run_refuses_the_claim(tmp_path: Path) -> None:
    """One image published, one not: launching here would overwrite it."""
    output = build_incomplete_run(tmp_path)

    with pytest.raises(
        RuntimeError, match="incompatible non-GUI processing state"
    ):
        RunRegistry().allocate(
            mode="local",
            output_dir=output,
            rel_path="run",
            command_digest="digest",
        )


# `test_a_failed_image_refuses_the_claim` lived here. It pinned that ANY
# output with a failed image refuses the claim, which #283 PA11 (D10) reverses
# for a run the verdict confirms. It is split into the claim-gate tests at the
# end of this file: `test_a_confirmed_run_with_failures_is_claimable`,
# `test_a_gui_launched_run_with_failures_is_claimable` and
# `test_a_failed_image_beside_an_unresolved_image_refuses`.


def test_a_run_in_flight_refuses_the_claim(tmp_path: Path) -> None:
    """Rule 2 of the verdict ladder, reached through claimability.

    An active SLURM lifecycle fence at or above the run's restart epoch is a
    liveness authority; launching a second run into the output it is writing
    is the thing this gate exists to prevent.
    """
    output = build_incomplete_run(tmp_path)
    slurm_lifecycle_path(output).parent.mkdir(parents=True, exist_ok=True)
    slurm_lifecycle_path(output).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "generation": "gen-1",
                "active": True,
                "restart_epoch": 0,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="non-GUI run in flight"):
        RunRegistry().allocate(
            mode="local",
            output_dir=output,
            rel_path="run",
            command_digest="digest",
        )


@pytest.mark.parametrize("active", [False, True, None])
def test_a_restored_lifecycle_allows_run_only_after_scheduler_confirms_termination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, active: bool | None
) -> None:
    from phenotypic._cli import _cli_staged_orchestration as orchestration
    from phenotypic._cli._cli_slurm_lifecycle import (
        append_lifecycle_entry,
        initialize_slurm_lifecycle,
    )

    output = build_incomplete_run(tmp_path)
    initialize_slurm_lifecycle(output, generation="gen-1", mode="ordinary")
    append_lifecycle_entry(
        output, generation="gen-1", token="array", role="array", status="submitted",
        job_id="12345",
    )
    monkeypatch.setattr(orchestration, "scheduler_job_is_active", lambda _job: active)
    before = slurm_lifecycle_path(output).read_bytes()

    conflict = RunRegistry._foreign_run_conflict(output, mode="slurm")

    assert (conflict is None) is (active is False)
    assert slurm_lifecycle_path(output).read_bytes() == before


def _dead_restored_fence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, ledgered: bool
) -> Path:
    """An incomplete run under an ``ordinary`` fence the scheduler reports ended.

    With *ledgered*, its generation has a ``submitted`` row (#282's restored
    fence); without, it has none, the state of a submitter between its fence
    and its first ``intent`` row (#281 P2 review I4).
    """
    from phenotypic._cli import _cli_staged_orchestration as orchestration
    from phenotypic._cli._cli_slurm_lifecycle import (
        append_lifecycle_entry,
        initialize_slurm_lifecycle,
    )

    output = build_incomplete_run(tmp_path)
    initialize_slurm_lifecycle(output, generation="gen-1", mode="ordinary")
    if ledgered:
        append_lifecycle_entry(
            output, generation="gen-1", token="array", role="array",
            status="submitted", job_id="12345",
        )
    monkeypatch.setattr(orchestration, "scheduler_job_is_active", lambda _job: False)
    return output


def test_an_unledgered_active_fence_refuses_the_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fence with no ledger row may belong to a submitter still writing it.

    The scheduler has nothing to report for it, so only
    ``unledgered_active_fence`` tells this state from a dead fence (merge
    review I2, mutant M7); the launched CLI would otherwise retire the fence
    under that submitter.
    """
    from phenotypic._cli._cli_staged_orchestration import (
        live_slurm_job_ids,
        unledgered_active_fence,
    )

    output = _dead_restored_fence(tmp_path, monkeypatch, ledgered=False)
    assert unledgered_active_fence(output) == "gen-1"
    assert not live_slurm_job_ids(output)
    before = slurm_lifecycle_path(output).read_bytes()

    for mode in ("local", "slurm", "validate"):
        conflict = RunRegistry._foreign_run_conflict(output, mode=mode)
        assert conflict is not None and "in flight" in conflict, mode
    assert slurm_lifecycle_path(output).read_bytes() == before


@pytest.mark.parametrize("mode", ["unknown", None])
def test_a_dead_fence_opens_the_output_only_to_a_forward_launch_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str | None
) -> None:
    """The dead-fence claim path is for a ``local``, ``slurm`` or ``validate`` launch.

    The same tree a forward launch may claim refuses any other mode, and a
    caller that names none (merge review I2, mutant M8).
    """
    output = _dead_restored_fence(tmp_path, monkeypatch, ledgered=True)
    assert RunRegistry._foreign_run_conflict(output, mode="slurm") is None

    conflict = RunRegistry._foreign_run_conflict(output, mode=mode)  # type: ignore[arg-type]

    assert conflict is not None and "in flight" in conflict


def test_a_staged_orchestration_record_alone_refuses_the_claim(
    tmp_path: Path,
) -> None:
    """The second half of the existence gate.

    A staged controller writes ``staged_orchestration.json`` before its first
    stage writes any processing state, so a claim taken in that window would
    land on top of a controller that is mid-launch. Deriving "is there a run
    here" from ``RunState.identity`` would miss it: this tree yields no
    identity at all.
    """
    output = tmp_path / "run"
    state_path = (
        output / ".phenotypic" / "progress" / "staged_orchestration.json"
    )
    state_path.parent.mkdir(parents=True)
    state_path.write_text(
        json.dumps({"epoch": "other", "phase": "stage2"}),
        encoding="utf-8",
    )

    with pytest.raises(
        RuntimeError, match="incompatible non-GUI processing state"
    ):
        RunRegistry().allocate(
            mode="slurm",
            output_dir=output,
            rel_path="run",
            command_digest="digest",
        )


def _measure_test_fence(output: Path, *, status: str | None = "submitted") -> None:
    """Publish a scheduler fence with the requested evidence for one array."""
    from phenotypic._cli._cli_slurm_lifecycle import (
        append_lifecycle_entry,
        initialize_slurm_lifecycle,
    )

    initialize_slurm_lifecycle(output, generation="gen-1", mode="ordinary")
    if status:
        append_lifecycle_entry(
            output, generation="gen-1", token="array", role="array",
            status=status, job_id="12345" if status == "submitted" else None,
        )


def _claim_measure(output: Path) -> RunRecord:
    return RunRegistry().allocate(
        mode="local", output_dir=output, rel_path=output.name,
        command_digest="measure", cli_mode="measure",
    )


def test_measure_refuses_partial_forward_output_under_a_dead_fence(
    finished_tiny_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a forward continuation may claim the one surviving store."""
    import shutil

    from phenotypic._cli import _cli_staged_orchestration as orchestration
    from phenotypic.sdk_ import (
        gui_launch_owner_path,
        image_record_path,
        master_measurements_parquet_path,
    )
    from tests._tiny_run import tree_digest

    output = finished_tiny_run
    stores = output / "results" / "ds" / "zarr"
    shutil.rmtree(stores / "plate_2.ome.zarr")
    image_record_path(output, "ds", "plate_2").unlink()
    _measure_test_fence(output)
    monkeypatch.setattr(orchestration, "scheduler_job_is_active", lambda _: False)
    surviving = stores / "plate_1.ome.zarr"
    master = master_measurements_parquet_path(output)
    before_store = tree_digest(surviving)
    before_master = master.read_bytes()
    before_fence = slurm_lifecycle_path(output).read_bytes()

    with pytest.raises(RuntimeError, match="finished forward run"):
        _claim_measure(output)

    assert not gui_launch_owner_path(output).exists()
    assert tree_digest(surviving) == before_store
    assert master.read_bytes() == before_master
    assert slurm_lifecycle_path(output).read_bytes() == before_fence
    assert RunRegistry().allocate(
        mode="local", output_dir=output, rel_path=output.name, command_digest="full",
    ).generation


@pytest.mark.parametrize("problem", [
    "live", "unverified", "unresolved", "unledgered", "replacement", "new_intent",
])
def test_measure_refuses_unconfirmed_quiescence_despite_complete_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str
) -> None:
    from phenotypic._cli import _cli_staged_orchestration as orchestration
    from phenotypic._cli._cli_slurm_lifecycle import (
        SchedulerQueryUnavailable,
        append_lifecycle_entry,
        deactivate_generation,
        initialize_slurm_lifecycle,
    )
    from phenotypic.sdk_ import gui_launch_owner_path, resolve_run_state

    output = build_complete_run(tmp_path)
    status = {"unresolved": "intent", "unledgered": None}.get(problem, "submitted")
    _measure_test_fence(output, status=status)
    assert resolve_run_state(output).completion == "complete"

    def check_job(_job: str) -> bool | None:
        if problem == "replacement":
            deactivate_generation(output, "gen-1")
            initialize_slurm_lifecycle(output, generation="gen-2", mode="ordinary")
        elif problem == "new_intent":
            append_lifecycle_entry(
                output, generation="gen-1", token="finalize",
                role="finalizer", status="intent",
            )
        return {"live": True, "unverified": None}.get(problem, False)

    def unavailable(**kwargs: object) -> None:
        raise SchedulerQueryUnavailable("unavailable")

    monkeypatch.setattr(orchestration, "scheduler_job_is_active", check_job)
    monkeypatch.setattr(orchestration, "query_scheduler_comments", unavailable)
    with pytest.raises(RuntimeError, match="scheduler|SLURM|in flight"):
        _claim_measure(output)
    assert not gui_launch_owner_path(output).exists()


@pytest.mark.parametrize("failed_image", [False, True])
def test_measure_can_claim_finished_forward_run_under_dead_fence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_image: bool
) -> None:
    from phenotypic._cli import _cli_staged_orchestration as orchestration
    from tests._output_layout import build_run_with_failures

    output = build_run_with_failures(tmp_path) if failed_image else build_complete_run(tmp_path)
    _measure_test_fence(output)
    monkeypatch.setattr(orchestration, "scheduler_job_is_active", lambda _: False)
    before = slurm_lifecycle_path(output).read_bytes()
    assert _claim_measure(output).cli_mode == "measure"
    assert slurm_lifecycle_path(output).read_bytes() == before


def test_measure_requires_a_finished_forward_run_on_empty_output(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="finished forward run"):
        _claim_measure(tmp_path / "run")


@pytest.mark.parametrize("close", ["dispatcher", "cancel", "finalizer"])
def test_measure_waits_for_jobs_to_drain_after_the_fence_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, close: str
) -> None:
    from phenotypic._cli import _cli_staged_orchestration as orchestration
    from phenotypic._cli._cli_slurm_lifecycle import (
        FENCE_CLOSED_BY_DISPATCHER,
        FENCE_CLOSED_BY_FINALIZER,
        append_lifecycle_entry,
        deactivate_generation,
        mark_generation_failed,
    )
    from phenotypic.sdk_ import gui_launch_owner_path

    output = build_complete_run(tmp_path)
    _measure_test_fence(output)
    if close == "dispatcher":
        assert mark_generation_failed(
            output, "gen-1", "submission failed", closed_by=FENCE_CLOSED_BY_DISPATCHER
        )
    else:
        reason = FENCE_CLOSED_BY_FINALIZER if close == "finalizer" else None
        assert deactivate_generation(output, "gen-1", closed_by=reason)
    append_lifecycle_entry(
        output, generation="older", token="array", role="array",
        status="submitted", job_id="67890",
    )
    before = slurm_lifecycle_path(output).read_bytes()
    scheduler: dict[str, bool | None] = {"12345": True, "67890": True}
    monkeypatch.setattr(orchestration, "scheduler_job_is_active", scheduler.__getitem__)
    for active in (True, None):
        scheduler["12345"] = active
        with pytest.raises(RuntimeError, match="SLURM"):
            _claim_measure(output)
        assert not gui_launch_owner_path(output).exists()

    scheduler["12345"] = False
    assert _claim_measure(output).cli_mode == "measure"
    assert slurm_lifecycle_path(output).read_bytes() == before


def test_measure_rechecks_the_closed_generations_ledger_before_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from phenotypic._cli import _cli_staged_orchestration as orchestration
    from phenotypic._cli._cli_slurm_lifecycle import (
        append_lifecycle_entry,
        deactivate_generation,
    )
    from phenotypic.sdk_ import gui_launch_owner_path

    output = build_complete_run(tmp_path)
    _measure_test_fence(output)
    assert deactivate_generation(output, "gen-1")

    def scheduler(_job_id: str) -> bool:
        append_lifecycle_entry(
            output, generation="gen-1", token="dispatcher", role="dispatcher",
            status="recovered", job_id="67890",
        )
        return False

    monkeypatch.setattr(orchestration, "scheduler_job_is_active", scheduler)
    with pytest.raises(RuntimeError, match="ledger changed"):
        _claim_measure(output)
    assert not gui_launch_owner_path(output).exists()


def test_measure_waits_for_every_job_recovered_for_one_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from phenotypic._cli import _cli_staged_orchestration as orchestration
    from phenotypic._cli._cli_slurm_lifecycle import (
        append_lifecycle_entry,
        deactivate_generation,
        reconcile_observed_intents,
    )

    output = build_complete_run(tmp_path)
    _measure_test_fence(output, status="intent")
    assert deactivate_generation(output, "gen-1")
    reconcile_observed_intents(output, "gen-1", {"array": ["12345", "67890"]})
    append_lifecycle_entry(
        output, generation="gen-1", token="array", role="array",
        status="terminal", job_id="67890",
    )

    scheduler = {"12345": True}
    monkeypatch.setattr(orchestration, "scheduler_job_is_active", scheduler.__getitem__)
    with pytest.raises(RuntimeError, match="SLURM"):
        _claim_measure(output)
    scheduler["12345"] = False
    assert _claim_measure(output).cli_mode == "measure"


def test_measure_keeps_the_live_gui_owner_over_a_finished_forward_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from phenotypic._cli import _cli_staged_orchestration as orchestration
    from phenotypic.sdk_ import gui_launch_owner_path

    output = build_complete_run(tmp_path)
    original = RunRegistry()
    record = original.allocate(
        mode="local", output_dir=output, rel_path="run", command_digest="full",
        status="running",
    )
    original.update_pid(record.run_id, os.getpid())
    _measure_test_fence(output)
    monkeypatch.setattr(orchestration, "scheduler_job_is_active", lambda _: False)
    owner = gui_launch_owner_path(output)
    before = owner.read_bytes()
    with pytest.raises(RuntimeError, match="nonterminal launch generation"):
        _claim_measure(output)
    assert owner.read_bytes() == before


def test_a_failed_event_in_the_log_does_not_gate_the_claim(
    tmp_path: Path,
) -> None:
    """Audit S5 / §4.2: one append-only log now has one parser.

    ``_latest_event_states`` was a **second** parser of
    ``processing_events.log``, and it differed from
    ``aggregate_state_from_events`` -- no inventory fence -- so the GUI and
    the CLI could read one file and disagree. The log is demoted here to a
    debugging artifact: nothing on this path reads it, so neither a ``failed``
    event nor a line no parser can read changes the answer.

    Fires if any replay is reintroduced: a reader would see ``b.tif`` failed
    and refuse the claim this test requires to succeed.
    """
    output = build_complete_run(tmp_path)
    append_event(event_log_path(output), "plate", "b.tif", "failed")
    with event_log_path(output).open("a", encoding="utf-8") as handle:
        handle.write("this line is not an event\n")

    record = RunRegistry().allocate(
        mode="local",
        output_dir=output,
        rel_path="run",
        command_digest="digest",
    )
    assert record.generation is not None


def test_allocate_replaces_terminal_generation(tmp_path: Path) -> None:
    reg = RunRegistry()
    output = tmp_path / "run"
    first = reg.allocate(
        mode="local",
        output_dir=output,
        rel_path="run",
        command_digest="one",
        status="complete",
    )
    second = reg.allocate(
        mode="slurm",
        output_dir=output,
        rel_path="run",
        command_digest="two",
    )
    assert second.generation != first.generation
    assert reg.get("run") is second


def test_compare_and_set_rejects_stale_generation_without_revision_bump(
    tmp_path: Path,
) -> None:
    reg = RunRegistry()
    record = reg.allocate(
        mode="local",
        output_dir=tmp_path / "run",
        rel_path="run",
        command_digest="digest",
        status="running",
    )
    revision = reg.revision
    assert (
        reg.compare_and_set(
            "run",
            uuid4(),
            status="failed",
            returncode=9,
        )
        is False
    )
    assert reg.revision == revision
    assert record.status == "running"
    assert record.returncode is None


def test_compare_and_set_updates_generalized_fields_and_aliases(
    tmp_path: Path,
) -> None:
    reg = RunRegistry()
    record = reg.allocate(
        mode="slurm",
        output_dir=tmp_path / "run",
        rel_path="run",
        command_digest="digest",
    )
    submitted = datetime.now(timezone.utc)
    log_paths = (tmp_path / "submit.log", tmp_path / "slurm.log")
    assert record.generation is not None
    assert reg.compare_and_set(
        "run",
        record.generation,
        expected_statuses={"submitting"},
        expected_record_revision=0,
        status="queued",
        scheduler_ids=("22", "11", "22"),
        primary_scheduler_id="11",
        log_paths=log_paths,
        submitted_at=submitted,
        status_detail="waiting for resources",
    )
    updated = reg.get("run")
    assert updated is not None
    assert updated is not record
    assert record.status == "submitting"
    assert record.record_revision == 0
    assert updated.status == "queued"
    assert updated.scheduler_ids == ("22", "11")
    assert updated.primary_scheduler_id == "11"
    assert updated.slurm_job_id == "11"
    assert updated.log_paths == log_paths
    assert updated.log_path == log_paths[0]
    assert updated.submitted_at == submitted
    assert updated.record_revision == 1
    assert reg.revision == 2

    payload = json.loads(
        (
            updated.output_dir
            / ".phenotypic"
            / "progress"
            / "gui_launch_owner.json"
        ).read_text(encoding="utf-8")
    )
    assert payload["scheduler_ids"] == ["22", "11"]
    assert payload["primary_scheduler_id"] == "11"
    assert payload["record_revision"] == 1


def test_compare_and_set_write_failure_publishes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reg = RunRegistry()
    record = reg.allocate(
        mode="local",
        output_dir=tmp_path / "run",
        rel_path="run",
        command_digest="digest",
        status="running",
    )
    assert record.generation is not None
    owner_path = (
        record.output_dir
        / ".phenotypic"
        / "progress"
        / "gui_launch_owner.json"
    )
    owner_before = owner_path.read_bytes()
    registry_revision = reg.revision

    def _fail_write(*_args, **_kwargs) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(
        runs_registry_module,
        "atomic_write_json",
        _fail_write,
    )
    with pytest.raises(OSError, match="disk full"):
        reg.compare_and_set(
            "run",
            record.generation,
            status="failed",
            returncode=7,
        )

    assert reg.get("run") is record
    assert record.status == "running"
    assert record.returncode is None
    assert record.record_revision == 0
    assert reg.revision == registry_revision
    assert owner_path.read_bytes() == owner_before


def test_compare_and_set_rejects_durable_revision_changed_by_other_registry(
    tmp_path: Path,
) -> None:
    output = tmp_path / "run"
    first_registry = RunRegistry()
    first = first_registry.allocate(
        mode="slurm",
        output_dir=output,
        rel_path="run",
        command_digest="digest",
        status="running",
    )
    assert first.generation is not None

    stale_registry = RunRegistry()
    stale_registry.rehydrate_from_sandbox(
        SandboxRoot.from_path(tmp_path)
    )
    stale = stale_registry.get("run")
    assert stale is not None
    assert stale.record_revision == 0

    assert first_registry.compare_and_set(
        "run",
        first.generation,
        status="complete",
    )
    assert (
        stale_registry.compare_and_set(
            "run",
            first.generation,
            status="failed",
        )
        is False
    )
    assert stale_registry.get("run") is stale
    assert stale.status == "running"
    payload = json.loads(
        (
            output
            / ".phenotypic"
            / "progress"
            / "gui_launch_owner.json"
        ).read_text(encoding="utf-8")
    )
    assert payload["status"] == "complete"
    assert payload["record_revision"] == 1


def test_compare_and_set_honors_expected_record_revision(
    tmp_path: Path,
) -> None:
    reg = RunRegistry()
    record = reg.allocate(
        mode="local",
        output_dir=tmp_path / "run",
        rel_path="run",
        command_digest="digest",
    )
    assert record.generation is not None
    assert (
        reg.compare_and_set(
            "run",
            record.generation,
            expected_record_revision=7,
            status="running",
        )
        is False
    )
    assert record.status == "submitting"
    assert record.record_revision == 0


def test_observe_local_exit_maps_nonzero_and_rejects_stale_generation(
    tmp_path: Path,
) -> None:
    reg = RunRegistry()
    record = reg.allocate(
        mode="local",
        output_dir=tmp_path / "run",
        rel_path="run",
        command_digest="digest",
        status="running",
    )
    assert record.generation is not None
    assert reg.observe_local_exit("run", uuid4(), 0) is False
    assert record.status == "running"
    assert reg.observe_local_exit("run", record.generation, 3) is True
    updated = reg.get("run")
    assert updated is not None
    assert updated.status == "failed"
    assert updated.returncode == 3
    assert updated.terminal_at is not None
    assert updated.status_detail == "local process exited with status 3"


def test_observe_validate_zero_exit_completes_without_publication(
    tmp_path: Path,
) -> None:
    """A dry-run validates configuration and intentionally publishes no output."""
    reg = RunRegistry()
    record = reg.allocate(
        mode="validate",
        output_dir=tmp_path / "validate",
        rel_path="validate",
        command_digest="digest",
        status="running",
    )
    assert record.generation is not None

    assert reg.observe_local_exit("validate", record.generation, 0)
    updated = reg.get("validate")
    assert updated is not None
    assert updated.status == "complete"
    assert updated.returncode == 0
    assert updated.status_detail is None


def test_observe_local_zero_exit_fails_without_canonical_manifest(
    tmp_path: Path,
) -> None:
    reg = RunRegistry()
    record = reg.allocate(
        mode="local",
        output_dir=tmp_path / "run",
        rel_path="run",
        command_digest="digest",
        status="running",
    )
    assert record.generation is not None

    assert reg.observe_local_exit("run", record.generation, 0)
    updated = reg.get("run")
    assert updated is not None
    assert updated.status == "failed"
    assert updated.returncode == 0
    assert "no canonical terminal publication evidence" in (
        updated.status_detail or ""
    )


def _write_local_completion_marker(output: Path, generation: object) -> None:
    """Write exact successful local generation evidence."""
    path = run_completion_marker_path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "generation": str(generation),
                "mode": "local",
                "status": "complete",
                "finalizer_succeeded": True,
            }
        ),
        encoding="utf-8",
    )


def test_observe_local_zero_exit_ignores_legacy_shadow_manifest(
    tmp_path: Path,
) -> None:
    """A legacy manifest cannot shadow missing current-generation evidence."""
    reg = RunRegistry()
    output = tmp_path / "run"
    record = reg.allocate(
        mode="local",
        output_dir=output,
        rel_path="run",
        command_digest="digest",
        status="running",
    )
    assert record.generation is not None
    legacy_path = output / "progress" / "manifest.json"
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_text(
        json.dumps(
            {
                "execution_mode": "local",
                "start_time": datetime.fromtimestamp(
                    record.started_at + 1.0
                ).isoformat(timespec="milliseconds"),
                "is_complete": True,
                "completed": 1,
                "failed": 0,
                "total_images": 1,
            }
        ),
        encoding="utf-8",
    )

    assert reg.observe_local_exit("run", record.generation, 0)
    updated = reg.get("run")
    assert updated is not None
    assert updated.status == "failed"
    assert "no canonical terminal publication evidence" in (
        updated.status_detail or ""
    )


def test_observe_local_zero_exit_rejects_incomplete_manifest(
    tmp_path: Path,
) -> None:
    reg = RunRegistry()
    output = tmp_path / "run"
    record = reg.allocate(
        mode="local",
        output_dir=output,
        rel_path="run",
        command_digest="digest",
        status="running",
    )
    assert record.generation is not None
    _write_local_terminal_manifest(
        output,
        start_time=record.started_at + 1.0,
        gui_generation=record.generation,
        is_complete=False,
        completed=0,
        total=1,
    )

    assert reg.observe_local_exit("run", record.generation, 0)
    updated = reg.get("run")
    assert updated is not None
    assert updated.status == "failed"
    assert "publication is incomplete" in (updated.status_detail or "")


def test_observe_local_zero_exit_rejects_preexisting_complete_manifest(
    tmp_path: Path,
) -> None:
    """A prior run's complete manifest cannot terminalize a new generation."""
    reg = RunRegistry()
    output = tmp_path / "run"
    prior_generation = uuid4()
    _write_local_terminal_manifest(
        output,
        start_time=datetime.now().timestamp() - 60.0,
        gui_generation=prior_generation,
    )
    _write_local_completion_marker(output, prior_generation)
    record = reg.allocate(
        mode="local",
        output_dir=output,
        rel_path="run",
        command_digest="digest",
        status="running",
    )
    assert record.generation is not None

    assert reg.observe_local_exit("run", record.generation, 0)
    updated = reg.get("run")
    assert updated is not None
    assert updated.status == "failed"
    assert "different launch generation" in (
        updated.status_detail or ""
    )


@pytest.mark.parametrize(
    "fold_timestamp",
    [
        "2025-11-02T01:30:00-07:00",
        "2025-11-02T01:30:00-08:00",
    ],
)
def test_exact_generation_evidence_is_dst_fold_independent(
    tmp_path: Path,
    fold_timestamp: str,
) -> None:
    """Both repeated wall times accept the same exact-generation contract."""
    reg = RunRegistry()
    output = tmp_path / fold_timestamp[-6:].replace(":", "")
    record = reg.allocate(
        mode="local",
        output_dir=output,
        rel_path=output.name,
        command_digest="digest",
        status="running",
    )
    assert record.generation is not None
    _write_local_terminal_manifest(
        output,
        start_time=fold_timestamp,
        gui_generation=record.generation,
    )
    _write_local_completion_marker(output, record.generation)

    assert reg.observe_local_exit(record.run_id, record.generation, 0)
    updated = reg.get(record.run_id)
    assert updated is not None
    assert updated.status == "complete"


def test_cross_timezone_future_manifest_cannot_satisfy_new_generation(
    tmp_path: Path,
) -> None:
    """A copied artifact's wall time cannot override its stale generation."""
    reg = RunRegistry()
    output = tmp_path / "run"
    prior_generation = uuid4()
    _write_local_terminal_manifest(
        output,
        start_time="2099-01-01T00:00:00+14:00",
        gui_generation=prior_generation,
    )
    _write_local_completion_marker(output, prior_generation)
    record = reg.allocate(
        mode="local",
        output_dir=output,
        rel_path="run",
        command_digest="digest",
        status="running",
    )
    assert record.generation is not None

    assert reg.observe_local_exit("run", record.generation, 0)
    updated = reg.get("run")
    assert updated is not None
    assert updated.status == "failed"
    assert "different launch generation" in (updated.status_detail or "")


def test_observe_local_zero_exit_rejects_mismatched_completion_marker(
    tmp_path: Path,
) -> None:
    reg = RunRegistry()
    output = tmp_path / "run"
    record = reg.allocate(
        mode="local",
        output_dir=output,
        rel_path="run",
        command_digest="digest",
        status="running",
    )
    assert record.generation is not None
    _write_local_terminal_manifest(
        output,
        start_time=record.started_at + 1.0,
        gui_generation=record.generation,
    )
    _write_local_completion_marker(output, uuid4())

    assert reg.observe_local_exit("run", record.generation, 0)
    updated = reg.get("run")
    assert updated is not None
    assert updated.status == "failed"
    assert "different launch generation" in (updated.status_detail or "")


def test_observe_local_zero_exit_rejects_manifest_without_exact_generation(
    tmp_path: Path,
) -> None:
    reg = RunRegistry()
    output = tmp_path / "run"
    record = reg.allocate(
        mode="local",
        output_dir=output,
        rel_path="run",
        command_digest="digest",
        status="running",
    )
    assert record.generation is not None
    _write_local_terminal_manifest(
        output,
        start_time=record.started_at + 1.0,
    )

    assert reg.observe_local_exit("run", record.generation, 0)
    updated = reg.get("run")
    assert updated is not None
    assert updated.status == "failed"
    assert updated.returncode == 0
    assert "manifest belongs to a different launch generation" in (
        updated.status_detail or ""
    )


def test_observe_local_zero_exit_accepts_matching_completion_marker(
    tmp_path: Path,
) -> None:
    reg = RunRegistry()
    output = tmp_path / "run"
    record = reg.allocate(
        mode="local",
        output_dir=output,
        rel_path="run",
        command_digest="digest",
        status="running",
    )
    assert record.generation is not None
    _write_local_terminal_manifest(
        output,
        start_time=record.started_at + 1.0,
        gui_generation=record.generation,
    )
    _write_local_completion_marker(output, record.generation)

    assert reg.observe_local_exit("run", record.generation, 0)
    updated = reg.get("run")
    assert updated is not None
    assert updated.status == "complete"
    assert updated.returncode == 0
    assert updated.status_detail is None


def test_stale_local_exit_cannot_terminalize_replacement_generation(
    tmp_path: Path,
) -> None:
    reg = RunRegistry()
    output = tmp_path / "run"
    first = reg.allocate(
        mode="local",
        output_dir=output,
        rel_path="run",
        command_digest="first",
        status="running",
    )
    assert first.generation is not None
    assert reg.compare_and_set(
        "run",
        first.generation,
        expected_statuses={"running"},
        status="failed",
    )
    replacement = reg.allocate(
        mode="local",
        output_dir=output,
        rel_path="run",
        command_digest="replacement",
        status="running",
    )
    assert replacement.generation is not None
    _write_local_terminal_manifest(
        output,
        start_time=replacement.started_at + 1.0,
        gui_generation=replacement.generation,
    )
    _write_local_completion_marker(output, replacement.generation)

    assert reg.observe_local_exit("run", first.generation, 0) is False
    current = reg.get("run")
    assert current is not None
    assert current.generation == replacement.generation
    assert current.status == "running"

    assert reg.observe_local_exit("run", replacement.generation, 0)
    completed = reg.get("run")
    assert completed is not None
    assert completed.generation == replacement.generation
    assert completed.status == "complete"


def test_observe_local_exit_preserves_cancelled_status(tmp_path: Path) -> None:
    reg = RunRegistry()
    record = reg.allocate(
        mode="local",
        output_dir=tmp_path / "run",
        rel_path="run",
        command_digest="digest",
        status="cancelled",
    )
    assert record.generation is not None
    assert reg.observe_local_exit("run", record.generation, -15)
    updated = reg.get("run")
    assert updated is not None
    assert updated.status == "cancelled"
    assert updated.returncode == -15


def test_observe_local_exit_finishes_cancelling_as_cancelled(
    tmp_path: Path,
) -> None:
    reg = RunRegistry()
    record = reg.allocate(
        mode="local",
        output_dir=tmp_path / "run",
        rel_path="run",
        command_digest="digest",
        status="cancelling",
    )
    assert record.generation is not None
    assert reg.observe_local_exit("run", record.generation, -15)
    updated = reg.get("run")
    assert updated is not None
    assert updated.status == "cancelled"
    assert updated.status_detail is None


# ---------------------------------------------------------------------------
# Concurrency
# ---------------------------------------------------------------------------

def test_concurrent_register_does_not_corrupt(tmp_path: Path) -> None:
    """Many threads racing on register produce a clean final state."""
    reg = RunRegistry()
    barrier = threading.Barrier(8)

    def _worker(i: int) -> None:
        barrier.wait()
        for j in range(20):
            run_id = f"w{i}-{j}"
            reg.register(
                RunRecord(
                    run_id=run_id,
                    mode="local",
                    output_dir=tmp_path / run_id,
                    rel_path=run_id,
                )
            )

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(reg.list()) == 8 * 20


def test_concurrent_update_status_is_serialised(tmp_path: Path) -> None:
    """Many threads racing on update_status leave the registry consistent.

    The final status is whichever update ran last, but the dict must not
    raise mid-iteration and ``list()`` must return a coherent snapshot.
    """
    reg = RunRegistry()
    reg.register(
        RunRecord(
            run_id="r", mode="local",
            output_dir=tmp_path, rel_path="r",
        )
    )
    statuses = ["running", "complete", "failed", "cancelled"]
    barrier = threading.Barrier(16)

    def _worker(s: str) -> None:
        barrier.wait()
        for _ in range(50):
            reg.update_status("r", s)

    threads = [
        threading.Thread(target=_worker, args=(statuses[i % 4],))
        for i in range(16)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    final = reg.get("r")
    assert final is not None
    assert final.status in statuses

    # Concurrent list() never raised.
    snapshots: List[int] = []
    for _ in range(20):
        snapshots.append(len(reg.list()))
    assert all(s == 1 for s in snapshots)


# ---------------------------------------------------------------------------
# O-4 -- `incomplete` is a status, and `unknown` stops meaning three things
# ---------------------------------------------------------------------------

def test_the_status_literal_and_its_frozenset_agree() -> None:
    """Two enumerations of one set, kept in step by a test rather than by care.

    ``RunStatus`` is what mypy narrows and ``_RUN_STATUSES`` is what
    ``_read_owner_record`` validates against, so a literal added to one and
    not the other produces a status the type system accepts and the reader
    silently discards -- an owner record that round-trips to ``None``.

    Derived by walking the module's AST, not by restating the members here:
    a third copy of the list would need the same test.
    """
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(runs_registry_module))
    literal: set[str] | None = None
    frozen: set[str] | None = None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and getattr(node.targets[0], "id", "") == "RunStatus"
        ):
            literal = {e.value for e in node.value.slice.elts}  # type: ignore[attr-defined]
        if (
            isinstance(node, ast.AnnAssign)
            and getattr(node.target, "id", "") == "_RUN_STATUSES"
        ):
            frozen = {e.value for e in node.value.args[0].elts}  # type: ignore[union-attr]

    assert literal is not None and frozen is not None
    assert literal == frozen, sorted(literal ^ frozen)
    assert "incomplete" in literal


def _status_collections_in_gui() -> dict[str, set[str]]:
    """Return every literal status collection under ``gui/``, keyed ``file:line``.

    An **AST walk over the package**, not a list of the copies known when this
    was written. That distinction is the whole point: the defect this guards is
    a member added to one spelling of the vocabulary and not another, and a
    hand-maintained list of spellings has exactly the same failure mode as the
    duplication it is trying to police.

    A collection counts when it is a set/frozenset/list/tuple of string
    constants that mentions ``"cancelled"`` — a token no other vocabulary in
    this package uses — and every member of which is a known run status.
    Browse's preparation states and the binding-job states also carry
    ``"cancelled"`` and are deliberately excluded by that second condition:
    they are different vocabularies that happen to share one word.
    """
    import ast
    import pathlib

    import phenotypic._gui as gui_pkg

    root = pathlib.Path(gui_pkg.__file__).parent
    known = set(runs_registry_module._RUN_STATUSES)
    found: dict[str, set[str]] = {}
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Set, ast.List, ast.Tuple)):
                continue
            values = {
                element.value
                for element in node.elts
                if isinstance(element, ast.Constant)
                and isinstance(element.value, str)
            }
            if "cancelled" not in values or not values <= known:
                continue
            found[f"{path.relative_to(root)}:{node.lineno}"] = values
    return found


def test_every_status_vocabulary_in_the_gui_agrees_with_the_registry() -> None:
    """One vocabulary, however many times it is spelled.

    ``RunStatus`` is what mypy narrows, ``_RUN_STATUSES`` is what
    ``_read_owner_record`` validates against, and **at least one more copy
    lives outside this module** and validates a persisted owner record against
    its own hand-written set. A status added to the registry and not to that
    copy is not a type error and not a crash: the outside reader classifies a
    valid status as unknown and refuses on it.

    Only collections that are *entirely* run statuses are compared, so a
    partial set — the terminal three, or ``{"cancelled", "cancelling"}`` — is
    checked for being a subset rather than for equality. The failure this
    catches is a **superset-shaped** copy that has fallen behind, which is what
    a full vocabulary restated elsewhere always eventually is.
    """
    registry = set(runs_registry_module._RUN_STATUSES)
    collections = _status_collections_in_gui()
    assert collections, "the AST walk found nothing; it has stopped measuring"

    stale = {
        where: sorted(registry - values)
        # A copy is a VOCABULARY (not a subset like the terminal three) when it
        # carries a terminal and a nonterminal status and more than half the
        # registry -- so it is trying to enumerate the whole thing.
        for where, values in collections.items()
        if len(values) > len(registry) // 2 and values != registry
    }
    assert not stale, (
        "these copies of the run-status vocabulary have fallen behind "
        f"{sorted(registry)}: {stale}"
    )


def test_every_terminal_status_set_in_the_gui_agrees() -> None:
    """The terminal three, wherever they are spelled.

    ``run_console`` restates :data:`_TERMINAL_STATUSES` twice more under its
    own name. All three agree today and all three correctly exclude
    ``incomplete`` — a run that did not finish is resumable, not an outcome —
    so nothing is broken; what this pins is that adding a terminal status later
    means finding every copy, and that the count is measured rather than
    remembered.
    """
    registry = set(runs_registry_module._TERMINAL_STATUSES)
    terminal_sets = {
        where: values
        for where, values in _status_collections_in_gui().items()
        if values == registry
    }
    assert len(terminal_sets) >= 3, sorted(terminal_sets)
    for where, values in terminal_sets.items():
        assert "incomplete" not in values, where


def test_incomplete_is_not_terminal() -> None:
    """The trap in adding this literal.

    A run that did not finish can be resumed by re-running the same command,
    so it is not an outcome. Putting it in ``_TERMINAL_STATUSES`` would make
    ``allocate`` treat an unfinished run as claimable and let a second launch
    write over it, and would stop
    ``_release_dead_owner_locked`` coercing it to ``failed`` -- so a repaired
    owner record would persist a nonterminal status and the dead end would
    survive its own repair.
    """
    assert runs_registry_module.run_status_is_nonterminal("incomplete")
    assert "incomplete" not in runs_registry_module._TERMINAL_STATUSES


def test_an_unfinished_run_reports_incomplete(tmp_path: Path) -> None:
    """O-4's second row: the system knows this run is unfinished.

    Before this, ``_rehydrated_status`` collapsed the verdict onto
    ``"unknown"`` and the row lost what ``resolve_run_state`` had just
    established -- the same badge a foreign folder gets. On this cluster
    (`DefMemPerCPU` 1 GB, `short` capped at two hours) that is the state
    users hit most.
    """
    output = build_incomplete_run(tmp_path)

    status, detail, _ = RunRegistry._rehydrated_status(output)

    assert status == "incomplete"
    assert "did not finish" in detail


def test_a_directory_with_no_run_reports_unknown(tmp_path: Path) -> None:
    """O-4's first row, and the other half of the same distinction.

    ``resolve_run_state`` answers ``incomplete`` here too -- it cannot tell a
    fresh directory from a dead run -- so a reader that took ``completion``
    alone would label every folder in a user's sandbox an unfinished run of
    ours. ``_output_holds_a_run`` is what separates them.
    """
    empty = tmp_path / "not-a-run"
    empty.mkdir()

    status, detail, _ = RunRegistry._rehydrated_status(empty)

    assert status == "unknown"
    assert "no run state" in detail


def test_the_gate_fires_on_a_staged_controller_with_no_state_yet(
    tmp_path: Path,
) -> None:
    """The second file `_output_holds_a_run` checks, and why.

    A staged controller writes `staged_orchestration.json` before its first
    stage writes any processing state. A tree in that window holds a run and
    has no state file, so a one-file gate would call it "not a run" -- the
    direction that lets a second launch land on top of a live controller.
    """
    output = tmp_path / "staged"
    state_path = (
        output / ".phenotypic" / "progress" / "staged_orchestration.json"
    )
    state_path.parent.mkdir(parents=True)
    state_path.write_text(
        json.dumps({"epoch": "e1", "phase": "stage2"}), encoding="utf-8"
    )

    assert runs_registry_module._output_holds_a_run(output) is True


def test_the_gate_does_not_fire_on_a_manifest_only_tree(
    tmp_path: Path,
) -> None:
    """§4.2, at the gate. A demoted cache is not run state.

    Fires if `manifest.json` is ever added to the gate's file set: that would
    make every pre-migration legacy tree report a verdict derived from a file
    nothing reads any more.
    """
    output = tmp_path / "legacy"
    (output / "progress").mkdir(parents=True)
    (output / "progress" / "manifest.json").write_text(
        json.dumps({"is_complete": True}), encoding="utf-8"
    )

    assert runs_registry_module._output_holds_a_run(output) is False


def test_a_rehydrated_gui_owned_run_also_reports_incomplete(
    tmp_path: Path,
) -> None:
    """O-4's SECOND collapse site, which O-4 itself does not name.

    ``_rehydrated_status`` runs only on the no-owner-record branch -- a
    CLI-launched run found by the scan. A **GUI-launched** run takes the
    other branch, which hard-coded ``"unknown"`` and never consulted the
    verdict at all. On this cluster that is the common case, so fixing only
    the first branch would have left most of the symptom standing.
    """
    # Claim FIRST, then build. `allocate` consults `_foreign_run_conflict`,
    # which refuses an output that already holds an unfinished run -- so
    # building the tree first makes this fixture unbuildable, and the claim
    # order here is also the real one: the GUI claims, then the run writes.
    source = RunRegistry()
    original = source.allocate(
        mode="local",
        output_dir=tmp_path / "run",
        rel_path="run",
        command_digest="digest",
        status="running",
    )
    assert source.compare_and_set("run", original.generation, pid=999_999)
    build_incomplete_run(tmp_path)
    _seed_discoverable(tmp_path, "run")

    restored = RunRegistry()
    restored.rehydrate_from_sandbox(SandboxRoot.from_path(tmp_path))

    record = restored.get("run")
    assert record is not None
    assert record.generation == original.generation
    assert record.status == "incomplete"
    assert record.pid is None
    # Both halves: liveness is dropped, completion is reported.
    assert "restarted" in (record.status_detail or "")
    assert "did not finish" in (record.status_detail or "")


def test_a_downgraded_owner_never_inherits_running_from_its_own_record(
    tmp_path: Path,
) -> None:
    """The circularity this branch has to refuse.

    The only liveness authority reachable for a local owner record is the pid
    in the record being downgraded, so a live pid would make the verdict read
    ``active`` and the row claim ``running`` on the strength of the very
    record whose liveness the restart invalidated -- the non-fence
    ``RunIdentity.owner_generation`` already is. Uses this process's own pid,
    which is certainly alive, so the arm is genuinely reachable.
    """
    import os

    source = RunRegistry()
    original = source.allocate(
        mode="local",
        output_dir=tmp_path / "run",
        rel_path="run",
        command_digest="digest",
        status="running",
    )
    assert source.compare_and_set("run", original.generation, pid=os.getpid())
    build_incomplete_run(tmp_path)
    _seed_discoverable(tmp_path, "run")

    restored = RunRegistry()
    restored.rehydrate_from_sandbox(SandboxRoot.from_path(tmp_path))

    record = restored.get("run")
    assert record is not None
    assert record.status != "running"
    assert record.status == "unknown"
    assert "liveness cannot be re-established" in (record.status_detail or "")

# ---------------------------------------------------------------------------
# rehydrate_from_sandbox
# ---------------------------------------------------------------------------

def _seed_discoverable(root: Path, name: str) -> Path:
    """Make ``<root>/<name>`` look like a CLI output to the sidebar classifier.

    The classifier keys on ``deliverables/master_measurements.parquet`` plus a
    root-level ``results/`` dir. Both are **created only if absent**: a tree
    built by ``build_complete_run`` already carries a real master whose digest
    the run proof binds, and stamping the empty marker over it would leave a
    fixture that is discoverable but no longer ``complete`` -- passing the
    discovery assertion while silently testing the wrong verdict.
    """
    out = root / name
    out.mkdir(parents=True, exist_ok=True)
    master = out / DELIVERABLES_DIRNAME / "master_measurements.parquet"
    if not master.exists():
        _write_master_marker(out)
    (out / "results").mkdir(exist_ok=True)
    return out


def _write_job_metadata(
    output: Path,
    *,
    execution_mode: str,
    chunk_job_ids: dict | None = None,
) -> None:
    """Write the CLI's submission record -- the mode + job-id source.

    ``job_metadata.json``, not ``manifest.json``: spec §4.2 demoted the
    dashboard manifest from evidence, and these two fields were only ever
    copied into it from here.
    """
    path = job_metadata_path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {"execution_mode": execution_mode}
    if chunk_job_ids is not None:
        payload["chunk_job_ids"] = chunk_job_ids
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_rehydrate_picks_up_cli_outputs(tmp_path: Path) -> None:
    """A finished run and an unfinished one, told apart by their proofs."""
    build_complete_run(tmp_path / "a")
    _seed_discoverable(tmp_path, "a/run")
    build_incomplete_run(tmp_path / "b")
    _seed_discoverable(tmp_path, "b/run")

    reg = RunRegistry()
    reg.rehydrate_from_sandbox(SandboxRoot.from_path(tmp_path))

    statuses = {r.run_id: r.status for r in reg.list()}
    # `incomplete`, not `unknown` (O-4): the unfinished run is a run, and the
    # badge now says so. `unknown` is reserved for a directory holding none.
    assert statuses == {"a/run": "complete", "b/run": "incomplete"}


def test_rehydrate_marks_failed_from_the_terminal_journal(
    tmp_path: Path,
) -> None:
    """§4.1's failure authority, not a manifest ``failed`` count.

    The retired reader called a run failed when ``manifest.json`` said
    ``failed > 0``. That number is a report of what a run *said* happened; the
    journal is what it *recorded*, per work id, and survives a manifest that
    was never rewritten.
    """
    output = build_incomplete_run(tmp_path / "fr")
    terminal_failures_jsonl_path(output).parent.mkdir(
        parents=True, exist_ok=True
    )
    terminal_failures_jsonl_path(output).write_text(
        json.dumps({"work_id": "work-b", "exception_type": "OSError"}) + "\n",
        encoding="utf-8",
    )
    _seed_discoverable(tmp_path, "fr/run")

    reg = RunRegistry()
    reg.rehydrate_from_sandbox(SandboxRoot.from_path(tmp_path))

    record = reg.get("fr/run")
    assert record is not None
    assert record.status == "failed"


def test_rehydrate_reports_a_live_run_as_running(tmp_path: Path) -> None:
    """The arm the manifest-count reader could not reach.

    Its own comment said progress counts cannot support a ``running`` claim
    after a GUI restart -- correct, and why it answered ``unknown`` for every
    run actually in flight. An active lifecycle fence can support that claim,
    so this row now says what is true.
    """
    output = build_incomplete_run(tmp_path / "live")
    slurm_lifecycle_path(output).parent.mkdir(parents=True, exist_ok=True)
    slurm_lifecycle_path(output).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "generation": "gen-1",
                "active": True,
                "restart_epoch": 0,
            }
        ),
        encoding="utf-8",
    )
    _seed_discoverable(tmp_path, "live/run")

    reg = RunRegistry()
    reg.rehydrate_from_sandbox(SandboxRoot.from_path(tmp_path))

    record = reg.get("live/run")
    assert record is not None
    assert record.status == "running"
    assert record.generation is None
    assert "no GUI launch generation owns it" in (record.status_detail or "")


def test_rehydrate_extracts_slurm_job_id(tmp_path: Path) -> None:
    """The array-task suffix is dropped, exactly as before: ``12345_0`` -> ``12345``."""
    output = _seed_discoverable(tmp_path, "sr")
    _write_job_metadata(
        output,
        execution_mode="slurm",
        chunk_job_ids={"0": "12345_0", "1": "12345_1"},
    )

    reg = RunRegistry()
    reg.rehydrate_from_sandbox(SandboxRoot.from_path(tmp_path))

    record = reg.get("sr")
    assert record is not None
    assert record.mode == "slurm"
    assert record.slurm_job_id == "12345"


def test_rehydrate_reads_local_mode_from_the_submission_record(
    tmp_path: Path,
) -> None:
    """A local run records its own mode; there is no job id to surface."""
    output = _seed_discoverable(tmp_path, "lr")
    _write_job_metadata(output, execution_mode="local")

    reg = RunRegistry()
    reg.rehydrate_from_sandbox(SandboxRoot.from_path(tmp_path))

    record = reg.get("lr")
    assert record is not None
    assert record.mode == "local"
    assert record.slurm_job_id is None


def test_rehydrate_unknown_without_a_submission_record(
    tmp_path: Path,
) -> None:
    """``unknown``, deliberately not ``local``.

    ``resolve_execution_mode`` coerces a missing record to ``"local"``. Doing
    that here would label every foreign folder in a user's sandbox a local run
    of ours.
    """
    _seed_discoverable(tmp_path, "nm")

    reg = RunRegistry()
    reg.rehydrate_from_sandbox(SandboxRoot.from_path(tmp_path))

    record = reg.get("nm")
    assert record is not None
    assert record.mode == "unknown"
    assert record.status == "unknown"
    # No `status_detail` assertion, deliberately. This test is about MODE --
    # its name and docstring say so -- and the detail string it used to check
    # belongs to `test_a_directory_with_no_run_reports_unknown`, which owns it.
    # Asserting a shared message from a test that is not about that message
    # couples the two, and the coupling costs a red run the next time the
    # wording legitimately improves (O-4 did exactly that).


def test_rehydrate_preserves_existing_records(tmp_path: Path) -> None:
    """A live run registered before scan must NOT be clobbered."""
    _seed_discoverable(tmp_path, "live")
    sandbox = SandboxRoot.from_path(tmp_path)
    reg = RunRegistry()
    pre = RunRecord(
        run_id="live",
        mode="local",
        output_dir=tmp_path / "live",
        rel_path="live",
        status="running",
        pid=999,
    )
    reg.register(pre)
    n = reg.rehydrate_from_sandbox(sandbox)
    assert n == 0  # didn't re-register
    assert reg.get("live") is pre  # same object


def test_rehydrate_ignores_a_corrupt_submission_record(
    tmp_path: Path,
) -> None:
    """A truncated write degrades to ``unknown`` rather than raising on boot."""
    output = _seed_discoverable(tmp_path, "broken")
    path = job_metadata_path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not valid json", encoding="utf-8")

    reg = RunRegistry()
    reg.rehydrate_from_sandbox(SandboxRoot.from_path(tmp_path))

    record = reg.get("broken")
    assert record is not None
    assert record.mode == "unknown"
    assert record.status == "unknown"


def test_rehydrate_restores_persisted_generation_and_terminal_evidence(
    tmp_path: Path,
) -> None:
    output = tmp_path / "owned"
    source = RunRegistry()
    original = source.allocate(
        mode="local",
        output_dir=output,
        rel_path="owned",
        command_digest="digest",
        status="running",
    )
    assert original.generation is not None
    assert source.compare_and_set(
        "owned",
        original.generation,
        status="complete",
        returncode=0,
        log_paths=(output / ".gui_log" / "stdout.log",),
    )

    restored = RunRegistry()
    count = restored.rehydrate_from_sandbox(
        SandboxRoot.from_path(tmp_path)
    )
    assert count == 1
    record = restored.get("owned")
    assert record is not None
    assert record.generation == original.generation
    assert record.status == "complete"
    assert record.returncode == 0
    assert record.log_path == output / ".gui_log" / "stdout.log"
    assert record.record_revision == 1


def test_rehydrate_downgrades_unobserved_local_liveness(
    tmp_path: Path,
) -> None:
    output = tmp_path / "owned"
    source = RunRegistry()
    original = source.allocate(
        mode="local",
        output_dir=output,
        rel_path="owned",
        command_digest="digest",
        status="running",
    )
    assert original.generation is not None
    assert source.compare_and_set(
        "owned",
        original.generation,
        pid=12345,
    )

    restored = RunRegistry()
    restored.rehydrate_from_sandbox(SandboxRoot.from_path(tmp_path))
    record = restored.get("owned")
    assert record is not None
    assert record.generation == original.generation
    assert record.status == "unknown"
    assert record.pid is None
    assert "restarted" in (record.status_detail or "")


def test_rehydrate_does_not_invent_a_generation(tmp_path: Path) -> None:
    """A finished run with no GUI owner record is still not GUI-owned."""
    build_complete_run(tmp_path / "hist")
    _seed_discoverable(tmp_path, "hist/run")

    restored = RunRegistry()
    restored.rehydrate_from_sandbox(SandboxRoot.from_path(tmp_path))

    record = restored.get("hist/run")
    assert record is not None
    assert record.generation is None
    assert record.status == "complete"


def test_a_complete_manifest_no_longer_terminalizes_a_run(
    tmp_path: Path,
) -> None:
    """§4.2, at its bluntest.

    ``manifest.json`` claiming ``is_complete`` over a full inventory used to be
    enough to show ``complete`` in Recent Runs. It is a cache of what a run
    reported, it is never rewritten when the tree beneath it changes, and
    nothing now reads it here: an output whose only evidence is that file
    reads ``unknown``.
    """
    output = _seed_discoverable(tmp_path, "manifest-only")
    path = manifest_json_path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "execution_mode": "local",
                "is_complete": True,
                "completed": 10,
                "failed": 0,
                "total_images": 10,
            }
        ),
        encoding="utf-8",
    )

    restored = RunRegistry()
    restored.rehydrate_from_sandbox(SandboxRoot.from_path(tmp_path))

    record = restored.get("manifest-only")
    assert record is not None
    assert record.status == "unknown"
    assert record.mode == "unknown"
    # Same as above: the subject here is the manifest demotion, which
    # `status == "unknown"` pins. The detail string has its own test.


def test_rehydrate_invalid_owner_does_not_invent_generation(
    tmp_path: Path,
) -> None:
    output = _seed_discoverable(tmp_path, "invalid-owner")
    owner_path = (
        output / ".phenotypic" / "progress" / "gui_launch_owner.json"
    )
    owner_path.parent.mkdir(parents=True, exist_ok=True)
    owner_path.write_text(
        json.dumps(
            {
                "version": 1,
                "run_id": "invalid-owner",
                "rel_path": "invalid-owner",
                "generation": "not-a-uuid",
            }
        ),
        encoding="utf-8",
    )

    restored = RunRegistry()
    restored.rehydrate_from_sandbox(SandboxRoot.from_path(tmp_path))
    record = restored.get("invalid-owner")
    assert record is not None
    assert record.generation is None


# ----------------------------------------------------------------------
# P6 Task 5 / DEFERRED D-2: a dead GUI must not own an output forever.
# ----------------------------------------------------------------------


@pytest.fixture
def dead_owner_pid(monkeypatch: pytest.MonkeyPatch) -> int:
    """Model a dead local owner without racing the host's process allocator.

    An unused real pid can become occupied before the registry probes it,
    especially when parallel test workers start subprocesses. Pin the shared
    liveness probe for this fixture's pid; other pids use the real probe.
    """
    import os

    from phenotypic.sdk_ import _run_state

    pid = os.getpid()
    real_probe = _run_state._process_is_alive
    monkeypatch.setattr(
        _run_state,
        "_process_is_alive",
        lambda candidate: False if candidate == pid else real_probe(candidate),
    )
    return pid


def _abandoned_owner(
    output: Path,
    *,
    pid: int | None,
    mode: str = "local",
    cli_mode: CliMode = "full",
) -> RunRegistry:
    """Leave a nonterminal owner record on disk, written by the real writer.

    Deliberately not hand-written JSON. ``tests/unit/sdk_/test_run_state.py``
    hand-writes this record and says so, noting that P6 Task 5 "is where this
    record's reader and writer land in one place" -- so this is that place,
    and driving ``allocate`` / ``update_pid`` / ``update_status`` is what
    makes the fixture fail if the persisted schema ever moves.
    """
    registry = RunRegistry()
    record = registry.allocate(
        mode=mode,  # type: ignore[arg-type]
        output_dir=output,
        rel_path=output.name,
        command_digest="first",
        cli_mode=cli_mode,
    )
    if pid is not None:
        assert registry.update_pid(record.run_id, pid)
    assert registry.update_status(record.run_id, "running")
    return registry


@pytest.mark.parametrize("recovery", ["startup", "release"])
@pytest.mark.parametrize(
    ("exit_code", "status", "detail"),
    [
        (None, "failed", "could not be verified"),
        (0, "complete", "measure pass complete"),
        (3, "complete_with_failures", "measure pass complete with failures"),
        (1, "failed", "measure pass exited with status 1"),
    ],
)
def test_local_measure_recovery_uses_only_its_own_exit(
    tmp_path: Path, dead_owner_pid: int, recovery: str,
    exit_code: int | None, status: str, detail: str,
) -> None:
    output = build_complete_run(tmp_path)
    source = _abandoned_owner(output, pid=dead_owner_pid, cli_mode="measure")
    original = source.list()[0]
    assert original.generation is not None
    if exit_code is not None:
        assert source.compare_and_set(
            original.run_id, original.generation, returncode=exit_code
        )

    restored = RunRegistry()
    if recovery == "startup":
        restored.rehydrate_from_sandbox(SandboxRoot.from_path(tmp_path))
        record = restored.get(original.run_id)
    else:
        with runs_registry_module.exclusive_path_lock(
            runs_registry_module._owner_lock_path(output)
        ):
            restored._assert_output_claimable_locked(output_dir=output, rel_path=output.name)
        record = restored._read_owner_record(output, output.name)
    assert record is not None
    assert record.generation == original.generation
    assert (record.status, record.returncode, record.failed_images) == (status, exit_code, None)
    assert detail in (record.status_detail or "")
    assert record.pid is None


@pytest.mark.parametrize("has_pid", [True, False], ids=["live", "unverifiable"])
def test_recovered_measure_retains_ownership_until_its_process_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_pid: bool,
) -> None:
    import os

    from phenotypic.sdk_ import _run_state, gui_launch_owner_path

    output = build_complete_run(tmp_path)
    pid = os.getpid() if has_pid else None
    source = _abandoned_owner(output, pid=pid, cli_mode="measure")
    original = source.list()[0]
    owner = gui_launch_owner_path(output)
    before = owner.read_bytes()
    restored = RunRegistry()
    restored.rehydrate_from_sandbox(SandboxRoot.from_path(tmp_path))
    record = restored.get(original.run_id)
    assert record is not None
    assert runs_registry_module.run_status_is_nonterminal(record.status)
    assert record.pid == pid
    for registry in (restored, RunRegistry()):
        with pytest.raises(RuntimeError, match="nonterminal"):
            registry.allocate(
                mode="local", output_dir=output, rel_path=output.name,
                command_digest="competitor", cli_mode="measure",
            )
    assert owner.read_bytes() == before
    if has_pid:
        monkeypatch.setattr(_run_state, "_process_is_alive", lambda _: False)
        replacement = restored.allocate(
            mode="local", output_dir=output, rel_path=output.name,
            command_digest="next", cli_mode="measure",
        )
        assert replacement.generation != original.generation


def test_rehydration_preserves_observed_terminal_measure_exit(tmp_path: Path) -> None:
    original = _observe_measure(tmp_path, how="local_exit", rc=1, detail="publication failed")
    restored = RunRegistry()
    restored.rehydrate_from_sandbox(SandboxRoot.from_path(tmp_path))
    assert restored.get(original.run_id) == original


@pytest.mark.parametrize("same_owner", [True, False], ids=["matching", "newer"])
def test_refused_measure_relaunch_publishes_only_a_matching_owner_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, same_owner: bool,
) -> None:
    import os

    from phenotypic._gui.run_console._recent_runs import scan_recent_runs
    from phenotypic.sdk_ import _run_state, image_record_path
    from tests._output_layout import FIXTURE_DATASET, FIXTURE_STEMS

    output = build_complete_run(tmp_path)
    source = _abandoned_owner(output, pid=os.getpid(), cli_mode="measure")
    original = source.list()[0]
    sandbox = SandboxRoot.from_path(tmp_path)
    restored = RunRegistry()
    assert scan_recent_runs(sandbox, registry=restored)[0].status == "unknown"
    revision = restored.revision
    if not same_owner:
        assert original.generation is not None
        assert source.observe_local_exit(original.run_id, original.generation, 1)
        _abandoned_owner(output, pid=os.getpid(), cli_mode="measure")
    image_record_path(output, FIXTURE_DATASET, FIXTURE_STEMS[1]).unlink()
    monkeypatch.setattr(_run_state, "_process_is_alive", lambda _: False)

    with pytest.raises(RuntimeError, match="finished forward run"):
        restored.allocate(
            mode="local", output_dir=output, rel_path=output.name,
            command_digest="next", cli_mode="measure",
        )

    durable = restored._read_owner_record(output, output.name)
    cached = restored.get(original.run_id)
    assert durable is not None and durable.status == "failed"
    assert cached is not None and cached.generation == original.generation
    if same_owner:
        assert cached == durable
        assert cached.pid is None
        assert "could not be verified" in (cached.status_detail or "")
        assert restored.revision > revision
        assert scan_recent_runs(sandbox, registry=restored)[0].status == "failed"
    else:
        assert durable.generation != cached.generation
        assert cached.status == "unknown"
        assert restored.revision == revision


def test_recovered_measure_claim_checks_the_current_durable_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    from phenotypic.sdk_ import _run_state, gui_launch_owner_path

    output = build_complete_run(tmp_path)
    pid = os.getpid()
    source = _abandoned_owner(output, pid=pid, cli_mode="measure")
    original = source.list()[0]
    restored = RunRegistry()
    restored.rehydrate_from_sandbox(SandboxRoot.from_path(tmp_path))

    monkeypatch.setattr(_run_state, "_process_is_alive", lambda _: False)
    # The original GUI still owns its observer until it records the exit.
    with pytest.raises(RuntimeError, match="nonterminal"):
        source.allocate(
            mode="local", output_dir=output, rel_path=output.name, command_digest="overlap"
        )
    assert original.generation is not None
    assert source.observe_local_exit(original.run_id, original.generation, 1)
    replacement = _abandoned_owner(output, pid=None, cli_mode="measure")
    owner = gui_launch_owner_path(output)
    before = owner.read_bytes()
    with pytest.raises(RuntimeError, match="durable nonterminal"):
        restored.allocate(
            mode="local", output_dir=output, rel_path=output.name, command_digest="stale"
        )
    assert replacement.list()[0].generation != original.generation
    assert owner.read_bytes() == before
    owner.unlink()
    with pytest.raises(RuntimeError, match="nonterminal"):
        restored.allocate(
            mode="local", output_dir=output, rel_path=output.name, command_digest="stale"
        )


def test_a_sigkilled_gui_does_not_lock_the_output_forever(
    tmp_path: Path,
    dead_owner_pid: int,
) -> None:
    """DEFERRED D-2 / audit S7: the permanent dead end.

    Nothing in ``src/`` ever deletes or repairs ``gui_launch_owner.json``:
    ``remove`` and ``clear`` drop the in-memory record and leave the file,
    and ``rehydrate_from_sandbox`` downgrades with ``persist=False``. So the
    record a SIGKILLed GUI leaves behind said ``running`` forever and every
    later claim was refused, with no affordance anywhere in the UI to clear
    it. The record already stored the pid; nothing read it.
    """
    output = tmp_path / "run"
    _abandoned_owner(output, pid=dead_owner_pid)

    claimed = RunRegistry().allocate(
        mode="local",
        output_dir=output,
        rel_path="run",
        command_digest="second",
    )
    assert claimed.generation is not None


def test_a_live_owner_still_refuses_the_claim(tmp_path: Path) -> None:
    """The liveness check must not become a rubber stamp.

    An owner whose process is alive still owns the output; releasing it
    would let two launches write one tree, which is the failure the refusal
    exists to prevent and is worse than the dead end it replaces.
    """
    import os

    output = tmp_path / "run"
    _abandoned_owner(output, pid=os.getpid())

    with pytest.raises(RuntimeError, match="durable nonterminal"):
        RunRegistry().allocate(
            mode="local",
            output_dir=output,
            rel_path="run",
            command_digest="second",
        )


def test_an_owner_carrying_no_pid_still_refuses_the_claim(
    tmp_path: Path,
) -> None:
    """Absence of evidence is not proof of death.

    A GUI killed between ``allocate`` and ``update_pid`` leaves a
    nonterminal record with ``pid: None``. Within one boot that is
    indistinguishable from a live owner, so it must keep refusing -- the
    repair is for records that are *provably* dead, and widening it to
    "cannot prove alive" would hand out an output someone is writing.
    """
    output = tmp_path / "run"
    _abandoned_owner(output, pid=None)

    with pytest.raises(RuntimeError, match="durable nonterminal"):
        RunRegistry().allocate(
            mode="local",
            output_dir=output,
            rel_path="run",
            command_digest="second",
        )


def test_a_slurm_owner_is_never_released_by_a_pid_probe(
    tmp_path: Path,
) -> None:
    """A scheduler job outlives the GUI that submitted it, by design.

    Its ``pid`` is legitimately ``None`` and its liveness belongs to the
    scheduler, so a pid probe can only ever be wrong about it. These are the
    same modes ``rehydrate_from_sandbox`` already excludes from its own
    downgrade.
    """
    output = tmp_path / "run"
    _abandoned_owner(output, pid=None, mode="slurm")

    with pytest.raises(RuntimeError, match="durable nonterminal"):
        RunRegistry().allocate(
            mode="local",
            output_dir=output,
            rel_path="run",
            command_digest="second",
        )


def test_a_record_predating_the_boot_is_released_without_any_pid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nothing survives a reboot, so the pid stops mattering.

    This is the only arm that can retire a record carrying no pid at all,
    which is otherwise the one hole the repair cannot close.
    """
    from dataclasses import replace

    monkeypatch.setattr(runs_registry_module, "_system_boot_time", lambda: 1.0)
    output = tmp_path / "run"
    registry = _abandoned_owner(output, pid=None)
    record = registry.list()[0]
    registry._persist_record_locked(
        replace(record, started_at=0.0, status="running", pid=None)
    )

    claimed = RunRegistry().allocate(
        mode="local",
        output_dir=output,
        rel_path="run",
        command_digest="second",
    )
    assert claimed.generation is not None


def test_releasing_a_dead_owner_reads_its_status_off_the_tree(
    tmp_path: Path,
    dead_owner_pid: int,
) -> None:
    """A GUI killed *after* its child finished owns a complete run.

    Writing ``failed`` over that would put a second wrong answer where the
    first one was. The released record therefore carries the verdict the
    output's own evidence supports, and lands terminal -- ``unknown`` is
    nonterminal by ``run_status_is_nonterminal``, so a repair that wrote it
    would leave the dead end in place under a new name.
    """
    output = build_complete_run(tmp_path)
    _abandoned_owner(output, pid=dead_owner_pid)

    registry = RunRegistry()
    registry._assert_output_claimable_locked(
        output_dir=output,
        rel_path=output.name,
    )

    released = registry._read_owner_record(output, output.name)
    assert released is not None
    assert released.status == "complete"
    assert not runs_registry_module.run_status_is_nonterminal(
        released.status
    )
    assert released.pid is None


def test_the_registry_and_the_ladder_share_one_liveness_probe(
    tmp_path: Path,
    dead_owner_pid: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two authorities for one fact is the defect this change removes.

    Spec §4.1 makes the owner record a liveness authority and P1 Task 5
    taught the Q2 ladder to believe it only while its pid is alive. A second
    probe here could disagree with the ladder about the same pid. Patching
    the ladder's probe must therefore move this verdict too -- if it does
    not, the registry grew its own.
    """
    output = tmp_path / "run"
    _abandoned_owner(output, pid=dead_owner_pid)

    monkeypatch.setattr(
        "phenotypic.sdk_._run_state._process_is_alive",
        lambda pid: True,
    )
    with pytest.raises(RuntimeError, match="durable nonterminal"):
        RunRegistry().allocate(
            mode="local",
            output_dir=output,
            rel_path="run",
            command_digest="second",
        )


# ---------------------------------------------------------------------------
# #283 PA1 T3: `complete_with_failures`, its N, rehydration and the claim gate
# ---------------------------------------------------------------------------
#
# Every tree is built by `tests._output_layout.build_run_with_failures`
# through the real publishers; the fence and restart helpers are PA1 T1's own
# (`tests/unit/sdk_/test_run_finished_with_failures.py`), imported rather than
# restated, so the trees the verdict was pinned on are the trees the gate is.


def _launch_then_build(
    tmp_path: Path, **build: object
) -> tuple[RunRegistry, RunRecord, Path]:
    """Claim the output first, then let the "run" write its tree.

    The real order -- the GUI claims, then the CLI writes -- and the only one
    in which an *unconfirmed* tree can be built under a GUI generation at all,
    because the claim gate refuses one that already exists.
    """
    from tests._output_layout import build_run_with_failures

    reg = RunRegistry()
    record = reg.allocate(
        mode="local",
        output_dir=tmp_path / "run",
        rel_path="run",
        command_digest="digest",
        status="running",
    )
    assert record.generation is not None
    output = build_run_with_failures(tmp_path, **build)  # type: ignore[arg-type]
    return reg, record, output


def _observe_exit_3(
    tmp_path: Path, **build: object
) -> tuple[RunRegistry, RunRecord, Path]:
    from phenotypic.sdk_ import RunExitCode

    reg, record, output = _launch_then_build(tmp_path, **build)
    assert record.generation is not None
    assert reg.observe_local_exit(
        record.run_id, record.generation, RunExitCode.COMPLETE_WITH_FAILURES
    )
    current = reg.get(record.run_id)
    assert current is not None
    return reg, current, output


def _drop_success_record(output: Path, stem: str) -> None:
    """Leave ``stem`` unresolved: its record gone, no failure journalled."""
    from phenotypic.sdk_ import image_record_path
    from tests._output_layout import FIXTURE_DATASET

    image_record_path(output, FIXTURE_DATASET, stem).unlink()


def _persisted_owner(output: Path) -> dict:
    from phenotypic.sdk_ import gui_launch_owner_path

    return json.loads(gui_launch_owner_path(output).read_text(encoding="utf-8"))


def test_exit_3_with_confirming_evidence_is_complete_with_failures(
    tmp_path: Path,
) -> None:
    from phenotypic._gui.shell._runs_registry import status_label

    reg, got, output = _observe_exit_3(tmp_path)  # a verified, b failed

    assert (got.status, got.failed_images) == ("complete_with_failures", 1)
    assert got.returncode == 3
    assert status_label(got.status, got.failed_images) == "complete · 1 failed"
    # Persisted beside `returncode`, so a restarted GUI reads the same N.
    assert _persisted_owner(output)["failed_images"] == 1
    restored = RunRegistry._read_owner_record(output, "run")
    assert restored is not None
    assert (restored.status, restored.failed_images) == (
        "complete_with_failures",
        1,
    )


def test_exit_3_with_an_unresolved_image_stays_failed(tmp_path: Path) -> None:
    reg, got, _ = _observe_exit_3(tmp_path, unresolved_stems=("c",))

    assert (got.status, got.failed_images) == ("failed", None)
    assert "status 3" in (got.status_detail or "")


def test_exit_3_without_an_aggregate_proof_stays_failed(
    tmp_path: Path,
) -> None:
    from phenotypic.sdk_ import (
        RunExitCode,
        aggregate_publication_marker_path,
    )

    reg, record, output = _launch_then_build(tmp_path)
    aggregate_publication_marker_path(output).unlink()
    assert record.generation is not None
    assert reg.observe_local_exit(
        record.run_id, record.generation, RunExitCode.COMPLETE_WITH_FAILURES
    )
    got = reg.get(record.run_id)
    assert got is not None
    assert (got.status, got.failed_images) == ("failed", None)
    assert "status 3" in (got.status_detail or "")


def test_exit_1_is_unchanged(tmp_path: Path) -> None:
    """A confirmed tree does not turn an ERROR exit into a finished one."""
    reg, record, _ = _launch_then_build(tmp_path)
    assert record.generation is not None
    assert reg.observe_local_exit(record.run_id, record.generation, 1)
    got = reg.get(record.run_id)
    assert got is not None
    assert (got.status, got.failed_images) == ("failed", None)
    assert got.status_detail == "local process exited with status 1"


def test_an_old_record_without_failed_images_loads(tmp_path: Path) -> None:
    """A record written before the field existed reads tolerantly as ``None``."""
    from phenotypic.sdk_ import gui_launch_owner_path

    output = tmp_path / "run"
    RunRegistry().allocate(
        mode="local",
        output_dir=output,
        rel_path="run",
        command_digest="digest",
        status="failed",
    )
    path = gui_launch_owner_path(output)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert "failed_images" in payload
    del payload["failed_images"]
    path.write_text(json.dumps(payload), encoding="utf-8")

    restored = RunRegistry._read_owner_record(output, "run")
    assert restored is not None
    assert restored.status == "failed"
    assert restored.failed_images is None


@pytest.mark.parametrize("via", ["compare_and_set", "observe_local_exit_0"])
def test_n_never_survives_a_status_change_on_one_record(
    tmp_path: Path, via: str
) -> None:
    """Review Focus 4 / plan review I10: a retry that fixes every image.

    The SAME record moves from ``complete_with_failures`` to ``complete``,
    once through the CAS the SLURM observer uses and once through the local
    exit observer; neither may carry the old N into the new status.
    """
    reg, record, output = _observe_exit_3(tmp_path)
    assert record.failed_images == 1
    assert record.generation is not None
    if via == "compare_and_set":
        assert reg.compare_and_set(
            record.run_id, record.generation, status="complete"
        )
    else:
        # `--retry-failures` verifies `b`, the last failed image, and
        # re-finalizes over both: the exit-0 arm needs every accepted image
        # succeeded under a current aggregate, plus this generation's
        # completion marker (the existing tests' hand-written one, :771).
        from phenotypic._cli._cli_completion import publish_aggregate_snapshot
        from tests._output_layout import (
            FIXTURE_DATASET,
            _fixture_measurements_frame,
            publish_verified_image,
            write_master,
            write_measurements_mirror,
        )

        publish_verified_image(output, "b")
        frame = _fixture_measurements_frame(
            {FIXTURE_DATASET: {"a.tif": "work-a", "b.tif": "work-b"}}
        )
        write_master(output, frame)
        write_measurements_mirror(output, frame)
        publish_aggregate_snapshot(
            output, source_work_ids=["work-a", "work-b"]
        )
        _write_local_completion_marker(output, record.generation)
        assert reg.observe_local_exit(record.run_id, record.generation, 0)

    got = reg.get(record.run_id)
    assert got is not None
    assert (got.status, got.failed_images) == ("complete", None)
    assert _persisted_owner(output)["failed_images"] is None


def test_a_retry_that_fixes_every_image_clears_failed_images(
    tmp_path: Path,
) -> None:
    """Review Focus 4 end to end: the badge text follows the status."""
    from phenotypic._gui.shell._runs_registry import status_label

    reg, record, _ = _observe_exit_3(tmp_path)
    assert record.generation is not None
    assert reg.compare_and_set(
        record.run_id, record.generation, status="complete"
    )
    got = reg.get(record.run_id)
    assert got is not None
    assert got.failed_images is None
    assert status_label(got.status, got.failed_images) == "complete"


def test_a_relaunch_that_fixes_the_last_image_reads_complete_everywhere(
    tmp_path: Path,
) -> None:
    """Review Focus 4 as a flow (PR A final review Minor 9).

    A confirmed ``complete_with_failures`` output is claimed by a **new**
    generation (D10); the relaunch (``--retry-failures``) verifies the image
    that failed, re-finalizes over both images and publishes the run proof;
    its clean exit ``0`` then lands as ``complete`` with no N, Recent Runs
    reads ``complete``, and the viewer's badge reads ``Current``.
    """
    import polars as pl

    from phenotypic._cli._cli_completion import (
        publish_aggregate_snapshot,
        publish_run_completion_evidence,
    )
    from phenotypic._gui._snapshot_status import snapshot_refresh_status
    from phenotypic._gui.results_viewer._output_root import OutputRoot
    from phenotypic._gui.shell._runs_registry import status_label
    from phenotypic.sdk_ import resolve_run_state
    from tests._output_layout import (
        FIXTURE_DATASET,
        _fixture_measurements_frame,
        publish_verified_image,
        write_master,
        write_measurements_mirror,
    )

    reg, first, output = _observe_exit_3(tmp_path, viewer_bindable=True)
    assert (first.status, first.failed_images) == ("complete_with_failures", 1)

    relaunch = reg.allocate(
        mode="local",
        output_dir=output,
        rel_path="run",
        command_digest="retry-failures",
        status="running",
    )
    assert relaunch.generation is not None
    assert relaunch.generation != first.generation

    # The relaunch verifies b and re-finalizes over a and b.
    publish_verified_image(output, "b")
    work_ids = {"a.tif": "work-a", "b.tif": "work-b"}
    frame = _fixture_measurements_frame(
        {FIXTURE_DATASET: work_ids}, viewer_bindable=True
    )
    assert isinstance(frame, pl.DataFrame)
    write_master(output, frame)
    write_measurements_mirror(output, frame)
    publish_aggregate_snapshot(output, source_work_ids=list(work_ids.values()))
    publish_run_completion_evidence(output, execution_epoch="local")
    assert resolve_run_state(output, depth="deep").completion == "complete"

    assert reg.observe_local_exit(relaunch.run_id, relaunch.generation, 0)
    got = reg.get(relaunch.run_id)
    assert got is not None
    assert got.generation == relaunch.generation
    assert (got.status, got.failed_images) == ("complete", None)
    assert status_label(got.status, got.failed_images) == "complete"
    assert _persisted_owner(output)["failed_images"] is None

    root = OutputRoot.discover(output, cache_root=tmp_path / "viewer-cache")
    assert snapshot_refresh_status(root, refresh_supported=True)[0] == "Current"


def test_update_status_also_drops_n(tmp_path: Path) -> None:
    """The legacy unguarded accessor keeps the same invariant as the CAS."""
    reg, record, _ = _observe_exit_3(tmp_path)
    assert record.failed_images == 1
    assert reg.update_status(record.run_id, "complete")
    got = reg.get(record.run_id)
    assert got is not None
    assert (got.status, got.failed_images) == ("complete", None)


def test_compare_and_set_carries_n_with_the_new_status(tmp_path: Path) -> None:
    """The observer's slot for N (plan review I2)."""
    reg = RunRegistry()
    record = reg.allocate(
        mode="slurm",
        output_dir=tmp_path / "run",
        rel_path="run",
        command_digest="digest",
        status="running",
    )
    assert record.generation is not None
    assert reg.compare_and_set(
        "run",
        record.generation,
        status="complete_with_failures",
        failed_images=4,
    )
    got = reg.get("run")
    assert got is not None
    assert (got.status, got.failed_images) == ("complete_with_failures", 4)
    assert _persisted_owner(tmp_path / "run")["failed_images"] == 4


def test_rehydration_reads_a_cli_run_with_failures(tmp_path: Path) -> None:
    """I3: a CLI-launched run, found by the boot scan, keeps its N."""
    from tests._output_layout import build_run_with_failures

    output = build_run_with_failures(tmp_path)
    status, _detail, failed = RunRegistry._rehydrated_status(output)
    assert (status, failed) == ("complete_with_failures", 1)

    _seed_discoverable(tmp_path, "run")
    reg = RunRegistry()
    reg.rehydrate_from_sandbox(SandboxRoot.from_path(tmp_path))
    record = reg.get("run")
    assert record is not None
    assert (record.status, record.failed_images) == (
        "complete_with_failures",
        1,
    )


def test_rehydration_downgrade_of_a_gui_owned_run_keeps_n(
    tmp_path: Path,
) -> None:
    """The owner-record arm of ``rehydrate_from_sandbox`` persists N too."""
    reg, record, output = _launch_then_build(tmp_path)
    assert record.generation is not None
    assert reg.compare_and_set("run", record.generation, pid=999_999)
    _seed_discoverable(tmp_path, "run")

    restored = RunRegistry()
    restored.rehydrate_from_sandbox(SandboxRoot.from_path(tmp_path))
    got = restored.get("run")
    assert got is not None
    assert got.generation == record.generation
    assert (got.status, got.failed_images) == ("complete_with_failures", 1)


def test_a_dead_owner_release_keeps_n(
    tmp_path: Path, dead_owner_pid: int
) -> None:
    """I3: the released owner record is the verdict, N included."""
    from tests._output_layout import build_run_with_failures

    output = build_run_with_failures(tmp_path)
    _abandoned_owner(output, pid=dead_owner_pid)

    registry = RunRegistry()
    registry._assert_output_claimable_locked(
        output_dir=output, rel_path=output.name
    )

    persisted = _persisted_owner(output)
    assert persisted["status"] == "complete_with_failures"
    assert persisted["failed_images"] == 1


def test_an_all_failed_cli_run_is_claimable_for_retry_failures(
    tmp_path: Path,
) -> None:
    """D16 / Review Focus 1: every image failed, nothing was published."""
    from tests._output_layout import build_run_with_failures

    output = build_run_with_failures(tmp_path, failed_stems=("a", "b"))
    assert RunRegistry._foreign_run_conflict(output) is None


def test_a_cancelled_slurm_then_local_all_failed_run_is_claimable(
    tmp_path: Path,
) -> None:
    """R3-I1: an earlier generation's cancelled fence does not veto it."""
    from tests._output_layout import build_run_with_failures
    from tests.unit.sdk_.test_run_finished_with_failures import (
        close_fence,
        continue_locally_all_failed,
    )

    output = build_run_with_failures(tmp_path, failed_stems=("a", "b"))
    close_fence(output, how="cancelled")
    continue_locally_all_failed(output)
    assert RunRegistry._foreign_run_conflict(output) is None


def test_an_all_failed_restart_beside_an_old_master_names_the_real_remedy(
    tmp_path: Path,
) -> None:
    """R3-I2: "re-run it from the CLI" would send the user round a no-op."""
    from tests._output_layout import build_run_with_failures
    from tests.unit.sdk_.test_run_finished_with_failures import (
        restart_and_fail_everything,
    )

    output = build_run_with_failures(tmp_path)
    restart_and_fail_everything(output)

    msg = RunRegistry._foreign_run_conflict(output)
    assert msg is not None
    assert "2 failed image(s) and a master from an earlier run" in msg
    assert "--retry-failures from the CLI until an image verifies" in msg
    assert "--overwrite" in msg
    assert "re-run it from the CLI or wait" not in msg


def test_rehydration_confirms_a_cancelled_all_failed_slurm_run(
    tmp_path: Path,
) -> None:
    """R2-M4, accepted: the bare verdict reads no fence. Twin: T5's observer
    test, which reads ``failed`` for the same tree through the waiter."""
    from tests._output_layout import build_run_with_failures
    from tests.unit.sdk_.test_run_finished_with_failures import close_fence

    output = build_run_with_failures(tmp_path, failed_stems=("a", "b"))
    close_fence(output, how="cancelled")
    status, _detail, failed = RunRegistry._rehydrated_status(output)
    assert (status, failed) == ("complete_with_failures", 2)


@pytest.mark.parametrize("status", sorted(runs_registry_module._RUN_STATUSES))
def test_recent_runs_renders_every_status(status: str) -> None:
    """Spec R2 / Minor 6: every status renders, with its own class and text."""
    from phenotypic._gui.run_console._layout import render_recents_table
    from phenotypic._gui.run_console._recent_runs import RecentRunRow

    row = RecentRunRow(
        rel_path="r",
        status=status,  # type: ignore[arg-type]
        has_dashboard=False,
        last_modified_seconds=0.0,
        mode="local",
        failed_images=1 if status == "complete_with_failures" else None,
    )
    (tr,) = render_recents_table([row])
    cell = tr.children[2]
    assert f"run-console-recents-status-{status}" in cell.className
    assert isinstance(cell.children, str)
    assert "None" not in cell.children
    expected = (
        "complete · 1 failed" if status == "complete_with_failures" else status
    )
    assert cell.children == expected


def test_recent_runs_renders_an_unknown_count_without_a_number() -> None:
    """Review I-3: a SLURM run that exits 3 with no run-level N.

    A rule-2 ``--mode measure`` resubmission or a rule-4 process run is
    recorded ``complete_with_failures`` with ``failed_images=None``; the cell
    says so in words and never prints ``None``.
    """
    from phenotypic._gui.run_console._layout import render_recents_table
    from phenotypic._gui.run_console._recent_runs import RecentRunRow

    row = RecentRunRow(
        rel_path="r",
        status="complete_with_failures",
        has_dashboard=False,
        last_modified_seconds=0.0,
        mode="slurm",
        failed_images=None,
    )
    (tr,) = render_recents_table([row])
    cell = tr.children[2]
    assert cell.children == "complete · some images failed"
    assert "None" not in cell.children


@pytest.mark.parametrize(
    ("failed_images", "expected"),
    [
        (3, "complete · 3 failed"),
        (None, "complete · some images failed"),
    ],
)
def test_status_label_is_total_over_the_count(
    failed_images: int | None, expected: str
) -> None:
    """Review I-3 / probe P2: ``None`` used to read "complete · None failed"."""
    from phenotypic._gui.shell._runs_registry import status_label

    assert status_label("complete_with_failures", failed_images) == expected


def test_the_new_status_has_its_own_colour() -> None:
    """Spec PA4 [call]: orange, shared with ``incomplete``/``cancelled``."""
    import re

    import phenotypic._gui.run_console as run_console_pkg

    css = (
        Path(run_console_pkg.__file__).parent / "_assets" / "run_console.css"
    ).read_text(encoding="utf-8")
    rule = re.search(
        r"\.run-console-recents-status-complete_with_failures\s*\{([^}]*)\}",
        css,
    )
    assert rule is not None
    assert "var(--oi-orange-text)" in rule.group(1)


def test_a_confirmed_run_with_failures_is_claimable(tmp_path: Path) -> None:
    """D10, CLI-launched: no owner record, a confirmed verdict."""
    from tests._output_layout import build_run_with_failures

    output = build_run_with_failures(tmp_path)
    assert RunRegistry._foreign_run_conflict(output) is None
    record = RunRegistry().allocate(
        mode="local",
        output_dir=output,
        rel_path="run",
        command_digest="digest",
    )
    assert record.generation is not None


def test_a_gui_launched_run_with_failures_is_claimable(tmp_path: Path) -> None:
    """D10, GUI-launched: a terminal owner record, then the gate."""
    reg, record, output = _observe_exit_3(tmp_path)
    assert record.status == "complete_with_failures"

    relaunch = reg.allocate(
        mode="local",
        output_dir=output,
        rel_path="run",
        command_digest="x",
        status="queued",
    )
    assert relaunch.generation not in (None, record.generation)


def test_a_failed_image_beside_an_unresolved_image_refuses(
    tmp_path: Path,
) -> None:
    """An unfinished run: a new launch would mix with it (PA11 table, N7)."""
    from tests._output_layout import build_run_with_failures

    output = build_run_with_failures(tmp_path)
    _drop_success_record(output, "a")

    msg = RunRegistry._foreign_run_conflict(output)
    assert msg is not None
    assert "unfinished run with 1 failed image(s) of 2 accepted" in msg
    assert "re-run it from the CLI or wait for it to finish" in msg
    assert "non-GUI" not in msg
    with pytest.raises(RuntimeError, match="unfinished run"):
        RunRegistry().allocate(
            mode="local",
            output_dir=output,
            rel_path="run",
            command_digest="digest",
        )


def test_a_stale_publication_refuses(tmp_path: Path) -> None:
    """C1: the publication no longer covers the run (a changed --metadata)."""
    from tests._output_layout import (
        build_run_with_failures,
        bump_metadata_snapshot_digest,
    )

    output = build_run_with_failures(tmp_path)
    bump_metadata_snapshot_digest(output)

    msg = RunRegistry._foreign_run_conflict(output)
    assert msg is not None
    assert "unfinished run with 1 failed image(s)" in msg


def test_a_process_tree_with_failures_refuses(tmp_path: Path) -> None:
    """N4: the CLI would refuse a full-mode continuation of it anyway.

    Every image failed (review Minor 8): with an image verified and no
    aggregate proof, the verdict's proof arm refuses the tree whether or not
    its process-run step exists, so only the all-failed tree reaches it.
    """
    from tests._output_layout import build_run_with_failures

    output = build_run_with_failures(
        tmp_path, failed_stems=("a", "b"), process_only_layer="gray"
    )
    msg = RunRegistry._foreign_run_conflict(output)
    assert msg is not None
    assert "unfinished run with 2 failed image(s)" in msg


def test_an_active_run_still_refuses(tmp_path: Path) -> None:
    """A live fence outranks a confirmable tree."""
    from tests._output_layout import build_run_with_failures
    from tests.unit.sdk_.test_run_finished_with_failures import (
        hold_active_fence,
    )

    output = build_run_with_failures(tmp_path)
    hold_active_fence(output)
    msg = RunRegistry._foreign_run_conflict(output)
    assert msg is not None
    assert "in flight" in msg


def test_an_incomplete_run_still_refuses(tmp_path: Path) -> None:
    output = build_incomplete_run(tmp_path)
    msg = RunRegistry._foreign_run_conflict(output)
    assert msg is not None
    assert "incompatible non-GUI processing state" in msg


@pytest.mark.parametrize("mode", ["validate", "local"])
def test_validate_and_retry_failures_allocate_into_a_confirmed_output(
    tmp_path: Path, mode: str
) -> None:
    """Validate and a ``--retry-failures`` Run both reach the gate (``:412``).

    The registry never sees argv; a ``--retry-failures`` relaunch is a
    ``local`` allocation like any other, so the two modes cover both.
    """
    from tests._output_layout import build_run_with_failures

    output = build_run_with_failures(tmp_path)
    record = RunRegistry().allocate(
        mode=mode,  # type: ignore[arg-type]
        output_dir=output,
        rel_path="run",
        command_digest="digest",
    )
    assert record.generation is not None


# ---------------------------------------------------------------------------
# #283 PA1 T4: a SLURM launch whose submitter finished in-process (exit 0/3)
# ---------------------------------------------------------------------------
#
# `observe_finished_without_submission` is its own method because
# `observe_local_exit` maps `mode == "slurm"` to `failed` ("unsupported run
# mode"). Trees are built by the real publishers after the claim, the order
# a real launch writes them in.


def _launch_slurm_then_build(
    tmp_path: Path, build: str | None
) -> tuple[RunRegistry, RunRecord, Path]:
    from tests._output_layout import build_complete_run, build_run_with_failures

    reg = RunRegistry()
    output = tmp_path / "run"
    record = reg.allocate(
        mode="slurm",
        output_dir=output,
        rel_path="run",
        command_digest="digest",
        status="submitting",
    )
    assert record.generation is not None
    if build == "complete":
        build_complete_run(tmp_path)
    elif build == "with_failures":
        build_run_with_failures(tmp_path)
    elif build == "unresolved":
        build_run_with_failures(tmp_path, unresolved_stems=("c",))
    return reg, record, output


def _observe_finished(
    reg: RunRegistry, record: RunRecord, returncode: int
) -> RunRecord:
    assert record.generation is not None
    assert reg.observe_finished_without_submission(
        record.run_id, record.generation, returncode
    )
    got = reg.get(record.run_id)
    assert got is not None
    return got


def test_finished_without_submission_0_with_completion_evidence_is_complete(
    tmp_path: Path,
) -> None:
    from phenotypic._gui.shell._runs_registry import (
        FINISHED_WITHOUT_SUBMISSION_DETAIL,
    )
    from phenotypic.sdk_ import RunExitCode

    reg, record, _ = _launch_slurm_then_build(tmp_path, "complete")
    got = _observe_finished(reg, record, RunExitCode.COMPLETE)

    assert (got.status, got.failed_images) == ("complete", None)
    assert got.returncode == 0
    assert got.terminal_at is not None
    assert got.status_detail == FINISHED_WITHOUT_SUBMISSION_DETAIL
    assert got.scheduler_ids == ()


def test_finished_without_submission_0_without_evidence_is_failed(
    tmp_path: Path,
) -> None:
    from phenotypic._gui.shell._runs_registry import (
        FINISHED_WITHOUT_SUBMISSION_DETAIL,
    )
    from phenotypic.sdk_ import RunExitCode

    reg, record, _ = _launch_slurm_then_build(tmp_path, None)
    got = _observe_finished(reg, record, RunExitCode.COMPLETE)

    assert got.status == "failed"
    detail = got.status_detail or ""
    assert detail.startswith(FINISHED_WITHOUT_SUBMISSION_DETAIL)
    assert "no canonical terminal publication evidence" in detail


def test_finished_without_submission_3_confirmed_is_complete_with_failures(
    tmp_path: Path,
) -> None:
    from phenotypic._gui.shell._runs_registry import (
        FINISHED_WITHOUT_SUBMISSION_DETAIL,
    )
    from phenotypic.sdk_ import RunExitCode

    reg, record, output = _launch_slurm_then_build(tmp_path, "with_failures")
    got = _observe_finished(reg, record, RunExitCode.COMPLETE_WITH_FAILURES)

    assert (got.status, got.failed_images) == ("complete_with_failures", 1)
    assert got.returncode == 3
    assert got.status_detail == FINISHED_WITHOUT_SUBMISSION_DETAIL
    assert _persisted_owner(output)["failed_images"] == 1


def test_finished_without_submission_3_unconfirmed_stays_failed(
    tmp_path: Path,
) -> None:
    from phenotypic.sdk_ import RunExitCode

    reg, record, _ = _launch_slurm_then_build(tmp_path, "unresolved")
    got = _observe_finished(reg, record, RunExitCode.COMPLETE_WITH_FAILURES)

    assert (got.status, got.failed_images) == ("failed", None)
    assert "does not confirm" in (got.status_detail or "")


@pytest.mark.parametrize("returncode", [0, 3])
def test_a_cancelling_record_meeting_a_finished_result_is_cancelled(
    tmp_path: Path, returncode: int
) -> None:
    """Spec PA1 "Cancel race": the CLI had finished before the cancel landed."""
    reg, record, _ = _launch_slurm_then_build(tmp_path, "with_failures")
    assert record.generation is not None
    assert reg.compare_and_set(
        record.run_id, record.generation, status="cancelling"
    )
    got = _observe_finished(reg, record, returncode)

    assert (got.status, got.failed_images) == ("cancelled", None)
    assert got.returncode == returncode
    assert got.terminal_at is not None


def test_finished_without_submission_rejects_a_stale_generation(
    tmp_path: Path,
) -> None:
    reg, record, _ = _launch_slurm_then_build(tmp_path, "complete")

    assert reg.observe_finished_without_submission(record.run_id, uuid4(), 0) is False
    got = reg.get(record.run_id)
    assert got is not None
    assert got.status == "submitting"


@pytest.mark.parametrize("status", ["queued", "failed", "complete"])
def test_finished_without_submission_never_rewrites_another_status(
    tmp_path: Path, status: str
) -> None:
    """Only a record still waiting on its submitter (or cancelling) moves."""
    reg, record, _ = _launch_slurm_then_build(tmp_path, "complete")
    assert record.generation is not None
    assert reg.compare_and_set(
        record.run_id, record.generation, status=status  # type: ignore[arg-type]
    )
    before = reg.get(record.run_id)

    assert reg.observe_finished_without_submission(
        record.run_id, record.generation, 0
    ) is False
    assert reg.get(record.run_id) == before


# ---------------------------------------------------------------------------
# #282 PB5 / PB3 T2: the registry records a measure run
#
# A ``--mode measure`` pass answers "did it succeed?" with its exit code
# alone (spec PB5, review Minor 5): the forward run's evidence -- its marker,
# its verdict -- describes the forward run, not this pass. One shared mapping
# serves both terminal observers; neither forward-evidence reader may run.
# ---------------------------------------------------------------------------

#: The two forward-evidence readers a measure exit must never ask.
_FORWARD_EVIDENCE_READERS = (
    "_local_completion_evidence_conflict",
    "_confirmed_failed_images",
)


def _spy_on_forward_evidence(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Count calls to both forward-evidence readers, delegating to the real ones."""
    calls = dict.fromkeys(_FORWARD_EVIDENCE_READERS, 0)
    for name in _FORWARD_EVIDENCE_READERS:
        real = getattr(RunRegistry, name)

        def spy(*args: object, _name: str = name, _real=real) -> object:
            calls[_name] += 1
            return _real(*args)

        monkeypatch.setattr(RunRegistry, name, staticmethod(spy))
    return calls


def _observe_measure(
    tmp_path: Path,
    *,
    how: str,
    rc: int,
    detail: str | None = None,
    status: str | None = None,
) -> RunRecord:
    """Allocate a measure record into a finished output, then observe *rc*.

    *how* is ``"local_exit"`` (a local measure, :meth:`observe_local_exit`)
    or ``"finished_without_submission"`` (a SLURM measure whose submitter
    finished in-process). The forward proof belongs to the earlier run.
    """
    reg = RunRegistry()
    record = reg.allocate(
        mode="local" if how == "local_exit" else "slurm",
        output_dir=build_complete_run(tmp_path),
        rel_path="run",
        command_digest="digest",
        status="running" if how == "local_exit" else "submitting",
        cli_mode="measure",
    )
    assert record.generation is not None
    if status is not None:
        assert reg.compare_and_set(
            record.run_id, record.generation, status=status  # type: ignore[arg-type]
        )
    if how == "local_exit":
        assert reg.observe_local_exit(
            record.run_id, record.generation, rc, detail=detail
        )
    else:
        assert reg.observe_finished_without_submission(
            record.run_id, record.generation, rc
        )
    got = reg.get(record.run_id)
    assert got is not None
    return got


def test_a_measure_record_round_trips_cli_mode(tmp_path: Path) -> None:
    reg = RunRegistry()
    record = reg.allocate(
        mode="slurm",
        output_dir=build_complete_run(tmp_path),
        rel_path="run",
        command_digest="digest",
        cli_mode="measure",
    )
    assert record.cli_mode == "measure"
    assert _persisted_owner(tmp_path / "run")["cli_mode"] == "measure"
    restored = RunRegistry._read_owner_record(tmp_path / "run", "run")
    assert restored is not None
    assert restored.cli_mode == "measure"
    # The default is a forward run, persisted as such.
    full = RunRegistry().allocate(
        mode="local",
        output_dir=tmp_path / "other",
        rel_path="other",
        command_digest="digest",
    )
    assert full.cli_mode == "full"
    assert RunRegistry._read_owner_record(tmp_path / "other", "other").cli_mode == "full"  # type: ignore[union-attr]


@pytest.mark.parametrize("stored", ["<absent>", "bogus", None, False, ["measure"], {}])
def test_an_old_owner_record_loads_as_full(tmp_path: Path, stored: object) -> None:
    """A record written before PR B has no ``cli_mode``; it reads as full."""
    from phenotypic.sdk_ import gui_launch_owner_path

    output = build_complete_run(tmp_path)
    RunRegistry().allocate(
        mode="local",
        output_dir=output,
        rel_path="run",
        command_digest="digest",
        status="failed",
        cli_mode="measure",
    )
    path = gui_launch_owner_path(output)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if stored == "<absent>":
        del payload["cli_mode"]
    else:
        payload["cli_mode"] = stored
    path.write_text(json.dumps(payload), encoding="utf-8")

    restored = RunRegistry._read_owner_record(output, "run")
    assert restored is not None
    assert (restored.status, restored.cli_mode) == ("failed", "full")


@pytest.mark.parametrize("observe", ["local_exit", "finished_without_submission"])
@pytest.mark.parametrize(
    ("rc", "status"),
    [(0, "complete"), (3, "complete_with_failures"), (1, "failed")],
)
def test_measure_exits_map_by_code_alone(
    observe: str,
    rc: int,
    status: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Spec PB5 / Minor 5: the exit code decides, the forward evidence is never read."""
    from phenotypic._gui.shell._runs_registry import (
        FINISHED_WITHOUT_SUBMISSION_DETAIL,
    )

    calls = _spy_on_forward_evidence(monkeypatch)
    got = _observe_measure(
        tmp_path, how=observe, rc=rc, detail="the CLI's last line"
    )

    assert got.status == status
    assert got.failed_images is None  # no per-pass count exists locally
    assert got.returncode == rc
    assert got.terminal_at is not None
    assert calls == dict.fromkeys(_FORWARD_EVIDENCE_READERS, 0)
    detail = got.status_detail or ""
    if observe == "local_exit":
        # Review I2: the CLI's last line is the detail of an error exit only;
        # exits 0 and 3 end with the completion tail, so they keep the
        # mapping's fixed wording.
        expected = {
            0: "measure pass complete",
            3: "measure pass complete with failures; see the log",
            1: "the CLI's last line",
        }[rc]
        assert detail == expected
    else:
        # No CLI line reaches this observer; its own prefix is kept.
        assert detail.startswith(FINISHED_WITHOUT_SUBMISSION_DETAIL)
        tail = {
            0: "measure pass complete",
            3: "measure pass complete with failures; see the log",
            1: "measure pass exited with status 1",
        }[rc]
        assert detail.endswith(tail)


def test_a_local_measure_exit_without_a_line_says_so(tmp_path: Path) -> None:
    """Exit 3 with no CLI line falls back to the spec's wording, never ``None``."""
    got = _observe_measure(tmp_path, how="local_exit", rc=3)
    assert got.status == "complete_with_failures"
    assert got.status_detail == "measure pass complete with failures; see the log"


@pytest.mark.parametrize("observe", ["local_exit", "finished_without_submission"])
@pytest.mark.parametrize("rc", [0, 3, 1])
def test_a_cancelled_measure_stays_cancelled(
    observe: str, rc: int, tmp_path: Path
) -> None:
    """The ``cancelling`` arm outranks the measure mapping in both observers."""
    got = _observe_measure(tmp_path, how=observe, rc=rc, status="cancelling")
    assert (got.status, got.failed_images) == ("cancelled", None)


def test_a_full_run_nonzero_exit_shows_the_clis_last_line(tmp_path: Path) -> None:
    """Altitude A5: a local ``--embed-stage gpu`` with no CUDA says why."""
    reg = RunRegistry()
    record = reg.allocate(
        mode="local",
        output_dir=tmp_path / "run",
        rel_path="run",
        command_digest="digest",
        status="running",
    )
    assert record.generation is not None
    assert reg.observe_local_exit(
        record.run_id, record.generation, 1, detail="Error: no CUDA device"
    )
    got = reg.get(record.run_id)
    assert got is not None
    assert got.status == "failed"
    assert (got.status_detail or "").endswith("no CUDA device")


@pytest.mark.parametrize("detail", [None, "", "   "])
def test_a_full_run_nonzero_exit_without_a_line_keeps_todays_text(
    tmp_path: Path, detail: str | None
) -> None:
    reg = RunRegistry()
    record = reg.allocate(
        mode="local",
        output_dir=tmp_path / "run",
        rel_path="run",
        command_digest="digest",
        status="running",
    )
    assert record.generation is not None
    assert reg.observe_local_exit(record.run_id, record.generation, 1, detail=detail)
    got = reg.get(record.run_id)
    assert got is not None
    assert got.status_detail == "local process exited with status 1"


def test_a_full_run_zero_exit_ignores_a_line(tmp_path: Path) -> None:
    """The line is a failure's detail; a full run's exit 0 still asks its evidence."""
    reg, record, _ = _launch_then_build(tmp_path)
    assert record.generation is not None
    assert reg.observe_local_exit(
        record.run_id, record.generation, 0, detail="some trailing output"
    )
    got = reg.get(record.run_id)
    assert got is not None
    assert got.status_detail != "some trailing output"


#: A progress line, the last thing a local run prints before the kernel's OOM
#: killer ends it (pr-b-final-review Important 1, probe 1).
_PROGRESS_LINE = "Processing plate_03.jpg  [3/10]"


@pytest.mark.parametrize("cli_mode", ["full", "measure"])
@pytest.mark.parametrize(
    ("rc", "expected"),
    [
        (-9, "local process was killed by signal 9 (SIGKILL; often out of memory)"),
        (-11, "local process was killed by signal 11 (SIGSEGV)"),
        (-15, "local process was killed by signal 15 (SIGTERM)"),
        (-200, "local process was killed by signal 200 (unknown signal)"),
    ],
)
def test_a_signal_killed_local_run_names_the_signal_not_its_last_line(
    tmp_path: Path, cli_mode: str, rc: int, expected: str
) -> None:
    """Final review Important 1: a signal is not a reason the CLI printed.

    ``LocalRunner`` runs the CLI with no shell, so a kill arrives as a
    negative return code, and the last line is whatever the CLI was doing
    (a progress line), never a statement of why it stopped.
    """
    reg = RunRegistry()
    record = reg.allocate(
        mode="local",
        output_dir=build_complete_run(tmp_path) if cli_mode == "measure" else tmp_path / "run",
        rel_path="run",
        command_digest="digest",
        status="running",
        cli_mode=cli_mode,  # type: ignore[arg-type]
    )
    assert record.generation is not None
    assert reg.observe_local_exit(
        record.run_id, record.generation, rc, detail=_PROGRESS_LINE
    )
    got = reg.get(record.run_id)
    assert got is not None
    assert (got.status, got.returncode) == ("failed", rc)
    assert got.status_detail == expected


def test_recent_runs_shows_measure_beside_the_execution_mode(tmp_path: Path) -> None:
    """Spec PB5: ``measure`` sits in the Mode cell, not in the status label."""
    from phenotypic._gui.run_console._layout import render_recents_table
    from phenotypic._gui.run_console._recent_runs import (
        RecentRunRow,
        scan_recent_runs,
    )

    def mode_and_status_cells(row: RecentRunRow) -> tuple[str, str]:
        (tr,) = render_recents_table([row])
        return tr.children[1].children, tr.children[2].children

    base = {
        "rel_path": "r",
        "status": "complete",
        "has_dashboard": False,
        "last_modified_seconds": 0.0,
        "mode": "slurm",
    }
    assert mode_and_status_cells(RecentRunRow(**base, cli_mode="measure")) == (
        "slurm · measure",
        "complete",
    )
    assert mode_and_status_cells(RecentRunRow(**base)) == ("slurm", "complete")

    # And the scanner carries the record's CLI mode onto its row.
    reg = RunRegistry()
    reg.allocate(
        mode="local",
        output_dir=build_complete_run(tmp_path),
        rel_path="run",
        command_digest="digest",
        status="complete",
        cli_mode="measure",
    )
    (row,) = scan_recent_runs(SandboxRoot.from_path(tmp_path), registry=reg)
    assert (row.mode, row.cli_mode) == ("local", "measure")


#: The real last line of a local CLI run that finished (``phenotypicCLI.py``,
#: the completion tail's ``click.echo(f"\nResults saved to: {output_dir}")``),
#: measured on a real exit-3 measure pass (review-prb-pb1-pb3 I2, job 32685213).
_RESULTS_SAVED_LINE = "Results saved to: /data/run/out"


@pytest.mark.parametrize("cli_mode", ["measure", "full"])
def test_an_exit_3_never_records_the_results_saved_line(
    tmp_path: Path, cli_mode: str
) -> None:
    """Review I2: on exit 3 the CLI's last line is its tail, not a failure statement.

    Measure keeps the shared mapping's wording; full mode keeps PR A's text
    for an exit 3 the output does not confirm (this output holds no run).
    """
    reg = RunRegistry()
    record = reg.allocate(
        mode="local",
        output_dir=build_complete_run(tmp_path) if cli_mode == "measure" else tmp_path / "run",
        rel_path="run",
        command_digest="digest",
        status="running",
        cli_mode=cli_mode,  # type: ignore[arg-type]
    )
    assert record.generation is not None
    assert reg.observe_local_exit(
        record.run_id, record.generation, 3, detail=_RESULTS_SAVED_LINE
    )
    got = reg.get(record.run_id)
    assert got is not None
    assert got.status == (
        "complete_with_failures" if cli_mode == "measure" else "failed"
    )
    assert got.status_detail == (
        "measure pass complete with failures; see the log"
        if cli_mode == "measure"
        else "local process exited with status 3"
    )


def test_the_results_saved_line_is_the_clis_real_tail() -> None:
    """Pin the I2 fixture to the CLI's source, so a reworded tail is noticed."""
    import inspect

    from phenotypic import phenotypicCLI

    assert 'click.echo(f"\\nResults saved to: {output_dir}")' in inspect.getsource(
        phenotypicCLI
    )
    assert _RESULTS_SAVED_LINE.startswith("Results saved to: ")
