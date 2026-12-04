"""Crash-recoverable lifecycle primitives for every SLURM submission role."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Literal, cast
from uuid import uuid4

import psutil

from phenotypic.sdk_ import (
    JobMetadataKey,
    atomic_write_json,
    job_metadata_path,
    progress_dir,
    slurm_lifecycle_path,
)
from phenotypic.sdk_._file_locking import exclusive_path_lock
from phenotypic.sdk_.slurm import sbatch_submission_environment

from ._cli_file_locking import atomic_append, atomic_read
from ._cli_identity import read_restart_epoch

SCHEMA_VERSION = 2
_LEDGER_FILENAME = "slurm_jobs.jsonl"
_LEGACY_STAGED_LEDGER_FILENAME = "staged_jobs.jsonl"
_LOCK_FILENAME = ".slurm_submit_cancel.lock"
_SUBMIT_BACKOFF_SECONDS = (1.0, 2.0)

SlurmDependencyKind = Literal["afterany", "afterok"]

#: The fence's ``closed_by`` when a finalizer closed it after running to its
#: end, with or without a run proof (#281 spec C3). Every cancel path closes
#: the fence with no ``closed_by``, so ``phenotypic-wait`` can tell a
#: finalized submission from a cancelled one. An older fence has no field and
#: reads as "not closed by a finalizer".
FENCE_CLOSED_BY_FINALIZER = "finalizer"
#: The dispatcher closed the fence after a chunk or continuation submission failed.
FENCE_CLOSED_BY_DISPATCHER = "dispatcher"


class SchedulerQueryUnavailable(RuntimeError):
    """Raised when neither scheduler accounting source can be queried."""


class SlurmGenerationInactiveError(RuntimeError):
    """Raised when a worker no longer owns the output lifecycle fence."""


def slurm_generation_inactive_cause(
    exception: BaseException,
) -> SlurmGenerationInactiveError | None:
    """Find a lifecycle rejection hidden by scientific exception translation."""
    current: BaseException | None = exception
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, SlurmGenerationInactiveError):
            return current
        if current.__cause__ is not None:
            current = current.__cause__
        else:
            current = current.__context__
    return None


@dataclass(frozen=True)
class CancellationResult:
    """Result of fencing and cancelling one launch generation."""

    job_ids: tuple[str, ...]
    unresolved_tokens: tuple[str, ...]
    quiescent: bool


def new_slurm_generation() -> str:
    """Return a collision-resistant launch generation."""
    return uuid4().hex


def lifecycle_state_path(output_dir: Path) -> Path:
    """Return the mutable active-generation fence path.

    The filename lives in ``sdk_/_io_constants`` because the run-state
    reader must resolve it too, and INV-LAYER forbids that module importing
    this one. This function stays the name every writer here calls.
    """
    return slurm_lifecycle_path(output_dir)


def lifecycle_ledger_path(output_dir: Path) -> Path:
    """Return the append-only scheduler ledger path."""
    return progress_dir(output_dir) / _LEDGER_FILENAME


def lifecycle_lock_path(output_dir: Path) -> Path:
    """Return the lock coordinating submission and cancellation."""
    return progress_dir(output_dir) / _LOCK_FILENAME


def initialize_slurm_lifecycle(
    output_dir: Path,
    *,
    generation: str,
    mode: str,
    owner_kind: str | None = None,
    control_root: Path | None = None,
) -> dict[str, Any]:
    """Publish an active launch fence before any scheduler call.

    **The record stamps the restart epoch that was live at publication**, read
    here rather than passed in by the caller (spec §5.1 D4, rule 2's first
    half). That is not a convenience: the fence has to mean *"this launch
    belongs to the run as it stood when the fence went up"*, and only a value
    read at that moment can mean it. A ``restart_epoch=`` parameter would let
    a caller stamp an epoch that was never current, so the fence would assert
    something about the caller's belief rather than about the run --
    and ``_live_authority`` would then be trusting that belief.

    A record written before this field existed reads as epoch ``0``, which is
    the correct default in both directions: on a never-restarted run it still
    counts as live, and on a restarted run it is fenced.
    """
    with exclusive_path_lock(lifecycle_lock_path(output_dir), timeout=60.0):
        existing = load_slurm_lifecycle(output_dir)
        if existing is not None and existing.get("active") is True:
            existing_generation = str(existing["generation"])
            if existing_generation != generation:
                raise RuntimeError(
                    "Output already has an active SLURM generation "
                    f"{existing_generation!r}; refusing conflicting generation "
                    f"{generation!r}"
                )
            # Deliberately NOT re-stamped: this fence was published earlier,
            # and the epoch live at *that* moment is the one it asserts.
            return existing
        state = {
            "schema_version": SCHEMA_VERSION,
            "generation": generation,
            "mode": mode,
            "active": True,
            "restart_epoch": read_restart_epoch(output_dir),
            "created_at": _timestamp(),
            "updated_at": _timestamp(),
        }
        if owner_kind is not None:
            if owner_kind not in {"local", "slurm"}:
                raise ValueError("lifecycle owner_kind must be local or slurm")
            if control_root is None:
                raise ValueError("owned lifecycle requires a control root")
            state.update(
                {
                    "owner_kind": owner_kind,
                    "owner_pid": os.getpid(),
                    "owner_started_at": psutil.Process(os.getpid()).create_time(),
                    "owner_host": socket.gethostname(),
                    "control_root": str(Path(control_root).resolve()),
                }
            )
        atomic_write_json(lifecycle_state_path(output_dir), state)
    return state


def load_slurm_lifecycle(output_dir: Path) -> dict[str, Any] | None:
    """Read the active-generation fence, accepting version 1 fields."""
    try:
        raw = json.loads(
            lifecycle_state_path(output_dir).read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    generation = raw.get("generation", raw.get("epoch"))
    if not isinstance(generation, str) or not generation:
        return None
    raw["generation"] = generation
    raw.setdefault("schema_version", 1)
    raw.setdefault(
        "active",
        raw.get("phase")
        not in {
            "cancelled",
            "failed",
            "complete",
        },
    )
    return raw


def generation_is_active(output_dir: Path, generation: str) -> bool:
    """Return whether *generation* is still the active launch fence."""
    state = load_slurm_lifecycle(output_dir)
    return bool(
        state
        and state.get("generation") == generation
        and state.get("active") is True
    )


def assert_generation_active(output_dir: Path, generation: str) -> None:
    """Reject stale or cancelled continuations before they can submit."""
    if not generation_is_active(output_dir, generation):
        raise SlurmGenerationInactiveError(
            f"SLURM generation {generation!r} is inactive or superseded"
        )


@contextmanager
def generation_publication_guard(
    output_dir: Path, generation: str
) -> Iterator[None]:
    """Serialize generation validation with canonical publication.

    Cancellation and initialization use the same lifecycle lock, so neither
    can deactivate or supersede the generation between this validation and
    the guarded mutation.
    """
    # Every recompile/measure worker task (up to the account's concurrency
    # cap, observed 60-90+) serializes through this single lock via
    # _write_status on completion. A 60s timeout is too tight when that many
    # tasks finish in a similar window; one spurious ArtifactLockTimeout here
    # cascades (via the worker's failure handler) into deactivating the whole
    # shared generation and failing every sibling task. 300s gives real
    # headroom under legitimate contention without masking a true deadlock.
    with exclusive_path_lock(lifecycle_lock_path(output_dir), timeout=300.0):
        assert_generation_active(output_dir, generation)
        yield


def append_lifecycle_entry(
    output_dir: Path,
    *,
    generation: str,
    token: str,
    role: str,
    status: str,
    job_id: str | None = None,
    dependencies: Sequence[str] = (),
    dependency_kind: SlurmDependencyKind = "afterany",
    round_index: int = 0,
    comment: str | None = None,
) -> None:
    """Append one versioned scheduler transition to the durable ledger."""
    validated_dependency_kind = _validate_dependency_kind(dependency_kind)
    row: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generation": generation,
        "epoch": generation,
        "token": token,
        "role": role,
        "round": round_index,
        "status": status,
        "dependencies": list(dependencies),
        "dependency_kind": validated_dependency_kind,
        "comment": comment or scheduler_comment(generation, token),
        "timestamp": _timestamp(),
    }
    if job_id is not None:
        row["job_id"] = str(job_id)
    atomic_append(
        lifecycle_ledger_path(output_dir),
        json.dumps(row, sort_keys=True) + "\n",
    )


def read_lifecycle_ledger(
    output_dir: Path,
    *,
    generation: str | None = None,
) -> list[dict[str, Any]]:
    """Read versioned and pre-versioned ledgers into one normalized stream."""
    rows: list[dict[str, Any]] = []
    paths = (
        progress_dir(output_dir) / _LEGACY_STAGED_LEDGER_FILENAME,
        lifecycle_ledger_path(output_dir),
    )
    for path in paths:
        parsed = atomic_read(path, _parse_json_lines)
        for source in parsed:
            normalized = dict(source)
            found_generation = normalized.get(
                "generation", normalized.get("epoch")
            )
            if found_generation is None:
                continue
            normalized["generation"] = str(found_generation)
            normalized.setdefault("epoch", str(found_generation))
            normalized.setdefault("schema_version", 1)
            normalized.setdefault("role", "unknown")
            normalized.setdefault("dependency_kind", "afterany")
            if generation is None or str(found_generation) == generation:
                rows.append(normalized)
    return rows


def unterminated_ledger_job_ids(rows: Iterable[Mapping[str, Any]]) -> set[str]:
    """Return every submitted or recovered job without a matching terminal row."""
    pending: dict[tuple[str, str], set[str]] = {}
    for row in rows:
        key = (str(row.get("epoch")), str(row.get("token")))
        job_id = row.get("job_id")
        if row.get("status") in {"submitted", "recovered"} and job_id:
            pending.setdefault(key, set()).add(str(job_id))
        elif row.get("status") == "terminal" and key in pending:
            jobs = pending[key]
            if job_id:
                jobs.discard(str(job_id))
            elif len(jobs) == 1:
                # Without an ID the token identifies only a single pending job.
                jobs.clear()
    return {job for jobs in pending.values() for job in jobs}


def unresolved_ledger_intents(rows: Iterable[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    """Return the latest unresolved intent for each token in one generation."""
    latest = {str(row["token"]): row for row in rows if row.get("token")}
    return {token: row for token, row in latest.items() if row.get("status") in {"intent", "blocked"}}


def ledger_job_for_token(
    output_dir: Path, generation: str, token: str
) -> str | None:
    """Return the latest durable job id for a generation/token pair."""
    for row in reversed(
        read_lifecycle_ledger(output_dir, generation=generation)
    ):
        if (
            row.get("token") == token
            and row.get("status") in {"submitted", "recovered"}
            and row.get("job_id")
        ):
            return str(row["job_id"])
    return None


def scheduler_comment(generation: str, token: str) -> str:
    """Return the deterministic scheduler identity for one submission intent."""
    return f"phenotypic:{generation}:{token}"


def query_scheduler_comments(
    *,
    exact: str | None = None,
    prefix: str | None = None,
    include_accounting: bool = True,
    run_command: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, set[str]]:
    """Return scheduler jobs whose comments match *exact* or *prefix*."""
    matches, _ = query_scheduler_comment_evidence(
        exact=exact, prefix=prefix, include_accounting=include_accounting,
        run_command=run_command,
    )
    return matches


def query_scheduler_comment_evidence(
    *,
    exact: str | None = None,
    prefix: str | None = None,
    include_accounting: bool = True,
    run_command: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> tuple[dict[str, set[str]], bool]:
    """Return matching queue/accounting jobs and whether the live queue answered."""
    runner = run_command or subprocess.run
    commands = [["squeue", "--noheader", "--format=%i|%k"]]
    if include_accounting:
        commands.append(
            [
                "sacct",
                "--noheader",
                "--parsable2",
                "--starttime=now-2days",
                "--format=JobIDRaw,Comment%200",
            ]
        )
    matches: dict[str, set[str]] = {}
    successful_queries = 0
    live_queue_answered = False
    for command in commands:
        try:
            result = runner(
                command,
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue
        if result is None:
            continue
        if result.returncode != 0:
            continue
        successful_queries += 1
        if command[0] == "squeue":
            live_queue_answered = True
        for raw_line in result.stdout.splitlines():
            parts = raw_line.split("|", 1)
            if len(parts) != 2:
                continue
            job_id = parts[0].strip().split("_", 1)[0]
            comment = parts[1].rstrip("|").strip()
            if not job_id.isdigit():
                continue
            if exact is not None and comment != exact:
                continue
            if prefix is not None and not comment.startswith(prefix):
                continue
            matches.setdefault(comment, set()).add(job_id)
    if successful_queries == 0:
        raise SchedulerQueryUnavailable(
            "Could not query squeue or sacct for scheduler comments"
        )
    return matches, live_queue_answered


def query_scheduler_job_states(
    job_ids: Sequence[str],
    *,
    run_command: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, str]:
    """Return one scheduler state for every requested durable job ID.

    Both the live queue and accounting are queried because a quiescent chain
    normally disappears from ``squeue`` before recovery begins. Missing state
    for even one ID is treated as unavailable authority rather than terminal.
    """
    requested = {str(job_id) for job_id in job_ids}
    if not requested or any(not job_id.isdecimal() for job_id in requested):
        raise ValueError("scheduler state query requires numeric job IDs")
    runner = run_command or subprocess.run
    joined = ",".join(sorted(requested))
    commands = (
        ["squeue", "--noheader", "--jobs", joined, "--format=%i|%T"],
        [
            "sacct", "--noheader", "--parsable2", "--jobs", joined,
            "--format=JobIDRaw,State",
        ],
    )
    states: dict[str, str] = {}
    successful_queries = 0
    for command in commands:
        try:
            result = runner(
                command,
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue
        if result is None or result.returncode != 0:
            continue
        successful_queries += 1
        for raw_line in result.stdout.splitlines():
            parts = raw_line.rstrip("|").split("|", 1)
            if len(parts) != 2:
                continue
            raw_id, raw_state = (part.strip() for part in parts)
            base_id = raw_id.split(".", 1)[0].split("_", 1)[0]
            state = raw_state.split(maxsplit=1)[0].rstrip("+").upper()
            if base_id in requested and state:
                states.setdefault(base_id, state)
    if successful_queries == 0 or set(states) != requested:
        missing = ", ".join(sorted(requested - set(states)))
        raise SchedulerQueryUnavailable(
            "Could not determine scheduler state for job IDs"
            + (f": {missing}" if missing else "")
        )
    return states


def mirror_job_to_metadata(
    output_dir: Path,
    *,
    generation: str,
    token: str,
    role: str,
    job_id: str,
) -> None:
    """Mirror one scheduler role while retaining the legacy chunk index map."""
    path = job_metadata_path(output_dir)
    if not path.is_file():
        return
    metadata_lock = path.with_name(f".{path.name}.lock")
    with exclusive_path_lock(metadata_lock, timeout=60.0):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(payload, dict):
            return
        payload["slurm_metadata_version"] = SCHEMA_VERSION
        payload["slurm_generation"] = generation
        jobs = payload.setdefault(JobMetadataKey.SLURM_JOB_IDS, {})
        if not isinstance(jobs, dict):
            jobs = {}
            payload[JobMetadataKey.SLURM_JOB_IDS] = jobs
        jobs[token] = {
            "job_id": str(job_id),
            "role": role,
            "generation": generation,
        }
        if role == "chunk" and token.startswith("chunk-"):
            index = token.removeprefix("chunk-")
            if index.isdecimal():
                chunks = payload.setdefault(JobMetadataKey.CHUNK_JOB_IDS, {})
                if isinstance(chunks, dict):
                    chunks[index] = str(job_id)
        atomic_write_json(path, payload)


def submit_with_lifecycle(
    output_dir: Path,
    *,
    generation: str,
    token: str,
    role: str,
    script_path: Path,
    dependencies: Sequence[str] = (),
    dependency_kind: SlurmDependencyKind = "afterany",
    round_index: int = 0,
    active_check: Callable[[], bool] | None = None,
    run_command: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    discover: Callable[[str], str | None] | None = None,
    extra_args: Sequence[str] = (),
) -> str:
    """Submit exactly once with intent, fence, and job record under one lock.

    ``extra_args`` are ``sbatch`` options placed before the script, where
    they override its ``#SBATCH`` directives (the staged controller narrows a
    chunk's ``--array`` to the tasks it resubmits, #282 P5 U15/D5). They do
    not enter the token or the comment, so a recovered submission is the same
    job whatever the caller passes.
    """
    validated_dependency_kind = _validate_dependency_kind(dependency_kind)
    comment = scheduler_comment(generation, token)
    runner = run_command or subprocess.run
    is_active = active_check or (
        lambda: generation_is_active(output_dir, generation)
    )
    with exclusive_path_lock(lifecycle_lock_path(output_dir), timeout=60.0):
        if not is_active():
            raise RuntimeError(
                f"SLURM generation {generation!r} is inactive or superseded"
            )
        existing = ledger_job_for_token(output_dir, generation, token)
        if existing:
            return existing

        rows = read_lifecycle_ledger(output_dir, generation=generation)
        intent_row = next(
            (
                row
                for row in reversed(rows)
                if row.get("token") == token
                and row.get("status") in {"intent", "blocked"}
            ),
            None,
        )
        has_intent = intent_row is not None
        effective_dependency_kind = (
            _dependency_kind_from_row(intent_row)
            if intent_row is not None
            else validated_dependency_kind
        )
        if has_intent:
            recovered = _metadata_job_for_token(
                output_dir, generation=generation, token=token
            )
            if recovered is None:
                recovered = (
                    discover(comment)
                    if discover is not None
                    else _single_job_for_comment(comment, run_command=runner)
                )
            if recovered:
                return _record_submission(
                    output_dir,
                    generation=generation,
                    token=token,
                    role=role,
                    job_id=recovered,
                    dependencies=dependencies,
                    dependency_kind=effective_dependency_kind,
                    round_index=round_index,
                    status="submitted",
                )
        else:
            append_lifecycle_entry(
                output_dir,
                generation=generation,
                token=token,
                role=role,
                status="intent",
                dependencies=dependencies,
                dependency_kind=effective_dependency_kind,
                round_index=round_index,
                comment=comment,
            )

        command = [
            "sbatch",
            "--parsable",
            "--export=ALL",
            "--comment",
            comment,
        ]
        if dependencies:
            command.extend(
                [
                    "--dependency",
                    f"{effective_dependency_kind}:{':'.join(dependencies)}",
                ]
            )
        command.extend(str(arg) for arg in extra_args)
        command.append(str(script_path))
        last_error = "unknown submission failure"
        for attempt in range(3):
            if not is_active():
                raise RuntimeError(
                    f"SLURM generation {generation!r} became inactive"
                )
            try:
                result = runner(
                    command,
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=30,
                    env=sbatch_submission_environment(),
                )
                job_id = result.stdout.strip().split(";", 1)[0]
                if not job_id.isdigit():
                    raise RuntimeError(
                        f"Invalid sbatch job id: {result.stdout!r}"
                    )
                return _record_submission(
                    output_dir,
                    generation=generation,
                    token=token,
                    role=role,
                    job_id=job_id,
                    dependencies=dependencies,
                    dependency_kind=effective_dependency_kind,
                    round_index=round_index,
                    status="submitted",
                )
            except (
                FileNotFoundError,
                subprocess.CalledProcessError,
                subprocess.TimeoutExpired,
                RuntimeError,
            ) as exc:
                last_error = str(exc)
                recovered = (
                    discover(comment)
                    if discover is not None
                    else _single_job_for_comment(comment, run_command=runner)
                )
                if recovered:
                    return _record_submission(
                        output_dir,
                        generation=generation,
                        token=token,
                        role=role,
                        job_id=recovered,
                        dependencies=dependencies,
                        dependency_kind=effective_dependency_kind,
                        round_index=round_index,
                        status="submitted",
                    )
                if isinstance(
                    exc,
                    (
                        FileNotFoundError,
                        subprocess.TimeoutExpired,
                        RuntimeError,
                    ),
                ):
                    append_lifecycle_entry(
                        output_dir,
                        generation=generation,
                        token=token,
                        role=role,
                        status="blocked",
                        dependencies=dependencies,
                        dependency_kind=effective_dependency_kind,
                        round_index=round_index,
                        comment=comment,
                    )
                    raise RuntimeError(
                        f"Ambiguous or unavailable {role} submission: "
                        f"{last_error}"
                    ) from exc
                if attempt < 2:
                    time.sleep(_SUBMIT_BACKOFF_SECONDS[attempt])
        append_lifecycle_entry(
            output_dir,
            generation=generation,
            token=token,
            role=role,
            status="blocked",
            dependencies=dependencies,
            dependency_kind=effective_dependency_kind,
            round_index=round_index,
            comment=comment,
        )
        raise RuntimeError(
            f"Could not submit {role} after 3 attempts: {last_error}"
        )


def deactivate_generation(
    output_dir: Path, generation: str, *, closed_by: str | None = None
) -> bool:
    """Write the inactive fence under the lifecycle lock.

    Args:
        output_dir: Run output root.
        generation: The generation to close. Any other generation is left
            alone.
        closed_by: Why the fence closed. Only a finalizer passes it
            (:data:`FENCE_CLOSED_BY_FINALIZER`); a cancel leaves it unset.
    """
    with exclusive_path_lock(lifecycle_lock_path(output_dir), timeout=60.0):
        return _deactivate_generation_locked(
            output_dir, generation, closed_by=closed_by
        )


def _deactivate_generation_locked(
    output_dir: Path, generation: str, *, closed_by: str | None = None
) -> bool:
    """Write the inactive fence while the caller holds the lifecycle lock.

    ``closed_by`` is recorded only by the call that closes the fence. A fence
    that is already inactive is never rewritten, so a later cancel cannot
    erase a finalizer's close, and a late finalizer cannot relabel a cancel.
    """
    state = load_slurm_lifecycle(output_dir)
    if state is None or state.get("generation") != generation:
        return False
    if state.get("active") is not True:
        return False
    state["active"] = False
    if closed_by is not None:
        state["closed_by"] = closed_by
    state["updated_at"] = _timestamp()
    atomic_write_json(lifecycle_state_path(output_dir), state)
    return True


def mark_generation_failed(
    output_dir: Path, generation: str, error: str, *, closed_by: str | None = None
) -> bool:
    """Durably mark one owned generation failed and inactive.

    The generation comparison prevents a late dispatcher from changing the
    lifecycle state of a newer launch that now owns the output directory.

    A finalizer or dispatcher supplies *closed_by* to claim an active fence
    and publish the failure in the same write. A prior close wins.
    """
    with exclusive_path_lock(lifecycle_lock_path(output_dir), timeout=60.0):
        state = load_slurm_lifecycle(output_dir)
        if state is None or state.get("generation") != generation:
            return False
        if closed_by is not None and state.get("active") is not True:
            # As `_deactivate_generation_locked`: a late finalizer never
            # relabels a fence a cancel already closed.
            return False
        state["active"] = False
        if closed_by is not None:
            state["closed_by"] = closed_by
        state["terminal_status"] = "failed"
        state["terminal_error"] = str(error)
        state["updated_at"] = _timestamp()
        atomic_write_json(lifecycle_state_path(output_dir), state)
    return True


def cancel_generation(
    output_dir: Path,
    generation: str,
    *,
    run_command: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    max_rescans: int = 3,
) -> CancellationResult:
    """Fence, reconcile, cancel, and rescan until the generation is quiescent."""
    runner = run_command or subprocess.run
    prefix = f"phenotypic:{generation}:"
    attempted: set[str] = set()
    with exclusive_path_lock(lifecycle_lock_path(output_dir), timeout=60.0):
        state = load_slurm_lifecycle(output_dir)
        if state is None or state.get("generation") != generation:
            return CancellationResult((), (), False)
        _deactivate_generation_locked(output_dir, generation)
        rows = read_lifecycle_ledger(output_dir, generation=generation)
        intents = unresolved_ledger_intents(rows)
        unresolved = set(intents)
        for token in tuple(unresolved):
            metadata_id = _metadata_job_for_token(output_dir, generation=generation, token=token)
            if metadata_id is not None:
                _record_reconciled_intent(
                    output_dir,
                    generation,
                    token,
                    intents[token],
                    job_id=metadata_id,
                    status="submitted",
                )
                unresolved.remove(token)

    # The first lookup includes accounting to recover submissions already
    # absent from the queue. Only subsequent live scans can confirm a signal.
    for scan in range(1 + max(1, max_rescans)):
        try:
            found, live_answered = query_scheduler_comment_evidence(
                prefix=prefix,
                include_accounting=scan == 0,
                run_command=runner,
            )
        except SchedulerQueryUnavailable:
            found, live_answered = {}, False
        matches = {comment.removeprefix(prefix): sorted(ids) for comment, ids in found.items()}
        if live_answered:
            for token in unresolved:
                matches.setdefault(token, [])
        with exclusive_path_lock(lifecycle_lock_path(output_dir), timeout=60.0):
            state = load_slurm_lifecycle(output_dir)
            if state is None or state.get("generation") != generation or state.get("active"):
                break
            rows = read_lifecycle_ledger(output_dir, generation=generation)
            pending, unresolved = _merge_intent_evidence_locked(
                output_dir,
                generation,
                rows,
                matches,
                allow_unrecorded=True,
            )
            signals = pending - attempted
            if scan:
                # Retry jobs still visible, including on the final allowed scan.
                signals.update(job_id for ids in found.values() for job_id in ids)
                if live_answered and not found and not signals and not unresolved:
                    return CancellationResult(tuple(sorted(attempted)), (), True)
            if signals:
                _scancel_jobs(signals, runner)
                attempted.update(signals)
    return CancellationResult(tuple(sorted(attempted)), tuple(sorted(unresolved)), False)


def _scancel_jobs(
    job_ids: Iterable[str],
    runner: Callable[..., subprocess.CompletedProcess[str]],
) -> None:
    """Attempt one signal batch while the caller holds the generation lock."""
    try:
        runner(
            ["scancel", *sorted(job_ids)],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass


def signal_cancelled_generation_jobs(
    output_dir: Path,
    generation: str,
    job_ids: Sequence[str],
    *,
    run_command: Callable[..., subprocess.CompletedProcess[str]],
) -> None:
    """Signal jobs still draining after a bound cancellation won the fence."""
    with exclusive_path_lock(lifecycle_lock_path(output_dir), timeout=60.0):
        state = load_slurm_lifecycle(output_dir)
        if (
            state
            and state.get("generation") == generation
            and state.get("active") is False
            and state.get("closed_by") is None
            and job_ids
        ):
            _scancel_jobs(job_ids, run_command)


def _record_reconciled_intent(
    output_dir: Path, generation: str, token: str, row: Mapping[str, Any],
    *, status: str, job_id: str | None = None,
) -> None:
    """Persist a resolved job or a confirmed absence under the lifecycle lock."""
    role = str(row.get("role", "unknown"))
    dependencies = row.get("dependencies")
    round_index = row.get("round")
    append_lifecycle_entry(
        output_dir, generation=generation, token=token, role=role,
        status=status, job_id=job_id,
        dependencies=tuple(str(item) for item in dependencies)
        if isinstance(dependencies, (tuple, list)) else (),
        dependency_kind=_dependency_kind_from_row(row),
        round_index=round_index if type(round_index) is int else 0,
    )
    if job_id is not None:
        mirror_job_to_metadata(
            output_dir, generation=generation, token=token, role=role, job_id=job_id,
        )


def reconcile_observed_intents(
    output_dir: Path,
    generation: str,
    matches: Mapping[str, Sequence[str]],
    *,
    cancelling: bool = False,
) -> None:
    """Merge observed IDs or confirmed post-close live absences for known tokens.

    Callers omit unanswered tokens. An empty sequence is authoritative only
    when the lookup started after the matching dispatcher or cancellation close.
    """
    with exclusive_path_lock(lifecycle_lock_path(output_dir), timeout=60.0):
        state = load_slurm_lifecycle(output_dir)
        if state is None or state.get("generation") != generation:
            return
        allow_absence = state.get("active") is False and (
            state.get("closed_by") == FENCE_CLOSED_BY_DISPATCHER
            or (cancelling and state.get("closed_by") is None)
        )
        rows = read_lifecycle_ledger(output_dir, generation=generation)
        _merge_intent_evidence_locked(
            output_dir,
            generation,
            rows,
            {token: ids for token, ids in matches.items() if ids or allow_absence},
        )


def _merge_intent_evidence_locked(
    output_dir: Path,
    generation: str,
    rows: Sequence[Mapping[str, Any]],
    matches: Mapping[str, Sequence[str]],
    *,
    allow_unrecorded: bool = False,
) -> tuple[set[str], set[str]]:
    """Merge a lookup into current history and return pending IDs and unresolved tokens."""
    descriptors: dict[str, Mapping[str, Any]] = {}
    recorded: set[tuple[str, str]] = set()
    for row in rows:
        token = str(row.get("token", ""))
        # A legacy terminal row may lack its submission's role and dependencies.
        if row.get("status") != "terminal" or token not in descriptors:
            descriptors[token] = row
        if row.get("job_id"):
            recorded.add((token, str(row["job_id"])))
    pending = unterminated_ledger_job_ids(rows)
    unresolved = set(unresolved_ledger_intents(rows))
    for token, job_ids in matches.items():
        if token not in descriptors and not allow_unrecorded:
            continue
        row = descriptors.get(token, {})
        if not job_ids and token in unresolved:
            _record_reconciled_intent(
                output_dir,
                generation,
                token,
                row,
                status="reconciled-no-job",
            )
            unresolved.remove(token)
        for job_id in dict.fromkeys(job_ids):
            if (token, job_id) in recorded:
                continue
            _record_reconciled_intent(
                output_dir,
                generation,
                token,
                row,
                job_id=job_id,
                status="recovered",
            )
            pending.add(job_id)
            unresolved.discard(token)
    return pending, unresolved


def dispatch_continuation(
    output_dir: Path,
    *,
    generation: str,
    chunk_index: int,
    chunk_script: Path,
    dispatcher_script: Path | None = None,
    finalizer_script: Path | None = None,
    dependency_kind: SlurmDependencyKind = "afterany",
) -> tuple[str, str | None]:
    """Submit a later chunk and its optional dependent continuation safely."""
    validated_dependency_kind = _validate_dependency_kind(dependency_kind)
    chunk_id: str | None = None
    continuation_id = None
    try:
        chunk_id = submit_with_lifecycle(
            output_dir,
            generation=generation,
            token=f"chunk-{chunk_index}",
            role="chunk",
            script_path=chunk_script,
        )
        if dispatcher_script is not None:
            continuation_id = submit_with_lifecycle(
                output_dir,
                generation=generation,
                token=f"dispatcher-{chunk_index + 1}",
                role="dispatcher",
                script_path=dispatcher_script,
                dependencies=(chunk_id,),
                dependency_kind=validated_dependency_kind,
            )
        elif finalizer_script is not None:
            continuation_id = submit_with_lifecycle(
                output_dir,
                generation=generation,
                token="finalizer",
                role="finalizer",
                script_path=finalizer_script,
                dependencies=(chunk_id,),
                dependency_kind=validated_dependency_kind,
            )
    except Exception as exc:
        failure_stage = (
            "Next chunk submission failed"
            if chunk_id is None
            else "Continuation submission failed after the next chunk was submitted"
        )
        failure = f"{failure_stage}: {exc}"
        if not mark_generation_failed(
            output_dir, generation, failure, closed_by=FENCE_CLOSED_BY_DISPATCHER
        ):
            raise RuntimeError(failure) from exc
        try:
            cancellation = cancel_generation(output_dir, generation)
        except Exception as cleanup_error:
            detail = (
                "the generation was fenced but scheduler reconciliation failed: "
                f"{cleanup_error}"
            )
        else:
            detail = (
                "the generation was fenced and reconciled"
                if cancellation.quiescent
                else (
                    "the generation was fenced but reconciliation is "
                    "incomplete"
                )
            )
        terminal_error = f"{failure}; {detail}"
        try:
            _record_dispatch_cleanup(output_dir, generation, failure, terminal_error)
        except OSError as write_error:
            # The submission failure is already durable. Keep it in stderr
            # even if the optional update times out or cannot be written.
            terminal_error += f"; could not record cleanup detail: {write_error}"
        raise RuntimeError(terminal_error) from exc
    if chunk_id is None:  # pragma: no cover - guarded by the exception path
        raise RuntimeError("Dynamic chunk submission returned no job id")
    return chunk_id, continuation_id


def _record_dispatch_cleanup(
    output_dir: Path, generation: str, failure: str, detail: str
) -> None:
    """Amend only the dispatch failure whose jobs were just reconciled."""
    with exclusive_path_lock(lifecycle_lock_path(output_dir), timeout=60.0):
        state = load_slurm_lifecycle(output_dir)
        if (
            state is not None
            and state.get("generation") == generation
            and state.get("active") is False
            and state.get("closed_by") == FENCE_CLOSED_BY_DISPATCHER
            and state.get("terminal_status") == "failed"
            and state.get("terminal_error") == failure
        ):
            state["terminal_error"] = detail
            state["updated_at"] = _timestamp()
            atomic_write_json(lifecycle_state_path(output_dir), state)


def _record_submission(
    output_dir: Path,
    *,
    generation: str,
    token: str,
    role: str,
    job_id: str,
    dependencies: Sequence[str],
    dependency_kind: SlurmDependencyKind,
    round_index: int,
    status: str,
) -> str:
    append_lifecycle_entry(
        output_dir,
        generation=generation,
        token=token,
        role=role,
        status=status,
        job_id=job_id,
        dependencies=dependencies,
        dependency_kind=dependency_kind,
        round_index=round_index,
    )
    mirror_job_to_metadata(
        output_dir,
        generation=generation,
        token=token,
        role=role,
        job_id=job_id,
    )
    return job_id


def _single_job_for_comment(
    comment: str,
    *,
    run_command: Callable[..., subprocess.CompletedProcess[str]],
) -> str | None:
    matches = query_scheduler_comments(exact=comment, run_command=run_command)
    ids = sorted(matches.get(comment, ()))
    if len(ids) > 1:
        raise RuntimeError(
            f"Ambiguous scheduler comment {comment!r} matched jobs "
            f"{', '.join(ids)}"
        )
    return ids[0] if ids else None


def _metadata_job_for_token(
    output_dir: Path, *, generation: str, token: str
) -> str | None:
    """Read a token from either versioned or pre-versioned job metadata."""
    try:
        payload = json.loads(
            job_metadata_path(output_dir).read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    jobs = payload.get(JobMetadataKey.SLURM_JOB_IDS)
    if not isinstance(jobs, dict):
        return None
    value = jobs.get(token)
    if isinstance(value, str):
        return value if value.isdigit() else None
    if not isinstance(value, dict):
        return None
    found_generation = value.get("generation")
    if found_generation not in {None, generation}:
        return None
    job_id = value.get("job_id")
    return str(job_id) if str(job_id).isdigit() else None


def _parse_json_lines(content: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in content.splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, Mapping):
            rows.append(dict(row))
    return rows


def _validate_dependency_kind(value: str) -> SlurmDependencyKind:
    """Validate one SLURM dependency condition at a public API boundary."""
    if value not in {"afterany", "afterok"}:
        raise ValueError("dependency_kind must be 'afterany' or 'afterok'")
    return cast(SlurmDependencyKind, value)


def _dependency_kind_from_row(row: Mapping[str, Any]) -> SlurmDependencyKind:
    """Read a journaled dependency kind with legacy ``afterany`` fallback."""
    return _validate_dependency_kind(
        str(row.get("dependency_kind", "afterany"))
    )


def _timestamp() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


def _dispatch_from_argv(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generation", required=True)
    parser.add_argument("--chunk-index", type=int, required=True)
    parser.add_argument("--chunk-script", type=Path, required=True)
    parser.add_argument("--dispatcher-script", type=Path)
    parser.add_argument("--finalizer-script", type=Path)
    parser.add_argument(
        "--dependency-kind",
        choices=("afterany", "afterok"),
        default="afterany",
    )
    args = parser.parse_args(argv)
    dispatch_continuation(
        args.output,
        generation=args.generation,
        chunk_index=args.chunk_index,
        chunk_script=args.chunk_script,
        dispatcher_script=args.dispatcher_script,
        finalizer_script=args.finalizer_script,
        dependency_kind=args.dependency_kind,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_dispatch_from_argv())


__all__ = [
    "FENCE_CLOSED_BY_DISPATCHER",
    "FENCE_CLOSED_BY_FINALIZER",
    "CancellationResult",
    "SchedulerQueryUnavailable",
    "append_lifecycle_entry",
    "assert_generation_active",
    "cancel_generation",
    "deactivate_generation",
    "dispatch_continuation",
    "generation_is_active",
    "initialize_slurm_lifecycle",
    "ledger_job_for_token",
    "lifecycle_ledger_path",
    "lifecycle_lock_path",
    "lifecycle_state_path",
    "load_slurm_lifecycle",
    "mirror_job_to_metadata",
    "new_slurm_generation",
    "query_scheduler_comment_evidence",
    "query_scheduler_comments",
    "query_scheduler_job_states",
    "read_lifecycle_ledger",
    "reconcile_observed_intents",
    "signal_cancelled_generation_jobs",
    "scheduler_comment",
    "submit_with_lifecycle",
    "unresolved_ledger_intents",
    "unterminated_ledger_job_ids",
]
