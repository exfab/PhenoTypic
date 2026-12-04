"""Durable orchestration state for staged SLURM GPU runs.

The staged controller is deliberately artifact-driven. The per-image OME-Zarr
store, the Stage-2 signal (a retained raw ``.npy`` plus a consumable token), and
terminal Stage 3 markers decide what work remains. This module
supplies the small amount of durable coordination needed to make scheduler
submissions and run cancellation crash-recoverable.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Mapping, Sequence
from uuid import uuid4

from phenotypic.sdk_ import (
    atomic_write_json,
    dataset_measurements_dir,
    progress_dir,
    slurm_scripts_dir,
    source_image_stem,
)
from phenotypic.sdk_._file_locking import exclusive_path_lock

from ._cli_file_locking import atomic_append, atomic_read
from ._cli_slurm_lifecycle import (
    FENCE_CLOSED_BY_FINALIZER,
    SchedulerQueryUnavailable,
    SlurmGenerationInactiveError,
    _deactivate_generation_locked,
    append_lifecycle_entry,
    cancel_generation,
    generation_is_active,
    initialize_slurm_lifecycle,
    ledger_job_for_token as lifecycle_job_for_token,
    lifecycle_ledger_path,
    lifecycle_lock_path,
    load_slurm_lifecycle,
    mirror_job_to_metadata,
    query_scheduler_comments,
    read_lifecycle_ledger,
    scheduler_comment,
    submit_with_lifecycle,
    unterminated_ledger_job_ids,
)

if TYPE_CHECKING:
    from phenotypic._core._image_pipeline import ImagePipeline

    from ._cli_types import ExecutionConfig

# 4 added ``StagedManifestEntry.reference_digest``. The bump is what makes a
# version-3 reader stop at its own version check instead of failing on an
# unexpected keyword; 2 and 3 still load, with the digest ``None``. 5 adds
# the top-level ``"republish"`` flag (#282 P6 T1); 4 and below read forward.
_MANIFEST_VERSION = 5
_READABLE_MANIFEST_VERSIONS = (2, 3, 4, _MANIFEST_VERSION)
#: The first manifest version that records ``"republish"`` (#282 P6 T1).
_REPUBLISH_MANIFEST_VERSION = 5
#: What a forward manifest is written as (P6 review M7): version 4, which a
#: #281/P5 reader accepts; only a republish manifest needs version 5.
_FORWARD_MANIFEST_VERSION = 4
_STATE_FILENAME = "staged_orchestration.json"
_FAILURES_FILENAME = "stage2_terminal_failures.jsonl"
_DEACTIVATIONS_FILENAME = "staged_epoch_deactivations.jsonl"
_COMPLETION_FILENAME = "staged_finalization_complete.json"
_LOCK_FILENAME = ".staged_orchestration.lock"
_STAGE4_WORKLIST_FILENAME = "stage4_worklist.json"
_STAGE4_WORKLIST_VERSION = 1


@dataclass(frozen=True)
class StagedManifestEntry:
    """One versioned staged-work manifest entry.

    ``reference_digest`` is the reference digest ``work_id`` was computed from
    (``WorkIdentity.reference_digest``); every stage pins its reference context
    to it. An entry written before the field existed loads with ``None``,
    which pins "no reference plan" -- true of every run planned before
    reference metadata existed. Should such an entry meet a reference
    manifest, the stage refuses with the non-terminal
    ``ReferencePlanStaleError`` and the same command re-plans; it never
    applies unpinned.
    """

    dataset: str
    image_name: str
    stem: str
    input_path: str
    work_id: str = ""
    relative_image_path: str = ""
    attempt_id: str = ""
    reference_digest: str | None = None

    @property
    def identity(self) -> str:
        """Return the stable event/state identity for the entry."""
        return f"{self.dataset}\0{self.image_name}"


def orchestration_state_path(output_dir: Path) -> Path:
    """Return the staged controller state path."""
    return progress_dir(output_dir) / _STATE_FILENAME


def orchestration_lock_path(output_dir: Path) -> Path:
    """Return the staged controller lock path."""
    return progress_dir(output_dir) / _LOCK_FILENAME


def staged_job_ledger_path(output_dir: Path) -> Path:
    """Return the append-only staged job ledger path."""
    return lifecycle_ledger_path(output_dir)


def stage2_failure_journal_path(output_dir: Path) -> Path:
    """Return the current/past epoch Stage-2 terminal-failure journal path."""
    return progress_dir(output_dir) / _FAILURES_FILENAME


def epoch_deactivation_journal_path(output_dir: Path) -> Path:
    """Return the append-only epoch fencing journal path."""
    return progress_dir(output_dir) / _DEACTIVATIONS_FILENAME


def staged_completion_path(output_dir: Path) -> Path:
    """Return the atomic staged-finalization completion marker path."""
    return progress_dir(output_dir) / _COMPLETION_FILENAME


def staged_completion_matches(output_dir: Path, epoch: str) -> bool:
    """Return whether the atomic completion marker belongs to *epoch*."""
    try:
        marker = json.loads(
            staged_completion_path(output_dir).read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(marker, dict) and marker.get("epoch") == epoch


def new_orchestration_epoch() -> str:
    """Return a collision-resistant orchestration epoch."""
    return uuid4().hex


def initialize_orchestration(
    output_dir: Path,
    *,
    epoch: str,
    mode: str,
    controller_config_path: Path,
    keep_completion_marker: bool = False,
) -> dict[str, Any]:
    """Create the active staged controller state for a new submission.

    Args:
        output_dir: Run output root.
        epoch: The new orchestration epoch, also the fence generation.
        mode: ``"fresh"``, ``"resume"`` or ``"restart"``.
        controller_config_path: The submission's controller config.
        keep_completion_marker: Keep the staged-completion marker
            (``staged_finalization_complete.json``) a forward run wrote. A
            ``--mode measure`` pass passes ``True`` (#282 P6 review M11): the
            marker is the **forward** run's, its epoch never matches the
            measure epoch, and deleting it made a later plain forward re-run
            re-finalize, rewriting ``deliverables/`` and dropping the
            measure pass's failure count from ``metrics.json``.
    """
    state: dict[str, Any] = {
        "schema_version": 1,
        "epoch": epoch,
        "mode": mode,
        "phase": "submitted",
        "stage1_index": 0,
        "round": 0,
        "stage3_index": 0,
        "last_retryable_digest": None,
        "last_retryable_count": None,
        "zero_progress_rounds": 0,
        # Stage 4's rounds have their own counters (#282 spec §4.3): a GPU
        # embedding round never inherits Stage 2's zero-progress count.
        "stage4_round": 0,
        "stage4_last_progress_digest": None,
        "stage4_zero_progress_rounds": 0,
        "active_job_id": None,
        "expected_controller_id": None,
        "controller_config": str(controller_config_path),
        "created_at": datetime.now().isoformat(timespec="milliseconds"),
        "updated_at": datetime.now().isoformat(timespec="milliseconds"),
    }
    initialize_slurm_lifecycle(
        output_dir, generation=epoch, mode=f"staged-{mode}"
    )
    atomic_write_json(orchestration_state_path(output_dir), state)
    if not keep_completion_marker:
        staged_completion_path(output_dir).unlink(missing_ok=True)
    return state


def recorded_detector_slot(state: Mapping[str, Any]) -> str | None:
    """The Stage-2 detector slot the submitter recorded in the controller config.

    ``staged_controller.json`` carries ``detector_slot`` exactly when the run
    has a ``GpuDetector`` (phases with ``"stage1"``, or any version-1 config);
    a run without one (phases ``["stage3", "stage4"]``) has none, read as
    ``None``. Readers that need the slot take it from here rather than
    re-deriving it from the pipeline, which raises on a pipeline with no
    ``GpuDetector`` (#282 P5 review I2).

    Args:
        state: The orchestration state, whose ``controller_config`` names the
            config.

    Raises:
        RuntimeError: The state names no readable controller config: the
            finalizer cannot tell whether to reconcile, so it fails closed.
    """
    path = state.get("controller_config")
    try:
        config = json.loads(Path(str(path)).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeError(
            f"Staged controller config {path!r} is unreadable; cannot tell "
            "whether this run has a GpuDetector to reconcile"
        ) from exc
    slot = config.get("detector_slot") if isinstance(config, dict) else None
    return None if slot is None else str(slot)


def recorded_measure_pipeline_sha256(output_dir: Path) -> str:
    """The measure pipeline's sha256 its SLURM submitter recorded (#282 P6 review M6).

    ``staged_controller.json``'s ``pipeline_sha256``, named by the
    orchestration state. The submitter is its one producer; the measure
    step and every Stage-4 shard read it here, and refuse to run when the
    pipeline file's bytes no longer hash to it, rather than each re-hashing
    the file and splitting the run folder they name when it is edited
    mid-run.

    Raises:
        RuntimeError: No readable orchestration state or controller config,
            or the config records no measure pipeline.
    """
    return recorded_staged_pipeline_sha256(output_dir, measure=True)


def recorded_staged_pipeline_sha256(
    output_dir: Path, *, epoch: str | None = None, measure: bool = False
) -> str:
    """Read the staged submission's digest, with a guarded legacy forward fallback."""
    state = load_orchestration_state(output_dir)
    if epoch is not None and (state is None or state.get("epoch") != epoch):
        raise RuntimeError(f"No staged controller for epoch {epoch}")
    path = None if state is None else state.get("controller_config")
    try:
        config = json.loads(Path(str(path)).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeError(
            f"Staged controller config {path!r} is unreadable; cannot verify the "
            "submitted pipeline"
        ) from exc
    sha = config.get("pipeline_sha256") if isinstance(config, dict) else None
    if isinstance(sha, str) and sha:
        return sha
    if not measure and epoch is not None:
        from phenotypic.sdk_ import (
            JobMetadataKey,
            ProcessingStateKey,
            resolve_processing_state_path,
        )
        from ._cli_utils import load_job_metadata

        metadata = load_job_metadata(progress_dir(output_dir))
        if isinstance(metadata, dict) and metadata.get(JobMetadataKey.ORCHESTRATION_EPOCH) == epoch:
            generation = metadata.get(JobMetadataKey.PROCESSING_GENERATION)
            try:
                payload = json.loads(resolve_processing_state_path(output_dir).read_text(encoding="utf-8"))
                saved = payload[ProcessingStateKey.CONFIG]
                if generation and saved.get("processing_generation") == generation:
                    sha = saved.get("pipeline_sha256")
                    if isinstance(sha, str) and sha:
                        return sha
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                pass
    label = "measure pipeline" if measure else "pipeline"
    raise RuntimeError(f"Staged controller config {path} records no {label} sha256")


class StagedPipelineChangedError(RuntimeError):
    """The submitted pipeline bytes are unavailable or have changed."""


def read_staged_pipeline_bytes(
    path: Path, expected_sha256: str | None
) -> tuple[bytes, str]:
    """Read the pipeline bytes and check them against the submitted digest."""
    try:
        content = path.read_bytes()
    except OSError as exc:
        raise StagedPipelineChangedError(
            f"cannot read the submitted pipeline {path}: {exc}"
        ) from exc
    actual_sha256 = hashlib.sha256(content).hexdigest()
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise StagedPipelineChangedError(
            f"the pipeline {path} changed since this pass began "
            f"(sha256 {actual_sha256}, recorded {expected_sha256}); "
            "restore the submitted bytes before resuming"
        )
    return content, actual_sha256


def load_staged_pipeline(
    path: Path, expected_sha256: str | None
) -> ImagePipeline:
    """Verify and parse one read of the submitted pipeline bytes."""
    from phenotypic import ImagePipeline
    from phenotypic._core._pipeline_parts._serializable_pipeline import (
        _loads_rejecting_duplicate_keys,
    )

    content, actual_sha256 = read_staged_pipeline_bytes(path, expected_sha256)
    config = _loads_rejecting_duplicate_keys(content.decode("utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"pipeline {path} must contain a JSON object")
    pipeline = ImagePipeline.from_json(config)
    pipeline._provenance_pipeline = {
        "source_path": str(path.resolve()), "sha256": actual_sha256
    }
    return pipeline


def staged_submission_pipeline(config: ExecutionConfig) -> ImagePipeline:
    """Return the verified, in-memory pipeline shared by submission steps."""
    pipeline = getattr(config, "staged_pipeline", None)
    if pipeline is None:
        from ._cli_execution_strategies import recorded_pipeline_sha256

        pipeline = load_staged_pipeline(
            config.pipeline_json, recorded_pipeline_sha256(config)
        )
        config.staged_pipeline = pipeline
        # CLI invocations already have the digest. Bind hand-built configs
        # to the same bytes before they derive work IDs or publish scripts.
        if not recorded_pipeline_sha256(config):
            config.pipeline_identity = pipeline._provenance_pipeline
    return pipeline


def load_orchestration_state(output_dir: Path) -> dict[str, Any] | None:
    """Read controller state, returning ``None`` for missing or invalid state."""
    path = orchestration_state_path(output_dir)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    deactivated_phase = _deactivated_epoch_phase(
        output_dir, str(payload.get("epoch", ""))
    )
    if deactivated_phase is not None:
        payload["phase"] = deactivated_phase
    return payload


def deactivated_epoch_phase(output_dir: Path, epoch: str) -> str | None:
    """The terminal phase the epoch fence journal last recorded for *epoch*, or ``None``."""
    return _deactivated_epoch_phase(output_dir, epoch)


def _deactivated_epoch_phase(output_dir: Path, epoch: str) -> str | None:
    """Return the terminal phase recorded by the independent epoch fence."""
    if not epoch:
        return None

    def _parse(content: str) -> str | None:
        for line in reversed(content.splitlines()):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("epoch") == epoch:
                return str(row.get("phase", "cancelled"))
        return None

    return atomic_read(epoch_deactivation_journal_path(output_dir), _parse)


def save_orchestration_state(
    output_dir: Path, state: Mapping[str, Any]
) -> None:
    """Atomically replace controller state with an updated timestamp."""
    payload = dict(state)
    payload["updated_at"] = datetime.now().isoformat(timespec="milliseconds")
    atomic_write_json(orchestration_state_path(output_dir), payload)


def assert_active_epoch(output_dir: Path, epoch: str) -> None:
    """Raise when a worker/controller belongs to an inactive run epoch."""
    state = load_orchestration_state(output_dir)
    if state is None or state.get("epoch") != epoch:
        raise SlurmGenerationInactiveError(
            f"Stale staged worker epoch {epoch!r}; active epoch is "
            f"{None if state is None else state.get('epoch')!r}"
        )
    if state.get("phase") in {"cancelled", "complete", "failed"}:
        raise SlurmGenerationInactiveError(
            f"Staged orchestration {epoch} is already {state.get('phase')}"
        )
    lifecycle = load_slurm_lifecycle(output_dir)
    if lifecycle is not None and not generation_is_active(output_dir, epoch):
        raise SlurmGenerationInactiveError(
            f"Staged orchestration {epoch} is fenced inactive"
        )


def epoch_is_active(output_dir: Path, epoch: str) -> bool:
    """Return whether *epoch* may still publish work."""
    try:
        assert_active_epoch(output_dir, epoch)
    except RuntimeError:
        return False
    return True


def write_staged_manifest(
    path: Path, entries: Sequence[StagedManifestEntry], *, republish: bool = False
) -> Path:
    """Write the versioned staged manifest atomically.

    Args:
        path: The manifest file.
        entries: One entry per image.
        republish: Whether the run's Stage 4 runs in measure mode's
            *republish* mode (#282 P6 T1, spec §4.6): it re-embeds an
            already-certified store and then republishes its record. The
            manifest's top-level ``"republish"`` is that mode's **one
            carrier**: the controller and the Stage-4 shard both read it
            here (:func:`staged_manifest_republishes`), and no config key or
            CLI option repeats it.
    """
    # A forward manifest is written as version 4, which #281/P5 code still
    # reads, so mixing venvs mid-run fails only a republish pass, the one
    # whose meaning a v4 reader would get wrong (P6 review M7).
    payload: dict[str, Any] = (
        {"version": _REPUBLISH_MANIFEST_VERSION, "republish": True}
        if republish
        else {"version": _FORWARD_MANIFEST_VERSION}
    )
    payload["images"] = [asdict(entry) for entry in entries]
    atomic_write_json(path, payload)
    return path


def staged_manifest_republishes(path: Path) -> bool:
    """Whether the manifest at *path* flags a republish-mode Stage 4 (#282 P6 T1).

    ``False`` below version 5, which predates the flag: every such manifest
    is a forward run's.

    Raises:
        ValueError: As :func:`load_staged_manifest`, for a manifest of a
            version this build does not read.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("version") not in _READABLE_MANIFEST_VERSIONS:
        raise ValueError(
            f"Unsupported staged manifest version in {path}; expected one of "
            f"{', '.join(map(str, _READABLE_MANIFEST_VERSIONS))}"
        )
    version = raw["version"]
    return version >= _REPUBLISH_MANIFEST_VERSION and raw.get("republish") is True


def load_staged_manifest(path: Path) -> list[StagedManifestEntry]:
    """Load and validate a versioned staged manifest."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        not isinstance(raw, dict)
        or raw.get("version") not in _READABLE_MANIFEST_VERSIONS
    ):
        raise ValueError(
            f"Unsupported staged manifest version in {path}; expected one of "
            f"{', '.join(map(str, _READABLE_MANIFEST_VERSIONS))}"
        )
    images = raw.get("images")
    if not isinstance(images, list):
        raise ValueError(f"Staged manifest {path} has no image list")
    return [StagedManifestEntry(**entry) for entry in images]


def retryable_digest(
    entries: Iterable[StagedManifestEntry],
) -> tuple[str, int]:
    """Return a deterministic digest and count for a retryable identity set."""
    identities = sorted(entry.identity for entry in entries)
    digest = hashlib.sha256("\n".join(identities).encode("utf-8")).hexdigest()
    return digest, len(identities)


def stage4_worklist_path(output_dir: Path) -> Path:
    """``<output>/.phenotypic/slurm_scripts/stage4_worklist.json``: the current round's worklist."""
    return slurm_scripts_dir(output_dir) / _STAGE4_WORKLIST_FILENAME


@dataclass(frozen=True)
class Stage4Shard:
    """One GPU shard's slice of a Stage-4 round's worklist (#282 spec §4.3).

    Attributes:
        round_index: The round the worklist was written for.
        manifest_path: The staged manifest the entries come from.
        entries: The images this shard embeds; empty for a shard with no
            work, which exits ``0``.
    """

    round_index: int
    manifest_path: Path
    entries: list[StagedManifestEntry]


def write_stage4_worklist(
    path: Path,
    *,
    round_index: int,
    manifest_path: Path,
    retryable: Sequence[StagedManifestEntry],
    n_shards: int,
) -> Path:
    """Atomically write one Stage-4 round's worklist over *n_shards* GPU shards.

    Only the *retryable* set is partitioned, so after a walltime the leftover
    work spreads over every GPU rather than staying on the shard that held it.
    The set is sorted by identity before the split, so the partition does
    not depend on the order the classifier produced it in; ``partition_shards``
    keeps every image exactly once, and shard sizes differ by at most one.
    Shards beyond the work are written empty.

    Payload: ``{"version": 1, "round": n, "manifest": path, "shards": [[entry, ...], ...]}``.

    Returns:
        *path*.
    """
    from ._cli_staged_slurm import partition_shards

    ordered = sorted(retryable, key=lambda entry: entry.identity)
    shards = partition_shards(ordered, max(1, int(n_shards)))
    atomic_write_json(
        path,
        {
            "version": _STAGE4_WORKLIST_VERSION,
            "round": int(round_index),
            "manifest": str(manifest_path),
            "shards": [[asdict(entry) for entry in shard] for shard in shards],
        },
    )
    return path


def load_stage4_worklist(path: Path, shard_index: int) -> Stage4Shard:
    """Read shard *shard_index* of the Stage-4 worklist at *path*.

    Raises:
        ValueError: If the worklist is of another version or malformed, or
            *shard_index* names no shard: a script and a worklist written
            for different shard counts are a submitter skew, never "no work".
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("version") != _STAGE4_WORKLIST_VERSION:
        raise ValueError(f"Unsupported Stage-4 worklist version in {path}")
    shards = raw.get("shards")
    if not isinstance(shards, list) or not all(isinstance(s, list) for s in shards):
        raise ValueError(f"Stage-4 worklist {path} has no shard list")
    if not 0 <= shard_index < len(shards):
        raise ValueError(
            f"Stage-4 worklist {path} has {len(shards)} shards; "
            f"shard {shard_index} does not exist"
        )
    return Stage4Shard(
        round_index=int(raw["round"]),
        manifest_path=Path(raw["manifest"]),
        entries=[StagedManifestEntry(**entry) for entry in shards[shard_index]],
    )


def snapshot_inventory_parquets(
    output_dir: Path, inventory: Mapping[str, Sequence[str]]
) -> dict[str, list[int]]:
    """Fingerprint parquets that predate an explicit restart epoch."""
    fingerprints: dict[str, list[int]] = {}
    for dataset, image_names in inventory.items():
        measurements = dataset_measurements_dir(output_dir, dataset)
        for image_name in image_names:
            parquet = measurements / f"{source_image_stem(Path(image_name))}.parquet"
            try:
                stat = parquet.stat()
            except FileNotFoundError:
                continue
            fingerprints[f"{dataset}\0{image_name}"] = [
                stat.st_ino,
                stat.st_size,
                stat.st_mtime_ns,
            ]
    return fingerprints


def quarantine_unchanged_restart_parquets(output_dir: Path, epoch: str) -> int:
    """Move unchanged pre-restart parquets out of final aggregation inputs."""
    state = load_orchestration_state(output_dir)
    if state is None or state.get("epoch") != epoch:
        return 0
    old_fingerprints = state.get("restart_parquet_fingerprints", {})
    if not isinstance(old_fingerprints, dict):
        return 0
    quarantine = progress_dir(output_dir) / "restart_stale_parquets"
    moved = 0
    for identity, old_fingerprint in old_fingerprints.items():
        try:
            dataset, image_name = str(identity).split("\0", 1)
        except ValueError:
            continue
        parquet = (
            dataset_measurements_dir(output_dir, dataset)
            / f"{source_image_stem(Path(image_name))}.parquet"
        )
        try:
            stat = parquet.stat()
        except FileNotFoundError:
            continue
        if [stat.st_ino, stat.st_size, stat.st_mtime_ns] != old_fingerprint:
            continue
        destination = quarantine / dataset / parquet.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        parquet.replace(destination)
        moved += 1
    return moved


def append_stage2_terminal_failure(
    output_dir: Path,
    *,
    epoch: str,
    round_index: int,
    entry: StagedManifestEntry,
    error_type: str,
    error_message: str,
) -> None:
    """Record a non-retryable Stage-2 image outcome for the current epoch."""
    record = {
        "epoch": epoch,
        "round": round_index,
        "dataset": entry.dataset,
        "image_name": entry.image_name,
        "stem": entry.stem,
        "error_type": error_type,
        "error_message": error_message,
        "timestamp": datetime.now().isoformat(timespec="milliseconds"),
    }
    atomic_append(
        stage2_failure_journal_path(output_dir),
        json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n",
    )


def terminal_stage2_identities(output_dir: Path, epoch: str) -> set[str]:
    """Return ``dataset\0image_name`` identities terminal in *epoch*."""

    def _parse(content: str) -> set[str]:
        found: set[str] = set()
        for line in content.splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("epoch") == epoch:
                found.add(
                    f"{row.get('dataset', '')}\0{row.get('image_name', '')}"
                )
        return found

    return atomic_read(stage2_failure_journal_path(output_dir), _parse)


def append_job_ledger(
    output_dir: Path,
    *,
    epoch: str,
    token: str,
    role: str,
    round_index: int,
    status: str,
    job_id: str | None = None,
    dependencies: Sequence[str] = (),
) -> None:
    """Append one scheduler-transition record to the staged job ledger."""
    append_lifecycle_entry(
        output_dir,
        generation=epoch,
        token=token,
        role=role,
        round_index=round_index,
        status=status,
        job_id=job_id,
        dependencies=dependencies,
    )


def read_job_ledger(
    output_dir: Path, *, epoch: str | None = None
) -> list[dict[str, Any]]:
    """Read valid ledger records, optionally restricted to one epoch."""
    return read_lifecycle_ledger(output_dir, generation=epoch)


def ledger_job_for_token(
    output_dir: Path, epoch: str, token: str
) -> str | None:
    """Return the most recently submitted job ID for a transition token."""
    return lifecycle_job_for_token(output_dir, epoch, token)


def mark_job_observed_terminal(
    output_dir: Path, *, epoch: str, job_id: str
) -> None:
    """Append a terminal observation for a previously submitted ledger job."""
    for row in reversed(read_job_ledger(output_dir, epoch=epoch)):
        if row.get("status") in {
            "submitted",
            "recovered",
        } and str(row.get("job_id")) == job_id:
            append_job_ledger(
                output_dir,
                epoch=epoch,
                token=str(row.get("token")),
                role=str(row.get("role")),
                round_index=int(row.get("round", 0)),
                status="terminal",
                job_id=job_id,
                dependencies=tuple(row.get("dependencies", [])),
            )
            return


def _job_from_scheduler_comment(comment: str) -> str | None:
    """Discover a previously submitted job by its deterministic comment."""
    commands = [
        ["squeue", "--noheader", "--format=%i|%k"],
        [
            "sacct",
            "--noheader",
            "--parsable2",
            "--starttime=now-2days",
            "--format=JobIDRaw,Comment%200",
        ],
    ]
    successful_queries = 0
    matched_ids: set[str] = set()
    for command in commands:
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue
        if result.returncode != 0:
            continue
        successful_queries += 1
        for raw_line in result.stdout.splitlines():
            if "|" in raw_line:
                job_id, found_comment = (
                    part.strip() for part in raw_line.split("|", 1)
                )
                found_comment = found_comment.rstrip("|").strip()
            else:
                parts = raw_line.split(None, 1)
                if len(parts) != 2:
                    continue
                job_id, found_comment = parts
            base_job_id = job_id.split("_", 1)[0]
            if found_comment == comment and base_job_id.isdigit():
                matched_ids.add(base_job_id)
    if successful_queries == 0:
        raise SchedulerQueryUnavailable(
            "Could not query squeue or sacct for an incomplete submission intent"
        )
    if len(matched_ids) > 1:
        raise RuntimeError(
            f"Ambiguous scheduler comment {comment!r} matched jobs "
            f"{', '.join(sorted(matched_ids))}"
        )
    return next(iter(matched_ids), None)


def _mirror_job_to_metadata(
    output_dir: Path, *, token: str, role: str, job_id: str
) -> None:
    """Expose dynamic jobs without polluting the numeric chunk registry."""
    state = load_orchestration_state(output_dir) or {}
    mirror_job_to_metadata(
        output_dir,
        generation=str(state.get("epoch", "unknown")),
        token=token,
        role=role,
        job_id=job_id,
    )


def submit_with_intent(
    output_dir: Path,
    *,
    epoch: str,
    token: str,
    role: str,
    round_index: int,
    script_path: Path,
    dependencies: Sequence[str] = (),
    extra_args: Sequence[str] = (),
) -> str:
    """Idempotently submit an SBATCH script with bounded retry and ledgering.

    ``extra_args`` go to ``sbatch`` before the script (``submit_with_lifecycle``).
    """
    return submit_with_lifecycle(
        output_dir,
        generation=epoch,
        token=token,
        role=role,
        script_path=script_path,
        dependencies=dependencies,
        round_index=round_index,
        active_check=lambda: epoch_is_active(output_dir, epoch),
        run_command=subprocess.run,
        discover=_job_from_scheduler_comment,
        extra_args=extra_args,
    )


def update_job_dependency(job_id: str, dependencies: Sequence[str]) -> bool:
    """Retarget a pending controller to wait for all supplied job IDs."""
    if not dependencies:
        return True
    try:
        result = subprocess.run(
            [
                "scontrol",
                "update",
                f"JobId={job_id}",
                f"Dependency=afterany:{':'.join(dependencies)}",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


_TERMINAL_JOB_STATES = frozenset(
    {
        "BOOT_FAIL",
        "CANCELLED",
        "COMPLETED",
        "DEADLINE",
        "FAILED",
        "NODE_FAIL",
        "OUT_OF_MEMORY",
        "TIMEOUT",
    }
)


def _accounting_job_is_terminal(job_id: str) -> bool:
    """Return ``True`` only on a *definitive* all-terminal ``sacct`` answer.

    Consulted solely for a job slurmctld has already forgotten. Anything short
    of unanimous -- no rows, a non-zero exit, a live or unrecognised state, a
    missing or hung ``sacct`` -- returns ``False``, so the caller reports the
    fail-safe ``None`` rather than unblocking on a guess. An array job yields
    one row per task and every task must be terminal; ``sacct`` renders
    cancellation as ``CANCELLED by <uid>``, so only the leading token matches.

    A requeued task has one row per *attempt*, and an attempt whose node died
    is never closed: it reads ``RUNNING`` with no end time indefinitely, even
    though the requeued attempt finished. Only each task's latest attempt is
    judged, ranked by start time. A start that is not a timestamp is a
    placeholder: ``Unknown`` for a pending (not yet restarted) attempt and
    ``None`` for one cancelled before it ever started. A placeholder on a
    non-terminal state is the latest (it may still run); on a terminal state it
    never ran and ranks below every real attempt. Ties go to the non-terminal
    row, so print order can never unblock a live task. Rows that are not
    ``jobid|state|start`` are not an answer.
    """
    try:
        result = subprocess.run(
            [
                "sacct",
                "-j",
                str(job_id),
                "-X",
                "-n",
                "-P",
                "--format=JobID,State,Start",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    if result.returncode != 0:
        return False
    latest: dict[str, tuple[tuple[int, str, bool], bool]] = {}
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split("|")]
        if len(fields) != 3 or not all(fields):
            return False
        task, state, start = fields
        live = state.split()[0] not in _TERMINAL_JOB_STATES
        try:
            datetime.fromisoformat(start)
            order = (1, start, live)
        except ValueError:
            order = (2 if live else 0, "", live)
        if task not in latest or order > latest[task][0]:
            latest[task] = (order, live)
    return bool(latest) and not any(live for _, live in latest.values())


def scheduler_job_is_active(job_id: str) -> bool | None:
    """Return active/inactive, or ``None`` when SLURM cannot answer.

    ``None`` is the fail-safe: the staged controller blocks on any answer that
    is not ``False`` (INV-ONEWRITER), so an unknown scheduler state must never
    be reported as inactive.

    That makes one ``squeue`` failure worth telling apart from the rest.
    slurmctld forgets finished jobs after ``MinJobAge``, after which
    ``squeue --jobs <id>`` exits non-zero with ``Invalid job id specified`` --
    a job that is *definitely over*, not unknown. Reading that as ``None`` left
    the controller resubmitting itself forever against a finished stage-1
    array. The accounting database still holds the job, so that one error falls
    through to ``sacct``, and only an unambiguous all-terminal answer there
    returns ``False``. Every other ``squeue`` failure -- an unreachable
    controller, a missing binary, a timeout -- stays ``None`` and never
    consults ``sacct``.
    """
    try:
        result = subprocess.run(
            ["squeue", "--noheader", "--jobs", str(job_id), "--format=%T"],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        if "Invalid job id" in (result.stderr or ""):
            return False if _accounting_job_is_terminal(job_id) else None
        return None
    return any(line.strip() for line in result.stdout.splitlines())


def active_ledger_job_ids(output_dir: Path) -> list[str]:
    """Return all ledgered job IDs still visible in SLURM's active queue."""
    return sorted(
        job_id
        for job_id in unterminated_ledger_job_ids(read_job_ledger(output_dir))
        if scheduler_job_is_active(job_id) is not False
    )


@dataclass(frozen=True)
class LiveSlurmJobs:
    """What may still own an output, split by how sure the scheduler is.

    ``live`` holds job IDs the scheduler reports active. ``unverified`` holds
    ledgered job IDs it could not answer for (``scheduler_job_is_active``
    returned ``None``): they may be running or long finished. ``unresolved``
    holds the scheduler comments (``phenotypic:<generation>:<token>``) of
    submissions that were never recorded and could not be looked up. The
    object is falsy only when all three are empty.
    """

    live: tuple[str, ...] = ()
    unverified: tuple[str, ...] = ()
    unresolved: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.live or self.unverified or self.unresolved)


def live_slurm_job_ids(
    output_dir: Path,
    *,
    is_active: Callable[[str], bool | None] | None = None,
) -> LiveSlurmJobs:
    """Return the jobs that may make *output_dir* owned by a live SLURM run.

    A closed lifecycle fence answers empty without asking the scheduler.
    Otherwise only the fence's own generation is consulted: a new generation
    is published only when the previous one is inactive
    (``initialize_slurm_lifecycle`` refuses to replace an active one) or this
    guard has already passed for it. A ledger with no readable fence -- a
    legacy staged tree -- is walked across every generation instead.

    Each unterminated ledgered job ID is ``live`` or ``unverified`` by
    :func:`scheduler_job_is_active`. A token whose latest row is ``intent`` or
    ``blocked`` may own a job whose ``submitted`` row was never written (the
    submitter died after ``sbatch``); only then is one ``squeue``-only
    comment query made. A match is ``live``; a query that cannot run leaves
    the token ``unresolved``. Unknown answers are never read as inactive.

    ``is_active`` replaces :func:`scheduler_job_is_active` for the per-job
    question; ``phenotypic-wait`` passes a memo that remembers an answer of
    ``False``, which is final.
    """
    lifecycle = load_slurm_lifecycle(output_dir)
    if lifecycle is not None and lifecycle.get("active") is False:
        return LiveSlurmJobs()
    rows = read_job_ledger(
        output_dir,
        epoch=str(lifecycle["generation"]) if lifecycle is not None else None,
    )
    return _ledger_liveness(rows, is_active)


def ledgered_jobs_of_generation(
    output_dir: Path,
    generation: str,
    *,
    is_active: Callable[[str], bool | None] | None = None,
) -> LiveSlurmJobs:
    """The jobs *generation*'s ledger still owns, **whatever the fence says**.

    :func:`live_slurm_job_ids` answers empty once the fence is closed, which
    is right for "may a new run start?" but not for "has every job of this
    submission ended?": the finalizer closes the fence, and the recovery
    controller every controller pre-arms runs after it (#282 smoke F1). So
    this walks *generation*'s ledger rows and classifies them exactly as
    :func:`live_slurm_job_ids` does, without the fence short-cut.
    ``phenotypic-wait`` asks it after the run has ended, so a teardown it
    triggers cannot race that controller (U15/D4).
    """
    return _ledger_liveness(read_job_ledger(output_dir, epoch=generation), is_active)


def _ledger_liveness(
    rows: Sequence[Mapping[str, Any]],
    is_active: Callable[[str], bool | None] | None,
) -> LiveSlurmJobs:
    """Classify ledger *rows* into live, unverified and unresolved (see :func:`live_slurm_job_ids`)."""
    query = scheduler_job_is_active if is_active is None else is_active
    live: set[str] = set()
    unverified: set[str] = set()
    for job_id in unterminated_ledger_job_ids(rows):
        state = query(job_id)
        if state is None:
            unverified.add(job_id)
        elif state:
            live.add(job_id)
    latest_status: dict[tuple[str, str], str] = {}
    for row in rows:
        key = (str(row.get("generation")), str(row.get("token")))
        latest_status[key] = str(row.get("status"))
    unresolved = {
        scheduler_comment(generation, token)
        for (generation, token), status in latest_status.items()
        if status in {"intent", "blocked"}
    }
    if unresolved:
        try:
            found = query_scheduler_comments(
                prefix="phenotypic:", include_accounting=False
            )
        except SchedulerQueryUnavailable:
            pass
        else:
            for comment, job_ids in found.items():
                if comment in unresolved:
                    live.update(job_ids)
            unresolved = set()
    return LiveSlurmJobs(
        live=tuple(sorted(live)),
        unverified=tuple(sorted(unverified)),
        unresolved=tuple(sorted(unresolved)),
    )


#: Lifecycle modes a forward run or recompile may retire once they are dead.
#: ``migrate`` keeps its own lease and reconcile, and ``tune`` fences a tuning
#: output, which no forward run shares; neither is listed.
_RETIRABLE_FENCE_MODES = frozenset({"ordinary", "recompile"})


def _retirable_active_fence(output_dir: Path) -> dict[str, Any] | None:
    """The ``active`` fence when it is one a forward run or recompile may retire."""
    lifecycle = load_slurm_lifecycle(output_dir)
    if lifecycle is None or lifecycle.get("active") is not True:
        return None
    mode = str(lifecycle.get("mode", ""))
    if lifecycle.get("owner_kind") is not None or not (
        mode in _RETIRABLE_FENCE_MODES or mode.startswith("staged-")
    ):
        return None
    return lifecycle


def unledgered_active_fence(output_dir: Path) -> str | None:
    """The generation of a retirable ``active`` fence that has no ledger row.

    That is the state of a submitter between publishing its fence and writing
    its first ``intent`` row (#281 P2 review I4), which may last as long as
    the manifest and controller-state writes of a large staged run. It is also
    the state a submitter leaves when it dies in that window, which is rare and
    recovered by hand. The two cannot be told apart, so
    :func:`retire_dead_lifecycle_fence` never retires such a fence, and a
    SLURM submission over it is refused.

    Args:
        output_dir: Run output root.

    Returns:
        The fence's generation, or ``None`` when there is no such fence.
    """
    lifecycle = _retirable_active_fence(output_dir)
    if lifecycle is None:
        return None
    generation = str(lifecycle["generation"])
    if read_job_ledger(output_dir, epoch=generation):
        return None
    return generation


def _fence_retirement_candidate(
    output_dir: Path,
) -> tuple[str, list[dict[str, Any]]] | None:
    """Return the generation and ledger rows whose scheduler checks passed.

    Read-only, and outside the lifecycle lock: the scheduler queries are too
    slow to hold it. :func:`retire_dead_lifecycle_fence` therefore compares
    what it returns against the fence and ledger again under the lock.

    Args:
        output_dir: Run output root.

    Returns:
        ``(generation, rows)``: the ``active`` fence's generation, owned by
        this module's modes (:func:`_retirable_active_fence`), and its ledger
        rows, when those rows are non-empty and none of them may still own a
        job (no ``live``, ``unverified`` or ``unresolved`` entry). ``None``
        otherwise, including for a fence with no ledger row
        (:func:`unledgered_active_fence`).
    """
    lifecycle = _retirable_active_fence(output_dir)
    if lifecycle is None:
        return None
    generation = str(lifecycle["generation"])
    rows = read_job_ledger(output_dir, epoch=generation)
    if not rows or _ledger_liveness(rows, None):
        return None
    return generation, rows


def fence_is_retirable(output_dir: Path) -> bool:
    """Whether the ``active`` fence is one :func:`retire_dead_lifecycle_fence` would close.

    All three hold: the fence is a forward or recompile one with no
    ``owner_kind`` (:func:`_retirable_active_fence`), its generation has a
    ledger row (:func:`unledgered_active_fence` is ``None``), and none of
    those rows may still own a job. Read-only. The GUI's claim gate asks it,
    so the GUI and the CLI judge a dead fence by one predicate; the CLI then
    revalidates the generation and ledger under the lifecycle lock before it
    closes the fence.

    Args:
        output_dir: Run output root.

    Returns:
        ``True`` when a forward run may retire the fence.
    """
    return _fence_retirement_candidate(output_dir) is not None


class SlurmFenceChangedError(RuntimeError):
    """The checked lifecycle fence or its ledger changed before retirement."""


class SlurmClaimConflict(RuntimeError):
    """The scheduler has not released the output for a Measure pass."""


@contextmanager
def quiescent_scheduler_fence(output_dir: Path) -> Iterator[str | None]:
    """Yield the active generation a read-only Measure claim may discount.

    Jobs can still be draining after their fence closes. Check its generation's
    ledger, or all rows for a legacy tree with no fence. Recheck
    the fence and the evidence after the caller reads the forward verdict
    so a replacement generation or a new submission intent refuses the claim.

    Raises:
        SlurmClaimConflict: Scheduler ownership is live, unverified, or changed.
    """
    fence = load_slurm_lifecycle(output_dir)
    generation = fence["generation"] if fence is not None else None
    quiescent_active_generation = None
    if fence is not None and fence.get("active") is not False:
        candidate = _fence_retirement_candidate(output_dir)
        if candidate is None or candidate[0] != generation:
            raise SlurmClaimConflict("Cannot confirm that the SLURM generation has ended")
        quiescent_active_generation, checked_rows = candidate
    else:
        checked_rows = read_job_ledger(output_dir, epoch=generation)
        if _ledger_liveness(checked_rows, None):
            raise SlurmClaimConflict("Cannot confirm that the SLURM jobs have ended")

    yield quiescent_active_generation

    if load_slurm_lifecycle(output_dir) != fence or (
        read_job_ledger(output_dir, epoch=generation) != checked_rows
    ):
        raise SlurmClaimConflict("SLURM fence or ledger changed during the Measure claim")


def retire_dead_lifecycle_fence(output_dir: Path) -> str | None:
    """Close an ``active`` fence whose jobs the scheduler reports all ended.

    A finalizer killed for memory or cancelled outside PhenoTypic leaves its
    fence ``active`` forever, and a ``dvc checkout`` of another revision
    restores such a fence wholesale (#281 spec C13). The live-run guard
    (``_refuse_live_slurm_run``) asks the scheduler rather than the flag, so it
    lets the next run through -- but ``initialize_slurm_lifecycle`` then
    refuses to publish a new generation over the stale one, and a SLURM
    re-run, the documented recovery, failed after the mutating half had begun.

    So the mutating half closes the fence first, on the same evidence the guard
    used: :func:`live_slurm_job_ids` is empty, meaning every ledgered job is
    terminal and no unrecorded submission is queued. The close leaves
    ``closed_by`` unset, so ``phenotypic-wait`` never reads it as the old
    generation's publication. A staged retirement also records a controller
    deactivation for that epoch before a new generation can take the fence.

    A fence with **no** ledger row for its generation is never retired
    (:func:`unledgered_active_fence`): the scheduler has nothing to say about
    it, because its submitter may still be preparing the first ``sbatch``.

    The scheduler is queried outside the lifecycle lock, so under the lock the
    fence's generation and its ledger rows are compared with the ones those
    queries judged, and any difference raises rather than closes. That
    **narrows** the race with a concurrent writer; it does not close it.
    ``append_lifecycle_entry`` takes no lifecycle lock, so a row can still
    land between the comparison and the fence write. Only a writer of a
    generation the scheduler has just reported dead could append there, so
    the window is accepted (review of ``64bc246ca``, m9).

    Never call it above the ``--dry-run`` exit: it writes.

    Args:
        output_dir: Run output root.

    Returns:
        The retired generation, or ``None`` when there was nothing to retire:
        no fence, an inactive one, a mode this function does not own, a fence
        with no ledger row, or a fence that may still own a job.

    Raises:
        SlurmFenceChangedError: The fence or its ledger changed during the
            liveness check. A caller must revalidate before mutating the run.
    """
    candidate = _fence_retirement_candidate(output_dir)
    if candidate is None:
        return None
    generation, checked_rows = candidate
    with exclusive_path_lock(lifecycle_lock_path(output_dir), timeout=60.0):
        lifecycle = _retirable_active_fence(output_dir)
        changed = SlurmFenceChangedError(
            f"SLURM generation {generation!r} changed during retirement"
        )
        if (
            lifecycle is None
            or lifecycle["generation"] != generation
            or read_job_ledger(output_dir, epoch=generation) != checked_rows
        ):
            raise changed
        # Every check above is a read; the close is the one write, so it
        # comes only after all of them passed.
        if not _deactivate_generation_locked(output_dir, generation):
            raise changed
        if str(lifecycle.get("mode", "")).startswith("staged-"):
            state = _deactivatable_orchestration(output_dir)
            if state is not None and state.get("epoch") == generation:
                _record_orchestration_deactivation(output_dir, state, "cancelled")
    return generation


def _deactivatable_orchestration(output_dir: Path) -> dict[str, Any] | None:
    """Return the controller state when its run has not yet ended.

    Args:
        output_dir: Run output root.

    Returns:
        The staged controller state, or ``None`` when there is none or its
        phase is already ``complete``, ``failed`` or ``cancelled``.
    """
    state = load_orchestration_state(output_dir)
    if state is None or state.get("phase") in {"complete", "failed", "cancelled"}:
        return None
    return state


def deactivate_orchestration(
    output_dir: Path,
    phase: str = "cancelled",
    *,
    closed_by: str | None = None,
) -> bool:
    """Fence an epoch immediately, without waiting for its controller lock.

    The append-only fence is authoritative over the mutable controller state.
    This lets cancellation stop publication even when a controller is blocked
    inside a scheduler query or submission retry.

    ``closed_by`` is passed only by the finalizer
    (``FENCE_CLOSED_BY_FINALIZER``), so a cancel leaves the fence's close
    reason unset (#281 spec C3).
    """
    state = _deactivatable_orchestration(output_dir)
    if state is None:
        return False
    epoch = str(state.get("epoch", ""))
    with exclusive_path_lock(lifecycle_lock_path(output_dir), timeout=60.0):
        _deactivate_generation_locked(output_dir, epoch, closed_by=closed_by)
    _record_orchestration_deactivation(output_dir, state, phase)
    return True


def _record_orchestration_deactivation(
    output_dir: Path, state: dict[str, Any], phase: str
) -> None:
    """Journal the deactivation before updating its controller state."""
    atomic_append(
        epoch_deactivation_journal_path(output_dir),
        json.dumps(
            {
                "epoch": str(state.get("epoch", "")),
                "phase": phase,
                "timestamp": datetime.now().isoformat(
                    timespec="milliseconds"
                ),
            },
            sort_keys=True,
        )
        + "\n",
    )
    state["phase"] = phase
    save_orchestration_state(output_dir, state)


def cancel_staged_jobs(output_dir: Path) -> list[str]:
    """Fence and cancel every active job recorded for a staged run."""
    state = load_orchestration_state(output_dir)
    if state is None:
        return []
    epoch = str(state.get("epoch", ""))
    result = cancel_generation(
        output_dir,
        epoch,
        run_command=subprocess.run,
    )
    deactivate_orchestration(
        output_dir, "cancelled" if result.quiescent else "cancelling"
    )
    previously_active = set(active_ledger_job_ids(output_dir))
    all_ids = previously_active | set(result.job_ids)
    extra_ids = sorted(all_ids - set(result.job_ids))
    if extra_ids:
        try:
            subprocess.run(["scancel", *extra_ids], check=False)
        except FileNotFoundError:
            pass
    return sorted(all_ids)


def mark_staged_complete(output_dir: Path, epoch: str) -> None:
    """Atomically mark successful remote finalization for *epoch*."""
    assert_active_epoch(output_dir, epoch)
    marker = {
        "epoch": epoch,
        "completed_at": datetime.now().isoformat(timespec="milliseconds"),
    }
    atomic_write_json(staged_completion_path(output_dir), marker)
    with exclusive_path_lock(lifecycle_lock_path(output_dir), timeout=60.0):
        _deactivate_generation_locked(
            output_dir, epoch, closed_by=FENCE_CLOSED_BY_FINALIZER
        )
    state = load_orchestration_state(output_dir)
    if state is not None and state.get("epoch") == epoch:
        state["phase"] = "complete"
        save_orchestration_state(output_dir, state)


def mark_local_staged_complete(output_dir: Path, pipeline_sha256: str) -> None:
    """Atomically mark successful local staged publication."""
    atomic_write_json(
        staged_completion_path(output_dir),
        {
            "mode": "local",
            "pipeline_sha256": pipeline_sha256,
            "completed_at": datetime.now().isoformat(timespec="milliseconds"),
        },
    )


def iter_manifest_entries(path: Path) -> Iterator[StagedManifestEntry]:
    """Yield entries from a staged manifest."""
    yield from load_staged_manifest(path)


def current_slurm_job_id() -> str:
    """Return the current SLURM array-master/job ID."""
    job_id = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get(
        "SLURM_JOB_ID", ""
    )
    if not job_id:
        raise RuntimeError("Staged controller requires SLURM_JOB_ID")
    return job_id


__all__ = [
    "LiveSlurmJobs",
    "Stage4Shard",
    "StagedManifestEntry",
    "active_ledger_job_ids",
    "append_job_ledger",
    "append_stage2_terminal_failure",
    "assert_active_epoch",
    "cancel_staged_jobs",
    "current_slurm_job_id",
    "deactivate_orchestration",
    "epoch_deactivation_journal_path",
    "epoch_is_active",
    "initialize_orchestration",
    "live_slurm_job_ids",
    "load_orchestration_state",
    "load_stage4_worklist",
    "load_staged_manifest",
    "mark_local_staged_complete",
    "mark_staged_complete",
    "mark_job_observed_terminal",
    "new_orchestration_epoch",
    "orchestration_lock_path",
    "orchestration_state_path",
    "quarantine_unchanged_restart_parquets",
    "read_job_ledger",
    "retire_dead_lifecycle_fence",
    "retryable_digest",
    "save_orchestration_state",
    "scheduler_job_is_active",
    "snapshot_inventory_parquets",
    "stage2_failure_journal_path",
    "stage4_worklist_path",
    "staged_completion_path",
    "staged_completion_matches",
    "staged_job_ledger_path",
    "submit_with_intent",
    "terminal_stage2_identities",
    "update_job_dependency",
    "write_stage4_worklist",
    "write_staged_manifest",
]
