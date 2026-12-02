"""
Processing state management for the PhenoTypic CLI.

This module handles loading, saving, and updating the processing state
for resume capability. Uses append-only event log with periodic aggregation.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional, List, TYPE_CHECKING
from datetime import datetime

from ._cli_types import ProcessingState, DatasetState, Dataset, ExecutionConfig
from ._cli_update_state import aggregate_state_from_events
from ._stages import StageTag, run_terminal_stage
from phenotypic.sdk_ import (
    JobMetadataKey,
    ProcessingStateKey,
    migrate_legacy_machine_state,
    processing_state_path,
    resolve_event_log_path,
    resolve_processing_state_path,
    source_image_stem,
)

from ._cli_directory_scanner import image_manifest_digest
from ._cli_staged_resume import pipeline_content_digest

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..sdk_._image_figures import RunInitiation
    from ..sdk_._state_types import RunIdentity

logger = logging.getLogger(__name__)


def _image_manifest_digest_for(config: ExecutionConfig) -> Optional[str]:
    """Return the current manifest fingerprint, or ``None`` without one."""
    cached_digest = getattr(config, "image_manifest_digest", None)
    if cached_digest is not None:
        return cached_digest
    manifest = getattr(config, "image_manifest", None)
    if manifest is None:
        return None
    return image_manifest_digest(manifest)


def save_processing_state(
    state: ProcessingState,
    output_dir: Path
) -> Path:
    """
    Save processing state to JSON file.
    
    This aggregates events from the event log and creates a human-readable
    JSON snapshot of the current processing state.
    
    Args:
        state: ProcessingState object to save
        output_dir: Output directory containing processing_state.json
        
    Returns:
        Path to saved state file
    """
    state_file = processing_state_path(output_dir)
    state_file.parent.mkdir(parents=True, exist_ok=True)

    # Convert state to dictionary
    dataset_entries: dict[str, dict[str, Any]] = {}
    state_dict: dict[str, Any] = {
        ProcessingStateKey.VERSION: state.version,
        ProcessingStateKey.PIPELINE_PATH: str(state.pipeline_path),
        ProcessingStateKey.INPUT_PATH: str(state.input_path),
        ProcessingStateKey.OUTPUT_DIR: str(state.output_dir),
        ProcessingStateKey.TIMESTAMP: state.timestamp.isoformat(),
        ProcessingStateKey.EXECUTION_MODE: state.execution_mode,
        ProcessingStateKey.LAST_UPDATED: state.last_updated.isoformat(),
        ProcessingStateKey.DATASETS: dataset_entries,
        ProcessingStateKey.CONFIG: state.config
    }

    # Spec §4.2: the DEMOTED sets are not written. Writing `completed` is
    # what made schema signal 3 un-dischargeable -- P7 deletes it from the
    # file, the next forward run puts it straight back, and the gate fires
    # again: migrate, run, refused, forever, with `--overwrite` (which
    # destroys the outputs) the only escape.
    #
    # `completed`, `failed` and `errors` are safe to drop because
    # `load_processing_state` re-derives all three from the event log
    # (`aggregate_state_from_events`), which is why §4.2 calls the stored
    # copy "a cache of a cache".
    #
    # **`initial_images` is NOT one of them and is still written.** It is the
    # accepted inventory, not a derived set: `:166` reads it back with the
    # comment "preserve initial_images from stored state", and nothing in the
    # event log can reconstruct it -- an image that was accepted and has not
    # yet emitted an event appears nowhere else. Dropping it emptied every
    # dataset's inventory across one save/load round trip.
    #
    # An earlier version of this comment said all four were droppable,
    # following the task callout's "stop writing the four keys". The callout
    # justified it with "the reader re-aggregates from the event log", which
    # is true of three of them; §4.2 itself demotes only
    # `{completed, failed, started}`.
    #
    # This moves in the SAME commit as the publisher and the gate arming.
    # Splitting them opens the window `test_the_gate_is_armed_exactly_when
    # _the_forward_path_stops_writing_markers` exists to close.
    for dataset_name, ds_state in state.datasets.items():
        dataset_entries[dataset_name] = {
            ProcessingStateKey.INITIAL_IMAGES: list(ds_state.initial_images)
        }
    
    from phenotypic.sdk_ import atomic_write_json
    from phenotypic.sdk_._file_locking import exclusive_path_lock

    lock_path = state_file.with_name(f".{state_file.name}.lock")
    with exclusive_path_lock(lock_path, timeout=60.0):
        atomic_write_json(state_file, state_dict)
    
    return state_file


#: Where a run's initial CLI call is recorded (figures spec §1a): the same
#: three names in ``state.config`` and in ``job_metadata.json``.
RUN_INITIATION_KEYS: tuple[str, str, str] = (
    JobMetadataKey.FIGURES_RUN_DATE,
    JobMetadataKey.INITIATED_AT_UTC,
    JobMetadataKey.INITIATED_PID,
)


def run_initiation_config(initiation: "RunInitiation | None") -> dict[str, Any]:
    """The three entries recording *initiation*, in ``state.config`` or
    ``job_metadata.json``."""
    date_key, at_key, pid_key = RUN_INITIATION_KEYS
    return {
        date_key: initiation.date if initiation is not None else None,
        at_key: initiation.at_utc if initiation is not None else None,
        pid_key: initiation.pid if initiation is not None else None,
    }


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def run_initiation_from_config(config: Any) -> "RunInitiation | None":
    """The run's initial CLI call, from a record of :data:`RUN_INITIATION_KEYS`.

    The date names a folder, so a malformed one reads as unrecorded. A
    malformed timestamp or pid reads as absent, as in a state recorded
    before they were captured.

    Args:
        config: ``state.config``, or the parsed ``job_metadata.json``, which
            records the same three keys.

    Returns:
        The recorded call, or ``None`` when it records none or a malformed
        date. Never raises.
    """
    from phenotypic.sdk_._image_figures import (
        RunInitiation,
        is_initiation_timestamp,
        is_run_date,
    )

    if not isinstance(config, dict):
        return None
    date_key, at_key, pid_key = RUN_INITIATION_KEYS
    date, at_utc, pid = config.get(date_key), config.get(at_key), config.get(pid_key)
    if not is_run_date(date):
        return None
    return RunInitiation(
        date=date,
        at_utc=at_utc if is_initiation_timestamp(at_utc) else None,
        pid=(
            pid
            if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0
            else None
        ),
    )


def recorded_run_initiation(output_dir: Path) -> "RunInitiation | None":
    """The run's initial CLI call, as its processing state records it.

    How a worker in another process learns the run's figure-folder date and
    the call's timestamp and pid (figures spec §1a): the CLI records them in
    ``state.config`` before any worker is submitted or launched, and they
    never travel on a command line. A plain read-only JSON read -- unlike
    :func:`load_processing_state` it neither migrates legacy state nor
    aggregates events -- so it is cheap per image.

    Args:
        output_dir: The run's output root.

    Returns:
        The recorded call, or ``None`` when there is no state or it records
        no valid date. Never raises.
    """
    state = _read_json(resolve_processing_state_path(Path(output_dir)))
    config = state.get(ProcessingStateKey.CONFIG) if isinstance(state, dict) else None
    return run_initiation_from_config(config)


def recorded_terminal_stage(output_dir: Path) -> StageTag:
    """The run's terminal stage, from its processing state (``_stages.run_terminal_stage``).

    A plain read-only JSON read, like :func:`recorded_run_initiation`, for a
    reader that holds only the output root (the dashboard manifest). A run
    with no readable state reads ``"stage3"``, as a pre-#282 state does.

    Args:
        output_dir: The run's output root.
    """
    state = _read_json(resolve_processing_state_path(Path(output_dir)))
    config = state.get(ProcessingStateKey.CONFIG) if isinstance(state, dict) else None
    return run_terminal_stage(config if isinstance(config, dict) else None)


def metadata_run_initiation(output_dir: Path) -> "RunInitiation | None":
    """A measure-mode SLURM invocation's initial call, from ``job_metadata.json``.

    Measure mode keeps no processing state -- the state under its tree is
    the earlier run's -- so its SLURM submitter records the call in the job
    metadata it writes before fan-out (figures spec §1a). Read-only; never
    raises.

    Args:
        output_dir: The run's output root.

    Returns:
        The recorded call, or ``None`` when the metadata is absent, corrupt
        or records no valid date.
    """
    from phenotypic.sdk_ import job_metadata_path

    metadata = _read_json(job_metadata_path(Path(output_dir)))
    return run_initiation_from_config(metadata)


def load_processing_state(output_dir: Path) -> Optional[ProcessingState]:
    """
    Load processing state from JSON file and aggregate latest events.
    
    Args:
        output_dir: Output directory containing processing_state.json
        
    Returns:
        ProcessingState object, or None if no state file exists
    """
    migrate_legacy_machine_state(output_dir)
    state_file = resolve_processing_state_path(output_dir)

    if not state_file.exists():
        return None

    # Load state JSON
    state_dict = json.loads(state_file.read_text(encoding="utf-8"))

    # Parse timestamps
    timestamp = datetime.fromisoformat(state_dict[ProcessingStateKey.TIMESTAMP])
    last_updated = datetime.fromisoformat(state_dict[ProcessingStateKey.LAST_UPDATED])

    # Aggregate latest events from log (sibling of progress/, per D14)
    event_log = resolve_event_log_path(output_dir)
    if event_log.exists():
        datasets_raw = state_dict[ProcessingStateKey.DATASETS]
        inventory = {
            dataset_name: set(
                dataset_state.get(ProcessingStateKey.INITIAL_IMAGES, [])
            )
            for dataset_name, dataset_state in datasets_raw.items()
        }
        state_config = state_dict.get(ProcessingStateKey.CONFIG, {})
        generation_raw = state_config.get("processing_generation")
        latest_states = aggregate_state_from_events(
            event_log,
            inventory=inventory,
            generation=(
                generation_raw
                if isinstance(generation_raw, str) and generation_raw
                else None
            ),
            terminal_stage=run_terminal_stage(state_config),
        )
    else:
        latest_states = {}

    # Merge with stored state (prefer event log as source of truth)
    datasets = {}
    for dataset_name in state_dict[ProcessingStateKey.DATASETS].keys():
        ds_dict = state_dict[ProcessingStateKey.DATASETS][dataset_name]
        if dataset_name in latest_states:
            # Use aggregated state from event log, but preserve initial_images from stored state
            event_state = latest_states[dataset_name]
            event_state.initial_images = set(ds_dict.get(ProcessingStateKey.INITIAL_IMAGES, []))
            datasets[dataset_name] = event_state
        else:
            # Fallback to stored state
            ds_dict = state_dict[ProcessingStateKey.DATASETS][dataset_name]
            datasets[dataset_name] = DatasetState(
                completed=set(ds_dict.get(ProcessingStateKey.COMPLETED, [])),
                failed=set(ds_dict.get(ProcessingStateKey.FAILED, [])),
                errors=ds_dict.get(ProcessingStateKey.ERRORS, {}),
                initial_images=set(ds_dict.get(ProcessingStateKey.INITIAL_IMAGES, []))
            )

    # Create ProcessingState object
    state = ProcessingState(
        version=state_dict[ProcessingStateKey.VERSION],
        pipeline_path=Path(state_dict[ProcessingStateKey.PIPELINE_PATH]),
        input_path=Path(state_dict[ProcessingStateKey.INPUT_PATH]),
        output_dir=Path(state_dict[ProcessingStateKey.OUTPUT_DIR]),
        timestamp=timestamp,
        execution_mode=state_dict[ProcessingStateKey.EXECUTION_MODE],
        last_updated=last_updated,
        datasets=datasets,
        config=state_dict[ProcessingStateKey.CONFIG]
    )
    
    return state


def create_initial_state(
    config: ExecutionConfig,
    datasets: List[Dataset],
    output_dir: Path,
    *,
    identity: "RunIdentity",
) -> ProcessingState:
    """
    Create initial processing state for a new run.

    ``identity`` is **required and keyword-only**, and that is deliberate.
    Before P2 this function minted its own ``uuid4().hex``; a default here
    would let a caller silently fall back to one, and a run whose generation
    is a uuid is a run that cannot be fenced (spec D3). Required means the
    four minting sites this change consolidates cannot quietly become five.

    **This function does not mint.** ``mint_run_identity`` bumps and persists
    the restart epoch, so calling it twice in one invocation burns an epoch
    (CAN-21). The entry point mints once and threads the value down; this is
    one of the places it lands.

    Args:
        config: Execution configuration
        datasets: List of datasets to process
        output_dir: Output directory
        identity: The invocation's already-minted run identity.

    Returns:
        New ProcessingState object
    """
    # Initialize dataset states with initial image list
    dataset_states = {}
    for dataset in datasets:
        initial_images = {img.name for img in dataset.images}
        dataset_states[dataset.name] = DatasetState(initial_images=initial_images)
    
    # Create state object
    state = ProcessingState(
        version="3.0.0",
        pipeline_path=config.pipeline_json,
        input_path=config.input_path,
        output_dir=output_dir,
        timestamp=datetime.now(),
        execution_mode="slurm" if config.is_slurm_mode() else "local",
        last_updated=datetime.now(),
        datasets=dataset_states,
        config={
            "image_type": config.image_type,
            "nrows": config.nrows,
            "ncols": config.ncols,
            "bit_depth": config.bit_depth,
            "detect_mode": config.detect_mode,
            "drop_originals": config.drop_originals,
            "n_jobs": config.n_jobs,
            "slurm_args": config.slurm_args,
            "ext": config.ext,
            "process_only_layer": config.process_only_layer,
            "process_format": config.process_format,
            "include_dataset_column": config.include_dataset_column,
            "overlay_alpha": config.overlay_alpha,
            "save_overlays": config.save_overlays,
            "no_qc": config.no_qc,
            "pipeline_sha256": (
                (getattr(config, "pipeline_identity", None) or {}).get("sha256")
                if config.embed_stage == "gpu" and config.pipeline_identity
                else pipeline_content_digest(config.pipeline_json)
                if config.pipeline_json.is_file() else None
            ),
            "image_manifest_digest": _image_manifest_digest_for(config),
            "staged_stage3_markers": config.staged_stage3_markers,
            # Where the run embeds (#282 spec §4.1): configuration, not
            # tracked state, and never in the work id. A state without it
            # reads as "inline". A continuation under `auto` adopts it, and
            # an explicit --embed-stage that differs is refused (U12, R3,
            # `_cli_embed_stage.adopt_recorded_embed_stage`).
            "embed_stage": config.embed_stage,
            "success_markers_required": True,
            # D3: content-derived, not `uuid4().hex`. Same inputs -> same
            # token, so a worker starting cold fences itself correctly
            # against a run it has never read.
            "processing_generation": identity.processing_generation,
            # P1's `requires_conversion` signal 4 is the ABSENCE of this key,
            # so until this line existed the gate fired on signal 4 for every
            # tree the current build wrote. A bisect between P1 and here
            # lands in that window.
            #
            # It closes signal 4 and ONLY signal 4 (gate SPEC-B3). Signals 1
            # and 3 still fire on a forward tree, because this writer emits
            # `image_complete/` and `datasets.<ds>.completed`; retiring those
            # is §4.2's work in P3+. The earlier wording here claimed the
            # gate no longer fires at all, which overstated one line into a
            # whole-gate guarantee.
            "restart_epoch": identity.restart_epoch,
            # The run's initial CLI call -- figure-folder date, UTC timestamp,
            # pid: recorded once here and reused on resume, so every image and
            # stage writes one folder (figures spec §1a). Configuration, not
            # tracked progress state.
            **run_initiation_config(config.run_initiation),
            **embed_revisions_config(config),
        }
    )
    
    return state


def embed_revisions_config(config: ExecutionConfig) -> dict:
    """``{"embed_revisions": {hf_id: commit}}`` for a Stage-4 run, else ``{}`` (U5, #282 P5 T2).

    The revisions resolved at the run's first invocation
    (``_cli_embed_stage.pin_embed_revisions``). Recorded so a continuation,
    local or on SLURM, reuses them (``recorded_embed_revisions``) and every
    local Stage 4 loads them. Configuration, never in the work id. A run
    that embeds inline records nothing.
    """
    revisions = getattr(config, "embed_revisions", None)
    if revisions is None:
        return {}
    return {"embed_revisions": dict(revisions)}


def update_state_from_events(state: ProcessingState, output_dir: Path) -> ProcessingState:
    """
    Update processing state by aggregating events from event log.
    
    Args:
        state: Current processing state
        output_dir: Output directory containing event log

    Returns:
        Updated ProcessingState object
    """
    event_log = resolve_event_log_path(output_dir)
    
    if event_log.exists():
        # Aggregate events
        latest_states = aggregate_state_from_events(
            event_log,
            inventory={
                name: dataset.initial_images
                for name, dataset in state.datasets.items()
            },
            generation=(
                str(state.config["processing_generation"])
                if state.config.get("processing_generation")
                else None
            ),
            terminal_stage=run_terminal_stage(state.config),
        )
        
        # Update dataset states
        for dataset_name, new_state in latest_states.items():
            prior = state.datasets.get(dataset_name)
            if prior is not None:
                new_state.initial_images = set(prior.initial_images)
            state.datasets[dataset_name] = new_state
    
    # Update last_updated timestamp
    state.last_updated = datetime.now()
    
    return state


def validate_resume_compatibility(
    state: ProcessingState,
    config: ExecutionConfig
) -> tuple[bool, Optional[str]]:
    """
    Check if current config is compatible with saved state for resume.
    
    Args:
        state: Saved processing state
        config: Current execution config
        
    Returns:
        Tuple of (is_compatible, error_message)
        If compatible, error_message is None
    """
    saved_digest = state.config.get("pipeline_sha256")
    if saved_digest is not None:
        submitted = (
            (getattr(config, "pipeline_identity", None) or {}).get("sha256")
            if getattr(config, "embed_stage", None) == "gpu"
            else None
        )
        current_digest = submitted or pipeline_content_digest(config.pipeline_json)
        if saved_digest != current_digest:
            return False, "Pipeline contents changed since the original run"
    else:
        if state.pipeline_path != config.pipeline_json:
            return False, (
                f"Pipeline mismatch: saved={state.pipeline_path}, "
                f"current={config.pipeline_json}"
            )
        logger.warning(
            "Resume state predates pipeline content fingerprints; "
            "falling back to path-based pipeline compatibility"
        )
    
    # Check input path
    if not getattr(config, "measure_only", False) and state.input_path != config.input_path:
        return False, f"Input path mismatch: saved={state.input_path}, current={config.input_path}"

    if not getattr(config, "measure_only", False):
        saved_manifest_digest = state.config.get("image_manifest_digest")
        try:
            current_manifest_digest = _image_manifest_digest_for(config)
        except OSError as exc:
            return False, (
                f"Image manifest {getattr(config, 'image_manifest', None)} cannot be read, so "
                f"the approved image set cannot be re-derived: {exc}"
            )
        if saved_manifest_digest != current_manifest_digest:
            return False, (
                "Image manifest mismatch: "
                f"saved={saved_manifest_digest}, current={current_manifest_digest}"
            )
    
    # Check image type
    if state.config.get("image_type") != config.image_type:
        return False, f"Image type mismatch: saved={state.config.get('image_type')}, current={config.image_type}"

    for key in (
        "bit_depth",
        "detect_mode",
        "include_dataset_column",
        "overlay_alpha",
        "drop_originals",
        "save_overlays",
        "process_format",
    ):
        if key not in state.config:
            continue
        current_value = getattr(config, key)
        if state.config.get(key) != current_value:
            return (
                False,
                f"{key} mismatch: saved={state.config.get(key)}, "
                f"current={current_value}",
            )
    
    # Check grid dimensions for GridImage
    if config.image_type == "GridImage":
        if state.config.get("nrows") != config.nrows:
            return False, f"Grid rows mismatch: saved={state.config.get('nrows')}, current={config.nrows}"
        if state.config.get("ncols") != config.ncols:
            return False, f"Grid cols mismatch: saved={state.config.get('ncols')}, current={config.ncols}"

    # Check process-only layer. Process mode writes one layer to the mirrored
    # image path, so changing layers during resume would mix file semantics.
    saved_process_only_layer = state.config.get("process_only_layer")
    if saved_process_only_layer != config.process_only_layer:
        return (
            False,
            "Process-only layer mismatch: "
            f"saved={saved_process_only_layer}, current={config.process_only_layer}",
        )

    return True, None


def get_remaining_images_for_datasets(
    state: ProcessingState,
    datasets: List[Dataset],
    retry_failures: bool = False,
    *,
    config: ExecutionConfig | None = None,
    output_dir: Path | None = None,
) -> List[Dataset]:
    """
    Get datasets with only remaining (unprocessed) images for resume.
    
    Args:
        state: Current processing state
        datasets: Full list of datasets
        retry_failures: If True, include terminally failed images in remaining.
        config: Current execution configuration. When provided with
            ``output_dir``, exact terminal outcomes come only from the durable
            terminal-failure journal.
        output_dir: Output root containing the terminal-failure journal.
        
    Returns:
        List of Dataset objects with only unprocessed images
    """
    from ._cli_failure_tracker import terminal_failure_index, work_id_for_image

    remaining_datasets = []
    authoritative_failures = (
        terminal_failure_index(output_dir)
        if config is not None and output_dir is not None
        else {}
    )
    
    for dataset in datasets:
        ds_state = state.datasets.get(dataset.name, DatasetState())
        
        newly_admitted: list[Path] = []
        pending_images: list[Path] = []
        retry_images: list[Path] = []
        for image in dataset.images:
            work_id: str | None = None
            if (
                config is not None
                and output_dir is not None
                and not getattr(config, "measure_only", False)
            ):
                try:
                    work_id, _ = work_id_for_image(config, dataset.name, image)
                except OSError:
                    # Identity could not be established. It cannot match an
                    # authoritative terminal record and therefore stays pending.
                    logger.warning(
                        "Could not calculate work identity for %s/%s",
                        dataset.name,
                        image.name,
                        exc_info=True,
                    )
                if work_id is not None and state.config.get(
                    "success_markers_required", False
                ):
                    from ._cli_completion import valid_image_success

                    if valid_image_success(
                        output_dir,
                        dataset=dataset.name,
                        image_stem=source_image_stem(image),
                        work_id=work_id,
                    ):
                        continue
                elif image.name in ds_state.completed:
                    continue
            elif image.name in ds_state.completed:
                continue

            if work_id is not None and work_id in authoritative_failures:
                if retry_failures:
                    retry_images.append(image)
                continue
            elif not retry_failures and config is None:
                # Compatibility behavior for direct legacy callers. Schema-3
                # CLI selection always supplies config/output and never trusts
                # DatasetState.failed as terminal authority.
                if image.name in ds_state.failed:
                    continue
            if image.name not in ds_state.initial_images:
                newly_admitted.append(image)
            else:
                pending_images.append(image)

        remaining_images = [
            *sorted(newly_admitted, key=lambda item: item.as_posix()),
            *sorted(pending_images, key=lambda item: item.as_posix()),
            *sorted(retry_images, key=lambda item: item.as_posix()),
        ]

        if not remaining_images:
            continue

        remaining_dataset = Dataset(
            name=dataset.name,
            images=remaining_images,
            input_dir=dataset.input_dir,
            output_dir=dataset.output_dir
        )
        remaining_datasets.append(remaining_dataset)
    
    return remaining_datasets


def exclude_terminal_failures_for_datasets(
    datasets: List[Dataset],
    config: ExecutionConfig,
    output_dir: Path,
) -> tuple[List[Dataset], int]:
    """Remove exact matching terminal computations from a worklist."""
    from ._cli_failure_tracker import terminal_failure_index, work_id_for_image

    terminal = terminal_failure_index(output_dir)
    if not terminal or config.retry_failures:
        return datasets, 0

    filtered: List[Dataset] = []
    skipped = 0
    for dataset in datasets:
        images: List[Path] = []
        for image in dataset.images:
            try:
                work_id, _ = work_id_for_image(config, dataset.name, image)
            except OSError:
                images.append(image)
                continue
            if work_id in terminal:
                skipped += 1
            else:
                images.append(image)
        if images:
            filtered.append(
                Dataset(
                    name=dataset.name,
                    images=images,
                    input_dir=dataset.input_dir,
                    output_dir=dataset.output_dir,
                )
            )
    return filtered, skipped
