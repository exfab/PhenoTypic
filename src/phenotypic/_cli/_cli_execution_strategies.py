"""
Execution strategies for the PhenoTypic CLI.

This module implements the Strategy pattern for different execution modes:
- LocalParallelStrategy: joblib-based local parallelization
- AutonomousSLURMStrategy: SLURM cluster execution with array jobs via direct sbatch
"""

from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, TYPE_CHECKING
from uuid import uuid4

import click
from joblib import Parallel, delayed

if TYPE_CHECKING:
    from ._cli_staged_orchestration import StagedManifestEntry

from ._cli_types import (
    Dataset,
    DatasetResults,
    ExecutionConfig,
    ExecutionResults,
    ImageFailure,
)
from phenotypic._core._provenance import pipeline_source_identity
from ._cli_output_manager import OutputManager
from ._cli_process_single import process_single_image_core
from ._cli_utils import input_read_settings
from phenotypic.sdk_.slurm import get_slurm_array_limit
from phenotypic.sdk_._file_locking import exclusive_path_lock
from ._cli_slurm_array_scripts import (
    generate_all_array_job_scripts,
    generate_terminal_finalizer_script,
)
from ._cli_slurm_submission import submit_slurm_script_chain
from ._cli_slurm_lifecycle import (
    initialize_slurm_lifecycle,
    mirror_job_to_metadata,
    new_slurm_generation,
)
from ._cli_update_state import (
    append_event,
    append_completion_event,
)
from ._cli_failure_tracker import (
    PerImageScientificError,
    WorkIdentity,
    append_failure,
    append_terminal_failure,
    work_id_for_image,
    work_identity_for_image,
)
from ._cli_embed_stage import apply_stage4_counts, defers_embeddings
from ._stages import STAGE_MEASURE
from ._cli_reference import ReferencePin
from ._cli_completion import (
    image_data_artifact,
    image_measurement_artifact,
    publish_image_success,
)
from ._dashboard import generate_dashboard, regenerate_dashboard_artifacts

from ._cli_constants import MAX_TRACEBACK_LINES
from phenotypic.sdk_ import (
    JobMetadataKey,
    dashboard_html_path,
    event_log_path,
    atomic_write_bytes,
    atomic_write_json,
    job_metadata_path,
    progress_dir,
    source_image_stem,
)
from phenotypic.sdk_._io_constants import GUI_RECORD_GENERATION_ENV_VAR

logger = logging.getLogger(__name__)


@contextmanager
def _local_state_lock(output_dir: Path):
    """Hold the run's processing-state lock: the serialisation every local record write takes."""
    from phenotypic.sdk_ import resolve_processing_state_path

    state_path = resolve_processing_state_path(output_dir)
    lock_path = state_path.with_name(f".{state_path.name}.lock")
    with exclusive_path_lock(lock_path, timeout=60.0):
        yield


@contextmanager
def _local_epoch_ownership(config: ExecutionConfig, output_dir: Path):
    """Fence a local authoritative write against later invocations."""
    from ._cli_state_management import load_processing_state

    with _local_state_lock(output_dir):
        state = load_processing_state(output_dir)
        expected = config.processing_generation
        if state is None and not expected:
            yield
            return
        if (
            state is None
            or not expected
            or state.config.get("processing_generation") != expected
        ):
            raise RuntimeError("Local lifecycle epoch is stale")
        yield


def recorded_pipeline_sha256(config: ExecutionConfig) -> str | None:
    """The pipeline file's sha256 as the CLI computed it once (``pipeline_identity``), or ``None``.

    The one producer of a local measure pass's pipeline digest (#282 P6
    review M6): the measure core and the republish Stage 4 both take it
    rather than each re-hashing the file.
    """
    identity = getattr(config, "pipeline_identity", None)
    sha = identity.get("sha256") if isinstance(identity, dict) else None
    return sha if isinstance(sha, str) and sha else None


def _record_local_terminal_failure(
    config: ExecutionConfig,
    output_dir: Path,
    dataset: str,
    image_path: Path,
    exception: Exception,
    traceback_text: str,
    attempt_id: str,
    *,
    work_identity: tuple[str, str] | None = None,
) -> bool:
    """Commit a caught scientific failure for an exact local computation.

    Under the local epoch ownership, except in ``--mode measure``, which
    takes only the processing-state lock, as its republish Stage 4 does
    (#282 P6 review M3). Measure mode keeps no run state, and its
    content-derived generation is the forward run's only when its pipeline
    is, so the generation compare refused every measure failure of another
    pipeline: a measure-step failure went unjournalled while a Stage-4
    failure of the same invocation was journalled. Fencing is otherwise as
    #281 left it (U19): no lease against a concurrent invocation.
    """
    if not isinstance(exception, PerImageScientificError):
        return False
    if work_identity is None:
        try:
            work_identity = work_id_for_image(config, dataset, image_path)
        except OSError:
            logger.error(
                "Could not calculate terminal work identity", exc_info=True
            )
            return False
    work_id, relative_path = work_identity
    try:
        lifecycle_epoch = config.processing_generation
        lifecycle_epoch = lifecycle_epoch or "local-unfenced"
        measure_only = getattr(config, "measure_only", False)
        ownership = (
            _local_state_lock(output_dir)
            if measure_only
            else _local_epoch_ownership(config, output_dir)
        )
        with ownership:
            return append_terminal_failure(
                output_dir,
                work_id=work_id,
                dataset=dataset,
                relative_image_path=relative_path,
                failed_stage=exception.stage,
                exception=exception.cause,
                attempt_id=attempt_id,
                lifecycle_epoch=lifecycle_epoch,
                traceback=traceback_text,
                measure_pass="local" if measure_only else None,
            )
    except RuntimeError:
        logger.warning("Stale local worker cannot commit terminal failure")
        return False


def _publish_local_image_success(
    config: ExecutionConfig,
    output_manager: OutputManager,
    output_dir: Path,
    dataset: str,
    image_path: Path,
    attempt_id: str,
    *,
    work_identity: tuple[str, str] | None = None,
) -> None:
    """Write the general marker after all required local artifacts exist."""
    if work_identity is None:
        work_identity = work_id_for_image(config, dataset, image_path)
    work_id, relative_path = work_identity
    if config.process_only_layer is not None:
        from ._cli_process_only import process_only_output_path

        artifacts = {
            "process_output": process_only_output_path(
                output_dir,
                image_path,
                config.input_path,
                config.process_only_layer,
                fmt=config.process_format,
                in_place=config.in_place,
            )
        }
        mode = "process"
    else:
        data_key, data_path = image_data_artifact(
            output_dir,
            output_manager,
            dataset,
            source_image_stem(image_path),
        )
        artifacts = {
            "measurements": image_measurement_artifact(
                output_dir, dataset, source_image_stem(image_path)
            ),
            data_key: data_path,
        }
        if output_manager.save_overlays:
            artifacts["overlay"] = output_manager.get_output_path(
                dataset, "overlays", source_image_stem(image_path)
            )
        mode = "full"
    lifecycle_epoch = config.processing_generation
    lifecycle_epoch = lifecycle_epoch or "local-unfenced"
    with _local_epoch_ownership(config, output_dir):
        publish_image_success(
            output_dir,
            work_id=work_id,
            dataset=dataset,
            relative_image_path=relative_path,
            image_stem=source_image_stem(image_path),
            mode=mode,
            attempt_id=attempt_id,
            lifecycle_epoch=lifecycle_epoch,
            artifacts=artifacts,
        )


def _write_slurm_image_task_mapping(
    metadata_path: Path,
    image_task_mapping: Dict[str, List[str]],
) -> None:
    """Merge the initial array mapping without losing concurrent job records.

    Args:
        metadata_path: Canonical scheduler metadata path.
        image_task_mapping: Array-task keys mapped to dataset and image names.
    """
    metadata_lock = metadata_path.with_name(f".{metadata_path.name}.lock")
    with exclusive_path_lock(metadata_lock, timeout=60.0):
        job_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        job_metadata[JobMetadataKey.IMAGE_TASK_MAPPING] = image_task_mapping
        atomic_write_json(metadata_path, job_metadata)


def _truncate_error_message(
    error_msg: str, max_lines: int = MAX_TRACEBACK_LINES
) -> str:
    """
    Truncate error messages to prevent event log bloat.

    For long error messages (e.g., full stack traces), keep first and last
    few lines and truncate middle.

    Args:
        error_msg: Error message to truncate
        max_lines: Maximum number of lines to keep (default: MAX_TRACEBACK_LINES)

    Returns:
        Truncated error message
    """
    lines = error_msg.split("\n")
    if len(lines) <= max_lines:
        return error_msg

    # Keep first 5 and last 5 lines
    kept_lines = lines[:5] + ["... (truncated) ..."] + lines[-5:]
    return "\n".join(kept_lines)


def _report_gpu_pipeline_device(console: Any) -> str:
    """Resolve the device a GPU pipeline's ``device="auto"`` will use, and say so.

    With no accelerator, ``resolve_device`` falls back to CPU rather than
    raising, so the run proceeds; this line tells the user up front that the
    GPU operations will be slow, instead of printing ``GPU detected: cpu``.

    Args:
        console: A ``rich`` console to print the one-line report on.

    Returns:
        The resolved device string (``"cpu"`` when no accelerator exists).

    Raises:
        RuntimeError: PyTorch is not installed.
    """
    try:
        from phenotypic.detect.nn._helper._checkpoint_manager import (
            resolve_device,
        )

        device = resolve_device("auto")
    except ImportError:
        raise RuntimeError(
            "Pipeline contains GPU-accelerated operations but PyTorch "
            "is not installed. Install with: pip install phenotypic[torch]"
        )
    if device == "cpu":
        console.print(
            "[yellow]No GPU/accelerator detected — GPU operations "
            "will run on CPU (much slower)[/yellow]"
        )
    else:
        console.print(f"[green]✓ GPU detected: {device}[/green]")
    return device


def gpu_pipeline_slurm_args(slurm_args: Dict[str, Any]) -> Dict[str, Any]:
    """The ``--slurm`` profile a non-staged GPU pipeline is submitted with.

    Adds the default GPU request (``with_default_gpu_request``) and refuses a
    partition ``sinfo`` positively lists as GPU-less. An explicit
    ``slurm_gpus_per_node=0`` requests no GPU (the detectors then fall back to
    CPU), so a CPU partition is what the user asked for and is not refused --
    the same skip as the run preflight's ``check_gpu_partition``.

    Args:
        slurm_args: The user's ``--slurm`` profile.

    Returns:
        A new profile carrying the GPU request, or none for an explicit ``0``.

    Raises:
        RuntimeError: A GPU is requested and the partition has no GPUs.
    """
    from phenotypic.sdk_.slurm import (
        effective_sbatch_option,
        with_default_gpu_request,
    )

    requested = with_default_gpu_request(slurm_args)
    if effective_sbatch_option(requested, "gpus-per-node") in (None, "0"):
        return requested
    # The partition sbatch will use, in either spelling (review E3).
    partition = effective_sbatch_option(requested, "partition")
    if partition:
        # The shared check refuses only when sinfo positively lists the
        # partition's GRES and none is a GPU; an unknown partition, a hidden
        # one, or an absent or failing sinfo proceeds, and sbatch reports the
        # real fault (spec F18, review E5/E6).
        from phenotypic.sdk_.slurm._config import partition_gres_error

        gres_error = partition_gres_error(partition)
        if gres_error is not None:
            raise RuntimeError(
                f"Pipeline contains GPU operations but {gres_error}. "
                "Use --slurm slurm_partition=<gpu-partition>."
            )
    return requested


class ExecutionStrategy(ABC):
    """Base class for execution strategies."""

    def __init__(self, config: ExecutionConfig, output_manager: OutputManager):
        """
        Initialize execution strategy.

        Args:
            config: Execution configuration
            output_manager: Output file manager
        """
        self.config = config
        self.output_manager = output_manager

    @abstractmethod
    def execute(
        self, datasets: List[Dataset], output_dir: Path
    ) -> ExecutionResults:
        """
        Execute processing for all datasets.

        Args:
            datasets: List of datasets to process
            output_dir: Base output directory

        Returns:
            Execution results with per-dataset statistics
        """
        pass


class LocalParallelStrategy(ExecutionStrategy):
    """Joblib-based local parallel execution."""

    def execute(
        self, datasets: List[Dataset], output_dir: Path
    ) -> ExecutionResults:
        """
        Execute processing locally with joblib parallelization.

        Args:
            datasets: List of datasets to process
            output_dir: Base output directory

        Returns:
            Execution results with success/failure statistics
        """
        start_time = datetime.now()
        event_log = event_log_path(output_dir)
        measure_only = bool(self.config.measure_only)

        # Flatten all images across datasets
        all_tasks = []
        for dataset in datasets:
            for image_path in dataset.images:
                all_tasks.append((dataset, image_path))

        if measure_only:
            logger.info(
                "Measure-only rerun: %d image stores across %d datasets",
                len(all_tasks),
                len(datasets),
            )

        # Show dataset breakdown with rich
        from rich.console import Console

        console = Console()
        header = (
            "Measuring Stores (Rerun)" if measure_only else "Processing Images"
        )
        console.print(f"\n[bold cyan]{header}[/bold cyan]")
        console.rule(style="cyan")

        for dataset in datasets:
            console.print(
                f"  Dataset: [cyan]{dataset.name}[/cyan] "
                f"([white]{len(dataset.images)} images[/white])"
            )

        console.rule(style="cyan")
        console.print(
            f"  Total: [bold]{len(all_tasks)} images[/bold] across "
            f"[bold]{len(datasets)} datasets[/bold]\n"
        )

        # Under deferral (#282) every image gets its one identity for this
        # invocation here, once (review I4): the core is handed it, and so is
        # Stage 4 after the core, so no input is hashed twice and no work id
        # is recomputed after Stages 1-3.
        #
        # The no-detector continuation (#282 P4 T4, plan review C1): an image
        # that finished Stages 1-3 skips the core, which would re-measure it
        # and drop its Stage-4 signals; Stage 4 below picks it up. It counts
        # as the core's success, as the staged strategy's Stage 3 counts it,
        # only when Stage 4 will take it (review M5): an image already done,
        # or a skipped terminal failure, is not this invocation's work.
        deferring_run = (
            defers_embeddings(self.config)
            and not measure_only
            and not self.config.process_only_layer
        )
        # Measure mode under deferral (#282 P6 T1, U8): the core carries the
        # old embeddings and defers the republish; Stage 4 below re-embeds
        # and republishes every store it measured. Each store's measure work
        # id is computed once, here, so a measure-step failure and a Stage-4
        # failure of one invocation journal under the same id.
        republishing = defers_embeddings(self.config) and measure_only
        stage4_entries: dict = {}
        core_tasks = all_tasks
        core_done: list[tuple[str, str, bool, str]] = []
        if deferring_run or republishing:
            from . import _cli_stage4_worker

            stage4_entries = _cli_stage4_worker.stage4_entries(
                self.config, all_tasks, n_jobs=self.config.n_jobs
            )
        if deferring_run and self.config.resume:
            core_datasets, stage4_only = _cli_stage4_worker.split_stage4_pending(
                datasets, output_dir, stage4_entries
            )
            needs_core = {
                (dataset.name, image_path)
                for dataset in core_datasets
                for image_path in dataset.images
            }
            core_done = [
                (entry.dataset, entry.image_name, True, "")
                for entry in _cli_stage4_worker.without_terminal_failures(
                    self.config, output_dir, stage4_only
                )
            ]
            core_tasks = [
                (dataset, image_path)
                for dataset, image_path in all_tasks
                if (dataset.name, image_path) in needs_core
            ]
            if stage4_only:
                console.print(
                    f"  {len(stage4_only)} image(s) need Stage 4 only"
                )

        from ._cli_validation import pipeline_requires_gpu

        # Measure mode skips detection entirely; no pipeline ops are applied,
        # so GPU allocation is never required.
        has_gpu_ops = (
            False
            if measure_only
            else pipeline_requires_gpu(self.config.pipeline_json)
        )

        if has_gpu_ops:
            _report_gpu_pipeline_device(console)

            # Sequential on CPU too: each loky worker would hold its own copy
            # of the model, and torch already threads a CPU forward pass.
            effective_n_jobs = 1
            console.print(
                "[yellow]Pipeline contains GPU operations — "
                "forcing sequential execution (n_jobs=1)[/yellow]"
            )
        else:
            effective_n_jobs = self.config.n_jobs

        if self.config.process_only_layer:
            worker = self._process_single_local_apply_only
        elif measure_only:
            worker = self._process_single_local_measure
        else:
            worker = self._process_single_local
        results = Parallel(n_jobs=effective_n_jobs, verbose=11)(
            delayed(worker)(
                dataset,
                image_path,
                output_dir,
                event_log,
                **(
                    {"entry": stage4_entries[(dataset.name, image_path)]}
                    if stage4_entries
                    else {}
                ),
            )
            for dataset, image_path in core_tasks
        )
        results = [*results, *core_done]

        # Aggregate results by dataset
        dataset_results = self._aggregate_results(datasets, results)
        stage4: dict[str, tuple[int, int]] | None = None
        if deferring_run:
            # Stage 4 (#282 P4 T3): this loop was the run's Stage 3. An image
            # counts completed only once Stage 4 published its record.
            stage4 = _cli_stage4_worker.run_local_stage4(
                self.config,
                self.output_manager,
                output_dir,
                datasets,
                stage4_entries,
            )
        elif republishing:
            # Stage 4 over the stores this loop measured; its failures join
            # the measure failures, which become the CLI's `measure_failed`.
            measured = {(name, image) for name, image, ok, _ in results if ok}
            stage4 = _cli_stage4_worker.run_local_stage4(
                self.config,
                self.output_manager,
                output_dir,
                [
                    Dataset(
                        name=dataset.name,
                        images=[
                            image
                            for image in dataset.images
                            if (dataset.name, image.name) in measured
                        ],
                        input_dir=dataset.input_dir,
                        output_dir=dataset.output_dir,
                    )
                    for dataset in datasets
                ],
                stage4_entries,
                republish=True,
            )
        if stage4 is not None:
            counts = {
                name: {"completed": r.completed, "failed": r.failed}
                for name, r in dataset_results.items()
            }
            apply_stage4_counts(counts, stage4)
            for name, r in dataset_results.items():
                r.completed = counts[name]["completed"]
                r.failed = counts[name]["failed"]

        end_time = datetime.now()

        # Generate progress manifest and dashboard (local mode — runs once)
        try:
            datasets_inventory = self.config.full_dataset_inventory or {
                ds.name: [image.name for image in ds.images] for ds in datasets
            }
            datasets_totals = {
                name: len(images)
                for name, images in datasets_inventory.items()
            }
            start_iso = start_time.isoformat(timespec="milliseconds")
            if self.config.process_only_layer:
                # Manifest only — no dashboard HTML, no aggregation (D13).
                from ._dashboard._manifest_builder import build_manifest

                build_manifest(
                    output_dir=output_dir,
                    progress_dir=progress_dir(output_dir),
                    datasets=datasets_totals,
                    execution_mode="local",
                    start_time=start_iso,
                    input_path=source_image_stem(self.config.input_path),
                    gui_record_generation=os.environ.get(
                        GUI_RECORD_GENERATION_ENV_VAR
                    ),
                    dataset_inventory=datasets_inventory,
                    processing_generation=self.config.processing_generation,
                )
            else:
                local_job_meta: dict = {
                    JobMetadataKey.START_TIME: start_iso,
                    JobMetadataKey.INPUT_PATH: source_image_stem(
                        self.config.input_path
                    ),
                    JobMetadataKey.EXECUTION_MODE: "local",
                    JobMetadataKey.GUI_RECORD_GENERATION: os.environ.get(
                        GUI_RECORD_GENERATION_ENV_VAR
                    ),
                    JobMetadataKey.PROCESSING_GENERATION: (
                        self.config.processing_generation
                    ),
                    JobMetadataKey.DATASETS: {
                        name: {"total": len(images), "images": images}
                        for name, images in datasets_inventory.items()
                    },
                }
                regenerate_dashboard_artifacts(
                    output_dir,
                    local_job_meta,
                    datasets_totals,
                )
        except Exception:
            logger.debug(
                "Failed to generate progress dashboard", exc_info=True
            )

        return ExecutionResults(
            datasets=dataset_results,
            total_images=len(all_tasks),
            total_completed=sum(r.completed for r in dataset_results.values()),
            total_failed=sum(r.failed for r in dataset_results.values()),
            execution_mode="local",
            start_time=start_time,
            end_time=end_time,
        )

    def _process_single_local(
        self,
        dataset: Dataset,
        image_path: Path,
        output_dir: Path,
        event_log: Path,
        entry: "StagedManifestEntry | None" = None,
    ) -> tuple[str, str, bool, str]:
        """
        Process single image locally.

        *entry*, under deferral, carries the image's one identity for the
        invocation (#282 review I4); without it the identity is computed
        here, once, before the apply.

        Returns:
            Tuple of (dataset_name, image_name, success, error_message)
        """
        attempt_id = uuid4().hex
        # Under deferral this core is the run's Stage 3: it writes no record,
        # and its events are tagged so a Stage-3 completion is progress, not
        # completion (#282 P4 T2). An inline run's events stay untagged.
        deferring = defers_embeddings(self.config)
        stage = STAGE_MEASURE if deferring else None
        # Log "started" event
        append_event(
            event_log, dataset.name, image_path.name, "started", stage=stage
        )

        work_identity: tuple[str, str] | None = None

        try:
            read_kwargs = input_read_settings(
                self.config.bit_depth, self.config.detect_mode
            )

            # Process. One identity per image, before the apply: its reference
            # digest pins the context, and its work-id is what is published.
            if entry is not None:
                identity = WorkIdentity(
                    entry.work_id,
                    entry.relative_image_path,
                    entry.reference_digest,
                )
            else:
                identity = work_identity_for_image(
                    self.config, dataset.name, image_path
                )
            work_identity = (identity.work_id, identity.relative_path)
            process_single_image_core(
                pipeline_path=self.config.pipeline_json,
                image_path=image_path,
                output_dir=output_dir,
                dataset_name=dataset.name,
                image_type=self.config.image_type,
                read_kwargs=read_kwargs,
                output_manager=self.output_manager,
                cli_nrows=self.config.nrows,
                drop_originals=self.config.drop_originals,
                pipeline_identity=self.config.pipeline_identity,
                cli_ncols=self.config.ncols,
                work_id=work_identity[0],
                reference_pin=ReferencePin(
                    source_image_stem(image_path), identity.reference_digest
                ),
                input_root=self.config.input_path,
                defer_embeddings=deferring,
            )

            if not deferring:
                # Under deferral Stage 4 publishes the record (spec §4.2).
                _publish_local_image_success(
                    self.config,
                    self.output_manager,
                    output_dir,
                    dataset.name,
                    image_path,
                    attempt_id,
                    work_identity=work_identity,
                )

            # Log success
            append_completion_event(
                event_log,
                dataset.name,
                image_path.name,
                "completed",
                stage=stage,
            )
            return (dataset.name, image_path.name, True, "")

        except Exception as e:
            # Log failure
            import traceback

            error_msg = str(e)
            tb = traceback.format_exc()

            terminal_committed = _record_local_terminal_failure(
                self.config,
                output_dir,
                dataset.name,
                image_path,
                e,
                tb,
                attempt_id,
                work_identity=work_identity,
            )

            logger.error(
                "Processing failed for %s/%s:\n%s",
                dataset.name,
                image_path.name,
                tb,
            )

            # Truncate error message to prevent event log bloat
            truncated_msg = _truncate_error_message(error_msg)

            append_completion_event(
                event_log,
                dataset.name,
                image_path.name,
                "failed",
                truncated_msg,
                stage=stage,
            )

            # Write structured failure record
            try:
                prog_dir = progress_dir(output_dir)
                append_failure(
                    prog_dir,
                    dataset=dataset.name,
                    image=image_path.name,
                    error_type=type(e).__name__,
                    error_message=error_msg,
                    traceback=tb,
                )
            except Exception:
                logger.warning("Failed to write failure record", exc_info=True)

            if (
                isinstance(e, PerImageScientificError)
                and not terminal_committed
            ):
                logger.warning(
                    "Scientific failure for %s/%s remains pending because its "
                    "terminal record was not committed",
                    dataset.name,
                    image_path.name,
                )
            return (dataset.name, image_path.name, False, tb)

    def _process_single_local_apply_only(
        self,
        dataset: Dataset,
        image_path: Path,
        output_dir: Path,
        event_log: Path,
    ) -> tuple[str, str, bool, str]:
        """Apply-only (process-only) per-image worker.

        Mirrors :meth:`_process_single_local` — same event-log helpers and
        ``(name, success, error)`` return shape so the manifest aggregator
        treats process-only results identically — but dispatches to
        :func:`phenotypic._cli._cli_process_only.process_single_apply_only_core`
        with ``input_root`` captured from ``self.config.input_path`` for
        mirrored output paths.
        """
        from ._cli_process_only import process_single_apply_only_core

        attempt_id = uuid4().hex
        append_event(event_log, dataset.name, image_path.name, "started")
        work_identity: tuple[str, str] | None = None
        try:
            read_kwargs = input_read_settings(
                self.config.bit_depth, self.config.detect_mode
            )

            # Before the apply, never after it (review F1): a later invocation
            # may re-plan the image meanwhile, and the output must be published
            # under the identity of the plan that produced it.
            identity = work_identity_for_image(
                self.config, dataset.name, image_path
            )
            work_identity = (identity.work_id, identity.relative_path)
            reference_pin = ReferencePin(
                source_image_stem(image_path), identity.reference_digest
            )
            if self.config.in_place:
                # --output equal to --input (#281 spec E7): the run folder is
                # added to the input store where it is.
                from ._cli_process_in_place import process_in_place_core

                process_in_place_core(
                    self.config.pipeline_json,
                    image_path,
                    self.config.input_path,
                    layer=self.config.process_only_layer,  # type: ignore[arg-type]
                    read_kwargs=read_kwargs,
                    image_type=self.config.image_type,
                    cli_nrows=self.config.nrows,
                    cli_ncols=self.config.ncols,
                    run_initiation=self.config.run_initiation,
                    dataset_name=dataset.name,
                    reference_pin=reference_pin,
                )
            else:
                process_single_apply_only_core(
                    pipeline_path=self.config.pipeline_json,
                    image_path=image_path,
                    input_root=self.config.input_path,
                    output_dir=output_dir,
                    image_type=self.config.image_type,
                    layer=self.config.process_only_layer,  # type: ignore[arg-type]
                    read_kwargs=read_kwargs,
                    cli_nrows=self.config.nrows,
                    cli_ncols=self.config.ncols,
                    process_format=self.config.process_format,
                    run_initiation=self.config.run_initiation,
                    dataset_name=dataset.name,
                    reference_pin=reference_pin,
                )
            _publish_local_image_success(
                self.config,
                self.output_manager,
                output_dir,
                dataset.name,
                image_path,
                attempt_id,
                work_identity=work_identity,
            )
            append_completion_event(
                event_log, dataset.name, image_path.name, "completed"
            )
            return (dataset.name, image_path.name, True, "")
        except Exception as e:
            import traceback

            error_msg = str(e)
            tb = traceback.format_exc()
            terminal_committed = _record_local_terminal_failure(
                self.config,
                output_dir,
                dataset.name,
                image_path,
                e,
                tb,
                attempt_id,
                work_identity=work_identity,
            )
            logger.error(
                "Apply-only failed for %s/%s:\n%s",
                dataset.name,
                image_path.name,
                tb,
            )
            append_completion_event(
                event_log,
                dataset.name,
                image_path.name,
                "failed",
                _truncate_error_message(error_msg),
            )
            try:
                prog_dir = progress_dir(output_dir)
                append_failure(
                    prog_dir,
                    dataset=dataset.name,
                    image=image_path.name,
                    error_type=type(e).__name__,
                    error_message=error_msg,
                    traceback=tb,
                )
            except Exception:
                logger.warning("Failed to write failure record", exc_info=True)
            if (
                isinstance(e, PerImageScientificError)
                and not terminal_committed
            ):
                logger.warning(
                    "Scientific failure for %s/%s remains pending because its "
                    "terminal record was not committed",
                    dataset.name,
                    image_path.name,
                )
            return (dataset.name, image_path.name, False, error_msg)

    def _process_single_local_measure(
        self,
        dataset: Dataset,
        image_path: Path,
        output_dir: Path,
        event_log: Path,
        entry: "StagedManifestEntry | None" = None,
    ) -> tuple[str, str, bool, str]:
        """
        Rerun ``pipeline.measure()`` on one already-processed image store.

        Mirrors :meth:`_process_single_local` — same event-log helpers and
        same (name, success, error) return shape so the dashboard aggregator
        treats measure-mode results identically to forward-run results —
        but dispatches to
        :func:`phenotypic._cli._cli_process_single.process_single_store_measure_core`
        instead of the detection path.  No state file is touched; the
        top-level CLI is responsible for state in forward mode only.

        Args:
            dataset: Dataset metadata (used for event logging).
            image_path: Path to the ``*.ome.zarr`` store to reload.
            output_dir: Base output directory (passed through; measure path
                does not use it directly).
            event_log: Path to the processing event log.
            entry: Under deferral (#282 P6 T1), the store's one measure
                identity for the invocation; the core then defers its
                embeddings and its republish to Stage 4, and a failure is
                journalled under the entry's work id.

        Returns:
            Tuple of ``(dataset_name, store_name, success, error_or_tb)``
            matching the forward-path contract.
        """
        # Lazy-import the measure worker to match the forward-run pattern and
        # avoid any new top-level import cycle.
        from ._cli_process_single import (
            measure_scientific_boundary,
            process_single_store_measure_core,
        )

        attempt_id = uuid4().hex
        append_event(event_log, dataset.name, image_path.name, "started")

        try:
            # The class dispatch lives in ``load_image_from_store``, which the
            # measure core calls: it reads ``phenotypic.image_class`` off the
            # store root so a GridImage rehydrates with its grid state intact,
            # and falls back to the configured ``--image-type`` only when the
            # block carries none.
            with measure_scientific_boundary():
                process_single_store_measure_core(
                    pipeline_path=self.config.pipeline_json,
                    store_path=image_path,
                    output_dir=output_dir,
                    dataset_name=dataset.name,
                    image_type=self.config.image_type,  # type: ignore[arg-type]
                    output_manager=self.output_manager,
                    defer_embeddings=entry is not None,
                    # Under deferral the core and Stage 4 must name one run
                    # folder: both take the CLI's one pipeline digest (M6).
                    expected_pipeline_sha256=(
                        recorded_pipeline_sha256(self.config)
                        if entry is not None
                        else None
                    ),
                )

            append_completion_event(
                event_log, dataset.name, image_path.name, "completed"
            )
            return (dataset.name, image_path.name, True, "")

        except Exception as e:
            import traceback

            error_msg = str(e)
            tb = traceback.format_exc()

            # The SLURM measure worker's twin (#281 P2 C11d): the record is
            # keyed by the measure work id `work_id_for_image` derives from
            # this config, outside the forward inventory. The local exit code
            # and metrics.json count this invocation's own failures instead.
            if not _record_local_terminal_failure(
                self.config,
                output_dir,
                dataset.name,
                image_path,
                e,
                tb,
                attempt_id,
                work_identity=(
                    None
                    if entry is None
                    else (entry.work_id, entry.relative_image_path)
                ),
            ) and isinstance(e, PerImageScientificError):
                logger.warning(
                    "Measure failure for %s/%s was not journalled as terminal",
                    dataset.name,
                    image_path.name,
                )

            logger.error(
                "Measure rerun failed for %s/%s:\n%s",
                dataset.name,
                image_path.name,
                tb,
            )

            truncated_msg = _truncate_error_message(error_msg)

            append_completion_event(
                event_log,
                dataset.name,
                image_path.name,
                "failed",
                truncated_msg,
            )

            try:
                prog_dir = progress_dir(output_dir)
                append_failure(
                    prog_dir,
                    dataset=dataset.name,
                    image=image_path.name,
                    error_type=type(e).__name__,
                    error_message=error_msg,
                    traceback=tb,
                )
            except Exception:
                logger.warning("Failed to write failure record", exc_info=True)

            return (dataset.name, image_path.name, False, tb)

    def _aggregate_results(
        self, datasets: List[Dataset], results: List[tuple]
    ) -> dict[str, DatasetResults]:
        """
        Aggregate processing results by dataset.

        Args:
            datasets: List of datasets
            results: List of (dataset_name, image_name, success, error) tuples

        Returns:
            Dictionary mapping dataset names to DatasetResults
        """
        # Initialize result containers
        dataset_results: dict[str, dict[str, Any]] = {}
        for dataset in datasets:
            dataset_results[dataset.name] = {
                "total": len(dataset.images),
                "completed": 0,
                "failed": 0,
                "failures": [],
            }

        # Process results
        for dataset_name, image_name, success, error_or_tb in results:
            ds_result = dataset_results[dataset_name]

            if success:
                ds_result["completed"] += 1
            else:
                ds_result["failed"] += 1

                # Parse error details
                if error_or_tb:
                    lines = error_or_tb.strip().split("\n")
                    # Extract exception type and message from last line
                    last_line = lines[-1] if lines else "Unknown error"
                    if ":" in last_line:
                        error_type, error_message = last_line.split(":", 1)
                        error_type = error_type.strip()
                        error_message = error_message.strip()
                    else:
                        error_type = "Exception"
                        error_message = last_line
                else:
                    error_type = "Exception"
                    error_message = "Unknown error"
                    error_or_tb = ""

                failure = ImageFailure(
                    dataset=dataset_name,
                    image_filename=image_name,
                    error_type=error_type,
                    error_message=error_message,
                    traceback=error_or_tb,
                    timestamp=datetime.now(),
                )
                ds_result["failures"].append(failure)

        # Convert to DatasetResults objects
        return {
            name: DatasetResults(
                name=name,
                total=data["total"],
                completed=data["completed"],
                failed=data["failed"],
                failures=data["failures"],
            )
            for name, data in dataset_results.items()
        }


class AutonomousSLURMStrategy(ExecutionStrategy):
    """Session-independent SLURM execution with array jobs via direct sbatch."""

    def execute(
        self, datasets: List[Dataset], output_dir: Path
    ) -> ExecutionResults:
        """
        Execute processing on SLURM cluster using array jobs.

        Generates array job scripts with automatic chunking based on SLURM
        limits, submits them through the drip-feed dispatcher chain with the
        dependent terminal finalizer, prints how to follow the jobs, and
        returns at submission.

        .. versionchanged:: 0.21.0
           Always returns at submission; ``--wait`` and its progress monitor
           were removed.

        Args:
            datasets: List of datasets to process
            output_dir: Base output directory

        Returns:
            Zero-count results with ``submitted=True``: no image has been
            counted, and the dependent finalizer publishes the run.
        """
        start_time = datetime.now()
        measure_only = bool(self.config.measure_only)

        total_images = sum(len(d.images) for d in datasets)
        if measure_only:
            logger.info(
                "Measure-only rerun: %d image stores across %d datasets",
                total_images,
                len(datasets),
            )

        # Show dataset breakdown with rich
        from rich.console import Console

        console = Console()
        header = (
            "SLURM Measure Rerun Submission"
            if measure_only
            else "SLURM Job Submission"
        )
        console.print(f"\n[bold cyan]{header}[/bold cyan]")
        console.rule(style="cyan")

        for dataset in datasets:
            console.print(
                f"  Dataset: [cyan]{dataset.name}[/cyan] "
                f"([white]{len(dataset.images)} images[/white])"
            )

        console.rule(style="cyan")
        console.print(
            f"  Total: [bold]{total_images} images[/bold] across "
            f"[bold]{len(datasets)} datasets[/bold]\n"
        )

        # Query SLURM array limits
        console.print("[cyan]Querying SLURM array limits...[/cyan]")
        array_limit = get_slurm_array_limit()
        console.print(
            f"[green]✓[/green] SLURM array limit: [bold]{array_limit}[/bold]\n"
        )

        from ._cli_validation import pipeline_requires_gpu

        # Measure mode never runs detection, so GPU provisioning is skipped.
        if not measure_only and pipeline_requires_gpu(
            self.config.pipeline_json
        ):
            if "slurm_gpus_per_node" not in self.config.slurm_args:
                console.print(
                    "[yellow]Pipeline contains GPU operations — "
                    "auto-requesting --gpus-per-node=1[/yellow]"
                )
            self.config.slurm_args = gpu_pipeline_slurm_args(
                self.config.slurm_args
            )

        # Create the scheduler fence before rendering immutable workers so the
        # scripts carry the exact lifecycle generation they must own when
        # publishing authoritative outcomes. Event-log processing generation
        # remains a separate identity.
        generation = new_slurm_generation()
        self.config.slurm_generation = generation
        if self.config.pipeline_identity is None:
            self.config.pipeline_identity = pipeline_source_identity(
                self.config.pipeline_json
            )

        pipeline_snapshot = (
            progress_dir(output_dir)
            / "worklists"
            / generation
            / "pipeline.json"
        )
        atomic_write_bytes(
            pipeline_snapshot, Path(self.config.pipeline_json).read_bytes()
        )
        self.config.pipeline_json = pipeline_snapshot

        # Generate array job scripts for all datasets
        console.print("[bold cyan]Generating array job scripts...[/bold cyan]")
        all_scripts = generate_all_array_job_scripts(
            datasets, self.config, output_dir, array_limit
        )

        # Show per-dataset results
        for dataset in datasets:
            scripts = all_scripts.get(dataset.name, [])
            num_images = len(dataset.images)

            if len(scripts) == 0:
                continue
            elif len(scripts) == 1:
                # Single script
                console.print(
                    f"  [green]✓[/green] {dataset.name}: 1 script "
                    f"([white]{num_images} images[/white])"
                )
            else:
                # Multiple scripts (chunked)
                console.print(
                    f"  [green]✓[/green] {dataset.name}: {len(scripts)} scripts "
                    f"([white]{num_images} images[/white])"
                )

        total_jobs = sum(len(scripts) for scripts in all_scripts.values())
        console.print(
            f"[green]✓ Generated {total_jobs} array job scripts[/green]\n"
        )

        # Flatten all chunk scripts in dataset order for dispatcher chain
        flat_scripts: List[Path] = []
        for dataset in datasets:
            flat_scripts.extend(all_scripts.get(dataset.name, []))

        if not flat_scripts:
            raise RuntimeError(
                "No array job scripts were generated. "
                "Check that datasets contain images."
            )

        # Publish the generation fence and metadata skeleton before the first
        # scheduler call. The lifecycle recorder fills both job registries
        # while the submit/cancel lock is still held.
        initialize_slurm_lifecycle(
            output_dir, generation=generation, mode="ordinary"
        )
        prog_dir = progress_dir(output_dir)
        prog_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = job_metadata_path(output_dir)
        job_metadata: Dict[str, Any] = {
            JobMetadataKey.START_TIME: start_time.isoformat(
                timespec="milliseconds"
            ),
            JobMetadataKey.EXECUTION_MODE: "slurm",
            JobMetadataKey.DATASETS: {
                name: {
                    "total": len(images),
                    "images": images,
                }
                for name, images in (
                    self.config.full_dataset_inventory
                    or {
                        ds.name: [img.name for img in ds.images]
                        for ds in datasets
                    }
                ).items()
            },
            JobMetadataKey.CHUNK_SCRIPTS: [str(s) for s in flat_scripts],
            JobMetadataKey.CHUNK_JOB_IDS: {},
            JobMetadataKey.SLURM_JOB_IDS: {},
            JobMetadataKey.IMAGE_TASK_MAPPING: {},
            JobMetadataKey.INCLUDE_DATASET_COLUMN: (
                self.config.include_dataset_column
            ),
            JobMetadataKey.METADATA_CSV: (
                str(self.config.metadata_csv)
                if self.config.metadata_csv
                else None
            ),
            JobMetadataKey.INPUT_PATH: source_image_stem(self.config.input_path),
            JobMetadataKey.GUI_RECORD_GENERATION: os.environ.get(
                "PHENOTYPIC_GUI_RECORD_GENERATION"
            ),
            JobMetadataKey.PROCESSING_GENERATION: (
                self.config.processing_generation
            ),
            JobMetadataKey.EMBED_STAGE: self.config.embed_stage,
            **finalizer_aggregation_options(self.config),
            "slurm_metadata_version": 2,
            "slurm_generation": generation,
        }
        if measure_only:
            # Measure mode keeps no processing state, so its workers read the
            # invocation's initial call from here (figures spec §1a).
            from ._cli_state_management import run_initiation_config

            job_metadata |= run_initiation_config(self.config.run_initiation)
        atomic_write_json(metadata_path, job_metadata)

        # Fan-out begins HERE -- one writer, in the submitting process,
        # before the array exists. Clearing at merge time instead would delete
        # the shards the finalizer is about to merge, converting a correctness
        # fix into data loss.
        #
        # K is sized from the run's PLANNED image count, which is an upper
        # bound on what will succeed: the finalizer script has to exist before
        # any image runs. A failure-heavy run therefore over-shards slightly
        # and leaves some shards empty, which is harmless and handled -- an
        # empty shard is written rather than skipped, because index K counts
        # shard FILES against the carried K and a missing file reads there as
        # a dead worker. At the measured K = 1 none of this is observable,
        # which is exactly why it is written down.
        from ._cli_finalize_fanout import (
            SECONDS_PER_IMAGE_S2,
            begin_aggregation_fanout,
            finalizer_memory_advisory,
            shard_count,
        )

        # S-3's verdict is IN-MEMORY, so the finalizer holds the whole master
        # at once and its `--mem` has to cover that. PhenoTypic does not set
        # it -- the finalizer inherits the user's `--slurm` profile verbatim,
        # and rewriting an explicit flag silently is worse than an
        # OOM-killed job that says why. So: warn, and proceed.
        memory_advisory = finalizer_memory_advisory(
            n_images=total_images,
            configured_mem_gb=float(
                self.config.slurm_args.get("mem_gb", 4.0)
            ),
        )
        if memory_advisory:
            console.print(f"[yellow]{memory_advisory}[/yellow]")

        # `total_images` and `array_limit` are the values this method already
        # computed above. Recomputing either here would give one derived value
        # two producers, which `_cli/CLAUDE.md` names as the defect this whole
        # change exists to remove -- and `get_slurm_array_limit()` is a
        # subprocess call, so a second one could also disagree with the first.
        shards = shard_count(
            n_images=total_images,
            seconds_per_image=SECONDS_PER_IMAGE_S2,
            max_array_size=array_limit,
        )
        begin_aggregation_fanout(
            output_dir,
            scheduler_epoch=generation,
            shards=shards,
            dataset_names=[dataset.name for dataset in datasets],
        )
        finalizer_script = generate_terminal_finalizer_script(
            self.config,
            output_dir,
            shard_count=shards,
        )
        submission = submit_slurm_script_chain(
            flat_chunk_scripts=flat_scripts,
            output_dir=output_dir,
            slurm_args=self.config.slurm_args,
            console=console,
            finalizer_script=finalizer_script,
        )
        job_ids = submission.job_ids
        flat_scripts = submission.flat_scripts
        mirror_job_to_metadata(
            output_dir,
            generation=generation,
            token="chunk-0",
            role="chunk",
            job_id=str(job_ids[0]),
        )
        if len(job_ids) > 1:
            has_initial_dispatcher = bool(submission.dispatcher_scripts)
            mirror_job_to_metadata(
                output_dir,
                generation=generation,
                token=(
                    "dispatcher-1" if has_initial_dispatcher else "finalizer"
                ),
                role="dispatcher" if has_initial_dispatcher else "finalizer",
                job_id=str(job_ids[1]),
            )

        # ── Progress dashboard setup ──────────────────────────────────
        # Build image-task mapping: {job_id}_{array_idx} -> [dataset, image]
        # NOTE: Only chunk 0's job ID is known at submission time. Subsequent
        # chunk IDs are assigned by the drip-feed dispatcher after each chunk
        # completes, so OOM detection via sacct is limited to chunk 0 images
        # until the sentinel discovers later job IDs.
        image_task_mapping: Dict[str, List[str]] = {}
        array_offset = 0
        for dataset in datasets:
            for i, img_path in enumerate(dataset.images):
                task_key = f"{job_ids[0]}_{array_offset + i}"
                image_task_mapping[task_key] = [dataset.name, img_path.name]
            array_offset += len(dataset.images)

        # Preserve the lifecycle's role-bearing job records.
        _write_slurm_image_task_mapping(metadata_path, image_task_mapping)
        console.print(
            f"[green]✓[/green] Job metadata: [dim]{metadata_path}[/dim]"
        )

        if self.config.process_only_layer:
            # Process-only (D13): no aggregation/dashboard. A dedicated
            # finalizer is dependency-ordered after the final image chunk.
            console.print(
                "[green]✓[/green] Manifest finalizer follows the last chunk "
                "(process-only: no aggregation/dashboard)\n"
            )
        else:
            console.print(
                "[green]✓[/green] Terminal finalizer follows the last image "
                "chunk; nonterminal checkpoints remain embedded"
            )

            # Generate dashboard HTML
            generate_dashboard(output_dir, execution_mode="slurm")
            console.print(
                f"[green]✓[/green] Dashboard: "
                f"[bold]{dashboard_html_path(output_dir)}[/bold]\n"
            )

        echo_slurm_monitor_commands(
            output_dir, dashboard=not self.config.process_only_layer
        )

        return ExecutionResults(
            datasets={},  # Unknown until jobs complete
            total_images=total_images,
            total_completed=0,
            total_failed=0,
            execution_mode="slurm",
            start_time=start_time,
            end_time=datetime.now(),
            submitted=True,
        )


def echo_slurm_monitor_commands(output_dir: Path, *, dashboard: bool) -> None:
    """Print how to follow a submitted SLURM run.

    Every SLURM strategy prints these right after submission, and the CLI's
    submission summary points at them rather than repeating them.

    Args:
        output_dir: Run output root.
        dashboard: Whether the run builds ``deliverables/dashboard.html`` at
            submission. Process runs and staged runs do not.
    """
    click.echo("\nJobs submitted. Monitor progress with:")
    if dashboard:
        click.echo(f"  Open: {dashboard_html_path(output_dir)}")
    click.echo("  squeue -u $USER --array")
    click.echo(f"  tail -f {event_log_path(output_dir)}")


def finalizer_aggregation_options(config: ExecutionConfig) -> Dict[str, Any]:
    """The ``job_metadata.json`` entries the SLURM finalizer aggregates with.

    Both SLURM writers (ordinary and staged) record them, so the finalizer's
    one aggregation honours ``--no-qc`` and ``--study`` as a local run's
    in-process aggregation does.
    """
    return {
        JobMetadataKey.NO_QC: config.no_qc,
        JobMetadataKey.STUDY_YAML: config.study_yaml,
    }


def uses_staged_gpu_strategy(config: ExecutionConfig) -> bool:
    """Return whether *config* routes through the staged GPU engine."""
    if config.measure_only:
        return False

    from ._cli_validation import find_gpu_detectors, pipeline_requires_gpu

    pipeline = getattr(config, "staged_pipeline", None)
    has_detector = (
        bool(find_gpu_detectors(pipeline))
        if pipeline is not None
        else pipeline_requires_gpu(config.pipeline_json)
    )
    if not has_detector:
        return False
    if config.is_slurm_mode():
        return config.process_only_layer is None
    return config.process_only_layer in (None, "objmap")


def uses_staged_controller(config: ExecutionConfig) -> bool:
    """Whether *config* runs through ``StagedSlurmStrategy``'s recoverable controller.

    A staged GPU run (:func:`uses_staged_gpu_strategy`), or a SLURM run that
    embeds in a GPU Stage 4 (#282 P5 T2, spec §4.1), with or without a
    ``GpuDetector``: without one the controller's phases are ``["stage3",
    "stage4"]`` and its "stage3" role runs the single-pass core. That
    includes a SLURM ``--mode measure`` that embeds on the GPU (#282 P6 T2,
    U10): its "stage3" role is the measure core, and its Stage 4 runs in
    republish mode.
    """
    return uses_staged_gpu_strategy(config) or (
        config.is_slurm_mode() and getattr(config, "embed_stage", "inline") == "gpu"
    )


def prepare_store_run_environment(
    output_dir: Path, *, durable_writes: bool | None = None
) -> int:
    """Log the resolved durability mode and sweep stale promote leftovers.

    Both are required mitigations from spec §3.7 and §3.2, and neither is
    qualified by execution mode: a plain ``--mode full`` CPU run publishes its
    per-image stores through the same ``promote_store``. So this lives in the
    shared run setup every strategy is dispatched through, not in the staged
    strategy (OPEN-QUESTIONS **G6/P21**).

    The sweep runs **here, in the submitting/driving process, before any worker
    exists** — never from a worker's own start-up. A uuid identifies the
    *attempt*, not whether its process is alive, and under a SLURM array the
    tasks share one output root and start at different times, so a per-worker
    sweep would ``rmtree`` the ``.part`` directories its siblings are actively
    filling. :func:`~phenotypic.sdk_.ngff_.sweep_orphan_parts`'s age guard is a
    backstop, not a licence to move this call (OPEN-QUESTIONS **B6/P16**).

    Args:
        output_dir: Run output root.
        durable_writes: ``--durable-writes`` / ``--no-durable-writes``, or
            ``None`` to auto-detect from the SLURM environment.

    Returns:
        Number of orphaned ``.part`` / ``.trash`` directories removed.
    """
    from phenotypic.sdk_ import results_dir
    from phenotypic.sdk_.ngff_ import describe_durability, sweep_orphan_parts

    logger.info(describe_durability(durable_writes))
    removed = sweep_orphan_parts(results_dir(output_dir))
    logger.info(
        "swept %d orphaned store .part/.trash director%s",
        removed,
        "y" if removed == 1 else "ies",
    )
    return removed


def create_execution_strategy(
    config: ExecutionConfig, output_manager: OutputManager
) -> ExecutionStrategy:
    """
    Factory function to create appropriate execution strategy.

    Args:
        config: Execution configuration
        output_manager: Output file manager

    Returns:
        ExecutionStrategy instance (Local or SLURM)
    """
    prepare_store_run_environment(
        config.output_dir or output_manager.base_dir,
        durable_writes=config.durable_writes,
    )

    if config.is_slurm_mode():
        # SLURM: a forward GPU run becomes the staged 3-link afterany chain
        # (CPU preprocess -> resident-model GPU detect shards -> CPU measure).
        # measure-only and process-layer exports keep the per-image
        # AutonomousSLURMStrategy (the staged SLURM path is forward-only).
        # A run that embeds in a GPU Stage 4 takes the staged controller too,
        # detector or not (#282 P5 T2).
        if uses_staged_controller(config):
            from ._cli_staged_slurm import StagedSlurmStrategy

            return StagedSlurmStrategy(config, output_manager)
        return AutonomousSLURMStrategy(config, output_manager)

    # Local: route forward GPU runs (and objmap export) through the staged
    # engine, which loads the resident model once instead of per image. The
    # measure-only path and other process-layer exports (rgb/gray/detect_mat,
    # which come from the pre-detector ops) keep the per-image
    # LocalParallelStrategy. Imports are local to avoid a circular import
    # (_cli_staged_strategy imports ExecutionStrategy from this module).
    if uses_staged_gpu_strategy(config):
        from ._cli_staged_strategy import StagedGpuStrategy

        return StagedGpuStrategy(config, output_manager)
    return LocalParallelStrategy(config, output_manager)
