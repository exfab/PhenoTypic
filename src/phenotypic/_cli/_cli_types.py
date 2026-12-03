"""
Type definitions for the PhenoTypic CLI.

This module contains all dataclasses and type definitions used throughout
the CLI implementation for clean type hints and structured data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set

from phenotypic.sdk_.typing_ import (
    ExecutionMode,
    ImageTypeName,
    ProcessFormat,
    ProcessOnlyLayer,
)

if TYPE_CHECKING:
    from phenotypic._core._image_pipeline import ImagePipeline
    from phenotypic.sdk_._image_figures import RunInitiation

    from ._cli_embed_stage import EmbedStage, EmbedStageRequest


@dataclass
class Dataset:
    """Represents a collection of images to process (e.g., from a subdirectory)."""

    name: str  # Dataset name ("single_image" for single files, directory name for flat dirs, or subdirectory name)
    images: List[Path]  # List of image file paths
    input_dir: Path  # Source directory for this dataset
    output_dir: Path  # Output directory for this dataset's results


@dataclass
class DatasetState:
    """Processing state for a single dataset."""

    completed: Set[str] = field(
        default_factory=set
    )  # Completed image filenames
    failed: Set[str] = field(default_factory=set)  # Failed image filenames
    started: Set[str] = field(default_factory=set)  # Started image filenames
    errors: Dict[str, str] = field(
        default_factory=dict
    )  # filename -> error message
    initial_images: Set[str] = field(
        default_factory=set
    )  # Initial image set for resume validation

    @property
    def in_progress(self) -> Set[str]:
        """Images that have started but not yet completed or failed."""
        return self.started - self.completed - self.failed

    @property
    def total_processed(self) -> int:
        """Total number of images processed (completed + failed)."""
        return len(self.completed) + len(self.failed)

    @property
    def success_rate(self) -> float:
        """Success rate as a fraction (0.0 to 1.0)."""
        total = self.total_processed
        if total == 0:
            return 0.0
        return len(self.completed) / total


@dataclass
class ProcessingState:
    """Complete processing state for resume capability."""

    version: str  # State file format version
    pipeline_path: Path  # Path to pipeline JSON
    input_path: Path  # Input directory or file
    output_dir: Path  # Output directory
    timestamp: datetime  # Processing start time
    execution_mode: ExecutionMode  # Execution mode
    last_updated: datetime  # Last state update time
    datasets: Dict[str, DatasetState]  # dataset_name -> state
    config: Dict[str, Any]  # Configuration used (for compatibility checking)

    def total_images(self) -> int:
        """Total number of images across all datasets."""
        return sum(ds.total_processed for ds in self.datasets.values())

    def completed_images(self) -> int:
        """Total completed images across all datasets."""
        return sum(len(ds.completed) for ds in self.datasets.values())

    def failed_images(self) -> int:
        """Total failed images across all datasets."""
        return sum(len(ds.failed) for ds in self.datasets.values())


#: Layers that have a single-series OME-Zarr form. ``objmap`` and ``detect_mat``
#: are absent for two different reasons, and
#: :func:`~._cli_process_only.write_process_only_layer` refuses each with its
#: own message saying which (spec §5.3).
_ZARR_CAPABLE_LAYERS: frozenset[str] = frozenset({"rgb", "gray"})


def writes_process_store(layer: str | None, process_format: str) -> bool:
    """Whether a process export writes a store: ``--layer rgb|gray --process-format zarr``.

    ``None`` *layer* (not a process run) is ``False``. The one rule behind
    the process-mode lost-table refusal, the in-place store-export refusal
    and :attr:`ExecutionConfig.in_place`.
    """
    return layer in _ZARR_CAPABLE_LAYERS and process_format == "zarr"


def is_in_place_process(
    *, input_root: Path | None, output_dir: Path | None, process: bool
) -> bool:
    """Whether a run is an in-place process run (#281 spec E7).

    ``--mode process`` whose ``--output`` resolves to the same directory as
    ``--input``. Both paths are resolved, links followed, as the CLI's
    overlap refusal resolves them, so a symlinked spelling of the input is
    still in place.

    Args:
        input_root: The ``--input``, or ``None``.
        output_dir: The ``--output``, or ``None``.
        process: Whether the run is in ``--mode process``.

    Examples:
        >>> from pathlib import Path
        >>> from phenotypic._cli._cli_types import is_in_place_process
        >>> is_in_place_process(input_root=Path("a"), output_dir=Path("a/."), process=True)
        True
        >>> is_in_place_process(input_root=Path("a"), output_dir=Path("a"), process=False)
        False
    """
    if not process or input_root is None or output_dir is None:
        return False
    return Path(input_root).resolve(strict=False) == Path(output_dir).resolve(
        strict=False
    )


@dataclass
class ExecutionConfig:
    """Complete configuration for CLI execution.

    .. versionchanged:: 0.21.0
       ``wait`` was removed with the ``--wait`` option: every SLURM run
       returns at submission.
    """

    # Core paths
    pipeline_json: Path
    input_path: Path
    output_dir: Optional[Path]

    # Image configuration. ``nrows``/``ncols`` are optional CLI overrides:
    # ``None`` means "no explicit CLI value, fall back to the pipeline's soft
    # preset or the built-in default at image-load time".
    image_type: ImageTypeName
    nrows: Optional[int]
    ncols: Optional[int]
    bit_depth: Optional[int]

    # Execution mode
    n_jobs: int
    slurm_args: Dict[str, Any]
    force_local: bool

    # Output options
    ext: str  # Extension for overlay PNG / legacy call sites (no longer the forward-run switch)
    overlay_alpha: float  # Alpha for overlay compositing

    # Processing options
    include_dataset_column: bool
    dry_run: bool
    sample: Optional[int]
    resume: bool
    retry_failures: bool
    skip_validation: bool

    # ``--durable-writes`` / ``--no-durable-writes``. Deliberately TRI-state:
    # ``None`` means "auto-detect from the SLURM environment" and must be
    # carried as ``None`` all the way down to
    # :func:`phenotypic.sdk_.ngff_.durable_writes_enabled`. Resolving it early
    # would freeze the *submitting* process's environment into a value a
    # worker on another node then re-uses (spec §3.7). It is deliberately NOT
    # part of ``processing_configuration_digest``: durability is a storage
    # guarantee, not a scientific parameter, so toggling it must not
    # invalidate a run's work ids and restart finished images.
    durable_writes: Optional[bool] = None

    # The run's initial CLI call (figures spec §1a): its UTC date is the
    # ``{date}`` of every figure run folder, and its UTC timestamp and pid go
    # into each run entry. Minted once and recorded in ``state.config`` (or in
    # ``job_metadata.json`` for a measure-mode SLURM run); reused on resume.
    # In-process workers get it on the CLI's OutputManager; a worker in
    # another process reads it back from that record -- never from its command
    # line. Deliberately NOT part of ``processing_configuration_digest``: a
    # new day must not invalidate continuation.
    run_initiation: Optional["RunInitiation"] = None

    # Full-forward storage policy. The default retains decoded source pixels.
    drop_originals: bool = False

    # Resolved user-supplied pipeline source, retained when workers execute an
    # immutable submission snapshot instead of the original JSON path.
    pipeline_identity: Optional[Dict[str, str]] = None

    # Lifecycle mode for staged SLURM orchestration. ``restart`` is distinct
    # from a fresh run because existing terminal artifacts must be regenerated.
    restart: bool = False

    # Full input inventory retained before continuation filters the work list.
    # Remote finalization uses it so fully completed datasets are not omitted.
    full_dataset_inventory: Dict[str, List[str]] = field(default_factory=dict)

    # Internal artifact-derived entry point for staged resume orchestration.
    staged_resume_phase: Optional[str] = None
    staged_finalizer_only: bool = False
    staged_stage3_markers: bool = True
    # Durable event-log generation. Resume reuses it; restart creates a new one.
    processing_generation: str | None = None
    # Per-submission SLURM lifecycle fence for authoritative image outcomes.
    slurm_generation: str | None = None

    # Metadata join
    metadata_csv: Optional[Path] = None

    # Optional approved subset inside ``input_path``. The input root remains
    # the work-ID anchor, so a manifest never replaces it.
    image_manifest: Optional[Path] = None
    # The CLI-bound snapshot's byte fingerprint is persisted in run state;
    # the entries themselves stay local to the scan that consumes them.
    image_manifest_digest: Optional[str] = None

    # Skip QC during final aggregation, including the SLURM finalizer.
    no_qc: bool = False

    # The ``--study`` file's text (read once, at startup). A local run parses
    # it in-process; a SLURM run records it for its finalizer.
    study_yaml: Optional[str] = None

    # Checkpoint interval for SLURM array jobs
    checkpoint_interval: Optional[int] = None

    # Detection mode (default: gray)
    detect_mode: str = "gray"

    # Overlay PNG output is always-on for forward runs; measure-mode runs
    # never regenerate overlays regardless of this flag.
    save_overlays: bool = True

    # Measure-only mode: reload HDFs and rerun pipeline.measure() without detection
    measure_only: bool = False

    # Process-only mode: run pipeline.apply() and export a single image layer
    # (no measurement / analysis output). None = normal forward/measure run.
    process_only_layer: Optional[ProcessOnlyLayer] = None

    # Resolved --process-format for a process run. Always the ANSWER, never
    # the raw option: `resolve_process_format` runs once at the CLI boundary,
    # so nothing downstream re-derives a default and drifts from it. Ignored
    # outside process mode, where the CLI rejects the option outright.
    process_format: ProcessFormat = "tiff"

    # --- Staged GPU detection (Spec 1 §7/§10) ---------------------------------
    # Model replicas packed per physical GPU (Stage 2 fill for small models).
    gpu_workers_per_gpu: int = 1
    # Parallel Stage-2 GPU tasks (one whole GPU each; SLURM-only, ignored local).
    gpu_shards: int = 1
    # Stage-2 GPU SBATCH resources; inherits/deltas over slurm_args (the CPU
    # profile used by Stages 1 & 3).
    gpu_slurm_args: Dict[str, Any] = field(default_factory=dict)

    # --- GPU embedding Stage 4 (#282 spec §4.1) -------------------------------
    # The ``--embed-stage`` value, and what it resolved to
    # (``_cli_embed_stage.resolve_embed_stage``). The resolved value is
    # recorded in processing state and job metadata, never in the work id.
    embed_stage_request: EmbedStageRequest = "auto"
    embed_stage: EmbedStage = "inline"
    # The verified pipeline used for Stage-4 submission decisions. Kept only
    # in the submitting process. Workers check the existing recorded digest.
    staged_pipeline: Optional["ImagePipeline"] = None
    # U5 (#282 P5 T2): ``{hf_id: commit}`` for every unpinned
    # ``MeasureDinoEmbedding`` of a Stage-4 run, resolved once at the run's
    # first submission (``_cli_embed_stage.resolve_embed_revisions``) and
    # reused by every continuation (``recorded_embed_revisions``). ``None``
    # for a run that embeds inline. Recorded in processing state and job
    # metadata; never in the work id.
    embed_revisions: Optional[Dict[str, Optional[str]]] = None
    # The manifest entries a SLURM continuation of a no-detector Stage-4 run
    # already built, ``{(dataset, image path): StagedManifestEntry}``, so the
    # staged submitter hands each image the identity the CLI's split used
    # instead of hashing it again (#282 review I4). ``None``: the submitter
    # computes them.
    staged_manifest_entries: Optional[Dict[Any, Any]] = None

    @property
    def in_place(self) -> bool:
        """Whether this is an in-place process run (#281 spec E7).

        ``--mode process`` whose ``--output`` resolves to the same directory
        as ``--input``: the run adds its run folder to each input store where
        it is. Derived from the two paths and the export, never stored, so
        it cannot drift from them. Only a store export can run in place; the
        CLI refuses any other export with ``--output`` equal to ``--input``
        before a worker exists, so this is false for one only in a config
        built by hand.
        """
        return is_in_place_process(
            input_root=self.input_path,
            output_dir=self.output_dir,
            process=writes_process_store(
                self.process_only_layer, self.process_format
            ),
        )

    def is_slurm_mode(self) -> bool:
        """Check if SLURM mode should be used."""
        if self.force_local:
            return False
        return bool(self.slurm_args)


@dataclass
class ImageFailure:
    """Details of a failed image processing attempt."""

    dataset: str
    image_filename: str
    error_type: str  # Exception class name
    error_message: str  # Short error message
    traceback: str  # Full traceback
    timestamp: datetime


@dataclass
class DatasetResults:
    """Processing results for a single dataset."""

    name: str
    total: int
    completed: int
    failed: int
    failures: List[ImageFailure]
    processing_time: Optional[float] = None  # Total time in seconds


@dataclass
class ExecutionResults:
    """Complete results from CLI execution."""

    datasets: Dict[str, DatasetResults]
    total_images: int
    total_completed: int
    total_failed: int
    execution_mode: ExecutionMode
    start_time: datetime
    end_time: datetime
    # True when SLURM work was accepted: every SLURM run returns at submission
    # (0.21.0 removed --wait), and its dependent finalizer publishes the run.
    submitted: bool = False

    @property
    def duration(self) -> float:
        """Total execution time in seconds."""
        return (self.end_time - self.start_time).total_seconds()

    @property
    def success_rate(self) -> float:
        """Overall success rate as a fraction (0.0 to 1.0)."""
        if self.total_images == 0:
            return 0.0
        return self.total_completed / self.total_images
