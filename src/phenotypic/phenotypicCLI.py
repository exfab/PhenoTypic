"""
PhenoTypic CLI (v2.0)
=====================

A command-line interface for executing PhenoTypic ImagePipelines on images or
directories of images with support for local parallel processing and autonomous
SLURM cluster execution.

Features:
    - Recursive directory support (1 level deep)
    - Dry-run mode for previewing processing plans
    - Sample processing mode for testing pipelines
    - Automatic continuation with state tracking
    - Local parallel execution (joblib)
    - Autonomous SLURM execution with bash scripts
    - Progress monitoring tools

Usage:
    python -m phenotypic --mode full --pipeline pipeline.json --input ./images --output ./out [OPTIONS]

Examples:
    # Basic usage
    uv run python -m phenotypic --mode full --pipeline pipeline.json --input ./images -o ./results

    # Dry-run to preview processing plan
    uv run python -m phenotypic --mode full --pipeline pipeline.json --input ./images -o ./results --dry-run

    # Sample 5 images per dataset for testing
    uv run python -m phenotypic --mode full --pipeline pipeline.json --input ./images -o ./results --sample 5

    # Continue interrupted processing by running the same command again
    uv run python -m phenotypic --mode full --pipeline pipeline.json --input ./images -o ./results

    # Restart processing from beginning (clears previous state)
    uv run python -m phenotypic --mode full --pipeline pipeline.json --input ./images -o ./results --restart

    # SLURM execution (autonomous)
    uv run python -m phenotypic --mode full --pipeline pipeline.json --input ./images \
        -o ./results \
        --slurm slurm_partition=compute \
        --slurm slurm_account=proj \
        --slurm mem_gb=16

    # GridImage with custom dimensions
    uv run python -m phenotypic --mode full --pipeline pipeline.json --input ./plates \
        -o ./results \
        --image-type GridImage --nrows 16 --ncols 24

    # Rerun measurements on a previous forward run without re-detecting
    # (reads image stores from <previous-output-dir>/results/*/zarr/,
    # rewrites
    # embedded measurement tables + master parquet, skips detection, does NOT
    # regenerate overlays, does NOT touch processing state):
    uv run python -m phenotypic --mode measure --pipeline pipeline.json \
        --output <previous-output-dir>

    # Recompile a previous output directory: re-aggregate the master
    # measurements CSV, fill in any overlay PNGs missing under
    # deliverables/overlays/<ds>/ by reloading their image stores (threaded
    # across
    # --njobs workers, alpha from --overlay-alpha), rebuild the manifest,
    # and regenerate the progress dashboard.
    # Existing overlays are left untouched.  Pipeline JSON is NOT
    # required:
    uv run python -m phenotypic --mode recompile --output <previous-output-dir>

    # Skip the fsync before each store promote. Durability is auto-detected
    # (on under SLURM, off locally) and the resolved mode is logged at run
    # start; --durable-writes / --no-durable-writes overrides the detection.
    # Reach for --no-durable-writes when a cluster job writes to fast local
    # scratch and you accept losing stores to node loss or power failure --
    # a walltime kill does NOT need fsync, since the kernel survives it.
    # Not accepted with --mode recompile:
    uv run python -m phenotypic --mode full --pipeline pipeline.json \
        --input ./images -o ./results --no-durable-writes

Outputs:
    Forward runs write a single OME-Zarr store per input image under
    `<output>/results/<dataset>/zarr/<stem>.ome.zarr/` (layers + objmap
    label image + metadata + grid state, reloadable via `Image.load_zarr` /
    `GridImage.load_zarr`, and openable directly in napari, QuPath, or
    Vizarr without a PhenoTypic install).
    Overlay PNGs are always written under
    `<output>/deliverables/overlays/<dataset>/<stem>.png` for forward runs;
    `--mode measure` reruns reuse existing overlays and do not regenerate them.
    `--mode recompile` fills in only-missing overlay PNGs from the stores but
    leaves existing ones untouched.

SLURM Execution (Autonomous HPC Cluster Processing):
    Use --slurm to submit jobs to an HPC cluster via SLURM. The CLI will:
    1. Generate SBATCH scripts for each dataset
    2. Create array jobs for parallel image processing
    3. Automatically handle dependencies and chunking
    4. Return at submission, printing how to follow the jobs; a dependent
       finalizer publishes the run's outputs when they finish

    Common Academic HPC SLURM Parameters:
        slurm_partition    Partition/queue name (e.g., compute, gpu, highmem)
        slurm_account      Account for billing/fairshare (required on most clusters)
        slurm_qos          Quality of Service tier (e.g., normal, high)
        time               Positive minutes or SLURM duration
        mem_gb             Memory per node in GB (convenience param, adds "G" suffix)
        slurm_cpus_per_task CPUs per task (useful for joblib parallelism)
        slurm_constraint   Node features/constraints (e.g., gpu_type, cpu_generation)
        slurm_mail_type    Email notifications (e.g., END, FAIL, ALL)
        slurm_mail_user    Email address for notifications

    Advanced SLURM Parameters:
        slurm_nodes        Number of nodes (default: 1)
        slurm_mem          Memory with custom units (e.g., "32G", "1024M")
        slurm_mem_per_cpu  Memory per CPU instead of per node
        slurm_gpus_per_node GPUs per node for GPU-accelerated operations

    Time Parameter Notes:
        - Use positive integer minutes, HH:MM:SS, or D-HH:MM:SS
        - Integer minutes are canonicalized (e.g., time=120 → 02:00:00)

    Example: Submit with account, partition, memory, and time limits
        uv run python -m phenotypic --mode full --pipeline pipeline.json --input ./images \\
            --output ./results \\
            --slurm slurm_partition=compute \\
            --slurm slurm_account=lab_proj \\
            --slurm mem_gb=32 \\
            --slurm time=120 \\
            --slurm slurm_mail_type=END \\
            --slurm slurm_mail_user=user@university.edu

    Example: Dry-run to preview SLURM submission plan
        uv run python -m phenotypic --mode full --pipeline pipeline.json --input ./images \\
            --output ./results \\
            --slurm slurm_partition=compute \\
            --slurm slurm_account=lab_proj \\
            --dry-run

.. versionchanged:: 0.21.0
   ``--wait`` was removed, in every mode, with no replacement option. Every
   SLURM run returns at submission and prints a ``SUBMITTED`` summary that
   points at the "Monitor progress" lines; its dependent finalizer publishes
   the run's outputs. The CLI no longer writes ``processing_report.html`` in
   any mode; ``python -m phenotypic.sdk_.generate_report <output>`` writes it
   on demand.
"""

import importlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    List,
    Mapping,
    Optional,
    Sequence,
    cast,
    get_args,
)
from uuid import UUID

import click
from click.core import ParameterSource

from phenotypic._cli._cli_directory_scanner import (
    ImageManifestError,
    apply_image_manifest,
    load_image_manifest,
    organize_by_dataset,
    scan_directory_structure,
    scan_store_outputs,
)
from phenotypic._cli._cli_failure_tracker import (
    file_sha256,
    launch_digest_cache,
    migrate_legacy_terminal_failures,
    work_id_for_image,
)
from phenotypic._cli._cli_identity import mint_run_identity
from phenotypic._cli._cli_types import (
    Dataset,
    DatasetState,
    ExecutionConfig,
    is_in_place_process,
)
from phenotypic._cli._cli_update_state import (
    PROCESSING_GENERATION_ENV_VAR,
)
from phenotypic._cli._cli_utils import (
    normalize_extension,
    parse_slurm_args,
    parse_study_yaml,
    read_study_yaml,
    resolve_local_worker_count,
)
from phenotypic._cli._cli_slurm_config import get_slurm_array_limit
from phenotypic._cli._cli_slurm_submission import submit_slurm_script_chain
from phenotypic._cli._cli_constants import MAX_SLURM_TIME_MINUTES
from phenotypic.schema import EXPERIMENT
from phenotypic.sdk_ import (
    DIR_PHENOTYPIC,
    DIR_PROGRESS,
    DIR_RESULTS,
    GUI_LAUNCH_OWNER_JSON,
    GUI_LOG_FILENAMES,
    JOB_METADATA_JSON,
    PROCESSING_EVENTS_LOG,
    PROCESSING_STATE_JSON,
    RECOMPILE_TASK_MANIFEST_JSON,
    STORE_SUFFIX,
    JobMetadataKey,
    RunExitCode,
    dashboard_html_path,
    load_image_from_store,
    source_image_stem,
    store_stem,
    clear_machine_state,
    machine_state_restart_targets,
    preserved_on_restart_names,
    atomic_write_bytes,
    atomic_write_json,
    metadata_snapshot_path,
    resolve_metadata_snapshot_path,
    pipeline_config_candidates,
    pipeline_json_path,
    pipeline_publication_lock,
    pipeline_publication_lock_path,
    progress_dir,
    RUN_LOG_DIRNAME,
    resolve_pipeline_config_path,
    resolve_processing_state_path,
    file_fingerprint,
)
from phenotypic.sdk_.slurm import parse_slurm_time
from phenotypic.sdk_.typing_ import (
    CliMode,
    DetectMode,
    ImageTypeName,
    ProcessFormat,
    ProcessOnlyLayer,
)
from phenotypic._startup_perf import load_runtime_dependencies

if TYPE_CHECKING:
    from phenotypic._cli._cli_embed_stage import EmbedStageFacts, EmbedStageRequest
    from phenotypic._cli._cli_execution_strategies import (
        create_execution_strategy,
        uses_staged_gpu_strategy,
    )
    from phenotypic._cli._cli_interactive import execute_dry_run, get_sample_datasets
    from phenotypic._cli._cli_output_manager import OutputManager
    from phenotypic._cli._cli_process_only import resolve_process_format
    from phenotypic._cli._cli_recompile_slurm_scripts import (
        TASK_FINALIZE,
        TASK_MEASUREMENTS,
        build_recompile_tasks,
        generate_recompile_slurm_scripts,
        recompile_attempt_dir,
    )
    from phenotypic._cli._cli_staged_resume import (
        build_staged_resume_plan,
        migrate_legacy_stage3_markers,
        pipeline_content_digest,
        reconcile_stage3_publications,
        submitted_pipeline_digest,
    )
    from phenotypic._cli._cli_state_management import (
        create_initial_state,
        embed_revisions_config,
        exclude_terminal_failures_for_datasets,
        get_remaining_images_for_datasets,
        load_processing_state,
        run_initiation_config,
        save_processing_state,
        update_state_from_events,
        validate_resume_compatibility,
    )
    from phenotypic._cli._cli_stage2_token import staged_detector_slot
    from phenotypic._cli._cli_validation import (
        UnstageableGpuDetectorError,
        validate_execution_config,
    )
    from phenotypic._core._image_parts.detection_modes import available_modes  # noqa: F401
    from phenotypic._core._image_pipeline import ImagePipeline
    from phenotypic._core._provenance import pipeline_source_identity
    from phenotypic.sdk_._image_figures import RunInitiation

#: Heavy names this module binds on first use. Each of these import statements reaches
#: the image core, pandas or polars, so importing them at module level would make
#: ``phenotypic --help`` pay for the whole library. They are bound into module globals
#: rather than imported locally so that ``mock.patch("phenotypic.phenotypicCLI.<name>")``
#: -- 27 sites in the test suite -- keeps patching what the command body calls.
_CLI_RUNTIME_IMPORTS: dict[str, tuple[str, ...]] = {
    "phenotypic._core._image_pipeline": ("ImagePipeline",),
    # Compatibility shim, not a use: the CLI's own ``--detect-mode`` choice list is built
    # from ``sorted(get_args(DetectMode))``. The row is kept so
    # ``from phenotypic.phenotypicCLI import available_modes`` and a patch on that name
    # still resolve. Its cost is that every loader call imports the detection-mode
    # registry; drop the row if that import ever matters more than the spelling.
    "phenotypic._core._image_parts.detection_modes": ("available_modes",),
    "phenotypic._cli._cli_execution_strategies": ("create_execution_strategy", "uses_staged_gpu_strategy"),
    "phenotypic._core._provenance": ("pipeline_source_identity",),
    "phenotypic._cli._cli_output_manager": ("OutputManager",),
    "phenotypic._cli._cli_state_management": (
        "create_initial_state",
        "embed_revisions_config",
        "exclude_terminal_failures_for_datasets",
        "get_remaining_images_for_datasets",
        "load_processing_state",
        "run_initiation_config",
        "save_processing_state",
        "update_state_from_events",
        "validate_resume_compatibility",
    ),
    "phenotypic._cli._cli_staged_resume": (
        "build_staged_resume_plan",
        "migrate_legacy_stage3_markers",
        "pipeline_content_digest",
        "submitted_pipeline_digest",
        "reconcile_stage3_publications",
    ),
    "phenotypic._cli._cli_process_only": ("resolve_process_format",),
    "phenotypic._cli._cli_recompile_slurm_scripts": (
        "TASK_FINALIZE",
        "TASK_MEASUREMENTS",
        "build_recompile_tasks",
        "generate_recompile_slurm_scripts",
        "recompile_attempt_dir",
    ),
    "phenotypic._cli._cli_interactive": ("execute_dry_run", "get_sample_datasets"),
    "phenotypic._cli._cli_validation": (
        "UnstageableGpuDetectorError",
        "validate_execution_config",
    ),
    "phenotypic._cli._cli_stage2_token": ("staged_detector_slot",),
}

_CLI_RUNTIME_MODULE_BY_NAME: dict[str, str] = {
    name: module_name for module_name, names in _CLI_RUNTIME_IMPORTS.items() for name in names
}


def _use_utf8_output_streams() -> None:
    """Encode ``sys.stdout`` and ``sys.stderr`` as UTF-8 when they are not already.

    On Windows a redirected stream (a pipe, a file, or the GUI run console's
    ``subprocess.PIPE``) takes the locale code page, typically cp1252, which
    cannot encode the CLI's status glyphs (``\\u2713``, ``\\u2192``, box
    drawing). rich then raises ``UnicodeEncodeError`` on the first one and the
    run dies before it starts. The run console decodes the child's output as
    UTF-8 (``_gui/run_console/_runner.py``), so UTF-8 is also what that reader
    expects. A stream that is already UTF-8 (POSIX locales, the Windows
    console, click's ``CliRunner``) or that cannot be reconfigured is left
    alone.
    """
    import codecs

    for stream in (sys.stdout, sys.stderr):
        encoding = getattr(stream, "encoding", None)
        reconfigure = getattr(stream, "reconfigure", None)
        if not encoding or reconfigure is None:
            continue
        if codecs.lookup(encoding).name != "utf-8":
            reconfigure(encoding="utf-8")


def _load_cli_runtime() -> None:
    """Bind the heavy runtime names into this module's globals.

    **The ``all(...) -> continue`` skip is what keeps an active
    ``mock.patch("phenotypic.phenotypicCLI.<name>")`` in force.** It reads as a
    performance shortcut and is not one: ``mock.patch.__enter__`` reads the original
    through ``__getattr__`` below, which runs this loader and binds every name of every
    module *before* the patch body executes. Every later call -- ``phenotypic_cli``,
    ``_migrate_legacy_success_evidence``, ``_regenerate_missing_overlays``,
    ``_handle_recompile_slurm``, all of which run while a test's patch is live -- then
    finds each module fully bound and skips it, so the Mock is never overwritten.
    Delete the skip and every ``mock.patch`` on a deferred CLI name is silently
    un-mocked mid-command, with the real implementation running in its place.

    The skip has a second consequence: **each binding is a one-time snapshot**, so patch
    ``phenotypic.phenotypicCLI.<name>``, never the defining module. A source-module patch
    open across the first load in a process leaves the Mock bound here after it exits,
    for the life of the interpreter, because the module is never re-read.
    ``tests/unit/ci/test_cli_runtime_patch_targets.py`` is a partial net against that.

    There is deliberately only one such mechanism: spec Amendment A/P1 (as amended)
    removed a redundant ``setdefault`` here, because two independent protections meant
    no single-line mutation could redden the guard that names this behaviour.
    """
    module_globals = globals()
    for module_name, names in _CLI_RUNTIME_IMPORTS.items():
        if all(name in module_globals for name in names):
            continue
        module = importlib.import_module(module_name)
        for name in names:
            module_globals[name] = getattr(module, name)


def __getattr__(name: str) -> Any:
    """Serve a heavy runtime name to code outside this module (imports, ``mock.patch``)."""
    if name in _CLI_RUNTIME_MODULE_BY_NAME:
        _load_cli_runtime()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Keep ``dir()`` / ``inspect.getmembers`` showing the full surface before the load.

    Same shape as the lazy package ``__init__``s; the deferred-name table stands in for
    their ``__all__``.
    """
    return sorted(set(globals()) | set(_CLI_RUNTIME_MODULE_BY_NAME))


# Set up logger
logger = logging.getLogger(__name__)

# Resolved at import time so Click `help=` strings and echo messages track the
# schema enum rather than hard-coding the column name literal.
_DATASET_COL: str = str(EXPERIMENT.DATASET)

#: Modes that never write an image store from a pipeline, so a durability
#: promise about that write would be a lie. ``recompile`` refreshes aggregate
#: outputs from an existing run; ``migrate`` (Phase 5) converts legacy ``.h5``
#: runs. ``migrate`` is listed ahead of its own arrival deliberately -- click's
#: ``Choice`` rejects the spelling until then, so this set is the only place
#: the contract can be recorded, and it will not need editing when the mode
#: lands. Spec §3.7 / Phase 3 Task 3.7.
DURABLE_WRITES_REJECTED_MODES: frozenset[str] = frozenset(
    {"recompile", "migrate"}
)


#: Stand-ins reported by :func:`_prior_scientific_artifact_names` when the
#: output root cannot be enumerated at all. They are not entry names, so they
#: are wrapped in angle brackets to read as a condition rather than a file.
_OUTPUT_ROOT_NOT_A_DIRECTORY = "<not a directory>"
_OUTPUT_ROOT_UNREADABLE = "<unreadable>"


def _holds_run_output(
    directory: Path, *, seeded_files: frozenset[Path] = frozenset()
) -> bool:
    """Return whether ``directory`` actually holds an earlier run's output.

    Every run scaffolds its output tree up front -- ``results/<ds>/zarr/`` and
    ``deliverables/overlays/<ds>/`` exist from the first moment, empty, before
    a single image is written. Treating those as science would fire the restart
    guard on every run that ever started, so emptiness is what separates
    scaffolding from output. This is the non-empty test the pre-inversion
    allowlist applied to ``results``/``deliverables``/``qc``, kept now that the
    set of interesting locations is open (``--mode process`` mirrors to the
    output *root*).

    A ``*.ome.zarr`` directory counts even when empty: the path itself is a
    published store identity, not scaffolding. A symlink counts too -- its
    target is outside this tree and cannot be vouched for.

    Args:
        directory: A real, non-symlink directory under the output root.
        seeded_files: Exact paths of regular files a run writes before any
            image, which count as scaffolding too. Matched by full path, so
            a file of the same name elsewhere is still output.

    Returns:
        ``True`` on the first real file, store directory, or symlink found.

    Raises:
        OSError: If any level cannot be listed; the caller fails closed.
    """
    if directory.name.endswith(STORE_SUFFIX):
        return True
    stack = [directory]
    while stack:
        for child in stack.pop().iterdir():
            if child.name.endswith(STORE_SUFFIX) or child.is_symlink():
                return True
            if child.is_dir():
                stack.append(child)
            elif child not in seeded_files:
                return True
    return False


def _prior_scientific_artifact_names(
    output_dir: Path,
    *,
    pipeline_snapshot_name: str | None = None,
) -> list[str]:
    """Name every top-level entry a ``--restart`` would *not* clear.

    ``--restart`` re-runs the orchestration against clean machine-state while
    preserving output artifacts, so anything :func:`clear_machine_state` does
    not delete survives into the new run. Exchanging the approved image subset
    across such a directory would silently mix two runs' science, which is what
    the caller refuses.

    Three kinds of entry are *not* an earlier run's science: machine-state the
    restart clears itself, scaffolding (see :func:`_holds_run_output`), and
    the run's own pipeline config. A run seeds that config into
    ``deliverables/`` before any image (:func:`_seed_pipeline_config`), with
    the publication lock file beside it; output trees from before that
    change instead hold a copy at the root under the source file's basename.
    A tree seeded before the typed-suffix flip holds the seed under its old
    name, ``pipeline.json.pht-pipe``, which is scaffolding too.

    Fails closed: a path that is not a directory, or a root that cannot be
    enumerated, is reported as holding artifacts rather than assumed fresh.
    ``Path.exists()`` and ``Path.is_dir()`` swallow ``OSError`` internally and
    answer ``False``, so both probes run inside the ``try`` -- outside it, an
    unreadable root would report "fresh" while the identical error one line
    later is treated as "assume artifacts present".

    Args:
        output_dir: Prospective run output root.
        pipeline_snapshot_name: Basename of this run's ``--pipeline`` file, so
            an older tree's copy of it at the output root is not mistaken for
            science. ``None`` classifies every file at the root as science.

    Returns:
        Sorted names of the blocking entries, or one of the
        ``<...>`` stand-ins above when the root itself is the problem. Empty
        when a restart would preserve nothing from an earlier run.
    """
    root = Path(output_dir)
    seeded_config, old_typed_seed, _plain = pipeline_config_candidates(root)
    seeded_files = frozenset(
        {
            seeded_config,
            old_typed_seed,
            pipeline_publication_lock_path(seeded_config),
        }
    )
    blocking: list[str] = []
    try:
        if not root.exists():
            return []
        if not root.is_dir():
            return [_OUTPUT_ROOT_NOT_A_DIRECTORY]
        for entry in root.iterdir():
            if _is_ignorable_output_entry(entry, allow_machine_state=True):
                continue
            if entry.is_symlink():
                blocking.append(entry.name)
                continue
            if (
                pipeline_snapshot_name is not None
                and entry.name == pipeline_snapshot_name
                and entry.is_file()
            ):
                continue
            if entry.is_dir() and not _holds_run_output(
                entry, seeded_files=seeded_files
            ):
                continue
            blocking.append(entry.name)
    except OSError:
        return [_OUTPUT_ROOT_UNREADABLE]
    return sorted(blocking)


def _has_prior_scientific_artifacts(output_dir: Path) -> bool:
    """Return whether restart would preserve artifacts from an earlier run.

    Thin boolean view of :func:`_prior_scientific_artifact_names`; see there for
    the classification rules and the fail-closed exits.

    Args:
        output_dir: Prospective run output root.

    Returns:
        ``True`` when at least one top-level entry would survive a restart.
    """
    return bool(_prior_scientific_artifact_names(output_dir))


def _refuse_unmigrated_output(output_dir: Path, *, mode: str) -> None:
    """Refuse a tree the forward path cannot read as it stands.

    Applied to **every mode that writes or reprocesses** -- ``full``,
    ``measure``, ``recompile``, ``process`` -- because after Phase 6 the
    forward path genuinely cannot read an unconverted image. ``migrate``
    itself is exempt: it is the remedy, and guarding it with its own
    predicate makes the tree unmigratable (ledger MIG-19).

    Three independent reasons, one call site so the severities cannot drift:

    1. **Per-image format** -- a dataset still holds ``.h5`` results with no
       valid store. The predicate is shared with the viewer, so the two cannot
       disagree about what "needs migrating" means; only the severity differs,
       a writing mode refusing where the viewer reports.
    2. **Run-state schema** -- the tree predates the consolidated per-image
       record and identity schema (spec D1, §11.1). See
       :mod:`phenotypic._cli._cli_schema_gate`, which owns the detection and
       stays inert until P3 arms it.
    3. **Tables layout** -- a store still keeps its measurement tables in the
       v1 flat layout (#281 spec D5), found by
       :func:`~phenotypic._cli._cli_tables_v1.first_v1_store`.

    Format conversion rewrites the entire results tree, so it is typed
    deliberately rather than triggered as a side effect of an unrelated run.

    Args:
        output_dir: Run output root.
        mode: The mode being refused, for the message.

    Raises:
        click.UsageError: At least one dataset holds an ``.h5`` result whose
            store is absent or invalid, or the run-state schema is one this
            build cannot read.
    """
    from phenotypic._cli._cli_schema_gate import refuse_unconverted_schema
    from phenotypic.sdk_ import MIGRATION_REMEDY, datasets_needing_migration

    legacy = datasets_needing_migration(output_dir)
    if legacy:
        raise click.UsageError(
            f"--mode {mode} cannot read this output: dataset(s) "
            f"{', '.join(legacy)} still hold unconverted .h5 results. "
            f"Convert them first with:\n"
            f"  python -m phenotypic {MIGRATION_REMEDY} "
            f"--output {output_dir}"
        )
    refuse_unconverted_schema(output_dir, mode=mode)
    # 3. Per-image tables layout (#281 spec D5): a store still in the v1 flat
    # layout. CLI-only, and deliberately not part of
    # `datasets_needing_migration`, which every `resolve_run_state` poll runs.
    from phenotypic._cli._cli_tables_v1 import first_v1_store

    v1_store = first_v1_store(output_dir)
    if v1_store is not None:
        raise click.UsageError(
            f"--mode {mode} cannot read this output: {v1_store} still holds "
            "its measurement tables in the v1 flat layout "
            "(tables/measurements/). Convert the tree to per-pipeline table "
            f"folders first with:\n"
            f"  python -m phenotypic {MIGRATION_REMEDY} --output {output_dir}"
        )


def _refuse_run_inputs_the_run_would_delete(
    *,
    output_dir: Path,
    overwrite: bool,
    restart: bool,
    run_inputs: Sequence[tuple[str, Optional[Path]]],
) -> None:
    """Refuse a run whose own inputs ``--overwrite`` or ``--restart`` would delete.

    ``--overwrite`` removes the whole output directory and ``--restart`` removes
    the non-preserved machine state under ``.phenotypic/``, both before the
    run has finished reading its inputs (the metadata snapshot, startup
    preparation and every worker read them later). A run input stored in
    either place would be deleted and then reported missing, or, for an
    already-snapshotted manifest, silently lost (spec F3, F27). Called only in
    the modes that reach those deletes (``full`` and ``process``), and outside
    ``--skip-validation``: this protects the user's files, it does not advise.

    **Both spellings of every path are compared** (phase-A review A1). The
    *lexical* spelling (absolute, links not followed) is what a delete removes:
    ``shutil.rmtree`` unlinks a symlink stored under ``--output`` without
    following it, so the run then fails to read the link it named. The
    *resolved* spelling catches an alias that reaches the output from outside
    it. A path is refused when either spelling lies in either spelling of the
    deleted location.

    The restart targets come from :func:`machine_state_restart_targets`, the
    same list ``clear_machine_state`` deletes, so the refusal and the delete
    cannot disagree. Every image a scan of ``--input`` finds is checked
    against them too (P5 review C1): with ``--input`` equal to ``--output``
    a dataset folder named ``progress`` is a legacy restart target although
    ``--input`` itself lies in none.

    Args:
        output_dir: The run's ``--output``.
        overwrite: Whether ``--overwrite`` was given.
        restart: Whether ``--restart`` was given.
        run_inputs: ``(option, path)`` pairs; ``None`` paths are skipped.

    Raises:
        click.UsageError: A run input lies where the run would delete it.
    """
    if not (overwrite or restart):
        return

    def spellings(path: Path) -> set[Path]:
        return {Path(os.path.abspath(path)), Path(path).resolve(strict=False)}

    def inside(path: Path, roots: set[Path]) -> bool:
        return any(
            candidate == root or candidate.is_relative_to(root)
            for candidate in spellings(path)
            for root in roots
        )

    output_roots = spellings(Path(output_dir))
    restart_targets = (
        machine_state_restart_targets(Path(output_dir))
        if restart and Path(output_dir).exists()
        else []
    )
    # An input image inside a restart target, though --input itself is not:
    # a dataset folder named like the legacy root-level `progress/` when
    # --input is --output (P5 review C1). The scan is read-only, and only
    # paid for when --restart has something to delete.
    input_root = dict(run_inputs).get("--input")
    if restart_targets and input_root is not None:
        try:
            scanned = scan_directory_structure(Path(input_root))
        except (FileNotFoundError, ValueError):
            scanned = {}
        for image in (path for paths in scanned.values() for path in paths):
            for target in restart_targets:
                if inside(image, spellings(target)):
                    raise click.UsageError(
                        f"--input image {image} lies inside {target}, which "
                        "--restart clears as machine state. Rename that "
                        "folder or file, then run again."
                    )
    for option, path in run_inputs:
        if path is None:
            continue
        if overwrite and inside(Path(path), output_roots):
            raise click.UsageError(
                f"{option} {path} lies inside --output {output_dir}, which "
                "--overwrite deletes before the run has finished reading it. "
                "Move it outside the output directory, or choose a different "
                "--output."
            )
        for target in restart_targets:
            if inside(Path(path), spellings(target)):
                kept = ", ".join(sorted(preserved_on_restart_names()))
                raise click.UsageError(
                    f"{option} {path} lies inside the machine state that "
                    f"--restart clears ({target}). Only {kept} are kept. Move "
                    "it outside .phenotypic/ before restarting."
                )


def _reference_operation_paths_for(
    pipeline_json: Optional[Path], cli_mode: str
) -> list[str]:
    """Tree paths of the reference-metadata operations a run in *cli_mode* executes.

    Empty for ``recompile``/``migrate`` and when the pipeline cannot be
    loaded: the pipeline validation reports a load failure in its own words.
    """
    if pipeline_json is None or cli_mode not in ("full", "process", "measure"):
        return []
    from phenotypic._cli._cli_preflight import RunMode
    from phenotypic._cli._cli_reference import reference_operation_paths
    from phenotypic._core._image_pipeline import ImagePipeline

    try:
        pipeline = ImagePipeline.from_json(pipeline_json)
    except Exception:  # noqa: BLE001 - reported by the pipeline validation
        return []
    # The guard above admits only full/process/measure, which is RunMode.
    return reference_operation_paths(pipeline, cast(RunMode, cli_mode))


def _refuse_grid_preset_unlike_cli_grid(
    *,
    pipeline_json: Optional[Path],
    cli_mode: str,
    image_type: str,
    nrows: Optional[int],
    ncols: Optional[int],
) -> None:
    """Refuse ``--nrows``/``--ncols`` that contradict the pipeline's grid preset.

    In ``--mode full`` the flags shape each ``GridImage`` (``resolve_grid_shape``:
    flag, then preset, then 8 x 12), while a pipeline that presets both
    ``nrows`` and ``ncols`` and holds no grid finder of its own makes
    ``measure()`` add ``CenteredAutoGridFinder`` with the *preset* shape. When
    the two shapes differ, the two grids disagree on colonies' ``Grid_*``
    positions and every image fails with ``MeasurementConflictError`` (it
    used to lose those colonies silently). One refusal up front, un-skippable
    and before anything under ``--output`` changes, is truer than every image
    failing one at a time.

    A pipeline that cannot be loaded is left to the pipeline validation, which
    reports it in its own words. Other modes are not checked: ``process`` never
    calls ``measure()`` (it runs only embedders that need no objects, which
    carry their own grid; see :func:`_refuse_process_meas_it_would_lose`),
    and ``measure``
    re-measures stores whose grid the forward run
    recorded, which a per-image ``MeasurementConflictError`` reports.

    Raises:
        click.UsageError: The flags give the images a grid other than the preset.
    """
    if pipeline_json is None or cli_mode != "full" or image_type != "GridImage":
        return
    if nrows is None and ncols is None:
        return
    from phenotypic._cli._cli_utils import resolve_grid_shape
    from phenotypic._core._image_pipeline import ImagePipeline
    from phenotypic.abc_ import GridFinder

    try:
        pipeline = ImagePipeline.from_json(pipeline_json)
    except Exception:  # noqa: BLE001 - reported by the pipeline validation
        return
    preset = (pipeline.nrows, pipeline.ncols)
    if None in preset or any(
        isinstance(step, GridFinder) for step in pipeline.get_meas().values()
    ):
        return
    image_grid = resolve_grid_shape(
        cli_nrows=nrows,
        cli_ncols=ncols,
        pipeline_nrows=pipeline.nrows,
        pipeline_ncols=pipeline.ncols,
    )
    if image_grid == preset:
        return
    raise click.UsageError(
        f"--nrows/--ncols lay the images out as {image_grid[0]} rows x "
        f"{image_grid[1]} columns, but the pipeline presets nrows={preset[0]}, "
        f"ncols={preset[1]}, "
        "so measure() would lay out a second grid with "
        f"CenteredAutoGridFinder(nrows={preset[0]}, ncols={preset[1]}) and the "
        "two would disagree on colonies' grid positions. Pass "
        f"--nrows {preset[0]} --ncols {preset[1]}, or remove nrows and ncols "
        "from the pipeline file so measure() uses the images' grid."
    )


def _refuse_process_meas_it_would_lose(
    *,
    pipeline_json: Optional[Path],
    layer: Optional[str],
    process_format: str,
) -> None:
    """Refuse a ``--mode process`` that would lose a ``meas`` table; warn on skips.

    Process mode runs the ``meas`` entries a store can hold (#281 spec E4,
    user decision 2026-11-18): in v1, the embedders whose
    ``requires_objects`` is false (a grid embedder). With a flat output (``--process-format tiff``,
    ``--layer objmap``/``detect_mat``) such an entry's table would be lost,
    so it is refused here, un-skippable and before anything under
    ``--output`` changes. Every other entry is skipped, as process mode
    always skipped ``meas``, and named in one warning line with its reason
    (it needs objects, or it is not an embedder). The check
    is :func:`~phenotypic._cli._cli_process_meas.process_meas_refusal`, the
    one the per-image core also runs. A pipeline that cannot be loaded is
    left to the pipeline validation, which reports it in its own words.

    Args:
        pipeline_json: The ``--pipeline`` file.
        layer: The ``--layer``; ``None`` outside process mode, which returns.
        process_format: The resolved ``--process-format``.

    Raises:
        click.UsageError: Naming each runnable ``meas`` slot whose table the
            output would lose.
    """
    if pipeline_json is None or layer is None:
        return
    from phenotypic._cli._cli_process_meas import (
        process_meas_refusal,
        skipped_measurers_warning,
    )
    from phenotypic._core._image_pipeline import ImagePipeline

    try:
        pipeline = ImagePipeline.from_json(pipeline_json)
    except Exception:  # noqa: BLE001 - reported by the pipeline validation
        return
    refusal = process_meas_refusal(
        pipeline, layer=layer, process_format=process_format
    )
    if refusal is not None:
        raise click.UsageError(refusal)
    skipped = skipped_measurers_warning(pipeline)
    if skipped is not None:
        click.echo(f"Warning: {skipped}.", err=True)


def _resolve_embed_stage(config: "ExecutionConfig") -> "EmbedStageFacts":
    """Resolve ``--embed-stage`` into ``config.embed_stage``, refusing R1 and R2.

    Called in the read-only half, outside ``--skip-validation`` and above
    ``--restart``/``--overwrite`` handling, ``mint_run_identity`` and the
    ``--dry-run`` exit (#282 spec §4.7). Prints U9's and O5's notes, one
    line each. A pipeline that cannot be loaded resolves ``inline``, prints
    nothing, and is left to the pipeline validation.

    Returns:
        The pipeline's facts, which the continuation's adoption decides from.

    Raises:
        click.UsageError: R1 (``gpu`` with ``--mode process``) or R2 (an
            embedder that cannot run in the resolved stage).
    """
    from phenotypic._cli._cli_embed_stage import (
        decide_embed_stage,
        embed_stage_facts,
        load_pipeline_or_none,
    )
    from phenotypic._cli._cli_execution_strategies import recorded_pipeline_sha256
    from phenotypic._cli._cli_preflight import run_mode_of

    mode = run_mode_of(config)
    # R1 is refused inside decide_embed_stage, after this load. The order is
    # deliberate (one decision function for the CLI and the GUI, #283 PB1) and
    # costs only a wasted load on `--mode process --embed-stage gpu`: without
    # a sha the load never raises, and process never defers.
    can_defer = mode in ("full", "measure") and (
        config.embed_stage_request == "gpu"
        or config.embed_stage_request == "auto" and (config.is_slurm_mode() or config.resume)
    )
    pipeline = load_pipeline_or_none(
        config.pipeline_json,
        submitted_sha256=recorded_pipeline_sha256(config) if can_defer else None,
    )
    if can_defer:
        config.staged_pipeline = pipeline
    facts = embed_stage_facts(pipeline)
    decision = decide_embed_stage(
        facts,
        config.embed_stage_request,
        mode=mode,
        is_slurm=config.is_slurm_mode(),
        gpu_slurm_given=bool(config.gpu_slurm_args),
        recorded=None,
        continuing=False,
    )
    config.embed_stage = decision.stage
    if pipeline is not None:
        for note in decision.notes:
            click.echo(f"Note: {note}.", err=True)
    return facts


def _refuse_in_place_run(
    *,
    pipeline_json: Optional[Path],
    input_path: Path,
    layer: str,
    process_format: str,
    overwrite: bool,
    image_manifest: Optional[Path] = None,
) -> None:
    """Refuse an in-place process run that would be unsafe (#281 spec E7).

    ``--mode process`` with ``--output`` equal to ``--input`` adds the
    pipeline's run folder to each input store where it is. The refusals are
    :func:`~phenotypic._cli._cli_process_in_place.in_place_refusal`'s, in its
    order, raised as one usage-error line each (exit 2). ``--restart`` is
    admitted in place: it clears only ``.phenotypic/`` machine state, which
    :func:`_refuse_run_inputs_the_run_would_delete` then checks as anywhere
    else. Called in the read-only half, outside ``--skip-validation``, and
    above ``--restart``/``--overwrite`` handling, ``mint_run_identity`` and the
    ``--dry-run`` exit, so a refused run leaves the tree byte-identical. A
    pipeline that cannot be loaded, or an input the scan or the
    ``--image-manifest`` rejects, is left to the checks that report it in
    their own words. The per-store checks see exactly the images the run
    would process. Leftover ``.part`` directories of interrupted in-place
    writes are listed in one warning line and left alone.

    Raises:
        click.UsageError: The first refusal that applies.
    """
    from phenotypic._cli._cli_process_in_place import (
        in_place_refusal,
        transaction_debris,
    )
    from phenotypic._core._image_pipeline import ImagePipeline

    if pipeline_json is None:
        return
    try:
        pipeline = ImagePipeline.from_json(pipeline_json)
    except Exception:  # noqa: BLE001 - reported by the pipeline validation
        return
    # The images the run would process: the same scan and --image-manifest
    # selection as below (P5 review M7), so an unselected file is not blamed.
    try:
        scanned = scan_directory_structure(input_path)
        if image_manifest is not None:
            scanned = apply_image_manifest(scanned, image_manifest, input_path)
    except (FileNotFoundError, ValueError, ImageManifestError):
        scanned = {}
    refusal = in_place_refusal(
        pipeline=pipeline,
        input_root=input_path,
        stores=[path for paths in scanned.values() for path in paths],
        layer=layer,
        process_format=process_format,
        overwrite=overwrite,
    )
    if refusal is not None:
        raise click.UsageError(refusal)
    _orphaned, parts = transaction_debris(input_path)
    if parts:
        # Named, never deleted: the tree is the user's (P5 review M6).
        click.echo(
            "Warning: leftover parts of interrupted in-place writes, not "
            "touched: " + ", ".join(str(part) for part in parts) + ". Delete "
            "them once no run is writing here.",
            err=True,
        )


def _refuse_unusable_reference_table(
    *,
    metadata_csv: Optional[Path],
    overwrite: bool,
    output_dir: Path,
    process_mode: bool,
) -> None:
    """Refuse a reference-metadata run whose table cannot serve it.

    Called in the read-only half, above ``--restart``, ``--overwrite``,
    ``mint_run_identity`` and ``--dry-run``, and outside ``--skip-validation``
    like the ``--metadata`` parse it extends: a bad table must not cost the
    user a changed output first. Without ``--metadata`` it checks the snapshot
    the run would fall back to, exactly as ``resolve_reference_table_path``
    picks it (full: ``deliverables/metadata.<ext>``; process:
    ``.phenotypic/reference_metadata.<ext>``, either suffix).

    Raises:
        click.UsageError: ``--overwrite`` without ``--metadata`` (the snapshot
            the run would fall back to is deleted); no table at all
            (``PF-REF-NO-TABLE``); a ``.csv`` and a ``.tsv`` snapshot both
            present; a ``--metadata`` that is not the table the run snapshots
            (``metadata_csv_payload``, the snapshot's own check); or a table
            that is not a valid reference table.
    """
    from phenotypic._cli._cli_preflight import HINTS
    from phenotypic._core._reference_context import (
        ReferenceContext,
        ReferenceTableError,
    )
    from phenotypic._cli._cli_reference import (
        metadata_csv_payload,
        reference_table_snapshot_path,
    )

    if metadata_csv is not None:
        table, label = Path(metadata_csv), "--metadata"
        try:
            metadata_csv_payload(table)
        except ValueError as exc:
            raise click.UsageError(str(exc)) from exc
    elif overwrite:
        raise click.UsageError(
            "--overwrite deletes the run's reference metadata snapshot; "
            "pass --metadata with the table this pipeline reads."
        )
    else:
        try:
            snapshot = reference_table_snapshot_path(
                output_dir, process_mode=process_mode
            )
        except ValueError as exc:  # both a .csv and a .tsv snapshot
            raise click.UsageError(str(exc)) from exc
        if snapshot is None:
            raise click.UsageError(
                "[PF-REF-NO-TABLE] The pipeline reads reference metadata but no "
                "--metadata was given and the run has no snapshot to fall back to.\n"
                f"    → {HINTS['PF-REF-NO-TABLE']}"
            )
        table, label = snapshot, f"reference metadata snapshot {snapshot}"
    try:
        ReferenceContext(table)
    except ReferenceTableError as exc:
        raise click.UsageError(f"{label}: {exc}") from exc


def _print_dry_run_mutation_preview(
    output_dir: Path, *, restart: bool, will_overwrite: bool
) -> None:
    """State what the real run would delete, without deleting it.

    A ``--dry-run`` exits before the mutating half of :func:`phenotypic_cli`,
    so ``--restart`` and ``--overwrite`` become previews (spec §1, D5). The
    restart list is :func:`machine_state_restart_targets`, the same list
    ``clear_machine_state`` deletes.

    Args:
        output_dir: The run's ``--output``.
        restart: Whether ``--restart`` was given.
        will_overwrite: Whether ``--overwrite`` would delete existing content.
    """
    if will_overwrite:
        entries = sorted(output_dir.iterdir())
        click.echo(
            f"Dry run: --overwrite would delete {len(entries)} entries under "
            f"{output_dir}:"
        )
        for entry in entries[:10]:
            click.echo(f"  - {entry.name}")
        if len(entries) > 10:
            click.echo(f"  ... and {len(entries) - 10} more")
    if restart:
        targets = (
            machine_state_restart_targets(output_dir)
            if output_dir.exists()
            else []
        )
        kept = ", ".join(sorted(preserved_on_restart_names()))
        click.echo(
            f"Dry run: --restart would clear {len(targets)} machine-state "
            f"entries under {output_dir} (kept: {kept}):"
        )
        for target in targets[:10]:
            click.echo(f"  - {target.relative_to(output_dir)}")
        if len(targets) > 10:
            click.echo(f"  ... and {len(targets) - 10} more")


def _refuse_ambiguous_metadata_snapshot(output_dir: Path) -> None:
    """Refuse, as a usage error, an output holding two metadata snapshots.

    Spec B5: a run keeps exactly one ``deliverables/metadata.<ext>``. When
    both ``metadata.csv`` and ``metadata.tsv`` exist (a suffix switch
    interrupted between publishing the new one and retiring the old), every
    mode that would read the snapshot refuses here, in the read-only half,
    before anything under ``--output`` is written. Re-passing ``--metadata``
    to a full run or a recompile replaces the snapshot and heals the pair;
    so does deleting the stale file by hand.

    Raises:
        click.UsageError: Both snapshots exist.
    """
    if not output_dir.exists():
        return
    try:
        resolve_metadata_snapshot_path(output_dir)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc


def _refuse_live_slurm_run(output_dir: Path) -> None:
    """Exit when a live SLURM run may still own *output_dir*.

    Read-only, and called before the first write of every mode that rewrites
    run state over an existing output (forward modes and recompile). An
    unknown scheduler answer refuses too, but is reported as unknown -- never
    as an active job -- with where and how it can be checked. A closed
    lifecycle fence never queries the scheduler. See ``live_slurm_job_ids``.
    """
    if not output_dir.exists():
        return
    from phenotypic._cli._cli_staged_orchestration import live_slurm_job_ids

    jobs = live_slurm_job_ids(output_dir)
    if not jobs:
        return
    lines = [
        "Error: Cannot continue, restart, overwrite or recompile "
        f"{output_dir}: an earlier SLURM run may still own it."
    ]
    if jobs.live:
        lines.append(
            f"SLURM jobs are active: {', '.join(jobs.live)}. Wait for them to "
            f"finish or cancel them (scancel {' '.join(jobs.live)}), then run "
            "the command again."
        )
    if jobs.unverified:
        lines.append(
            "Ledgered SLURM jobs are unverified: "
            f"{', '.join(jobs.unverified)}. The scheduler could not report "
            "their state from this host, so they may be running or long "
            "finished."
        )
    if jobs.unresolved:
        submissions = ", ".join(
            comment.removeprefix("phenotypic:") for comment in jobs.unresolved
        )
        lines.append(
            "The scheduler could not be queried from this host, so PhenoTypic "
            "cannot tell whether these unrecorded submissions are running: "
            f"{submissions}."
        )
    if jobs.unverified or jobs.unresolved:
        lines.append(
            "Run the same command on a cluster node where `squeue` works. "
            "To check by hand:"
        )
        lines.extend(f"  sacct -j {job_id}" for job_id in jobs.unverified)
        lines.extend(
            f"  squeue --noheader --format='%i|%k' | grep '{comment}'"
            for comment in jobs.unresolved
        )
    click.echo("\n".join(lines), err=True)
    sys.exit(RunExitCode.ERROR)


def _retire_dead_fence(output_dir: Path, *, submitting: bool) -> None:
    """Close a dead ``active`` lifecycle fence and say so (#281 spec C13).

    Called in the mutating half only, after :func:`_refuse_live_slurm_run`
    passed. See ``retire_dead_lifecycle_fence``.

    A fence with no ledger row is never retired, because its submitter may
    still be preparing its first ``sbatch`` (review I4). A SLURM submission
    over it is refused here, exit ``1``, naming the fence. That is the refusal
    ``initialize_slurm_lifecycle`` made before the retire existed, raised
    before anything else is written. A local run is not refused: it never
    publishes a fence, so it was never refused by one.

    If retirement detects a concurrent change, every caller stops before
    resetting or republishing the output.

    Args:
        output_dir: Run output root.
        submitting: Whether this invocation will publish a SLURM fence.
    """
    if not output_dir.exists():
        return
    from phenotypic._cli._cli_staged_orchestration import (
        SlurmFenceChangedError,
        retire_dead_lifecycle_fence,
        unledgered_active_fence,
    )

    unledgered = unledgered_active_fence(output_dir)
    if unledgered is not None:
        if submitting:
            from phenotypic._cli._cli_slurm_lifecycle import lifecycle_state_path

            fence = lifecycle_state_path(output_dir)
            click.echo(
                f"Error: Cannot submit to {output_dir}: SLURM generation "
                f"{unledgered} holds the active lifecycle fence {fence} and "
                "has recorded no job yet, so another invocation may still be "
                "preparing its submission. Wait for it and run the command "
                "again. If no invocation is running (a submitter that died "
                "before its first sbatch leaves this state), delete "
                f"{fence} and run the command again.",
                err=True,
            )
            sys.exit(RunExitCode.ERROR)
        return
    try:
        retired = retire_dead_lifecycle_fence(output_dir)
    except SlurmFenceChangedError as exc:
        click.echo(
            f"Error: Cannot proceed with {output_dir}. {exc}. Retry the command.",
            err=True,
        )
        sys.exit(RunExitCode.ERROR)
    if retired is not None:
        click.echo(
            f"Note: closed SLURM generation {retired}, whose fence was still "
            "active although none of its jobs is queued or running."
        )


def _metadata_suffix_callback(
    ctx: click.Context, param: click.Parameter, value: Optional[Path]
) -> Optional[Path]:
    """Refuse a ``--metadata`` table that is neither ``.csv`` nor ``.tsv``.

    Spec B4: a user table may be either, the delimiter chosen by suffix, and any
    other suffix is refused. A Click callback rather than a check in the
    read-only half, so the refusal is Click's own usage error (exit ``2``)
    raised during parsing, before any mode's own logic runs -- the same exit
    every other malformed option gets, and in every mode alike.
    """
    if value is None:
        return value
    from phenotypic.sdk_ import INPUT_TABLE_SUFFIXES

    if value.suffix.lower() not in INPUT_TABLE_SUFFIXES:
        raise click.BadParameter(
            f"{value.name!r} must be a .csv or .tsv table (got suffix "
            f"{value.suffix or 'none'!r}); export it as CSV or TSV.",
            ctx=ctx,
            param=param,
        )
    return value


def _snapshot_metadata_csv(
    output_dir: Path, source: Optional[Path]
) -> Optional[Path]:
    """Publish and return the byte-exact startup metadata snapshot.

    The snapshot is ``deliverables/metadata.<ext>``, keeping the source's
    suffix (``.csv`` or ``.tsv``, spec B5). An existing snapshot, under either
    suffix, is reused when no new source is supplied. New bytes are validated
    with the suffix's delimiter and atomically replaced before any processing
    or scheduler submission; a source whose suffix differs from the existing
    snapshot's replaces it. The new snapshot is published and verified
    **first** and the other suffix's file removed after (spec B5, see
    ``remove_other_suffix_snapshot``), so a failure in between leaves two
    snapshots, which every resolver refuses loudly, and never none, which
    would let a continuation run silently without the metadata join. Legacy
    headers are normalized only when the snapshot is read; finalization and
    metadata migration never rewrite these source bytes.
    """
    if source is None:
        return resolve_metadata_snapshot_path(output_dir)

    import hashlib
    import io
    import json

    import pandas as pd
    from phenotypic._cli._cli_reference import remove_other_suffix_snapshot
    from phenotypic.sdk_ import delimiter_for
    from phenotypic.sdk_._file_locking import exclusive_path_lock

    destination = metadata_snapshot_path(output_dir, source.suffix)
    payload = source.read_bytes()
    # Kept although the startup parse already ran the shared reader: pandas
    # refuses an unterminated quote that Polars reads as a header, and this
    # parse is what keeps such bytes from replacing a valid snapshot (review
    # D8 proposed removing it; test_invalid_metadata_never_replaces_existing_
    # snapshot is the counterexample).
    pd.read_csv(io.BytesIO(payload), sep=delimiter_for(source))
    expected_digest = hashlib.sha256(payload).hexdigest()
    state_path = resolve_processing_state_path(output_dir)
    lock_path = state_path.with_name(f".{state_path.name}.lock")
    with exclusive_path_lock(lock_path, timeout=60.0):
        if destination.is_file() and destination.read_bytes() == payload:
            remove_other_suffix_snapshot(destination)
            return destination
        if state_path.is_file():
            raw_state = json.loads(state_path.read_text(encoding="utf-8"))
            raw_config = raw_state.get("config")
            if not isinstance(raw_config, dict):
                raise ValueError("Processing state config is invalid")
            raw_config["metadata_sha256"] = expected_digest
            atomic_write_json(state_path, raw_state)
        atomic_write_bytes(destination, payload)
        if destination.read_bytes() != payload:
            raise OSError(
                f"Metadata snapshot verification failed: {destination}"
            )
        # Retire the other suffix only once the new snapshot is verified.
        remove_other_suffix_snapshot(destination)
    return destination


def _prepare_incremental_startup(
    config: ExecutionConfig,
    datasets: Sequence[Dataset],
    output_dir: Path,
) -> tuple[bool, int]:
    """Publish startup inputs and conservatively migrate exact failures."""
    metadata_snapshot_changed = False
    if not config.measure_only and not config.process_only_layer:
        if config.metadata_csv is not None:
            metadata_destination = metadata_snapshot_path(
                output_dir, config.metadata_csv.suffix
            )
            source_bytes = config.metadata_csv.read_bytes()
            metadata_snapshot_changed = (
                not metadata_destination.is_file()
                or metadata_destination.read_bytes() != source_bytes
            )
        config.metadata_csv = _snapshot_metadata_csv(
            output_dir, config.metadata_csv
        )

    # Before the first work-id below: work-ids read the per-image reference
    # digests this publishes (and a stale manifest must be gone first).
    from phenotypic._cli._cli_reference import publish_reference_inputs

    publish_reference_inputs(config, datasets, output_dir)

    migrated_failures = 0
    if not config.measure_only:
        valid_work_ids = {
            work_id_for_image(config, dataset.name, image)[0]
            for dataset in datasets
            for image in dataset.images
        }
        migrated_failures = migrate_legacy_terminal_failures(
            output_dir, valid_work_ids=valid_work_ids
        )
    return metadata_snapshot_changed, migrated_failures


def _repair_incremental_manifest(
    config: ExecutionConfig,
    state: Any,
    output_dir: Path,
) -> None:
    """Best-effort reconstruction of the display-only progress manifest."""
    try:
        from phenotypic._cli._dashboard._manifest_builder import build_manifest

        inventory = config.full_dataset_inventory
        build_manifest(
            output_dir=output_dir,
            progress_dir=progress_dir(output_dir),
            datasets={name: len(images) for name, images in inventory.items()},
            execution_mode=("slurm" if config.is_slurm_mode() else "local"),
            start_time=state.timestamp.isoformat(timespec="milliseconds"),
            input_path=source_image_stem(config.input_path),
            dataset_inventory=inventory,
            processing_generation=state.config.get("processing_generation"),
            gui_record_generation=os.environ.get(
                "PHENOTYPIC_GUI_RECORD_GENERATION"
            ),
        )
    except Exception:
        logger.warning(
            "Could not repair incremental display manifest", exc_info=True
        )


def _requires_legacy_success_migration(
    state: Any, config: ExecutionConfig
) -> bool:
    """Return whether this resume must synchronously migrate old markers.

    Measure-only reruns always submit every discovered HDF, and their existing
    per-image workers publish fresh success markers after remeasurement.
    Running the legacy migration first would serially validate the same HDF and
    measurement artifacts before the parallel SLURM workers can begin.
    """
    return not (
        getattr(config, "measure_only", False)
        or state.config.get("success_markers_required", False)
    )


def _migrate_legacy_success_evidence(
    state: Any,
    config: ExecutionConfig,
    datasets: Sequence[Dataset],
    output_dir: Path,
) -> int:
    """Promote only validated legacy per-image outputs to general markers."""
    _load_cli_runtime()
    if state.config.get("success_markers_required", False):
        return 0
    from phenotypic._cli._cli_completion import (
        image_data_artifact,
        publish_image_success,
    )
    from phenotypic._cli._cli_process_only import process_only_output_path
    from phenotypic._cli._cli_staged_resume import stage3_completion_exists

    output_manager = OutputManager.from_config(
        base_dir=output_dir,
        ext=config.ext,
        include_dataset_column=config.include_dataset_column,
        overlay_alpha=config.overlay_alpha,
        save_overlays=config.save_overlays,
    )
    staged = uses_staged_gpu_strategy(config)
    promoted = 0
    work_ids: dict[str, dict[str, str]] = {}
    for dataset in datasets:
        dataset_work_ids: dict[str, str] = {}
        ds_state = state.datasets.get(dataset.name, DatasetState())
        for image in dataset.images:
            work_id, relative_path = work_id_for_image(
                config, dataset.name, image
            )
            dataset_work_ids[image.name] = work_id
            legacy_complete = image.name in ds_state.completed
            if staged:
                legacy_complete = legacy_complete or stage3_completion_exists(
                    output_dir, dataset.name, source_image_stem(image)
                )
            if not legacy_complete:
                continue
            if config.process_only_layer is not None:
                artifacts = {
                    "process_output": process_only_output_path(
                        output_dir,
                        image,
                        config.input_path,
                        config.process_only_layer,
                        fmt=config.process_format,
                        in_place=config.in_place,
                    )
                }
                mode = "process"
            else:
                # The same resolver every publisher uses. This path fires
                # on a STORE-era run too -- `stage3_completion_exists` is a
                # store-era signal -- so a hard-coded `"hdf"` here named a
                # file the run never wrote. `publish_image_success` resolves
                # strict=True, and the `except OSError` below swallows the
                # FileNotFoundError, so the symptom was not a crash but a
                # silent refusal to promote and a full reprocess.
                data_key, data_path = image_data_artifact(
                    output_dir,
                    output_manager,
                    dataset.name,
                    source_image_stem(image),
                )
                artifacts = {
                    "measurements": output_manager.get_output_path(
                        dataset.name,
                        "measurements",
                        source_image_stem(image),
                    ),
                    data_key: data_path,
                }
                if config.save_overlays:
                    artifacts["overlay"] = output_manager.get_output_path(
                        dataset.name, "overlays", source_image_stem(image)
                    )
                mode = "full"
            try:
                publish_image_success(
                    output_dir,
                    work_id=work_id,
                    dataset=dataset.name,
                    relative_image_path=relative_path,
                    image_stem=source_image_stem(image),
                    mode=mode,
                    attempt_id="legacy-migration",
                    lifecycle_epoch=str(
                        state.config.get("processing_generation", "legacy")
                    ),
                    artifacts=artifacts,
                )
            except (OSError, RuntimeError, ValueError):
                continue
            promoted += 1
        work_ids[dataset.name] = dataset_work_ids
    state.config["work_ids"] = work_ids
    state.config["success_markers_required"] = True
    state.version = "3.0.0"
    save_processing_state(state, output_dir)
    return promoted


def setup_logging(debug: bool = False):
    """Configure logging for CLI."""
    level = logging.DEBUG if debug else logging.INFO
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.addHandler(handler)


def _run_failure_count(output_dir: Path, failed_now: int = 0) -> int:
    """Accepted images whose current outcome is a terminal failure.

    Asked of the run state rather than of this invocation, because a
    continuation skips the images a previous invocation recorded as terminal
    failures: they are still failed, merely not retried, so a run that exited
    ``COMPLETE_WITH_FAILURES`` keeps exiting it on a plain re-run. The run
    state is the one producer of that count. It is scoped to the accepted
    inventory, and a verified image outranks a failure record left from
    before a ``--restart``, so a stale record does not count.

    Args:
        output_dir: Run output root.
        failed_now: Images this invocation recorded as terminal failures.
            When positive the run state is not consulted: the run has failures
            either way, and a tree without success markers (which the run
            state cannot inventory) still reports them.

    Returns:
        ``failed_now`` when positive, else the run state's failed count.
    """
    if failed_now > 0:
        return failed_now
    from phenotypic.sdk_ import resolve_run_state

    return resolve_run_state(output_dir, depth="shallow").diagnostics.failed


def _sweep_finished_run_stage4_orphans(
    config: ExecutionConfig, output_dir: Path
) -> None:
    """Under deferral, sweep the whole inventory's orphan Stage-4 signals (#282 P4 T4).

    A finished continuation exits at "All images already processed!" and
    never reaches Stage 4, whose own sweep would otherwise remove the signals
    a crash left between an image's record and their consumption (plan
    review I7). A no-op for a run that embeds inline.
    """
    from phenotypic._cli._cli_embed_stage import defers_embeddings

    if not defers_embeddings(config):
        return
    from phenotypic._cli._cli_stage4_worker import (
        sweep_run_orphan_stage4_signals,
    )

    sweep_run_orphan_stage4_signals(output_dir)


def _plan_slurm_no_detector_continuation(
    config: ExecutionConfig, datasets: Sequence[Any], output_dir: Path
) -> None:
    """Plan a SLURM continuation of a Stage-4 run without a ``GpuDetector`` (#282 P5 T2).

    Content-defined, from each remaining image's ``stage4_status``
    (``split_stage4_pending``): an image that finished Stages 1-3 waits on
    Stage 4 only, and the single-pass "stage3" role skips it. When every
    remaining image is such a one, the controller starts at its ``"stage4"``
    phase (plan review C1), so no Stage-3 chunk is submitted for nothing.

    Each image's identity is computed once, here, and handed to the staged
    submitter as ``config.staged_manifest_entries``, which builds the
    manifest from it rather than hashing the input again (review I4).
    """
    from phenotypic._cli._cli_stage4_worker import (
        split_stage4_pending,
        stage4_entries,
    )

    entries = stage4_entries(
        config,
        [(dataset, image) for dataset in datasets for image in dataset.images],
        n_jobs=config.n_jobs,
    )
    core, pending = split_stage4_pending(datasets, output_dir, entries)
    config.staged_manifest_entries = entries
    if pending:
        click.echo(f"  - {len(pending)} image(s) need Stage 4 only")
    if pending and not core:
        config.staged_resume_phase = "stage4"


def _finished_run_exit(failed: int) -> RunExitCode:
    """The exit code of a run that finished in this process (spec #281 C10).

    Args:
        failed: From :func:`_run_failure_count`.

    Returns:
        ``COMPLETE`` when none failed, else ``COMPLETE_WITH_FAILURES``.
    """
    if failed == 0:
        return RunExitCode.COMPLETE
    return RunExitCode.COMPLETE_WITH_FAILURES


def _stage3_less_images(
    output_dir: Path, inventory: Mapping[str, Sequence[Any]]
) -> set[tuple[str, str]]:
    """The ``(dataset, image stem)`` pairs of a staged run with no Stage-3 marker.

    Args:
        output_dir: Run output root.
        inventory: The run's full ``dataset -> images`` inventory.
    """
    from phenotypic._cli._cli_staged_resume import stage3_completion_exists

    return {
        (dataset, source_image_stem(Path(image)))
        for dataset, images in inventory.items()
        for image in images
        if not stage3_completion_exists(
            output_dir, dataset, source_image_stem(Path(image))
        )
    }


def _unpublished_images(
    output_dir: Path,
    inventory: Mapping[str, Sequence[Any]],
    snapshot: Any = None,
) -> set[tuple[str, str]]:
    """The ``(dataset, image stem)`` pairs of a run with no valid per-image record.

    The local completion predicate of a run that embeds on the GPU (#282 plan
    review C2), in place of :func:`_stage3_less_images`: there Stage 3 writes
    ``stages.stage3`` and **no** record, and Stage 4 publishes the record, so
    a Stage-3 marker says nothing about completion. An image counts as
    published only with a ``verified`` verdict from ``resolve_run_state``,
    the one producer of that verdict (``valid_image_success`` asks the same
    ``record_rejection``).

    Args:
        output_dir: Run output root.
        inventory: The run's full ``dataset -> images`` inventory.
        snapshot: ``resolve_run_state(output_dir, depth="deep")`` when the
            caller holds it, so one deep pass serves this and
            :func:`_all_current_terminal_failures` (#282 review M5).
    """
    from phenotypic.sdk_ import resolve_run_state

    if snapshot is None:
        snapshot = resolve_run_state(output_dir, depth="deep")
    verified = {
        (image.dataset, image.image_stem)
        for image in snapshot.images.values()
        if image.verdict == "verified"
    }
    return {
        (dataset, source_image_stem(Path(image)))
        for dataset, images in inventory.items()
        for image in images
    } - verified


def _all_current_terminal_failures(
    output_dir: Path, images: set[tuple[str, str]], snapshot: Any = None
) -> bool:
    """Whether every image in *images* has a current terminal failure record.

    Asked of the run state, the one producer of an image's verdict: a
    ``failed`` verdict is a terminal record keyed by the image's current work
    id, so a record left from an earlier configuration does not count.

    Args:
        output_dir: Run output root.
        images: ``(dataset, image stem)`` pairs, from
            :func:`_stage3_less_images` or, under deferral,
            :func:`_unpublished_images`.
        snapshot: A deep ``resolve_run_state`` the caller already holds.
    """
    from phenotypic.sdk_ import resolve_run_state

    if snapshot is None:
        snapshot = resolve_run_state(output_dir, depth="deep")
    failed = {
        (image.dataset, image.image_stem)
        for image in snapshot.images.values()
        if image.verdict == "failed"
    }
    return images <= failed


def error_exit(
    message: str, details: Optional[str] = None, code: int = 1
) -> None:
    """Exit with consistent error formatting.

    Args:
        message: Main error message
        details: Optional additional details
        code: Exit code (default: 1)
    """
    click.echo(f"Error: {message}", err=True)
    if details:
        click.echo(f"\n{details}", err=True)
    sys.exit(code)


def _parse_slurm_args(slurm_args: Sequence[str]) -> dict:
    """Parse space-separated KEY=VALUE pairs into dictionary.

    Thin wrapper around :func:`phenotypic._cli._cli_utils.parse_slurm_args`
    kept for backward compatibility within this module.
    """
    return parse_slurm_args(slurm_args)


def _run_initiation(resume_state: Any | None) -> "RunInitiation":
    """The run's initial CLI call (figures spec §1a).

    A resume reuses the call its processing state recorded -- date, UTC
    timestamp and pid unchanged -- so a run resumed on a later day still
    writes one folder and names one call. Anything else -- a fresh run,
    ``--restart``, ``--overwrite``, a state written before the call was
    recorded or with a malformed date, or measure mode, which keeps no
    state -- is a new call.

    Args:
        resume_state: The state being resumed, or ``None``.

    Returns:
        The call's :class:`~phenotypic.sdk_._image_figures.RunInitiation`.
    """
    from phenotypic._cli._cli_state_management import run_initiation_from_config
    from phenotypic.sdk_._image_figures import mint_run_initiation

    recorded = (
        run_initiation_from_config(resume_state.config)
        if resume_state is not None
        else None
    )
    return recorded if recorded is not None else mint_run_initiation()


def _output_was_migrated(output_dir: Path) -> bool:
    """Return whether ``--mode migrate`` has converted this output.

    **Keyed on the migration manifest**, which migrate writes at
    ``.phenotypic/migration_manifest.json`` (``_cli_migrate.py:1708``) and
    which nothing in ``src/`` ever unlinks. It is a *declared fact* rather
    than an inference from a symptom, and two more obvious signals are both
    wrong:

    * ``PROVENANCE_MIGRATED`` on the per-image records says ``forward`` on
      exactly these trees -- ``migrate_image_task`` publishes through
      ``publish_image_success``, which has no ``provenance`` parameter and
      takes ``publish_image_record``'s ``PROVENANCE_FORWARD`` default. Anyone
      reaching for provenance here will find it, and find it wrong.
    * ``work_ids`` being keyed by bare stem is the *symptom* of the admitted-set
      pollution this refusal exists to explain, so keying on it would be
      circular and would break the moment that defect is repaired.

    Self-limiting in the right direction: ``clear_machine_state`` deletes the
    manifest along with the rest of ``.phenotypic/``, so the restart this
    refusal recommends ends the tree's migrated status rather than leaving a
    permanent special case.

    Args:
        output_dir: Run output root.

    Returns:
        Whether a migration manifest is present. Never raises.
    """
    from phenotypic.sdk_ import phenotypic_cache_dir

    try:
        return (
            phenotypic_cache_dir(output_dir) / "migration_manifest.json"
        ).is_file()
    except OSError:  # pragma: no cover - defensive
        return False


def _validate_resume_input_images(
    state, current_datasets, *, measure_only: bool = False
) -> tuple[bool, Optional[str]]:
    """
    Validate that accepted inputs remain present during continuation.

    Checks:
    1. All datasets from previous run are present
    2. Every previously accepted image filename remains present

    New images and datasets are allowed and are committed to the state before
    work selection.

    Args:
        state: Saved processing state
        current_datasets: Currently scanned datasets
        measure_only: Whether the scan contains remeasurement HDFs; compare
            source-image and HDF filename stems in that case.

    Returns:
        Tuple of (is_valid, error_message)
        If valid, error_message is None
    """
    # Build mapping of current datasets
    current_datasets_map = {ds.name: ds for ds in current_datasets}

    # Check all previous datasets still exist
    for ds_name in state.datasets.keys():
        if ds_name not in current_datasets_map:
            return (
                False,
                f"Dataset '{ds_name}' from previous run not found in input directory",
            )

    # For each dataset, compare actual image names
    for ds_name, ds_state in state.datasets.items():
        # Get previous image names from state
        # Prefer initial_images (set at run start) for accurate validation,
        # fallback to completed|failed for backward compatibility with older state files
        if ds_state.initial_images:
            prev_images = ds_state.initial_images
        else:
            prev_images = ds_state.completed | ds_state.failed

        # Measure-only rescans HDFs, so compare stems (``image.tiff`` →
        # ``image.h5``) while ordinary continuations retain exact-name checks.
        if measure_only:
            prev_images = {Path(image_name).stem for image_name in prev_images}

        # Get current image names from scan
        current_dataset = current_datasets_map[ds_name]
        curr_images = {
            image.stem if measure_only else image.name
            for image in current_dataset.images
        }

        # Accepted images are append-only. Additions are valid; removals are not.
        if prev_images and not prev_images.issubset(curr_images):
            missing = prev_images - curr_images

            error_parts = [f"Image set mismatch in dataset '{ds_name}':"]
            if missing:
                error_parts.append(
                    f"  - Missing {len(missing)} images (e.g., {list(missing)[:3]})"
                )

            return False, "\n".join(error_parts)

    return True, None


def _format_slurm_time(minutes: int) -> str:
    """Convert positive integer minutes to canonical SLURM duration.

    Args:
        minutes: Time in minutes

    Returns:
        Formatted time string in ``HH:MM:SS`` format.

    Examples:
        >>> _format_slurm_time(90)
        '01:30:00'
        >>> _format_slurm_time(120)
        '02:00:00'
        >>> _format_slurm_time(1440)
        '24:00:00'
    """
    parsed = parse_slurm_time(minutes)
    assert parsed is not None
    return parsed


def is_safe_gui_log_entry(entry: Path) -> bool:
    """Return whether ``entry`` is the exact reserved GUI-log directory.

    The directory and all direct children must be real, non-symlink
    filesystem entries. Only canonical GUI log filenames are accepted.

    Args:
        entry: Direct child of a prospective output directory.

    Returns:
        ``True`` only for a safe ``.gui_log`` directory containing no
        unrecognized or nested entries.
    """
    if entry.name != RUN_LOG_DIRNAME or entry.is_symlink():
        return False
    try:
        if not entry.is_dir():
            return False
        return all(
            child.name in GUI_LOG_FILENAMES
            and not child.is_symlink()
            and child.is_file()
            for child in entry.iterdir()
        )
    except OSError:
        return False


def is_safe_gui_launch_state_entry(entry: Path) -> bool:
    """Return whether ``entry`` contains only pre-launch GUI state.

    The GUI must persist its launch generation before starting the CLI. That
    owner record, its interprocess lock, and generation-scoped submitter logs
    are the only machine-state entries permitted by the fresh-output guard.
    Existing processing state, scheduler metadata, completion markers,
    symlinks, and unrecognized files remain non-fresh.
    """
    if entry.name != DIR_PHENOTYPIC or entry.is_symlink():
        return False
    try:
        if not entry.is_dir():
            return False
        children = {child.name: child for child in entry.iterdir()}
        if not children.keys() <= {"progress", "logs"}:
            return False
        progress = children.get("progress")
        if progress is None or progress.is_symlink() or not progress.is_dir():
            return False
        owner = progress / GUI_LAUNCH_OWNER_JSON
        lock = owner.with_suffix(".lock")
        allowed = {owner.name, lock.name}
        progress_children = list(progress.iterdir())
        if (
            not owner.is_file()
            or owner.is_symlink()
            or any(
                child.name not in allowed
                or child.is_symlink()
                or not child.is_file()
                for child in progress_children
            )
        ):
            return False
        payload = json.loads(owner.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("version") != 1:
            return False
        generation = UUID(str(payload.get("generation")))
        output_dir = Path(str(payload.get("output_dir", ""))).resolve(
            strict=False
        )
        if output_dir != entry.parent.resolve(strict=False):
            return False
        logs = children.get("logs")
        if logs is not None and not _is_safe_gui_submitter_log_tree(
            logs,
            generation=generation,
        ):
            return False
        return (
            payload.get("mode") in {"local", "slurm", "validate"}
            and payload.get("status")
            in {"queued", "submitting", "running", "reconciling"}
            and isinstance(payload.get("command_digest"), str)
            and bool(payload["command_digest"])
        )
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError):
        return False


def _is_safe_gui_submitter_log_tree(
    logs: Path,
    *,
    generation: UUID,
) -> bool:
    """Validate the exact pre-launch submitter-log tree for ``generation``."""
    if logs.is_symlink() or not logs.is_dir():
        return False
    children = list(logs.iterdir())
    if len(children) != 1:
        return False
    gui_logs = children[0]
    if (
        gui_logs.name != "gui"
        or gui_logs.is_symlink()
        or not gui_logs.is_dir()
    ):
        return False
    allowed = {
        f"submitter.{generation.hex}.stdout.log",
        f"submitter.{generation.hex}.stderr.log",
    }
    return all(
        child.name in allowed and not child.is_symlink() and child.is_file()
        for child in gui_logs.iterdir()
    )


def _is_clearable_machine_state(entry: Path) -> bool:
    """Return whether ``entry`` is state a ``--restart`` deletes outright.

    Mirrors what :func:`phenotypic.sdk_.clear_machine_state` removes, so the
    freshness guard and the clearing it authorizes cannot hold two different
    definitions of "machine state": the ``.phenotypic`` cache, plus the
    pre-migration root-level layout (``progress/``, ``processing_state.json``,
    ``processing_events.log``) kept working for a legacy run restarted in place.

    The ``.phenotypic`` arm additionally refuses a cache holding an OME-Zarr
    store. ``scan_directory_structure`` does not skip dot-directories, so
    ``--input tree`` where ``tree/.phenotypic/`` holds images yields a dataset
    literally named ``.phenotypic`` and ``--mode process`` mirrors its exports
    to ``<output>/.phenotypic/<stem>.ome.zarr``. Calling that machine-state
    would hand published science to ``shutil.rmtree`` -- the one direction of
    this predicate that loses data, so it fails closed.

    Args:
        entry: Direct child of a prospective output directory.

    Returns:
        ``True`` only for real, non-symlink machine-state entries.
    """
    if entry.is_symlink():
        return False
    try:
        if entry.name == DIR_PHENOTYPIC:
            return entry.is_dir() and not any(
                child.name.endswith(STORE_SUFFIX) for child in entry.iterdir()
            )
        if entry.name == DIR_PROGRESS:
            return entry.is_dir()
        if entry.name in {PROCESSING_STATE_JSON, PROCESSING_EVENTS_LOG}:
            return entry.is_file()
    except OSError:
        return False
    return False


def _is_ignorable_output_entry(
    entry: Path, *, allow_machine_state: bool
) -> bool:
    """Return whether a top-level output entry is not an earlier run's science.

    Single definition shared by the two freshness checks that would otherwise
    drift apart -- the ``--restart --image-manifest`` guard and the
    already-contains-files check for a genuinely fresh run. They differ only in
    how they treat machine-state, which is exactly what the keyword selects.

    Args:
        entry: Direct child of a prospective output directory.
        allow_machine_state: ``True`` for a restart, which clears machine-state
            itself and so may ignore it; ``False`` for a fresh run, where a
            previous run's state means the directory is not fresh.

    Returns:
        ``True`` when the entry may be ignored by the calling check.
    """
    if is_safe_gui_log_entry(entry) or is_safe_gui_launch_state_entry(entry):
        return True
    return allow_machine_state and _is_clearable_machine_state(entry)


def _format_slurm_key(key: str) -> str:
    """
    Convert SLURM parameter key to user-friendly display name.

    Args:
        key: SLURM parameter key (e.g., 'slurm_partition', 'mem_gb')

    Returns:
        Human-readable display name (e.g., 'Partition', 'Memory')
    """
    # Map of known keys to friendly display names
    key_mapping = {
        "slurm_partition": "Partition",
        "slurm_account": "Account",
        "slurm_qos": "QoS",
        "mem_gb": "Memory",
        "slurm_mem": "Memory",
        "slurm_mem_per_cpu": "Memory/CPU",
        "time": "Time Limit",
        "slurm_time": "Time Limit",
        "slurm_cpus_per_task": "CPUs/Task",
        "slurm_nodes": "Nodes",
        "slurm_gpus_per_node": "GPUs/Node",
        "slurm_constraint": "Constraint",
        "slurm_mail_type": "Mail Type",
        "slurm_mail_user": "Mail User",
    }

    if key in key_mapping:
        return key_mapping[key]

    # For unknown keys, convert to title case and remove slurm_ prefix
    display = key.replace("slurm_", "").replace("_", " ").title()
    return display


def _format_slurm_value(key: str, value) -> str:
    """
    Format SLURM parameter value for display.

    Args:
        key: SLURM parameter key
        value: Parameter value

    Returns:
        Formatted string for display
    """
    # Handle time parameters
    if key in ("time", "slurm_time") and isinstance(value, int):
        return _format_slurm_time(value)

    # Handle memory in GB
    if key == "mem_gb":
        return f"{value} GB"

    # Default: convert to string
    return str(value)


def _display_execution_config(
    config: ExecutionConfig, datasets: list, pipeline: Optional[Any] = None
) -> None:
    """Display execution configuration in structured rich Table format.

    Args:
        config: ExecutionConfig containing pipeline and execution settings
        datasets: List of Dataset objects being processed
        pipeline: The pipeline validation loaded, or ``None`` (under
            ``--skip-validation``), when it is read here only if the grid row
            needs it. The grid row is ``describe_grid_shape``'s, the same
            text the ``--dry-run`` preview prints, so the two never disagree.
    """
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel

    console = Console()

    # Determine backend
    backend = "SLURM Cluster" if config.is_slurm_mode() else "Local (joblib)"

    # Create table
    table = Table(
        title="Execution Configuration",
        show_header=False,
        box=None,
        padding=(0, 2),
    )
    table.add_column("Setting", style="cyan", no_wrap=True)
    table.add_column("Value", style="white")

    # Add configuration rows
    table.add_row("Backend", f"[bold]{backend}[/bold]")
    table.add_row("Pipeline", str(config.pipeline_json))
    table.add_row("Input Path", str(config.input_path))
    table.add_row("Output Dir", str(config.output_dir))
    table.add_row("", "")  # Spacer

    # Image settings
    table.add_row("Image Type", config.image_type)
    if config.image_type == "GridImage":
        from phenotypic._cli._cli_interactive import (
            describe_grid_shape,
            load_preview_pipeline,
        )

        if pipeline is None and not config.measure_only:
            pipeline, _ = load_preview_pipeline(config)
        grid_str, _ = describe_grid_shape(config, pipeline)
        table.add_row("Grid Shape", grid_str)
    if config.bit_depth:
        table.add_row("Bit Depth", str(config.bit_depth))
    if config.detect_mode != "gray":
        table.add_row("Detect Mode", config.detect_mode)
    table.add_row("", "")  # Spacer

    # Execution settings
    if config.is_slurm_mode():
        # Show all SLURM parameters for debugging
        table.add_row("[bold]SLURM Settings[/bold]", "")
        for key in sorted(config.slurm_args.keys()):
            value = config.slurm_args[key]
            display_name = _format_slurm_key(key)
            display_value = _format_slurm_value(key, value)
            table.add_row(f"  {display_name}", display_value)
    else:
        # Show joblib settings
        n_jobs_str = "All cores" if config.n_jobs == -1 else str(config.n_jobs)
        table.add_row("Parallel Jobs", n_jobs_str)
    table.add_row("", "")  # Spacer

    # Dataset info
    total_images = sum(len(d.images) for d in datasets)
    table.add_row("Datasets", str(len(datasets)))
    table.add_row("Total Images", str(total_images))

    # Processing flags
    if config.sample or config.resume or config.retry_failures:
        table.add_row("", "")  # Spacer
        if config.sample:
            table.add_row("Sample Mode", f"{config.sample} images per dataset")
        if config.resume:
            continuation_str = "Yes"
            if config.retry_failures:
                continuation_str += " (retrying failures)"
            table.add_row("Continuing Existing Run", continuation_str)

    # Display the table in a panel
    console.print()
    console.print(Panel(table, border_style="blue", expand=False))
    console.print()


def _format_explicit_cli_usage_hint() -> str:
    """Return the canonical explicit-path CLI usage hint."""
    return (
        "Use explicit path options instead:\n"
        "  python -m phenotypic --mode full --pipeline pipeline.json "
        "--input ./images --output ./results\n"
        "Short form:\n"
        "  python -m phenotypic -m full -p pipeline.json -i ./images -o ./results"
    )


def _reject_unexpected_positional_args(extra_args: Sequence[str]) -> None:
    """Reject legacy positional CLI arguments with a migration hint.

    Args:
        extra_args: Unparsed tokens captured by Click after option parsing.

    Raises:
        click.UsageError: If any extra positional tokens were supplied.
    """
    if not extra_args:
        return
    preview = " ".join(extra_args)
    raise click.UsageError(
        "Unexpected positional argument(s): "
        f"{preview}\n"
        "Positional pipeline and input path arguments are no longer supported.\n"
        f"{_format_explicit_cli_usage_hint()}"
    )


def _print_process_only_dry_run_plan(
    config: ExecutionConfig, datasets: List[Dataset], output_dir: Path
) -> None:
    """Print the resolved plan for a process-mode dry run (no processing).

    Shows the mode + layer, per-dataset image counts, a sample of mirrored
    output paths, the execution backend, and the ``.phenotypic`` machine-state
    location. See spec §5.7.
    """
    from phenotypic._cli._cli_process_only import process_only_output_path
    from phenotypic.sdk_ import phenotypic_cache_dir

    layer = config.process_only_layer
    backend = "slurm" if config.is_slurm_mode() else "local"

    click.echo("\n" + "=" * 80)
    click.echo("DRY-RUN MODE: process (No Jobs Will Be Executed)")
    click.echo("=" * 80)
    click.echo(f"\n  Mode:        process ({layer})")
    click.echo(f"  Pipeline:    {config.pipeline_json}")
    click.echo(f"  Input root:  {config.input_path}")
    click.echo(f"  Output dir:  {output_dir}")
    click.echo(f"  Execution:   {backend}")
    click.echo(f"  Cache dir:   {phenotypic_cache_dir(output_dir)}")

    total_images = 0
    click.echo("\nDatasets:")
    sample_paths: List[Path] = []
    for dataset in datasets:
        count = len(dataset.images)
        total_images += count
        click.echo(f"  {dataset.name}: {count} image(s)")
        for img in dataset.images[:2]:
            sample_paths.append(
                process_only_output_path(
                    output_dir,
                    img,
                    config.input_path,
                    layer,  # type: ignore[arg-type]
                    fmt=config.process_format,
                    in_place=config.in_place,
                )
            )

    click.echo("\nSample mirrored output paths:")
    for p in sample_paths[:5]:
        click.echo(f"  {p}")

    click.echo("\nProcessing Summary:")
    click.echo(f"  Total images to process: {total_images}")
    click.echo(f"  Total datasets: {len(datasets)}")
    click.echo(f"  Layer exported per image: {layer}")
    click.echo(
        "  No deliverables/, results/, QC, overlays, or dashboard "
        "(apply-only export).\n"
    )


@click.command(
    context_settings={
        "allow_extra_args": True,
        "help_option_names": ["-h", "--help"],
    }
)
@click.option(
    "-p",
    "--pipeline",
    "pipeline_json",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help=(
        "Pipeline config file created with pipeline.to_json(); legacy .json "
        "files are accepted."
    ),
)
@click.option(
    "-i",
    "--input",
    "input_path",
    type=click.Path(
        exists=True, dir_okay=True, file_okay=True, path_type=Path
    ),
    default=None,
    help="Input image file or directory to process.",
)
@click.option(
    "--image-manifest",
    "image_manifest",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help=(
        "Exact subset of --input to process: one absolute or --input-relative "
        "image path per line; blank lines and # comments are ignored."
    ),
)
@click.option(
    "-o",
    "--output",
    "output_dir",
    type=click.Path(path_type=Path),
    required=True,
    help="Output directory.",
)
@click.option(
    "-m",
    "--mode",
    type=click.Choice(["full", "measure", "recompile", "process", "migrate"]),
    default="full",
    show_default=True,
    help=(
        "Execution mode: full applies the pipeline and measures images; "
        "measure reruns measurement from an existing output root; recompile "
        "refreshes aggregate outputs from an existing output root, writing "
        "no image store; process "
        "exports a single layer selected with --layer; migrate explicitly "
        "upgrades a full legacy run, direct OME-Zarr store, or process-output "
        "tree. A full legacy run uses two passes: metadata headers in every "
        "non-image target, then each per-image .h5 store conversion and "
        "completion recertification. Direct stores and process-output trees "
        "upgrade only schema-v1 root provenance. Runs locally by default or as "
        "a generation-scoped SLURM attempt with --slurm; re-run it to resume."
    ),
)
@click.option(
    "--delete-sources",
    is_flag=True,
    help=(
        "With --mode migrate: delete each legacy HDF (.h5) and external "
        "measurement Parquet source after value-level re-read verifies the "
        "published store. The only irreversible step; sources are retained "
        "without it."
    ),
)
@click.option(
    "--revert",
    is_flag=True,
    help=(
        "With --mode migrate: undo a previous migration by renaming the "
        "retained legacy marker trees back over the current ones. Refuses if "
        "an image gained a record the retained trees do not cover. Converts "
        "nothing, so it accepts no conversion options."
    ),
)
@click.option(
    "--durable-writes/--no-durable-writes",
    "durable_writes",
    default=None,
    help=(
        "fsync each image store before promoting it. Unset auto-detects: on "
        "under SLURM, off locally. The resolved mode is logged at run start. "
        "Not accepted with --mode recompile or migrate."
    ),
)
@click.option(
    "--drop-originals",
    is_flag=True,
    help=("Do not retain decoded source pixels in full-forward image stores."),
)
@click.option(
    "--image-type",
    type=click.Choice(["Image", "GridImage"], case_sensitive=False),
    default="GridImage",
    show_default=True,
    help="Type of image object to instantiate",
)
@click.option(
    "--nrows",
    type=click.IntRange(min=1),
    default=None,
    help="Number of rows for GridImage; when omitted, the pipeline preset is "
    "used, falling back to 8. --mode full refuses a value unlike a pipeline "
    "that presets both nrows and ncols, since measure() lays out the preset "
    "grid.",
)
@click.option(
    "--ncols",
    type=click.IntRange(min=1),
    default=None,
    help="Number of columns for GridImage; when omitted, the pipeline preset "
    "is used, falling back to 12. --mode full refuses a value unlike a "
    "pipeline that presets both nrows and ncols, since measure() lays out the "
    "preset grid.",
)
@click.option(
    "--bit-depth",
    type=click.Choice(["8", "16"]),
    default=None,
    # Only 8 and 16 mean anything downstream (``_image_data_manager.py``);
    # any other integer used to be accepted and fail per image (spec F15).
    callback=lambda _ctx, _param, value: None if value is None else int(value),
    help=(
        "Bit depth of input images (8 or 16). Pass it for integer inputs "
        "that are not uint8/uint16 (e.g. int32 TIFFs): otherwise each image "
        "takes the narrowest width its own values fit, so a dark frame and a "
        "bright one can land on different scales."
    ),
)
@click.option(
    "--detect-mode",
    type=click.Choice(sorted(get_args(DetectMode))),
    default="gray",
    show_default=True,
    help="Source channel for the detection matrix",
)
@click.option(
    "--njobs",
    "n_jobs",
    type=int,
    default=-1,
    show_default=True,
    help="Number of parallel jobs for local execution (-1 = all cores)",
)
@click.option(
    "--slurm",
    "slurm_args",
    multiple=True,
    help="SLURM parameters as KEY=VALUE pairs. Pass multiple parameters with "
    "repeated --slurm flags (e.g., --slurm slurm_partition=compute "
    "--slurm mem_gb=16 --slurm time=60). Use slurm_ prefix for "
    "standard SBATCH directives, or use convenience params like mem_gb and time.",
)
@click.option(
    "--gpu-workers-per-gpu",
    "gpu_workers_per_gpu",
    type=int,
    default=1,
    show_default=True,
    help="Reserved Stage-2 replica count. Values are recorded but the current "
    "worker launches one resident model per GPU shard.",
)
@click.option(
    "--gpu-shards",
    "gpu_shards",
    type=int,
    default=1,
    show_default=True,
    help="Parallel tasks of the GPU stages (Stage 2 and Stage 4), one whole GPU "
    "each; SLURM-only, ignored locally. Set to your concurrent-GPU count.",
)
@click.option(
    "--gpu-slurm",
    "gpu_slurm_args",
    multiple=True,
    help="SBATCH resources of the GPU stages (Stage 2 and Stage 4), e.g. --gpu-slurm "
    "slurm_partition=gpu --gpu-slurm slurm_account=<acct>. Inherits/deltas over "
    "--slurm (the CPU profile for Stages 1 & 3); auto-adds slurm_gpus_per_node=1.",
)
@click.option(
    "--embed-stage",
    "embed_stage",
    type=click.Choice(["auto", "gpu", "inline"]),
    default="auto",
    show_default=True,
    help="Where MeasureDinoEmbedding runs: gpu, in a GPU Stage 4 after each "
    "store is final; inline, beside the other measurers. auto is gpu on SLURM "
    "when the run already has a GPU profile (a GpuDetector, or --gpu-slurm), "
    "else inline. Under auto a continuation keeps the stage its run started "
    "with; an explicit value that differs is refused.",
)
@click.option(
    "--force-local",
    is_flag=True,
    help="Ignore any --slurm options and run locally (the CLI already runs "
    "locally unless --slurm is given)",
)
@click.option(
    "--ext",
    default="tiff",
    show_default=True,
    help="(deprecated for store output; still used for overlay PNG) "
    "File extension for legacy per-layer outputs. Forward runs now "
    "write a single OME-Zarr store per image; only overlay PNG rendering "
    "still consults this value.",
)
@click.option(
    "--overlay-alpha",
    type=float,
    default=0.3,
    show_default=True,
    help="Alpha transparency for label overlay (0.0-1.0)",
)
@click.option(
    "--no-dataset-column",
    "no_dataset_column",
    is_flag=True,
    help=f"Exclude {_DATASET_COL!r} column from master_measurements.parquet (included by default)",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help=(
        "Validate and run the run preflight, preview the processing plan, "
        "then exit without changing anything under --output or submitting "
        "any job"
    ),
)
@click.option(
    "--sample",
    type=int,
    default=None,
    help="Process N random images per dataset for testing",
)
@click.option(
    "--random-seed",
    type=int,
    default=None,
    help="Random seed for --sample reproducibility",
)
@click.option(
    "--retry-failures",
    is_flag=True,
    help="Retry exact computations in the terminal-failure journal for this "
    "invocation without clearing their history.",
)
@click.option(
    "--restart",
    is_flag=True,
    help="Restart processing from beginning, clearing previous state (requires --output)",
)
@click.option(
    "--overwrite",
    is_flag=True,
    help="Delete existing output directory contents before processing",
)
@click.option(
    "--metadata",
    "metadata_csv",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    callback=_metadata_suffix_callback,
    help=(
        "CSV or TSV table (.csv or .tsv; the delimiter follows the suffix, "
        "and any other suffix is refused) to "
        "left-join onto the measurements mirror on shared columns. Rows that "
        "match no measured object are kept with null measurements and "
        "QC_MetadataOnly=true, so undetected strains stay visible. The run "
        "keeps a byte-for-byte copy as deliverables/metadata.csv or .tsv."
    ),
)
@click.option(
    "--study",
    "study",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    metavar="PATH",
    help="Optional study.yaml of REMBI Study-level fields (Title, License, "
    "Author, ...) folded into deliverables/rembi.yaml. CLI study file "
    "overrides constant Metadata_* columns.",
)
@click.option(
    "--checkpoint-interval",
    type=int,
    default=None,
    help="Insert checkpoint tasks every N images in SLURM arrays (default: auto-estimate)",
)
@click.option(
    "--skip-validation",
    is_flag=True,
    help=(
        "Skip validation: the execution-config check, the pipeline load check "
        "and the run preflight. Refusals that protect --output (a GPU detector "
        "the staged engine cannot run, a --restart/--overwrite that would "
        "delete the run's inputs) still apply."
    ),
)
@click.option(
    "--no-qc",
    "no_qc",
    is_flag=True,
    help="Skip the QC compute step in finalize. QC otherwise runs "
    "whenever the pipeline has a non-empty 'qc' section (writing the "
    "qc/ artifact and resetting GUI review progress).",
)
@click.option(
    "--layer",
    "layer",
    type=click.Choice(["rgb", "gray", "detect_mat", "objmap"]),
    default=None,
    help=(
        "Layer exported by --mode process. See --process-format for the "
        "output format and its per-layer default."
    ),
)
@click.option(
    "--process-format",
    "process_format",
    type=click.Choice(["tiff", "zarr"]),
    default=None,
    help=(
        "Output format for --mode process. Default: zarr for rgb/gray (a "
        "single-series OME-Zarr store carrying the pipeline that produced "
        "it), tiff for detect_mat (float TIFF) and objmap (a 16-bit "
        "raw-label PNG). --layer objmap and --layer detect_mat have no "
        "OME-Zarr form and refuse an explicit zarr."
    ),
)
@click.pass_context
def phenotypic_cli(
    ctx: click.Context,
    pipeline_json: Optional[Path],
    input_path: Optional[Path],
    image_manifest: Optional[Path],
    output_dir: Path,
    mode: str,
    durable_writes: Optional[bool],
    drop_originals: bool,
    image_type: str,
    nrows: Optional[int],
    ncols: Optional[int],
    bit_depth: Optional[int],
    detect_mode: str,
    n_jobs: int,
    slurm_args: Sequence[str],
    gpu_workers_per_gpu: int,
    gpu_shards: int,
    gpu_slurm_args: Sequence[str],
    embed_stage: str,
    force_local: bool,
    ext: str,
    overlay_alpha: float,
    no_dataset_column: bool,
    dry_run: bool,
    sample: Optional[int],
    random_seed: Optional[int],
    retry_failures: bool,
    restart: bool,
    overwrite: bool,
    metadata_csv: Optional[Path],
    study: Optional[Path],
    checkpoint_interval: Optional[int],
    skip_validation: bool,
    no_qc: bool,
    layer: Optional[str],
    process_format: Optional[str],
    delete_sources: bool,
    revert: bool,
):
    """
    Execute a PhenoTypic image-processing pipeline on a file or directory.

    The --mode flag selects what the run produces:

    \b
      full       Apply the pipeline and measure every image, then write the
                 deliverables (measurements, analysis, dashboard, overlays,
                 QC). Requires --pipeline and --input. This is the default.
      measure    Re-run measurement only against an existing output root.
                 Requires --pipeline; no --input (inputs are discovered
                 from --output).
      migrate    Explicitly upgrade a full legacy run, direct OME-Zarr store,
                 or process-output tree. A full run uses two passes: metadata
                 headers in every non-image target, then each per-image .h5
                 store conversion and completion recertification. Direct
                 stores and process-output trees upgrade only schema-v1 root
                 provenance. It runs locally by default or through a
                 generation-scoped SLURM attempt with --slurm; re-running it
                 creates a fresh attempt for interrupted work. With --slurm
                 it returns at submission: read the attempt's verdict from
                 the terminal status file it prints.

      recompile  Refresh aggregate outputs from an existing output root; no
                 --input or --pipeline (both are reloaded from --output).
      process    Apply-only export: write ONE image layer per input (chosen
                 with --layer), mirroring the input tree under --output.
                 Skips measurement, deliverables, QC, and the dashboard.

    Process-mode export defaults to a single-series OME-Zarr store for rgb
    and gray, and to the layer accessor's imsave for the rest: detect_mat a
    float TIFF preserving full precision, objmap a 16-bit raw-label PNG
    (PhenoTypic metadata embedded). --process-format selects between the two
    and states its per-layer default; objmap and detect_mat have no OME-Zarr
    form. Machine-state (progress manifest, event log, pipeline
    copy) lives under <output>/.phenotypic/. All modes support local + SLURM
    execution and content-defined continuation. Example:

    \b
        uv run python -m phenotypic --mode process --pipeline pipe.json \\
            --input ./plates --output ./out --layer detect_mat --force-local

    Changed in 0.21.0: --wait was removed. A --slurm run always returns at
    submission; its finalizer publishes the outputs when the jobs finish. The
    processing report is no longer written automatically; run
    python -m phenotypic.sdk_.generate_report OUTPUT to write it.
    """
    # First statement of the body, ahead of mode and option validation: a broken
    # install must fail before any parse-dependent work, and outside the ``try``
    # below so the ImportError propagates instead of being reshaped into a CLI
    # error. Every mode pays the import, usage errors included -- deliberate,
    # because a run that reaches an image has already paid it (spec A/P13).
    load_runtime_dependencies()
    # Before the first status line: a cp1252 stream cannot carry its glyphs.
    _use_utf8_output_streams()
    # Custom operations register on import; doing it here, before any
    # pipeline is read, makes a broken PHENOTYPIC_PRELOAD_MODULES entry fail
    # at startup as one error line naming the variable. Class resolution
    # also preloads, which is what reaches worker processes (spec §10.2).
    from phenotypic.sdk_._preload import (
        PRELOAD_MODULES_ENV,
        preload_custom_operation_modules_once,
    )
    from phenotypic._cli._cli_staged_orchestration import (
        StagedPipelineChangedError,
        read_staged_pipeline_bytes,
    )

    try:
        preload_custom_operation_modules_once()
    except ImportError as exc:
        raise click.ClickException(
            f"{PRELOAD_MODULES_ENV} lists a module that cannot be imported: "
            f"{exc}. Fix the module name or unset the variable."
        ) from exc
    _load_cli_runtime()
    try:
        _reject_unexpected_positional_args(ctx.args)

        include_dataset_column = not no_dataset_column
        cli_mode = cast(
            CliMode, mode
        )  # Click's Choice has already validated this.
        if drop_originals and cli_mode != "full":
            raise click.UsageError(
                f"--drop-originals is not accepted with --mode {cli_mode}"
            )
        measure_only = cli_mode == "measure"
        recompile_only = cli_mode == "recompile"
        migrate_only = cli_mode == "migrate"
        process_only_layer: Optional[ProcessOnlyLayer] = None
        resolved_process_format: ProcessFormat = "tiff"
        if cli_mode == "process":
            if layer is None:
                raise click.UsageError("--mode process requires --layer.")
            process_only_layer = cast(ProcessOnlyLayer, layer)
            resolved_process_format = resolve_process_format(
                process_only_layer,
                cast("ProcessFormat | None", process_format),
            )
        else:
            if layer is not None:
                raise click.UsageError(
                    "--layer can only be used with --mode process."
                )
            if process_format is not None:
                raise click.UsageError(
                    "--process-format can only be used with --mode process."
                )

        if measure_only or recompile_only or migrate_only:
            if input_path is not None:
                raise click.UsageError(
                    f"--mode {cli_mode} does not accept --input; it discovers "
                    "inputs from the existing output directory."
                )
            # `migrate` is deliberately EXEMPT from the --dry-run rejection
            # (ledger FLOW-34): --dry-run is a required part of the mode --
            # spec 5.1's interface line, `migrate_run_hdf_to_zarr(dry_run=)`,
            # and a phase exit criterion all depend on it. Folding migrate
            # into this condition rejects it.
            if dry_run and not migrate_only:
                raise click.UsageError(
                    f"--dry-run cannot be combined with --mode {cli_mode}."
                )
        if delete_sources and not migrate_only:
            raise click.UsageError(
                "--delete-sources is only accepted with --mode migrate."
            )
        if revert and not migrate_only:
            raise click.UsageError(
                "--revert is only accepted with --mode migrate."
            )

        # Process mirrors source-relative names into its output tree. The two
        # roots therefore must be disjoint in BOTH directions: an output below
        # the input mutates the source tree during publication, while an input
        # below the output can be deleted by ``--overwrite``. Resolve aliases
        # before any output inspection or mutation so symlinked spellings do
        # not bypass the boundary. EQUALITY is the one overlap admitted: an
        # in-place run, which adds a run folder to each input store where it
        # is (#281 spec E7) and is refused below, by `_refuse_in_place_run`,
        # for every option and input that would make it unsafe.
        if cli_mode == "process" and input_path is not None:
            canonical_input = Path(input_path).resolve(strict=False)
            canonical_output = Path(output_dir).resolve(strict=False)
            if canonical_input != canonical_output and (
                canonical_input.is_relative_to(canonical_output)
                or canonical_output.is_relative_to(canonical_input)
            ):
                raise click.UsageError(
                    "--mode process input and output roots must not overlap "
                    "or contain one another. Choose a disjoint --output so "
                    "the source can never be modified or deleted, or the "
                    "--input itself to add a run folder to its stores in place."
                )

        # Every mode that writes or reprocesses refuses an unconverted tree;
        # `migrate` is exempt because it is the remedy (ledger MIG-19). Placed
        # here so `full`, `measure`, `recompile` and `process` are all covered
        # by one call rather than four, and before any of them writes.
        if not migrate_only and output_dir.exists():
            _refuse_unmigrated_output(output_dir, mode=cli_mode)
        if durable_writes is not None and cli_mode in (
            DURABLE_WRITES_REJECTED_MODES
        ):
            flag = (
                "--durable-writes" if durable_writes else "--no-durable-writes"
            )
            raise click.UsageError(
                f"{flag} is not accepted with --mode {cli_mode}; that mode "
                "does not write image stores from a pipeline."
            )

        if (recompile_only or migrate_only) and pipeline_json is not None:
            raise click.UsageError(
                f"--mode {cli_mode} does not accept --pipeline; it reloads "
                "the pipeline from the existing output directory."
            )

        # ---- Early validation for --mode process -----------------------
        # Process mode is an apply-only export run (one image layer per input,
        # mirrored input tree, no measurement / deliverables / QC / dashboard).
        if process_only_layer is not None:
            if pipeline_json is None or input_path is None:
                raise click.UsageError(
                    "--mode process requires --pipeline and --input."
                )
            # --metadata is reported below, once the pipeline is loaded: it
            # is ignored only when the pipeline reads no reference metadata.
            for val, name in (
                (no_qc, "--no-qc"),
                (no_dataset_column, "--no-dataset-column"),
            ):
                if val:
                    click.echo(
                        f"Warning: {name} is ignored in --mode process "
                        "(no measurement/aggregation output).",
                        err=True,
                    )

        if image_manifest is not None:
            if mode not in {"full", "process"}:
                raise click.UsageError(
                    "--image-manifest is only supported with --mode full or "
                    "--mode process."
                )
            if input_path is None:
                raise click.UsageError(
                    "--image-manifest requires --input: manifest entries are "
                    "resolved relative to the input tree."
                )
            if sample is not None:
                raise click.UsageError(
                    "sample_excludes_manifest: --sample cannot be combined "
                    "with --image-manifest. Narrow the manifest instead."
                )

        # Parse SLURM args before the recompile branch so --mode recompile can
        # explicitly choose between local and SLURM recompile dispatch.
        slurm_args_dict = {}
        # A malformed option value is a usage error, exit 2, like any refused
        # option (#281 spec C10, review M1). Re-raised as a plain UsageError
        # so the message reads as before rather than as "Invalid value".
        if slurm_args:
            try:
                slurm_args_dict = _parse_slurm_args(slurm_args)
            except click.BadParameter as e:
                raise click.UsageError(str(e)) from e

        # Validate SLURM time parameter if present
        if slurm_args_dict:
            # Check for deprecated parameters
            if "time_min" in slurm_args_dict:
                click.echo(
                    "Warning: 'time_min' is deprecated. Use 'time' instead.",
                    err=True,
                )
                # Auto-migrate
                if "time" not in slurm_args_dict:
                    slurm_args_dict["time"] = slurm_args_dict.pop("time_min")
                else:
                    slurm_args_dict.pop("time_min")

            # Validate and canonicalize time using the shared SDK parser.
            for time_key in ("time", "slurm_time"):
                if time_key in slurm_args_dict:
                    time_val = slurm_args_dict[time_key]
                    try:
                        canonical_time = parse_slurm_time(time_val)
                    except ValueError as exc:
                        raise click.UsageError(
                            f"invalid --slurm '{time_key}' {time_val!r}: {exc}"
                        ) from exc
                    assert canonical_time is not None
                    slurm_args_dict[time_key] = canonical_time

                    # Retain the existing advisory for unusually large
                    # integer-minute requests without rejecting valid SLURM
                    # duration strings.
                    if (
                        isinstance(time_val, int)
                        and time_val > MAX_SLURM_TIME_MINUTES
                    ):
                        days = MAX_SLURM_TIME_MINUTES / 1440
                        click.echo(
                            f"Warning: '{time_key}' is {time_val} minutes "
                            f"({time_val / 60:.1f} hours). This exceeds typical cluster limits "
                            f"({MAX_SLURM_TIME_MINUTES} min / {days:.1f} days).",
                            err=True,
                        )

        # --gpu-slurm is parsed and its time validated here as well, not first
        # when the GPU script is rendered, after run state has been written
        # (spec 2026-09-24-cli-preflight §6, F16). An option-type check: it
        # runs even under --skip-validation.
        gpu_slurm_args_dict: dict = {}
        if gpu_slurm_args:
            try:
                gpu_slurm_args_dict = _parse_slurm_args(gpu_slurm_args)
            except click.BadParameter as e:
                # The shared parser names --slurm; this value came from
                # --gpu-slurm.
                raise click.UsageError(
                    str(e).replace("--slurm", "--gpu-slurm")
                ) from e
            for time_key in ("time", "slurm_time"):
                if time_key in gpu_slurm_args_dict:
                    try:
                        canonical_time = parse_slurm_time(
                            gpu_slurm_args_dict[time_key]
                        )
                    except ValueError as exc:
                        raise click.UsageError(
                            f"invalid --gpu-slurm '{time_key}' "
                            f"{gpu_slurm_args_dict[time_key]!r}: {exc}"
                        ) from exc
                    if canonical_time is not None:
                        gpu_slurm_args_dict[time_key] = canonical_time

        if restart and overwrite:
            raise click.UsageError(
                "--restart and --overwrite are mutually exclusive"
            )

        if migrate_only:
            from phenotypic._cli._cli_migrate import handle_migrate_mode

            if not output_dir.exists():
                raise click.UsageError(
                    "--mode migrate output directory does not exist: "
                    f"{output_dir}."
                )
            # Migrate takes no --metadata, so it always reads the snapshot.
            _refuse_ambiguous_metadata_snapshot(output_dir)
            njobs_was_explicit = (
                ctx.get_parameter_source("n_jobs") is not ParameterSource.DEFAULT
            )
            sys.exit(
                handle_migrate_mode(
                    output_dir,
                    njobs=max(1, n_jobs) if n_jobs > 0 else 1,
                    njobs_was_explicit=njobs_was_explicit,
                    overlay_alpha=overlay_alpha,
                    dry_run=dry_run,
                    delete_sources=delete_sources,
                    slurm_args=(
                        slurm_args_dict
                        if slurm_args_dict and not force_local
                        else None
                    ),
                    revert=revert,
                )
            )

        if recompile_only:
            if not output_dir.exists():
                raise click.UsageError(
                    f"--mode recompile output directory does not exist: {output_dir}."
                )
            if metadata_csv is None:  # a --metadata replaces the snapshot
                _refuse_ambiguous_metadata_snapshot(output_dir)
            _refuse_live_slurm_run(output_dir)
            try:
                metadata_csv = _snapshot_metadata_csv(output_dir, metadata_csv)
            except Exception as exc:
                raise click.ClickException(
                    f"Cannot publish startup metadata snapshot: {exc}"
                ) from exc
            recompile_state = load_processing_state(output_dir)
            if recompile_state is not None and recompile_state.config.get(
                "success_markers_required", False
            ):
                recompile_state.config["metadata_sha256"] = (
                    file_sha256(metadata_csv)
                    if metadata_csv is not None
                    else None
                )
                recompile_state.config["include_dataset_column"] = (
                    include_dataset_column
                )
                recompile_state.config["no_qc"] = no_qc
                save_processing_state(recompile_state, output_dir)
            if slurm_args_dict and not force_local:
                # SUBMITTED, or the finished run's code when nothing needed
                # SLURM and the handler ran the local recompile instead.
                recompile_exit = _handle_recompile_slurm(
                    output_dir=output_dir,
                    metadata_csv=metadata_csv,
                    include_dataset_column=include_dataset_column,
                    overlay_alpha=overlay_alpha,
                    checkpoint_interval=checkpoint_interval,
                    slurm_args=slurm_args_dict,
                    no_qc=no_qc,
                )
            else:
                _handle_recompile(
                    output_dir,
                    metadata_csv,
                    include_dataset_column,
                    overlay_alpha,
                    n_jobs,
                    no_qc=no_qc,
                )
                # The run's failures, as the waiter reads them on SLURM
                # (#281 spec C10, review I2/F4): a recompile re-publishes the
                # aggregate and leaves every terminal failure where it was.
                recompile_exit = _finished_run_exit(
                    _run_failure_count(output_dir)
                )
            sys.exit(recompile_exit)

        # ---- Early validation for --mode measure (measure_only) --------
        # Measure mode is a one-shot re-measurement run over the image
        # stores already written by a previous forward run.  It is
        # incompatible with any flag that implies a fresh detection pass or
        # state mutation, and it uses <output>/results/*/zarr/ as its image
        # source.
        if measure_only:
            # Reject incompatible flags first so the user gets a pointed
            # rejection ("--mode measure cannot be combined with --X")
            # regardless of whether --output / --pipeline are also wrong.
            if restart:
                raise click.UsageError(
                    "--mode measure cannot be combined with --restart; "
                    "--mode measure reuses existing image stores and does "
                    "not clear state."
                )
            if retry_failures:
                raise click.UsageError(
                    "--mode measure cannot be combined with --retry-failures; "
                    "--retry-failures only applies to incremental full or "
                    "process runs, and "
                    "--mode measure does not touch state."
                )
            if overwrite:
                raise click.UsageError(
                    "--mode measure cannot be combined with --overwrite; "
                    "--mode measure reruns measurements on existing image "
                    "stores and "
                    "must not delete output directory contents."
                )
            if sample is not None:
                raise click.UsageError(
                    "--mode measure cannot be combined with --sample; "
                    "--mode measure operates on every image store "
                    "discovered under <output>/results/*/zarr/."
                )

            if pipeline_json is None:
                raise click.UsageError(
                    "--mode measure requires --pipeline to be specified."
                )
            if not Path(output_dir).exists():
                raise click.UsageError(
                    f"--mode measure output directory does not exist: {output_dir}. "
                    "--mode measure is a rerun over an existing forward-run output; "
                    "point it at a directory produced by a previous "
                    "`python -m phenotypic ...` invocation."
                )
        if not measure_only and (pipeline_json is None or input_path is None):
            missing = []
            if pipeline_json is None:
                missing.append("--pipeline")
            if input_path is None:
                missing.append("--input")
            raise click.UsageError(
                f"{' and '.join(missing)} required unless --mode recompile is set.\n"
                f"{_format_explicit_cli_usage_hint()}"
            )

        # Every run input --overwrite or --restart would delete is refused
        # here: above every mutation, below the more specific usage errors
        # (--restart with --overwrite, --mode measure with --overwrite), only
        # in the modes that reach those deletes, and regardless of
        # --skip-validation (spec §1, F3/F27; phase-A review A2). Process mode
        # ignores --metadata, so it is not a run input there (A6) -- unless
        # the pipeline reads reference metadata from it.
        reference_paths = _reference_operation_paths_for(pipeline_json, cli_mode)
        if measure_only and reference_paths:
            from phenotypic._cli._cli_reference import (
                refuse_measuring_reference_pipeline,
            )

            refuse_measuring_reference_pipeline(reference_paths)
        reads_reference_metadata = bool(reference_paths)
        if (
            process_only_layer is not None
            and metadata_csv is not None
            and not reads_reference_metadata
        ):
            click.echo(
                "Warning: --metadata is ignored in --mode process "
                "(no measurement/aggregation output).",
                err=True,
            )
        in_place = is_in_place_process(
            input_root=input_path,
            output_dir=output_dir,
            process=process_only_layer is not None,
        )
        if in_place:
            assert process_only_layer is not None and input_path is not None
            _refuse_in_place_run(
                pipeline_json=pipeline_json,
                input_path=Path(input_path),
                layer=process_only_layer,
                process_format=resolved_process_format,
                overwrite=overwrite,
                image_manifest=image_manifest,
            )
        if cli_mode in ("full", "process"):
            _refuse_run_inputs_the_run_would_delete(
                output_dir=Path(output_dir),
                overwrite=overwrite,
                restart=restart,
                run_inputs=(
                    ("--input", input_path),
                    ("--pipeline", pipeline_json),
                    (
                        "--metadata",
                        metadata_csv
                        if cli_mode == "full" or reads_reference_metadata
                        else None,
                    ),
                    ("--image-manifest", image_manifest),
                ),
            )

        resume_state = None

        # Validate extension argument: a usage error, exit 2 (review M1).
        try:
            ext = normalize_extension(ext, ".tiff")
        except click.BadParameter as e:
            raise click.UsageError(str(e)) from e

        # Validate metadata CSV early, outside --skip-validation, with the one
        # reader every metadata consumer uses (full-file dtype inference).
        # The old pandas parse accepted CSVs the Polars readers later failed
        # on (spec §10.5, F22; review R22). Process mode ignores --metadata,
        # so it does not parse a file it will never read (review D8).
        if metadata_csv is not None and process_only_layer is None:
            from phenotypic._cli._metadata_join import read_metadata_csv

            try:
                meta_df = read_metadata_csv(metadata_csv)
                if meta_df.height == 0:
                    click.echo(
                        f"Warning: metadata CSV '{metadata_csv}' has zero rows",
                        err=True,
                    )
            except Exception as e:
                error_exit(f"Cannot read metadata CSV: {e}")
        # A run that reads the snapshot refuses here, above every mutation,
        # when it holds both metadata.csv and metadata.tsv rather than letting
        # mint_run_identity raise after --restart has already cleared machine
        # state. A full continuation reads it only without --metadata (a new
        # table replaces it); measure mode never writes the snapshot, so it
        # reads it whatever it is given.
        if not overwrite and (
            cli_mode == "measure" or (cli_mode == "full" and metadata_csv is None)
        ):
            _refuse_ambiguous_metadata_snapshot(output_dir)

        # The reference table, likewise outside --skip-validation and above
        # every mutation (the --dry-run exit, the --overwrite rmtree).
        if reads_reference_metadata:
            _refuse_unusable_reference_table(
                metadata_csv=metadata_csv,
                overwrite=overwrite,
                output_dir=Path(output_dir),
                process_mode=process_only_layer is not None,
            )

        continuing = (
            not measure_only
            and not restart
            and not overwrite
            and output_dir.exists()
            and resolve_processing_state_path(output_dir).is_file()
        )

        # Create ExecutionConfig.  By this point either measure_only's early
        # validation or the non-measure check above has guaranteed pipeline_json
        # is non-None; input_path may only be None in measure mode, where we
        # substitute output_dir to satisfy the dataclass's non-optional
        # ``input_path`` (the measure path never consults it for image
        # discovery).
        assert (
            pipeline_json is not None
        )  # narrowed by earlier UsageError branches
        effective_input_path = (
            input_path if input_path is not None else output_dir
        )
        # Click's Choice() validated image_type against {"Image", "GridImage"};
        # narrow to the typed alias for ExecutionConfig's Literal-typed field.
        narrowed_image_type: ImageTypeName = (
            "GridImage" if image_type == "GridImage" else "Image"
        )
        config = ExecutionConfig(
            pipeline_json=pipeline_json,
            input_path=effective_input_path,
            output_dir=output_dir,
            image_type=narrowed_image_type,
            nrows=nrows,
            ncols=ncols,
            bit_depth=bit_depth,
            detect_mode=detect_mode,
            n_jobs=n_jobs,
            slurm_args=slurm_args_dict,
            force_local=force_local,
            ext=ext,
            overlay_alpha=overlay_alpha,
            durable_writes=durable_writes,
            drop_originals=drop_originals,
            pipeline_identity=pipeline_source_identity(pipeline_json),
            include_dataset_column=include_dataset_column,
            dry_run=dry_run,
            sample=sample,
            resume=continuing,
            retry_failures=retry_failures,
            skip_validation=skip_validation,
            restart=restart,
            metadata_csv=metadata_csv,
            image_manifest=image_manifest,
            no_qc=no_qc,
            study_yaml=read_study_yaml(study),
            checkpoint_interval=checkpoint_interval,
            measure_only=measure_only,
            process_only_layer=process_only_layer,  # type: ignore[arg-type]
            process_format=resolved_process_format,
            gpu_workers_per_gpu=gpu_workers_per_gpu,
            gpu_shards=gpu_shards,
            gpu_slurm_args=gpu_slurm_args_dict,
            embed_stage_request=cast("EmbedStageRequest", embed_stage),
        )
        # Refuse an unstageable GpuDetector HERE, before anything touches
        # --output: every later step (overwrite clearing, run identity,
        # --dry-run, strategy selection) sits below this line. Anything else
        # the probe raises is left to the pipeline validation further down,
        # which reports it as a clean "Pipeline loading failed" line.
        try:
            staged_gpu = uses_staged_gpu_strategy(config)
        except UnstageableGpuDetectorError as exc:
            raise click.UsageError(str(exc)) from exc
        except Exception:  # noqa: BLE001
            pass
        else:
            # Ordinary SLURM workers re-hash against the submitted digests.
            # Keep selection and worklist generation in the same cache scope.
            if config.is_slurm_mode() and not staged_gpu and not measure_only:
                ctx.with_resource(launch_digest_cache())
        # Likewise above every mutation, and regardless of --skip-validation:
        # a grid preset the flags contradict fails every image.
        _refuse_grid_preset_unlike_cli_grid(
            pipeline_json=pipeline_json,
            cli_mode=cli_mode,
            image_type=narrowed_image_type,
            nrows=nrows,
            ncols=ncols,
        )
        # The same placement, for the same reason: a flat export has nowhere
        # to put the table of a meas entry process mode runs.
        _refuse_process_meas_it_would_lose(
            pipeline_json=pipeline_json,
            layer=process_only_layer,
            process_format=resolved_process_format,
        )
        # --embed-stage: resolved once, here, with R1 and R2 beside the other
        # un-skippable refusals (#282 spec §4.7). R3 needs the recorded state
        # and sits in the continuation load below.
        embed_facts = _resolve_embed_stage(config)
        manifest_snapshot = None
        if image_manifest is not None:
            try:
                manifest_snapshot = load_image_manifest(image_manifest)
            except ImageManifestError as exc:
                raise click.UsageError(str(exc)) from exc
            config.image_manifest_digest = manifest_snapshot.digest

        _refuse_live_slurm_run(output_dir)

        # Load compatible continuation state before creating output directories.
        if config.resume:
            # Check for processing state file (tolerate a legacy-root run)
            state_file = resolve_processing_state_path(output_dir)
            if not state_file.exists():
                click.echo(
                    f"Error: No processing state found in {output_dir}",
                    err=True,
                )
                click.echo(f"\nLooking for: {state_file}", err=True)
                click.echo(
                    "\nThis directory may not contain PhenoTypic processing results, "
                    "or it was created with an unsupported older version.",
                    err=True,
                )
                # List what's actually in the directory
                if output_dir.is_dir():
                    contents = list(output_dir.iterdir())
                    if contents:
                        click.echo(
                            f"\nDirectory contents ({len(contents)} items):"
                        )
                        for item in sorted(contents)[:10]:  # Show first 10
                            click.echo(f"  - {item.name}")
                        if len(contents) > 10:
                            click.echo(f"  ... and {len(contents) - 10} more")
                sys.exit(RunExitCode.ERROR)

            resume_state = load_processing_state(output_dir)
            if resume_state is None:
                click.echo(
                    f"Error: Could not read processing state in {output_dir}",
                    err=True,
                )
                sys.exit(RunExitCode.ERROR)
            # R3 (#282 U3, U12): before the compatibility check, which would
            # otherwise report a switched continuation in its own words.
            # Under `auto` the run's recorded stage is adopted; only an
            # explicit conflicting --embed-stage is refused.
            from phenotypic._cli._cli_embed_stage import (
                EMBED_STAGE_CONFIG_KEY,
                decide_embed_stage,
            )
            from phenotypic._cli._cli_preflight import run_mode_of

            # The same facts the resolution above read, so R1, the
            # resolution and R2 repeat silently and only adoption is new.
            decision = decide_embed_stage(
                embed_facts,
                config.embed_stage_request,
                mode=run_mode_of(config),
                is_slurm=config.is_slurm_mode(),
                gpu_slurm_given=bool(config.gpu_slurm_args),
                recorded=resume_state.config.get(EMBED_STAGE_CONFIG_KEY),
                continuing=True,
            )
            config.embed_stage = decision.stage
            if decision.adopted_note is not None:
                click.echo(f"Note: {decision.adopted_note}.", err=True)
            if resume_state.config.get("success_markers_required", False):
                is_compatible, compatibility_error = (
                    validate_resume_compatibility(resume_state, config)
                )
                if not is_compatible:
                    click.echo(
                        f"Error: Cannot continue - {compatibility_error}",
                        err=True,
                    )
                    if config.in_place:
                        # The usual remedy, and the only one in place, where
                        # --overwrite is refused (#281 spec E7).
                        click.echo(
                            "To start a new in-place run over these stores, "
                            "run the same command with --restart: it clears "
                            "only the machine state under .phenotypic/, and "
                            "every store keeps its run folders and pixels.",
                            err=True,
                        )
                    sys.exit(RunExitCode.ERROR)

            click.echo(f"✓ Continuing from {output_dir}")

        # A gpu run's process environment: the cuBLAS workspace variable and,
        # locally, the CUDA check (exit 1). After the three refusals, so a
        # refused option reads as one; before any strategy, so nothing has
        # initialised CUDA yet, and before Stage 1 writes anything (#282 plan
        # review I4, I16).
        from phenotypic._cli._cli_embed_stage import prepare_stage4_environment

        if config.embed_stage != "gpu":
            config.staged_pipeline = None
        prepare_stage4_environment(config)

        # Refuse a restart that would exchange the approved image subset while
        # preserving an earlier subset's outputs. Gated on the recorded digest,
        # not on `--image-manifest` being present at all: re-running the *same*
        # approved subset is ordinary restart usage, and a proxy check made
        # `--mode process --image-manifest --restart` permanently unusable the
        # moment its first image was exported. No recorded digest means the
        # subset cannot be proven unchanged, so that direction refuses too.
        #
        # Placed here, after `config.image_manifest_digest` is resolved and
        # before `clear_machine_state` runs, because it is a check on run state
        # rather than on argument spelling.
        manifest_subset_changed = False
        if restart and image_manifest is not None:
            prior_state = (
                load_processing_state(output_dir)
                if output_dir.exists()
                else None
            )
            recorded_manifest_digest = (
                prior_state.config.get("image_manifest_digest")
                if prior_state is not None
                else None
            )
            manifest_subset_changed = (
                recorded_manifest_digest != config.image_manifest_digest
            )
            if manifest_subset_changed:
                blocking = _prior_scientific_artifact_names(
                    output_dir,
                    pipeline_snapshot_name=Path(config.pipeline_json).name,
                )
                if blocking:
                    shown = ", ".join(blocking[:10])
                    if len(blocking) > 10:
                        shown += f", … and {len(blocking) - 10} more"
                    raise click.UsageError(
                        "--restart with --image-manifest requires a fresh "
                        f"output directory; {output_dir} contains prior "
                        f"scientific artifacts: {shown}. Remove those entries "
                        "if they are not results you need. Choose a new "
                        "--output directory to keep them."
                    )

        config.output_dir = output_dir

        # Check existing contents only for a genuinely fresh run. Only the
        # REFUSAL happens here, in the read-only half; the delete itself runs
        # below the --dry-run exit, guarded by ``will_overwrite`` (spec §1).
        will_overwrite = False
        # An in-place run's --output is its --input, which holds the stores
        # it writes into: never "already contains files" (#281 spec E7).
        if (
            not config.resume
            and not restart
            and not measure_only
            and not config.in_place
        ):
            if output_dir.exists() and any(
                not _is_ignorable_output_entry(
                    entry, allow_machine_state=False
                )
                for entry in output_dir.iterdir()
            ):
                if overwrite:
                    will_overwrite = True
                else:
                    click.echo(
                        f"Error: Output directory already contains files: {output_dir}",
                        err=True,
                    )
                    click.echo(
                        "\nUse --overwrite to delete existing contents and replace them, "
                        "or choose a different output directory.",
                        err=True,
                    )
                    sys.exit(RunExitCode.ERROR)

        # Scan directory structure (or discover image stores in measure mode)
        if measure_only:
            click.echo(
                f"Discovering image stores under {output_dir}/results/..."
            )
            try:
                datasets = scan_store_outputs(output_dir)
            except ValueError as e:
                click.echo(f"Error: {e}", err=True)
                sys.exit(RunExitCode.ERROR)
        else:
            # Not measure_only → input_path already validated as non-None.
            assert input_path is not None
            click.echo(f"Scanning {input_path}...")
            try:
                image_paths_by_dataset = scan_directory_structure(input_path)
                if image_manifest is not None:
                    scanned_total = sum(
                        len(paths) for paths in image_paths_by_dataset.values()
                    )
                    image_paths_by_dataset = apply_image_manifest(
                        image_paths_by_dataset,
                        image_manifest,
                        input_path,
                        snapshot=manifest_snapshot,
                    )
                    selected_total = sum(
                        len(paths) for paths in image_paths_by_dataset.values()
                    )
                    click.echo(
                        f"Image manifest {image_manifest} selected "
                        f"{selected_total} of {scanned_total} image(s)"
                    )
                datasets = organize_by_dataset(
                    image_paths_by_dataset, output_dir
                )
            except (FileNotFoundError, ValueError) as e:
                click.echo(f"Error: {e}", err=True)
                sys.exit(RunExitCode.ERROR)

        total_images = sum(len(d.images) for d in datasets)
        click.echo(
            f"Found {total_images} images in {len(datasets)} dataset(s)"
        )

        # Validate configuration
        if not config.skip_validation:
            from rich.console import Console

            console = Console()
            console.print()  # Add blank line before validation

            # Step 1: Validate execution config
            with console.status(
                "[bold cyan]Validating execution configuration...",
                spinner="dots",
            ):
                config_valid, config_error = validate_execution_config(config)

            if not config_valid:
                console.print(
                    "[bold red]✗ Execution config validation failed:",
                    style="bold red",
                )
                console.print(f"  - {config_error}", style="red")
                sys.exit(RunExitCode.ERROR)
            console.print("[green]✓ Execution configuration validated")

            # Step 2: Load the pipeline once, for validation and the run
            # preflight alike (spec §2).
            from phenotypic._cli._cli_preflight import (
                PreflightContext,
                PreflightReport,
                load_pipeline_for_validation,
                run_mode_of,
                run_preflight,
            )

            with console.status(
                "[bold cyan]Loading pipeline config...", spinner="dots"
            ):
                loaded_pipeline, load_finding = load_pipeline_for_validation(
                    config.pipeline_json, pipeline=config.staged_pipeline
                )

            if loaded_pipeline is None:
                console.print(
                    "[bold red]✗ Pipeline loading failed:", style="bold red"
                )
                assert load_finding is not None
                # Rendered as a report so the code and its remedy print too
                # (PF-CUSTOM-OP, PF-PIPELINE-LOAD), in the one report format.
                for line in PreflightReport((load_finding,)).render_lines():
                    console.print(line, highlight=False, markup=False)
                sys.exit(RunExitCode.ERROR)
            console.print("[green]✓ Pipeline loaded successfully")

            # Step 3: The run preflight -- read-only checks over the pipeline,
            # environment, cluster, input headers, metadata and output
            # location. Errors refuse the run; warnings are reported.
            with console.status(
                "[bold cyan]Running preflight checks...", spinner="dots"
            ):
                preflight_report = run_preflight(
                    PreflightContext(
                        config=config,
                        pipeline=loaded_pipeline,
                        datasets=tuple(datasets),
                        mode=run_mode_of(config),
                    )
                )
            for line in preflight_report.render_lines():
                console.print(line, highlight=False, markup=False)
            if preflight_report.errors:
                console.print(
                    f"[bold red]✗ Preflight found {len(preflight_report.errors)} "
                    "error(s); nothing under --output was changed.",
                    style="bold red",
                )
                sys.exit(RunExitCode.ERROR)
            console.print("[green]✓ Preflight checks passed")

            console.print()  # Add blank line after validation
        else:
            from rich.console import Console

            console = Console()
            loaded_pipeline = None

        # Display execution configuration
        try:
            _display_execution_config(config, datasets, loaded_pipeline)
        except Exception as e:
            click.echo(f"Error displaying configuration: {e}", err=True)
            import traceback

            traceback.print_exc()
            sys.exit(RunExitCode.ERROR)

        # Handle dry-run mode. Everything above this line is read-only; every
        # mutation of --output (restart clear, overwrite delete, identity
        # mint, state and directory creation) sits below it (spec §1), so a
        # dry run with --restart or --overwrite is a preview.
        if config.dry_run:
            if config.process_only_layer:
                _print_process_only_dry_run_plan(config, datasets, output_dir)
            else:
                execute_dry_run(config, datasets, output_dir)
            _print_dry_run_mutation_preview(
                output_dir, restart=restart, will_overwrite=will_overwrite
            )
            sys.exit(0)

        # ---- Mutating half: nothing above this line writes under --output.
        verified_pipeline_content = None
        if config.embed_stage == "gpu":
            verified_pipeline_content, _ = read_staged_pipeline_bytes(
                config.pipeline_json, submitted_pipeline_digest(config)
            )
        #
        # First, close a lifecycle fence `_refuse_live_slurm_run` already
        # judged dead (every ledgered job terminal). Left active, it makes a
        # SLURM re-run's `initialize_slurm_lifecycle` refuse the new
        # generation -- the stuck-finalizer case, and a fence a `dvc
        # checkout` restored (#281 spec C13).
        _retire_dead_fence(output_dir, submitting=config.is_slurm_mode())
        #
        # Handle restart mode - clear ALL previous machine-state so the
        # orchestration re-runs cleanly (fresh state + event log + progress),
        # while preserving any output artifacts (results/, deliverables/, qc/)
        # that --restart intentionally keeps — unlike --overwrite, which wipes
        # the whole dir. Clearing the event log here prevents the restart from
        # appending to, and rebuilding its manifest/failure records from, the
        # prior run's events.
        if restart:
            if output_dir.exists():
                # The transient Stage-2 signal (retained raw .npy + consumable
                # token) lives under .phenotypic/progress/, which
                # clear_machine_state wipes -- so there is nothing extra to
                # clear here. The old clear_stage2_sidecars() globbed
                # results/*/objmap/*.npy and would now be a permanent no-op.
                if clear_machine_state(output_dir):
                    click.echo(
                        f"✓ Cleared previous machine-state (.phenotypic/) from {output_dir}"
                    )
                else:
                    click.echo(
                        f"Note: No previous state found in {output_dir} (starting fresh)"
                    )
            else:
                click.echo(
                    f"Note: Output directory {output_dir} does not exist yet (starting fresh)"
                )

        if will_overwrite:
            import shutil

            click.echo(f"Overwriting existing output directory: {output_dir}")
            shutil.rmtree(output_dir)

        # Mint ONCE per invocation, then thread the value (CAN-21).
        # Every branch below READS `identity`; none mints. A second mint
        # would give one run two generations and burn a restart epoch.
        #
        # BELOW the overwrite branch, and that placement is the fix for a
        # bug this comment previously helped hide. The earlier version sat
        # above it and reasoned at length about `clear_machine_state` --
        # the destructive operation *above* the mint, which preserves the
        # counter on purpose -- while `shutil.rmtree(output_dir)` seventeen
        # lines *below* deleted the counter the mint had just read. The
        # comment defended the neighbour it could see.
        #
        # The failure was silent because `--overwrite` and `--restart` are
        # mutually exclusive, so the mint only READ and nothing raised:
        # `state.config["restart_epoch"]` kept the pre-overwrite value while
        # the counter file was gone. A live SLURM run then never reported
        # `active` (the lifecycle record stamps 0, the identity says 1), and
        # the next `--restart` bumped 0 -> 1 and re-minted the SAME
        # generation the overwrite run had used -- so pre-restart workers
        # passed the event-log fence, which is the failure D5 and §14 exist
        # to prevent.
        #
        # Still dominates both resume sites: they are all below this point,
        # and the overwrite delete above runs only when `will_overwrite`,
        # which is computed under `not config.resume and not restart and not
        # measure_only`, so no path reaches a resume site without passing
        # here first.
        identity = mint_run_identity(config, restart=restart)
        # One initial call for the whole run, every image and stage (figures
        # spec §1a): the recorded one on a resume, else this one. Measure mode
        # keeps no run state, so it always records its own.
        config.run_initiation = _run_initiation(
            None if measure_only else resume_state
        )

        # Handle sample mode
        if config.sample is not None:
            click.echo(
                f"\nSample mode: processing {config.sample} images per dataset"
            )
            datasets = get_sample_datasets(
                datasets, config.sample, output_dir, random_seed
            )
            total_images = sum(len(d.images) for d in datasets)
            click.echo(f"Processing {total_images} sample images\n")

        full_datasets = list(datasets)
        config.full_dataset_inventory = {
            dataset.name: [image.name for image in dataset.images]
            for dataset in datasets
        }

        # Publish metadata before work selection so even an image no-op can
        # safely perform metadata-only finalization. SLURM never receives the
        # caller's external path.
        output_dir.mkdir(parents=True, exist_ok=True)
        metadata_snapshot_changed = False
        publication_refresh_required = False
        promoted_successes = 0
        if not config.resume:
            try:
                metadata_snapshot_changed, migrated_failures = (
                    _prepare_incremental_startup(
                        config, full_datasets, output_dir
                    )
                )
            except Exception as exc:
                raise click.ClickException(
                    f"Cannot prepare incremental startup state: {exc}"
                ) from exc
            if migrated_failures:
                click.echo(
                    f"Migrated {migrated_failures} fully identified legacy "
                    "terminal failure record(s)."
                )

        # Reconcile an existing compatible run and select remaining images.
        staged_gpu_resume = False
        if config.resume:
            # State was already loaded and validated before input scanning.
            if resume_state is None:
                click.echo(
                    f"Error: No processing state found in {output_dir}",
                    err=True,
                )
                sys.exit(RunExitCode.ERROR)

            # Validate compatibility
            is_compatible, error = validate_resume_compatibility(
                resume_state, config
            )
            if not is_compatible:
                click.echo(f"Error: Cannot continue - {error}", err=True)
                click.echo(
                    "\nThe pipeline or configuration has changed since the "
                    "previous run. Continuation requires the same "
                    "pipeline and compatible settings.",
                    err=True,
                )
                sys.exit(RunExitCode.ERROR)

            # Validate input image set hasn't changed
            images_valid, image_error = _validate_resume_input_images(
                resume_state, datasets, measure_only=config.measure_only
            )
            if not images_valid:
                click.echo(f"Error: Cannot continue - {image_error}", err=True)
                if _output_was_migrated(output_dir):
                    # A migrated tree is not continuable, and that is the
                    # ruled behaviour rather than a defect to route around
                    # (user, 2026-09-09): it "should be considered as if not
                    # ran then, and do a full restart". The refusal names the
                    # command that does that, which is the same contract the
                    # schema gate keeps -- a refusal the user can act on.
                    #
                    # Told, never done. Clearing machine state and
                    # reprocessing every image is hours of compute and a
                    # destructive step; firing it automatically from a
                    # condition the user did not ask about is the hidden
                    # state transition U-7 refused, and worse, because U-7's
                    # case destroyed nothing.
                    click.echo(
                        "\nThis output was converted by `--mode migrate`, and "
                        "a migrated tree cannot be continued: migration "
                        "rebuilds the admitted image set from the tree rather "
                        "than from the original run's record of it.\n"
                        "Treat it as not yet run and start over:\n"
                        f"    python -m phenotypic --restart --output {output_dir} ...\n"
                        "This reprocesses every image. Existing stores under "
                        "results/ and deliverables/ are kept until they are "
                        "overwritten.",
                        err=True,
                    )
                else:
                    click.echo(
                        "\nThe input image set has changed since the previous "
                        "run. Continuation requires the same admitted input "
                        "images.",
                        err=True,
                    )
                sys.exit(RunExitCode.ERROR)

            try:
                metadata_snapshot_changed, migrated_failures = (
                    _prepare_incremental_startup(
                        config, full_datasets, output_dir
                    )
                )
            except Exception as exc:
                raise click.ClickException(
                    f"Cannot prepare incremental startup state: {exc}"
                ) from exc
            if migrated_failures:
                click.echo(
                    f"Migrated {migrated_failures} fully identified legacy "
                    "terminal failure record(s)."
                )

            promoted_successes = 0
            if _requires_legacy_success_migration(resume_state, config):
                promoted_successes = _migrate_legacy_success_evidence(
                    resume_state, config, full_datasets, output_dir
                )
            if promoted_successes:
                click.echo(
                    f"Promoted {promoted_successes} validated legacy image "
                    "completion marker(s)."
                )
                publication_refresh_required = (
                    config.process_only_layer is None
                )
                if config.process_only_layer is not None:
                    from phenotypic._cli._cli_completion import (
                        _all_accepted_images_succeeded,
                        publish_run_completion_evidence,
                    )

                    if _all_accepted_images_succeeded(output_dir) is True:
                        publish_run_completion_evidence(
                            output_dir,
                            execution_epoch=(
                                "slurm-noop"
                                if config.is_slurm_mode()
                                else "local"
                            ),
                            gui_record_generation=os.environ.get(
                                "PHENOTYPIC_GUI_RECORD_GENERATION"
                            ),
                        )

            # A RESUME IS NOT A RESTART -- see the mint above.
            #
            # This minted a fresh uuid here, justified as "every
            # compatible invocation owns a fresh machine-state epoch
            # ... this fences workers left by a killed local attempt".
            # Both halves are now wrong: a fresh token per invocation
            # is exactly what D3 forbids, and that fencing is
            # `restart_epoch`'s job (P2 Task 1).
            #
            # THE FIFTH MINTING SITE -- named in the plan's prose,
            # given no step, and the one that would have gone on
            # minting uuids after every other site became
            # content-derived, leaving the invariant almost true with
            # nothing saying which site broke it.
            #
            # The old comment gave a SECOND justification -- "prevents
            # historical started events from remaining active forever"
            # -- and this replaced only the first. Saying so, because
            # silence would read as an oversight (gate IMPL-F9).
            #
            # It is ACCEPTED, not answered. With a stable generation a
            # resume does count prior `started` events, pinned by
            # `test_a_resume_counts_events_from_its_own_generation`.
            # The residue is display-only: `in_progress`
            # (`_cli_types.py:50`) feeds the dashboard manifest builder
            # and nothing else -- no verdict, no worklist, no fence.
            # A killed image's `started` event also self-heals, since
            # the image is in neither `completed` nor `failed` and is
            # therefore reprocessed. So the cost is a stale `active`
            # count in the dashboard for the window between a kill and
            # its retry finishing, and that is a price worth paying for
            # a generation that means one thing.
            resume_state.config["processing_generation"] = (
                identity.processing_generation
            )
            resume_state.config["restart_epoch"] = (
                identity.restart_epoch
            )
            save_processing_state(resume_state, output_dir)
            config.processing_generation = str(
                resume_state.config["processing_generation"]
            )

            # A marker-only image no-op may still require recovery of a
            # crashed or stale aggregate/finalizer publication. Compare the
            # aggregate source set with current success markers rather than
            # trusting the presence of old core files.
            from phenotypic._cli._cli_completion import (
                state_requires_success_markers,
                valid_run_completion,
            )
            from phenotypic.sdk_ import resolve_run_state

            # P6 Task 0. `current_success_counts` was three questions under one
            # name: `is not None` (is this schema-3? -- O(1) config field),
            # `> 0` and `== total` (counts). Only the last two are counts, and
            # `RunDiagnostics` supplies them as projections over `images`.
            if state_requires_success_markers(output_dir):
                startup_state = resolve_run_state(output_dir, depth="deep")
                startup_successful = startup_state.diagnostics.verified
                startup_total = startup_state.diagnostics.accepted
                if config.process_only_layer:
                    publication_refresh_required = bool(
                        startup_successful == startup_total
                        and valid_run_completion(output_dir) is None
                    )
                elif startup_successful > 0:
                    publication_refresh_required = bool(
                        publication_refresh_required
                        or startup_state.completion != "complete"
                        or (
                            startup_successful == startup_total
                            and valid_run_completion(output_dir) is None
                        )
                    )

            from phenotypic._cli._cli_embed_stage import (
                defers_embeddings as _defers_embeddings,
            )

            resume_defers_embeddings = _defers_embeddings(config)
            staged_gpu_resume = uses_staged_gpu_strategy(config)
            if staged_gpu_resume:
                if config.retry_failures:
                    terminal_skipped = 0
                else:
                    datasets, terminal_skipped = (
                        exclude_terminal_failures_for_datasets(
                            datasets, config, output_dir
                        )
                    )
                if terminal_skipped:
                    click.echo(
                        f"Skipping {terminal_skipped} exact terminal failure(s); "
                        "use --retry-failures to retry them."
                    )
                marker_contract = bool(
                    resume_state.config.get("staged_stage3_markers", False)
                )
                # This block runs only under `staged_gpu_resume`, so the
                # pipeline is known to hold a stageable GpuDetector.
                staged_slot = staged_detector_slot(
                    config.staged_pipeline or config.pipeline_json
                )
                resume_plan = build_staged_resume_plan(
                    datasets=datasets,
                    output_dir=output_dir,
                    slot=staged_slot,
                    input_root=config.input_path,
                    process_only_layer=config.process_only_layer,
                    markers_required=marker_contract,
                    work_ids={
                        dataset.name: {
                            image.name: work_id_for_image(
                                config, dataset.name, image
                            )[0]
                            for image in dataset.images
                        }
                        for dataset in datasets
                    },
                    defers_embeddings=resume_defers_embeddings,
                )
                if not marker_contract:
                    migrate_legacy_stage3_markers(output_dir, resume_plan)
                if config.process_only_layer is None and config.save_overlays:
                    from phenotypic._cli._cli_staged_workers import (
                        ensure_staged_overlay,
                    )

                    resume_output_manager = OutputManager.from_config(
                        base_dir=output_dir,
                        ext=config.ext,
                        include_dataset_column=config.include_dataset_column,
                        overlay_alpha=config.overlay_alpha,
                        save_overlays=True,
                    )
                    for resume_item in resume_plan.items:
                        if resume_item.stage == "complete":
                            ensure_staged_overlay(
                                output_dir,
                                resume_item.dataset,
                                source_image_stem(resume_item.image),
                                resume_output_manager,
                                config.image_type,
                            )
                reconcile_stage3_publications(
                    output_dir,
                    config.full_dataset_inventory,
                    staged_slot,
                    namespace="continuation-preflight",
                )
                config.staged_stage3_markers = True
                # On SLURM an all-Stage-4 continuation starts the controller
                # at its "stage4" phase (#282 P5 T1).
                config.staged_resume_phase = resume_plan.initial_stage
                datasets = resume_plan.datasets
                counts = resume_plan.counts
                remaining_images = sum(
                    len(dataset.images) for dataset in datasets
                )
                if remaining_images == 0:
                    from phenotypic._cli._cli_staged_orchestration import (
                        staged_completion_path,
                    )

                    if (
                        metadata_snapshot_changed
                        or publication_refresh_required
                    ):
                        config.staged_finalizer_only = True
                        config.staged_resume_phase = "stage3"
                        if not config.is_slurm_mode():
                            datasets = full_datasets
                        click.echo(
                            "Continuing staged GPU finalization for changed metadata"
                        )
                    elif (
                        config.process_only_layer is None
                        and not staged_completion_path(output_dir).is_file()
                    ):
                        config.staged_finalizer_only = True
                        config.staged_resume_phase = "stage3"
                        if not config.is_slurm_mode():
                            datasets = full_datasets
                        click.echo(
                            "Continuing staged GPU finalization (image stages complete)"
                        )
                    else:
                        _repair_incremental_manifest(
                            config, resume_state, output_dir
                        )
                        _sweep_finished_run_stage4_orphans(config, output_dir)
                        click.echo("✓ All images already processed!")
                        sys.exit(
                            _finished_run_exit(_run_failure_count(output_dir))
                        )
                else:
                    if not config.is_slurm_mode():
                        from phenotypic._cli._cli_staged_orchestration import (
                            staged_completion_path,
                        )

                        staged_completion_path(output_dir).unlink(
                            missing_ok=True
                        )
                    click.echo(
                        "Continuing staged GPU processing "
                        f"({remaining_images} incomplete): "
                        f"Stage 1 {counts['stage1']}, "
                        f"Stage 2 {counts['stage2']}, "
                        f"Stage 3 {counts['stage3']}"
                        + (
                            f", Stage 4 {counts['stage4']}"
                            if resume_defers_embeddings
                            else ""
                        )
                    )
            else:
                datasets = get_remaining_images_for_datasets(
                    resume_state,
                    datasets,
                    config.retry_failures,
                    config=config,
                    output_dir=output_dir,
                )
                remaining_images = sum(len(d.images) for d in datasets)
                if (
                    remaining_images == 0
                    and config.is_slurm_mode()
                    and (
                        metadata_snapshot_changed
                        or publication_refresh_required
                    )
                ):
                    sys.exit(
                        _handle_recompile_slurm(
                            output_dir=output_dir,
                            metadata_csv=config.metadata_csv,
                            include_dataset_column=config.include_dataset_column,
                            overlay_alpha=config.overlay_alpha,
                            checkpoint_interval=config.checkpoint_interval,
                            slurm_args=config.slurm_args,
                            no_qc=config.no_qc,
                        )
                    )
                if remaining_images == 0 and not (
                    metadata_snapshot_changed or publication_refresh_required
                ):
                    _repair_incremental_manifest(
                        config, resume_state, output_dir
                    )
                    _sweep_finished_run_stage4_orphans(config, output_dir)
                    # The run's own failures, the count its exit code uses,
                    # not the whole journal: since #281 P2 C11d the journal
                    # also holds `--mode measure` rows, keyed by measure work
                    # ids, which this continuation neither skips nor retries.
                    skipped_failures = _run_failure_count(output_dir)
                    if skipped_failures and not config.retry_failures:
                        click.echo(
                            "No resumable images; "
                            f"{skipped_failures} recorded failure(s) skipped. "
                            "Use --retry-failures to include them."
                        )
                    else:
                        click.echo("✓ All images already processed!")
                    sys.exit(_finished_run_exit(skipped_failures))
                # How many of them need Stage 4 only is the local strategy's
                # to say, from its own split: counting it here re-hashed
                # every input once more (#282 review I4).
                click.echo(
                    f"Continuing processing ({remaining_images} images remaining)"
                )
                if (
                    config.is_slurm_mode()
                    and resume_defers_embeddings
                    and config.process_only_layer is None
                ):
                    _plan_slurm_no_detector_continuation(
                        config, datasets, output_dir
                    )
                if config.retry_failures:
                    click.echo("  - Including previously failed images")

        elif restart:
            # `clear_machine_state` preserves `terminal_failures.jsonl` by
            # design, and `work_id_for_image` hashes dataset / relative path /
            # input sha / pipeline / config digest / mode -- never the manifest
            # digest. So an earlier subset's terminal failures would match, and
            # silently drop, images in a newly approved subset. When the subset
            # changed, the journal describes different work: keep it on disk,
            # but do not apply it to this run.
            if config.retry_failures or manifest_subset_changed:
                terminal_skipped = 0
            else:
                datasets, terminal_skipped = (
                    exclude_terminal_failures_for_datasets(
                        datasets, config, output_dir
                    )
                )
            if terminal_skipped:
                click.echo(
                    f"Skipping {terminal_skipped} exact terminal failure(s); "
                    "use --retry-failures to retry them."
                )

        # U5 (#282 P5 T2): a Stage-4 run's unpinned revisions, resolved once at
        # its first invocation and reused by every continuation. Here, below
        # the --dry-run exit (it may ask the hub) and before the state and
        # the job metadata record them.
        from phenotypic._cli._cli_embed_stage import pin_embed_revisions

        pin_embed_revisions(config, output_dir)

        # Create initial state (or update if resuming) — skipped in
        # measure mode, which never mutates processing state.
        if not measure_only:
            if config.resume:
                assert resume_state is not None
                state = update_state_from_events(resume_state, output_dir)
                state.execution_mode = (
                    "slurm" if config.is_slurm_mode() else "local"
                )
                state.pipeline_path = config.pipeline_json
                state.input_path = config.input_path
                state.output_dir = output_dir
                state.config = {
                    "image_type": config.image_type,
                    "nrows": config.nrows,
                    "ncols": config.ncols,
                    "bit_depth": config.bit_depth,
                    "detect_mode": config.detect_mode,
                    "n_jobs": config.n_jobs,
                    "slurm_args": config.slurm_args,
                    "ext": config.ext,
                    "save_overlays": config.save_overlays,
                    "process_only_layer": config.process_only_layer,
                    "drop_originals": config.drop_originals,
                    "pipeline_sha256": submitted_pipeline_digest(config)
                    or pipeline_content_digest(config.pipeline_json),
                    "image_manifest_digest": config.image_manifest_digest,
                    "staged_stage3_markers": config.staged_stage3_markers,
                    "success_markers_required": bool(
                        resume_state.config.get(
                            "success_markers_required", False
                        )
                    ),
                    "include_dataset_column": config.include_dataset_column,
                    "overlay_alpha": config.overlay_alpha,
                    "no_qc": config.no_qc,
                    # Kept on resume as `create_initial_state` records it:
                    # dropping it would make the next continuation read
                    # "inline" and R3 refuse a GPU run's own command, and the
                    # event aggregation count Stage-3 completions as done.
                    "embed_stage": config.embed_stage,
                    # U5: the first invocation's revisions, reused.
                    **embed_revisions_config(config),
                    # A RESUME IS NOT A RESTART. Same configuration ->
                    # same generation (D3); only `--restart` bumps the
                    # epoch, and therefore the generation.
                    #
                    # The justification this replaces read: "Every
                    # compatible invocation owns a fresh machine-state
                    # epoch ... this fences workers left by a killed
                    # local attempt." That is now false twice over. A
                    # fresh token per invocation is exactly what D3
                    # forbids, and the fencing it wanted is
                    # `restart_epoch`'s job (P2 Task 1). If a resume
                    # bumped, every resume would fence its OWN in-flight
                    # workers -- the failure D5 exists to prevent, and
                    # the opposite of what a resume is for.
                    "processing_generation": identity.processing_generation,
                    "restart_epoch": identity.restart_epoch,
                    # Reused, never re-minted: a resume on a later day
                    # writes into the run's one figure folder (spec §1a).
                    **run_initiation_config(config.run_initiation),
                    "metadata_sha256": (
                        file_sha256(config.metadata_csv)
                        if config.metadata_csv is not None
                        else None
                    ),
                }
                for current_dataset in full_datasets:
                    dataset_state = state.datasets.setdefault(
                        current_dataset.name, DatasetState()
                    )
                    dataset_state.initial_images.update(
                        image.name for image in current_dataset.images
                    )
            else:
                state = create_initial_state(
                    config, full_datasets, output_dir, identity=identity
                )
                state.config["save_overlays"] = config.save_overlays
            state.config["metadata_sha256"] = (
                file_sha256(config.metadata_csv)
                if config.metadata_csv is not None
                else None
            )
            state.config["work_ids"] = {
                dataset.name: {
                    image.name: work_id_for_image(config, dataset.name, image)[
                        0
                    ]
                    for image in dataset.images
                }
                for dataset in full_datasets
            }
            save_processing_state(state, output_dir)
        # DF-16 / CAN-20: measure and process run under the SAME
        # content-derived identity as `full`. The pipeline and per-image
        # configuration are unchanged, so D3 says the generation is the
        # same VALUE -- which is what lets §7.4 route measure through
        # `finalize_run`, and P4 Task 4 parametrize a byte-identical
        # master over ["full", "measure", "recompile"]. Measure minted
        # its own uuid here and could therefore never match the run it
        # was measuring.
        config.processing_generation = identity.processing_generation
        os.environ[PROCESSING_GENERATION_ENV_VAR] = (
            config.processing_generation
        )

        # Create output manager. This is the manager every local worker and
        # the SLURM submission path writes stores through, so the run's
        # durability mode is attached here rather than at each call site.
        output_manager = OutputManager.from_config(
            base_dir=output_dir,
            ext=config.ext,
            include_dataset_column=config.include_dataset_column,
            overlay_alpha=config.overlay_alpha,
            save_overlays=config.save_overlays,
            durable_writes=config.durable_writes,
            run_initiation=config.run_initiation,
        )
        # Process-only runs export image layers mirroring the input tree and
        # write no results/ or deliverables/ structure; the worker creates its
        # own output dirs and the strategy writes the .phenotypic/ manifest.
        if not config.process_only_layer:
            output_manager.create_structure(datasets)

        # Seed the canonical pipeline config for reproducibility (skip in
        # measure mode -- the forward run already seeded it). Process-only
        # writes its copy under the hidden cache (.phenotypic/), since it
        # has no deliverables/.
        if config.process_only_layer:
            try:
                cache_copy = _publish_process_pipeline_copy(
                    Path(config.pipeline_json), output_dir
                )
                click.echo(f"  Pipeline: {cache_copy}")
            except OSError as e:
                logger.warning(f"Failed to copy pipeline config: {e}")
                click.echo(
                    f"⚠ Warning: Could not copy pipeline config ({e})",
                    err=True,
                )
        elif not measure_only:
            try:
                seeded = _seed_pipeline_config(
                    config.pipeline_json, output_dir, content=verified_pipeline_content
                )
                if seeded:
                    click.echo(f"  Pipeline: {seeded}")
            except OSError as e:
                logger.warning(f"Failed to copy pipeline config: {e}")
                click.echo(
                    f"⚠ Warning: Could not copy pipeline config ({e})",
                    err=True,
                )

        # Create execution strategy
        strategy = create_execution_strategy(config, output_manager)

        # Execute processing
        execution_mode = "SLURM" if config.is_slurm_mode() else "local"
        click.echo(f"\nStarting {execution_mode} processing...")

        results = strategy.execute(datasets, output_dir)

        # Incremental finalization always uses the full accepted inventory,
        # never only the filtered worklist.
        finalization_datasets = full_datasets if config.resume else datasets

        # Every SLURM strategy returns `submitted=True`. One that did not would
        # fall through to the in-process publication below -- the double
        # write the finalizer exists to prevent -- so refuse rather than run it.
        if config.is_slurm_mode() and not results.submitted:
            raise RuntimeError(
                "A SLURM strategy returned without submitting; refusing to "
                "publish in-process, which belongs to the SLURM finalizer."
            )

        if results.submitted:
            # Every SLURM run -- ordinary, staged or process -- returns here,
            # at submission (0.21.0 removed --wait). Its dependent finalizer
            # is the sole publisher of the aggregated outputs, dashboard and
            # completion marker, so this process writes only the README.
            if config.process_only_layer:
                _echo_submitted_summary(
                    "PROCESS-ONLY SUBMITTED",
                    results.total_images,
                    [f"Layer to export: {config.process_only_layer}"],
                    f"Mirrored layer files will be written under: {output_dir}",
                )
                sys.exit(RunExitCode.SUBMITTED)
            _write_readme(config, config.staged_pipeline, output_dir, finalization_datasets)
            _echo_submitted_summary(
                "PROCESSING SUBMITTED",
                results.total_images,
                [
                    "The SLURM finalizer publishes the aggregated measurements "
                    "when the jobs finish."
                ],
                f"Results will be published under: {output_dir}",
                status=(
                    "Submitted: the finalizer only. Every image stage is "
                    "already complete."
                    if config.staged_finalizer_only
                    else None
                ),
            )
            sys.exit(RunExitCode.SUBMITTED)

        # Only a local run reaches this point: every SLURM run exited or was
        # refused above.
        # A local run that defers its embeddings to Stage 4 publishes like a
        # staged one, detector or not: completion is record-based and the run
        # is marked staged-complete (#282 P4 T2). Measure mode's deferral is
        # P6's, so it is not one here.
        from phenotypic._cli._cli_embed_stage import defers_embeddings

        deferring = defers_embeddings(config)
        local_staged_publication = config.process_only_layer is None and (
            uses_staged_gpu_strategy(config)
            or (deferring and not measure_only)
        )

        # Process-only (apply-only) runs export image layers + a progress
        # manifest only — no measurement aggregation, README, or
        # deliverables. The strategy already wrote the mirrored layers and
        # the manifest; print a focused summary and exit.
        if config.process_only_layer:
            run_failed = _run_failure_count(output_dir, results.total_failed)
            if run_failed == 0:
                from phenotypic._cli._cli_gui_lifecycle import (
                    publish_local_gui_completion,
                )

                publish_local_gui_completion(output_dir)
            click.echo("\n" + "=" * 60)
            click.echo("PROCESS-ONLY COMPLETE")
            click.echo("=" * 60)
            click.echo(f"Layer exported: {config.process_only_layer}")
            click.echo(
                f"Completed: {results.total_completed}/{results.total_images}"
            )
            click.echo(f"Failed:    {results.total_failed}")
            click.echo(f"Duration: {_format_duration(results.duration)}")
            click.echo(f"\nMirrored layer files saved under: {output_dir}")
            sys.exit(_finished_run_exit(run_failed))

        # Load pipeline once for the finalizer — reused by both the
        # per-feature split in aggregate_master_csv and the README generator.
        finalizer_pipeline: Optional[ImagePipeline] = None
        finalization_error: str | None = None
        try:
            finalizer_pipeline = config.staged_pipeline or ImagePipeline.from_json(
                config.pipeline_json
            )
        except Exception as e:
            logger.warning(f"Failed to load pipeline for finalizer: {e}")

        # The optional --study file's REMBI Study-level fields are folded into
        # deliverables/rembi.yaml and override constant Metadata_* study
        # columns. A SLURM run's finalizer makes the same parse from
        # job_metadata.json.
        study_config = parse_study_yaml(config.study_yaml, source=study)

        # Aggregate every current marker-authorized success. This republishes
        # a valid partial snapshot even when this invocation ended with only
        # terminal failures, while a true no-op preserves existing outputs.
        from phenotypic._cli._cli_completion import (
            state_requires_success_markers,
        )
        from phenotypic.sdk_ import resolve_run_state

        # `current_counts is None` was the legacy arm (O(1)); `counts[0] > 0`
        # is "anything verified yet", which `diagnostics.verified` answers.
        legacy_state = not state_requires_success_markers(output_dir)
        should_finalize_measurements = (
            results.total_completed > 0
            if legacy_state
            else resolve_run_state(output_dir, depth="deep").diagnostics.verified > 0
            and (
                results.total_images > 0
                or metadata_snapshot_changed
                or publication_refresh_required
            )
        )
        if should_finalize_measurements:
            if (
                local_staged_publication
                and config.staged_stage3_markers
                and uses_staged_gpu_strategy(config)
            ):
                # Its own GpuDetector guard: `local_staged_publication` is
                # also true for a no-detector run that defers its embeddings
                # (#282), whose pipeline `staged_detector_slot` refuses and
                # which has no Stage-2 signal to consume (re-review item 1).
                reconcile_stage3_publications(
                    output_dir,
                    config.full_dataset_inventory,
                    staged_detector_slot(config.staged_pipeline or config.pipeline_json),
                    namespace="local-finalization",
                )
            click.echo("\nAggregating measurements...")
            master_path = output_manager.aggregate_master_csv(
                finalization_datasets,
                metadata_csv=config.metadata_csv,
                pipeline=finalizer_pipeline,
                no_qc=no_qc,
                study_config=study_config,
                njobs=config.n_jobs,
                # The failures this exit code counts (`results.total_failed`),
                # so metrics.json agrees with it (#281 P2 C11d).
                measure_failed=results.total_failed if measure_only else None,
            )
            if master_path:
                click.echo(f"✓ Master measurements: {master_path}")
                try:
                    from phenotypic._cli._dashboard._manifest_builder import (
                        build_manifest,
                    )

                    inventory = config.full_dataset_inventory
                    build_manifest(
                        output_dir=output_dir,
                        progress_dir=progress_dir(output_dir),
                        datasets={
                            name: len(images)
                            for name, images in inventory.items()
                        },
                        execution_mode="local",
                        start_time=results.start_time.isoformat(
                            timespec="milliseconds"
                        ),
                        input_path=source_image_stem(config.input_path),
                        dataset_inventory=inventory,
                        processing_generation=config.processing_generation,
                    )
                except Exception:
                    logger.warning(
                        "Could not refresh display manifest after publication",
                        exc_info=True,
                    )
            else:
                finalization_error = "Could not publish master measurements."
                click.echo(
                    "⚠ Warning: Could not aggregate master measurements "
                    "(check logs for details)",
                    err=True,
                )

        if not _write_readme(
            config, finalizer_pipeline, output_dir, finalization_datasets
        ):
            finalization_error = finalization_error or "Could not publish the run README."

        if measure_only and finalization_error is not None:
            click.echo(f"Error: Measure finalization failed. {finalization_error}", err=True)
            sys.exit(RunExitCode.ERROR)

        staged_complete = False
        staged_terminal_incomplete = False
        if local_staged_publication:
            # Under deferral the predicate is record-based: a Stage-3 marker
            # is not completion, and a Stage-4 failure exits 3 rather than 1
            # (#282 plan review C2).
            # One deep pass for both questions under deferral (review M5).
            run_snapshot = None
            if deferring:
                from phenotypic.sdk_ import resolve_run_state

                run_snapshot = resolve_run_state(output_dir, depth="deep")
            unfinished = (
                _unpublished_images(
                    output_dir, config.full_dataset_inventory, run_snapshot
                )
                if deferring
                else _stage3_less_images(
                    output_dir, config.full_dataset_inventory
                )
            )
            staged_complete = (
                finalization_error is None
                and results.total_failed == 0
                and not unfinished
            )
            # The local twin of the SLURM finalizer's `terminal_incomplete`
            # close (#281 spec C10, review I3/F3): every image without a
            # Stage-3 marker (under deferral, without a record) failed
            # terminally, so the run finished with failures. It is not marked
            # staged-complete, and a re-run, which skips those images,
            # re-finalizes and ends here again.
            staged_terminal_incomplete = (
                finalization_error is None
                and bool(unfinished)
                and _all_current_terminal_failures(
                    output_dir, unfinished, run_snapshot
                )
            )
        if staged_complete:
            from phenotypic._cli._cli_staged_orchestration import (
                mark_local_staged_complete,
            )

            mark_local_staged_complete(
                output_dir,
                submitted_pipeline_digest(config) or pipeline_content_digest(config.pipeline_json),
            )

        if local_staged_publication and not (
            staged_complete or staged_terminal_incomplete
        ):
            click.echo(
                "\nSTAGED FINALIZATION FAILED: required outputs were not "
                "fully published. Run the same command again to continue.",
                err=True,
            )
            sys.exit(RunExitCode.ERROR)

        # The run's failures, not only this invocation's: a continuation
        # that skipped a recorded failure has not completed every image, and
        # publishing the GUI completion would raise on it.
        run_failed = _run_failure_count(output_dir, results.total_failed)
        if finalization_error is None and run_failed == 0:
            from phenotypic._cli._cli_gui_lifecycle import (
                publish_local_gui_completion,
            )

            publish_local_gui_completion(output_dir)

        # Print summary
        click.echo("\n" + "=" * 60)
        click.echo("PROCESSING COMPLETE")
        click.echo("=" * 60)
        click.echo(
            f"Completed: {results.total_completed}/{results.total_images}"
        )
        click.echo(f"Failed:    {results.total_failed}")
        click.echo(f"Success rate: {results.success_rate * 100:.1f}%")
        click.echo(f"Duration: {_format_duration(results.duration)}")
        click.echo(f"\nResults saved to: {output_dir}")
        if staged_terminal_incomplete:
            click.echo(
                f"{run_failed} image(s) failed terminally. Running the same "
                "command again skips them; add --retry-failures to retry them."
            )

        # Exit with appropriate code
        sys.exit(_finished_run_exit(run_failed))

    except KeyboardInterrupt:
        click.echo("\n\nInterrupted by user", err=True)
        sys.exit(130)
    except click.UsageError:
        # Let Click format UsageError (standard "Usage: ..." + "Error: ..."
        # two-line output); do NOT swallow into the "Unexpected error"
        # branch below.
        raise
    except click.ClickException as exc:
        exc.show()
        sys.exit(exc.exit_code)
    except (UnstageableGpuDetectorError, StagedPipelineChangedError) as exc:
        # Backstop for a refusal raised after the preflight (e.g. the staged
        # splitter): still a usage problem, never a traceback.
        raise click.UsageError(str(exc)) from exc
    except Exception as e:
        click.echo(f"\nUnexpected error: {e}", err=True)
        import traceback

        traceback.print_exc()
        sys.exit(RunExitCode.ERROR)


def _regenerate_missing_overlays(
    output_dir: Path,
    overlay_alpha: float,
    n_jobs: int,
) -> None:
    """Re-render overlay PNGs that are missing under ``deliverables/overlays/<ds>/``.

    Store-driven: walks ``results/<ds>/zarr/*.ome.zarr`` (the same
    discovery used by measure mode) and, for each store whose
    corresponding overlay PNG is absent, loads the store as the right
    ``Image`` / ``GridImage`` subclass and writes the overlay using the same
    :class:`OutputManager` writer the forward run uses. Existing
    overlays are left untouched. Failures remain best-effort unless the
    missing overlay was the sole reason a valid completion marker lost
    authority; a failed required marker restoration aborts recompile.

    Parallelized with a thread pool sized by ``n_jobs``.  Threading
    rather than multiprocessing because the heavy ops (h5py reads,
    numpy/skimage label2rgb compositing, PNG zlib encoding) all
    release the GIL, and per-image memory is large enough that
    fan-out to processes risks exhausting RAM.

    Args:
        output_dir: Existing output directory.
        overlay_alpha: Alpha for overlay compositing, mirrors the
            ``--overlay-alpha`` flag used by forward runs.
        n_jobs: Number of worker threads.  ``-1`` means allocated CPUs
            under SLURM, otherwise host CPUs.  ``1`` runs in-thread.
            Mirrors the ``--njobs`` flag used by forward runs.
    """
    _load_cli_runtime()
    from rich.console import Console
    from phenotypic._cli._cli_overlay_rendering import (
        OverlayWork,
        discover_missing_overlays,
        overlay_output_manager,
        render_overlay_work,
    )

    console = Console()
    output_manager = overlay_output_manager(
        output_dir, overlay_alpha=overlay_alpha
    )
    try:
        work, _ = discover_missing_overlays(output_dir, output_manager)
    except ValueError:
        console.print(
            "[yellow]No image stores found under results/; skipping "
            "overlay regeneration"
        )
        return

    from phenotypic._cli._cli_recompile_recovery import (
        certified_measurement_table,
        image_authority_path,
        marker_claims_measurement_authority,
        store_holds_measurement_table,
    )
    from phenotypic._cli._cli_recompile_slurm_scripts import (
        _marker_binds_overlay_and_table,
        repair_overlay_marker_authority,
    )

    if not work:
        console.print("[green]All overlays present; nothing to regenerate")
        return
    # The table each repair binds -- the run folder the image's record
    # certifies (#281 spec D6a) -- or None when the overlay is rendered
    # without restoring marker authority.
    restore_table: dict[Path, Path | None] = {}
    for item in work:
        table_path = certified_measurement_table(
            output_dir, item.dataset, item.stem
        )
        requires_marker_restore = (
            table_path is not None
            and _marker_binds_overlay_and_table(
                output_dir,
                item.dataset,
                item.stem,
                item.overlay,
                table_path,
            )
        )
        # The record when it exists, the legacy marker otherwise -- never the
        # legacy path alone, which a record-era tree does not have, so a
        # record claiming a missing table went unseen here and its overlay
        # was rendered into a run the later authority check refuses.
        marker_path = image_authority_path(
            output_dir, item.dataset, item.stem
        )
        if not requires_marker_restore and (
            store_holds_measurement_table(item.store)
            or marker_claims_measurement_authority(marker_path)
        ):
            raise RuntimeError(
                "Cannot safely restore marker authority for "
                f"{item.dataset}/{item.stem}"
            )
        restore_table[item.overlay] = (
            table_path if requires_marker_restore else None
        )

    def _render_one(item: OverlayWork, manager: OutputManager) -> None:
        image = load_image_from_store(item.store)

        def _render(render_guard: Any) -> object:
            return manager.save_overlay(
                image,
                item.dataset,
                item.stem,
                commit_guard=render_guard,
            )

        bound_table = restore_table[item.overlay]
        if bound_table is not None:
            restored = repair_overlay_marker_authority(
                output_dir,
                item.dataset,
                item.stem,
                item.store,
                _render,
                table_path=bound_table,
            )
            if not restored:
                raise RuntimeError(
                    "Could not restore marker authority after overlay repair"
                )
        else:
            _render(None)

    console.print(
        f"[cyan]Regenerating {len(work)} missing overlay(s) "
        f"with {resolve_local_worker_count(n_jobs, len(work))} thread(s)..."
    )
    result = render_overlay_work(
        work,
        output_manager=output_manager,
        n_jobs=n_jobs,
        render_one=_render_one,
    )
    for overlay, reason in result.failures:
        logger.warning("Failed to regenerate overlay %s: %s", overlay, reason)
    authority_failures = sum(
        restore_table.get(overlay) is not None for overlay, _ in result.failures
    )

    if authority_failures:
        raise RuntimeError(
            "Failed to restore marker authority for "
            f"{authority_failures} required overlay repair(s)"
        )
    if result.failures:
        console.print(
            "[yellow]Overlay regeneration finished with "
            f"{len(result.failures)} failure(s); "
            f"see logs for details"
        )
    else:
        console.print("[green]Overlay regeneration complete")


def _handle_recompile_slurm(
    *,
    output_dir: Path,
    metadata_csv: Optional[Path],
    include_dataset_column: bool,
    overlay_alpha: float,
    checkpoint_interval: Optional[int],
    slurm_args: dict[str, Any],
    no_qc: bool = False,
) -> RunExitCode:
    """Submit recompile work as a SLURM array chain.

    When no measurement source needs SLURM, or no script is generated, the
    recompile runs locally instead and nothing is submitted.

    Args:
        output_dir: Existing output directory containing ``results/``.
        metadata_csv: Optional metadata CSV for the finalizer task.
        include_dataset_column: Whether measurement aggregation should add
            ``Metadata_Dataset`` when source files lack it.
        overlay_alpha: Alpha used when re-rendering missing overlays.
        checkpoint_interval: Reused as the measurement shard size when
            positive; otherwise defaults to 500 files per shard.
        slurm_args: Parsed SLURM key/value arguments.
        no_qc: Forwarded from ``--no-qc`` to skip QC compute on the
            finalizer task (stashed on the finalizer task metadata so the
            recompile worker reads it).

    Returns:
        ``RunExitCode.SUBMITTED`` once the chain is submitted. When the
        recompile ran locally instead, the finished run's code: ``COMPLETE``,
        or ``COMPLETE_WITH_FAILURES`` when the run carries a terminal failure
        (#281 spec C10, review I2/F4).
    """
    _load_cli_runtime()
    import json
    from datetime import datetime

    from rich.console import Console

    from phenotypic._cli._cli_utils import load_job_metadata
    from phenotypic._cli._dashboard import generate_dashboard

    output_dir = Path(output_dir)
    console = Console()
    from phenotypic._cli._cli_slurm_lifecycle import new_slurm_generation

    attempt_id = new_slurm_generation()

    prog_dir = progress_dir(output_dir)
    job_meta = load_job_metadata(prog_dir)
    dataset_names = _discover_recompile_dataset_names(output_dir, job_meta)
    if not dataset_names:
        error_exit("No datasets found in output directory", str(output_dir))

    shard_size = (
        checkpoint_interval
        if checkpoint_interval is not None and checkpoint_interval > 0
        else 500
    )
    console.print(
        f"[bold]Submitting SLURM recompile[/bold] for {output_dir} "
        f"({len(dataset_names)} dataset(s))"
    )

    tasks = build_recompile_tasks(
        output_dir=output_dir,
        dataset_names=dataset_names,
        include_dataset_column=include_dataset_column,
        overlay_alpha=overlay_alpha,
        shard_size=shard_size,
        attempt_id=attempt_id,
    )
    effective_metadata = (
        metadata_csv
        if metadata_csv is not None
        else resolve_metadata_snapshot_path(output_dir)
    )
    for task in tasks:
        if task.get("task_type") in {TASK_MEASUREMENTS, TASK_FINALIZE}:
            task[JobMetadataKey.METADATA_CSV] = (
                str(effective_metadata) if effective_metadata else None
            )

    finalizer_task_index: Optional[int] = None
    if tasks and tasks[-1].get("task_type") == TASK_FINALIZE:
        finalizer_task_index = len(tasks) - 1
        tasks[-1][JobMetadataKey.NO_QC] = no_qc
        tasks[-1]["slurm_generation"] = attempt_id

    has_measurement_tasks = any(
        task.get("task_type") == TASK_MEASUREMENTS for task in tasks
    )
    if not has_measurement_tasks:
        console.print(
            "[yellow]No measurement sources require SLURM recompile; "
            "running the safe local path.[/yellow]"
        )
        _handle_recompile(
            output_dir,
            metadata_csv,
            include_dataset_column,
            overlay_alpha,
            -1,
            no_qc=no_qc,
        )
        return _finished_run_exit(_run_failure_count(output_dir))

    console.print("[cyan]Querying SLURM array limits...[/cyan]")
    array_limit = get_slurm_array_limit()
    console.print(f"[green]SLURM array limit: {array_limit}[/green]")

    scripts = generate_recompile_slurm_scripts(
        tasks=tasks,
        output_dir=output_dir,
        slurm_args=slurm_args,
        array_limit=array_limit,
        attempt_id=attempt_id,
    )
    if not tasks or not scripts or finalizer_task_index is None:
        console.print(
            "[yellow]No recompile SLURM tasks/scripts were generated; "
            "running local recompile instead.[/yellow]"
        )
        _handle_recompile(
            output_dir,
            metadata_csv,
            include_dataset_column,
            overlay_alpha,
            -1,
            no_qc=no_qc,
        )
        return _finished_run_exit(_run_failure_count(output_dir))

    # No metadata-migration prologue any more: recompile does not rewrite
    # headers, so there is nothing to fan out and no afterok barrier to place
    # in front of the recompile array.
    flat_scripts: list[Path] = list(scripts)
    submission_args: dict[str, Any] = {
        "flat_chunk_scripts": flat_scripts,
        "output_dir": output_dir,
        "slurm_args": slurm_args,
        "console": console,
        "generation": attempt_id,
    }
    try:
        _initialize_recompile_slurm_attempt(output_dir, attempt_id)
    except Exception as exc:
        error_exit("Could not initialize SLURM recompile attempt", str(exc))
    try:
        submission = submit_slurm_script_chain(**submission_args)
    except Exception:
        from phenotypic._cli._cli_slurm_lifecycle import deactivate_generation

        deactivate_generation(output_dir, attempt_id)
        raise
    flat_scripts = submission.flat_scripts
    job_ids = submission.job_ids

    recompile_manifest_path = (
        recompile_attempt_dir(output_dir, attempt_id)
        / RECOMPILE_TASK_MANIFEST_JSON
    )
    job_metadata = {
        JobMetadataKey.START_TIME: datetime.now().isoformat(
            timespec="milliseconds"
        ),
        JobMetadataKey.EXECUTION_MODE: "slurm",
        JobMetadataKey.DATASETS: _build_recompile_job_metadata_datasets(
            output_dir,
            dataset_names,
            job_meta,
        ),
        JobMetadataKey.CHUNK_SCRIPTS: [str(script) for script in flat_scripts],
        JobMetadataKey.CHUNK_JOB_IDS: {"0": str(job_ids[0])},
        JobMetadataKey.INCLUDE_DATASET_COLUMN: include_dataset_column,
        JobMetadataKey.METADATA_CSV: str(metadata_csv)
        if metadata_csv
        else None,
        JobMetadataKey.INPUT_PATH: str(output_dir),
        "slurm_generation": attempt_id,
        "recompile": {
            "attempt_id": attempt_id,
            "task_manifest": str(recompile_manifest_path),
            "finalizer_task_index": finalizer_task_index,
            "metadata_migration": {
                # Retained as a key so a reader of older job metadata sees the
                # shape change rather than a silently missing field. Recompile
                # no longer migrates; `--mode migrate` does, locally.
                "external_metadata_fingerprint": (
                    file_fingerprint(metadata_csv)
                    if metadata_csv is not None and metadata_csv.is_file()
                    else None
                ),
            },
        },
    }
    metadata_path = prog_dir / JOB_METADATA_JSON
    metadata_path.write_text(
        json.dumps(job_metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    console.print(f"[green]Job metadata: {metadata_path}[/green]")

    if scripts:
        generate_dashboard(output_dir, execution_mode="slurm")
        console.print(
            f"[green]Dashboard: {dashboard_html_path(output_dir)}[/green]"
        )

    from phenotypic.sdk_ import slurm_logs_dir

    click.echo("\nRecompile jobs submitted. Monitor progress with:")
    click.echo(f"  Open: {dashboard_html_path(output_dir)}")
    click.echo("  squeue -u $USER --array")
    click.echo(
        f"  tail -f {slurm_logs_dir(output_dir) / 'recompile'}/*.log"
    )
    return RunExitCode.SUBMITTED


def _discover_recompile_dataset_names(
    output_dir: Path,
    job_meta: Optional[dict[str, Any]],
) -> list[str]:
    """Discover datasets using the local recompile precedence."""
    from phenotypic.sdk_ import DIR_MEASUREMENTS, DIR_ZARR

    results_dir = output_dir / DIR_RESULTS
    dataset_names: list[str] = []
    if results_dir.is_dir():
        # The ``hdf/`` disjunct retired with the rest of the HDF surface in
        # Phase 6, and it was unreachable before that: ``recompile`` is one of
        # the modes ``_refuse_unmigrated_output`` guards, so a bundle carrying
        # an unconverted ``.h5`` never reaches this function -- and one that
        # migrated (``keep_source=True`` by default) has a ``zarr/`` beside
        # its retained ``hdf/``, which the second disjunct already finds.
        dataset_names = sorted(
            d.name
            for d in results_dir.iterdir()
            if d.is_dir()
            and ((d / DIR_MEASUREMENTS).is_dir() or (d / DIR_ZARR).is_dir())
        )

    if not dataset_names and job_meta:
        dataset_names = sorted(
            (job_meta.get(JobMetadataKey.DATASETS, {}) or {}).keys()
        )

    return dataset_names


def _initialize_recompile_slurm_attempt(
    output_dir: Path, attempt_id: str
) -> None:
    """Refuse a live prior launch and publish a fresh lifecycle fence.

    A fence whose jobs have all ended is closed first, as on the forward path
    (``_retire_dead_fence``); one that may still own a job refuses, and so
    does one with no ledger row yet (review I4).
    """
    from phenotypic._cli._cli_slurm_lifecycle import (
        initialize_slurm_lifecycle,
        load_slurm_lifecycle,
    )

    _retire_dead_fence(output_dir, submitting=True)
    existing = load_slurm_lifecycle(output_dir)
    if existing is not None and existing.get("active") is True:
        previous = str(existing["generation"])
        raise RuntimeError(
            "Output has an active SLURM generation that may still own live "
            f"jobs: {previous}. Wait for it to finish or explicitly cancel "
            "that run before starting recompile."
        )
    initialize_slurm_lifecycle(
        output_dir, generation=attempt_id, mode="recompile"
    )


def _build_recompile_job_metadata_datasets(
    output_dir: Path,
    dataset_names: list[str],
    job_meta: Optional[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Build the normal nested ``job_metadata["datasets"]`` shape."""
    previous_datasets = (job_meta or {}).get(JobMetadataKey.DATASETS, {}) or {}
    datasets: dict[str, dict[str, Any]] = {}
    for dataset_name in dataset_names:
        images = _recompile_dataset_image_names(output_dir, dataset_name)
        if not images:
            previous = previous_datasets.get(dataset_name, {})
            if isinstance(previous, dict):
                previous_images = previous.get("images", [])
                if isinstance(previous_images, list):
                    images = [str(image) for image in previous_images]
        datasets[dataset_name] = {"total": len(images), "images": images}
    return datasets


def _recompile_dataset_image_names(
    output_dir: Path, dataset_name: str
) -> list[str]:
    """Infer image names from per-image measurement Parquets or stores."""
    from phenotypic.sdk_ import (
        DIR_MEASUREMENTS,
        DIR_ZARR,
        STORE_SUFFIX,
    )

    dataset_dir = output_dir / DIR_RESULTS / dataset_name
    meas_dir = dataset_dir / DIR_MEASUREMENTS
    if meas_dir.is_dir():
        parquet_stems = sorted(
            path.stem
            for path in meas_dir.glob("*.parquet")
            if not path.name.startswith("_")
        )
        if parquet_stems:
            return parquet_stems

    zarr_dir = dataset_dir / DIR_ZARR
    if zarr_dir.is_dir():
        # ``store_stem``, never ``Path.stem``: these names key the SLURM
        # recompile job metadata, and `<stem>.ome` would silently mismatch
        # every parquet and overlay the workers then look for.
        store_stems = sorted(
            store_stem(path)
            for path in zarr_dir.glob(f"*{STORE_SUFFIX}")
            if path.is_dir() and not path.name.startswith(".")
        )
        if store_stems:
            return store_stems

    # The legacy ``hdf/`` last resort retired in Phase 6 with the rest of the
    # HDF surface. It could not fire even before that: the two branches above
    # are checked first, and a bundle with neither parquets nor stores is an
    # unconverted one, which ``_refuse_unmigrated_output`` rejects before any
    # recompile discovery runs.
    return []


def _refuse_unrecoverable_recompile_authority(
    output_dir: Path, dataset_names: list[str]
) -> None:
    """Abort a local recompile rather than omit a measured store from it.

    **Reachability, not just presence.** This assertion used to live inside
    ``recompile_embedded_measurement_tables``, which was deleted with the
    per-store rewrite on 2026-09-11. Lifting the call out of a deleted
    function is not the same as preserving it: the old caller reached the
    assertion only on the arm where *some* authority exists, and returned 0
    without asserting on a tree that had none. Calling it unconditionally
    here would abort runs the previous release completed, which is a new
    failure dressed as a restoration. So the old control flow is reproduced,
    including the legacy-Parquet refusal that shared its other arm.

    **One narrowing, stated rather than hidden.** The old code had a third
    source of authority on the ``authorized is None`` arm --
    ``_standalone_marker_sources``, which discovered valid legacy
    ``image_complete/`` markers and, when it found any, made the assertion
    run. That function went with the rewrite (it had no other caller), so a
    marker-only legacy tree now takes the skip arm instead of the asserting
    one. The direction is the safe one -- fewer aborts, never more -- and
    such a tree is what ``SCHEMA_GATE_ARMED`` is due to refuse outright; but
    it is a real loss of loudness on that one shape and it is not an
    accident.

    The SLURM path asserts the same thing in ``build_recompile_tasks``, where
    it has its own ``accepted_sources``; this is the local half only.

    Args:
        output_dir: Existing run output root.
        dataset_names: Datasets discovered under ``results/``.

    Raises:
        RuntimeError: A measured store has no recoverable authority, or the
            tree still holds legacy external measurement Parquets.
    """
    from phenotypic._cli._cli_completion import authorized_measurement_sources
    from phenotypic._cli._cli_recompile_recovery import (
        assert_no_unrecoverable_measurement_authority,
        recoverable_recompile_measurement_sources,
    )

    authorized = authorized_measurement_sources(output_dir)
    recovery = recoverable_recompile_measurement_sources(
        output_dir, dataset_names
    )
    if authorized is None and not recovery:
        results = output_dir / DIR_RESULTS
        legacy = sorted(results.glob("*/measurements/*.parquet"))
        stores = sorted(results.glob(f"*/zarr/*{STORE_SUFFIX}"))
        if legacy and stores:
            raise RuntimeError(
                "Legacy external measurement Parquets require --mode migrate "
                "before recompile"
            )
        return
    assert_no_unrecoverable_measurement_authority(
        output_dir,
        dataset_names,
        set(authorized or {}) | set(recovery),
    )


def _handle_recompile(
    output_dir: Path,
    metadata_csv: Optional[Path],
    include_dataset_column: bool,
    overlay_alpha: float,
    n_jobs: int,
    no_qc: bool = False,
) -> None:
    """Recompile master measurements and dashboard from existing results.

    Auto-discovers datasets under ``output_dir/results``, re-aggregates
    marker-authorized embedded measurement tables into
    ``master_measurements.parquet``,
    regenerates any missing overlay PNGs from their image stores, rebuilds
    the progress manifest, and regenerates
    the HTML dashboard.

    Args:
        output_dir: Existing output directory containing ``results/``.
        metadata_csv: Optional path to an external metadata CSV for
            left-joining onto measurements.
        include_dataset_column: Whether to insert ``Metadata_Dataset``
            into measurements that lack it.
        overlay_alpha: Alpha used when re-rendering missing overlay
            PNGs from image stores.  Forwarded from the ``--overlay-alpha``
            CLI flag.
        n_jobs: Worker thread count for overlay regeneration.
            Forwarded from the ``--njobs`` CLI flag (``-1`` = all
            cores, ``1`` = single-threaded).
        no_qc: Forwarded from ``--no-qc`` to skip the QC compute step
            in finalize.
    """
    from rich.console import Console

    from phenotypic._cli._cli_output_manager import aggregate_measurements
    from phenotypic._cli._cli_utils import load_job_metadata
    from phenotypic._cli._dashboard import (
        regenerate_dashboard_artifacts,
    )

    console = Console()
    prog_dir = progress_dir(output_dir)
    job_meta = load_job_metadata(prog_dir)

    dataset_names = _discover_recompile_dataset_names(output_dir, job_meta)

    if not dataset_names:
        error_exit("No datasets found in output directory", str(output_dir))

    console.print(
        f"[bold]Recompiling[/bold] from {output_dir} "
        f"({len(dataset_names)} dataset(s))"
    )

    console.print("[cyan]Checking for missing overlays...")
    _regenerate_missing_overlays(output_dir, overlay_alpha, n_jobs)

    # No per-store rewrite here any more (user ruling, 2026-09-11).
    # `recompile_embedded_measurement_tables` re-joined the metadata snapshot
    # into every store's `tables/measurements/table.parquet`; since P7 Task 4
    # projects each table onto its own descriptor at read, that rewrite
    # changed nothing the master or the mirror could see. Recompile is
    # aggregate + finalize, and writes no store byte.
    #
    # **The authority abort stays, and it is called here rather than
    # inherited.** It used to run inside the deleted rewrite, so removing the
    # rewrite would have removed it from the local path as a side effect --
    # leaving a measured store with no recoverable authority silently absent
    # from the master instead of aborting the run by name. This is the local
    # half, at the same point in the sequence the rewrite occupied: after the
    # overlay pass, which can itself restore authority, and before anything
    # is aggregated.
    _refuse_unrecoverable_recompile_authority(output_dir, dataset_names)

    # **The snapshot fallback, resolved here and fed to the FINALIZER.** An
    # earlier draft of this change deleted it along with the rewrite, on the
    # reasoning that it was only ever consumed by the per-store join. That
    # was true and it was still a regression: pre-change the mirror carried
    # user metadata because the rewrite joined the snapshot into every store
    # table, so the master came out v1-shaped and the mirror inherited the
    # columns. With the master correctly un-joined, the ONE join is
    # `finalize_post_master_outputs` -> `join_metadata`, and that runs only
    # `if metadata_csv is not None` (`_cli_output_manager.py:1151`) -- it
    # resolves nothing itself. So a plain `--mode recompile` on a tree with a
    # snapshot silently produced a mirror with no metadata at all.
    #
    # The fallback was computing the right value and handing it to the wrong
    # consumer. `--metadata` still wins when given; otherwise the run's own
    # `deliverables/metadata.<ext>` snapshot is what finalization joins, which is what
    # makes a bare recompile reproduce the mirror the forward run published.
    #
    # The SLURM path already does exactly this, at `_handle_recompile_slurm`:
    # it resolves `effective_metadata` the same way and stamps it onto the
    # finalizer task, so that arm never had the hole.
    effective_metadata = (
        metadata_csv
        if metadata_csv is not None
        else resolve_metadata_snapshot_path(output_dir)
    )

    console.print("[cyan]Aggregating measurements...")
    master_path = aggregate_measurements(
        output_dir=output_dir,
        dataset_names=dataset_names,
        include_dataset_column=include_dataset_column,
        metadata_csv=effective_metadata,
        no_qc=no_qc,
    )
    if master_path:
        console.print(f"[green]Master measurements: {master_path}")
        from phenotypic._cli._cli_completion import (
            _all_accepted_images_succeeded,
            publish_run_completion_evidence,
        )

        if _all_accepted_images_succeeded(output_dir) is True:
            publish_run_completion_evidence(
                output_dir, execution_epoch="local"
            )
    else:
        console.print("[yellow]No measurements found for aggregation")

    console.print("[cyan]Rebuilding manifest...")
    prog_dir.mkdir(parents=True, exist_ok=True)

    from phenotypic._cli._cli_completion import manifest_completion_inventory

    # Sizing the manifest is completion accounting, and the basis it
    # counts on is the whole of what went wrong here -- see
    # `manifest_completion_inventory`, which owns that decision and is
    # tested on it. The inventory travels with the totals it produced:
    # `build_manifest` needs the names both to reconcile the totals and
    # to count completions when the event log is silent, which every
    # recompile's is.
    datasets_totals, dataset_inventory = manifest_completion_inventory(
        output_dir, dataset_names
    )

    regenerate_dashboard_artifacts(
        output_dir,
        job_meta,
        datasets_totals,
        dataset_inventory=dataset_inventory,
    )
    console.print("[green]Manifest + dashboard regenerated")
    console.print(f"[green]Dashboard: {dashboard_html_path(output_dir)}")

    console.print(f"\n[bold green]Recompilation complete: {output_dir}")


def _publish_process_pipeline_copy(pipeline_path: Path, output_dir: Path) -> Path:
    """Publish the process-only run's ``.phenotypic/pipeline.pht-pipe.json`` copy.

    Writes the ``--pipeline`` bytes under the new name, then removes an
    old-typed ``pipeline.json.pht-pipe`` sibling so one current file remains
    (spec A4). A plain ``pipeline.json`` is left for V1 readers.

    Args:
        pipeline_path: The ``--pipeline`` file to copy byte-for-byte.
        output_dir: The run's output root.

    Returns:
        The published path.
    """
    from phenotypic.sdk_ import phenotypic_cache_pipeline_candidates

    target, old_typed, _plain = phenotypic_cache_pipeline_candidates(output_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(Path(pipeline_path).read_bytes())
    old_typed.unlink(missing_ok=True)
    return target


def _seed_pipeline_config(
    pipeline_path: Path, output_dir: Path, *, content: bytes | None = None
) -> Optional[Path]:
    """Seed ``deliverables/pipeline.pht-pipe.json`` with the ``--pipeline`` bytes.

    Gives a run its canonical pipeline config from the moment it starts, where
    finalize, the analysis GUI and the QC recipe all look for it. Finalize
    later rewrites the file from the loaded pipeline, so the submitted bytes
    are kept only until then.

    Never replaces a config that is already there under any of its three
    names (:func:`~phenotypic.sdk_.pipeline_config_candidates`: canonical,
    old typed ``pipeline.json.pht-pipe``, or plain ``pipeline.json``),
    because on a resume it is the earlier run's, and it may carry QC edits
    the GUI wrote back into it. The existence check and the write share the
    publication lock every other writer of this file holds.

    Args:
        pipeline_path: Path to the source pipeline JSON file.
        output_dir: Run output root.
        content: Previously verified pipeline bytes, if available.

    Returns:
        Path to the seeded config, or ``None`` when one already existed.
    """
    target = pipeline_json_path(output_dir)
    with pipeline_publication_lock(target):
        if resolve_pipeline_config_path(output_dir).exists():
            return None
        atomic_write_bytes(
            target, content if content is not None else Path(pipeline_path).read_bytes()
        )
    return target


def _write_readme(
    config: ExecutionConfig,
    pipeline: Optional["ImagePipeline"],
    output_dir: Path,
    datasets: Sequence[Dataset],
) -> bool:
    """Write ``deliverables/README.md``, warning rather than raising.

    Args:
        config: The run's configuration.
        pipeline: The loaded pipeline, or ``None`` to load
            ``config.pipeline_json``.
        output_dir: Run output root.
        datasets: The run's full accepted inventory.

    Returns:
        Whether the README was written.
    """
    click.echo("Generating README documentation...")
    try:
        from phenotypic._cli._cli_readme_generator import READMEGenerator

        readme_pipeline = (
            pipeline
            if pipeline is not None
            else ImagePipeline.from_json(config.pipeline_json)
        )
        readme_path = READMEGenerator(config, readme_pipeline).generate(
            output_dir, list(datasets)
        )
    except Exception as e:
        logger.warning(f"Failed to generate README: {e}")
        click.echo(f"⚠ Warning: Could not generate README ({e})", err=True)
        return False
    click.echo(f"✓ README: {readme_path}")
    return True


def _echo_submitted_summary(
    title: str,
    total_images: int,
    details: Sequence[str],
    destination: str,
    *,
    status: Optional[str] = None,
) -> None:
    """Print the summary of a SLURM run, which returns at submission.

    The CLI has no count or success rate to print: the jobs have not finished.
    The strategy has already printed how to follow them ("Monitor progress
    with:"), so this points at those lines instead of repeating them.

    Args:
        title: The header, e.g. ``"PROCESSING SUBMITTED"``.
        total_images: Images the submission covers.
        details: Mode-specific lines printed after the status line.
        destination: The closing line naming where the outputs will appear.
        status: Replaces the default "Submitted: N image(s)" line, for a
            submission with no image work (a staged finalizer-only
            continuation).
    """
    if status is None:
        status = (
            f"Submitted: {total_images} image(s). The jobs have not "
            "finished, so nothing has been counted yet."
        )
    click.echo("\n" + "=" * 60)
    click.echo(title)
    click.echo("=" * 60)
    click.echo(status)
    for line in details:
        click.echo(line)
    click.echo('Follow the jobs with the "Monitor progress" commands above.')
    click.echo(f"\n{destination}")


def _format_duration(seconds: float) -> str:
    """Format duration as human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds / 60:.1f} min"
    else:
        return f"{seconds / 3600:.1f} hr"


if __name__ == "__main__":
    phenotypic_cli()
