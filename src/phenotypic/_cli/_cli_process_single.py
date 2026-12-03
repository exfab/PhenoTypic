"""
Single image processor for the PhenoTypic CLI.

This module provides a standalone CLI for processing individual images,
designed to be called by SLURM batch scripts for autonomous execution.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager
import json
import os
import sys
import logging
import click
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Dict, Any, Callable, Iterator, Mapping, Sequence, cast
from uuid import uuid4

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend

from phenotypic import Image, GridImage, ImagePipeline
from phenotypic._startup_perf import load_runtime_dependencies
from phenotypic._core._provenance import (
    continuing_provenance_application,
    initialize_cli_provenance,
    pipeline_source_identity,
    provenance_success_sink,
    resume_provenance_application,
    set_provenance_status,
    write_provenance_checkpoint,
)
from ._cli_output_manager import OutputManager
from ._cli_reference import (
    ReferencePin,
    ReferencePlanStaleError,
    worker_reference_context,
)
from ._cli_process_only import (
    process_only_output_path,
    process_single_apply_only_core,
    resolve_process_format,
)
from ._cli_completion import (
    image_data_artifact,
    image_measurement_artifact,
    publish_image_success,
)
from ._cli_update_state import (
    PROCESSING_GENERATION_ENV_VAR,
    SLURM_GENERATION_ENV_VAR,
    append_event,
    append_completion_event,
)
from ._cli_failure_tracker import (
    MEASURE_FAILURE_STAGE,
    PerImageScientificError,
    _normalized_input_relative_path,
    append_failure,
    append_terminal_failure,
    compute_work_id,
    file_sha256,
    input_sha256_for,
    image_reference_digest,
    processing_configuration_digest_from_values,
)
from ._cli_slurm_lifecycle import (
    SlurmGenerationInactiveError,
    assert_generation_active,
    generation_publication_guard,
    slurm_generation_inactive_cause,
)
from ._cli_staged_resume import (
    drop_stages_1_to_3_done,
    write_stage3_completion_marker,
)
from ._cli_embed_stage import pipeline_embedders
from ._cli_types import is_in_place_process, writes_process_store
from ._cli_utils import image_read_kwargs, input_read_settings, normalize_extension
from phenotypic.sdk_ import (
    CommitGuard,
    EnvVar,
    image_record_path,
    load_image_from_store,
    progress_dir,
    source_image_stem,
    store_stem,
    upstream_entries_for_input,
    zarr_store_path,
)
from phenotypic.sdk_.typing_ import (
    CliMode,
    ImageTypeName,
    ProcessFormat,
    ProcessOnlyLayer,
)

if TYPE_CHECKING:
    from phenotypic.abc_ import MeasureEmbedding

logger = logging.getLogger(__name__)

ActiveCheck = Callable[[], None]


def _check_active(active_check: ActiveCheck | None) -> None:
    if active_check is not None:
        active_check()


def _ordinary_slurm_active_check(output_dir: Path) -> ActiveCheck | None:
    """Resolve the ordinary worker lifecycle fence, or None when local."""
    generation = os.environ.get(SLURM_GENERATION_ENV_VAR)
    if not os.environ.get(EnvVar.SLURM_JOB_ID) or not generation:
        return None

    def _check() -> None:
        assert_generation_active(output_dir, generation)

    return _check


def _ordinary_slurm_commit_guard(output_dir: Path) -> CommitGuard | None:
    """Resolve the narrow ordinary-worker publication guard, or None locally."""
    generation = os.environ.get(SLURM_GENERATION_ENV_VAR)
    if not os.environ.get(EnvVar.SLURM_JOB_ID) or not generation:
        return None

    def _guard() -> AbstractContextManager[None]:
        return generation_publication_guard(output_dir, generation)

    return _guard


def _authoritative_lifecycle_epoch() -> str:
    """Return the epoch fencing authoritative per-image publication."""
    if os.environ.get(EnvVar.SLURM_JOB_ID):
        return os.environ.get(SLURM_GENERATION_ENV_VAR, "slurm-unfenced")
    return os.environ.get(PROCESSING_GENERATION_ENV_VAR, "local-unfenced")


def _worker_work_identity(
    *,
    pipeline: Path,
    image: Path,
    input_root: Path | None,
    dataset_name: str,
    image_type: str,
    nrows: int | None,
    ncols: int | None,
    bit_depth: int | None,
    detect_mode: str,
    layer: str | None,
    ext: str,
    process_format: str,
    include_dataset_column: bool,
    overlay_alpha: float,
    save_overlays: bool,
    drop_originals: bool = False,
    mode: str,
    reference_digest: str | None = None,
    in_place: bool = False,
) -> tuple[str, str]:
    """Calculate the same work identity used by top-level selection.

    ``reference_digest`` is the image's entry in the run's reference manifest
    (``image_reference_digest``), read once by the caller so the identity and
    the context the apply runs in are pinned to the same plan. ``in_place``
    marks an in-place process run (#281 spec E7): its input digest leaves out
    the bytes the run writes, and its configuration digest says so.
    """
    relative_path = _normalized_input_relative_path(
        input_root, image
    ).as_posix()
    return (
        compute_work_id(
            dataset=dataset_name,
            relative_image_path=relative_path,
            input_sha256=input_sha256_for(image, in_place=in_place),
            pipeline_fingerprint=file_sha256(pipeline),
            processing_config_digest=processing_configuration_digest_from_values(
                image_type=image_type,
                nrows=nrows,
                ncols=ncols,
                bit_depth=bit_depth,
                detect_mode=detect_mode,
                process_only_layer=layer if mode == "process" else None,
                ext=normalize_extension(ext, ".tiff"),
                # Mirrors the `process_only_layer` line directly above, so
                # the two stay consistent: outside process mode the digest
                # drops both, and a stray format can never reach it.
                process_format=(
                    process_format if mode == "process" else "tiff"
                ),
                include_dataset_column=include_dataset_column,
                overlay_alpha=overlay_alpha,
                save_overlays=save_overlays,
                drop_originals=drop_originals,
                in_place=in_place,
            ),
            mode=mode,
            reference_digest=reference_digest,
        ),
        relative_path,
    )


def process_single_image_core(
    pipeline_path: Path,
    image_path: Path,
    output_dir: Path,
    dataset_name: str,
    image_type: ImageTypeName,
    read_kwargs: Dict[str, Any],
    output_manager: OutputManager,
    cli_nrows: Optional[int] = None,
    cli_ncols: Optional[int] = None,
    drop_originals: bool = False,
    pipeline_identity: Mapping[str, str] | None = None,
    work_id: str | None = None,
    active_check: ActiveCheck | None = None,
    commit_guard: CommitGuard | None = None,
    reference_pin: ReferencePin | None = None,
    input_root: Path | None = None,
    defer_embeddings: bool = False,
) -> bool:
    """
    Core processing logic for a single image.

    Args:
        pipeline_path: Path to pipeline JSON file
        image_path: Path to input image
        output_dir: Base output directory
        dataset_name: Dataset name for this image
        image_type: "Image" or "GridImage"
        read_kwargs: Kwargs for imread (bit_depth, detect_mode). Should NOT
            include ``nrows``/``ncols`` — those are resolved here from the CLI
            override (``cli_nrows``/``cli_ncols``) and the pipeline preset.
        output_manager: OutputManager instance
        cli_nrows: Explicit CLI ``--nrows`` override, or ``None`` if not passed.
        cli_ncols: Explicit CLI ``--ncols`` override, or ``None`` if not passed.
        drop_originals: Skip decoded-source retention when true.
        pipeline_identity: Original user pipeline source identity when
            ``pipeline_path`` is an immutable worker snapshot.
        active_check: Optional lifecycle ownership assertion for SLURM workers.
        commit_guard: Optional narrow lifecycle guard around each canonical
            filesystem commit point.
        reference_pin: The reference digest ``work_id`` was computed from;
            the apply refuses a manifest that has since re-planned the image.
        input_root: The run's ``--input``. When *image_path* is a PhenoTypic
            store with table runs, the result store records them as its
            ``tables.upstream``, with ``source`` relative to this root
            (#281 spec D8). ``None`` records the input's name.
        defer_embeddings: The run's ``defers_embeddings`` (#282): this core
            is the run's Stage 3 and Stage 4 embeds. It first drops the
            image's old ``stages.stage3`` and its Stage-4 signals
            (``drop_stages_1_to_3_done``), so a crash anywhere inside it
            leaves an image that is not done; it then skips ``embed()``,
            saves the store with no embeddings, and after the copy-out
            writes ``stages.stage3``. The caller publishes **no** record:
            Stage 4 does, after its embeddings commit.

    Returns:
        True if successful. This function always returns True on success;
        failures are communicated by raising exceptions rather than returning False.

    Raises:
        Exception: Any exception from pipeline loading, image reading, or processing
            will propagate to the caller. The caller is responsible for catching
            exceptions and handling failures appropriately.
    """
    image_stem = source_image_stem(image_path)
    store = zarr_store_path(output_dir, dataset_name, image_stem)
    image: Image | GridImage | None = None
    checkpoint_ready = False
    pipeline = None
    if defer_embeddings:
        from ._cli_staged_orchestration import load_staged_pipeline

        pipeline = load_staged_pipeline(
            pipeline_path, (pipeline_identity or {}).get("sha256")
        )
        # Before the first write: from here until the final stages.stage3,
        # the image is not done (#282 P4 T2, plan re-review Minor).
        _check_active(active_check)
        drop_stages_1_to_3_done(
            output_dir, dataset_name, image_stem, commit_guard=commit_guard
        )

    def _write_checkpoint(
        updated: Image, *, journal_only: bool = False
    ) -> None:
        _check_active(active_check)
        write_provenance_checkpoint(
            store,
            updated,
            journal_only=journal_only,
            work_id=work_id,
            commit_guard=commit_guard,
        )

    def _mark_failed_checkpoint() -> None:
        if image is None or not checkpoint_ready:
            return
        try:
            _check_active(active_check)
            set_provenance_status(image, "failed")
            write_provenance_checkpoint(
                store, image, commit_guard=commit_guard
            )
        except SlurmGenerationInactiveError:
            return
        except Exception:
            logger.exception(
                "Failed to mark provenance checkpoint failed: %s", store
            )

    try:
        # Load, decode, and run the configured scientific computation. Output
        # publication intentionally occurs after this boundary.
        if pipeline is None:
            pipeline = ImagePipeline.from_json(pipeline_path)
        image_cls = GridImage if image_type == "GridImage" else Image

        read_kwargs = image_read_kwargs(
            read_kwargs,
            image_type=image_type,
            cli_nrows=cli_nrows,
            cli_ncols=cli_ncols,
            pipeline=pipeline,
        )
        detect_mode = read_kwargs.pop("detect_mode", "gray")
        image = image_cls.imread(image_path, **read_kwargs)
        # The input's table runs, referenced rather than copied (spec D8).
        upstream = upstream_entries_for_input(image_path, input_root)
        resolved_pipeline_identity = (
            getattr(pipeline, "_provenance_pipeline", None)
            or pipeline_source_identity(pipeline_path)
            if pipeline_identity is None
            else pipeline_identity
        )
        resumed = False
        checkpoint_root = store / "zarr.json"
        if checkpoint_root.is_file():
            checkpoint_payload = json.loads(
                checkpoint_root.read_text(encoding="utf-8")
            )
            checkpoint_block = checkpoint_payload.get("attributes", {}).get(
                "phenotypic", {}
            )
            checkpoint_journal = checkpoint_block.get("provenance")
            if isinstance(checkpoint_journal, dict):
                resumed = resume_provenance_application(
                    image,
                    checkpoint_journal,
                    kind="full",
                    input_filename=image_path.name,
                    pipeline_identity=resolved_pipeline_identity,
                    expected_work_id=work_id,
                    checkpoint_work_id=checkpoint_block.get("work_id"),
                )
        if not resumed:
            initialize_cli_provenance(
                image,
                pipeline_path,
                kind="full",
                input_filename=image_path.name,
                pipeline_identity=resolved_pipeline_identity,
            )
        if drop_originals:
            _write_checkpoint(image, journal_only=True)
        else:
            _check_active(active_check)
            image._retain_original()
            saved_store = output_manager.save_image_store(
                image,
                dataset_name,
                image_stem,
                work_id=work_id,
                commit_guard=commit_guard,
                upstream=upstream,
            )
            if saved_store is None:
                raise RuntimeError(
                    f"Initial image checkpoint failed for {dataset_name}/{image_stem}"
                )
        checkpoint_ready = True
        if detect_mode != "gray":
            image.set_detect_mode(detect_mode)
        with continuing_provenance_application(image), provenance_success_sink(
            _write_checkpoint
        ), worker_reference_context(output_dir, dataset_name, pin=reference_pin):
            measurements = pipeline.apply_and_measure(
                image, inplace=True, apply_post=False
            )
            # Beside measure(), never inside it: the embedding tables go into
            # the same run folder as the measurements (#281 spec E2). Under
            # deferral Stage 4 writes them into that folder.
            embeddings = None if defer_embeddings else pipeline.embed(image)
        if output_manager.save_overlays:
            _check_active(active_check)
            output_manager.save_overlay(
                image,
                dataset_name,
                image_stem,
                commit_guard=commit_guard,
            )
        from phenotypic.plotting._pipeline import PlotCoordinator
        from phenotypic.plotting._pipeline._store_figures import (
            build_image_figures,
            name_figure_run,
        )
        from phenotypic.sdk_ import plots_dir

        _check_active(active_check)
        run = name_figure_run(
            pipeline.get_plots(),
            image,
            initiation=output_manager.run_initiation,
            pipeline_sha256=resolved_pipeline_identity["sha256"],
            plots_base=plots_dir(output_dir),
            dataset=dataset_name,
            image_stem=image_stem,
        )
        figures = (
            build_image_figures(pipeline, image, run=run) if run is not None else None
        )
        _check_active(active_check)
        set_provenance_status(image, "complete")
        saved_store = output_manager.save_image_store(
            image,
            dataset_name,
            image_stem,
            work_id=work_id,
            commit_guard=commit_guard,
            measurements=measurements,
            figures=figures,
            upstream=upstream,
            embeddings=embeddings,
        )
        if saved_store is None:
            raise RuntimeError(
                f"Final image store publication failed for {dataset_name}/{image_stem}"
            )
        # After promotion, before the completion record: a crash between the
        # two re-runs the image, so deliverables never lag a certified store.
        _check_active(active_check)
        PlotCoordinator(pipeline, output_dir, commit_guard=commit_guard).publish_store_figures(
            saved_store,
            run_id=figures.run.run_id if figures is not None else None,
            dataset=dataset_name,
            image_stem=image_stem,
        )
        if defer_embeddings:
            # The core's last write: Stages 1-3 are done (stages_1_to_3_done),
            # and the record is Stage 4's to publish.
            _check_active(active_check)
            write_stage3_completion_marker(
                output_dir,
                dataset_name,
                image_path.name,
                image_stem,
                commit_guard=commit_guard,
            )
    except SlurmGenerationInactiveError:
        raise
    except (MemoryError, ReferencePlanStaleError):
        # A stale reference plan is not this image's fault: never terminal.
        _mark_failed_checkpoint()
        raise
    except Exception as exc:
        inactive = slurm_generation_inactive_cause(exc)
        if inactive is not None:
            raise inactive
        _mark_failed_checkpoint()
        raise PerImageScientificError("full", exc) from exc

    return True


class MeasurePipelineChangedError(RuntimeError):
    """The measure pipeline file no longer hashes to the sha this pass recorded (#282 P6 review M6).

    Not a per-image outcome: the file was edited after submission (or after
    a local measure began), so this pass's measure core and its Stage 4
    would name different run folders. It propagates unwrapped through
    :func:`measure_scientific_boundary`, so nothing is journalled and the
    image stays unfinished; restore the file, or start a new pass with it.
    """


@contextmanager
def measure_scientific_boundary() -> Iterator[None]:
    """Make a ``--mode measure`` re-measure's failure a terminal scientific one.

    The worker-side twin of the boundary :func:`process_single_image_core`
    draws around a forward image: a failure inside it becomes a
    :class:`PerImageScientificError` with stage
    :data:`MEASURE_FAILURE_STAGE`, which both measure workers journal as a
    terminal record under the image's measure work id (#281 P2 C11d, spec
    C3). Before #281 measure mode journalled nothing, so neither
    ``phenotypic-wait`` nor ``metrics.json`` could see a SLURM re-measure
    fail. It wraps the call rather than living in
    :func:`process_single_store_measure_core`, whose callers rely on the
    original exception propagating.

    As in the forward core, an inactive SLURM generation, ``MemoryError`` and
    a stale reference plan propagate unwrapped: none of them is the image's
    own outcome. So does :class:`MeasurePipelineChangedError`.

    Raises:
        PerImageScientificError: Wrapping any other exception.
    """
    try:
        yield
    except (
        SlurmGenerationInactiveError,
        MemoryError,
        ReferencePlanStaleError,
        MeasurePipelineChangedError,
    ):
        raise
    except Exception as exc:
        inactive = slurm_generation_inactive_cause(exc)
        if inactive is not None:
            raise inactive
        raise PerImageScientificError(MEASURE_FAILURE_STAGE, exc) from exc


def measure_embedding_carry(
    store: Path,
    record_path: Path,
    embedders: "Sequence[MeasureEmbedding]",
    *,
    output_dir: Path,
    pipeline_sha256: str | None,
) -> list[tuple[str, str]]:
    """The ``(run_id, key)`` pairs a deferring measure core carries forward (#282 U8).

    For each of the measure pipeline's embedders, with ``key =
    payload_key()`` and ``params = _params_sha256()``, the first run whose
    entry under ``key`` has ``producer.params_sha256 == params`` **and reads**
    (``read_embedding_entry``: the file present, its sha256 matching, the
    entry not stale; P6 review I2):

    1. the measure pipeline's own run folder (``owned_table_run_id`` for
       *pipeline_sha256*), when the store has one;
    2. otherwise the run the image's record last certified
       (:func:`~phenotypic._cli._cli_recompile_recovery.certified_table_run`).
       Its entry is as valid as one of the own run's, because a measure
       write writes no objmap;
    3. otherwise none: there is nothing comparable to keep, and the new run
       folder has no table under ``key`` until Stage 4 writes one.

    An entry a reader would refuse is never carried. Its only purpose is a
    valid fallback should Stage 4 fail, and an unreadable one is none: a
    missing folder made the store transaction raise, so the image could
    never be re-embedded (the documented remedy for an unreadable
    embedding, parent E5), and a missing file carried a dangling entry that
    a failed Stage 4 would then certify. **The cost** is one read of each
    candidate's embedding table per image (hashed once, then parsed);
    embedding tables are small beside the store.

    Args:
        store: The image's promoted store.
        record_path: The image's per-image record.
        embedders: The measure pipeline's in-scope embedders.
        output_dir: Run output root (the record's artifact paths are
            relative to it).
        pipeline_sha256: The measure pipeline file's sha256.

    Returns:
        One pair per embedder that has a comparable entry, in *embedders*
        order.
    """
    from phenotypic.sdk_ import ngff_
    from phenotypic.sdk_._embedding_tables import (
        EmbeddingTableUnreadableError,
        read_embedding_entry,
    )
    from phenotypic.sdk_._table_runs import (
        EMBEDDINGS_KEY,
        list_table_runs,
        owned_table_run_id,
    )

    from ._cli_recompile_recovery import certified_table_run

    try:
        block = ngff_.read_phenotypic_attributes(Path(store))
        runs = {run.run_id: run for run in list_table_runs(Path(store))}
    except (OSError, KeyError, ValueError):
        return []
    candidates = []
    own = owned_table_run_id(block, pipeline_sha256=pipeline_sha256)
    if own is not None and own in runs:
        candidates.append(runs[own])
    certified = (
        certified_table_run(Path(output_dir), Path(record_path))
        if Path(record_path).is_file()
        else None
    )
    if certified is not None and certified.run_id != own:
        candidates.append(certified)
    pairs: list[tuple[str, str]] = []
    for embedder in embedders:
        key, params = embedder.payload_key(), embedder._params_sha256()
        for run in candidates:
            entries = run.descriptor.get(EMBEDDINGS_KEY)
            entry = entries.get(key) if isinstance(entries, Mapping) else None
            producer = entry.get("producer") if isinstance(entry, Mapping) else None
            if not (isinstance(producer, Mapping) and producer.get("params_sha256") == params):
                continue
            try:
                read_embedding_entry(Path(store), key, entry)
            except (EmbeddingTableUnreadableError, OSError) as exc:
                logger.warning(
                    "Not carrying %s's %s embedding from run %s: %s",
                    Path(store).name, key, run.run_id, exc,
                )
                continue
            pairs.append((run.run_id, key))
            break
    return pairs


def process_single_store_measure_core(
    pipeline_path: Path,
    store_path: Path,
    output_dir: Path,
    dataset_name: str,
    image_type: ImageTypeName,
    output_manager: OutputManager,
    commit_guard: CommitGuard | None = None,
    defer_embeddings: bool = False,
    expected_pipeline_sha256: str | None = None,
) -> bool:
    """Rerun pipeline.measure() on an already-processed OME-Zarr store.

    Loads ``store_path`` as :class:`Image` or :class:`GridImage` — dispatched
    from the store's own ``phenotypic.image_class``, with ``image_type`` as the
    fallback for a block that carries none — runs
    :meth:`ImagePipeline.measure` and :meth:`ImagePipeline.embed` only (no
    apply / no detection), and rewrites the pipeline's run folder: its
    measurement table and its embedding tables. Does not regenerate overlays or pixel arrays.

    Args:
        pipeline_path: Path to pipeline JSON file.
        store_path: Path to an existing ``*.ome.zarr`` store produced by a
            prior forward run.
        output_dir: Base output directory used for plots and marker refresh.
        dataset_name: Dataset name for measurement output.
        image_type: ``"Image"`` or ``"GridImage"`` — the fallback used when the
            store's ``phenotypic`` block carries no ``image_class``.
        output_manager: :class:`OutputManager` for writing the parquet.
        commit_guard: Publication guard, checked at each commit point.
        defer_embeddings: ``--embed-stage gpu`` (#282 P6, U8): skip
            ``pipeline.embed``, carry the image's comparable embeddings
            forward into the run folder (:func:`measure_embedding_carry`),
            and leave the record's republish to the republish-mode Stage 4,
            which re-embeds and then republishes it. The record therefore
            does not certify the store this call leaves.
        expected_pipeline_sha256: The pass's one recorded sha256 of the
            measure pipeline (#282 P6 review M6): the CLI's
            ``pipeline_identity`` locally, the submitter's on SLURM. When
            given, a pipeline file that no longer hashes to it raises
            :class:`MeasurePipelineChangedError` before anything is
            written, so the core never writes a folder its Stage 4 would
            not name.

    Returns:
        ``True`` on success. Exceptions propagate to the caller, which is
        responsible for logging/handling them — mirroring
        :func:`process_single_image_core`.

    Raises:
        Exception: Any exception from pipeline loading, store loading, or
            measurement will propagate.
    """
    # Load pipeline. Its digest names the run folder this call writes, so it
    # is checked against the pass's recorded one before anything is read.
    from ._cli_staged_orchestration import StagedPipelineChangedError, load_staged_pipeline

    try:
        pipeline = load_staged_pipeline(pipeline_path, expected_pipeline_sha256)
    except StagedPipelineChangedError as exc:
        raise MeasurePipelineChangedError(str(exc)) from exc
    pipeline_sha256 = (getattr(pipeline, "_provenance_pipeline", None) or {}).get("sha256")

    # Dispatch on the store's recorded image_class so a GridImage rehydrates
    # with its grid state intact; ``image_type`` is only the fallback.
    image = load_image_from_store(store_path, fallback=image_type)

    # Measurement only — no apply / detection. apply_post=False matches
    # the forward path so store re-measure parquets are also post-free.
    measurements = pipeline.measure(image, apply_post=False)
    # The run folder's entry describes this write whole, so the embeddings
    # must be passed or the same-pipeline rewrite drops them (review OQ5,
    # #281 spec E2). The store's own objmap is what they are bound to. Under
    # deferral Stage 4 computes them; the comparable old ones are carried
    # meanwhile (U8), so a Stage-4 failure leaves them and a valid record.
    embeddings = None if defer_embeddings else pipeline.embed(image)

    # ``store_stem``, never ``Path.stem``: ``.ome.zarr`` is a double suffix,
    # so ``.stem`` would name the parquet ``<stem>.ome.parquet`` and key the
    # plot binding on ``<stem>.ome`` — plausible-looking wrong names that
    # nothing raises on.
    stem = store_stem(store_path)

    from phenotypic.plotting._pipeline import PlotCoordinator
    from phenotypic.plotting._pipeline._store_figures import (
        build_image_figures,
        name_figure_run,
    )
    from phenotypic.sdk_ import plots_dir
    from phenotypic.sdk_._image_figures import (
        latest_run_date,
        read_image_figures_descriptor,
    )

    # Built BEFORE the table replace so the figures ride the same root-last
    # transaction: a run folder and the table it sits beside come from the
    # same pipeline (spec §3 "Measure mode semantics", §1a). The store's
    # journal names the run that WROTE it, so this run's pipeline digest is
    # read from the file it runs. A store that already has a folder for this
    # pipeline gets it reused (the latest one), so its measurer figures are
    # overwritten and its §3a figures kept (spec §1a, revision 14). The
    # folder's date is then that run's; otherwise it is this call's. The
    # run entry's timestamp and pid are always this call's.
    run = name_figure_run(
        pipeline.get_plots(),
        image,
        initiation=output_manager.run_initiation,
        date=latest_run_date(read_image_figures_descriptor(store_path), pipeline_sha256),
        pipeline_sha256=pipeline_sha256,
        plots_base=plots_dir(output_dir),
        dataset=dataset_name,
        image_stem=stem,
    )
    figures = (
        build_image_figures(pipeline, image, run=run, keep_from=store_path)
        if run is not None
        else None
    )

    # Publish the authoritative tables inside the existing store, through a
    # root-last store transaction. There is no same-directory fast path: it
    # rewrote a promoted store's Parquet without refreshing the root, so the
    # per-image proof went on certifying content that had changed underneath
    # it (CAN-3).
    # The run folder is the one THIS pipeline file owns (spec D6): the same
    # pipeline replaces its folder, another adds one beside it. The record
    # must declare the table returned here -- not `journal_table_run`'s,
    # since measure mode opens no journal application, so the journal still
    # names the forward run's pipeline.
    measurement_table = output_manager.replace_image_store_measurements(
        store_path,
        measurements,
        dataset_name,
        pipeline_sha256=pipeline_sha256,
        commit_guard=commit_guard,
        figures=figures,
        embeddings=embeddings,
        carry_embeddings=(
            measure_embedding_carry(
                store_path,
                image_record_path(output_dir, dataset_name, stem),
                [embedder for _key, embedder in pipeline_embedders(pipeline)],
                output_dir=output_dir,
                pipeline_sha256=pipeline_sha256,
            )
            if defer_embeddings
            else ()
        ),
    )
    PlotCoordinator(pipeline, output_dir, commit_guard=commit_guard).publish_store_figures(
        store_path,
        run_id=figures.run.run_id if figures is not None else None,
        dataset=dataset_name,
        image_stem=stem,
    )

    # Marker refresh is the final successful per-image publication. If any
    # earlier table or plot work raises, the old marker remains stale against
    # the new table/root and therefore cannot authorize a partial update.
    # THE RECORD, not `image_complete/` (P3 Task 2). This probe used to name
    # the legacy marker, and after D1's clean break that file does not exist
    # on a forward tree -- so `is_file()` was False, the re-publish was
    # SKIPPED with no exception and no log, and this function still returned
    # True. A `--mode measure` that changed the table's descriptor rewrote
    # the store root, leaving the record's store descriptor stale, and the
    # image read as unprocessed after successfully re-measuring.
    #
    # It falsifies `_cli/CLAUDE.md`'s "no store write outlives the
    # publication that certifies it", which is load-bearing for the
    # root-only fingerprint argument. Found by regenerating the plan's own
    # marker-consumer table, which names every module that reads this
    # surface and did not name this one.
    # **Ask whether this image was PUBLISHED, not whether the file exists.**
    # The path repoint was right; the predicate that came with it was not.
    # `image_completion_marker_path(...).is_file()` was true only after a full
    # `publish_image_success`, so the payload was guaranteed complete. The
    # record file is different: `record_stage` creates it too, so a
    # **partial** record -- `stages` and identity, no `artifacts` -- also
    # satisfies `.is_file()`, and `_republish_table_marker` then does
    # `marker["work_id"]` unconditionally and raises `KeyError` where this
    # path used to skip cleanly.
    #
    # Partial records are a normal product of the staged engine, not a
    # corruption case: `_cli_staged_slurm_worker` guards its publish with
    # `if item.work_id:` while its `write_stage3_completion_marker` is
    # unconditional, `_cli_staged_workers` writes stage 3 in its
    # `work_id is None` branch, and `migrate_legacy_stage3_markers` writes
    # stage-3 entries with no publish at all on the ordinary resume path.
    #
    # Non-empty `artifacts` is the property that makes the payload
    # republishable, and it is the same clause `record_rejection` calls
    # CAN-23 -- a record with no artifacts certifies nothing.
    from phenotypic.sdk_._image_record import read_image_record

    if defer_embeddings:
        # Stage 4 republishes the record once it has re-embedded (U8); a
        # republish here would certify a root Stage 4 then rewrites.
        return True
    record_path = image_record_path(output_dir, dataset_name, stem)
    record = read_image_record(output_dir, dataset_name, stem)
    artifacts = record.get("artifacts") if record is not None else None
    if isinstance(artifacts, dict) and artifacts:
        from ._cli_recompile_tables import _republish_table_marker

        # Stamp THIS worker's SLURM generation, not the record's. The record
        # carries the epoch of the run that first published it, and
        # `publish_image_success` refuses any epoch other than the live
        # fence's -- so re-measuring a finished SLURM run failed every image
        # with "stale SLURM lifecycle" after its table was already replaced.
        # Mirrors the recompile worker's `lifecycle_epoch=slurm_generation`.
        # Locally there is no fence, and the record's epoch is kept.
        slurm_generation = (
            os.environ.get(SLURM_GENERATION_ENV_VAR)
            if os.environ.get(EnvVar.SLURM_JOB_ID)
            else None
        )
        _republish_table_marker(
            output_dir,
            record_path,
            commit_guard=commit_guard,
            lifecycle_epoch=slurm_generation or None,
            measurements=measurement_table,
        )

    return True


@click.command()
@click.option(
    "--pipeline",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="Path to pipeline config file",
)
@click.option(
    "--image",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="Path to input image",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    required=True,
    help="Base output directory",
)
@click.option(
    "--dataset-name",
    required=True,
    help="Dataset name (subdirectory name or '_root')",
)
@click.option(
    "--image-type",
    type=click.Choice(["Image", "GridImage"]),
    default="GridImage",
    help="Image class to use",
)
@click.option(
    "--nrows",
    type=int,
    default=None,
    help="Number of grid rows (for GridImage). Overrides any pipeline-level "
    "preset; falls back to the pipeline preset or 8 when omitted.",
)
@click.option(
    "--ncols",
    type=int,
    default=None,
    help="Number of grid columns (for GridImage). Overrides any pipeline-level "
    "preset; falls back to the pipeline preset or 12 when omitted.",
)
@click.option(
    "--bit-depth", type=int, default=None, help="Bit depth (8 or 16)"
)
@click.option(
    "--detect-mode",
    type=click.Choice(["gray", "red", "green", "blue"]),
    default="gray",
    help="Color channel for detection matrix",
)
@click.option(
    "--ext",
    default="tiff",
    help="File extension for rgb, gray, detect_mat layers",
)
@click.option(
    "--overlay-alpha",
    type=float,
    default=0.3,
    help="Alpha transparency for label overlay (0.0-1.0)",
)
@click.option(
    "--dataset-column/--no-dataset-column",
    "include_dataset_column",
    default=True,
    help="Include the Metadata_Dataset column in measurements "
    "(included by default; --no-dataset-column excludes it)",
)
@click.option(
    "--event-log",
    type=click.Path(path_type=Path),
    default=None,
    help="Path to event log file (for status updates)",
)
@click.option(
    "--mode",
    type=click.Choice(["full", "measure", "process"]),
    default="full",
    show_default=True,
    help="Per-image worker mode.",
)
@click.option(
    "--save-overlays/--no-save-overlays",
    default=True,
    help="Save a PNG overlay per image (default: on). Ignored in measure mode.",
)
@click.option(
    "--layer",
    "layer",
    type=click.Choice(["rgb", "gray", "detect_mat", "objmap"]),
    default=None,
    help="Layer exported by --mode process.",
)
@click.option(
    "--process-format",
    "process_format",
    type=click.Choice(["tiff", "zarr"]),
    default=None,
    help=(
        "Output format for --mode process. Default: zarr for rgb/gray (a "
        "single-series OME-Zarr store), tiff for detect_mat (float TIFF) and "
        "objmap (a 16-bit raw-label PNG)."
    ),
)
@click.option(
    "--input-root",
    type=click.Path(path_type=Path),
    default=None,
    help="Root of the input tree, used to compute the mirrored output path "
    "in process mode.",
)
@click.option(
    "--durable-writes/--no-durable-writes",
    "durable_writes",
    default=None,
    help=(
        "fsync each image store before promoting it. Unset auto-detects SLURM "
        "in THIS process, which is why the submitter only needs to emit the "
        "flag when it was given explicitly."
    ),
)
@click.option(
    "--drop-originals",
    is_flag=True,
    help="Do not retain decoded source pixels in full-forward image stores.",
)
@click.option("--provenance-pipeline-source-path", default=None, hidden=True)
@click.option("--provenance-pipeline-sha256", default=None, hidden=True)
@click.option("--expected-work-id", default=None, hidden=True)
@click.option("--expected-input-sha256", default=None, hidden=True)
@click.option("--expected-pipeline-sha256", default=None, hidden=True)
@click.option("--attempt-id", default=None, hidden=True)
def main(
    pipeline: Path,
    image: Path,
    output_dir: Path,
    dataset_name: str,
    image_type: str,
    nrows: Optional[int],
    ncols: Optional[int],
    bit_depth: Optional[int],
    detect_mode: str,
    ext: str,
    overlay_alpha: float,
    include_dataset_column: bool,
    event_log: Optional[Path],
    mode: str,
    save_overlays: bool,
    layer: Optional[str],
    process_format: Optional[str],
    input_root: Optional[Path],
    durable_writes: Optional[bool],
    drop_originals: bool,
    provenance_pipeline_source_path: Optional[str],
    provenance_pipeline_sha256: Optional[str],
    expected_work_id: Optional[str],
    expected_input_sha256: Optional[str],
    expected_pipeline_sha256: Optional[str],
    attempt_id: Optional[str],
):
    """
    Process a single image with PhenoTypic pipeline.

    This is designed to be called by SLURM batch scripts for autonomous
    execution. It processes one image and logs completion to event log.
    """
    load_runtime_dependencies()
    attempt_id = attempt_id or uuid4().hex
    active_check = _ordinary_slurm_active_check(output_dir)
    commit_guard = _ordinary_slurm_commit_guard(output_dir)
    try:
        cli_mode = cast(CliMode, mode)
        # The run's initial CLI call (figures spec §1a) is read back from what
        # the submitter recorded before it launched any worker; it never
        # travels on the command line. Measure mode keeps no processing state
        # -- the state present is an earlier run's -- so its SLURM submitter
        # records the call in the job metadata instead.
        from ._cli_state_management import (
            metadata_run_initiation,
            recorded_run_initiation,
        )

        run_initiation = (
            metadata_run_initiation(output_dir)
            if cli_mode == "measure"
            else recorded_run_initiation(output_dir)
        )
        if drop_originals and cli_mode != "full":
            raise click.UsageError(
                f"--drop-originals is not accepted with --mode {cli_mode}"
            )
        measure_only = cli_mode == "measure"
        process_only_layer: Optional[ProcessOnlyLayer] = None
        resolved_process_format: ProcessFormat = "tiff"
        if cli_mode == "process":
            if layer is None:
                raise click.UsageError("--mode process requires --layer")
            process_only_layer = cast(ProcessOnlyLayer, layer)
            resolved_process_format = resolve_process_format(
                process_only_layer,
                cast("ProcessFormat | None", process_format),
            )
        else:
            if layer is not None:
                raise click.UsageError(
                    "--layer can only be used with --mode process"
                )
            if process_format is not None:
                raise click.UsageError(
                    "--process-format can only be used with --mode process"
                )

        provenance_identity_values = (
            provenance_pipeline_source_path,
            provenance_pipeline_sha256,
        )
        if any(value is not None for value in provenance_identity_values):
            if not all(
                value is not None for value in provenance_identity_values
            ):
                raise click.UsageError(
                    "Incomplete provenance pipeline identity"
                )
            pipeline_identity = {
                "source_path": cast(str, provenance_pipeline_source_path),
                "sha256": cast(str, provenance_pipeline_sha256),
            }
        else:
            pipeline_identity = None

        # One identity per image, computed before any apply and reused by the
        # identity check, the context pin and the success or failure record.
        # Every forward startup rewrites the reference manifest, so a
        # recomputation after the apply could name a plan the apply never
        # used, and certify the output under it (review F1).
        reference_digest = image_reference_digest(
            output_dir, dataset_name, image, mode
        )
        reference_pin = ReferencePin(source_image_stem(image), reference_digest)
        # --output equal to --input (#281 spec E7): the identity leaves out
        # the bytes the run writes, and the core writes into the input store.
        in_place = is_in_place_process(
            input_root=input_root,
            output_dir=output_dir,
            process=writes_process_store(
                process_only_layer, resolved_process_format
            ),
        )

        def _identity() -> tuple[str, str]:
            return _worker_work_identity(
                pipeline=pipeline,
                image=image,
                input_root=input_root,
                dataset_name=dataset_name,
                image_type=image_type,
                nrows=nrows,
                ncols=ncols,
                bit_depth=bit_depth,
                detect_mode=detect_mode,
                layer=layer,
                ext=ext,
                process_format=resolved_process_format,
                include_dataset_column=include_dataset_column,
                overlay_alpha=overlay_alpha,
                save_overlays=save_overlays,
                drop_originals=drop_originals,
                mode=mode,
                reference_digest=reference_digest,
                in_place=in_place,
            )

        work_identity = None if measure_only else _identity()

        expected_identity = (
            expected_work_id,
            expected_input_sha256,
            expected_pipeline_sha256,
        )
        if any(value is not None for value in expected_identity):
            if not all(value for value in expected_identity):
                raise RuntimeError("Incomplete immutable SLURM task identity")
            if input_sha256_for(image, in_place=in_place) != expected_input_sha256:
                raise RuntimeError(
                    "Input changed after SLURM worklist creation"
                )
            if file_sha256(pipeline) != expected_pipeline_sha256:
                raise RuntimeError(
                    "Pipeline changed after SLURM worklist creation"
                )
            actual_work_id, _ = work_identity or _identity()
            if actual_work_id != expected_work_id:
                raise RuntimeError(
                    "SLURM task work identity does not match worklist "
                    f"(expected {expected_work_id}, computed {actual_work_id}); "
                    "the worker's processing configuration differs from the "
                    "one selection digested"
                )

        # Process-only (apply-only) mode: run pipeline.apply() and export one
        # layer, mirroring the input tree. No measurement / aggregation output.
        if process_only_layer is not None:
            if input_root is None:
                raise click.UsageError("--mode process requires --input-root")
            process_only_read_kwargs = input_read_settings(bit_depth, detect_mode)
            if event_log is not None:
                append_event(
                    event_log=event_log,
                    dataset=dataset_name,
                    image=image.name,
                    status="started",
                    slurm_job_id=os.environ.get(EnvVar.SLURM_JOB_ID, ""),
                    slurm_array_task_id=os.environ.get(
                        EnvVar.SLURM_ARRAY_TASK_ID, ""
                    ),
                    attempt_id=attempt_id,
                    work_id=expected_work_id or "",
                )
            click.echo(
                f"Processing (apply-only, {process_only_layer}"
                f"{', in place' if in_place else ''}) {image.name}..."
            )
            if in_place:
                from ._cli_process_in_place import process_in_place_core

                process_in_place_core(
                    pipeline,
                    image,
                    input_root,
                    layer=process_only_layer,
                    read_kwargs=process_only_read_kwargs,
                    image_type=image_type,  # type: ignore[arg-type]
                    cli_nrows=nrows,
                    cli_ncols=ncols,
                    commit_guard=commit_guard,
                    run_initiation=run_initiation,
                    dataset_name=dataset_name,
                    reference_pin=reference_pin,
                )
            else:
                process_single_apply_only_core(
                    pipeline_path=pipeline,
                    image_path=image,
                    input_root=input_root,
                    output_dir=output_dir,
                    image_type=image_type,  # type: ignore[arg-type]
                    layer=process_only_layer,  # type: ignore[arg-type]
                    read_kwargs=process_only_read_kwargs,
                    cli_nrows=nrows,
                    cli_ncols=ncols,
                    commit_guard=commit_guard,
                    process_format=resolved_process_format,
                    run_initiation=run_initiation,
                    dataset_name=dataset_name,
                    reference_pin=reference_pin,
                )
            assert work_identity is not None
            work_id, relative_path = work_identity
            publish_image_success(
                output_dir,
                work_id=work_id,
                dataset=dataset_name,
                relative_image_path=relative_path,
                image_stem=source_image_stem(image),
                mode="process",
                attempt_id=attempt_id,
                lifecycle_epoch=_authoritative_lifecycle_epoch(),
                artifacts={
                    "process_output": process_only_output_path(
                        output_dir,
                        image,
                        input_root,
                        process_only_layer,
                        fmt=resolved_process_format,
                        in_place=in_place,
                    )
                },
                commit_guard=commit_guard,
            )
            if event_log is not None:
                append_completion_event(
                    event_log=event_log,
                    dataset=dataset_name,
                    image=image.name,
                    status="completed",
                    error_msg="",
                    commit_guard=commit_guard,
                )
            click.echo(f"✓ Successfully processed {image.name}")
            sys.exit(0)

        # Validate extension (used for overlay / legacy call sites)
        try:
            ext_normalized = normalize_extension(ext, ".tiff")
        except click.BadParameter as e:
            logger.error(f"Invalid extension parameter: {e}")
            click.echo(f"Error: {e}", err=True)
            sys.exit(1)

        # Log "started" event (with SLURM env vars when available)
        if event_log is not None:
            append_event(
                event_log=event_log,
                dataset=dataset_name,
                image=image.name,
                status="started",
                slurm_job_id=os.environ.get(EnvVar.SLURM_JOB_ID, ""),
                slurm_array_task_id=os.environ.get(
                    EnvVar.SLURM_ARRAY_TASK_ID, ""
                ),
                attempt_id=attempt_id,
                work_id=expected_work_id or "",
            )

        if measure_only:
            # Measure-only mode: --image points to an existing OME-Zarr store.
            # The store's own ``phenotypic.image_class`` decides the class;
            # ``--image-type`` is only the fallback for a block that carries
            # none. The dispatch lives in ``load_image_from_store``, which the
            # measure core calls, so there is nothing to pre-resolve here --
            # the previous hand-rolled h5py probe is gone with the HDF.
            # Measure mode never writes overlays regardless of the flag.
            output_manager = OutputManager.from_config(
                base_dir=output_dir,
                ext=ext_normalized,
                include_dataset_column=include_dataset_column,
                overlay_alpha=overlay_alpha,
                save_overlays=False,
                durable_writes=durable_writes,
                run_initiation=run_initiation,
            )

            click.echo(f"Measuring {image.name} (store rerun)...")
            # Journalled below under the measure work id `_identity()` gives
            # (mode "measure") and this generation, which `phenotypic-wait`
            # and the measure finalizer's metrics.json count.
            with measure_scientific_boundary():
                process_single_store_measure_core(
                    pipeline_path=pipeline,
                    store_path=image,
                    output_dir=output_dir,
                    dataset_name=dataset_name,
                    image_type=cast(ImageTypeName, image_type),
                    output_manager=output_manager,
                    commit_guard=commit_guard,
                )
        else:
            # Forward run: prepare read kwargs and dispatch to the detection path.
            read_kwargs = input_read_settings(bit_depth, detect_mode)

            output_manager = OutputManager.from_config(
                base_dir=output_dir,
                ext=ext_normalized,
                include_dataset_column=include_dataset_column,
                overlay_alpha=overlay_alpha,
                save_overlays=save_overlays,
                durable_writes=durable_writes,
                run_initiation=run_initiation,
            )

            click.echo(f"Processing {image.name}...")
            assert work_identity is not None
            work_id, relative_path = work_identity
            process_single_image_core(
                pipeline_path=pipeline,
                image_path=image,
                output_dir=output_dir,
                dataset_name=dataset_name,
                image_type=image_type,  # type: ignore[arg-type]
                read_kwargs=read_kwargs,
                output_manager=output_manager,
                cli_nrows=nrows,
                cli_ncols=ncols,
                drop_originals=drop_originals,
                pipeline_identity=pipeline_identity,
                work_id=work_id,
                active_check=active_check,
                commit_guard=commit_guard,
                reference_pin=reference_pin,
                input_root=input_root,
            )
            # The same resolver the local strategy and the staged SLURM
            # worker use. It is what keeps this site from certifying a `.h5`
            # that `process_single_image_core` no longer writes -- and
            # `publish_image_success` resolves every artifact strict=True, so
            # naming a dead file is a FileNotFoundError, not a stale marker.
            data_key, data_path = image_data_artifact(
                output_dir,
                output_manager,
                dataset_name,
                source_image_stem(image),
            )
            artifacts = {
                "measurements": image_measurement_artifact(
                    output_dir, dataset_name, source_image_stem(image)
                ),
                data_key: data_path,
            }
            if save_overlays:
                artifacts["overlay"] = output_manager.get_output_path(
                    dataset_name, "overlays", source_image_stem(image)
                )
            publish_image_success(
                output_dir,
                work_id=work_id,
                dataset=dataset_name,
                relative_image_path=relative_path,
                image_stem=source_image_stem(image),
                mode="full",
                attempt_id=attempt_id,
                lifecycle_epoch=_authoritative_lifecycle_epoch(),
                artifacts=artifacts,
                commit_guard=commit_guard,
            )

        # Log completion if event log provided
        if event_log is not None:
            append_completion_event(
                event_log=event_log,
                dataset=dataset_name,
                image=image.name,
                status="completed",
                error_msg="",
                commit_guard=commit_guard,
            )

        click.echo(f"✓ Successfully processed {image.name}")
        sys.exit(0)

    except Exception as e:
        if (inactive := slurm_generation_inactive_cause(e)) is not None:
            raise inactive
        error_msg = f"{type(e).__name__}: {str(e)}"
        tb = traceback.format_exc()

        if isinstance(e, PerImageScientificError):
            try:
                lifecycle_epoch = _authoritative_lifecycle_epoch()
                work_id, relative_path = work_identity or _identity()
                committed = append_terminal_failure(
                    output_dir,
                    work_id=work_id,
                    dataset=dataset_name,
                    relative_image_path=relative_path,
                    failed_stage=e.stage,
                    exception=e.cause,
                    attempt_id=attempt_id,
                    lifecycle_epoch=lifecycle_epoch,
                    traceback=tb,
                    slurm_job_id=os.environ.get(EnvVar.SLURM_JOB_ID, ""),
                    commit_guard=commit_guard,
                    measure_pass=(
                        ("slurm" if commit_guard is not None else "local")
                        if e.stage == MEASURE_FAILURE_STAGE
                        else None
                    ),
                )
                if not committed:
                    logger.warning(
                        "Scientific failure remains pending because its "
                        "terminal record was not committed"
                    )
            except (OSError, RuntimeError, ValueError) as publication_error:
                inactive = slurm_generation_inactive_cause(publication_error)
                if inactive is not None:
                    raise inactive
                logger.warning(
                    "Scientific failure remains pending because its work "
                    "identity could not be committed",
                    exc_info=True,
                )

        click.echo(f"✗ Failed to process {image.name}: {error_msg}", err=True)
        click.echo(f"Traceback:\n{tb}", err=True)

        # Log failure if event log provided
        if event_log is not None:
            try:
                append_completion_event(
                    event_log=event_log,
                    dataset=dataset_name,
                    image=image.name,
                    status="failed",
                    error_msg=error_msg,
                    commit_guard=commit_guard,
                )
            except Exception as publication_error:
                inactive = slurm_generation_inactive_cause(publication_error)
                if inactive is not None:
                    raise inactive
                logger.warning("Failed to write event log", exc_info=True)

        # Write structured failure record
        try:
            prog_dir = progress_dir(output_dir)
            slurm_job_id = os.environ.get(EnvVar.SLURM_JOB_ID, "")
            slurm_task_id = os.environ.get(EnvVar.SLURM_ARRAY_TASK_ID, "")
            full_slurm_id = (
                f"{slurm_job_id}_{slurm_task_id}"
                if slurm_job_id and slurm_task_id
                else slurm_job_id
            )
            append_failure(
                prog_dir,
                dataset=dataset_name,
                image=image.name,
                error_type=type(e).__name__,
                error_message=str(e),
                traceback=tb,
                slurm_job_id=full_slurm_id,
                commit_guard=commit_guard,
            )
        except Exception as publication_error:
            inactive = slurm_generation_inactive_cause(publication_error)
            if inactive is not None:
                raise inactive
            logger.warning("Failed to write failure record", exc_info=True)

        sys.exit(1)


if __name__ == "__main__":
    main()
