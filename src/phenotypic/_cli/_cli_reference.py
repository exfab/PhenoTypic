"""Reference metadata for CLI runs: plan once at startup, read in every worker.

The main process resolves every input image's references (the run preflight
calls the same planner without hashing). Startup writes the result to
``.phenotypic/reference_manifest.json``; each worker core enters
:func:`worker_reference_context` around its apply call, so no worker needs a
new argument and SLURM workers need nothing but the run root.

This module imports only the standard library at module level.
"""

from __future__ import annotations

import functools
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Iterator, NoReturn, Sequence

if TYPE_CHECKING:  # pragma: no cover
    from phenotypic import ImagePipeline, ReferenceContext

    from ._cli_preflight import RunMode
    from ._cli_types import Dataset, ExecutionConfig

#: 2 adds ``reference_files`` (each planned file's SHA-256). A version-1
#: manifest still loads; with no planned file digests, every reference file
#: its workers load is refused as stale, and the same command re-plans.
MANIFEST_SCHEMA_VERSION = 2
#: The digest of an image the manifest does not know (it arrived after
#: startup). An image whose planning *failed* gets ``"unplanned:<reason>"``
#: instead (:func:`_unplanned_digest`). Neither is hex, so neither ever equals
#: a planned image's digest.
UNPLANNED_DIGEST = "unplanned"


class ReferencePlanStaleError(RuntimeError):
    """The run's reference plan changed under a worker; the image is not at fault.

    Raised when the table's bytes no longer match the manifest, or when the
    manifest's digest for an image no longer matches the one its work-id was
    computed from (a later invocation re-planned it). Deliberately not a
    ``ReferenceContextError``: every apply site lets it through rather than
    wrapping it as a per-image scientific failure, so no terminal record is
    written and the next run simply re-attempts the image.
    """


@dataclass(frozen=True)
class ReferencePin:
    """The reference digest an image's work-id was computed from.

    Handed to :func:`worker_reference_context` so the context and the work-id
    the result is published under always describe the same plan.

    Attributes:
        image_stem: The image's ``source_image_stem``.
        digest: Its digest at identity time (``None`` without a manifest).
    """

    image_stem: str
    digest: str | None


def _unplanned_digest(reason: str, values: dict[str, str] | None = None) -> str:
    """``"unplanned:<reason>"``, plus the looked-up values when there are any.

    A changed reason, or a changed value for the same reason (a blank renamed
    from one missing file to another), changes the work-id, so a terminal
    failure recorded for the old cause never pins the image (review F4).
    """
    from phenotypic.sdk_._digests import canonical_digest

    marker = f"{UNPLANNED_DIGEST}:{reason}"
    return f"{marker}:{canonical_digest(values)}" if values else marker


@dataclass(frozen=True)
class ReferencePlan:
    """Every input image's reference resolution, classified.

    Attributes:
        total_images: Input images planned, across every dataset.
        unmatched: ``"<dataset>/<stem>"`` labels with no table row.
        ambiguous: Labels whose rows are empty or disagree for a column.
        unresolved: Labels naming a reference image that matches no single
            file in the dataset's input directory, or a file path that is not
            an existing image.
        images_by_dataset: ``{dataset: {name as written: absolute path}}``.
        digests: ``{dataset: {stem: digest}}``; empty without hashing.
        unplanned: ``{dataset: {stem: "unplanned:<reason>[:<values digest>]"}}``
            for every image in the three failure lists.
        file_digests: ``{absolute path: sha256}`` of every reference file the
            digests were computed from; empty without hashing. Workers refuse
            a file whose bytes no longer match.

    An image naming itself as its reference (the reference plate) is planned
    like any other: its own file is its blank, and it subtracts to nothing.
    """

    total_images: int
    unmatched: tuple[str, ...]
    ambiguous: tuple[str, ...]
    unresolved: tuple[str, ...]
    images_by_dataset: dict[str, dict[str, str]]
    digests: dict[str, dict[str, str]]
    unplanned: dict[str, dict[str, str]]
    file_digests: dict[str, str] = field(default_factory=dict)


def _union(groups: Iterable[tuple[str, ...]]) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for columns in groups:
        for column in columns:
            seen.setdefault(column, None)
    return tuple(seen)


def plan_references(
    context: "ReferenceContext",
    pipeline: "ImagePipeline",
    datasets: Sequence["Dataset"],
    *,
    hash_images: bool,
    operations: Sequence[Any] | None = None,
) -> ReferencePlan:
    """Resolve every input image's reference values and reference images.

    Args:
        context: The run's reference table (dataset and root are set per dataset).
        pipeline: The run's pipeline; its ``reference_columns()`` decide what
            is looked up and which values are resolved to files.
        datasets: The scanned inputs.
        hash_images: Hash reference-image files for the per-image digests.
            The preflight passes ``False`` (headers-only contract); startup
            passes ``True``.
        operations: The reference-metadata operations the run executes, when
            narrower than the whole pipeline (the preflight passes those
            :func:`~._cli_preflight.operations_in_scope` keeps). ``None``
            plans for every one in *pipeline*.

    Returns:
        The classified plan. An image appears in at most one failure list.

    Raises:
        ReferenceTableError: A planned column is not in the table.
    """
    from phenotypic._core import _reference_context
    from phenotypic._core._reference_context import (
        ReferenceImageError,
        ReferenceLookupError,
    )
    from phenotypic.sdk_._digests import canonical_digest
    from phenotypic.sdk_._io_constants import source_image_stem

    if operations is None:
        value_columns = _union(pipeline.reference_columns().values())
        image_columns = set(
            _union(pipeline.reference_columns(images_only=True).values())
        )
    else:
        value_columns = _union(op._ref_columns() for op in operations)
        image_columns = set(_union(op._ref_image_columns() for op in operations))
    unmatched: list[str] = []
    ambiguous: list[str] = []
    unresolved: list[str] = []
    images_by_dataset: dict[str, dict[str, str]] = {}
    digests: dict[str, dict[str, str]] = {}
    unplanned: dict[str, dict[str, str]] = {}
    sha_cache: dict[str, str] = {}
    total = 0
    for dataset in datasets:
        scoped = context.narrow(dataset=dataset.name, image_root=dataset.input_dir)
        resolved = images_by_dataset.setdefault(dataset.name, {})
        dataset_digests = digests.setdefault(dataset.name, {})
        dataset_unplanned = unplanned.setdefault(dataset.name, {})
        for image_path in dataset.images:
            total += 1
            # The name Image.imread gives this input ("x.ome.zarr" -> "x").
            stem = source_image_stem(Path(image_path))
            label = f"{dataset.name}/{stem}"
            try:
                values = scoped.lookup(stem, value_columns)
            except ReferenceLookupError as exc:
                reason = "unmatched" if exc.reason == "unmatched" else "ambiguous"
                (unmatched if reason == "unmatched" else ambiguous).append(label)
                dataset_unplanned[stem] = _unplanned_digest(reason)
                continue
            image_shas: dict[str, str] = {}
            failed = False
            for column in value_columns:
                if column not in image_columns:
                    continue
                # A name or path that is the image's own file is no special
                # case: the reference plate is planned with itself as its blank.
                name = values[column]
                try:
                    target = scoped.resolve_image(name)
                except ReferenceImageError:
                    failed = True
                    break
                if not isinstance(target, Path):
                    # An in-memory ``images`` entry (never the CLI's): no file
                    # to record or hash.
                    continue
                key = str(target.resolve())
                resolved[name] = key
                if hash_images:
                    if key not in sha_cache:
                        # Looked up on the module so a test can prove the
                        # preflight path never reaches it.
                        sha_cache[key] = _reference_context.reference_file_digest(
                            Path(key)
                        )
                    image_shas[name] = sha_cache[key]
            if failed:
                unresolved.append(label)
                dataset_unplanned[stem] = _unplanned_digest("unresolved", values)
                continue
            if hash_images:
                dataset_digests[stem] = canonical_digest(
                    {"values": values, "images": image_shas}
                )
    return ReferencePlan(
        total_images=total,
        unmatched=tuple(unmatched),
        ambiguous=tuple(ambiguous),
        unresolved=tuple(unresolved),
        images_by_dataset=images_by_dataset,
        digests=digests,
        unplanned=unplanned,
        file_digests=sha_cache,
    )


def reference_operations_with_paths(
    pipeline: "ImagePipeline", mode: "RunMode"
) -> list[tuple[tuple[str, ...], Any]]:
    """``(path, operation)`` for each operation a run in *mode* executes that
    reads at least one reference column, in depth-first order."""
    from phenotypic.abc_._ref_metadata import RefMetadata

    from ._cli_preflight import operations_run_in_mode

    return [
        (path, operation)
        for path, operation in operations_run_in_mode(pipeline, mode)
        if isinstance(operation, RefMetadata) and operation._ref_columns()
    ]


def reference_operations_in_scope(
    pipeline: "ImagePipeline", mode: "RunMode"
) -> list[Any]:
    """The reference-metadata operations a run in *mode* executes.

    The preflight's mode walk (:func:`~._cli_preflight.operations_run_in_mode`),
    kept to operations that read at least one column: a ``SubtractBlank``
    inside a measurer that needs objects never runs in ``process`` mode,
    which skips such measurers, so a process run never needs the column it
    reads. One inside a ``meas`` entry process mode runs (an embedder that
    needs no objects, #281 spec E4) is in scope there too.
    """
    return [op for _, op in reference_operations_with_paths(pipeline, mode)]


def reference_operation_paths(pipeline: "ImagePipeline", mode: "RunMode") -> list[str]:
    """Tree paths (``/``-joined) of :func:`reference_operations_in_scope`."""
    return ["/".join(path) for path, _ in reference_operations_with_paths(pipeline, mode)]


def refuse_measuring_reference_pipeline(paths: Sequence[str]) -> NoReturn:
    """Refuse ``--mode measure`` for a pipeline whose measurers read reference metadata.

    Measure mode plans no references and never touches the run's manifest
    (it may run beside live forward workers), and its work-ids carry no
    reference digest, so there is no plan such an operation could read. A
    refusal up front, un-skippable, is cheaper and truer than every image
    failing one at a time (user decision, 2026-10-06).

    The CLI raises it in its read-only half; the run console's launch plan
    shows its message as a Run blocker (#283 PB2), so the two say the same.

    Args:
        paths: The tree paths of :func:`reference_operation_paths` in
            ``measure`` mode.

    Raises:
        click.UsageError: Always, naming every such operation.
    """
    import click

    raise click.UsageError(
        "--mode measure cannot re-measure a pipeline that reads reference "
        f"metadata ({', '.join(paths)}); re-measuring reference pipelines is "
        "not supported. Run --mode full instead."
    )


def publish_reference_inputs(
    config: "ExecutionConfig", datasets: Sequence["Dataset"], output_dir: Path
) -> None:
    """Snapshot the table (process mode) and publish the run's reference manifest.

    Must run before the invocation computes any work-id, because work-ids read
    the manifest's per-image digests. Removes a stale manifest when the
    operations this mode runs read no reference metadata. Measure mode returns
    without touching the manifest: it applies no operation, and may run beside
    live forward workers that read it.

    In process mode the manifest names the snapshot, never the user's file,
    and ``config.metadata_csv`` is left as given: the run identity and the
    processing state digest it exactly as before this feature.

    Raises:
        ReferenceTableError: The pipeline reads reference metadata and the run
            has no table, or the table lacks a planned column.
    """
    from phenotypic import ImagePipeline
    from phenotypic._core._reference_context import ReferenceContext, ReferenceTableError

    from ._cli_preflight import run_mode_of

    if config.measure_only:
        return
    pipeline = ImagePipeline.from_json(config.pipeline_json)
    operations = reference_operations_in_scope(pipeline, run_mode_of(config))
    if not operations:
        remove_reference_manifest(output_dir)
        return
    if config.process_only_layer is not None:
        table_path = snapshot_reference_metadata(output_dir, config.metadata_csv)
    else:
        table_path = resolve_reference_table_path(config, output_dir)
    if table_path is None:
        raise ReferenceTableError(
            "The pipeline reads reference metadata but the run has no table; pass --metadata"
        )
    context = ReferenceContext(table_path)
    plan = plan_references(
        context, pipeline, datasets, hash_images=True, operations=operations
    )
    write_reference_manifest(
        output_dir,
        plan=plan,
        table_path=table_path,
        table_sha256=context.table_sha256 or "",
        read_kwargs=input_read_kwargs(config),
    )


def resolve_reference_table_path(
    config: "ExecutionConfig", output_dir: Path | None
) -> Path | None:
    """The table a run's reference ops read: ``--metadata``, else the run's snapshot.

    Measure mode applies no operation and so reads no table. Full mode falls
    back to ``deliverables/metadata.<ext>``, process mode to
    ``.phenotypic/reference_metadata.<ext>``, whichever suffix the run's
    snapshot kept (spec B5).
    """
    if config.measure_only:
        return None
    if config.metadata_csv is not None:
        return Path(config.metadata_csv)
    if output_dir is None:
        return None
    return reference_table_snapshot_path(
        output_dir, process_mode=config.process_only_layer is not None
    )


def reference_table_snapshot_path(
    output_dir: Path, *, process_mode: bool
) -> Path | None:
    """The snapshot a run without ``--metadata`` falls back to, or ``None``.

    Full mode: ``deliverables/metadata.<ext>``; process mode:
    ``.phenotypic/reference_metadata.<ext>``. Either suffix is found (spec
    B5); ``None`` means the run has no snapshot.

    Raises:
        ValueError: Both a ``.csv`` and a ``.tsv`` snapshot exist.
    """
    from phenotypic.sdk_._io_constants import (
        resolve_metadata_snapshot_path,
        resolve_reference_metadata_snapshot_path,
    )

    if process_mode:
        return resolve_reference_metadata_snapshot_path(output_dir)
    return resolve_metadata_snapshot_path(output_dir)


def input_read_kwargs(config: "ExecutionConfig") -> dict[str, Any]:
    """``Image.imread`` kwargs for reference images: the inputs' reader settings."""
    return {"bit_depth": config.bit_depth} if config.bit_depth else {}


def metadata_csv_payload(source: Path) -> bytes:
    """The bytes of a ``--metadata`` table, validated as the table the run snapshots.

    One rule for the CLI's read-only refusal and the process-mode snapshot, so
    a table the refusal accepts cannot fail at snapshot time, after
    ``--overwrite`` has deleted the output (code review #3). ``--metadata`` is
    a ``.csv`` or ``.tsv`` table in every mode (spec B4) -- the measurement
    join reads one, and the snapshot keeps its suffix -- although a notebook
    ``ReferenceContext`` also reads ``.parquet``.

    Args:
        source: The ``--metadata`` path.

    Returns:
        The file's bytes.

    Raises:
        ValueError: The suffix is neither ``.csv`` nor ``.tsv``, or pandas
            cannot parse the bytes with that suffix's delimiter (it refuses an
            unterminated quote that Polars reads as a header, as
            ``phenotypicCLI._snapshot_metadata_csv`` notes).
    """
    import io

    import pandas as pd

    from phenotypic.sdk_ import delimiter_for

    path = Path(source)
    try:
        separator = delimiter_for(path)
    except ValueError:
        raise ValueError(
            f"--metadata must be a .csv or .tsv table, got {path.name!r}; export "
            f"the table as CSV or TSV (the run snapshots it byte for byte)"
        ) from None
    payload = path.read_bytes()
    try:
        pd.read_csv(io.BytesIO(payload), sep=separator)
    except ValueError as exc:  # ParserError, EmptyDataError, UnicodeDecodeError
        raise ValueError(
            f"--metadata {path.name!r} is not a readable {path.suffix.lower()[1:].upper()}: {exc}"
        ) from exc
    return payload


def remove_other_suffix_snapshot(destination: Path) -> None:
    """Unlink *destination*'s sibling under the other input-table suffix.

    A run keeps exactly one snapshot (``metadata.csv`` **or**
    ``metadata.tsv``; likewise ``reference_metadata.*``), and the resolvers
    refuse a directory holding both. Both snapshot writers call this when the
    user's ``--metadata`` changes suffix, which replaces the snapshot exactly
    as a same-suffix table with new bytes always has -- and only **after**
    *destination* is published and verified (spec B5), so a failure leaves two
    snapshots, never none.

    Args:
        destination: The snapshot already written and verified.
    """
    from phenotypic.sdk_ import INPUT_TABLE_SUFFIXES

    for suffix in INPUT_TABLE_SUFFIXES - {destination.suffix}:
        sibling = destination.with_suffix(suffix)
        if sibling.is_file():
            sibling.unlink()


def snapshot_reference_metadata(output_dir: Path, source: Path | None) -> Path | None:
    """Byte-copy *source* to the process-mode snapshot; reuse it when *source* is None.

    The snapshot keeps *source*'s suffix (spec B5):
    ``.phenotypic/reference_metadata.csv`` or ``.tsv``. A run that switches
    suffix replaces the snapshot rather than adding a second one: the new
    snapshot is published and verified **first** and the old suffix's file
    removed after, so a crash in between leaves two snapshots (a loud refusal
    from every resolver; re-passing ``--metadata`` heals it) and never none.

    Args:
        output_dir: The run's ``--output``.
        source: The ``--metadata`` table, or ``None`` on a continuation.

    Returns:
        The snapshot, or ``None`` when there is no source and no snapshot.

    Raises:
        ValueError: *source* is not a table this snapshot accepts
            (:func:`metadata_csv_payload`); an existing snapshot is left
            untouched.
    """
    from phenotypic.sdk_._atomic_io import atomic_write_bytes
    from phenotypic.sdk_._io_constants import (
        reference_snapshot_path,
        resolve_reference_metadata_snapshot_path,
    )

    if source is None:
        return resolve_reference_metadata_snapshot_path(output_dir)
    payload = metadata_csv_payload(source)
    destination = reference_snapshot_path(output_dir, Path(source).suffix)
    if destination.is_file() and destination.read_bytes() == payload:
        remove_other_suffix_snapshot(destination)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(destination, payload)
    if destination.read_bytes() != payload:
        raise OSError(f"Reference metadata snapshot verification failed: {destination}")
    remove_other_suffix_snapshot(destination)
    return destination


def write_reference_manifest(
    output_dir: Path,
    *,
    plan: ReferencePlan,
    table_path: Path,
    table_sha256: str,
    read_kwargs: dict[str, Any],
) -> Path:
    """Atomically publish the run's reference manifest."""
    from phenotypic.sdk_._atomic_io import atomic_write_json
    from phenotypic.sdk_._io_constants import reference_manifest_path

    path = reference_manifest_path(output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    datasets = {
        name: {
            "images": plan.images_by_dataset.get(name, {}),
            # An image whose planning failed is pinned to why (review F4).
            "digests": {**plan.unplanned.get(name, {}), **plan.digests.get(name, {})},
        }
        for name in sorted(
            set(plan.images_by_dataset) | set(plan.digests) | set(plan.unplanned)
        )
    }
    atomic_write_json(
        path,
        {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "table": str(Path(table_path).resolve()),
            "table_sha256": table_sha256,
            "read_kwargs": read_kwargs,
            # The bytes each image's digest names: a worker refuses a file
            # re-exported since (code review #1).
            "reference_files": dict(sorted(plan.file_digests.items())),
            "datasets": datasets,
        },
    )
    _MANIFEST_CACHE.pop(str(path), None)
    return path


#: Parsed manifests keyed by path, stamped with ``(st_ino, st_mtime_ns,
#: st_size)``. A 34,500-image manifest is ~3 MB and parses in ~19 ms (review
#: M2 probe), and work-ids are computed per image in several startup passes
#: and per image in every worker -- re-parsing each time would cost minutes
#: per pass. The inode is in the stamp because every publication is an atomic
#: replace (a new file): a re-plan that changes a blank name to one of the
#: same length keeps the size, and two writes inside one timestamp tick keep
#: the mtime.
_MANIFEST_CACHE: dict[str, tuple[tuple[int, int, int], dict]] = {}


def _parse_manifest(text: str) -> dict:
    return json.loads(text)


def read_reference_manifest(output_dir: Path) -> dict | None:
    """The run's reference manifest, or ``None`` when the run needs none."""
    from phenotypic.sdk_._io_constants import reference_manifest_path

    path = reference_manifest_path(output_dir)
    try:
        stat = os.stat(path)
    except FileNotFoundError:
        _MANIFEST_CACHE.pop(str(path), None)
        return None
    stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
    cached = _MANIFEST_CACHE.get(str(path))
    if cached is None or cached[0] != stamp:
        cached = (stamp, _parse_manifest(path.read_text(encoding="utf-8")))
        _MANIFEST_CACHE[str(path)] = cached
    return cached[1]


def remove_reference_manifest(output_dir: Path) -> None:
    """Delete a stale manifest (the pipeline no longer reads reference metadata)."""
    from phenotypic.sdk_._io_constants import reference_manifest_path

    path = reference_manifest_path(output_dir)
    path.unlink(missing_ok=True)
    _MANIFEST_CACHE.pop(str(path), None)


@functools.lru_cache(maxsize=4)
def _manifest_base_context(
    table: str, table_sha256: str, read_kwargs_json: str
) -> "ReferenceContext":
    """One parsed table per process, refused if its bytes moved since planning."""
    from phenotypic._core._reference_context import ReferenceContext

    context = ReferenceContext(Path(table), read_kwargs=json.loads(read_kwargs_json))
    if context.table_sha256 != table_sha256:
        raise ReferencePlanStaleError(
            f"Reference table {table} changed since this run planned its references; "
            f"run the same command again to re-plan"
        )
    return context


@contextmanager
def worker_reference_context(
    output_dir: Path,
    dataset_name: str | None,
    *,
    pin: ReferencePin | None = None,
) -> Iterator["ReferenceContext | None"]:
    """Activate the run's ReferenceContext for one image of *dataset_name*.

    Yields ``None`` (and activates nothing) when the run has no manifest. The
    context resolves only the reference images the manifest planned for the
    dataset; it has no ``image_root``.

    Args:
        output_dir: The run root.
        dataset_name: The image's dataset.
        pin: The digest the image's work-id was computed from. Checked against
            the same manifest read the context is built from, so a later
            invocation re-planning the image between the worker's identity
            and its apply is refused rather than published under a work-id
            that describes a different plan (review F1). ``None`` checks
            nothing.

    The context carries the manifest's ``reference_files``, so a reference
    file loaded inside the block must still have its planned bytes. Its
    ``ReferenceImageChangedError`` surfaces inside the apply, wrapped by every
    enclosing operation and pipeline; it leaves this block as a bare
    ``ReferencePlanStaleError``. Every other exception leaves it unchanged.

    Raises:
        ValueError: The run has a manifest and *dataset_name* is ``None``.
        ReferencePlanStaleError: The table's bytes no longer match the
            manifest, the manifest's digest for the pinned image changed, or a
            reference file loaded inside the block changed since planning.
    """
    manifest = read_reference_manifest(output_dir)
    if pin is not None:
        current = (
            None
            if manifest is None or dataset_name is None
            else _digest_in(manifest, dataset_name, pin.image_stem)
        )
        if current != pin.digest:
            raise ReferencePlanStaleError(
                f"The reference plan for {dataset_name}/{pin.image_stem} changed "
                f"after this worker computed its work identity (another invocation "
                f"re-planned the run); run the same command again"
            )
    if manifest is None:
        yield None
        return
    if dataset_name is None:
        raise ValueError("A run with reference metadata needs the image's dataset name")
    base = _manifest_base_context(
        manifest["table"],
        manifest["table_sha256"],
        json.dumps(manifest["read_kwargs"], sort_keys=True),
    )
    images = manifest["datasets"].get(dataset_name, {}).get("images", {})
    with base.narrow(
        dataset=dataset_name,
        images=images,
        # Absent from a version-1 manifest: nothing planned, so every file
        # load is refused and the same command re-plans.
        planned_digests=manifest.get("reference_files", {}),
    ) as context:
        try:
            yield context
        except Exception as exc:
            changed = _reference_image_changed_cause(exc)
            if changed is None:
                raise
            raise ReferencePlanStaleError(
                f"{changed}; run the same command again to re-plan"
            ) from exc


def _reference_image_changed_cause(exc: BaseException) -> BaseException | None:
    """The ``ReferenceImageChangedError`` behind *exc*'s wrappers, if any."""
    from phenotypic._core._reference_context import ReferenceImageChangedError

    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        if isinstance(current, ReferenceImageChangedError):
            return current
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return None


def reference_digest_for(
    output_dir: Path | None, dataset_name: str, image_stem: str
) -> str | None:
    """The image's reference digest for its work-id; ``None`` when the run has none.

    An image whose planning failed gets its recorded ``"unplanned:<reason>"``
    marker; one the manifest does not know at all gets
    :data:`UNPLANNED_DIGEST`.
    """
    if output_dir is None:
        return None
    manifest = read_reference_manifest(output_dir)
    if manifest is None:
        return None
    return _digest_in(manifest, dataset_name, image_stem)


def _digest_in(manifest: dict, dataset_name: str, image_stem: str) -> str:
    dataset = manifest["datasets"].get(dataset_name, {})
    return dataset.get("digests", {}).get(image_stem, UNPLANNED_DIGEST)
