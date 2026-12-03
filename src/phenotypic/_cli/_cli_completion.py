"""Marker-last per-image success publication and validation."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

from phenotypic.sdk_ import (
    AGGREGATE_PROOF_VERSION,
    ARTIFACT_KIND_FILE,
    ARTIFACT_KIND_STORE,
    CommitGuard,
    DIR_IMAGE_COMPLETE,
    DIR_IMAGE_RECORDS,
    RUN_PROOF_VERSION,
    STORE_ROOT_JSON,
    SUCCESS_MARKER_VERSION,
    aggregate_publication_marker_path,
    atomic_write_json,
    file_fingerprint,
    image_completion_marker_path,
    master_measurements_parquet_path,
    measurements_parquet_path,
    measurements_tsv_path,
    metrics_json_path,
    publication_commit,
    schema_json_path,
    progress_dir,
    run_completion_marker_path,
    source_image_stem,
    validated_published_metadata_migration_targets,
)
from phenotypic.sdk_._digests import canonical_digest
from phenotypic.sdk_._image_record import (
    PROVENANCE_FORWARD,
    STAGE_MEASURED,
    read_image_record,
    record_rejection,
)
from phenotypic.sdk_._run_state import (
    fenced_artifact_path,
    marker_rejection,
)

# ``SUCCESS_MARKER_VERSION``, ``ARTIFACT_KIND_FILE``/``ARTIFACT_KIND_STORE``
# and the two proof versions are imported above from ``sdk_/_io_constants``
# and re-exported here, so every module that imports them from this one is
# unchanged. They moved because the run-state reader must check the same
# numbers and INV-LAYER forbids it importing this module: two copies of a
# version that gates a *completion* verdict is the one duplication that can
# silently manufacture a false ``complete``.

# ``STORE_ROOT_JSON`` (imported above) is the root metadata document an
# OME-Zarr store is fingerprinted by. ``promote_store`` writes it **last**, so
# its digest covers the whole promoted store: any later re-promote replaces it
# and invalidates the marker. Fingerprinting the store *directory* instead
# would be a constant function of the path -- ``paths_fingerprint`` emits one
# sentinel byte for a directory and does not recurse -- and would certify a
# store whose contents changed.


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_descriptor(resolved: Path, relative: Path) -> dict[str, object]:
    """Describe one marker-bound artifact as a file or as a store.

    A store is a *directory*, which the file descriptor cannot express:
    ``_sha256`` opens its argument and ``stat().st_size`` on a directory is a
    filesystem detail, not a content fingerprint. Store descriptors therefore
    carry no ``size`` and key their ``sha256`` on the root ``zarr.json``'s
    **contents** via :func:`file_fingerprint` -- content-only, so the
    descriptor stays relocatable exactly like every file descriptor
    (``paths_fingerprint`` would fold the absolute resolved path in, and this
    tree is routinely reached through more than one mount; ledger FLOW-3).

    Args:
        resolved: The strictly-resolved artifact path.
        relative: Its path relative to the run output root.

    Returns:
        A JSON-serializable descriptor tagged with its ``kind``.

    Raises:
        FileNotFoundError: A store directory with no root ``zarr.json``.
    """
    if resolved.is_dir():
        return {
            "path": relative.as_posix(),
            "kind": ARTIFACT_KIND_STORE,
            "sha256": file_fingerprint(resolved / STORE_ROOT_JSON),
        }
    return {
        "path": relative.as_posix(),
        "kind": ARTIFACT_KIND_FILE,
        "size": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _store_artifact_matches(
    artifact: Path, descriptor: Mapping[str, object]
) -> bool:
    """Return whether a store on disk still matches its descriptor.

    A promoted store always has a root ``zarr.json``, so testing for that one
    regular file covers "not a directory", "not a store", and "an interrupted
    re-promote" in a single check.
    """
    root_json = artifact / STORE_ROOT_JSON
    if not root_json.is_file():
        return False
    return file_fingerprint(root_json) == descriptor.get("sha256")


def image_data_artifact(
    output_dir: Path,
    output_manager: object,
    dataset: str,
    image_stem: str,
) -> tuple[str, Path]:
    """Return the ``(key, path)`` of the per-image data artifact to certify.

    Every forward path now writes an OME-Zarr store; only a **legacy tree**
    carried over from an older release still has a per-image ``.h5``. Both
    have to be describable from one place.

    The artifact returned for a store is the **store directory**, and the
    marker records it as ``kind: "store"``. The digest still keys on the root
    ``zarr.json``'s contents (see :data:`STORE_ROOT_JSON`) -- naming the
    directory is what lets the marker say *what class of thing* it certifies,
    without any caller having to parse a path string to find out.

    Because the root ``zarr.json`` is written **last** by ``promote_store``,
    its digest covers the whole promoted store: any later re-promote replaces
    it and invalidates the marker. That is why no store write may follow
    ``publish_image_success`` on any path (ledger **FLOW-6**).

    The ``"hdf"`` fallback is **not** dead code. Nothing on a forward path
    writes a per-image ``.h5`` any more, but
    ``phenotypicCLI._migrate_legacy_success_evidence`` mints markers for
    **legacy trees**, which have an ``.h5`` and no store, and that is exactly
    the caller this branch serves.

    Args:
        output_dir: Run output root.
        output_manager: The run's :class:`OutputManager` (HDF fallback only).
        dataset: Dataset name.
        image_stem: Image stem.

    Returns:
        ``("store", <store>)`` when a store exists, else
        ``("hdf", results/<ds>/hdf/<stem>.h5)``.
    """
    from phenotypic.sdk_ import zarr_store_path

    store = zarr_store_path(output_dir, dataset, image_stem)
    if (store / STORE_ROOT_JSON).is_file():
        return ARTIFACT_KIND_STORE, store
    return "hdf", output_manager.get_output_path(  # type: ignore[attr-defined]
        dataset, "hdf", image_stem
    )


def image_measurement_artifact(
    output_dir: Path, dataset: str, image_stem: str
) -> Path:
    """Return the ``measurements`` artifact a **forward** per-image record certifies.

    It is the ``measurements/table.parquet`` of the run folder the forward
    save wrote, ``tables/<n>-<sha12>/`` (#281 spec D1, D6a), found through
    the resolver (:func:`phenotypic.sdk_.journal_table_run`) and never by
    joining a path: the folder name depends on the store's other runs.
    Full mode, staged Stage 3 and their resume paths call this; ``--mode
    measure`` declares the run its own rewrite returns instead, because its
    pipeline is not the one the store's journal names.

    Args:
        output_dir: Run output root.
        dataset: Dataset name.
        image_stem: Image stem.

    Returns:
        The table path, which exists.

    Raises:
        FileNotFoundError: If the store holds no measurements table for its
            journal's pipeline -- the same outcome ``publish_image_success``'s
            ``strict=True`` resolve would give, with the reason spelled out.
    """
    from phenotypic.sdk_ import journal_table_run, zarr_store_path

    store = zarr_store_path(output_dir, dataset, image_stem)
    run = journal_table_run(store)
    if run is None or not run.has_measurements:
        raise FileNotFoundError(
            f"{store} holds no measurements table for the pipeline its journal "
            "records; the image's forward save did not write one"
        )
    path = run.measurements_path()
    if not path.is_file():
        raise FileNotFoundError(f"declared measurements table is missing: {path}")
    return path


def publish_image_success(
    output_dir: Path,
    *,
    work_id: str,
    dataset: str,
    relative_image_path: str,
    image_stem: str,
    mode: str,
    attempt_id: str,
    lifecycle_epoch: str,
    artifacts: Mapping[str, Path],
    expected_artifact_descriptors: (
        Mapping[str, Mapping[str, object]] | None
    ) = None,
    source_provenance: Mapping[str, object] | None = None,
    provenance: str = PROVENANCE_FORWARD,
    commit_guard: CommitGuard | None = None,
) -> Path:
    """Validate artifacts and atomically publish the image marker last.

    *provenance* and *source_provenance* go to the record verbatim. A
    republish that keeps an existing record's identity (the table-marker
    refresh after ``--mode measure`` or migrate's ``tables_v2`` step) passes
    the record's own, so a ``"migrated"`` record stays migrated (#281 P3
    review I1); every other caller takes the ``"forward"`` default.
    """
    if os.environ.get("SLURM_JOB_ID"):
        from ._cli_slurm_lifecycle import load_slurm_lifecycle

        lifecycle = load_slurm_lifecycle(output_dir)
        if lifecycle is not None and (
            lifecycle.get("generation") != lifecycle_epoch
            or lifecycle.get("active") is not True
        ):
            raise RuntimeError(
                "Cannot publish image success for a stale SLURM lifecycle"
            )
    # Resolves only. The DESCRIPTORS are built by `publish_image_record`,
    # which owns the record's shape -- this loop stays because it is what
    # turns an escaping artifact into a named `ValueError` rather than the
    # writer's generic failure, and because `_validate_expected_artifacts`
    # needs the resolved paths.
    resolved_artifacts: dict[str, Path] = {}
    output_root = output_dir.resolve()
    for name, artifact in artifacts.items():
        resolved = artifact.resolve(strict=True)
        try:
            resolved.relative_to(output_root)
        except ValueError as exc:
            raise ValueError(
                f"Artifact escapes output root: {artifact}"
            ) from exc
        resolved_artifacts[name] = resolved

    def _validate_expected_artifacts() -> None:
        if expected_artifact_descriptors is None:
            return
        for name, expected in expected_artifact_descriptors.items():
            artifact = resolved_artifacts.get(name)
            if artifact is None:
                raise RuntimeError(
                    f"Expected marker artifact is missing: {name}"
                )
            actual = _artifact_descriptor(
                artifact,
                artifact.relative_to(output_root),
            )
            if actual != dict(expected):
                raise RuntimeError(
                    f"Marker artifact changed before publication: {name}"
                )

    _validate_expected_artifacts()

    # D1 is a CLEAN BREAK: the record replaces `image_complete/`, and nothing
    # dual-writes. A tree carrying `image_complete/` and no `images/` is a
    # legacy tree, which `--mode migrate` converts; a dual write would leave
    # the schema gate unable to tell the two shapes apart, which is the whole
    # reason the break is clean.
    #
    # **The gate is not armed**, and from P3 (`1cc6740c`) until P4 this
    # comment said it flipped "in this same commit". It did not:
    # `SCHEMA_GATE_ARMED` is `False` (`sdk_/_schema_shape.py:153`) and was
    # last set in `17f144ef`. P7 Task 5 Step 1d flips it, as
    # `_cli_recompile_recovery.py:71`, `_cli_finalize_run.py:94` and
    # `_cli_migrate.py:719` all say. Until then a legacy tree still reaches
    # every writing mode -- which is exactly why `_image_authority_shapes`
    # carries a second, legacy arm, code an armed gate would have made dead.
    # Drift register entry 41.
    #
    # DELEGATED, not restated. `publish_image_record` owns the record's shape,
    # its `stages` merge (CAN-6 rule 1) and the provenance default, so this
    # function contributes only the `measured` stage and its own artifact
    # revalidation. Rebuilding the payload here would be the second writer of
    # one schema, which is the defect P3 exists to remove.
    from ._cli_image_record import publish_image_record

    return publish_image_record(
        output_dir,
        work_id=work_id,
        dataset=dataset,
        image_stem=image_stem,
        relative_image_path=Path(relative_image_path).as_posix(),
        mode=mode,
        stages={
            STAGE_MEASURED: {
                "at": datetime.now(timezone.utc).isoformat(
                    timespec="milliseconds"
                )
            }
        },
        artifacts=artifacts,
        attempt_id=attempt_id,
        lifecycle_epoch=lifecycle_epoch,
        provenance=provenance,
        source_provenance=source_provenance,
        pre_replace=(
            _validate_expected_artifacts
            if expected_artifact_descriptors is not None
            else None
        ),
        commit_guard=commit_guard,
    )


def valid_image_success(
    output_dir: Path,
    *,
    dataset: str,
    image_stem: str,
    work_id: str,
) -> bool:
    """Return whether the record and every declared artifact match disk.

    A ``bool`` over the shared readers, deliberately: the predicate is
    ``record_rejection`` and the artifact walk is ``fenced_artifact_path``,
    so this and ``resolve_run_state`` cannot return opposite verdicts for the
    same image. Keeping the signature keeps this function's ~20 callers
    untouched.

    **It reads the record now, not ``image_complete/``** (D1, clean break).
    The predicate moved with it, and moved *as one function* -- gate finding
    IMPL-F3 spent an increment merging two readers that disagreed on migrated
    markers, and re-splitting them here would have reproduced that defect
    against the new schema while looking like ordinary migration in the diff.

    Two clauses this function no longer spells and must not start spelling
    again: the ``work_id`` relaxation for a migrated record (U-10), and
    CAN-23's "a record with no artifacts certifies nothing" -- which matters
    more after the collapse than before it, because a Stage-2 worker now
    writes ``stages.stage2`` into this same file with no artifacts at all.
    Both live in ``record_rejection``.
    """
    record = read_image_record(output_dir, dataset, image_stem)
    if record is None:
        return False
    return _valid_image_record(
        output_dir, record, dataset=dataset, image_stem=image_stem, work_id=work_id
    )


def valid_measure_image_record(
    output_dir: Path,
    record: dict[str, object] | None,
    *,
    dataset: str,
    image_stem: str,
    lifecycle_epoch: str,
) -> bool:
    """Verify a record republished by this measure pass under its own epoch.

    A measure publication keeps the forward record's work ID, including a
    migrated record's legacy identity. Its epoch identifies the measure pass.
    """
    if record is None or record.get("lifecycle_epoch") != lifecycle_epoch:
        return False
    work_id = record.get("work_id")
    return isinstance(work_id, str) and _valid_image_record(
        output_dir, record, dataset=dataset, image_stem=image_stem, work_id=work_id
    )


def _valid_image_record(
    output_dir: Path,
    record: dict[str, object],
    *,
    dataset: str,
    image_stem: str,
    work_id: str,
) -> bool:
    """Verify both the record's identity and the artifacts it declares."""
    if (
        record_rejection(
            record,
            work_id=work_id,
            dataset=dataset,
            image_stem=image_stem,
        )
        is not None
    ):
        return False
    # `record_rejection` has already established that `artifacts` is a
    # non-empty `dict` (CAN-23), so neither guard below can fire today.
    # They are guards rather than a `cast` on purpose: a `cast` asserts the
    # ordering and goes silent if someone reorders these two blocks, while a
    # guard that survives the reorder returns `False` -- INV-VERDICT's degrade
    # half. Previously this narrowing was done by `AttributeError` in the
    # `except` clause below, i.e. by a crash the handler swallowed.
    #
    # `dict` and not `Mapping`, because this restates `record_rejection`'s own
    # `isinstance(artifacts, dict)` and has to use the same predicate: a
    # non-dict mapping passing here and failing there would put the two
    # readers back into the disagreement IMPL-F3 spent an increment merging.
    artifacts = record.get("artifacts")
    if not isinstance(artifacts, dict):
        return False
    try:
        output_root = output_dir.resolve()
        for descriptor in artifacts.values():
            if not isinstance(descriptor, dict):
                return False
            if fenced_artifact_path(output_root, descriptor) is None:
                return False
    except (OSError, ValueError, AttributeError):
        return False
    return True


def refresh_success_markers_after_metadata_migration(
    output_dir: Path,
    *,
    receipt_paths: Iterable[Path] = (),
) -> int:
    """Refresh marker descriptors for receipt-certified schema rewrites.

    Historical schema-3 metadata receipts could rewrite per-image files. This
    compatibility bridge preserves their existing success authority without
    blessing unrelated changes. Schema-4 bundle-durable receipts exclude
    Task-1-owned external Parquets and therefore need no marker refresh.

    Args:
        output_dir: Existing run-output root.
        receipt_paths: Receipts just validated by the current migration phase.
            Invalid explicit receipts fail the operation. Malformed historical
            scan candidates are ignored as incomplete recovery evidence.

    Returns:
        Number of success markers whose artifact descriptors were refreshed.

    Raises:
        RuntimeError: A marker-bound artifact changed outside a certified
            metadata migration transition.
    """
    from ._cli_state_management import load_processing_state

    output_root = Path(output_dir).resolve()
    state = load_processing_state(output_root)
    if state is None or not state.config.get(
        "success_markers_required", False
    ):
        return 0
    raw_work_ids = state.config.get("work_ids")
    if not isinstance(raw_work_ids, dict):
        return 0

    explicit = {Path(path).resolve() for path in receipt_paths}
    candidates = set(explicit)
    candidates.update(
        (output_root / ".phenotypic" / "metadata_migration").glob(
            "metadata-schema-*.json"
        )
    )
    results_root = output_root / "results"
    if results_root.is_dir():
        candidates.update(
            results_root.rglob(".metadata_migration/metadata-schema-*.json")
        )

    transitions: dict[Path, tuple[str, str]] = {}
    for receipt_path in sorted(candidates):
        try:
            certified = validated_published_metadata_migration_targets(
                receipt_path
            )
        except (OSError, TypeError, ValueError):
            if receipt_path in explicit:
                raise
            continue
        for artifact, source_fingerprint, post_fingerprint in certified:
            resolved = artifact.resolve()
            try:
                resolved.relative_to(output_root)
            except ValueError as exc:
                raise RuntimeError(
                    f"Metadata migration target escapes output root: {artifact}"
                ) from exc
            transition = (
                source_fingerprint.removeprefix("sha256:"),
                post_fingerprint.removeprefix("sha256:"),
            )
            previous = transitions.get(resolved)
            if previous is not None and previous != transition:
                raise RuntimeError(
                    f"Conflicting metadata migration receipts for {resolved}"
                )
            transitions[resolved] = transition

    refreshed = 0
    for dataset, raw_images in raw_work_ids.items():
        if not isinstance(dataset, str) or not isinstance(raw_images, dict):
            continue
        for image_name, work_id in raw_images.items():
            if not isinstance(image_name, str) or not isinstance(work_id, str):
                continue
            stem = source_image_stem(Path(image_name))
            marker_path = image_completion_marker_path(
                output_root, dataset, stem
            )
            try:
                marker = json.loads(marker_path.read_text(encoding="utf-8"))
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                continue
            if (
                not isinstance(marker, dict)
                or marker.get("version") != SUCCESS_MARKER_VERSION
                or marker.get("work_id") != work_id
                or marker.get("dataset") != dataset
                or marker.get("image_stem") != stem
            ):
                continue
            artifacts = marker.get("artifacts")
            if not isinstance(artifacts, dict) or not artifacts:
                continue

            changed = False
            for descriptor in artifacts.values():
                if not isinstance(descriptor, dict):
                    raise RuntimeError(
                        f"Invalid success marker: {marker_path}"
                    )
                relative = descriptor.get("path")
                if not isinstance(relative, str):
                    raise RuntimeError(
                        f"Invalid success marker: {marker_path}"
                    )
                artifact = (output_root / relative).resolve()
                try:
                    artifact.relative_to(output_root)
                except ValueError as exc:
                    raise RuntimeError(
                        f"Success marker artifact escapes output root: {artifact}"
                    ) from exc
                if descriptor.get("kind") == ARTIFACT_KIND_STORE:
                    # Metadata migration never rewrites a store, so a store
                    # descriptor can only be verified, never refreshed. It
                    # still has to be dispatched here: `_sha256` opens its
                    # argument as a file and would raise IsADirectoryError,
                    # and the size comparison below reads a key a store
                    # descriptor does not carry (ledger FLOW-31).
                    if not (artifact / STORE_ROOT_JSON).is_file():
                        raise RuntimeError(
                            f"Success marker artifact is missing: {artifact}"
                        )
                    if not _store_artifact_matches(artifact, descriptor):
                        raise RuntimeError(
                            "Uncertified artifact change prevents success "
                            f"marker refresh: {artifact}"
                        )
                    continue
                if not artifact.is_file():
                    raise RuntimeError(
                        f"Success marker artifact is missing: {artifact}"
                    )
                current_sha = _sha256(artifact)
                current_size = artifact.stat().st_size
                certified_transition = transitions.get(artifact)
                if certified_transition is None:
                    if (
                        descriptor.get("sha256") != current_sha
                        or descriptor.get("size") != current_size
                    ):
                        raise RuntimeError(
                            "Uncertified artifact change prevents success marker "
                            f"refresh: {artifact}"
                        )
                    continue
                source_sha, post_sha = certified_transition
                recorded_sha = descriptor.get("sha256")
                if current_sha != post_sha or recorded_sha not in {
                    source_sha,
                    post_sha,
                }:
                    raise RuntimeError(
                        "Metadata migration receipt does not bind success marker "
                        f"artifact: {artifact}"
                    )
                if recorded_sha == source_sha:
                    descriptor["sha256"] = post_sha
                    descriptor["size"] = current_size
                    changed = True
                elif descriptor.get("size") != current_size:
                    raise RuntimeError(
                        f"Success marker size does not match artifact: {artifact}"
                    )
            if changed:
                atomic_write_json(marker_path, marker)
                refreshed += 1
    return refreshed


def current_success_inventory(
    output_dir: Path,
) -> dict[str, frozenset[str]] | None:
    """Return the marker-validated image names of each dataset.

    **The processing inventory: every image that completed.** Contrast
    :func:`authorized_measurement_sources`, which answers a different
    question -- which completed images left something to aggregate. An
    image whose detector found no colonies belongs to this set and not to
    that one, because it publishes a success marker carrying its store
    and overlay but no ``measurements`` artifact.

    Conflating the two is what flagged whole runs read-only: a recompile
    sized its manifest from the aggregation basis, so a run with 4
    zero-detection images out of 36 declared ``total_images: 32`` against
    an inventory of 36, and the viewer's completion guard refused it.
    Both functions were right; the caller asked the wrong one.

    Args:
        output_dir: Root output directory.

    Returns:
        Dataset name to the image names carrying a valid success marker,
        or ``None`` for a legacy state that does not require markers --
        the same ``None`` contract as :func:`_current_success_counts`, so a
        caller handles the legacy path once for both.

    Examples:
        The inventory a colony-counting run leaves behind, where one
        plate image grew nothing::

            >>> inventory = current_success_inventory(output_dir)
            ...     # doctest: +SKIP
            >>> sorted(inventory["plate"])  # doctest: +SKIP
            ['blank_control.tif', 'yeast_day3.tif']
    """
    walked = _walk_current_success(output_dir)
    if walked is None:
        return None
    return {
        dataset: frozenset(
            name for name, succeeded in images.items() if succeeded
        )
        for dataset, images in walked.items()
    }


def _walk_current_success(
    output_dir: Path,
) -> dict[str, dict[str, bool]] | None:
    """Validate every image the current state claims, once.

    The one traversal behind both :func:`current_success_inventory` and
    :func:`_current_success_counts`, so a count can never disagree with
    the names it is a count of. Each answers by projecting differently:
    the inventory keeps the names that succeeded, the counts keep how
    many did against how many were claimed.

    Args:
        output_dir: Root output directory.

    Returns:
        Dataset name to a mapping of image name to whether its success
        marker validates, or ``None`` for a legacy state that does not
        require markers. A dataset whose images all failed maps to an
        all-``False`` mapping, which is distinct from being absent.
    """
    from ._cli_state_management import load_processing_state

    try:
        state = load_processing_state(output_dir)
    except (KeyError, TypeError, ValueError):
        return None
    if state is None or not state.config.get(
        "success_markers_required", False
    ):
        return None
    raw_work_ids = state.config.get("work_ids")
    if not isinstance(raw_work_ids, dict):
        # No work-id projection: which images the state claims is known,
        # but not which of them succeeded, so none can be validated.
        return {
            str(dataset): {
                str(image): False for image in item.initial_images
            }
            for dataset, item in state.datasets.items()
        }

    walked: dict[str, dict[str, bool]] = {}
    for dataset, raw_images in raw_work_ids.items():
        if not isinstance(dataset, str) or not isinstance(raw_images, dict):
            continue
        claimed = walked.setdefault(dataset, {})
        for image_name, work_id in raw_images.items():
            if not isinstance(image_name, str) or not isinstance(work_id, str):
                continue
            claimed[image_name] = valid_image_success(
                output_dir,
                dataset=dataset,
                image_stem=source_image_stem(Path(image_name)),
                work_id=work_id,
            )
    return walked


def manifest_completion_inventory(
    output_dir: Path, dataset_names: Iterable[str]
) -> tuple[dict[str, int], dict[str, frozenset[str]] | None]:
    """Size a rebuilt manifest from what was **processed**.

    The pair ``build_manifest`` wants: per-dataset totals, and the image
    names those totals count. Extracted from the recompile path so the
    choice of basis is a named decision with a test on it rather than a
    line inside a CLI command -- the previous version was neither, and
    was wrong.

    **Completion accounting counts processed images, not measured ones.**
    An image whose detector found no colonies completes normally and
    publishes a success marker carrying its store and overlay, but no
    ``measurements`` artifact, so :func:`authorized_measurement_sources`
    -- correct for deciding what to aggregate -- omits it. Sizing a
    manifest that way under-counts every empty image, and the results
    viewer's completion guard reads the shortfall against the processing
    inventory as contradictory evidence and puts the run read-only.
    Measured on a 36-image run with 4 empty images: ``total_images: 32``
    against an inventory of 36.

    Args:
        output_dir: Root output directory.
        dataset_names: Datasets the manifest covers. A dataset with no
            surviving images is reported as zero rather than dropped, so
            the manifest keeps naming it.

    Returns:
        ``(totals, inventory)``. ``inventory`` is ``None`` only for a
        legacy state carrying no success markers, where totals fall back
        to counting per-image measurement Parquets on disk and no
        inventory can be established. Pass both to
        ``regenerate_dashboard_artifacts``: the totals alone leave it
        unable to reconcile them or to count completions when the event
        log is silent, which every recompile's is.
    """
    from phenotypic.sdk_ import dataset_measurements_dir

    names = list(dataset_names)
    walked = current_success_inventory(output_dir)
    if walked is not None:
        inventory = {
            name: walked.get(name, frozenset()) for name in names
        }
        return (
            {name: len(images) for name, images in inventory.items()},
            inventory,
        )

    totals: dict[str, int] = {}
    for name in names:
        meas_dir = dataset_measurements_dir(output_dir, name)
        totals[name] = (
            len(
                [
                    path
                    for path in meas_dir.glob("*.parquet")
                    if not path.name.startswith("_")
                ]
            )
            if meas_dir.is_dir()
            else 0
        )
    return totals, None


def state_requires_success_markers(output_dir: Path) -> bool:
    """Return whether this tree's state is schema-3 rather than legacy.

    **O(1) — one JSON field.** This is the question the retired predicates'
    ``None`` arm answered, and it was never a hashing reader, so the P6
    migration does not target it: converting an O(1) config read to
    ``resolve_run_state`` would make it *more* expensive for no gain.

    It is deliberately **not** a tri-state helper. ``current_run_is_complete``
    returned ``bool | None`` and four call sites branched on all three arms;
    folding "is it legacy?" and "is it complete?" back into one function would
    recreate that predicate under a new name, which
    ``test_no_migrated_reader_gained_a_second_definition`` exists to catch.
    Callers ask both questions and name both answers.

    It is also **not** routed through ``sdk_/_schema_shape``: that module reads
    ``success_markers_required`` zero times, asks about tree *shape* instead,
    and is gated behind ``SCHEMA_GATE_ARMED`` which P7 Task 5 arms — so a
    dependency on it here would change behaviour when P7 lands, at a distance.

    Args:
        output_dir: Run output root.

    Returns:
        ``True`` when the state requires per-image success markers, ``False``
        for a legacy tree or one with no readable state.
    """
    from ._cli_state_management import load_processing_state

    try:
        state = load_processing_state(output_dir)
    except (KeyError, TypeError, ValueError):
        return False
    if state is None:
        return False
    return bool(state.config.get("success_markers_required", False))


def _current_success_counts(output_dir: Path) -> tuple[int, int] | None:
    """Return marker-validated ``(successful, total)`` for the current state.

    **Privatised by P6 Task 0, not deleted.** Every *consumer* moved to
    ``resolve_run_state``; what remains are two writer preconditions in this
    module — ``_all_accepted_images_succeeded`` and
    ``publish_aggregate_snapshot`` — which cannot use the reader, because the
    reader's verdict depends on the proofs these writers are about to write.

    ``None`` identifies a legacy state that does not require general image
    success markers. Callers may retain their schema-2 compatibility path in
    that case, but schema-3 completion never depends on a manifest.

    Counts, not names -- :func:`current_success_inventory` is the same
    traversal keeping the names instead. Note ``total`` counts every
    image the state claims, so a run with a failed image reports
    ``successful < total``; the inventory simply omits that image.
    """
    walked = _walk_current_success(output_dir)
    if walked is None:
        return None
    successful = sum(
        sum(1 for succeeded in images.values() if succeeded)
        for images in walked.values()
    )
    total = sum(len(images) for images in walked.values())
    return successful, total


def _current_success_work_ids(output_dir: Path, work_ids: object) -> list[str]:
    """Return sorted current work IDs backed by valid success markers."""
    successful: list[str] = []
    if not isinstance(work_ids, dict):
        return successful
    for dataset, raw_images in work_ids.items():
        if not isinstance(dataset, str) or not isinstance(raw_images, dict):
            continue
        for image_name, work_id in raw_images.items():
            if (
                isinstance(image_name, str)
                and isinstance(work_id, str)
                and valid_image_success(
                    output_dir,
                    dataset=dataset,
                    image_stem=source_image_stem(Path(image_name)),
                    work_id=work_id,
                )
            ):
                successful.append(work_id)
    return sorted(successful)


def _current_aggregate_is_current(output_dir: Path) -> bool | None:
    """Return whether aggregate evidence matches every current success.

    ``None`` identifies a legacy state. A valid partial aggregate is current
    when its source set is exactly the current marker-authorized success set,
    even though the whole run may remain terminal-incomplete.
    """
    from ._cli_state_management import load_processing_state

    try:
        state = load_processing_state(output_dir)
    except (KeyError, TypeError, ValueError):
        return None
    if state is None or not state.config.get(
        "success_markers_required", False
    ):
        return None
    if state.config.get("process_only_layer"):
        return True
    aggregate = valid_aggregate_snapshot(output_dir)
    if aggregate is None:
        return False
    work_ids = state.config.get("work_ids", {})
    expected_finalization = canonical_digest(
        {
            "metadata_sha256": state.config.get("metadata_sha256"),
            "include_dataset_column": state.config.get(
                "include_dataset_column"
            ),
            "no_qc": state.config.get("no_qc", False),
        }
    )
    successful_work_ids = _current_success_work_ids(output_dir, work_ids)
    return (
        aggregate.get("inventory_digest") == canonical_digest(work_ids)
        and aggregate.get("finalization_input_digest") == expected_finalization
        and aggregate.get("scientific_config_digest")
        == state.config.get("pipeline_sha256")
        and aggregate.get("source_set_digest")
        == canonical_digest(successful_work_ids)
        and aggregate.get("source_image_count") == len(successful_work_ids)
    )


def _all_accepted_images_succeeded(output_dir: Path) -> bool | None:
    """Return whether every accepted image has succeeded, or ``None`` if legacy.

    **Renamed and privatised, not deleted — it is a WRITER'S PRECONDITION.**
    ``publish_run_completion_evidence`` asks it before writing the run proof,
    and the P6 mapping's replacement
    (``resolve_run_state(d).completion == "complete"``) **requires that proof to
    already exist**: rule 1 calls ``run_proof(output_dir)`` and returns ``False``
    when it is absent (``sdk_/_run_state.py:1164`` ->
    ``_run_proof_covers_current_inventory``). Converting the writer to it would
    make the writer ask whether it has already run, get ``False`` forever, and
    never publish.

    So the two are **different questions**, not two names for one:

    * this: *have all accepted images succeeded?* — marker/record-derived, and
      independent of any run-level proof
    * ``resolve_run_state(...).completion``: *is there a valid run proof that
      covers the current inventory?*

    Private, because every **consumer** of the old public name is migrated to
    ``resolve_run_state``; what remains is the writer's own guard and
    ``valid_run_completion``'s, both inside this module.
    """
    counts = _current_success_counts(output_dir)
    if counts is None:
        return None
    successful, total = counts
    if successful != total:
        return False
    from ._cli_state_management import load_processing_state

    try:
        state = load_processing_state(output_dir)
    except (KeyError, TypeError, ValueError):
        return None
    if state is not None and state.config.get("process_only_layer"):
        return True
    return _current_aggregate_is_current(output_dir) is True


def _payload_authorizes(
    output_root: Path,
    payload: object,
    rejection: Callable[..., str | None],
) -> bool:
    """Return whether one certification payload may authorize its sources.

    The shape-specific predicate is passed in -- ``record_rejection`` for a
    record, ``marker_rejection`` for a legacy ``image_complete/`` marker --
    and the artifact walk after it is identical for both, because
    :func:`~phenotypic.sdk_._run_state.fenced_artifact_path` reads a
    descriptor, not a schema.

    The identity is taken **from the payload itself**, which is what this arm
    has always done: with no ``processing_state.json`` there is no
    ``work_ids`` map to check against, so the question is only whether the
    payload is internally coherent and its artifacts still match disk.
    """
    if not isinstance(payload, dict):
        return False
    try:
        dataset = str(payload["dataset"])
        stem = str(payload["image_stem"])
        work_id = str(payload["work_id"])
    except (KeyError, TypeError, ValueError):
        return False
    if (
        rejection(payload, work_id=work_id, dataset=dataset, image_stem=stem)
        is not None
    ):
        return False
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, dict):
        return False
    return all(
        isinstance(descriptor, dict)
        and fenced_artifact_path(output_root, descriptor) is not None
        for descriptor in artifacts.values()
    )


def _sources_without_state(output_dir: Path) -> dict[Path, str] | None:
    """Authorized sources for a tree with no ``success_markers_required``.

    **Both shapes, each on its own predicate.** After D1's clean break this
    arm globbed ``image_complete/`` and then asked ``valid_image_success`` --
    a *record* predicate -- whether a *legacy marker* was valid. The two
    consequences were both silent:

    * a legacy tree returned ``{}`` rather than its real sources, because
      every image failed a record read that a legacy tree cannot satisfy. And
      ``{}`` is not ``None``: ``_cli_chunk_writer`` treats a non-``None``
      result as embedded authority and skips its legacy fallback, while
      ``_cli_recompile_tables`` never reaches the branch that raises *"Legacy
      external measurement Parquets require --mode migrate"*. **A loud,
      actionable migration error became a silent no-op.**
    * a forward tree with no processing state returned ``None``, because
      ``image_complete/`` no longer exists for it to glob.

    So the record tree is scanned first and the legacy tree second, each
    gated by the predicate written for it. ``marker_rejection`` exists
    precisely for the second and this is its caller in ``src/`` -- its
    docstring's "no caller" note was true only in the window between the
    clean break and this repair.

    Returns:
        A mapping of authorized source Parquet to dataset, or ``None`` when
        neither tree exists at all -- which is the signal callers read as
        "fall back to legacy source discovery", and must not be confused with
        an empty mapping meaning "authority exists and authorizes nothing".
    """
    output_root = Path(output_dir).resolve()
    progress = progress_dir(output_dir)
    shapes = (
        (progress / DIR_IMAGE_RECORDS, record_rejection),
        (progress / DIR_IMAGE_COMPLETE, marker_rejection),
    )

    payload_paths = [
        (path, rejection)
        for root, rejection in shapes
        for path in sorted(root.glob("*/*.json"))
    ]
    if not payload_paths:
        return None

    sources: dict[Path, str] = {}
    for path, rejection in payload_paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not _payload_authorizes(output_root, payload, rejection):
                continue
            relative = payload["artifacts"]["measurements"]["path"]
            source = (output_root / str(relative)).resolve()
            source.relative_to(output_root)
        except (
            KeyError,
            OSError,
            ValueError,
            TypeError,
            json.JSONDecodeError,
        ):
            continue
        sources[source] = str(payload["dataset"])
    return sources


def authorized_measurement_sources(
    output_dir: Path,
) -> dict[Path, str] | None:
    """Return current marker-authorized measurement Parquets by dataset.

    ``None`` requests the legacy source-discovery path. An empty mapping is a
    valid schema-3 result meaning that no successful measurements exist yet.
    """
    from ._cli_state_management import load_processing_state

    try:
        state = load_processing_state(output_dir)
    except (KeyError, TypeError, ValueError):
        return None
    if state is None or not state.config.get(
        "success_markers_required", False
    ):
        return _sources_without_state(output_dir)
    raw_work_ids = state.config.get("work_ids")
    if not isinstance(raw_work_ids, dict):
        return {}

    sources: dict[Path, str] = {}
    output_root = output_dir.resolve()
    for dataset, raw_images in raw_work_ids.items():
        if not isinstance(dataset, str) or not isinstance(raw_images, dict):
            continue
        for image_name, work_id in raw_images.items():
            if not isinstance(image_name, str) or not isinstance(work_id, str):
                continue
            stem = source_image_stem(Path(image_name))
            if not valid_image_success(
                output_dir,
                dataset=dataset,
                image_stem=stem,
                work_id=work_id,
            ):
                continue
            # CAN-22: the RECORD, not `image_complete/`. This arm used to
            # re-open the legacy marker after `valid_image_success` passed --
            # and after D1's clean break that file is gone, so every image
            # would hit `OSError`, `continue`, and leave `sources` empty.
            #
            # That failure is silent and severe: `{}` is a VALID schema-3
            # result meaning "no successful measurements yet", so P4's
            # `finalize_run` would write an empty master and raise nothing.
            # A successful-looking run that discarded every measurement.
            record = read_image_record(output_dir, dataset, stem)
            if record is None:
                continue
            # Narrowed rather than indexed-and-caught. The old shape leaned
            # on `KeyError`/`TypeError` in the `except` to mean "malformed",
            # which reads as error handling but was the only thing typing the
            # payload -- and it shares its `continue` with the genuinely
            # different `OSError`/`ValueError` path resolution below. Each
            # `continue` here now names the one thing that was wrong.
            artifacts = record.get("artifacts")
            if not isinstance(artifacts, dict):
                continue
            descriptor = artifacts.get("measurements")
            if not isinstance(descriptor, dict):
                continue
            relative = descriptor.get("path")
            if not isinstance(relative, str):
                continue
            try:
                source = (output_root / relative).resolve()
                source.relative_to(output_root)
            except (OSError, ValueError):
                continue
            sources[source] = dataset
    return sources


def publish_aggregate_snapshot(
    output_dir: Path,
    *,
    source_work_ids: Sequence[str],
    commit_guard: CommitGuard | None = None,
    execution_epoch: str | None = None,
    require_run_summaries: bool = False,
) -> Path:
    """Publish marker-last integrity evidence for the canonical core snapshot.

    Args:
        output_dir: Run output root.
        source_work_ids: The source set the master being certified was built
            from. **Required, deliberately, and not optional-with-a-live-
            derive-fallback** (flow-r3 C2, flow-r4).

            This value used to be re-derived here from the markers
            (``_current_success_work_ids``). Under a rolling input more images
            can succeed between the master being built and this proof being
            written, so the master would hold ``planned`` while the proof
            asserted ``authorized``, a strict superset -- **and no reader
            could detect it**, because the reader compares proof-to-*live*
            with the same predicate the writer used. Proof-to-master is
            compared by nothing, before or after this change.

            Making it required rather than defaulted is what puts the type
            checker on the job of finding every caller. There are two in
            shipped code and only one is ``finalize_run``; an optional
            parameter would have left ``sdk_/_hdf_to_zarr.py`` on the old
            live-derive behaviour, unmodified and unnoticed.
        commit_guard: Publication guard threaded to the marker write.
        execution_epoch: The SLURM generation the publishing finalizer runs
            under, or ``None`` for a local run. Recorded as the proof's
            ``execution_epoch``, as the run proof already records it, so
            ``phenotypic-wait`` accepts this proof only for that submission
            (#281 spec C3). A proof written before the field existed has no
            key and never counts for a submission.
        require_run_summaries: Whether ``deliverables/metrics.json`` and
            ``deliverables/schema.json`` (#281 spec C4, C12) must exist.
            ``finalize_run`` writes both just before its call and passes
            ``True``, so on that path an absent file is a fault and resolving
            it raises, like any other required output. With ``False`` (the
            default) each is certified only when present: the migrate
            re-publication (``sdk_._hdf_to_zarr.republish_aggregate``)
            re-certifies whatever deliverables a tree already holds, and a
            tree finalized before the files existed has neither.

    Returns:
        Path to the aggregate publication marker.
    """
    from ._cli_state_management import load_processing_state

    state = load_processing_state(output_dir)
    if state is None or not state.config.get(
        "success_markers_required", False
    ):
        raise RuntimeError(
            "Aggregate marker publication requires current state"
        )
    counts = _current_success_counts(output_dir)
    if counts is None or counts[0] == 0:
        raise RuntimeError("No marker-authorized measurements to publish")

    # D8: `master_measurements.csv` is gone -- the un-joined master is no
    # longer the file a human opens, the mirror is -- and `finalize_run`
    # writes no master CSV, so certifying one would make every forward
    # finalization fail on a `resolve(strict=True)` for a file nothing writes.
    # PA8 (D1) does the same for the mirror's `measurements.csv`: finalize no
    # longer writes it (and retires an older run's copy), so the mirror is
    # its `.tsv` and `.parquet`. That is three descriptors here, one master
    # and two mirror files; #281 C4/C12 adds metrics.json and schema.json
    # below, for five.
    #
    # O-3: the reader does not validate whatever the proof LISTS. All of
    # these are WRITTEN -- the marker is a complete record of what
    # finalization published, which is provenance worth keeping and is what
    # lets a later reader say which artifacts a run declared. But
    # `_run_state._valid_aggregate_proof` skips the mirror descriptors when it
    # checks, because GUI curation rewrites the mirror on every save: the
    # proof's claim about it becomes false the moment a user marks one colony,
    # and false by design. A proof written before PA8 still lists
    # `measurements_csv`; that name stays in the reader's skip set, so
    # retiring the CSV does not unfence such a run.
    #
    # So do NOT infer enforcement from this dict. Adding an entry here
    # records an artifact; whether it is enforced is decided by
    # `_GUI_WRITTEN_PROOF_DESCRIPTORS` in `sdk_/_run_state.py`, and an entry
    # this module adds that nothing there names is enforced by default.
    required_paths = {
        "master_parquet": master_measurements_parquet_path(output_dir),
        "measurements_tsv": measurements_tsv_path(output_dir),
        "measurements_parquet": measurements_parquet_path(output_dir),
    }
    # #281 spec C4/C12: the run summary and the column schema are deliverables
    # a DVC stage reads, published by the same finalization, so the proof
    # fences them like the master. No GUI writer touches either, so both stay
    # enforced (they are not in `_GUI_WRITTEN_PROOF_DESCRIPTORS`).
    for name, path in (
        ("metrics_json", metrics_json_path(output_dir)),
        ("schema_json", schema_json_path(output_dir)),
    ):
        if require_run_summaries or path.is_file():
            required_paths[name] = path
    # #281 spec E5, review M1a: the embedding deliverables the same
    # finalization published -- manifest.json and each table it lists --
    # and nothing when no run embeds (finalization then removes the folder).
    # No GUI writer touches them, so they are enforced like the summaries.
    from ._cli_embedding_deliverables import published_embedding_files

    required_paths.update(published_embedding_files(output_dir))
    output_root = output_dir.resolve()
    descriptors: dict[str, dict[str, object]] = {}
    for name, path in required_paths.items():
        resolved = path.resolve(strict=True)
        relative = resolved.relative_to(output_root)
        descriptors[name] = {
            "path": relative.as_posix(),
            "size": resolved.stat().st_size,
            "sha256": _sha256(resolved),
        }

    work_ids = state.config.get("work_ids", {})
    # U-4: no `publication_id`. It was an opaque uuid4 whose only job was to
    # bind this proof to the run proof; the run proof now COPIES
    # `source_set_digest`/`source_image_count` from here instead, which states
    # the same binding in the clear and is checkable against live state.
    marker = {
        "version": AGGREGATE_PROOF_VERSION,
        "processing_generation": state.config.get("processing_generation"),
        "inventory_digest": canonical_digest(work_ids),
        "finalization_input_digest": canonical_digest(
            {
                "metadata_sha256": state.config.get("metadata_sha256"),
                "include_dataset_column": state.config.get(
                    "include_dataset_column"
                ),
                "no_qc": state.config.get("no_qc", False),
            }
        ),
        "scientific_config_digest": state.config.get("pipeline_sha256"),
        "source_set_digest": canonical_digest(sorted(source_work_ids)),
        "source_image_count": len(set(source_work_ids)),
        "execution_epoch": execution_epoch,
        "required_outputs": descriptors,
        "published_at": datetime.now(timezone.utc).isoformat(
            timespec="milliseconds"
        ),
    }
    path = aggregate_publication_marker_path(output_dir)
    atomic_write_json(path, marker, commit_guard=commit_guard)
    return path


def valid_aggregate_snapshot(output_dir: Path) -> dict[str, object] | None:
    """Return a valid aggregate marker, rejecting any mixed core snapshot."""
    path = aggregate_publication_marker_path(output_dir)
    try:
        marker = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(marker, dict)
            or marker.get("version") != AGGREGATE_PROOF_VERSION
        ):
            return None
        outputs = marker.get("required_outputs")
        if not isinstance(outputs, dict) or not outputs:
            return None
        output_root = output_dir.resolve()
        for descriptor in outputs.values():
            if not isinstance(descriptor, dict):
                return None
            relative = descriptor.get("path")
            if not isinstance(relative, str):
                return None
            artifact = (output_root / relative).resolve()
            artifact.relative_to(output_root)
            if (
                not artifact.is_file()
                or artifact.stat().st_size != descriptor.get("size")
                or _sha256(artifact) != descriptor.get("sha256")
            ):
                return None
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None
    return marker


def publish_run_completion_evidence(
    output_dir: Path,
    *,
    execution_epoch: str,
    gui_record_generation: str | None = None,
    commit_guard: CommitGuard | None = None,
) -> Path:
    """Publish all-success run evidence, idempotently for a no-op run."""
    from ._cli_state_management import load_processing_state

    completion = _all_accepted_images_succeeded(output_dir)
    state = load_processing_state(output_dir)
    if (
        completion is None
        or state is None
        or not state.config.get("success_markers_required", False)
    ):
        path = run_completion_marker_path(output_dir)
        atomic_write_json(
            path,
            {
                "schema_version": 1,
                "generation": gui_record_generation or execution_epoch,
                "execution_epoch": execution_epoch,
                "mode": (
                    "local"
                    if gui_record_generation is not None
                    or execution_epoch == "local"
                    else "slurm"
                ),
                "status": "complete",
                "finalizer_succeeded": True,
                "completed_at": datetime.now(timezone.utc).isoformat(
                    timespec="milliseconds"
                ),
            },
            commit_guard=commit_guard,
        )
        return path
    if completion is not True:
        raise RuntimeError(
            "Current run does not have complete publication evidence"
        )
    aggregate = (
        None
        if state.config.get("process_only_layer")
        else valid_aggregate_snapshot(output_dir)
    )
    work_ids = state.config.get("work_ids", {})
    payload = {
        "version": RUN_PROOF_VERSION,
        "processing_generation": state.config.get("processing_generation"),
        "inventory_digest": canonical_digest(work_ids),
        "finalization_input_digest": (
            aggregate.get("finalization_input_digest")
            if aggregate is not None
            else canonical_digest(
                {"process_only_layer": state.config.get("process_only_layer")}
            )
        ),
        "scientific_config_digest": state.config.get("pipeline_sha256"),
        # U-4: a COPY of the aggregate proof's values, exactly as
        # `publication_id` was copied. **Not recomputed.** The copy IS the
        # binding: it asserts "I was published against THAT aggregate", which
        # rule 1 then checks against a live re-derivation of the verified
        # image set. Recomputing here would assert only "here is my own view,
        # at my own moment" -- and a stale aggregate proof beside a fresh run
        # proof would then pass both checks independently, with nothing
        # noticing they disagree.
        "source_set_digest": (
            aggregate.get("source_set_digest")
            if aggregate is not None
            else None
        ),
        "source_image_count": (
            aggregate.get("source_image_count")
            if aggregate is not None
            else None
        ),
        "execution_epoch": execution_epoch,
        "gui_record_generation": gui_record_generation,
        "generation": gui_record_generation or execution_epoch,
        "mode": (
            "local"
            if gui_record_generation is not None or execution_epoch == "local"
            else "slurm"
        ),
        "status": "complete",
        "finalizer_succeeded": True,
        "completed_at": datetime.now(timezone.utc).isoformat(
            timespec="milliseconds"
        ),
    }
    path = run_completion_marker_path(output_dir)
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        existing = None
    # `publication_id` was minted fresh on every aggregate publication, so it
    # was the entry that made this comparison meaningful. With it gone the
    # entry would compare `None == None` and contribute nothing --
    # `source_set_digest` is the value that belongs there instead: it changes
    # exactly when the certified success set does.
    stable_keys = (
        "version",
        "inventory_digest",
        "finalization_input_digest",
        "scientific_config_digest",
        "source_set_digest",
        "status",
    )
    if isinstance(existing, dict) and all(
        existing.get(key) == payload.get(key) for key in stable_keys
    ):
        with publication_commit(commit_guard):
            return path
    atomic_write_json(path, payload, commit_guard=commit_guard)
    return path


def valid_run_completion(output_dir: Path) -> dict[str, object] | None:
    """Return current all-success run evidence, rejecting stale markers."""
    from ._cli_state_management import load_processing_state

    path = run_completion_marker_path(output_dir)
    try:
        marker = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(marker, dict) or marker.get("status") != "complete":
        return None
    try:
        state = load_processing_state(output_dir)
    except (KeyError, TypeError, ValueError):
        return None
    if state is None or not state.config.get(
        "success_markers_required", False
    ):
        return marker if marker.get("finalizer_succeeded") is True else None
    if (
        marker.get("version") != RUN_PROOF_VERSION
        or _all_accepted_images_succeeded(output_dir) is not True
    ):
        return None
    work_ids = state.config.get("work_ids", {})
    expected: dict[str, object] = {
        "inventory_digest": canonical_digest(work_ids),
        "scientific_config_digest": state.config.get("pipeline_sha256"),
    }
    if state.config.get("process_only_layer"):
        # The `publication_id = None` entry that stood here is DELETED, not
        # repointed. It asserted "a process-only run has no aggregate
        # binding"; with no such field to be absent it would compare
        # `None != None` and say nothing at all. A comparison that cannot
        # fail is worse than a deleted one, because it still reads as a guard.
        expected["finalization_input_digest"] = canonical_digest(
            {"process_only_layer": state.config.get("process_only_layer")}
        )
    else:
        aggregate = valid_aggregate_snapshot(output_dir)
        if aggregate is None:
            return None
        # U-4: the aggregate<->run binding, stated in the clear. This is the
        # live one -- five call sites in four modules read this function's
        # verdict -- so leaving it as a `None != None` tautology would stop
        # the binding being checked at all.
        expected["source_set_digest"] = aggregate.get("source_set_digest")
        expected["source_image_count"] = aggregate.get("source_image_count")
        expected["finalization_input_digest"] = aggregate.get(
            "finalization_input_digest"
        )
    if any(marker.get(key) != value for key, value in expected.items()):
        return None
    return marker
