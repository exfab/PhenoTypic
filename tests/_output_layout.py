"""Shared helpers for seeding fake CLI output directories in tests.

A PhenoTypic CLI run writes its user-facing deliverables under
``<output>/deliverables/`` (``master_measurements.*``, the
``measurements.*`` mirror, ``analysis.*``, per-feature splits,
``pipeline.json``, ``README.md``, ``dashboard.html``). Per-image artifacts
(``results/<ds>/...``), QC outputs (``qc/``), progress sidecars
(``progress/``), and run state (``processing_state.json``) stay at the
output root.

Tests that synthesize one of these layouts should route through these
helpers (which compose from the production path-builders in
``phenotypic.sdk_``) so the on-disk layout auto-tracks any future
relocation of the deliverables folder. Never hard-code
``tmp_path / "master_measurements.parquet"`` — it will silently drift.

The helpers accept either a polars or a pandas frame for the master.
"""
from __future__ import annotations

import json
from pathlib import Path
from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from phenotypic.sdk_ import (
    deliverables_dir,
    master_measurements_parquet_path,
    measurements_csv_path,
    measurements_parquet_path,
    measurements_tsv_path,
    pipeline_json_path,
    write_tsv,
    resolve_manifest_json_path,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    import polars as pl


def _ensure_deliverables(root: Path) -> Path:
    """Create ``<root>/deliverables/`` (the folder won't exist yet) and return it."""
    deliv = deliverables_dir(root)
    deliv.mkdir(parents=True, exist_ok=True)
    return deliv


def _to_polars(df: Any) -> "pl.DataFrame":
    """Coerce a pandas or polars frame to polars (for ``.write_parquet``/``.write_csv``)."""
    import polars as pl

    if isinstance(df, pl.DataFrame):
        return df
    # Assume a pandas frame (or anything polars can ingest from pandas).
    return pl.from_pandas(df)


def write_master(root: Path, master: Any, *, parquet: bool = True) -> Path:
    """Write ``master_measurements.parquet`` under ``<root>/deliverables/``.

    **Parquet only since D8.** The ``csv=`` keyword is gone with the file: the
    master is no longer the artifact a human opens, ``measurements.tsv`` is,
    and a fixture that still seeded a master CSV would be building a tree no
    version of the CLI produces.

    Args:
        root: Run output root (``tmp_path``).
        master: A polars or pandas DataFrame.
        parquet: Write the parquet master archive.

    Returns:
        The deliverables directory.
    """
    deliv = _ensure_deliverables(root)
    frame = _to_polars(master)
    if parquet:
        frame.write_parquet(master_measurements_parquet_path(root))
    return deliv


def write_measurements_mirror(
    root: Path,
    df: Any,
    *,
    csv: bool = False,
    parquet: bool = True,
    tsv: bool = True,
) -> Path:
    """Write the post-applied ``measurements.{tsv,parquet}`` mirror (and an old CSV).

    This is the frame the GUI viewer reads/curates (see CLAUDE.md
    "Master vs. mirror outputs"). Lives under ``<root>/deliverables/``.
    Finalize writes the TSV and the Parquet, never the CSV (PA8, D1), so ``csv``
    defaults to ``False``: pass ``csv=True`` only for a test about a tree an older
    finalize left, to assert the fallback or the retirement.
    """
    deliv = _ensure_deliverables(root)
    frame = _to_polars(df)
    if tsv:
        write_tsv(frame, measurements_tsv_path(root))
    if csv:
        frame.write_csv(measurements_csv_path(root))
    if parquet:
        frame.write_parquet(measurements_parquet_path(root))
    return deliv


def write_pipeline_json(root: Path, pipeline: Any) -> Path:
    """Serialize ``pipeline`` to ``<root>/deliverables/pipeline.json``.

    ``pipeline`` may be an ``ImagePipeline`` (uses ``.to_json()``) or a raw
    JSON string already produced by the caller.
    """
    _ensure_deliverables(root)
    path = pipeline_json_path(root)
    text = pipeline if isinstance(pipeline, str) else (pipeline.to_json() or "")
    path.write_text(text, encoding="utf-8")
    return path


def write_dashboard(root: Path, *, execution_mode: str = "local") -> Path:
    """Generate a real ``<root>/deliverables/dashboard.html`` via the producer."""
    from phenotypic._cli._dashboard._generator import generate_dashboard

    _ensure_deliverables(root)
    generate_dashboard(root, execution_mode=execution_mode)
    from phenotypic.sdk_ import dashboard_html_path

    return dashboard_html_path(root)


#: The real pre-#283 SLURM dashboard (``tests/fixtures/legacy_dashboard``):
#: its download tab names ``measurements.csv``.
LEGACY_SLURM_DASHBOARD = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "legacy_dashboard"
    / "slurm_dashboard_pre_tsv.html"
)


def write_legacy_slurm_dashboard(root: Path, *, mode: int = 0o640) -> Path:
    """Copy the frozen pre-#283 SLURM dashboard to ``<root>/deliverables/``.

    The page was produced by the generator as it stood before the download
    tab named the TSV, not derived from the current template, so an upgrade
    test against it does not invert its own replacements (review m10).

    Args:
        root: Output root.
        mode: Permission bits to give the copy, so a test can check that the
            upgrade keeps them.

    Returns:
        The written ``dashboard.html``.
    """
    from phenotypic.sdk_ import dashboard_html_path

    _ensure_deliverables(root)
    dashboard = dashboard_html_path(root)
    dashboard.write_bytes(LEGACY_SLURM_DASHBOARD.read_bytes())
    dashboard.chmod(mode)
    return dashboard


def assert_download_upgraded_to_tsv(dashboard: Path) -> None:
    """Assert *dashboard* is the frozen legacy page with only its download moved.

    Exactly the four download lines differ from the legacy page (the section
    title, the command ``div``, its ``getElementById`` and its URL), and none
    of them still names the CSV.

    Args:
        dashboard: An upgraded copy of :data:`LEGACY_SLURM_DASHBOARD`.
    """
    legacy = LEGACY_SLURM_DASHBOARD.read_text(encoding="utf-8").splitlines()
    html = dashboard.read_text(encoding="utf-8")
    upgraded = html.splitlines()
    assert len(upgraded) == len(legacy)
    changed = [new for old, new in zip(legacy, upgraded) if old != new]
    assert len(changed) == 4, changed
    assert "cmd-csv" not in html
    assert "'deliverables/measurements.csv'" not in html
    assert "Measurements (CSV)" not in html
    for needle in (
        "Measurements (TSV)",
        'id="cmd-tsv"',
        "getElementById('cmd-tsv')",
        "'deliverables/measurements.tsv'",
    ):
        assert sum(needle in line for line in changed) == 1, (needle, changed)


def write_complete_manifest(root: Path, *, total_images: int) -> Path:
    """Write a terminal ``manifest.json`` for a synthetic output.

    **This no longer makes a run complete, and it used to.** Spec §4.2 demotes
    the manifest out of the evidence set, so a tree whose only completion
    signal is this file resolves ``incomplete``: it binds read-only, gets a
    bounded processing inventory rather than an exhaustive one, and every GUI
    mutation on it is refused. The deleted classifier had a
    ``manifest_success`` branch that called such a tree ``coherent``; nothing
    replaces it.

    **Seven** test modules still call this. Three of them could notice, and
    all three were repointed at :func:`build_complete_viewer_run` --
    ``test_output_root.py``, ``test_results_snapshot_refresh.py`` and
    ``test_output_root_stores.py``, the only callers that mention completion,
    assurance or mutability at all. The other four still pass **because they
    assert nothing about completion**. If you add such an assertion to a
    fixture built on this helper, it will fail, and the fix is to publish the
    run rather than to weaken the assertion.

    The three are named rather than counted on purpose. An earlier draft of
    this docstring said "nine", which was true when it was measured and false
    by the time it was committed -- two of the nine were converted away from
    this helper by the same change that wrote the sentence. A count taken
    mid-change is a claim about a tree that no longer exists; a list can be
    re-checked against the one in front of you.

    Args:
        root: Synthetic CLI output root.
        total_images: Non-negative completed image count.

    Returns:
        The production-resolved manifest path.

    Raises:
        ValueError: If ``total_images`` is negative.
    """
    if total_images < 0:
        raise ValueError("total_images must be non-negative")
    manifest = resolve_manifest_json_path(root)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps(
            {
                "is_complete": True,
                "completed": total_images,
                "failed": 0,
                "total_images": total_images,
            }
        ),
        encoding="utf-8",
    )
    return manifest


#: The one dataset and the two image stems ``build_complete_run`` writes.
#: Named rather than repeated so a test can address the second image without
#: knowing how the builder spelled it.
FIXTURE_DATASET = "plate"
FIXTURE_STEMS = ("a", "b")


def _fixture_measurement_table() -> Any:
    """One embedded per-object measurement payload for a fixture store.

    Its presence is what writes ``attributes.phenotypic.tables``, which is the
    discriminator between "Stage 1 done, Stage 3 pending" and "finished, and
    the detector found nothing". A fixture store without it is a store no
    forward path produces.
    """
    import pandas as pd

    from phenotypic.schema import OBJECT
    from phenotypic.sdk_._measurement_tables import PreparedImageTables

    return PreparedImageTables(
        measurements=pd.DataFrame(
            {str(OBJECT.LABEL): [1], "Size_Area": [16.0]}
        ),
        metadata=None,
        measurement_columns=("Size_Area",),
        join_status="not_requested",
        join_keys=(),
        metadata_snapshot_sha256="",
    )


def _promote_minimal_store(
    root: Path, *, dataset: str, stem: str, work_id: str
) -> Path:
    """Promote one real 8x8 OME-Zarr store with an embedded table.

    Through :meth:`Image.save2zarr`, so the store is built the way the writer
    builds one -- arrays, then ``OME/zarr.json``, then the root ``zarr.json``
    last. Hand-assembling the directory would produce a tree that keeps
    validating after the store format changes.

    The table is passed to the promote rather than written afterwards, which
    is decision **D-A**: per-store tables are written in the store's original
    ``.part``, before the root, so no artifact carrying a content proof is
    ever mutated.
    """
    import numpy as np

    from phenotypic import Image
    from phenotypic.sdk_ import zarr_store_path

    store = zarr_store_path(root, dataset, stem)
    store.parent.mkdir(parents=True, exist_ok=True)
    return Image(np.zeros((8, 8, 3), dtype=np.uint8)).save2zarr(
        store,
        work_id=work_id,
        measurement_table=_fixture_measurement_table(),
    )


def _write_overlay(root: Path, *, dataset: str, stem: str) -> Path:
    """Write one overlay PNG at the production-resolved path.

    A real PNG, not a stub: the overlay is marker-bound, so its bytes are what
    ``valid_image_success`` digests, and a test that tampers with it needs a
    file whose content actually changed.
    """
    import numpy as np
    from PIL import Image as PILImage

    from phenotypic.sdk_ import dataset_overlays_dir

    overlays = dataset_overlays_dir(root, dataset)
    overlays.mkdir(parents=True, exist_ok=True)
    path = overlays / f"{stem}.png"
    pixels = np.zeros((8, 8, 3), dtype=np.uint8)
    pixels[:4, :4, 0] = 255
    PILImage.fromarray(pixels).save(path)
    return path


def _fixture_measurements_frame(
    work_ids: dict[str, dict[str, str]],
    *,
    viewer_bindable: bool = False,
    size_area: float = 16.0,
) -> Any:
    """Return the master/mirror frame matching ``work_ids``' inventory.

    Args:
        work_ids: ``{dataset: {image name: work id}}``.
        viewer_bindable: Also carry ``Metadata_ImageName``, the key
            ``OutputRoot.discover`` requires (``_ensure_required_columns``).
        size_area: The one measurement value, so a caller can re-finalize
            the same inventory into different bytes.
    """
    import polars as pl

    from phenotypic.schema import OBJECT

    rows = [
        {
            "Metadata_Dataset": dataset,
            "Metadata_ImageFile": image_name,
            **({"Metadata_ImageName": image_name} if viewer_bindable else {}),
            str(OBJECT.LABEL): 1,
            "Size_Area": size_area,
        }
        for dataset, images in work_ids.items()
        for image_name in images
    ]
    return pl.DataFrame(rows)


def write_processing_state(
    root: Path,
    *,
    work_ids: dict[str, dict[str, str]],
    pipeline_sha256: str = "a" * 64,
    metadata_sha256: str = "b" * 64,
    process_only_layer: str | None = None,
) -> Path:
    """Write ``processing_state.json`` through the production writer.

    Carries the schema-3 config a marker-authorized run has: ``work_ids``,
    ``success_markers_required``, and the four fields the run identity's
    digests are composed from (``pipeline_sha256`` is
    ``scientific_config_digest``; ``metadata_sha256``,
    ``include_dataset_column`` and ``no_qc`` are the finalization inputs).

    Args:
        root: Run output root.
        work_ids: ``{dataset: {image filename: work id}}`` -- the accepted
            inventory, which is one of spec §4.1's three written authorities.
        pipeline_sha256: The scientific-config digest to record.
        metadata_sha256: The metadata snapshot digest to record.
        process_only_layer: The exported layer for a ``--mode process``
            run. A process run publishes **no aggregate proof**, so three of
            rule 1's five comparisons are inapplicable for it rather than
            merely different, and its ``finalization_input_digest`` digests
            this value instead of the join inputs. ``None`` is a full run.

    Returns:
        The written state file's path.
    """
    from datetime import datetime

    from phenotypic._cli._cli_state_management import save_processing_state
    from phenotypic._cli._cli_types import DatasetState, ProcessingState

    now = datetime.now()
    state = ProcessingState(
        version="3.0.0",
        pipeline_path=pipeline_json_path(root),
        input_path=root / "input",
        output_dir=root,
        timestamp=now,
        execution_mode="local",
        last_updated=now,
        datasets={
            dataset: DatasetState(initial_images=set(images))
            for dataset, images in work_ids.items()
        },
        config={
            "success_markers_required": True,
            "work_ids": work_ids,
            # Signal 4 fires on `work_ids` present with `restart_epoch`
            # absent -- a shape no real run produces, because
            # `_cli_state_management.py:279` writes the epoch alongside the
            # inventory. Without this the fixture built a tree the schema
            # gate classifies CONVERT, which cost nothing while the gate was
            # unarmed and became a live refusal the moment P3 armed it.
            # A fixture that is unfaithful in a direction nothing checks is
            # a latent failure waiting for the check to arrive.
            "restart_epoch": 0,
            "processing_generation": "fixture-generation",
            "pipeline_sha256": pipeline_sha256,
            "metadata_sha256": metadata_sha256,
            "include_dataset_column": True,
            "no_qc": False,
            "process_only_layer": process_only_layer,
        },
    )
    return save_processing_state(state, root)


def bump_scientific_config_digest(
    root: Path, *, digest: str = "c" * 64
) -> str:
    """Change the run's identity by rewriting ``config.pipeline_sha256``.

    The run identity is composed from ``processing_state.json``'s ``config``
    block, **not** from ``deliverables/pipeline.json`` -- editing the latter
    changes no identity token and no digest. Tests that need "the same tree
    under a new identity" must come through here.

    Args:
        root: Run output root.
        digest: The replacement ``scientific_config_digest``.

    Returns:
        The digest written.
    """
    from phenotypic.sdk_ import resolve_processing_state_path

    path = resolve_processing_state_path(root)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["config"]["pipeline_sha256"] = digest
    path.write_text(json.dumps(payload), encoding="utf-8")
    return digest


def _publish_success_marker(
    output: Path,
    *,
    dataset: str,
    stem: str,
    work_id: str,
    mode: str,
    artifacts: dict[str, Path],
) -> None:
    """Publish one image's success marker in the fixtures' single marker shape.

    Every fixture publisher routes its marker through here, whatever artifacts it
    certifies, so no two fixtures publish differently shaped images.
    """
    from phenotypic._cli._cli_completion import publish_image_success

    publish_image_success(
        output,
        work_id=work_id,
        dataset=dataset,
        relative_image_path=f"{stem}.tif",
        image_stem=stem,
        mode=mode,
        attempt_id=f"attempt-{stem}",
        # `lifecycle_epoch` is the name, permanently. An earlier comment here
        # promised `scheduler_epoch` "from P2 Task 4 onward"; §5.1's five-token
        # collapse was WITHDRAWN, so that rename never happened and the writers
        # keep this name. `scheduler_epoch` survives only on the reader side
        # (`RunIdentity.scheduler_epoch`) -- see the drift register's entry 24.
        lifecycle_epoch="local",
        artifacts=artifacts,
    )


def _publish_one_image(
    output: Path,
    *,
    stem: str,
    mode: str,
    with_overlay: bool = True,
    dataset: str = FIXTURE_DATASET,
) -> None:
    """Promote one image's artifacts and publish its success marker.

    Marker-last, artifacts first -- the publication contract's own order.
    Factored out so ``build_complete_run`` and :func:`extend_complete_run`
    cannot drift into publishing two different shapes of image.
    """
    work_id = f"work-{stem}"
    store = _promote_minimal_store(
        output, dataset=dataset, stem=stem, work_id=work_id
    )
    artifacts = {"store": store}
    if with_overlay:
        artifacts["overlay"] = _write_overlay(
            output, dataset=dataset, stem=stem
        )
    _publish_success_marker(
        output, dataset=dataset, stem=stem, work_id=work_id, mode=mode, artifacts=artifacts
    )


def build_complete_run(
    tmp_path: Path,
    *,
    stems: Sequence[str] = FIXTURE_STEMS,
    process_only_layer: str | None = None,
) -> Path:
    """Return an output tree whose deep verdict is ``complete``.

    Deliberately minimal: two images in one dataset, each with a promoted
    store, an embedded measurement table and an overlay; a success marker for
    each; an aggregate proof; a run proof. Anything more makes a failing test
    hard to read.

    Built by calling the **real** publishers, never by hand-writing JSON: a
    fixture that hand-writes the format under test keeps passing after the
    format changes, which is the failure mode this whole plan is about. P3
    swaps ``publish_image_success`` for the record writer and this function
    does not change.

    The publication order is the contract's own -- artifacts, then per-image
    markers, then state, then the aggregated outputs, then the aggregate
    proof, then the run proof. Reordering it would build a tree no run
    produces.

    Args:
        tmp_path: A directory to build under. ``<tmp_path>/run`` is created.
        stems: The image stems to publish. Parameterized so a test can ask
            what happens to a cost *as the image count grows* -- the only
            honest way to assert that the shallow path does not re-hash
            per-image artifacts, since a fixed bound on one tree size cannot
            distinguish "constant" from "small".
        process_only_layer: When set, build a ``--mode process`` tree
            instead: overlays, master, mirror and the aggregate proof are all
            absent, because a process run publishes none of them.

    Returns:
        The run output root.
    """
    from phenotypic._cli._cli_completion import (
        publish_aggregate_snapshot,
        publish_run_completion_evidence,
    )

    output = tmp_path / "run"
    output.mkdir(parents=True, exist_ok=True)
    work_ids = {
        FIXTURE_DATASET: {f"{stem}.tif": f"work-{stem}" for stem in stems}
    }
    mode = "process" if process_only_layer else "full"

    for stem in stems:
        _publish_one_image(
            output,
            stem=stem,
            mode=mode,
            with_overlay=process_only_layer is None,
        )

    write_processing_state(
        output, work_ids=work_ids, process_only_layer=process_only_layer
    )
    if process_only_layer is None:
        frame = _fixture_measurements_frame(work_ids)
        write_master(output, frame)
        write_measurements_mirror(output, frame)
        # The master was built from `work_ids` two lines up, so that is the
        # set the proof asserts. Taken from the fixture's own data rather
        # than re-derived from live state: a fixture that asked the tree what
        # it currently authorizes could not build a run whose proof and master
        # deliberately DISAGREE, which is what several readers are tested on.
        publish_aggregate_snapshot(
            output,
            source_work_ids=[
                work_id
                for images in work_ids.values()
                for work_id in images.values()
            ],
        )
    publish_run_completion_evidence(output, execution_epoch="local")
    return output


def build_complete_viewer_run(
    root: Path,
    *,
    frame: Any | None = None,
    stems: Sequence[str] = FIXTURE_STEMS,
    pipeline: Any | None = None,
    complete: bool = True,
    dataset: str = FIXTURE_DATASET,
    with_overlay: bool = True,
    write_outputs: bool = True,
) -> Path:
    """A published run whose master the **results viewer** can actually bind.

    :func:`build_complete_run` writes a master keyed on
    ``Metadata_ImageFile``. ``OutputRoot.discover`` requires
    ``Metadata_ImageName`` (``_filtered_state.KEY_IMAGE_FILE``) and raises
    otherwise, so a viewer test cannot use that fixture at all. Rather than
    change the frame under ``build_complete_run``'s nine existing importers,
    this takes the frame from the caller -- viewer tests also need columns the
    CLI fixture has no reason to carry (``Object_Label``, ``Centroid``,
    ``Metadata_Row``/``Column``).

    Everything else is identical, including the order, which is the
    publication contract's own: per-image records, then processing state, then
    the aggregated outputs, then the aggregate proof, then the run proof.
    Publishing the master *after* the proof would fence bytes that no longer
    exist.

    Args:
        root: Directory to build the run in. Created if absent.
        frame: The master/mirror frame. Must carry ``Metadata_Dataset`` and
            ``Metadata_ImageName`` or discovery will refuse it. Required
            unless ``write_outputs`` is ``False``.
        stems: Image stems to publish, under :data:`FIXTURE_DATASET`.
        pipeline: Optional pipeline for ``deliverables/pipeline.json``.
        dataset: Dataset name to publish under. Defaults to
            :data:`FIXTURE_DATASET`; pass it when a caller's frame and
            fixtures are keyed on a different one.
        write_outputs: When ``False``, the master and mirror already on disk
            are left exactly as they are and only the proofs are published.
            Use it when a caller has already written them -- or mutated them,
            as curation does -- since the aggregate proof fences those bytes
            by content and rewriting them afterwards would invalidate it.
        with_overlay: Whether each image declares an overlay artifact. Pass
            ``False`` when the caller writes its own overlay files -- a
            declared artifact is fenced by content, so overwriting one after
            publication invalidates that image's record.
        complete: When ``False``, the last stem's image record is removed
            after publication -- the state a run killed between promoting a
            store and publishing its proof leaves, and the one the verdict
            ladder must call ``incomplete``.

    Returns:
        ``root``.
    """
    from phenotypic._cli._cli_completion import (
        publish_aggregate_snapshot,
        publish_run_completion_evidence,
    )
    from phenotypic.sdk_ import image_record_path

    root.mkdir(parents=True, exist_ok=True)
    work_ids = {dataset: {f"{stem}.tif": f"work-{stem}" for stem in stems}}
    for stem in stems:
        _publish_one_image(
            root,
            stem=stem,
            mode="full",
            dataset=dataset,
            with_overlay=with_overlay,
        )
    write_processing_state(root, work_ids=work_ids)

    if write_outputs:
        if frame is None:
            raise ValueError("frame is required unless write_outputs=False")
        write_master(root, frame)
        write_measurements_mirror(root, frame)
    if pipeline is not None:
        write_pipeline_json(root, pipeline)

    publish_aggregate_snapshot(
        root, source_work_ids=[f"work-{stem}" for stem in stems]
    )
    publish_run_completion_evidence(root, execution_epoch="local")
    if not complete:
        image_record_path(root, dataset, stems[-1]).unlink()
    return root


def publish_complete_run_over_outputs(root: Path, *, total_images: int) -> Path:
    """Publish a complete run over the master and mirror a fixture already wrote.

    :func:`build_complete_viewer_run` builds a run from nothing. Fixtures that
    hand-craft their own master frame, overlays or stores need the opposite:
    completion evidence for exactly what is on disk, without rewriting any of
    it. The ``(dataset, image)`` inventory is read from the master, and each
    image's success marker certifies the pixel source the fixture provided:

    * a store the fixture wrote is certified as-is, so a real multiscale store
      survives;
    * otherwise an overlay the fixture wrote is certified and **no store is
      created** -- the Results viewer crops from a store in preference to an
      overlay, so promoting one would silently change what the fixture renders;
    * only an image with neither gets a minimal promoted store.

    Publication follows the contract's own order: per-image success markers,
    then processing state, then the aggregate proof, then the run proof.

    Args:
        root: Run output root whose ``deliverables/`` already holds the master
            parquet and the ``measurements.{tsv,parquet}`` mirror.
        total_images: The number of images the fixture meant to publish,
            asserted against the master so a fixture cannot drift silently.

    Returns:
        ``root``.

    Raises:
        FileNotFoundError: If a core aggregate file is missing.
        AssertionError: If the master's image count differs from ``total_images``,
            or two of its images in one dataset share a stem.
    """
    import polars as pl

    from phenotypic._cli._cli_completion import (
        publish_aggregate_snapshot,
        publish_run_completion_evidence,
    )
    from phenotypic.sdk_ import dataset_overlays_dir, zarr_store_path

    core = {
        "master parquet": master_measurements_parquet_path(root),
        "measurements TSV": measurements_tsv_path(root),
        "measurements parquet": measurements_parquet_path(root),
    }
    missing = [name for name, path in core.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"cannot publish a complete run over {root}: missing {missing}; write "
            "the master with write_master and the mirror with write_measurements_mirror"
        )
    images = (
        pl.read_parquet(core["master parquet"])
        .select("Metadata_Dataset", "Metadata_ImageName")
        .unique()
        .sort(["Metadata_Dataset", "Metadata_ImageName"])
    )
    assert images.height == total_images, (
        f"master lists {images.height} images, fixture declared {total_images}"
    )
    keys = [(dataset, Path(str(image)).stem) for dataset, image in images.iter_rows()]
    shared = sorted(key for key, count in Counter(keys).items() if count > 1)
    assert not shared, (
        f"master images share a stem within a dataset {shared}; each image needs its own work id"
    )
    work_ids: dict[str, dict[str, str]] = {}
    for dataset, stem in keys:
        work_id = f"work-{dataset}-{stem}"
        store = zarr_store_path(root, dataset, stem)
        overlay = dataset_overlays_dir(root, dataset) / f"{stem}.png"
        if (store / "zarr.json").is_file():
            artifacts = {"store": store}
        elif overlay.is_file():
            artifacts = {"overlay": overlay}
        else:
            artifacts = {
                "store": _promote_minimal_store(
                    root, dataset=dataset, stem=stem, work_id=work_id
                )
            }
        _publish_success_marker(
            root, dataset=dataset, stem=stem, work_id=work_id, mode="full", artifacts=artifacts
        )
        work_ids.setdefault(dataset, {})[f"{stem}.tif"] = work_id
    write_processing_state(root, work_ids=work_ids)
    publish_aggregate_snapshot(
        root,
        source_work_ids=[
            work_id for per_dataset in work_ids.values() for work_id in per_dataset.values()
        ],
    )
    publish_run_completion_evidence(root, execution_epoch="local")
    return root


def extend_complete_run(root: Path, *, stem: str) -> Path:
    """Add one more fully published image to a complete run, and re-prove it.

    The rolling-input case: a new image arrives, is processed, and the run is
    re-published over the larger inventory. Everything downstream of the
    inventory moves with it -- ``work_ids``, the master, the mirror, the
    aggregate proof and the run proof -- because a fixture that moved only
    some of them would build a tree no run produces and would prove the wrong
    thing about which comparison noticed.

    Args:
        root: An output root previously built by :func:`build_complete_run`.
        stem: The stem to add. Must not already be present.

    Returns:
        ``root``, for chaining.
    """
    from phenotypic._cli._cli_completion import (
        publish_aggregate_snapshot,
        publish_run_completion_evidence,
    )
    from phenotypic.sdk_ import resolve_processing_state_path

    payload = json.loads(
        resolve_processing_state_path(root).read_text(encoding="utf-8")
    )
    work_ids = payload["config"]["work_ids"]
    assert f"{stem}.tif" not in work_ids[FIXTURE_DATASET], stem

    _publish_one_image(root, stem=stem, mode="full")
    work_ids[FIXTURE_DATASET][f"{stem}.tif"] = f"work-{stem}"
    write_processing_state(root, work_ids=work_ids)
    frame = _fixture_measurements_frame(work_ids)
    write_master(root, frame)
    write_measurements_mirror(root, frame)
    # The EXTENDED set -- the master was just rewritten over it. A proof left
    # on the pre-extension set would make this fixture build the stale tree
    # that `test_partial_aggregate_becomes_stale_when_new_success_appears`
    # constructs deliberately, and every caller of `extend_complete_run`
    # expects a *current* run.
    publish_aggregate_snapshot(
        root,
        source_work_ids=[
            work_id
            for images in work_ids.values()
            for work_id in images.values()
        ],
    )
    publish_run_completion_evidence(root, execution_epoch="local")
    return root


def bump_metadata_snapshot_digest(
    root: Path, *, digest: str = "d" * 64
) -> str:
    """Change the run's finalization inputs by rewriting the metadata digest.

    The counterpart to :func:`bump_scientific_config_digest`, and it exists
    for the same reason: the run identity and the proofs are composed from
    ``processing_state.json``'s ``config`` block, so **editing
    ``deliverables/metadata.csv`` changes nothing**. ``config.metadata_sha256``
    is the value the finalization-input digest is built from, and rewriting
    it is what a metadata change looks like to every reader.

    Args:
        root: Run output root.
        digest: The replacement metadata snapshot digest.

    Returns:
        The digest written.
    """
    from phenotypic.sdk_ import resolve_processing_state_path

    path = resolve_processing_state_path(root)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["config"]["metadata_sha256"] = digest
    path.write_text(json.dumps(payload), encoding="utf-8")
    return digest


def build_incomplete_run(tmp_path: Path) -> Path:
    """The same tree with the second image's success marker removed.

    Removing the **marker** rather than the artifacts is deliberate: it is the
    state a run killed between promoting a store and publishing its proof
    actually leaves, and the one the verdict ladder has to call ``incomplete``
    rather than ``complete``.

    Args:
        tmp_path: A directory to build under.

    Returns:
        The run output root.
    """
    from phenotypic.sdk_ import image_record_path

    output = build_complete_run(tmp_path)
    # The RECORD, not the legacy marker. P3's clean break (D1) moved the
    # per-image publication from `image_complete/` to `images/`, and this
    # fixture's whole job is removing one image's publication -- so it has to
    # remove the one the publisher now writes.
    #
    # `unlink()` without `missing_ok` on purpose: the bare call is an
    # assertion that the publication was there to remove. Pointed at the old
    # path it raised FileNotFoundError, which is how this surfaced; pointed at
    # a `missing_ok=True` call it would have built a *complete* run named
    # "incomplete" and every caller would have tested the wrong thing.
    image_record_path(output, FIXTURE_DATASET, FIXTURE_STEMS[1]).unlink()
    return output


def authorize_measurements(
    root: Path, stem: str, *, projectable: bool = True
) -> None:
    """Make one image a master source, optionally one the master must skip.

    The fixture's own records declare a store and an overlay but no
    ``measurements`` artifact, so nothing in a :func:`build_complete_run` tree
    is ever selected as a master source. This adds the artifact that selects
    it -- the key ``authorized_measurement_sources`` picks on -- so the
    exclusion the projection makes is reachable at all.

    **This module's one sanctioned hand-edit** (against the real-publishers
    rule in :func:`build_complete_run`'s docstring). With
    ``projectable=False`` the store's run's ``measurements`` descriptor is
    popped from the store's root ``zarr.json``: ``table.parquet`` stays on
    disk with nothing declaring the column list to project it onto. No writer
    produces such a store -- it is what a finalize's projection *excludes*,
    so it can only be built by hand -- and
    ``tests/unit/cli/test_finalize_run.py::_strip_measurement_descriptor``
    builds the same shape for the same reason. Removing the descriptor
    rewrites the store root and so invalidates the record that fingerprints
    it, which is why the record is republished afterwards through the real
    publisher either way -- without that the image stops being verified and
    the tree would be incomplete for an unrelated reason.

    Args:
        root: Run output root holding a promoted store and overlay for
            ``stem`` under :data:`FIXTURE_DATASET`.
        stem: The image stem.
        projectable: ``False`` to leave the store unprojectable.
    """
    from phenotypic._cli._cli_completion import publish_image_success
    from phenotypic.sdk_ import (
        atomic_write_json,
        dataset_overlays_dir,
        latest_measurement_run,
        zarr_store_path,
    )
    from phenotypic.sdk_.ngff_ import (
        MEASUREMENT_TABLE_GROUP,
        STORE_ROOT_JSON,
        PhenotypicAttr,
    )

    store = zarr_store_path(root, FIXTURE_DATASET, stem)
    run = latest_measurement_run(store)
    assert run is not None, f"{store} declares no measurements table"
    table = run.measurements_path()
    if not projectable:
        root_json = store / STORE_ROOT_JSON
        payload = json.loads(root_json.read_text(encoding="utf-8"))
        payload["attributes"][PhenotypicAttr.ROOT][PhenotypicAttr.TABLES][
            "runs"
        ][run.run_id].pop(MEASUREMENT_TABLE_GROUP)
        atomic_write_json(root_json, payload)
    publish_image_success(
        root,
        work_id=f"work-{stem}",
        dataset=FIXTURE_DATASET,
        relative_image_path=f"{stem}.tif",
        image_stem=stem,
        mode="full",
        attempt_id=f"attempt-{stem}",
        lifecycle_epoch="local",
        artifacts={
            "store": store,
            "measurements": table,
            "overlay": dataset_overlays_dir(root, FIXTURE_DATASET)
            / f"{stem}.png",
        },
    )


def publish_verified_image(
    root: Path, stem: str, *, projectable: bool = True, process: bool = False
) -> None:
    """Publish one image of a run the way a run that measured it does.

    The store, the overlay and the record (:func:`_publish_one_image`), then
    -- for a full run -- the record's ``measurements`` artifact
    (:func:`authorize_measurements`), so the image is a master source as every
    forward image is. A process image has no overlay and no master, so it
    stops at the record.
    """
    _publish_one_image(
        root,
        stem=stem,
        mode="process" if process else "full",
        with_overlay=not process,
    )
    if not process:
        authorize_measurements(root, stem, projectable=projectable)


def record_terminal_failure(root: Path, stem: str) -> None:
    """Journal one terminal failure for ``stem``, through the real writer.

    No record, one journal row: what a terminal scientific failure leaves.
    ``append_terminal_failure`` refuses while the image's record still
    validates, so the return is asserted -- a test depending on a ``failed``
    verdict cannot then pass for the wrong reason.
    """
    from phenotypic._cli._cli_failure_tracker import append_terminal_failure

    assert append_terminal_failure(
        root,
        work_id=f"work-{stem}",
        dataset=FIXTURE_DATASET,
        relative_image_path=f"{stem}.tif",
        failed_stage="measure",
        exception=ValueError("no colonies detected"),
        attempt_id=f"attempt-{stem}",
        lifecycle_epoch="local",
    ), f"append_terminal_failure refused {stem}: its record still validates"


def build_run_with_failures(
    tmp_path: Path,
    *,
    failed_stems: Sequence[str] = ("b",),
    unresolved_stems: Sequence[str] = (),
    unprojectable_stems: Sequence[str] = (),
    late_stems: Sequence[str] = (),
    process_only_layer: str | None = None,
    viewer_bindable: bool = False,
) -> Path:
    """Return an output tree a run that ended with terminal failures leaves.

    The inventory is :data:`FIXTURE_STEMS` plus every named stem, in one
    dataset, :data:`FIXTURE_DATASET`, so a store is named ``plate/<stem>``.
    Each stem is exactly one of:

    * **failed**: a terminal-failure journal row and no record;
    * **unresolved**: neither (an image never attempted);
    * **verified** (every other stem): published by
      :func:`publish_verified_image`. An *unprojectable* stem is verified
      through ``authorize_measurements(projectable=False)``: its record
      authorizes a table its store declares no column list for, as a real
      exclusion leaves it. A *late* stem is verified and projectable but
      published after the aggregate proof: the rolling-input gap.

    Publication follows the contract's own order. With
    ``process_only_layer`` there is no master, mirror or aggregate proof (a
    process run publishes none); with no verified stem there is no aggregate
    proof either (``publish_aggregate_snapshot`` refuses zero successes).
    Otherwise the master and the mirror are written over, and the aggregate
    proof certifies, the verified stems **minus** the unprojectable and late
    ones -- the set a finalize that excluded those stores, or ran before the
    late ones verified, publishes. No run proof is ever written: the writer
    refuses one while any image failed.

    The mirror goes through :func:`write_measurements_mirror`'s default, so
    the builder follows whatever files finalize writes.

    Args:
        tmp_path: A directory to build under. ``<tmp_path>/run`` is created.
        failed_stems: Stems that failed terminally.
        unresolved_stems: Stems with no record and no failure.
        unprojectable_stems: Verified stems whose store the projection
            excludes.
        late_stems: Verified stems published after the aggregate proof.
        process_only_layer: Build a ``--mode process`` tree exporting this
            layer instead.
        viewer_bindable: Give the master and mirror ``Metadata_ImageName``
            so ``OutputRoot.discover`` can bind the tree (the snapshot badge
            tests); off by default so every other caller's bytes are as
            before.

    Returns:
        The run output root.
    """
    from phenotypic._cli._cli_completion import publish_aggregate_snapshot

    output = tmp_path / "run"
    output.mkdir(parents=True, exist_ok=True)
    stems = list(
        dict.fromkeys(
            [
                *FIXTURE_STEMS,
                *failed_stems,
                *unresolved_stems,
                *unprojectable_stems,
                *late_stems,
            ]
        )
    )
    unpublished = set(failed_stems) | set(unresolved_stems)
    process = process_only_layer is not None
    on_time = [
        s for s in stems if s not in unpublished and s not in late_stems
    ]
    for stem in on_time:
        publish_verified_image(
            output,
            stem,
            projectable=stem not in unprojectable_stems,
            process=process,
        )
    write_processing_state(
        output,
        work_ids={FIXTURE_DATASET: {f"{s}.tif": f"work-{s}" for s in stems}},
        process_only_layer=process_only_layer,
    )
    for stem in failed_stems:
        record_terminal_failure(output, stem)

    sources = [s for s in on_time if s not in unprojectable_stems]
    if not process and on_time:
        frame = _fixture_measurements_frame(
            {FIXTURE_DATASET: {f"{s}.tif": f"work-{s}" for s in sources}},
            viewer_bindable=viewer_bindable,
        )
        write_master(output, frame)
        write_measurements_mirror(output, frame)
        publish_aggregate_snapshot(
            output, source_work_ids=[f"work-{s}" for s in sources]
        )
    for stem in late_stems:
        publish_verified_image(output, stem, process=process)
    return output


def restart_and_fail_everything(
    root: Path, *, clear_deliverables: bool = False
) -> None:
    """``--restart`` over a once-published tree, then every image fails.

    ``clear_machine_state`` is the restart's own clearing function: it removes
    ``.phenotypic/`` (records and marker included) except the append-only
    failure journal, and keeps ``deliverables/`` -- so an earlier
    generation's master and mirror survive beside zero verified images (spec
    PA4 step 4, plan re-review R3-I2). Each image without a journal row then
    fails through :func:`record_terminal_failure`.

    Args:
        root: An output tree :func:`build_run_with_failures` built.
        clear_deliverables: Also remove ``deliverables/``, the state an
            all-failed run with no earlier generation leaves.
    """
    import shutil

    from phenotypic._cli._cli_failure_tracker import read_terminal_failures
    from phenotypic.sdk_ import (
        clear_machine_state,
        deliverables_dir,
        resolve_processing_state_path,
    )

    work_ids = json.loads(
        resolve_processing_state_path(root).read_text(encoding="utf-8")
    )["config"]["work_ids"]
    failed = {record.work_id for record in read_terminal_failures(root)}
    assert clear_machine_state(root)
    if clear_deliverables:
        shutil.rmtree(deliverables_dir(root))
    write_processing_state(root, work_ids=work_ids)
    for image in work_ids[FIXTURE_DATASET]:
        stem = image.removesuffix(".tif")
        if f"work-{stem}" not in failed:
            record_terminal_failure(root, stem)



def enforced_descriptors_match(root: Path, names: set[str]) -> bool:
    """Whether each named aggregate-proof descriptor still fences its bytes.

    Reads ``required_outputs`` from the aggregate publication marker and asks
    :func:`phenotypic.sdk_._run_state.fenced_artifact_path` about each name,
    so a curation test can show the descriptors no GUI writer owns survive a
    write.
    """
    from phenotypic.sdk_ import aggregate_publication_marker_path
    from phenotypic.sdk_._run_state import fenced_artifact_path

    outputs = json.loads(
        aggregate_publication_marker_path(root).read_text(encoding="utf-8")
    )["required_outputs"]
    resolved = root.resolve()
    return all(
        fenced_artifact_path(resolved, outputs[name]) is not None
        for name in names
    )

def seed_output_dir(
    root: Path,
    master: Any,
    *,
    pipeline: Any | None = None,
    mirror: Any | None = None,
    dashboard: bool = False,
    results_dataset: str | None = None,
) -> Path:
    """Seed a fake CLI output directory under ``root``.

    Writes the master archive (always), and optionally the measurements
    mirror, ``pipeline.json``, a real ``dashboard.html``, and an empty
    per-image ``results/<dataset>/`` tree (so the shell classifier
    recognizes ``root`` as a CLI output).

    Args:
        root: Run output root (``tmp_path`` or a subdir of it).
        master: Master DataFrame (polars or pandas).
        pipeline: Optional ``ImagePipeline`` or JSON string for
            ``pipeline.json``.
        mirror: Optional frame for ``measurements.{tsv,parquet}``. If
            ``None`` and ``master`` is given, no mirror is written (callers
            that need the mirror to match the master should pass it
            explicitly).
        dashboard: When True, generate a real ``dashboard.html``.
        results_dataset: When set, create ``results/<dataset>/`` at the
            root so the classifier's ``is_cli_output`` check passes.

    Returns:
        ``root`` (the output dir), for chaining.
    """
    write_master(root, master)
    if mirror is not None:
        write_measurements_mirror(root, mirror)
    if pipeline is not None:
        write_pipeline_json(root, pipeline)
    if dashboard:
        write_dashboard(root)
    if results_dataset is not None:
        (root / "results" / results_dataset).mkdir(parents=True, exist_ok=True)
    return root
