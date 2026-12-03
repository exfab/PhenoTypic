"""Tests for the durable CurationLabels store."""

import json
from pathlib import Path

import polars as pl
import pytest

import phenotypic.sdk_ as tools_
from phenotypic.sdk_ import BundleLayout
from phenotypic._gui.results_viewer._curation_labels import (
    CurationLabels,
    sanitize_category,
)
from phenotypic.schema import ErrorCategory
from phenotypic.schema import IMAGE


def _layout(tmp_path: Path) -> BundleLayout:
    """Full-run-style layout rooted at ``tmp_path`` (deliverables under it).

    Keeps every ``tools_.*_path(tmp_path)`` assertion resolving to the same
    on-disk locations the old ``CurationLabels.load(_layout(tmp_path), ...)`` used.
    """
    return BundleLayout(deliverables_base=tmp_path / "deliverables", output_root=tmp_path)


def _master(n: int = 4) -> pl.DataFrame:
    """A minimal master frame: n objects in one image, distinct centroids."""
    return pl.DataFrame(
        {
            str(IMAGE.IMAGE_NAME): ["plateA"] * n,
            "Metadata_Dataset": ["ds1"] * n,
            "Object_Label": list(range(1, n + 1)),
            "Bbox_CenterRR": [10.0 * i for i in range(1, n + 1)],
            "Bbox_CenterCC": [20.0 * i for i in range(1, n + 1)],
            "Size_Area": [100.0 * i for i in range(1, n + 1)],
        }
    )


def test_sanitize_category():
    assert sanitize_category("  Halo Effect! ") == "halo_effect"
    assert sanitize_category("../etc") == "etc"
    assert sanitize_category("###") == ""


def test_load_empty_when_nothing_on_disk(tmp_path: Path):
    store = CurationLabels.load(_layout(tmp_path), _master())
    assert store.labels == {}
    assert store.categories()[: len(ErrorCategory.labels())] == ErrorCategory.labels()
    assert store.rekey_report.total == 0


def test_load_normalizes_legacy_durable_key_without_rewriting_disk(tmp_path: Path):
    legacy_image_name = "MetadataImage_ImageName"
    master = _master().rename({str(IMAGE.IMAGE_NAME): legacy_image_name})
    labels = pl.DataFrame(
        {
            legacy_image_name: ["plateA"],
            "Object_Label": [2],
            "Curation_Category": ["debris"],
            "Bbox_CenterRR": [20.0],
            "Bbox_CenterCC": [40.0],
        }
    )
    path = tools_.curation_labels_parquet_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    labels.write_parquet(path)
    before = path.read_bytes()

    store = CurationLabels.load(_layout(tmp_path), master)

    assert store.labels == {("plateA", 2): "debris"}
    assert path.read_bytes() == before
    assert master.columns[0] == legacy_image_name


def test_load_blocks_conflicting_durable_key_spellings_without_rewrite(
    tmp_path: Path,
) -> None:
    labels = pl.DataFrame(
        {
            "MetadataImage_ImageName": ["plateA"],
            str(IMAGE.IMAGE_NAME): ["different.png"],
            "Object_Label": [2],
            "Curation_Category": ["debris"],
            "Bbox_CenterRR": [20.0],
            "Bbox_CenterCC": [40.0],
        }
    )
    path = tools_.curation_labels_parquet_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    labels.write_parquet(path)
    before = path.read_bytes()

    with pytest.raises(ValueError, match="conflicting non-null values"):
        CurationLabels.load(_layout(tmp_path), _master())

    assert path.read_bytes() == before


def test_register_custom_category_persists_and_dedupes(tmp_path: Path):
    store = CurationLabels.load(_layout(tmp_path), _master())
    token = store.register_custom_category("Halo Effect")
    assert token == "halo_effect"
    assert "halo_effect" in store.categories()
    # idempotent
    assert store.register_custom_category("halo_effect") == "halo_effect"
    assert store.custom_categories.count("halo_effect") == 1
    # reloads from disk
    reloaded = CurationLabels.load(_layout(tmp_path), _master())
    assert "halo_effect" in reloaded.custom_categories


def test_register_rejects_core_collision_and_empty(tmp_path: Path):
    store = CurationLabels.load(_layout(tmp_path), _master())
    with pytest.raises(ValueError):
        store.register_custom_category("debris")  # core token
    with pytest.raises(ValueError):
        store.register_custom_category("###")  # sanitizes to empty


def test_mark_writes_all_derived_outputs(tmp_path: Path):
    store = CurationLabels.load(_layout(tmp_path), _master())
    store.mark("plateA", 2, "background_noise")

    # label recorded + fingerprint captured from master
    assert store.labels[("plateA", 2)] == "background_noise"
    assert store.fingerprints[("plateA", 2)] == (20.0, 40.0)

    # curated mirror drops the marked object
    curated = pl.read_parquet(tools_.measurements_parquet_path(tmp_path))
    assert curated.height == 3
    assert 2 not in curated.get_column("Object_Label").to_list()

    # per-category parquet contains exactly the marked object
    errs = pl.read_parquet(
        tools_.error_category_parquet_path(tmp_path, "background_noise")
    )
    assert errs.get_column("Object_Label").to_list() == [2]
    assert errs.get_column("Curation_Category").to_list() == ["background_noise"]

    # labels store round-trips on reload
    reloaded = CurationLabels.load(_layout(tmp_path), _master())
    assert reloaded.labels == {("plateA", 2): "background_noise"}


def test_unmark_restores_and_clears_category_file(tmp_path: Path):
    store = CurationLabels.load(_layout(tmp_path), _master())
    store.mark("plateA", 2, "debris")
    store.unmark("plateA", 2)
    assert store.labels == {}
    curated = pl.read_parquet(tools_.measurements_parquet_path(tmp_path))
    assert curated.height == 4
    # the now-empty category file is removed
    assert not tools_.error_category_parquet_path(tmp_path, "debris").exists()


def test_mark_rejects_unknown_category(tmp_path: Path):
    store = CurationLabels.load(_layout(tmp_path), _master())
    with pytest.raises(ValueError):
        store.mark("plateA", 1, "not_registered")


def test_mark_many_single_save(tmp_path: Path):
    store = CurationLabels.load(_layout(tmp_path), _master())
    store.mark_many([("plateA", 1), ("plateA", 3)], "oversegmented")
    errs = pl.read_parquet(
        tools_.error_category_parquet_path(tmp_path, "oversegmented")
    )
    assert sorted(errs.get_column("Object_Label").to_list()) == [1, 3]


def test_unmark_one_of_two_categories_keeps_other(tmp_path: Path):
    store = CurationLabels.load(_layout(tmp_path), _master())
    store.mark("plateA", 1, "debris")
    store.mark("plateA", 2, "merged")
    store.unmark("plateA", 1)
    # the emptied category file is removed; the other survives intact
    assert not tools_.error_category_parquet_path(tmp_path, "debris").exists()
    merged = pl.read_parquet(tools_.error_category_parquet_path(tmp_path, "merged"))
    assert merged.get_column("Object_Label").to_list() == [2]


def test_mark_absent_key_degrades_to_nan_fingerprint(tmp_path: Path):
    store = CurationLabels.load(_layout(tmp_path), _master())
    store.mark("plateA", 999, "debris")  # object 999 is not in master
    assert store.labels[("plateA", 999)] == "debris"
    assert ("plateA", 999) not in store.fingerprints  # no centroid to capture
    # persisted with NaN fingerprint -> dropped on the next re-key load
    reloaded = CurationLabels.load(_layout(tmp_path), _master())
    assert ("plateA", 999) not in reloaded.labels
    # S1: no 0-row category parquet written for absent object
    assert not tools_.error_category_parquet_path(tmp_path, "debris").exists()


def _write_store_with_label(tmp_path, image_file, label, category, rr, cc):
    """Helper: seed a labels parquet directly (simulating a prior session)."""
    df = pl.DataFrame(
        {
            str(IMAGE.IMAGE_NAME): [image_file],
            "Object_Label": [label],
            "Curation_Category": [category],
            "Bbox_CenterRR": [rr],
            "Bbox_CenterCC": [cc],
        }
    )
    path = tools_.curation_labels_parquet_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)


def _write_store_with_labels(tmp_path, rows):
    """Helper: seed a labels parquet with multiple rows."""
    df = pl.DataFrame(
        {
            str(IMAGE.IMAGE_NAME): [r[0] for r in rows],
            "Object_Label": [r[1] for r in rows],
            "Curation_Category": [r[2] for r in rows],
            "Bbox_CenterRR": [r[3] for r in rows],
            "Bbox_CenterCC": [r[4] for r in rows],
        }
    )
    path = tools_.curation_labels_parquet_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)


def test_rekey_keeps_exact_match(tmp_path: Path):
    _write_store_with_label(tmp_path, "plateA", 2, "debris", 20.0, 40.0)
    store = CurationLabels.load(_layout(tmp_path), _master())
    assert store.labels == {("plateA", 2): "debris"}
    assert store.rekey_report.kept == 1


def test_rekey_recovers_renumbered_object(tmp_path: Path):
    # Stored label was object 2 at (20,40). New master renumbered it to 99 but
    # the centroid is unchanged -> re-key to 99.
    _write_store_with_label(tmp_path, "plateA", 2, "debris", 20.0, 40.0)
    master = _master().with_columns(
        pl.when(pl.col("Object_Label") == 2)
        .then(99)
        .otherwise(pl.col("Object_Label"))
        .alias("Object_Label")
    )
    store = CurationLabels.load(_layout(tmp_path), master)
    assert store.labels == {("plateA", 99): "debris"}
    assert store.rekey_report.rekeyed == 1


def test_rekey_drops_when_object_gone(tmp_path: Path):
    # Stored centroid (500,500) matches nothing in master -> dropped.
    _write_store_with_label(tmp_path, "plateA", 2, "debris", 500.0, 500.0)
    store = CurationLabels.load(_layout(tmp_path), _master())
    assert store.labels == {}
    assert store.rekey_report.dropped == 1


def test_no_legacy_migration_from_measurements_parquet(tmp_path: Path):
    # A mirror missing object 3 must NOT be auto-migrated into an "other"
    # label. Now that re-keying uses the clean master, a mirror-missing row is
    # ambiguous — it may be an old curation removal OR a post-op / --metadata
    # drop — so importing it would fabricate a spurious removal. Without a
    # durable curation_labels.parquet, the store loads empty.
    master = _master()
    curated = master.filter(pl.col("Object_Label") != 3)
    legacy = tools_.measurements_parquet_path(tmp_path)
    legacy.parent.mkdir(parents=True, exist_ok=True)
    curated.write_parquet(legacy)

    store = CurationLabels.load(_layout(tmp_path), master)
    assert store.labels == {}
    assert store.rekey_report.migrated == 0


def test_rekey_drops_rather_than_attaching_to_neighbor(tmp_path: Path):
    # Object 2 still exists (exact key present at (20,40)) but the STORED centroid
    # is (10,20) == object 1's position. The label must DROP, never silently
    # re-key onto the neighbour at the stored centroid.
    _write_store_with_label(tmp_path, "plateA", 2, "debris", 10.0, 20.0)
    store = CurationLabels.load(_layout(tmp_path), _master())
    assert store.labels == {}
    assert store.rekey_report.dropped == 1


def test_rekey_degrades_without_bbox(tmp_path: Path):
    _write_store_with_label(tmp_path, "plateA", 2, "debris", 20.0, 40.0)
    master = _master().drop(["Bbox_CenterRR", "Bbox_CenterCC"])
    store = CurationLabels.load(_layout(tmp_path), master)
    # exact key (plateA, 2) still exists -> kept on the exact-key-only fallback
    assert store.labels == {("plateA", 2): "debris"}
    assert store.rekey_report.kept == 1


def test_filtered_measurements_compat_surface(tmp_path: Path):
    store = CurationLabels.load(_layout(tmp_path), _master())

    # remove == mark as "other"
    store.remove("plateA", 1)
    assert store.is_removed("plateA", 1)
    assert store.labels[("plateA", 1)] == "other"
    assert store.removed_keys == {("plateA", 1)}

    # toggle off / on
    store.toggle("plateA", 1)
    assert not store.is_removed("plateA", 1)
    store.toggle("plateA", 3)
    assert store.is_removed("plateA", 3)

    # restore
    store.restore("plateA", 3)
    assert store.removed_keys == set()

    # payloads
    store.mark("plateA", 2, "debris")
    assert store.removed_keys_payload() == [["plateA", 2]]
    assert store.labels_payload() == [["plateA", 2, "debris"]]

    # removed_count_in
    assert store.removed_count_in(_master()) == 1


def test_mutate_and_payload_runs_under_lock(tmp_path: Path):
    store = CurationLabels.load(_layout(tmp_path), _master())
    payload = store.mutate_and_payload(lambda s: s.mark("plateA", 1, "merged"))
    assert payload == [["plateA", 1]]


def test_imports_alongside_existing_viewer_modules():
    # The new store must not introduce an import cycle with the viewer package.
    import phenotypic._gui.results_viewer._curation_labels as cl
    import phenotypic._gui.results_viewer._filtered_state as fs  # still present

    assert hasattr(cl.CurationLabels, "load")
    # Compat surface matches the methods the app currently calls on the old store.
    for name in ("remove", "restore", "toggle", "is_removed", "removed_keys_payload"):
        assert hasattr(cl.CurationLabels, name)
        assert hasattr(fs.FilteredMeasurements, name)


# ---------------------------------------------------------------------------
# FIX-1 (M1): two stored labels claiming the same master object both drop
# ---------------------------------------------------------------------------


def test_rekey_drops_when_two_labels_claim_one_object(tmp_path: Path):
    """Two stored labels whose centroids both point to the same surviving object.

    Master has object 2 at (20, 40).  We store label 2 (exact key gone via
    renumber — we use a master where label 2 is absent so BOTH entries must
    go through the nearest-unique path) and label 5, both fingerprinted at
    (20, 40).  Neither should survive: two candidates claim the same target,
    so both are dropped (rekeyed == 0, dropped == 2).
    """
    # Build a master where the original label 2 is gone but a new label 99
    # sits at the same centroid (20, 40).
    master = pl.DataFrame(
        {
            str(IMAGE.IMAGE_NAME): ["plateA", "plateA", "plateA", "plateA"],
            "Metadata_Dataset": ["ds1", "ds1", "ds1", "ds1"],
            "Object_Label": [1, 99, 3, 4],
            "Bbox_CenterRR": [10.0, 20.0, 30.0, 40.0],
            "Bbox_CenterCC": [20.0, 40.0, 60.0, 80.0],
            "Size_Area": [100.0, 200.0, 300.0, 400.0],
        }
    )
    # Two stored labels both with centroids at (20, 40) — label 2 (exact key
    # gone) and label 5 (also gone) — both fingerprint-match object 99.
    _write_store_with_labels(
        tmp_path,
        [
            ("plateA", 2, "debris", 20.0, 40.0),
            ("plateA", 5, "merged", 20.0, 40.0),
        ],
    )
    store = CurationLabels.load(_layout(tmp_path), master)
    # Both candidates claimed the same target -> both dropped
    assert store.labels == {}
    assert store.rekey_report.dropped == 2
    assert store.rekey_report.rekeyed == 0


# ---------------------------------------------------------------------------
# FIX-2 (M2): stale-file sweep must not delete foreign (non-category) files
# ---------------------------------------------------------------------------


def test_stale_sweep_preserves_foreign_files(tmp_path: Path):
    """A file in errors/ whose stem is not a known category token is untouched."""
    errs = tools_.errors_dir(tmp_path)
    errs.mkdir(parents=True, exist_ok=True)
    foreign = errs / "notes.parquet"
    # Write a simple 1-column frame as the "foreign" file
    pl.DataFrame({"note": ["do not delete"]}).write_parquet(foreign)

    store = CurationLabels.load(_layout(tmp_path), _master())
    store.mark("plateA", 1, "debris")

    assert foreign.exists(), "Foreign file must survive the stale-sweep"


# ---------------------------------------------------------------------------
# M4: mark across multiple images
# ---------------------------------------------------------------------------


def test_mark_across_multiple_images(tmp_path: Path):
    """Two images, one marked object each in different categories."""
    master = pl.DataFrame(
        {
            str(IMAGE.IMAGE_NAME): ["pA", "pA", "pB", "pB"],
            "Metadata_Dataset": ["ds1"] * 4,
            "Object_Label": [1, 2, 1, 2],
            "Bbox_CenterRR": [10.0, 20.0, 10.0, 20.0],
            "Bbox_CenterCC": [10.0, 20.0, 10.0, 20.0],
            "Size_Area": [100.0, 200.0, 100.0, 200.0],
        }
    )
    store = CurationLabels.load(_layout(tmp_path), master)
    store.mark("pA", 1, "debris")
    store.mark("pB", 2, "merged")

    # Both keys are in removed_keys
    assert ("pA", 1) in store.removed_keys
    assert ("pB", 2) in store.removed_keys

    # Curated mirror drops both
    curated = pl.read_parquet(tools_.measurements_parquet_path(tmp_path))
    assert curated.height == 2
    remaining_keys = list(
        zip(
            curated.get_column(str(IMAGE.IMAGE_NAME)).to_list(),
            curated.get_column("Object_Label").to_list(),
        )
    )
    assert ("pA", 1) not in remaining_keys
    assert ("pB", 2) not in remaining_keys

    # Per-category parquets have the right objects
    debris_df = pl.read_parquet(tools_.error_category_parquet_path(tmp_path, "debris"))
    assert debris_df.get_column("Object_Label").to_list() == [1]
    assert debris_df.get_column(str(IMAGE.IMAGE_NAME)).to_list() == ["pA"]

    merged_df = pl.read_parquet(tools_.error_category_parquet_path(tmp_path, "merged"))
    assert merged_df.get_column("Object_Label").to_list() == [2]
    assert merged_df.get_column(str(IMAGE.IMAGE_NAME)).to_list() == ["pB"]


# ---------------------------------------------------------------------------
# Task 1: mtime guard — external reseed must block subsequent writes
# ---------------------------------------------------------------------------


def test_save_refuses_after_external_reseed(tmp_path: Path):
    """A CLI re-seed (mtime bump) must cause the guard to refuse further writes.

    Sequence:
    1. ``mark`` seeds ``measurements.parquet`` + records its mtime.
    2. An external actor bumps the mtime (simulating a CLI ``--measure`` re-run).
    3. A second ``mark`` must refuse to clobber the mirror.
    4. ``store.stale is True``.
    5. Object 2 is NOT in the mirror (the second mark never wrote it).
    """
    import os
    import time

    store = CurationLabels.load(_layout(tmp_path), _master())
    store.mark("plateA", 1, "debris")  # seeds measurements.parquet + records mtime

    # Simulate a CLI re-seed: bump the mtime of measurements.parquet.
    mpath = tools_.measurements_parquet_path(tmp_path)
    future = time.time() + 5
    os.utime(mpath, (future, future))

    store.mark("plateA", 2, "merged")  # must refuse to clobber

    on_disk = pl.read_parquet(mpath)
    # Object 2 must NOT have been removed from the mirror (the write was refused).
    assert 2 in on_disk.get_column("Object_Label").to_list()
    # The staleness flag must be set.
    assert store.stale is True


def test_save_refuses_external_labels_replacement(tmp_path: Path) -> None:
    """An external labels publication cannot be overwritten by a stale store."""
    store = CurationLabels.load(_layout(tmp_path), _master())
    _write_store_with_label(
        tmp_path,
        "plateA",
        4,
        "merged",
        40.0,
        80.0,
    )
    externally_written = tools_.curation_labels_parquet_path(tmp_path).read_bytes()

    store.mark("plateA", 1, "debris")

    assert store.stale is True
    assert tools_.curation_labels_parquet_path(tmp_path).read_bytes() == externally_written


def test_register_refuses_external_custom_registry_replacement(
    tmp_path: Path,
) -> None:
    """A stale store preserves an externally replaced custom-category registry."""
    store = CurationLabels.load(_layout(tmp_path), _master())
    registry = tools_.custom_categories_json_path(tmp_path)
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_text(
        json.dumps({"categories": ["external_category"]}),
        encoding="utf-8",
    )
    externally_written = registry.read_bytes()

    store.register_custom_category("local category")

    assert store.stale is True
    assert "local_category" not in store.custom_categories
    assert registry.read_bytes() == externally_written


def test_sequential_category_mark_and_restore_update_expected_fingerprint(
    tmp_path: Path,
) -> None:
    """One store can publish multiple intentional curation revisions."""
    store = CurationLabels.load(_layout(tmp_path), _master())

    category = store.register_custom_category("halo")
    store.mark("plateA", 1, category)
    store.restore("plateA", 1)

    assert store.stale is False
    assert category in store.custom_categories
    assert store.labels == {}
    assert pl.read_parquet(tools_.measurements_parquet_path(tmp_path)).height == 4


def test_concurrent_curation_store_loses_compare_and_swap(
    tmp_path: Path,
) -> None:
    """Only the first of two stores loaded from one revision may publish."""
    first = CurationLabels.load(_layout(tmp_path), _master())
    second = CurationLabels.load(_layout(tmp_path), _master())

    first.mark("plateA", 1, "debris")
    first_labels = tools_.curation_labels_parquet_path(tmp_path).read_bytes()
    second.mark("plateA", 2, "merged")

    assert first.stale is False
    assert second.stale is True
    assert tools_.curation_labels_parquet_path(tmp_path).read_bytes() == first_labels
    on_disk = pl.read_parquet(tools_.curation_labels_parquet_path(tmp_path))
    assert on_disk.get_column("Object_Label").to_list() == [1]


def test_load_retries_publication_interleaved_with_source_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Load never pairs stale in-memory labels with a newer fingerprint."""
    writer = CurationLabels.load(_layout(tmp_path), _master())
    real_read_registry = CurationLabels._read_custom_registry
    published = False

    def _publish_during_first_read(path: Path) -> list[str]:
        nonlocal published
        if not published:
            writer.mark("plateA", 1, "debris")
            published = True
        return real_read_registry(path)

    monkeypatch.setattr(
        CurationLabels,
        "_read_custom_registry",
        staticmethod(_publish_during_first_read),
    )

    loaded = CurationLabels.load(_layout(tmp_path), _master())
    loaded.mark("plateA", 2, "merged")

    assert loaded.stale is False
    on_disk = pl.read_parquet(tools_.curation_labels_parquet_path(tmp_path))
    assert sorted(on_disk.get_column("Object_Label").to_list()) == [1, 2]


def test_clean_master_replacement_blocks_dash_free_publication(
    tmp_path: Path,
) -> None:
    """Headless partitions use disk clean data and fence later replacements."""
    layout = _layout(tmp_path)
    clean = _master()
    layout.master_parquet.parent.mkdir(parents=True, exist_ok=True)
    clean.write_parquet(layout.master_parquet)
    _write_store_with_label(
        tmp_path,
        "plateA",
        1,
        "debris",
        10.0,
        20.0,
    )
    stale_passed_frame = clean.with_columns(
        pl.lit(-1.0).alias("Size_Area")
    )
    store = CurationLabels.load(layout, stale_passed_frame)
    assert store._master_df.get_column("Size_Area")[0] == 100.0

    replacement = clean.with_columns(
        (pl.col("Size_Area") + 1.0).alias("Size_Area")
    )
    replacement.write_parquet(layout.master_parquet)
    labels_before = layout.curation_labels_parquet.read_bytes()

    store.write_error_partitions()

    assert store.stale is True
    assert layout.curation_labels_parquet.read_bytes() == labels_before
    assert not layout.error_category_parquet("debris").exists()


def test_labels_survive_reload_against_curated_mirror(tmp_path: Path):
    """Re-key against the CLEAN master on disk, not the curated mirror.

    Regression: ``OutputRoot`` hands ``load`` the curated ``measurements.parquet``
    mirror, which has the labeled rows removed. Re-keying against that mirror
    dropped every label on a viewer reload. With the clean
    ``master_measurements.parquet`` present, the labels must survive.
    """
    clean = _master(6)
    master_path = tools_.master_measurements_parquet_path(tmp_path)
    master_path.parent.mkdir(parents=True, exist_ok=True)
    clean.write_parquet(master_path)

    # Session 1: open against the clean master, mark 3 objects.
    s1 = CurationLabels.load(_layout(tmp_path), clean)
    s1.mark_many([("plateA", i) for i in (1, 2, 3)], "debris")
    mirror = pl.read_parquet(tools_.measurements_parquet_path(tmp_path))
    assert mirror.height == 3  # labeled rows curated OUT of the mirror

    # Session 2 (reload): OutputRoot would pass the curated MIRROR as master_df.
    s2 = CurationLabels.load(_layout(tmp_path), mirror)
    assert len(s2.labels) == 3  # all survive — re-keyed against the clean master
    assert s2.rekey_report.kept == 3
    assert s2.rekey_report.dropped == 0

    # And the labeled (curated-out) objects still re-emit to errors/*.parquet,
    # because the per-category partition reads the clean master.
    s2.write_error_partitions()
    errs = pl.read_parquet(tools_.error_category_parquet_path(tmp_path, "debris"))
    assert sorted(errs.get_column("Object_Label").to_list()) == [1, 2, 3]


def test_curated_mirror_preserves_post_columns(tmp_path: Path):
    """The curated mirror is written from the post-applied frame (``master_df``),
    so post-only columns survive curation; re-keying still uses the clean master."""
    clean = _master(4)
    master_path = tools_.master_measurements_parquet_path(tmp_path)
    master_path.parent.mkdir(parents=True, exist_ok=True)
    clean.write_parquet(master_path)

    # A post-applied mirror carries a column the clean master lacks.
    mirror = clean.with_columns(pl.lit(1.0).alias("Post_Normalized"))
    store = CurationLabels.load(_layout(tmp_path), mirror)
    store.mark("plateA", 2, "debris")

    curated = pl.read_parquet(tools_.measurements_parquet_path(tmp_path))
    assert "Post_Normalized" in curated.columns  # post column preserved
    assert 2 not in curated.get_column("Object_Label").to_list()  # still curated


def test_curation_writes_into_deliverables_qc_for_standalone(tmp_path: Path):
    from phenotypic._gui.results_viewer._output_root import OutputRoot

    base = tmp_path / "bundle" / "deliverables"
    base.mkdir(parents=True)
    df = pl.DataFrame(
        {"Metadata_Dataset": ["p1"], str(IMAGE.IMAGE_NAME): ["img001"], "Object_Label": [1]}
    )
    df.write_parquet(base / "master_measurements.parquet")
    df.write_parquet(base / "measurements.parquet")

    root = OutputRoot.discover(
        base,
        cache_root=tmp_path / ".test-phenotypic-viewer-cache",
    )
    labels = CurationLabels.load(root.layout, root.master_df)  # NEW: takes BundleLayout
    labels.mark("img001", 1, "debris")

    # Durable store must live INSIDE the bundle, not at base.parent/qc.
    assert (base / "qc" / "curation_labels.parquet").is_file()
    assert not (base.parent / "qc").exists()


# ---------------------------------------------------------------------------
# PA3 T3 (#283 PA5): the curated text mirror is ``measurements.tsv``
# ---------------------------------------------------------------------------

_CURATION_MODULE = "phenotypic._gui.results_viewer._curation_labels"


def _text_frame() -> pl.DataFrame:
    """A master whose text cells only a tab-delimited reader keeps whole.

    ``Metadata_Note`` holds a comma and a null, so a comma-delimited read of
    the TSV, or a writer that drops nulls, cannot agree with the Parquet.
    """
    return _master(4).with_columns(
        pl.Series("Metadata_Note", ["dry, edge", None, "halo", "ok"])
    )


def _independent_rows(layout: BundleLayout) -> tuple[list[str], list[list[str]], list[list[str]]]:
    """Read the TSV and the Parquet with readers the writers do not use.

    Returns:
        ``(columns, tsv_rows, parquet_rows)``, every cell as text: the TSV
        through ``pandas.read_csv(sep="\\t", dtype=str,
        keep_default_na=False)``, the Parquet through
        ``pyarrow.parquet.read_table`` with a null rendered as ``""`` (the
        TSV's spelling of a null).
    """
    import pandas as pd
    import pyarrow.parquet as pq

    text = pd.read_csv(
        layout.mirror_tsv, sep="\t", dtype=str, keep_default_na=False
    )
    table = pq.read_table(layout.mirror_parquet)
    assert list(text.columns) == table.column_names
    tsv_rows = text.values.tolist()
    columns = [
        ["" if value is None else str(value) for value in table.column(name).to_pylist()]
        for name in table.column_names
    ]
    parquet_rows = [list(row) for row in zip(*columns)]
    return table.column_names, tsv_rows, parquet_rows


def test_curation_writes_a_tsv_that_reads_back_as_the_parquet(tmp_path: Path):
    """Minor 17: a read-back, by independent readers, not a bytes check."""
    layout = _layout(tmp_path)
    store = CurationLabels.load(layout, _text_frame())
    store.mark("plateA", 2, "debris")

    columns, tsv_rows, parquet_rows = _independent_rows(layout)
    assert "Metadata_Note" in columns
    assert tsv_rows == parquet_rows
    labels = [row[columns.index("Object_Label")] for row in tsv_rows]
    assert labels == ["1", "3", "4"]  # the curated row is gone from both
    assert not layout.mirror_csv.exists()  # curation writes no CSV


def test_curation_retires_a_pre_pa8_csv(tmp_path: Path):
    from tests._output_layout import write_measurements_mirror

    layout = _layout(tmp_path)
    write_measurements_mirror(tmp_path, _master(), csv=True)  # an older finalize
    assert layout.mirror_csv.is_file()

    CurationLabels.load(layout, _master()).mark("plateA", 2, "debris")

    assert not layout.mirror_csv.exists()
    assert layout.mirror_tsv.is_file()


def test_curation_updates_a_legacy_slurm_dashboard_download(tmp_path: Path) -> None:
    import stat

    from tests._output_layout import write_dashboard, write_measurements_mirror

    layout = _layout(tmp_path)
    write_measurements_mirror(tmp_path, _master(), csv=True)
    dashboard = write_dashboard(tmp_path, execution_mode="slurm")
    current_html = dashboard.read_text(encoding="utf-8")
    legacy_html = (
        current_html.replace("Measurements (TSV)", "Measurements (CSV)")
        .replace("cmd-tsv", "cmd-csv")
        .replace("deliverables/measurements.tsv", "deliverables/measurements.csv")
    )
    assert legacy_html != current_html
    dashboard.write_text(legacy_html, encoding="utf-8")
    dashboard_mode = stat.S_IMODE(dashboard.stat().st_mode)

    CurationLabels.load(layout, _master()).mark("plateA", 2, "debris")

    assert not layout.mirror_csv.exists()
    assert layout.mirror_tsv.is_file()
    assert dashboard.read_text(encoding="utf-8") == current_html
    assert stat.S_IMODE(dashboard.stat().st_mode) == dashboard_mode


def test_dashboard_update_error_keeps_curated_outputs_usable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from tests._output_layout import write_measurements_mirror

    from phenotypic._cli._dashboard import _generator

    def cannot_update_dashboard(path: Path) -> None:
        raise PermissionError(path)

    layout = _layout(tmp_path)
    write_measurements_mirror(tmp_path, _master(), csv=True)
    monkeypatch.setattr(_generator, "upgrade_measurements_download", cannot_update_dashboard)

    CurationLabels.load(layout, _master()).mark("plateA", 2, "debris")

    assert layout.mirror_tsv.is_file()
    assert not layout.mirror_csv.exists()
    assert layout.curation_labels_parquet.is_file()
    assert f"Use the curated TSV at {layout.mirror_tsv} directly." in caplog.text


def test_the_csv_is_retired_only_after_the_tsv_lands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Publish first, then unlink: the retirement sees the new TSV on disk."""
    from tests._output_layout import write_measurements_mirror

    import phenotypic._gui.results_viewer._curation_labels as module

    layout = _layout(tmp_path)
    write_measurements_mirror(tmp_path, _master(), csv=True)
    order: list[tuple[str, str]] = []
    real_write = module.write_tsv
    real_unlink = Path.unlink

    def _recording_write(frame, path, **kwargs):
        real_write(frame, path, **kwargs)
        order.append(("write", Path(path).name))

    def _recording_unlink(self, *args, **kwargs):
        order.append(("unlink", self.name))
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(module, "write_tsv", _recording_write)
    monkeypatch.setattr(Path, "unlink", _recording_unlink)

    CurationLabels.load(layout, _master()).mark("plateA", 2, "debris")

    assert ("write", "measurements.tsv") in order
    assert ("unlink", "measurements.csv") in order
    assert order.index(("write", "measurements.tsv")) < order.index(
        ("unlink", "measurements.csv")
    )


def test_a_failed_tsv_write_leaves_no_text_mirror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """I7: both text files predate this curation, so neither may survive it."""
    from tests._output_layout import write_measurements_mirror

    layout = _layout(tmp_path)
    write_measurements_mirror(tmp_path, _master(), csv=True)

    def _fail(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(f"{_CURATION_MODULE}.write_tsv", _fail)
    store = CurationLabels.load(layout, _master())
    store.mark("plateA", 2, "debris")

    assert not layout.mirror_tsv.exists()
    assert not layout.mirror_csv.exists()
    assert layout.mirror_parquet.is_file()
    curated = pl.read_parquet(layout.mirror_parquet)
    assert 2 not in curated.get_column("Object_Label").to_list()
    assert store.stale is False  # the Parquet publication still counts


def test_a_column_tsv_cannot_hold_fails_the_write_and_removes_both(tmp_path: Path):
    """The same I7 path, reached by a real polars refusal rather than a patch.

    A nested column is legal in Parquet and refused by every delimited writer
    (``ComputeError: CSV format does not support nested data``).
    """
    from tests._output_layout import write_measurements_mirror

    layout = _layout(tmp_path)
    write_measurements_mirror(tmp_path, _master(), csv=True)
    nested = _master().with_columns(
        pl.Series("Shape_Profile", [[1.0, 2.0]] * 4)
    )
    CurationLabels.load(layout, nested).mark("plateA", 2, "debris")

    assert not layout.mirror_tsv.exists()
    assert not layout.mirror_csv.exists()
    assert "Shape_Profile" in pl.read_parquet(layout.mirror_parquet).columns


def test_save_refuses_an_external_tsv_rewrite(tmp_path: Path):
    """The source fingerprint covers the text mirror curation now writes."""
    from tests._output_layout import write_measurements_mirror

    layout = _layout(tmp_path)
    write_measurements_mirror(tmp_path, _master())
    store = CurationLabels.load(layout, _master())
    external = _master().head(1)
    from phenotypic.sdk_ import write_tsv

    write_tsv(external, layout.mirror_tsv)
    externally_written = layout.mirror_tsv.read_bytes()

    store.mark("plateA", 2, "debris")

    assert store.stale is True
    assert layout.mirror_tsv.read_bytes() == externally_written


def test_curation_labels_names_the_tsv_mirror(tmp_path: Path):
    """Minor 9: the store's text-mirror path is the TSV, not the legacy CSV."""
    layout = _layout(tmp_path)
    store = CurationLabels.load(layout, _master())
    assert store.measurements_tsv == layout.mirror_tsv
    assert not hasattr(store, "measurements_csv")


def _old_gui_curated_tree(tmp_path: Path) -> Path:
    """A #281-era run curated by the pre-PA3 GUI (Review Focus 2).

    #281's finalize wrote ``measurements.{tsv,csv,parquet}`` from one frame;
    the old GUI's curation then rewrote the Parquet and the CSV and never
    touched the TSV. That GUI's CSV writer is deleted, so its two writes are
    reproduced here: today's curation writes the curated Parquet and labels,
    the CSV is written from that Parquet by polars ``write_csv`` (the deleted
    ``_atomic_write_csv``'s writer), and the finalize-era uncurated TSV bytes
    are put back.
    """
    from phenotypic._gui.results_viewer._filtered_state import (
        KEY_IMAGE_FILE,
        KEY_OBJECT_LABEL,
    )
    from phenotypic._gui.results_viewer._output_root import OutputRoot
    from tests._output_layout import (
        build_complete_viewer_run,
        write_master,
        write_measurements_mirror,
    )

    root = tmp_path / "run"
    root.mkdir()
    frame = pl.DataFrame(
        {
            "Metadata_Dataset": ["plate"] * 4,
            KEY_IMAGE_FILE: ["a", "a", "b", "b"],
            KEY_OBJECT_LABEL: [1, 2, 1, 2],
            "Bbox_CenterRR": [10.0, 20.0, 30.0, 40.0],
            "Bbox_CenterCC": [15.0, 25.0, 35.0, 45.0],
            "Size_Area": [10.0, 20.0, 30.0, 40.0],
        }
    )
    write_master(root, frame)
    write_measurements_mirror(root, frame, csv=True)  # #281's finalize
    build_complete_viewer_run(root, stems=("a", "b"), write_outputs=False)
    layout = BundleLayout.detect(root)
    uncurated_tsv = layout.mirror_tsv.read_bytes()

    bound = OutputRoot.discover(root, cache_root=tmp_path / ".viewer-cache")
    CurationLabels.load(bound.layout, bound.master_df).mark("a", 1, "debris")
    pl.read_parquet(layout.mirror_parquet).write_csv(layout.mirror_csv)
    layout.mirror_tsv.write_bytes(uncurated_tsv)
    return root


def _keys(frame) -> set[tuple[str, int]]:
    """``(image, object label)`` pairs of a pandas or polars frame."""
    from phenotypic._gui.results_viewer._filtered_state import (
        KEY_IMAGE_FILE,
        KEY_OBJECT_LABEL,
    )

    if isinstance(frame, pl.DataFrame):
        frame = frame.to_pandas()
    return {
        (str(image), int(label))
        for image, label in zip(frame[KEY_IMAGE_FILE], frame[KEY_OBJECT_LABEL])
    }


def test_an_old_gui_curated_tree_is_repaired_by_the_next_curation(tmp_path: Path):
    """Review Focus 2: rows and keys, not columns (Minor 9).

    Before the repair, no GUI reader shows the uncurated TSV's rows: rows are
    read from the curated Parquet, and the text mirror's only GUI reader (the
    schema cache) reads column names. After the next curation, the text
    mirror every reader resolves (``.tsv`` first) holds the Parquet's keys and
    the CSV is gone.
    """
    import pandas as pd
    import pyarrow.parquet as pq

    from phenotypic._gui.results_viewer._output_root import OutputRoot

    root = _old_gui_curated_tree(tmp_path)
    layout = BundleLayout.detect(root)
    parquet_keys = _keys(pq.read_table(layout.mirror_parquet).to_pandas())
    stale_tsv = pd.read_csv(layout.mirror_tsv, sep="\t", dtype=str, keep_default_na=False)
    assert ("a", 1) in _keys(stale_tsv)  # the hazard is really on disk
    assert ("a", 1) not in parquet_keys

    bound = OutputRoot.discover(root, cache_root=tmp_path / ".viewer-cache")
    assert _keys(bound.master_df) == parquet_keys

    labels = CurationLabels.load(bound.layout, bound.master_df)
    assert labels.labels == {("a", 1): "debris"}  # the old label survives
    labels.mark("b", 2, "merged")

    assert labels.stale is False
    assert layout.measurements_table_path() == layout.mirror_tsv
    text = pd.read_csv(layout.mirror_tsv, sep="\t", dtype=str, keep_default_na=False)
    repaired_keys = _keys(pq.read_table(layout.mirror_parquet).to_pandas())
    assert _keys(text) == repaired_keys == {("a", 2), ("b", 1)}
    assert len(text) == pq.read_table(layout.mirror_parquet).num_rows
    assert not layout.mirror_csv.exists()


# ---------------------------------------------------------------------------
# #283 PA10 / D11: a CLI re-run after curating a run that finished with
# failures. A REAL run over ``tiny_inputs_one_bad`` (two plates measure, one
# truncated plate fails terminally), not a fixture tree.
# ---------------------------------------------------------------------------


def _mirror_keys(out: Path) -> set[tuple[str, int]]:
    """The mirror's ``(image, label)`` keys, read independently of the writer.

    The Parquet through ``pyarrow`` and the TSV through ``pandas`` with every
    cell a string (the PA3 independent-reader rule), and the two must agree,
    so a reseed that reached only one of them cannot pass.
    """
    import pandas as pd
    import pyarrow.parquet as pq

    from phenotypic.schema import OBJECT

    image, label = str(IMAGE.IMAGE_NAME), str(OBJECT.LABEL)
    table = pq.read_table(tools_.measurements_parquet_path(out)).to_pydict()
    from_parquet = {
        (str(i), int(n))
        for i, n in zip(table[image], table[label], strict=True)
        if n is not None
    }
    text = pd.read_csv(
        tools_.measurements_tsv_path(out),
        sep="\t",
        dtype=str,
        keep_default_na=False,
    )
    from_tsv = {
        (i, int(float(n)))
        for i, n in zip(text[image], text[label], strict=True)
        if n != ""
    }
    assert from_parquet == from_tsv
    return from_parquet


def _bind_and_load(out: Path, cache_root: Path):
    """Bind the viewer and load its curation store, as a viewer (re)load does."""
    from phenotypic._gui.results_viewer._output_root import OutputRoot

    viewer = OutputRoot.discover(out, cache_root=cache_root)
    return viewer, CurationLabels.load(viewer.layout, viewer.master_df)


def _guarded_mark(viewer, labels: CurationLabels, key: tuple[str, int]) -> None:
    """One Colony-radial write: the guard's receipt, then the mark."""
    from phenotypic._gui.results_viewer._mutation_guard import (
        OutputMutationGuard,
    )

    receipt = OutputMutationGuard(viewer, None).authorize(
        "curation", presented_generation=None
    )
    assert receipt.failed_images == 1
    labels.mark(key[0], key[1], labels.categories()[0])


def test_a_cli_rerun_after_curation_reseeds_and_the_gui_reapplies(
    tiny_inputs_one_bad: Path, tmp_path: Path
) -> None:
    """D11: labels and ``errors/`` survive, the mirror is reseeded uncurated,
    and the next GUI write after a viewer refresh re-applies the labels.

    The refresh is required (re-review C4 note): the re-finalize moved the
    curation fingerprint, so the session bound before the re-run refuses to
    publish (``_publish_if_current``), and a write from it changes nothing.
    """
    from phenotypic.sdk_ import RunExitCode, clear_verification_cache
    from tests._output_layout import enforced_descriptors_match
    from tests._tiny_run import run_cli

    clear_verification_cache()
    out = tmp_path / "out"
    first = run_cli(tiny_inputs_one_bad, out)
    assert first.exit_code == RunExitCode.COMPLETE_WITH_FAILURES, first.output

    viewer, labels = _bind_and_load(out, tmp_path / "cache-1")
    keys = sorted(_mirror_keys(out))
    removed, second_pick = keys[0], keys[-1]
    _guarded_mark(viewer, labels, removed)
    assert removed not in _mirror_keys(out)
    # The curation write leaves every descriptor no GUI writer owns -- the
    # real finalize publishes both run summaries -- matching its bytes.
    assert enforced_descriptors_match(
        out, {"master_parquet", "metrics_json", "schema_json"}
    )

    # The GUI's mark wrote errors/ and no error analysis. Record each error
    # partition's identity so the re-run's own re-emit is visible below
    # (review-pa4-pa5 M-5: `errors/` merely existing is the GUI's write).
    from phenotypic.sdk_ import error_analysis_parquet_path

    errors_dir = BundleLayout.detect(out).errors_dir
    gui_partitions = {
        path.name: (path.stat().st_ino, path.stat().st_mtime_ns)
        for path in errors_dir.glob("*.parquet")
    }
    assert gui_partitions
    assert not error_analysis_parquet_path(out).exists()

    rerun = run_cli(tiny_inputs_one_bad, out)
    assert rerun.exit_code == RunExitCode.COMPLETE_WITH_FAILURES, rerun.output

    layout = BundleLayout.detect(out)
    assert layout.curation_labels_parquet.is_file()
    assert layout.errors_dir.is_dir()
    # Spec PA10: the re-run re-emits errors/ and error_analysis.* from
    # curation_labels.parquet (`reemit_error_deliverables`).
    cli_partitions = {
        path.name: (path.stat().st_ino, path.stat().st_mtime_ns)
        for path in layout.errors_dir.glob("*.parquet")
    }
    assert cli_partitions.keys() == gui_partitions.keys()
    assert all(
        cli_partitions[name] != gui_partitions[name] for name in gui_partitions
    )
    assert error_analysis_parquet_path(out).is_file()
    assert removed in _mirror_keys(out)  # reseeded uncurated

    labels.mark(second_pick[0], second_pick[1], labels.categories()[0])
    assert removed in _mirror_keys(out)  # the stale session published nothing
    assert second_pick in _mirror_keys(out)

    viewer, labels = _bind_and_load(out, tmp_path / "cache-2")
    assert removed in labels.labels
    _guarded_mark(viewer, labels, second_pick)
    after = _mirror_keys(out)
    assert removed not in after
    assert second_pick not in after
