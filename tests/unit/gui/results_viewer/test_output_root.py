"""Unit tests for ``OutputRoot.discover`` standalone-bundle support.

Companion to ``tests/gui/results_viewer/test_output_root.py`` (the full-run
discovery suite). These exercise the Task 4 ``BundleLayout``-backed discovery:
booting from a deliverables-only bundle (no ``results/``) and lighting up the
full-run capabilities when ``results/`` is present.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from phenotypic._gui.results_viewer._output_root import OutputRoot
from phenotypic.schema import EXPERIMENT, IMAGE
from phenotypic.sdk_ import zarr_store_path


def _seed_standalone_bundle(base: Path) -> None:
    """Deliverables-only: master + mirror + one overlay, NO results/, NO root qc/."""
    base.mkdir(parents=True, exist_ok=True)
    df = pl.DataFrame(
        {
            "Metadata_Dataset": ["plate1", "plate1"],
            str(IMAGE.IMAGE_NAME): ["img001", "img001"],
            "Object_Label": [1, 2],
        }
    )
    df.write_parquet(base / "master_measurements.parquet")
    df.write_parquet(base / "measurements.parquet")
    ov = base / "overlays" / "plate1"
    ov.mkdir(parents=True)
    from PIL import Image as PILImage

    PILImage.new("RGB", (8, 8)).save(ov / "img001.png")


def test_discover_standalone_deliverables_only(tmp_path: Path) -> None:
    base = tmp_path / "bundle" / "deliverables"
    _seed_standalone_bundle(base)
    root = OutputRoot.discover(
        base,
        cache_root=tmp_path / ".test-phenotypic-viewer-cache",
    )
    assert root.has_results is False
    assert "plate1" in root.master_df[str(EXPERIMENT.DATASET)].unique().to_list()
    # Overlay-backed picker still works.
    assert root.has_overlay("plate1", "img001") is True
    assert root.store_path("plate1", "img001") is None


def test_discover_full_run_lights_up_results(tmp_path: Path) -> None:
    out = tmp_path / "run"
    _seed_standalone_bundle(out / "deliverables")
    store = zarr_store_path(out, "plate1", "img001")
    store.mkdir(parents=True)
    (store / "zarr.json").write_text("{}", encoding="utf-8")
    root = OutputRoot.discover(
        out,
        cache_root=tmp_path / ".test-phenotypic-viewer-cache",
    )
    assert root.has_results is True
    assert root.store_path("plate1", "img001") is not None


def test_a_confirmed_run_gets_an_exhaustive_reusable_inventory(
    tmp_path: Path,
) -> None:
    """#283 PA10: a run that finished with failures is terminal.

    The inventory reuse rule asks the same predicate as the mutation guard,
    so a confirmed run is scanned exhaustively, persisted, and reused by the
    next binding exactly as a complete run is.
    """
    from phenotypic._gui.results_viewer._processing_inventory import (
        processing_inventory_cache_path,
    )
    from phenotypic.sdk_ import clear_verification_cache
    from tests._output_layout import build_run_with_failures

    clear_verification_cache()
    output = build_run_with_failures(tmp_path, viewer_bindable=True)
    cache_root = tmp_path / "viewer-cache"

    first = OutputRoot.discover(output, cache_root=cache_root)
    assert first.run_failed_images == 1
    assert first.has_exhaustive_processing_inventory
    assert first.processing_inventory.cache_hit is False
    assert processing_inventory_cache_path(output, cache_root=cache_root).is_file()

    second = OutputRoot.discover(output, cache_root=cache_root)
    assert second.processing_inventory.cache_hit is True
    assert second.has_exhaustive_processing_inventory


def test_discovery_asks_the_verdict_once(
    tmp_path: Path, monkeypatch
) -> None:
    """Review-pa4-pa5 M-2: N and the inventory's reuse rule share one verdict.

    Each verdict on a ``failed`` run hashes every enforced descriptor of the
    aggregate proof, so binding a confirmed run asks it once, not once for N
    and again for the inventory.
    """
    from phenotypic._gui.results_viewer import _mutation_guard as guard_module
    from phenotypic.sdk_ import clear_verification_cache
    from tests._output_layout import build_run_with_failures

    clear_verification_cache()
    output = build_run_with_failures(tmp_path, viewer_bindable=True)
    calls: list[Path] = []
    real_verdict = guard_module.run_finished_with_failures

    def _counting_verdict(state, out):
        calls.append(out)
        return real_verdict(state, out)

    monkeypatch.setattr(
        guard_module, "run_finished_with_failures", _counting_verdict
    )

    bound = OutputRoot.discover(output, cache_root=tmp_path / "viewer-cache")

    assert bound.run_failed_images == 1
    assert bound.has_exhaustive_processing_inventory
    assert len(calls) == 1


def test_an_unconfirmed_failed_run_stays_read_only_bounded(
    tmp_path: Path,
) -> None:
    """The control: a failed image beside an unresolved one is not terminal."""
    from phenotypic.sdk_ import clear_verification_cache
    from tests._output_layout import build_run_with_failures

    clear_verification_cache()
    output = build_run_with_failures(
        tmp_path, unresolved_stems=("c",), viewer_bindable=True
    )
    bound = OutputRoot.discover(output, cache_root=tmp_path / "viewer-cache")

    assert bound.run_failed_images is None
    assert bound.run_permits_mutation is False
    assert bound.processing_inventory.assurance == "read_only_bounded"
