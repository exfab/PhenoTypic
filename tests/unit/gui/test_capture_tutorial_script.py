"""Focused regressions for the GUI tutorial capture harness."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import polars as pl

import scripts.capture_gui_tutorial_screenshots as capture
from phenotypic.schema import IMAGE
from phenotypic.sdk_ import (
    master_measurements_parquet_path,
)


def test_error_triage_seed_repairs_cached_legacy_master(tmp_path: Path) -> None:
    """The capture-only cache repair rewrites the exact historical key."""
    master_path = master_measurements_parquet_path(tmp_path)
    master_path.parent.mkdir(parents=True)
    legacy_image_name = "MetadataImage_ImageName"
    pl.DataFrame(
        {
            legacy_image_name: ["plate-a"],
            "Object_Label": [1],
            "Size_Area": [10.0],
        }
    ).write_parquet(master_path)

    repaired, canonical_image_name = capture._repair_cached_legacy_master(
        pl.read_parquet(master_path), master_path
    )

    assert canonical_image_name == str(IMAGE.IMAGE_NAME)
    assert repaired.columns == [
        canonical_image_name,
        "Object_Label",
        "Size_Area",
    ]
    persisted = pl.read_parquet(master_path)
    assert persisted.columns == repaired.columns
    assert legacy_image_name not in persisted.columns


class _FakeProcess:
    """Minimal ``Popen`` double for readiness-failure diagnostics."""

    def __init__(self) -> None:
        self.terminated = False

    def poll(self):
        return -15 if self.terminated else None

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout=None):
        return -15

    def kill(self) -> None:
        self.terminated = True


def test_readiness_failure_terminates_child_and_includes_log(
        tmp_path: Path, monkeypatch,
):
    log_path = tmp_path / "viewer.log"
    log_path.write_text("startup\nfatal schema mismatch\n", encoding="utf-8")
    proc = _FakeProcess()

    def fail_readiness(*_args, **_kwargs):
        raise RuntimeError("GUI did not respond")

    monkeypatch.setattr(capture, "_wait_for_http_200", fail_readiness)

    with pytest.raises(RuntimeError) as exc_info:
        capture._wait_for_process_http_200(
                "http://127.0.0.1:9999/", proc, log_path, timeout=0.01,
        )

    message = str(exc_info.value)
    assert proc.terminated
    assert "Child exit code: -15" in message
    assert "fatal schema mismatch" in message


def test_the_capture_dataset_uses_the_canonical_pipeline_name() -> None:
    """Screenshots show the name users will see (spec PA6)."""
    from phenotypic.sdk_ import CONFIG_SUFFIX_PIPELINE

    assert capture.PIPELINE_JSON.name == f"pipeline{CONFIG_SUFFIX_PIPELINE}"


def test_browse_timeout_reports_readiness_without_suppressing_failure(capsys) -> None:
    playwright = pytest.importorskip("playwright.sync_api")

    class TimedOutPage:
        def wait_for_function(self, script, *, timeout):
            assert script == capture._BROWSE_SETTLED_JS
            assert timeout == 180_000
            raise playwright.TimeoutError("Browse never settled")

        def evaluate(self, script, diagnostic):
            assert script == capture._BROWSE_SETTLED_JS
            assert diagnostic is True
            return {"items": 3, "loaded": 2, "overlay": "Could not load plate"}

    with pytest.raises(playwright.TimeoutError, match="Browse never settled"):
        capture._wait_for_browse_ready(TimedOutPage())

    output = capsys.readouterr().out
    assert '"items": 3' in output
    assert '"loaded": 2' in output
    assert "Could not load plate" in output


def test_a_reused_capture_dataset_drops_its_old_typed_pipeline(
    capture_dataset: Path,
) -> None:
    """A dataset generated before the suffix flip keeps one pipeline file."""
    capture.PLATES_DIR.mkdir()
    for index in range(1, 4):
        (capture.PLATES_DIR / f"plate_{index:03d}.tif").touch()
    capture.METADATA_CSV.write_text(
        "\n".join(capture.METADATA_ROWS) + "\n", encoding="utf-8"
    )
    (capture_dataset / "pipeline.json.pht-pipe").write_text(
        json.dumps(capture.PIPELINE_DOC), encoding="utf-8"
    )

    capture.build_tutorial_dataset(force=False)

    assert sorted(p.name for p in capture_dataset.glob("pipeline*")) == [
        "pipeline.pht-pipe.json"
    ]


@pytest.fixture
def capture_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    for name in (
        "DATASET_DIR",
        "PLATES_DIR",
        "METADATA_CSV",
        "PIPELINE_JSON",
        "OUTPUT_DIR",
    ):
        monkeypatch.setattr(capture, name, getattr(capture, name))
    neutral = tmp_path / "phenotypic-tutorial"
    capture._use_dataset_dir(neutral)
    neutral.mkdir()
    return neutral


def test_an_existing_empty_dataset_dir_is_initialized(capture_dataset: Path) -> None:
    capture.build_tutorial_dataset()
    assert sorted(path.name for path in capture.PLATES_DIR.iterdir()) == [
        "plate_001.tif",
        "plate_002.tif",
        "plate_003.tif",
    ]
    assert capture.PIPELINE_JSON.is_file()
    assert capture.METADATA_CSV.is_file()
    capture.build_tutorial_dataset()  # the new fixture can be reused


@pytest.mark.parametrize("force", [False, True])
def test_an_unrelated_dataset_dir_is_refused_without_mutation(
    capture_dataset: Path, force: bool
) -> None:
    pipeline = capture_dataset / "pipeline.json"
    pipeline.write_text("my pipeline", encoding="utf-8")
    capture.METADATA_CSV.write_text("my metadata", encoding="utf-8")

    with pytest.raises(ValueError, match="not a tutorial dataset"):
        capture.build_tutorial_dataset(force=force)

    assert pipeline.read_text(encoding="utf-8") == "my pipeline"
    assert capture.METADATA_CSV.read_text(encoding="utf-8") == "my metadata"
    assert not capture.PIPELINE_JSON.exists()


def test_a_neutral_dataset_dir_moves_every_path_a_frame_shows(
    capture_dataset: Path,
) -> None:
    """Frames show the run's paths relative to the capture dataset."""
    neutral = capture_dataset

    assert capture.DATASET_DIR == neutral
    assert capture.PLATES_DIR == neutral / "plates"
    assert capture.METADATA_CSV == neutral / "metadata.csv"
    assert capture.PIPELINE_JSON == neutral / "pipeline.pht-pipe.json"
    assert capture.OUTPUT_DIR == neutral / "results"
    assert capture._shown(capture.OUTPUT_DIR) == str(neutral / "results")
    assert capture._shown(capture.REPO_ROOT / "docs") == "docs"


def _touch_plates() -> None:
    capture.PLATES_DIR.mkdir()
    for index in range(1, 4):
        (capture.PLATES_DIR / f"plate_{index:03d}.tif").touch()


def test_a_marked_dataset_is_reused_after_its_constants_change(
    capture_dataset: Path,
) -> None:
    """Review m3: the marker, not the legacy recognizer, admits this fixture.

    Its metadata and pipeline differ from today's constants, as they would
    after ``METADATA_ROWS`` or ``PIPELINE_DOC`` change, so only the marker
    says it is ours. It is reused (plates untouched) and rewritten.
    """
    _touch_plates()
    capture.METADATA_CSV.write_text("Metadata_ImageName\nold_plate\n", encoding="utf-8")
    capture.PIPELINE_JSON.write_text('{"old": "pipeline"}', encoding="utf-8")
    (capture_dataset / capture._DATASET_MARKER_NAME).write_text(
        capture._DATASET_MARKER_CONTENT, encoding="utf-8"
    )

    capture.build_tutorial_dataset(force=False)

    assert capture.METADATA_CSV.read_text(encoding="utf-8") == (
        "\n".join(capture.METADATA_ROWS) + "\n"
    )
    assert json.loads(capture.PIPELINE_JSON.read_text(encoding="utf-8")) == (
        capture.PIPELINE_DOC
    )
    assert all(
        (capture.PLATES_DIR / f"plate_{index:03d}.tif").stat().st_size == 0
        for index in range(1, 4)
    )


def test_a_symlinked_plates_dir_is_refused_without_mutation(
    capture_dataset: Path, tmp_path: Path
) -> None:
    """Review m3: a managed path that is a symlink is refused before any write."""
    elsewhere = tmp_path / "someone-elses-plates"
    elsewhere.mkdir()
    capture.PLATES_DIR.symlink_to(elsewhere, target_is_directory=True)

    # Match the refusal's own words: the message starts with DATASET_DIR,
    # whose tmp_path holds this test's name, "symlinked" included.
    with pytest.raises(ValueError, match="has symlinked tutorial files"):
        capture.build_tutorial_dataset(force=True)

    assert list(elsewhere.iterdir()) == []
    assert not (capture_dataset / capture._DATASET_MARKER_NAME).exists()
    assert not capture.METADATA_CSV.exists()
