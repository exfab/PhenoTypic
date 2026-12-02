"""Focused regressions for the GUI tutorial capture harness."""

from __future__ import annotations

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


def test_a_reused_capture_dataset_drops_its_old_typed_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dataset generated before the suffix flip keeps one pipeline file."""
    dataset = tmp_path / "_dataset"
    dataset.mkdir()
    (dataset / "pipeline.json.pht-pipe").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(capture, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(capture, "DATASET_DIR", dataset)
    monkeypatch.setattr(capture, "METADATA_CSV", dataset / "metadata.csv")
    monkeypatch.setattr(capture, "PIPELINE_JSON", dataset / "pipeline.pht-pipe.json")
    monkeypatch.setattr(capture, "OUTPUT_DIR", dataset / "results")

    capture.build_tutorial_dataset(force=False)

    assert sorted(p.name for p in dataset.glob("pipeline*")) == [
        "pipeline.pht-pipe.json"
    ]


def test_a_neutral_dataset_dir_moves_every_path_a_frame_shows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--dataset-dir`` relocates the whole fixture, unresolved (I-2).

    Frames show the sandbox root and the run's paths, so a capture meant for
    the docs must not serve the dataset from the checkout's own path.
    """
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

    assert capture.DATASET_DIR == neutral
    assert capture.PLATES_DIR == neutral / "plates"
    assert capture.METADATA_CSV == neutral / "metadata.csv"
    assert capture.PIPELINE_JSON == neutral / "pipeline.pht-pipe.json"
    assert capture.OUTPUT_DIR == neutral / "results"
    assert capture._shown(capture.OUTPUT_DIR) == str(neutral / "results")
    assert capture._shown(capture.REPO_ROOT / "docs") == "docs"
