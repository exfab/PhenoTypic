"""Finalize publishes TSV deliverables and no ``measurements.csv`` (spec B2, PA8/D1)."""

from __future__ import annotations

import hashlib
import json

import polars as pl

from phenotypic.sdk_ import (
    BundleLayout,
    aggregate_proof_is_current,
    aggregate_publication_marker_path,
    atomic_write_json,
    measurements_csv_path,
    measurements_parquet_path,
    measurements_tsv_path,
)
from phenotypic.sdk_._run_state import aggregate_proof_refusal
from tests._output_layout import build_complete_run, write_measurements_mirror

#: The only CSVs a finalized run may hold in ``deliverables/`` (D18): the
#: GUI-written error table and the user's metadata snapshot.
CSV_THE_CLI_MAY_LEAVE = {"metadata.csv", "error_analysis.csv"}


def test_a_finalize_writes_no_measurements_csv(finished_tiny_run):
    assert not measurements_csv_path(finished_tiny_run).exists()
    assert measurements_tsv_path(finished_tiny_run).is_file()


def test_finalize_writes_tsv_deliverables(finished_tiny_run):
    d = finished_tiny_run / "deliverables"
    assert (d / "measurements.tsv").is_file()
    assert {p.name for p in d.rglob("*.csv")} <= CSV_THE_CLI_MAY_LEAVE
    assert {p.suffix for p in (d / "measurements_by_feature").iterdir()} == {".tsv", ".parquet"}
    assert (d / "measurements.tsv").read_bytes().split(b"\n", 1)[0].count(b"\t") > 0


def test_an_independent_reader_sees_the_parquet_in_the_tsv(finished_tiny_run):
    """Read each mirror file with a reader the writer does not use.

    The TSV goes through pandas with every field as text, the Parquet through
    pyarrow; neither is polars, which wrote both.
    """
    import pandas as pd
    import pyarrow.parquet as pq

    tsv = pd.read_csv(
        measurements_tsv_path(finished_tiny_run),
        sep="\t",
        dtype=str,
        keep_default_na=False,
    )
    table = pq.read_table(measurements_parquet_path(finished_tiny_run))
    assert list(tsv.columns) == table.column_names
    assert len(tsv) == table.num_rows > 0


def test_bundle_layout_names_both_mirror_files(finished_tiny_run):
    layout = BundleLayout.detect(finished_tiny_run)
    assert layout.mirror_csv.name == "measurements.csv"
    assert layout.mirror_tsv == measurements_tsv_path(finished_tiny_run)
    assert layout.mirror_tsv.is_file()


def test_the_aggregate_proof_records_the_tsv_mirror(finished_tiny_run):
    marker = json.loads(
        aggregate_publication_marker_path(finished_tiny_run).read_text(encoding="utf-8")
    )
    outputs = marker["required_outputs"]
    assert outputs["measurements_tsv"]["path"] == "deliverables/measurements.tsv"
    assert "measurements_csv" not in outputs
    assert {"measurements_tsv", "measurements_parquet", "master_parquet"} <= set(outputs)


def test_a_curation_does_not_stale_the_proof(finished_tiny_run):
    d = finished_tiny_run / "deliverables"
    for name in ("measurements.parquet", "measurements.tsv"):
        (d / name).write_bytes((d / name).read_bytes() + b"\n")   # what a curation save changes
    assert aggregate_proof_refusal(finished_tiny_run) is None


def test_the_master_is_still_enforced(finished_tiny_run):
    master = finished_tiny_run / "deliverables" / "master_measurements.parquet"
    master.write_bytes(master.read_bytes() + b"\0")
    assert aggregate_proof_refusal(finished_tiny_run) is not None


def test_a_pre_pa8_proof_still_validates_after_the_csv_goes(tmp_path):
    """I7: a proof written before PA8 records ``measurements_csv``.

    After PA8 no writer can produce such a proof, so this is **the one
    hand-edit of a proof in this plan**: the descriptor is injected, carrying
    the size and sha256 of a real CSV, exactly as a pre-PA8 finalize recorded
    it. Retiring the CSV (finalize or curation) must not unfence the run,
    because ``measurements_csv`` stays in ``_GUI_WRITTEN_PROOF_DESCRIPTORS``.

    The claim covers ``_run_state._valid_aggregate_proof``, the GUI and
    run-state reader behind ``aggregate_proof_is_current`` (review PA3 M-4).
    The CLI's ``valid_aggregate_snapshot`` hashes every descriptor and still
    refuses any curated tree, by O-3's design.
    """
    out = build_complete_run(tmp_path)
    csv = measurements_csv_path(out)
    write_measurements_mirror(
        out,
        pl.read_parquet(measurements_parquet_path(out)),
        csv=True,
        tsv=False,
        parquet=False,
    )
    marker_path = aggregate_publication_marker_path(out)
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    data = csv.read_bytes()
    marker["required_outputs"]["measurements_csv"] = {
        "path": "deliverables/measurements.csv",
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    atomic_write_json(marker_path, marker)
    assert aggregate_proof_is_current(out)

    csv.unlink()

    assert aggregate_proof_is_current(out), aggregate_proof_refusal(out)
