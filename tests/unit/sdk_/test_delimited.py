"""The shared delimiter rule and TSV writer (spec B1, B4)."""

from __future__ import annotations

from pathlib import Path

import pytest

from phenotypic.sdk_ import (
    CSV_SUFFIX,
    INPUT_TABLE_SUFFIXES,
    TSV_SUFFIX,
    delimiter_for,
    misdelimited_table_hint,
    read_delimited,
    remove_stale_csv_sibling,
    write_tsv,
)


def make_frame(lib: str, data: dict):
    """Build a polars or pandas frame from ``data``."""
    if lib == "polars":
        import polars as pl

        return pl.DataFrame(data)
    import pandas as pd

    return pd.DataFrame(data)


def test_suffix_constants():
    assert (TSV_SUFFIX, CSV_SUFFIX) == (".tsv", ".csv")
    assert INPUT_TABLE_SUFFIXES == frozenset({".csv", ".tsv"})


def test_delimiter_for():
    assert delimiter_for(Path("m.tsv")) == "\t"
    assert delimiter_for(Path("m.CSV")) == ","
    with pytest.raises(ValueError, match=r"\.csv or \.tsv"):
        delimiter_for(Path("m.xlsx"))
    with pytest.raises(ValueError, match=r"\.csv or \.tsv"):
        delimiter_for(Path("metadata"))


@pytest.mark.parametrize("lib", ["polars", "pandas"])
def test_write_tsv_quotes_tabs_and_newlines(tmp_path, lib):
    frame = make_frame(lib, {"a": ["x\ty", "line1\nline2", 'q"q'], "b": [1, 2, 3]})
    out = tmp_path / "t.tsv"
    write_tsv(frame, out)
    back = read_delimited(out)
    assert back["a"].tolist() == ["x\ty", "line1\nline2", 'q"q']
    assert back["b"].tolist() == [1, 2, 3]
    assert out.read_bytes().splitlines()[0] == b"a\tb"


@pytest.mark.parametrize("lib", ["polars", "pandas"])
def test_write_tsv_bytes_are_utf8_lf_and_one_header(tmp_path, lib):
    out = tmp_path / "t.tsv"
    write_tsv(make_frame(lib, {"strain": ["Δura3", "wt"], "n": [1, 2]}), out)
    raw = out.read_bytes()
    assert b"\r" not in raw
    assert raw.decode("utf-8") == "strain\tn\nΔura3\t1\nwt\t2\n"


def test_write_tsv_leaves_no_temp_and_creates_parent(tmp_path):
    out = tmp_path / "nested" / "t.tsv"
    write_tsv(make_frame("polars", {"a": [1]}), out)
    assert sorted(p.name for p in out.parent.iterdir()) == ["t.tsv"]


def test_write_tsv_refuses_a_non_frame(tmp_path):
    out = tmp_path / "t.tsv"
    out.write_bytes(b"old\n")
    with pytest.raises(TypeError):
        write_tsv(object(), out)  # type: ignore[arg-type]
    assert out.read_bytes() == b"old\n"


def test_write_tsv_failure_keeps_the_old_file(tmp_path):
    """A writer that fails *inside* the atomic write leaves the old bytes.

    Review M1: the frame must reach ``atomic_write_with_writer`` and fail
    there. A polars ``List`` column does (``ComputeError: CSV format does not
    support nested data``), after the temp file is opened.
    """
    import polars as pl

    out = tmp_path / "t.tsv"
    out.write_bytes(b"old\n")
    with pytest.raises(pl.exceptions.ComputeError):
        write_tsv(pl.DataFrame({"a": [[1, 2]]}), out)
    assert out.read_bytes() == b"old\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["t.tsv"]


def test_write_tsv_writes_one_byte_format_whichever_library_holds_the_frame(
    tmp_path,
):
    """Review M5: polars and pandas frames give byte-identical TSV.

    The deliverables are meant to be byte-stable (P2), so the writer cannot
    depend on which library a caller happened to hold the table in.
    """
    import datetime as dt

    data = {
        "text": ["x\ty", "line1\nline2", 'q"q', "Δura3", None, ""],
        "value": [1.5, None, 0.1, 1e-12, 3.0, -2.25],
        "count": [1, 2, 3, 4, 5, 6],
        "when": [dt.datetime(2026, 1, 1, 12)] * 5 + [dt.datetime(2026, 1, 1, 12, 0, 0, 123456)],
    }
    polars_out = tmp_path / "polars.tsv"
    pandas_out = tmp_path / "pandas.tsv"
    write_tsv(make_frame("polars", data), polars_out)
    pandas_frame = make_frame("pandas", data)
    pandas_frame.index.name = "dropped"
    write_tsv(pandas_frame, pandas_out)

    assert pandas_out.read_bytes() == polars_out.read_bytes()
    lines = polars_out.read_bytes().decode("utf-8").split("\n")
    assert lines[1].endswith("\t2026-01-01T12:00:00")
    assert lines[-2].endswith("\t2026-01-01T12:00:00.123456")
    back = read_delimited(polars_out, keep_default_na=False)
    assert back["text"].tolist() == ["x\ty", "line1\nline2", 'q"q', "Δura3", "", ""]


def test_read_delimited_reads_csv_by_suffix(tmp_path):
    src = tmp_path / "meta.csv"
    src.write_text("a,b\n1,x\n", encoding="utf-8")
    assert read_delimited(src).to_dict("list") == {"a": [1], "b": ["x"]}


def test_read_delimited_refuses_an_explicit_separator(tmp_path):
    src = tmp_path / "meta.csv"
    src.write_text("a\n1\n", encoding="utf-8")
    with pytest.raises(TypeError, match="sep="):
        read_delimited(src, sep=";")


def test_misdelimited_table_hint():
    assert misdelimited_table_hint(Path("m.tsv"), ["a,b"]).endswith("name it .csv")
    assert misdelimited_table_hint(Path("m.CSV"), ["a\tb"]).endswith("name it .tsv")
    assert misdelimited_table_hint(Path("m.csv"), ["a", "b"]) == ""
    assert misdelimited_table_hint(Path("m.csv"), ["ab"]) == ""


# ----------------------------------------------------------------------
# The stale-CSV sweep (PA8, D1, D18): `measurements` leaves the kept set.
# ----------------------------------------------------------------------


def write_pair(folder: Path, stem: str) -> Path:
    """Write ``<stem>.tsv`` and its ``<stem>.csv`` twin; return the TSV."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.csv").write_text("a\n1\n", encoding="utf-8")
    tsv = folder / f"{stem}.tsv"
    tsv.write_text("a\n1\n", encoding="utf-8")
    return tsv


def test_the_sweep_now_takes_measurements(tmp_path):
    """D1: no writer keeps ``deliverables/measurements.csv``, so it is swept."""
    tsv = write_pair(tmp_path / "deliverables", "measurements")
    assert remove_stale_csv_sibling(tsv) is True
    assert not tsv.with_suffix(".csv").exists()
    assert tsv.is_file()


@pytest.mark.parametrize("stem", ["error_analysis", "metadata"])
def test_the_sweep_still_refuses_error_analysis_and_metadata(tmp_path, stem):
    """D18 keeps ``error_analysis.csv``; the metadata snapshot is never swept."""
    tsv = write_pair(tmp_path / "deliverables", stem)
    with pytest.raises(ValueError, match="never swept"):
        remove_stale_csv_sibling(tsv)
    assert tsv.with_suffix(".csv").is_file()
