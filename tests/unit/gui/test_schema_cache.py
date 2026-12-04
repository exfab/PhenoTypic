"""Unit tests for ``phenotypic._gui._schema_cache.MeasurementSchema``."""
from __future__ import annotations

import time
from pathlib import Path

import polars as pl
import pytest

from phenotypic._gui._schema_cache import MeasurementSchema
from phenotypic.sdk_ import deliverables_dir


@pytest.fixture()
def output_root(tmp_path: Path) -> Path:
    return tmp_path


def _deliv(output_root: Path) -> Path:
    """Return ``<output_root>/deliverables/``, creating it on first use.

    ``MeasurementSchema`` reads ``measurements.{parquet,csv}`` and
    ``master_measurements.parquet`` from the deliverables subdir, so tests
    must seed those files there (not at the output root).
    """
    deliverables = deliverables_dir(output_root)
    deliverables.mkdir(parents=True, exist_ok=True)
    return deliverables


class TestColumnsForParquet:
    def test_reads_parquet_when_present(self, output_root):
        df = pl.DataFrame(
            {
                "Metadata_Strain": ["a", "b"],
                "Size_Area": [1.0, 2.0],
                "Metadata_Time": [0, 1],
            }
        )
        df.write_parquet(_deliv(output_root) / "measurements.parquet")

        schema = MeasurementSchema(output_root=output_root)
        assert schema.columns_for("measurements") == [
            "Metadata_Strain",
            "Size_Area",
            "Metadata_Time",
        ]

    def test_caches_repeated_calls(self, output_root):
        pl.DataFrame({"a": [1], "b": [2]}).write_parquet(
            _deliv(output_root) / "measurements.parquet"
        )
        schema = MeasurementSchema(output_root=output_root)
        first = schema.columns_for("measurements")
        second = schema.columns_for("measurements")
        # Same identity — cache reused.
        assert first is second


class TestCsvFallback:
    def test_falls_back_to_csv_when_no_parquet(self, output_root):
        pl.DataFrame({"x": [1], "y": [2]}).write_csv(
            _deliv(output_root) / "measurements.csv"
        )
        schema = MeasurementSchema(output_root=output_root)
        assert schema.columns_for("measurements") == ["x", "y"]


class TestMissingFile:
    def test_returns_empty_list_when_neither_present(self, output_root):
        schema = MeasurementSchema(output_root=output_root)
        assert schema.columns_for("measurements") == []
        assert schema.columns_for("master_measurements") == []


class TestMtimeInvalidation:
    def test_invalidates_when_mtime_advances(self, output_root):
        path = _deliv(output_root) / "measurements.parquet"
        pl.DataFrame({"a": [1]}).write_parquet(path)
        schema = MeasurementSchema(output_root=output_root)
        assert schema.columns_for("measurements") == ["a"]

        # Sleep enough to guarantee a distinct mtime_ns then rewrite with a
        # different schema.
        time.sleep(0.01)
        pl.DataFrame({"b": [2], "c": [3]}).write_parquet(path)
        assert schema.columns_for("measurements") == ["b", "c"]


class TestMasterMeasurements:
    def test_master_measurements_uses_master_filename(self, output_root):
        # measurements.parquet must NOT shadow master.
        pl.DataFrame({"only_in_master": [1]}).write_parquet(
            _deliv(output_root) / "master_measurements.parquet"
        )
        pl.DataFrame({"only_in_curated": [1]}).write_parquet(
            _deliv(output_root) / "measurements.parquet"
        )
        schema = MeasurementSchema(output_root=output_root)
        assert schema.columns_for("master_measurements") == ["only_in_master"]
        assert schema.columns_for("measurements") == ["only_in_curated"]


class TestUnknownSource:
    def test_unknown_source_returns_empty(self, output_root):
        schema = MeasurementSchema(output_root=output_root)
        assert schema.columns_for("not_a_real_source") == []  # type: ignore[arg-type]


class TestRaceConditionRecovery:
    """File deleted between mtime probe and read still resolves cleanly."""

    def test_parquet_deleted_after_mtime_probe(
        self, output_root, monkeypatch
    ):
        path = _deliv(output_root) / "measurements.parquet"
        pl.DataFrame({"a": [1]}).write_parquet(path)

        schema = MeasurementSchema(output_root=output_root)

        # Inject a fault: between the mtime probe (in columns_for) and
        # _read_columns running, simulate the file being deleted by
        # patching scan_parquet to raise FileNotFoundError exactly once.
        original_scan = pl.scan_parquet
        calls = {"n": 0}

        def fake_scan(p, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise FileNotFoundError(p)
            return original_scan(p, *args, **kwargs)

        monkeypatch.setattr(pl, "scan_parquet", fake_scan)

        # No CSV mirror; falls through to []. Importantly, the call
        # does NOT raise.
        assert schema.columns_for("measurements") == []

    def test_csv_fallback_when_parquet_scan_raises(
        self, output_root, monkeypatch
    ):
        # parquet exists but raises on scan; CSV exists and succeeds.
        pl.DataFrame({"a": [1]}).write_parquet(
            _deliv(output_root) / "measurements.parquet"
        )
        pl.DataFrame({"x": [1], "y": [2]}).write_csv(
            _deliv(output_root) / "measurements.csv"
        )

        original_scan = pl.scan_parquet

        def fake_scan(*args, **kwargs):
            raise RuntimeError("simulated parquet failure")

        monkeypatch.setattr(pl, "scan_parquet", fake_scan)
        schema = MeasurementSchema(output_root=output_root)
        assert schema.columns_for("measurements") == ["x", "y"]
        # Restore so other tests aren't affected by the fixture's monkeypatch
        # going out of scope without explicit reset.
        monkeypatch.setattr(pl, "scan_parquet", original_scan)


class TestTsvFirstTextMirror:
    """PA5: the text fallback resolves ``.tsv`` first, then a legacy ``.csv``."""

    @staticmethod
    def _break_parquet(output_root, monkeypatch):
        pl.DataFrame({"pq": [1]}).write_parquet(
            _deliv(output_root) / "measurements.parquet"
        )

        def fake_scan(*args, **kwargs):
            raise RuntimeError("simulated parquet failure")

        monkeypatch.setattr(pl, "scan_parquet", fake_scan)

    def test_the_schema_cache_prefers_the_tsv_and_falls_back(
        self, output_root, monkeypatch
    ):
        from phenotypic.sdk_ import write_tsv

        self._break_parquet(output_root, monkeypatch)
        # A comma inside a TSV header: only a tab-delimited read keeps it whole.
        write_tsv(
            pl.DataFrame({"dry, edge": [1], "Size_Area": [2]}),
            _deliv(output_root) / "measurements.tsv",
        )
        pl.DataFrame({"x": [1], "y": [2]}).write_csv(
            _deliv(output_root) / "measurements.csv"
        )
        assert MeasurementSchema(output_root=output_root).columns_for(
            "measurements"
        ) == ["dry, edge", "Size_Area"]

        (_deliv(output_root) / "measurements.tsv").unlink()
        assert MeasurementSchema(output_root=output_root).columns_for(
            "measurements"
        ) == ["x", "y"]

    def test_a_restored_older_tsv_invalidates_the_cached_csv_columns(self, output_root):
        import os

        from phenotypic.sdk_ import write_tsv

        deliverables = _deliv(output_root)
        csv = deliverables / "measurements.csv"
        tsv = deliverables / "measurements.tsv"
        pl.DataFrame({"old_csv": [1]}).write_csv(csv)
        schema = MeasurementSchema(output_root=output_root)
        assert schema.columns_for("measurements") == ["old_csv"]

        write_tsv(pl.DataFrame({"restored_tsv": [1]}), tsv)
        older = csv.stat().st_mtime_ns - 1_000_000_000
        os.utime(tsv, ns=(older, older))
        assert schema.columns_for("measurements") == ["restored_tsv"]

    def test_a_restored_tsv_with_the_csvs_exact_mtime_invalidates(self, output_root):
        """Review m2: ``cp -p``, ``touch -r`` or a coarse clock gives equal mtimes.

        Only the selected file's path, inode, size or ctime can tell the
        restored TSV from the cached CSV then, so an mtime-only key serves
        the CSV's columns.
        """
        import os

        from phenotypic.sdk_ import write_tsv

        deliverables = _deliv(output_root)
        csv = deliverables / "measurements.csv"
        tsv = deliverables / "measurements.tsv"
        pl.DataFrame({"old_csv": [1]}).write_csv(csv)
        schema = MeasurementSchema(output_root=output_root)
        assert schema.columns_for("measurements") == ["old_csv"]

        write_tsv(pl.DataFrame({"restored_tsv": [1]}), tsv)
        csv_mtime = csv.stat().st_mtime_ns
        os.utime(tsv, ns=(csv_mtime, csv_mtime))
        assert tsv.stat().st_mtime_ns == csv_mtime  # the premise
        assert schema.columns_for("measurements") == ["restored_tsv"]

    def test_a_new_tsv_invalidates_the_cached_csv_columns(
        self, output_root, monkeypatch
    ):
        """Review PA3 M-2: the sentinel covers the TSV, not only the Parquet.

        One instance, so a stale cache entry would be served. The Parquet is
        unreadable and keeps its mtime, so only a text mirror in the sentinel
        can tell the instance the columns changed.
        """
        import os

        from phenotypic.sdk_ import write_tsv

        self._break_parquet(output_root, monkeypatch)
        parquet = _deliv(output_root) / "measurements.parquet"
        csv = _deliv(output_root) / "measurements.csv"
        tsv = _deliv(output_root) / "measurements.tsv"
        base = parquet.stat().st_mtime_ns
        pl.DataFrame({"x": [1], "y": [2]}).write_csv(csv)
        os.utime(csv, ns=(base + 1_000_000_000, base + 1_000_000_000))
        schema = MeasurementSchema(output_root=output_root)
        assert schema.columns_for("measurements") == ["x", "y"]

        write_tsv(pl.DataFrame({"t1": [1], "t2": [2]}), tsv)
        os.utime(tsv, ns=(base + 2_000_000_000, base + 2_000_000_000))
        assert schema.columns_for("measurements") == ["t1", "t2"]

    def test_a_rewritten_csv_invalidates_the_cache(self, output_root, monkeypatch):
        """A CSV-only tree (pre-#281) whose CSV changes is re-read too."""
        import os

        self._break_parquet(output_root, monkeypatch)
        parquet = _deliv(output_root) / "measurements.parquet"
        csv = _deliv(output_root) / "measurements.csv"
        base = parquet.stat().st_mtime_ns
        pl.DataFrame({"x": [1]}).write_csv(csv)
        os.utime(csv, ns=(base + 1_000_000_000, base + 1_000_000_000))
        schema = MeasurementSchema(output_root=output_root)
        assert schema.columns_for("measurements") == ["x"]

        pl.DataFrame({"y": [1], "z": [2]}).write_csv(csv)
        os.utime(csv, ns=(base + 2_000_000_000, base + 2_000_000_000))
        assert schema.columns_for("measurements") == ["y", "z"]

    def test_a_tsv_only_tree_reads_without_parquet(self, output_root):
        from phenotypic.sdk_ import write_tsv

        write_tsv(
            pl.DataFrame({"a": [1], "b": [2]}),
            _deliv(output_root) / "measurements.tsv",
        )
        assert MeasurementSchema(output_root=output_root).columns_for(
            "measurements"
        ) == ["a", "b"]

    def test_a_standalone_bundle_resolves_the_tsv_inside_it(
        self, tmp_path, monkeypatch
    ):
        from phenotypic.sdk_ import BundleLayout, write_tsv

        bundle = tmp_path / "bundle"
        bundle.mkdir()
        pl.DataFrame({"m": [1]}).write_parquet(bundle / "master_measurements.parquet")
        write_tsv(pl.DataFrame({"t": [1]}), bundle / "measurements.tsv")
        layout = BundleLayout.detect(bundle)
        assert layout.output_root is None
        schema = MeasurementSchema.from_layout(layout)
        assert schema.columns_for("measurements") == ["t"]
        # Review PA3 M-5: the cache resolves through the caller's layout, which
        # says the bundle has no output root, not through one it rebuilt.
        assert schema._layout is layout
