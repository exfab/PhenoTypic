"""A tree written before the TSV cutover still opens, and finalize sweeps its stale CSVs (spec B6).

Since PA8 (D1) that sweep includes ``deliverables/measurements.csv``: finalize
no longer writes it, and retires an older run's copy only after the TSV is
published, inside the commit guard when one is given.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import polars as pl
import pytest

from phenotypic.sdk_ import (
    BundleLayout,
    measurements_csv_path,
    measurements_parquet_path,
    measurements_table_path,
    measurements_tsv_path,
    remove_stale_csv_sibling,
)
from tests._tiny_run import run_cli

#: CSVs finalize never sweeps (D18 and the metadata snapshot rule). Every
#: other CSV in a finalized tree is a stale generated one.
KEPT = {"metadata.csv", "error_analysis.csv"}

_OUTPUT_MANAGER = "phenotypic._cli._cli_output_manager"


@pytest.fixture
def tree_with_generated_csv(finished_tiny_run: Path) -> Path:
    """A #281-era finished run: the mirror as ``.tsv``, ``.csv`` and ``.parquet``.

    Built by a real run; the ``.csv`` is then written from the ``.tsv``'s rows,
    as the finalize before PA8 wrote it beside the TSV (spec B9). The TSV is
    present too, so a retirement that ignored whether *this* finalize's TSV
    write succeeded would find a TSV on disk and sweep anyway.
    """
    tsv = measurements_tsv_path(finished_tiny_run)
    pl.read_csv(tsv, separator="\t", infer_schema_length=0).write_csv(
        measurements_csv_path(finished_tiny_run)
    )
    return finished_tiny_run


def _record_mirror_fs_order(monkeypatch) -> list[tuple[str, str]]:
    """Record each published write of, and unlink of, the deliverables mirror.

    Wraps the ``write_tsv`` finalize calls (the event is recorded once the
    write returned, i.e. once the TSV is published) and ``Path.unlink`` (any
    route to deleting the CSV is seen, not only the sweep helper).
    """
    import phenotypic._cli._cli_output_manager as om

    order: list[tuple[str, str]] = []
    real_write_tsv = om.write_tsv
    real_unlink = Path.unlink

    def _is_mirror(path: Path) -> bool:
        path = Path(path)
        return path.parent.name == "deliverables" and path.stem == "measurements"

    def write_tsv(frame, path, *args, **kwargs):
        real_write_tsv(frame, path, *args, **kwargs)
        if _is_mirror(path):
            order.append(("write", Path(path).name))

    def unlink(self, *args, **kwargs):
        real_unlink(self, *args, **kwargs)
        if _is_mirror(self):
            order.append(("unlink", self.name))

    monkeypatch.setattr(om, "write_tsv", write_tsv)
    monkeypatch.setattr(Path, "unlink", unlink)
    return order


def _generated_csvs(deliverables):
    return {p.name for p in deliverables.rglob("*.csv")} - KEPT


def test_bundle_layout_finds_a_pre_cutover_mirror(old_tree_with_measurements_csv):
    layout = BundleLayout.detect(old_tree_with_measurements_csv)
    assert layout.measurements_table_path().name == "measurements.csv"
    assert (
        measurements_table_path(old_tree_with_measurements_csv).name
        == "measurements.csv"
    )
    frame = pl.read_csv(layout.measurements_table_path())
    assert frame.height == pl.read_parquet(layout.mirror_parquet).height > 0


def test_a_new_tree_resolves_to_the_tsv(finished_tiny_run):
    assert measurements_table_path(finished_tiny_run).name == "measurements.tsv"
    layout = BundleLayout.detect(finished_tiny_run)
    assert layout.measurements_table_path() == layout.mirror_tsv


def test_an_empty_folder_resolves_to_the_name_finalize_writes(tmp_path):
    assert measurements_table_path(tmp_path).name == "measurements.tsv"


def test_the_old_tree_holds_generated_csvs_to_sweep(old_tree_with_measurements_csv):
    d = old_tree_with_measurements_csv / "deliverables"
    assert list((d / "measurements_by_feature").glob("*.csv"))
    assert list((d / "measurements_by_category").glob("*.csv"))


def test_refinalize_old_tree_replaces_generated_csv(old_tree_with_measurements_csv):
    d = old_tree_with_measurements_csv / "deliverables"
    metadata_before = (d / "metadata.csv").read_bytes()
    result = run_cli(None, old_tree_with_measurements_csv, mode="recompile")
    assert result.exit_code == 0, result.output
    assert (d / "measurements.tsv").is_file()
    assert not (d / "measurements.csv").exists()
    for split in ("measurements_by_feature", "measurements_by_category"):
        assert not list((d / split).glob("*.csv"))
        assert list((d / split).glob("*.tsv"))
    assert _generated_csvs(d) == set()
    assert (d / "metadata.csv").read_bytes() == metadata_before


def test_finalize_into_an_old_folder_keeps_the_csvs_that_stay(
    old_tree_with_measurements_csv,
):
    d = old_tree_with_measurements_csv / "deliverables"
    error_csv = d / "error_analysis.csv"
    error_csv.write_bytes(b"a,b\n1,2\n")
    metadata_before = (d / "metadata.csv").read_bytes()
    # A mirror finalize did not write (review M2): since PA8 finalize retires
    # it rather than rewriting it.
    (d / "measurements.csv").write_bytes(b"stale_sentinel\n1\n")
    result = run_cli(None, old_tree_with_measurements_csv, mode="recompile")
    assert result.exit_code == 0, result.output
    assert error_csv.read_bytes() == b"a,b\n1,2\n"
    assert (d / "metadata.csv").read_bytes() == metadata_before
    assert not (d / "measurements.csv").exists()
    assert pl.read_csv(d / "measurements.tsv", separator="\t").height == (
        pl.read_parquet(d / "measurements.parquet").height
    )


@pytest.mark.parametrize("stem", ["error_analysis", "metadata"])
def test_the_sweep_refuses_the_csvs_that_stay(tmp_path, stem):
    d = tmp_path / "deliverables"
    d.mkdir()
    (d / f"{stem}.tsv").write_text("a\n1\n", encoding="utf-8")
    (d / f"{stem}.csv").write_text("a\n1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        remove_stale_csv_sibling(d / f"{stem}.tsv")
    assert (d / f"{stem}.csv").is_file()


@pytest.mark.parametrize("stem", ["measurements", "error_analysis", "metadata"])
def test_a_split_named_like_a_kept_csv_is_swept_and_does_not_abort(tmp_path, stem):
    """Review M3: the kept CSVs live in ``deliverables/`` itself only.

    A split key that happens to equal a kept stem is an ordinary generated
    table, so ``_write_split`` sweeps its ``.csv`` twin instead of raising out
    of finalization after the TSV was already published.
    """
    from phenotypic._cli._cli_output_manager import _write_split

    split_dir = tmp_path / "deliverables" / "measurements_by_feature"
    split_dir.mkdir(parents=True)
    (split_dir / f"{stem}.csv").write_text("a\n0\n", encoding="utf-8")

    written = _write_split(split_dir, {stem: pl.DataFrame({"a": [1]})})

    assert written == {stem: split_dir / f"{stem}.tsv"}
    assert not (split_dir / f"{stem}.csv").exists()


def test_the_sweep_needs_the_tsv_to_exist(tmp_path):
    (tmp_path / "Model.csv").write_text("a\n1\n", encoding="utf-8")
    assert remove_stale_csv_sibling(tmp_path / "Model.tsv") is False
    assert (tmp_path / "Model.csv").is_file()


def test_the_sweep_removes_a_named_analysis_csv(tmp_path):
    (tmp_path / "LogGrowthModel.tsv").write_text("a\n1\n", encoding="utf-8")
    (tmp_path / "LogGrowthModel.csv").write_text("a\n1\n", encoding="utf-8")
    assert remove_stale_csv_sibling(tmp_path / "LogGrowthModel.tsv") is True
    assert not (tmp_path / "LogGrowthModel.csv").exists()


def test_the_canonical_metadata_view_sweeps_its_csv_twin_and_keeps_the_snapshot(
    tmp_path,
):
    from phenotypic.sdk_._hdf_to_zarr import emit_canonical_metadata_view

    d = tmp_path / "deliverables"
    d.mkdir()
    snapshot = b"Metadata_ImageName,Metadata_Strain\nplate_1,S288C\n"
    (d / "metadata.csv").write_bytes(snapshot)
    (d / "metadata.canonical.csv").write_bytes(b"old\n")
    view = emit_canonical_metadata_view(tmp_path)
    assert view is not None and view.name == "metadata.canonical.tsv"
    assert view.is_file()
    assert not (d / "metadata.canonical.csv").exists()
    assert (d / "metadata.csv").read_bytes() == snapshot


# ----------------------------------------------------------------------
# PA8 (D1): finalize retires measurements.csv, only after the TSV lands.
# ----------------------------------------------------------------------


def test_a_finalize_retires_an_old_csv_after_the_tsv(
    tree_with_generated_csv, monkeypatch
):
    order = _record_mirror_fs_order(monkeypatch)
    result = run_cli(None, tree_with_generated_csv, mode="recompile")
    assert result.exit_code == 0, result.output
    assert not measurements_csv_path(tree_with_generated_csv).exists()
    assert ("unlink", "measurements.csv") in order, order
    assert order.index(("write", "measurements.tsv")) < order.index(
        ("unlink", "measurements.csv")
    ), order


def test_a_measure_finalize_retires_an_old_csv(tree_with_generated_csv):
    """Every finalize path reaches the retirement; ``--mode measure`` is one."""
    result = run_cli(None, tree_with_generated_csv, mode="measure")
    assert result.exit_code == 0, result.output
    assert not measurements_csv_path(tree_with_generated_csv).exists()
    assert measurements_tsv_path(tree_with_generated_csv).is_file()


def test_a_failed_tsv_write_keeps_the_old_csv(tree_with_generated_csv, monkeypatch):
    """I9: the CSV goes only when *this* finalize published the TSV.

    The fixture's older TSV is still on disk, so a retirement that did not
    carry the write's success out of the best-effort wrapper would sweep.
    """
    import phenotypic._cli._cli_output_manager as om

    real_write_tsv = om.write_tsv

    def write_tsv(frame, path, *args, **kwargs):
        if Path(path) == measurements_tsv_path(tree_with_generated_csv):
            raise OSError("disk full")
        return real_write_tsv(frame, path, *args, **kwargs)

    monkeypatch.setattr(om, "write_tsv", write_tsv)
    csv = measurements_csv_path(tree_with_generated_csv)
    before = csv.read_bytes()
    run_cli(None, tree_with_generated_csv, mode="recompile")
    assert csv.read_bytes() == before


def _mirror_frame() -> pl.DataFrame:
    return pl.DataFrame({"Metadata_ImageName": ["a", "b"], "Size_Area": [1.0, 2.0]})


def _old_mirror(out: Path) -> Path:
    """A deliverables folder holding a #281-era ``.tsv``/``.csv`` pair."""
    csv = measurements_csv_path(out)
    csv.parent.mkdir(parents=True)
    csv.write_text("old\n1\n", encoding="utf-8")
    measurements_tsv_path(out).write_text("old\n1\n", encoding="utf-8")
    return csv


def test_the_retirement_runs_inside_the_commit_guard(tmp_path, monkeypatch):
    """M5: with a guard given, the unlink happens inside one guarded window.

    The guard is the SLURM finalizer's real one,
    ``generation_publication_guard`` over an active generation, wrapped only
    to record when it is entered and left.
    """
    from phenotypic._cli._cli_output_manager import _seed_measurements
    from phenotypic._cli._cli_slurm_lifecycle import (
        generation_publication_guard,
        initialize_slurm_lifecycle,
    )

    out = tmp_path / "out"
    csv = _old_mirror(out)
    initialize_slurm_lifecycle(out, generation="gen-1", mode="ordinary")
    order = _record_mirror_fs_order(monkeypatch)

    @contextmanager
    def guard():
        order.append(("enter", "guard"))
        with generation_publication_guard(out, "gen-1"):
            yield
        order.append(("exit", "guard"))

    _seed_measurements(out, _mirror_frame(), commit_guard=guard)

    assert not csv.exists()
    at = order.index(("unlink", "measurements.csv"))
    assert order.index(("write", "measurements.tsv")) < at
    before = order[:at]
    last_enter = len(before) - 1 - before[::-1].index(("enter", "guard"))
    assert ("exit", "guard") not in before[last_enter:], order
    assert order[at + 1] == ("exit", "guard"), order


def test_with_no_guard_the_retirement_still_follows_the_tsv(tmp_path, monkeypatch):
    """Minor 7: ``commit_guard=None`` runs the unlink unguarded, still after the TSV."""
    from phenotypic._cli._cli_output_manager import _seed_measurements

    out = tmp_path / "out"
    csv = _old_mirror(out)
    order = _record_mirror_fs_order(monkeypatch)

    _seed_measurements(out, _mirror_frame(), commit_guard=None)

    assert not csv.exists()
    assert order == [("write", "measurements.tsv"), ("unlink", "measurements.csv")]
    assert pl.read_parquet(measurements_parquet_path(out)).height == 2


def test_a_seed_with_a_failed_tsv_write_keeps_the_csv(tmp_path, monkeypatch):
    """The unit twin of the finalize test: the write's failure is carried out."""
    import phenotypic._cli._cli_output_manager as om

    out = tmp_path / "out"
    csv = _old_mirror(out)

    def write_tsv(frame, path, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(om, "write_tsv", write_tsv)
    om._seed_measurements(out, _mirror_frame())
    assert csv.read_text(encoding="utf-8") == "old\n1\n"
    assert measurements_parquet_path(out).is_file()


# ----------------------------------------------------------------------
# Review of 64bc246ca, I1: the CLI's retirement also moves an older SLURM
# dashboard's download command to the TSV, so it never names the retired CSV.
# ----------------------------------------------------------------------


def test_a_full_run_migrate_moves_a_legacy_dashboard_download_to_the_tsv(v1_tree):
    """A pre-#283 SLURM tree, migrated: the dashboard follows the CSV's retirement.

    Nothing on the migrate path regenerates the dashboard, so the download
    command is fixed by the finalize step that retires the CSV, or not at all.
    """
    import stat

    from tests._output_layout import (
        assert_download_upgraded_to_tsv,
        write_legacy_slurm_dashboard,
    )

    csv = measurements_csv_path(v1_tree)
    assert csv.is_file()  # the premise: the tree still has the CSV
    dashboard = write_legacy_slurm_dashboard(v1_tree, mode=0o640)

    result = run_cli(None, v1_tree, mode="migrate")

    assert result.exit_code == 0, result.output
    assert not csv.exists()
    assert measurements_tsv_path(v1_tree).is_file()
    assert_download_upgraded_to_tsv(dashboard)
    assert stat.S_IMODE(dashboard.stat().st_mode) == 0o640


def test_the_dashboard_moves_inside_the_guard_before_the_csv_goes(
    tmp_path, monkeypatch
):
    """The upgrade shares the retirement's guarded window and precedes the unlink."""
    import phenotypic._cli._dashboard._generator as generator
    from phenotypic._cli._cli_output_manager import _seed_measurements
    from tests._output_layout import (
        assert_download_upgraded_to_tsv,
        write_legacy_slurm_dashboard,
    )

    out = tmp_path / "out"
    csv = _old_mirror(out)
    dashboard = write_legacy_slurm_dashboard(out)
    order = _record_mirror_fs_order(monkeypatch)
    real_upgrade = generator.upgrade_measurements_download

    def upgrade(path):
        order.append(("upgrade", Path(path).name))
        real_upgrade(path)

    monkeypatch.setattr(generator, "upgrade_measurements_download", upgrade)

    @contextmanager
    def guard():
        order.append(("enter", "guard"))
        yield
        order.append(("exit", "guard"))

    _seed_measurements(out, _mirror_frame(), commit_guard=guard)

    assert not csv.exists()
    assert_download_upgraded_to_tsv(dashboard)
    at = order.index(("upgrade", "dashboard.html"))
    assert order[at - 1] == ("enter", "guard"), order
    assert order[at + 1 : at + 3] == [
        ("unlink", "measurements.csv"),
        ("exit", "guard"),
    ], order


def test_a_dashboard_update_error_never_fails_the_finalize(
    tmp_path, monkeypatch, caplog
):
    """Best-effort like the unlink: the CSV still goes and the mirror is whole."""
    import phenotypic._cli._dashboard._generator as generator
    from phenotypic._cli._cli_output_manager import _seed_measurements

    out = tmp_path / "out"
    csv = _old_mirror(out)

    def cannot_update(path):
        raise PermissionError(path)

    monkeypatch.setattr(generator, "upgrade_measurements_download", cannot_update)
    with caplog.at_level("WARNING", logger=_OUTPUT_MANAGER):
        _seed_measurements(out, _mirror_frame())

    assert not csv.exists()
    assert pl.read_csv(measurements_tsv_path(out), separator="\t").height == 2
    assert pl.read_parquet(measurements_parquet_path(out)).height == 2
    assert "Could not update the measurements download" in caplog.text
