"""Every GUI metadata picker and reader takes a ``.tsv`` (spec PA9, D8; plan review I8).

Each test drives the surface's real entry point. The Excel/R case (Review
Focus 3) is a BOM plus a quoted field holding a tab, read through both Browse's
metadata panel and the run console's preflight.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("dash")
pytest.importorskip("dash_bootstrap_components")

from phenotypic._gui.shell._sandbox import SandboxRoot  # noqa: E402
from phenotypic.schema import IMAGE  # noqa: E402

ROWS = [("plate_a", "control"), ("plate_b", "stress")]
HEADER = (str(IMAGE.IMAGE_NAME), "Treatment")


def _write_table(path: Path, delimiter: str, *, bom: bool = False) -> Path:
    lines = [delimiter.join(HEADER)] + [delimiter.join(r) for r in ROWS]
    path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + "\n".join(lines).encode() + b"\n")
    return path


def _listed(node) -> set[str]:
    from tests.unit.gui.test_pipeline_pickers_hide_tune_specs import _listed_names

    return _listed_names(node)


def test_each_mounted_picker_lists_a_tsv(tmp_path):
    from phenotypic._gui.shell._source_picker import render_metadata_csv_picker_tree

    _write_table(tmp_path / "a.csv", ",")
    _write_table(tmp_path / "b.tsv", "\t")
    (tmp_path / "c.txt").write_text("x", encoding="utf-8")
    tree = render_metadata_csv_picker_tree(SandboxRoot.from_path(tmp_path))
    assert _listed(tree) == {"a.csv", "b.tsv"}


def test_the_tune_setup_picker_modal_lists_a_tsv(tmp_path):
    from phenotypic._gui.tune._layout import _build_setup_picker_modals

    _write_table(tmp_path / "b.tsv", "\t")
    modals = _build_setup_picker_modals(SandboxRoot.from_path(tmp_path))
    assert any("b.tsv" in _listed(modal) for modal in modals)


def test_the_tune_setup_suffixes_come_from_the_sdk_set():
    from phenotypic._gui.tune._setup_authoring import SETUP_METADATA_SUFFIXES
    from phenotypic.sdk_ import INPUT_TABLE_SUFFIXES

    assert SETUP_METADATA_SUFFIXES == INPUT_TABLE_SUFFIXES | {".parquet"}


def test_the_tune_setup_payload_accepts_a_tsv(tmp_path):
    from phenotypic._gui.tune._setup_authoring import setup_path_payload

    table = _write_table(tmp_path / "layout.tsv", "\t")
    assert setup_path_payload(SandboxRoot.from_path(tmp_path), table, kind="metadata")


def test_read_metadata_csv_table_reads_a_tsv_like_its_csv(tmp_path):
    from phenotypic._gui.shell._metadata_context import read_metadata_csv_table

    csv_cols, csv_rows = read_metadata_csv_table(_write_table(tmp_path / "t.csv", ","))
    tsv_cols, tsv_rows = read_metadata_csv_table(_write_table(tmp_path / "t.tsv", "\t"))
    assert (tsv_cols, tsv_rows) == (csv_cols, csv_rows)
    assert len(tsv_cols) == 2


def test_an_excel_tsv_reads_like_its_csv(tmp_path):
    """Review Focus 3: a BOM and a quoted field holding a tab."""
    from phenotypic._gui.shell._metadata_context import read_metadata_csv_table

    tsv = tmp_path / "plates.tsv"
    tsv.write_bytes(b"\xef\xbb\xbfMetadata_ImageName\tNote\nplate1\t\"a\tb\"\n")
    cols, rows = read_metadata_csv_table(tsv)
    assert cols[0] == "Metadata_ImageName"
    assert rows[0]["Metadata_Note"] == "a\tb"


def test_an_excel_tsv_passes_the_run_console_preflight(tmp_path):
    """The BOM and the quoted tab read as the CSV twin does: same verdict, same rows."""
    from phenotypic._gui.run_console._request_safety import build_metadata_preflight
    from phenotypic._gui.shell._metadata_context import metadata_payload_from_path

    source = tmp_path / "images"
    source.mkdir()
    (source / "plate_a.tif").write_bytes(b"x")
    sandbox = SandboxRoot.from_path(tmp_path)
    verdicts = {}
    for name, sep in (("plates.tsv", "\t"), ("plates.csv", ",")):
        table = tmp_path / name
        table.write_bytes(
            b"\xef\xbb\xbf"
            + f'{IMAGE.IMAGE_NAME}{sep}Note\nplate_a{sep}"a{sep}b"\n'.encode()
        )
        payload = metadata_payload_from_path(sandbox, table)
        assert payload is not None
        p = build_metadata_preflight(sandbox, str(source), payload)
        verdicts[name] = (
            p.compatibility,
            p.metadata_row_count,
            p.matched_source_count,
            p.join_columns,
            p.warnings,
        )
    assert verdicts["plates.tsv"] == verdicts["plates.csv"]
    assert verdicts["plates.tsv"][1:3] == (1, 1)
    assert "Ambient metadata" not in " ".join(verdicts["plates.tsv"][4])


def test_a_txt_table_is_refused_naming_both_suffixes(tmp_path):
    from phenotypic._gui.run_console._request_safety import build_metadata_preflight
    from phenotypic._gui.shell._metadata_context import metadata_payload_from_path

    source = tmp_path / "images"
    source.mkdir()
    (source / "plate_a.tif").write_bytes(b"x")
    sandbox = SandboxRoot.from_path(tmp_path)
    payload = metadata_payload_from_path(sandbox, _write_table(tmp_path / "t.csv", ","))
    _write_table(tmp_path / "plates.txt", ",")
    payload = {**payload, "relative_path": "plates.txt", "rel_path": "plates.txt"}
    preflight = build_metadata_preflight(sandbox, str(source), payload)
    assert preflight.compatibility == "blocked"
    assert any(".csv or .tsv" in w for w in preflight.warnings)


def test_the_reference_table_picker_accepts_a_tsv(tmp_path):
    import flask

    from phenotypic._gui._config import CFG_IMAGE_ROOT
    from phenotypic._gui.builder import _reference_metadata as rm

    tsv = tmp_path / "blank_map.tsv"
    tsv.write_text("ImageName\tBlankImage\nt01\tt00\n", encoding="utf-8")
    app = flask.Flask("tsv")
    app.config[CFG_IMAGE_ROOT] = tmp_path
    with app.app_context():
        value, message = rm.describe_reference_table(str(tsv))
    assert value.endswith("blank_map.tsv"), message
    assert ".csv, .tsv or .parquet" in rm.REFUSED_TABLE_MESSAGE


def _tsv_snapshot_output(tmp_path, *names: str) -> Path:
    from phenotypic.sdk_ import deliverables_dir

    output = tmp_path / "output"
    folder = deliverables_dir(output)
    folder.mkdir(parents=True)
    for name in names:
        (folder / name).write_text("ImageName\tBlankImage\nt01\tt00\n", encoding="utf-8")
    return output


def _reference_pipeline(tmp_path) -> str:
    from phenotypic import ImagePipeline
    from phenotypic.enhance import SubtractBlank

    path = tmp_path / "pipeline.json"
    path.write_text(ImagePipeline(ops={"sb": SubtractBlank()}).to_json(), encoding="utf-8")
    return str(path)


def test_the_reference_requirement_is_met_by_a_tsv_snapshot(tmp_path):
    from phenotypic._gui.run_console._callbacks import reference_metadata_requirement

    pipeline = _reference_pipeline(tmp_path)
    output = _tsv_snapshot_output(tmp_path, "metadata.tsv")
    assert reference_metadata_requirement(pipeline, None, output) is None


def test_both_snapshots_show_the_resolvers_message(tmp_path):
    from phenotypic._gui.run_console._callbacks import reference_metadata_requirement

    pipeline = _reference_pipeline(tmp_path)
    output = _tsv_snapshot_output(tmp_path, "metadata.tsv", "metadata.csv")
    message = reference_metadata_requirement(pipeline, None, output)
    assert message is not None and "metadata.tsv" in message and "metadata.csv" in message


def test_the_tune_setup_metadata_picker_callback_lists_a_tsv(tmp_path):
    """The re-render callback (navigation) uses the same suffix set as the modal."""
    import dash

    from phenotypic._gui.tune import _ids as ids
    from phenotypic._gui.tune._callbacks import _register_setup_picker_callbacks

    _write_table(tmp_path / "b.tsv", "\t")
    (tmp_path / "c.txt").write_text("x", encoding="utf-8")
    app = dash.Dash(__name__)
    _register_setup_picker_callbacks(app, SandboxRoot.from_path(tmp_path))
    render = next(
        spec["callback"].__wrapped__
        for key, spec in app.callback_map.items()
        if ids.TUNE_SETUP_METADATA_MODAL_BODY in key
        and spec["callback"].__wrapped__.__name__ == "_render_picker_body"
    )
    assert _listed(render(str(tmp_path))) == {"b.tsv"}
