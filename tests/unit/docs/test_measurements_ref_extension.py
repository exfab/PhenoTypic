"""Unit tests for the generated Measurements reference docs."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from typing import Any

import pytest
from pytest import MonkeyPatch

import phenotypic.schema as schema
from phenotypic.schema import Entry, MeasurementInfo, MetadataInfo
from phenotypic.util import measurement_producers


_REPO_ROOT = Path(__file__).resolve().parents[3]
_EXTENSION_PATH = (
    _REPO_ROOT / "docs" / "source" / "_extensions" / "measurements_ref.py"
)
_API_INDEX_PATH = (
    _REPO_ROOT / "docs" / "source" / "api_reference" / "index.rst"
)
_REF_ROOT = _REPO_ROOT / "docs" / "source" / "measurements_ref"
_PROSE_PATH = _REF_ROOT / "_overview_prose.md"
_PROSE_BLOCKS = ("reading", "tiers-intro", "tiers-table", "tiers-derived", "units")


def _load_extension(monkeypatch: MonkeyPatch) -> Any:
    # The extension imports nothing from Sphinx at module load, so these unit
    # tests do not require a Sphinx application.
    spec = importlib.util.spec_from_file_location(
        "measurements_ref_extension_under_test",
        _EXTENSION_PATH,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _canonical_public_classes() -> tuple[type[MeasurementInfo], ...]:
    classes: list[type[MeasurementInfo]] = []
    seen: set[type[MeasurementInfo]] = set()
    for name in schema.__all__:
        value = getattr(schema, name, None)
        if (
            name != "MeasurementInfo"
            and isinstance(value, type)
            and issubclass(value, MeasurementInfo)
            and bool(getattr(value, "__members__", None))
            and value not in seen
        ):
            classes.append(value)
            seen.add(value)
    return tuple(classes)


def _build_reference_tree(tmp_path: Path, monkeypatch: MonkeyPatch) -> Path:
    extension = _load_extension(monkeypatch)
    extension._build_pages(str(tmp_path))
    return tmp_path / "measurements_ref"


def _all_pages(docs_root: Path) -> dict[str, str]:
    return {
        path.relative_to(docs_root).with_suffix("").as_posix(): path.read_text(
            encoding="utf-8"
        )
        for path in sorted(docs_root.rglob("*.rst"))
    }


@pytest.fixture(scope="module")
def reference(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """The generated reference, built once for the read-only tests."""
    root = tmp_path_factory.mktemp("docs")
    extension = _load_extension(MonkeyPatch())
    extension._build_pages(str(root))
    return _all_pages(root / "measurements_ref")


# --------------------------------------------------------------------------- #
# Structure and sidebar
# --------------------------------------------------------------------------- #


def test_the_section_is_the_overview_and_three_tables(reference: dict[str, str]) -> None:
    assert set(reference) == {"index", "outputs", "quality_control", "metadata"}


def test_sidebar_is_exactly_the_four_pages(reference: dict[str, str]) -> None:
    overview = reference["index"]
    assert overview.count(".. toctree::") == 1
    assert (
        ".. toctree::\n   :hidden:\n\n"
        "   Overview <self>\n"
        "   outputs\n"
        "   quality_control\n"
        "   metadata\n\n"
    ) in overview
    for name in ("outputs", "quality_control", "metadata"):
        assert ".. toctree::" not in reference[name], name


def test_outlier_removers_have_no_page(reference: dict[str, str]) -> None:
    # They drop rows and add no columns, so there is nothing to document.
    combined = "\n".join(reference.values())
    assert "MADOutlierRemover" not in combined
    assert "TukeyOutlierRemover" not in combined


def test_setup_generates_the_new_pages_before_source_discovery(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    extension = _load_extension(monkeypatch)
    callbacks: dict[str, Any] = {}

    class FakeApp:
        srcdir = str(tmp_path)

        def connect(self, event: str, callback: Any) -> None:
            callbacks[event] = callback

    extension.setup(FakeApp())

    assert set(callbacks) == {"config-inited"}
    callbacks["config-inited"](FakeApp(), object())
    docs_root = tmp_path / "measurements_ref"
    assert sorted(path.name for path in docs_root.iterdir()) == [
        "index.rst",
        "metadata.rst",
        "outputs.rst",
        "quality_control.rst",
    ]


def test_rebuild_removes_retired_entries_and_keeps_the_prose(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    docs_root = tmp_path / "measurements_ref"
    for folder in ("measure", "qc", "models", "correction", "shared", "categories", "metadata", "measurements"):
        (docs_root / folder).mkdir(parents=True)
        (docs_root / folder / "index.rst").write_text("stale")
    (docs_root / "tier_system.md").write_text("retired")
    (docs_root / "_overview_prose.md").write_text("hand-written")

    _build_reference_tree(tmp_path, monkeypatch)

    assert (docs_root / "_overview_prose.md").read_text() == "hand-written"
    assert sorted(path.name for path in docs_root.iterdir()) == [
        "_overview_prose.md",
        "index.rst",
        "metadata.rst",
        "outputs.rst",
        "quality_control.rst",
    ]


def test_prose_is_tracked_and_the_tier_page_is_not() -> None:
    gitignore = (_REPO_ROOT / ".gitignore").read_text()
    assert "!docs/source/measurements_ref/_overview_prose.md" in gitignore
    assert "tier_system.md" not in gitignore
    assert not (_REF_ROOT / "tier_system.md").exists()
    conf = (_REPO_ROOT / "docs" / "source" / "conf.py").read_text()
    assert '"measurements_ref/_*.md"' in conf


# --------------------------------------------------------------------------- #
# Overview (spec §7)
# --------------------------------------------------------------------------- #


def _prose_block(text: str, block: str) -> str:
    start, end = f"<!-- {block}:start -->", f"<!-- {block}:end -->"
    assert text.count(start) == 1, block
    assert text.count(end) == 1, block
    return text.split(start, 1)[1].split(end, 1)[0]


def _include(block: str) -> str:
    return (
        ".. include:: _overview_prose.md\n"
        "   :parser: myst_parser.sphinx_\n"
        f"   :start-after: <!-- {block}:start -->\n"
        f"   :end-before: <!-- {block}:end -->\n"
    )


def test_tier_labels_are_in_the_generated_rst(reference: dict[str, str]) -> None:
    # B1: a label inside a :parser: include never becomes a Sphinx label.
    overview = reference["index"]
    assert ".. _measurement-classification:\n\nTiers\n-----\n" in overview
    assert re.search(r"\.\. _measurement-tiers:\n\n\.\. include:: _overview_prose\.md", overview)
    assert f".. _measurement-tiers:\n\n{_include('tiers-table')}" in overview
    tiers = overview.index(".. _measurement-classification:")
    assert tiers < overview.index(_include("tiers-intro")) < overview.index(".. _measurement-tiers:")
    assert overview.index(_include("tiers-table")) < overview.index(_include("tiers-derived"))


def test_prose_has_no_headings_or_labels() -> None:
    text = _PROSE_PATH.read_text(encoding="utf-8")
    assert not [line for line in text.splitlines() if line.startswith("#")]
    assert not re.search(r"^\(.+\)=", text, re.MULTILINE)
    assert "{eval-rst}" not in text


def test_every_prose_block_exists_and_is_included(reference: dict[str, str]) -> None:
    text = _PROSE_PATH.read_text(encoding="utf-8")
    overview = reference["index"]
    for block in _PROSE_BLOCKS:
        assert _prose_block(text, block).strip(), block
        assert overview.count(_include(block)) == 1, block
    assert set(re.findall(r"<!-- ([a-z-]+):start -->", text)) == set(_PROSE_BLOCKS)
    # The tiers-table block starts with the table, so the label lands on it.
    assert _prose_block(text, "tiers-table").strip().startswith("| Tier |")


def test_overview_sections_are_in_spec_order(reference: dict[str, str]) -> None:
    overview = reference["index"]
    headings = re.findall(r"^(.+)\n([=-])\2+\n", overview, re.MULTILINE)
    assert [title for title, _rule in headings] == [
        "Measurements",
        "Where the columns come from",
        "Reading a measurements table",
        "Where tables are written",
        "Tiers",
        "Categories",
        "Units",
    ]
    assert overview.index(".. grid::") < overview.index("Where the columns come from")
    assert overview.index("Reading a measurements table") < overview.index(_include("reading"))
    assert overview.index("\nUnits\n") < overview.index(_include("units"))


def test_cards_and_counts_match_the_rows(reference: dict[str, str], rows: tuple[Any, ...]) -> None:
    from collections import Counter

    overview = reference["index"]
    counts = Counter(row.table for row in rows)
    for docname, title, table in (
        ("outputs", "Measurement outputs", "outputs"),
        ("quality_control", "Quality control", "quality-control"),
        ("metadata", "Metadata", "metadata"),
    ):
        card = overview.split(f".. grid-item-card:: {title}\n", 1)[1].split("\n\n   .. ", 1)[0]
        assert f":link: {docname}\n" in card
        assert f"**{counts[table]} columns.**" in card
    by_stage = Counter((row.table, row.stage) for row in rows)
    where = overview.split("Where the columns come from", 1)[1].split("Reading a", 1)[0]
    for (table, stage), count in by_stage.items():
        if stage:
            assert f"     - {stage}\n     - {count}\n" in where, (table, stage)
    assert f"     - {counts['metadata']}\n" in where
    assert sum(by_stage.values()) == 373


def test_category_anchors_and_links(reference: dict[str, str], rows: tuple[Any, ...]) -> None:
    from phenotypic.schema import CATEGORIES

    overview = reference["index"]
    section = overview.split(".. _measurement-categories:\n\nCategories\n", 1)[1]
    section = section.split("\nUnits\n", 1)[0]
    for category in CATEGORIES:
        assert section.count(f".. _{category.anchor}:\n") == 1
        assert category.display_name in section
        assert category.desc in section
        # The link filters Measurement outputs, so the count is of its rows.
        count = sum(
            1 for row in rows if row.table == "outputs" and category in row.member.categories
        )
        if count:
            assert f"{count} columns" in section
            assert f"<outputs.html#category={category.label}>`__" in section
            assert f"measurements_by_category/{category.label}.tsv" in section
        else:
            assert f"<outputs.html#category={category.label}>`__" not in section
    starting = sum(1 for row in rows if CATEGORIES.STARTING_METRICS in row.member.categories)
    assert starting == 8
    # Every category badge the API reference renders resolves on the Overview.
    anchors = {
        anchor
        for info in _canonical_public_classes()
        for anchor in re.findall(r"<(measurement-category-[a-z0-9]+)>", info.rst_table())
    }
    assert anchors
    for anchor in anchors:
        assert f".. _{anchor}:" in overview


def test_a_category_without_members_says_so_in_a_sentence(ext: Any) -> None:
    class _EmptyCategory:
        anchor = "measurement-category-empty"
        display_name = "Empty"
        desc = "A category nothing is tagged with yet."
        label = "Empty"

    text = "\n".join(ext._category_lines(_EmptyCategory(), 0))
    assert ".. _measurement-category-empty:" in text
    assert "A category nothing is tagged with yet." in text
    assert "No columns carry this category yet." in text
    assert "outputs.html#category=" not in text
    assert ".. list-table::" not in text


def test_file_table_uses_tsv_names(reference: dict[str, str]) -> None:
    overview = reference["index"]
    files = overview.split("Where tables are written", 1)[1].split("\nTiers\n", 1)[0]
    assert "``deliverables/measurements.tsv``" in files
    assert "``deliverables/measurements_by_feature/<Operation>.tsv``" in files
    assert "``deliverables/measurements_by_category/<Category>.tsv``" in files
    assert "``deliverables/<Model>.tsv``" in files
    assert ".csv" not in files
    assert "categories/index" not in overview


def test_badge_anchors_are_the_overview_labels() -> None:
    # The Type badges in the API reference link to these two labels.
    badges = " ".join(member.use_badge for info in _canonical_public_classes() for member in info)
    assert set(re.findall(r"<(measurement-[a-z]+)>", badges)) == {
        "measurement-tiers",
        "measurement-classification",
    }


_RETIRED_REFERENCES = (
    "measurement-op-",
    "measurement-info-",
    "measurement-shared-columns",
    "measurements_ref/tier_system",
    "measurements_ref/categories",
    "measurements_ref/shared",
    "measurements_ref/metadata/index",
    "measurements_ref/measure/",
    "measurements_ref/qc/",
    "measurements_ref/models/",
    "measurements_ref/correction/",
    "_class_section",
)

_SCANNED_SUFFIXES = {".py", ".md", ".rst", ".html", ".txt", ".js", ".css", ".yaml", ".yml"}


def test_no_file_references_a_retired_label_or_path() -> None:
    this_file = Path(__file__).resolve()
    paths = [_REPO_ROOT / "CLAUDE.md"]
    for root in ("docs/source", "src", "tests"):
        paths.extend(path for path in (_REPO_ROOT / root).rglob("*") if path.is_file())
    hits = []
    for path in paths:
        relative = path.relative_to(_REPO_ROOT).as_posix()
        if (
            path.resolve() == this_file
            or "/_build/" in f"/{relative}/"
            or relative.startswith("docs/source/measurements_ref/")
            or path.suffix not in _SCANNED_SUFFIXES
        ):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        hits.extend(f"{relative}: {needle}" for needle in _RETIRED_REFERENCES if needle in text)
    assert hits == []


# --------------------------------------------------------------------------- #
# Every schema documented once, and only what appears in output tables
# --------------------------------------------------------------------------- #


def test_members_never_written_are_left_out(reference: dict[str, str]) -> None:
    combined = "\n".join(reference.values())
    for member in (
        schema.GRID.ROW_INTERVAL_START,
        schema.GRID.COL_INTERVAL_END,
        schema.IMAGE.UUID,
        schema.IMAGE.PARENT_UUID,
    ):
        assert f"``{member.value}``" not in combined
    assert "``Grid_RowNum``" in combined
    assert "``Metadata_ImageName``" in combined


def test_compatibility_alias_is_deduplicated_to_canonical_class(
    reference: dict[str, str],
) -> None:
    combined = "\n".join(reference.values())
    assert combined.count(":py:class:`ORIENTATION_ZONE_DIAGNOSTIC <") == 1
    assert "phenotypic.schema.ORIENTATION_ZONES>" not in combined
    assert '"schema": "ORIENTATION_ZONES"' not in combined


def test_an_undeclared_public_schema_fails_the_build(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    class FUTURE_MEASUREMENT(MeasurementInfo):
        @classmethod
        def metric_family(cls) -> str:
            return "FutureMeasurement"

        VALUE = Entry("Value", "A future measurement value.")

    monkeypatch.setattr(schema, "FUTURE_MEASUREMENT", FUTURE_MEASUREMENT, raising=False)
    monkeypatch.setattr(schema, "__all__", [*schema.__all__, "FUTURE_MEASUREMENT"])

    with pytest.raises(RuntimeError, match="FUTURE_MEASUREMENT is public but has no place in the reference"):
        _build_reference_tree(tmp_path, monkeypatch)


def test_a_future_metadata_owner_is_documented_automatically(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    class FUTURE_METADATA(MetadataInfo):
        FUTURE_VALUE = Entry("FutureValue", "A future metadata value.")

    monkeypatch.setattr(schema, "FUTURE_METADATA", FUTURE_METADATA, raising=False)
    monkeypatch.setattr(schema, "__all__", [*schema.__all__, "FUTURE_METADATA"])

    metadata = _all_pages(_build_reference_tree(tmp_path, monkeypatch))["metadata"]
    assert "   * - ``Metadata_FutureValue``\n" in metadata
    assert ":py:class:`FUTURE_METADATA <phenotypic.schema.FUTURE_METADATA>`" in metadata


def test_omitted_member_names_must_exist(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    extension = _load_extension(monkeypatch)
    monkeypatch.setitem(
        extension._OMITTED_MEMBERS, "GRID", frozenset({"RENAMED_AWAY"})
    )
    with pytest.raises(RuntimeError, match="GRID.RENAMED_AWAY"):
        extension._build_pages(str(tmp_path))


# --------------------------------------------------------------------------- #
# Column names are the headers actually written
# --------------------------------------------------------------------------- #


def _name_cells(text: str) -> list[str]:
    return re.findall(r"^   \* - ``([^`]+)``$", text, flags=re.MULTILINE)


def test_tables_show_each_producers_emitted_header(
    reference: dict[str, str], monkeypatch: MonkeyPatch
) -> None:
    extension = _load_extension(monkeypatch)
    cells = {
        cell
        for docname in ("outputs", "quality_control")
        for cell in _name_cells(reference[docname])
    }
    for page in extension._operation_pages():
        producer = page.producer
        for info_cls in producer.primary_infos:
            for member in extension._emitted_members(info_cls):
                assert producer.output_header(member) in cells, (producer.output_key, member)
        # A stage-shared schema is one row per stage, as the group's pattern.
        for info_cls in producer.shared_infos:
            for member in extension._emitted_members(info_cls):
                assert page.group.base.output_header(member) in cells, (producer.output_key, member)


def test_schema_is_included_in_api_reference_autosummary() -> None:
    api_index = _API_INDEX_PATH.read_text()

    assert "   phenotypic.schema\n" in api_index


# --------------------------------------------------------------------------- #
# Navbar, sidebar resizing and the table assets
# --------------------------------------------------------------------------- #


def test_navbar_measurements_is_a_plain_link_to_the_overview() -> None:
    navbar = (_REPO_ROOT / "docs" / "source" / "_templates" / "navbar-nav.html").read_text()
    item = navbar[navbar.index("{# --- Measurements") : navbar.index("{# --- Remaining")]
    assert "pathto('measurements_ref/index')" in item
    assert "_pn.startswith('measurements_ref/')" in item
    assert "dropdown" not in item


def test_sidebar_resize_assets_are_registered_and_match_theme_breakpoints() -> None:
    conf = (_REPO_ROOT / "docs" / "source" / "conf.py").read_text()
    assert '"sidebar-resize.css"' in conf
    assert '"sidebar-resize.js"' in conf
    css = (_REPO_ROOT / "docs" / "source" / "_static" / "sidebar-resize.css").read_text()
    # pydata-sphinx-theme turns the sidebars into drawers below lg / xl.
    assert "@media (min-width: 960px)" in css
    assert "@media (min-width: 1200px)" in css


def test_table_assets_are_registered() -> None:
    conf = (_REPO_ROOT / "docs" / "source" / "conf.py").read_text()
    assert '"measurements-table.css"' in conf
    assert '("measurements-table.js", {"defer": "defer"})' in conf


# --------------------------------------------------------------------------- #
# Cleanup follows the data, not a fixed list
# --------------------------------------------------------------------------- #


def test_a_shared_only_entry_in_an_unknown_section_fails_the_build(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    extension = _load_extension(monkeypatch)
    monkeypatch.setattr(
        extension, "_SHARED_ONLY", (*extension._SHARED_ONLY, ("OBJECT", "nowhere", ""))
    )
    with pytest.raises(RuntimeError, match="section 'nowhere'"):
        extension._build_pages(str(tmp_path))


def test_rebuild_keeps_and_warns_about_an_unregistered_hand_written_page(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    docs_root = tmp_path / "measurements_ref"
    docs_root.mkdir()
    (docs_root / "faq.md").write_text("hand-written, not registered")

    with pytest.warns(UserWarning, match="measurements_ref/faq.md is not generated"):
        _build_reference_tree(tmp_path, monkeypatch)

    assert (docs_root / "faq.md").read_text() == "hand-written, not registered"


# --------------------------------------------------------------------------- #
# Column rows and table placement (spec §6)
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def ext() -> Any:
    """The extension module, loaded once for the read-only record tests."""
    return _load_extension(MonkeyPatch())


def _member_key(member: Any) -> tuple[str, str]:
    # Members are str enums that compare by value, so key them by schema and name.
    return (type(member).__name__, member.name)


@pytest.fixture(scope="module")
def rows(ext: Any) -> tuple[Any, ...]:
    return ext._column_rows(ext._operation_pages())


def _row(rows: tuple[Any, ...], header: str) -> Any:
    matches = [row for row in rows if row.header == header]
    assert len(matches) == 1, f"{header}: {len(matches)} rows"
    return matches[0]


def test_every_documented_member_has_exactly_one_row(ext: Any, rows: tuple[Any, ...]) -> None:
    pages = ext._operation_pages()
    documented = {
        _member_key(member)
        for member in ext._documented_members(ext._documented_infos(pages))
    }
    keys = [_member_key(row.member) for row in rows]
    assert len(keys) == len(set(keys))
    assert set(keys) == documented


@pytest.mark.parametrize(
    "header, table, stage",
    [
        ("Size_Area", "outputs", "Object measurements"),
        ("Bbox_CenterRR", "outputs", "Object measurements"),
        ("ModelMetrics_<metric>_R2", "outputs", "Growth models"),
        ("Object_Label", "outputs", "Identity"),
        ("Grid_RowNum", "outputs", "Identity"),
        ("QC_<name>_Flag", "quality-control", "Quality checks"),
        ("EdgeCorrection_NewVal-<column>", "quality-control", "Plate correction"),
        ("Curation_Category", "quality-control", "Curation"),
        ("QC_MetadataOnly", "quality-control", "Curation"),
    ],
)
def test_column_goes_in_the_spec_table(
    rows: tuple[Any, ...], header: str, table: str, stage: str
) -> None:
    row = _row(rows, header)
    assert (row.table, row.stage, row.group) == (table, stage, "")


def test_metadata_rows_carry_their_group(rows: tuple[Any, ...]) -> None:
    row = _row(rows, "Metadata_ImageName")
    assert (row.table, row.stage, row.group) == ("metadata", "", "Image")
    assert row.info is schema.IMAGE
    assert {row.group for row in rows if row.table == "metadata"} >= {"Image", "Culture"}
    assert all(row.group == "" for row in rows if row.table != "metadata")


def test_table_sizes_at_0_21_1(rows: tuple[Any, ...]) -> None:
    from collections import Counter

    assert Counter(row.table for row in rows) == {
        "outputs": 265,
        "quality-control": 38,
        "metadata": 70,
    }


def test_rows_are_ordered_by_table_then_stage(ext: Any, rows: tuple[Any, ...]) -> None:
    order = [
        (ext._TABLES.index(row.table), ext._STAGES[row.table].index(row.stage) if row.stage else 0)
        for row in rows
    ]
    assert order == sorted(order)
    assert all(row.stage in ext._STAGES[row.table] or row.table == "metadata" for row in rows)


def test_stage_shared_rows_list_every_sharing_producer(rows: tuple[Any, ...]) -> None:
    qc_checks = tuple(
        p.output_key for p in measurement_producers() if schema.QUALITY_CHECK in p.shared_infos
    )
    assert len(qc_checks) == 8
    flag = _row(rows, "QC_<name>_Flag")
    assert flag.operations == qc_checks
    assert flag.shared_wording == "Every quality check"
    r2 = _row(rows, "ModelMetrics_<metric>_R2")
    assert len(r2.operations) == 3
    assert r2.shared_wording == "Every growth model"
    assert _row(rows, "Object_Label").shared_wording == "Every row"
    assert _row(rows, "QC_MetadataOnly").shared_wording == "With a metadata file"
    assert _row(rows, "Curation_Category").shared_wording == "After curation"
    size = _row(rows, "Size_Area")
    assert size.operations == ("MeasureSize",)
    assert size.shared_wording == ""


def test_shared_notes_are_carried(rows: tuple[Any, ...]) -> None:
    assert "GridImage" in _row(rows, "Grid_RowNum").note
    assert "--metadata" in _row(rows, "QC_MetadataOnly").note
    assert "curation_labels.parquet" in _row(rows, "Curation_Category").note
    bbox = [row for row in rows if row.info is schema.BBOX]
    assert len(bbox) == 10
    for row in bbox:
        assert "every row" in row.note
        assert "MeasureBounds" in row.note
    assert _row(rows, "Size_Area").note == ""
    # Notes land on a different page from the shared one, so no relative :doc: links.
    assert not any(":doc:`.." in row.note for row in rows)


def test_header_falls_back_to_the_member_value(rows: tuple[Any, ...]) -> None:
    for header in ("Object_Label", "Grid_RowNum", "QC_MetadataOnly", "Curation_Category"):
        row = _row(rows, header)
        assert row.header == row.member.value


def test_an_unplaced_group_or_section_fails_the_build(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    extension = _load_extension(monkeypatch)
    placement = dict(extension._PLACEMENT)
    del placement[("group", "correction")]
    del placement[("stages", "qc")]
    monkeypatch.setattr(extension, "_PLACEMENT", placement)
    with pytest.raises(RuntimeError, match=r"\('group', 'correction'\)") as excinfo:
        extension._build_pages(str(tmp_path))
    assert "('stages', 'qc')" in str(excinfo.value)


def test_a_several_schema_spanning_both_tables_fails_the_build(monkeypatch: MonkeyPatch) -> None:
    import dataclasses

    extension = _load_extension(monkeypatch)
    pages = extension._operation_pages()
    icc = next(page for page in pages if page.name == "ICC")
    claims_size = dataclasses.replace(
        icc,
        producer=dataclasses.replace(
            icc.producer, primary_infos=(*icc.producer.primary_infos, schema.SIZE)
        ),
    )
    pages = tuple(claims_size if page is icc else page for page in pages)
    with pytest.raises(RuntimeError, match="SIZE"):
        extension._check_coverage(extension._documented_infos(pages), pages)
    with pytest.raises(RuntimeError, match="SIZE"):
        extension._column_rows(pages)


def test_a_several_schema_in_one_table_takes_its_producers_stage(monkeypatch: MonkeyPatch) -> None:
    import dataclasses

    extension = _load_extension(monkeypatch)
    pages = extension._operation_pages()
    size = next(page for page in pages if page.name == "MeasureSize")
    twin = dataclasses.replace(
        size, producer=dataclasses.replace(size.producer, output_key="MeasureSizeTwin")
    )
    rows = extension._column_rows((*pages, twin))
    area = _row(rows, "Size_Area")
    assert (area.table, area.stage) == ("outputs", "Object measurements")
    assert area.operations == ("MeasureSize", "MeasureSizeTwin")
    assert area.note == ""


# --------------------------------------------------------------------------- #
# Operation records for the detail drawer
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def records(ext: Any) -> dict[str, Any]:
    return ext._operation_records(ext._operation_pages())


def _qc_check_names() -> list[str]:
    return [
        p.output_key for p in measurement_producers() if schema.QUALITY_CHECK in p.shared_infos
    ]


def test_measure_size_record(records: dict[str, Any]) -> None:
    rec = records["MeasureSize"]
    p = {r["name"]: r for r in rec.params}
    assert p["angular_bins"] == {
        **p["angular_bins"],
        "type": "integer",
        "default": "360",
        "required": False,
    }
    assert set(p["angular_bins"]) == {"name", "type", "default", "required", "desc"}
    assert p["angular_bins"]["desc"]
    assert rec.api == "phenotypic.measure.MeasureSize"
    assert rec.summary == "Measure the key size magnitudes of each detected colony."
    assert (rec.name, rec.group_slug, rec.group_caption) == (
        "MeasureSize",
        "measure",
        "Object measurements",
    )


def test_default_factory_fields_are_not_required(records: dict[str, Any]) -> None:
    names = _qc_check_names()
    assert len(names) == 8
    for name in names:
        unmatched = {r["name"]: r for r in records[name].params}["unmatched_groups"]
        assert unmatched["required"] is False
        assert unmatched["default"] == "[]"


def test_required_fields_have_no_default(ext: Any) -> None:
    from pydantic import BaseModel

    class _Needs(BaseModel):
        on: str
        bins: int = 4

    p = {r["name"]: r for r in ext._param_rows(_Needs)}
    assert (p["on"]["required"], p["on"]["default"], p["on"]["type"]) == (True, "", "string")
    assert (p["bins"]["required"], p["bins"]["default"]) == (False, "4")


def test_oneof_and_untyped_fields_get_a_type(records: dict[str, Any]) -> None:
    metadata = {r["name"]: r for r in records["ExpectedVsDetectedCount"].params}["metadata"]
    assert metadata["type"] == "string | object | null"
    for model in ("LinearLagModel", "LinearCapAndLagModel"):
        s0_prior = {r["name"]: r for r in records[model].params}["s0_prior"]
        assert s0_prior["type"] == "any"
    for record in records.values():
        assert all(row["type"] for row in record.params), record.name


def test_enum_fields_list_their_values(ext: Any) -> None:
    from typing import Literal

    from pydantic import BaseModel

    class _Pick(BaseModel):
        mode: Literal["mean", "median"] = "mean"

    assert ext._param_rows(_Pick)[0]["type"] == "mean | median"


def test_every_operation_has_a_record(ext: Any, records: dict[str, Any]) -> None:
    names = [page.name for page in ext._operation_pages()]
    assert list(records) == names
    assert len(names) == 24


def test_group_base_placeholders_are_included(records: dict[str, Any]) -> None:
    for name in _qc_check_names():
        assert "<name>" in records[name].placeholders
    assert "<metric>" in records["LogGrowthModel"].placeholders
    texture = records["MeasureTexture"].placeholders
    assert texture and "<name>" not in texture
    # Raw RST, converted only when the page writes its JSON.
    assert "``" in records["ICC"].placeholders["<name>"]


def test_switches_are_found(records: dict[str, Any]) -> None:
    color = {info.__name__: param for info, param in records["MeasureColor"].switches.items()}
    assert color == {"ColorXYZ": "include_XYZ", "Colorxy": "include_xy"}
    zones = set(records["MeasureOrientationZones"].switches.values())
    assert zones == {"include_diagnostics"}
    assert records["MeasureSize"].switches == {}


def test_facts_say_edge_correction_is_not_written_by_the_cli(records: dict[str, Any]) -> None:
    # Records keep RST for the page; the JSON gets the HTML.
    facts = dict(records["EdgeCorrector"].facts)
    assert "a CLI run does not write it to a file" in facts["Written to"]
    assert "``analyze()``" in facts["Written to"]


def test_facts_name_the_tsv_files_the_cli_writes(records: dict[str, Any]) -> None:
    size = dict(records["MeasureSize"].facts)["Written to"]
    assert "measurements_by_feature/MeasureSize.tsv" in size
    model = dict(records["LogGrowthModel"].facts)["Written to"]
    assert "LogGrowthModel.tsv" in model
    assert ".csv" not in size + model


def test_operation_json_prose_is_html(reference: dict[str, str]) -> None:
    for docname in _TABLE_PAGES:
        for name, op in _page_json(reference[docname])["operations"].items():
            assert "``" not in op["summary"] + str(op["facts"]), name
    qc = _page_json(reference["quality_control"])["operations"]
    assert "<code>" in qc["ICC"]["summary"]
    assert "<code>analyze()</code>" in dict(qc["EdgeCorrector"]["facts"])["Written to"]


def test_json_prose_escapes_and_codes(ext: Any) -> None:
    assert ext._json_prose("a ``x<y`` and :class:`Foo`") == "a <code>x&lt;y</code> and Foo"


@pytest.mark.parametrize(
    "rst, html",
    [
        (":py:class:`Size <phenotypic.schema.SIZE>`", "Size"),
        (":class:`~phenotypic.measure.MeasureSize`", "MeasureSize"),
        (":math:`\\sigma^2`", "\\sigma^2"),
        ("``a`` & ``b``", "<code>a</code> &amp; <code>b</code>"),
        ("x </script>", "x &lt;/script&gt;"),
        ("plain", "plain"),
        ("pad **per side**, *not* total", "pad <strong>per side</strong>, <em>not</em> total"),
        ("the ``a*b`` and ``**kw``", "the <code>a*b</code> and <code>**kw</code>"),
        ("CIE L* and a* stay", "CIE L* and a* stay"),
        (".. note:: Pruned points stay.", "Pruned points stay."),
        ("Fit.\n\n.. note::\n   Pruned.", "Fit.\n\n\n   Pruned."),
    ],
)
def test_json_prose_strips_roles_to_their_text(ext: Any, rst: str, html: str) -> None:
    assert ext._json_prose(rst) == html


# --------------------------------------------------------------------------- #
# The three column-table pages (spec §8)
# --------------------------------------------------------------------------- #

_TABLE_PAGES = ("outputs", "quality_control", "metadata")
_JSON_BLOCK = re.compile(
    r'<script type="application/json" class="pht-coltable-data">(.*?)</script>', re.DOTALL
)


def _page_json(text: str) -> dict[str, Any]:
    import json

    (payload,) = _JSON_BLOCK.findall(text)
    return json.loads(payload)


def _coltable(text: str) -> str:
    """The page's column list-table, from its directive to the first unindented line."""
    start = text.index(".. list-table::\n   :header-rows: 1\n   :class: pht-coltable")
    end = re.compile(r"\n\n(?=\S)").search(text, start)
    assert end is not None
    return text[start : end.start()]


def _header_cells(table: str) -> list[str]:
    head = table.split("   * - ", 2)[1]
    return [line.strip().removeprefix("- ") for line in head.strip().splitlines()]


def _body_rows(table: str) -> list[str]:
    """Each body row's RST, from its ``* -`` marker to the next."""
    return table.split("\n   * - ")[2:]


def _row_cells(row: str) -> list[str]:
    """Split one row into its cells' text (continuation lines kept, dedented)."""
    cells: list[str] = []
    for line in ("     - " + row).splitlines():
        if line.startswith("     - ") or line == "     -":
            cells.append(line[7:])
        else:
            cells[-1] += "\n" + line[7:]
    return [cell.strip() for cell in cells]


def _page_row(text: str, header: str) -> list[str]:
    (row,) = [r for r in _body_rows(_coltable(text)) if r.startswith(f"``{header}``\n")]
    return _row_cells(row)


@pytest.mark.parametrize(
    "docname, header",
    [
        ("outputs", ["Column", "Description", "Unit", "Operation", "Derived from", "Tier"]),
        ("quality_control", ["Column", "Description", "Unit", "Operation", "Derived from", "Stage"]),
        ("metadata", ["Column", "Description", "Group", "Written by", "REMBI module"]),
    ],
)
def test_table_columns_are_in_spec_order(
    reference: dict[str, str], docname: str, header: list[str]
) -> None:
    table = _coltable(reference[docname])
    assert _header_cells(table) == header
    for row in _body_rows(table):
        assert len(_row_cells(row)) == len(header), row[:60]


#: pydata-sphinx-theme's per-page switch, which no generated page may carry.
_NO_SECONDARY_SIDEBAR = ":html_theme.sidebar_secondary.remove:"


def test_no_page_removes_the_secondary_sidebar(reference: dict[str, str]) -> None:
    # Removing it leaves Bootstrap's ScrollSpy (pydata-sphinx-theme) without a
    # target, so it scans every link and throws a pageerror on the
    # ``#family=SIZE`` links. The table pages hide it with CSS instead.
    for docname, text in reference.items():
        assert _NO_SECONDARY_SIDEBAR not in text, docname


def test_the_css_hides_the_secondary_sidebar_on_table_pages_only() -> None:
    css = (_REPO_ROOT / "docs" / "source" / "_static" / "measurements-table.css").read_text()
    assert re.search(
        r"body:has\(table\.pht-coltable\) \.bd-sidebar-secondary[^{]*\{[^}]*display:\s*none", css
    )


def test_table_pages_carry_their_labels_and_titles(reference: dict[str, str]) -> None:
    for docname, (label, title) in {
        "outputs": ("measurements-outputs", "Measurement outputs"),
        "quality_control": ("measurements-quality-control", "Quality control"),
        "metadata": ("measurements-metadata", "Metadata"),
    }.items():
        assert reference[docname].startswith(
            f".. _{label}:\n\n{title}\n{'=' * len(title)}\n"
        )
    assert ":doc:`/explanation/metadata_namespace`" in reference["metadata"]


def test_table_class_names_survive_docutils(reference: dict[str, str]) -> None:
    from docutils.parsers.rst import directives

    for docname in _TABLE_PAGES:
        (value,) = re.findall(r"^   :class: (pht-coltable.*)$", reference[docname], re.MULTILINE)
        assert " ".join(directives.class_option(value)) == value
        key = _page_json(reference[docname])["table"]
        assert value == f"pht-coltable pht-coltable-{key}"


def test_json_keys_equal_the_table_rows(
    reference: dict[str, str], rows: tuple[Any, ...], ext: Any
) -> None:
    for table, docname in ext._TABLE_DOCNAMES.items():
        text = reference[docname]
        cells = _name_cells(_coltable(text))
        data = _page_json(text)
        assert data["table"] == table
        assert list(data["columns"]) == cells
        assert cells == [row.header for row in rows if row.table == table]


def test_no_line_exceeds_the_docutils_line_length_limit(reference: dict[str, str]) -> None:
    # docutils drops a whole document with a line over 10 000 characters.
    for docname, text in reference.items():
        assert max(map(len, text.splitlines())) < 10_000, docname


def test_json_block_escapes_script_and_comment_openers(ext: Any) -> None:
    import json

    payload = {"x": "<!-- </script> -->"}
    lines = ext._json_block(payload)
    body = "\n".join(lines[3:-2])
    assert "<!--" not in body
    assert "</" not in body
    assert json.loads(body) == payload


def test_json_never_closes_its_script(reference: dict[str, str]) -> None:
    for docname in _TABLE_PAGES:
        (payload,) = _JSON_BLOCK.findall(reference[docname])
        assert "</" not in payload
        assert "<!--" not in payload


def test_column_json_has_the_contract_keys(reference: dict[str, str]) -> None:
    keys = {
        "label", "schema", "stage", "kind", "tier", "derivation", "derives_from", "family",
        "categories", "operations", "placeholders", "note_id", "group", "written_by", "rembi",
    }
    op_keys = {"group", "group_caption", "summary", "params", "facts", "columns"}
    for docname in _TABLE_PAGES:
        data = _page_json(reference[docname])
        for header, column in data["columns"].items():
            assert set(column) == keys, header
            for name in column["operations"]:
                assert header in data["operations"][name]["columns"]
        for name, op in data["operations"].items():
            assert set(op) == op_keys, name
    size = _page_json(reference["outputs"])
    area = size["columns"]["Size_Area"]
    assert (area["schema"], area["stage"], area["kind"], area["tier"]) == (
        "SIZE", "Object measurements", "primary", 1,
    )
    assert area["family"] == "Size"
    assert area["categories"] == ["StartingMetrics"]
    assert size["operations"]["MeasureSize"]["group"] == "measure"
    image = _page_json(reference["metadata"])["columns"]["Metadata_ImageName"]
    assert (image["group"], image["written_by"], image["stage"]) == ("Image", "PhenoTypic", "")


def test_each_page_carries_only_its_own_operations(reference: dict[str, str]) -> None:
    assert "ICC" not in _page_json(reference["outputs"])["operations"]
    assert "MeasureSize" not in _page_json(reference["quality_control"])["operations"]
    assert _page_json(reference["metadata"])["operations"] == {}


def test_rows_show_written_headers(reference: dict[str, str]) -> None:
    qc = reference["quality_control"]
    assert "QC_<name>_Metric" in _name_cells(_coltable(qc))
    assert "``QC_Metric``" not in qc
    outputs = reference["outputs"]
    assert "``LogGrowthModel_<metric>_r``" in outputs
    assert "``LogGrowthModel_r``" not in outputs
    assert "``EdgeCorrection_NewVal-<column>``" in qc


def test_operation_cell_links_to_the_api_page(reference: dict[str, str]) -> None:
    outputs = reference["outputs"]
    assert _page_row(outputs, "Size_Area")[3] == (
        ":py:class:`MeasureSize <phenotypic.measure.MeasureSize>`"
    )
    assert _page_row(reference["quality_control"], "QC_<name>_Flag")[3] == "Every quality check"
    assert _page_row(outputs, "Object_Label")[3] == "Every row"
    icc = _page_row(reference["quality_control"], "QC_ICC_NumSubjects")[3]
    assert icc == ":py:class:`ICC <phenotypic.analysis.ICC>`"


def test_every_pattern_token_is_defined(reference: dict[str, str]) -> None:
    seen = set()
    for docname in _TABLE_PAGES:
        for header, column in _page_json(reference[docname])["columns"].items():
            tokens = set(re.findall(r"<[^<>]+>", header))
            assert set(column["placeholders"]) == tokens, header
            assert all(column["placeholders"].values()), header
            seen |= tokens
    assert seen == {"<name>", "<metric>", "<column>", "<direction>", "<x>"}


def test_texture_scale_placeholder_is_defined_with_its_default(reference: dict[str, str]) -> None:
    columns = _page_json(reference["outputs"])["columns"]
    texture = next(c for h, c in columns.items() if h.startswith("Texture_Contrast-"))
    assert "<code>scale</code>" in texture["placeholders"]["<x>"]
    assert "<code>scale05</code>" in texture["placeholders"]["<x>"]
    assert "<code>avg</code>" in texture["placeholders"]["<direction>"]
    assert "``" not in str(texture["placeholders"])


def test_shared_notes_and_switches_are_on_the_page(reference: dict[str, str]) -> None:
    outputs, qc = reference["outputs"], reference["quality_control"]
    assert "GridImage" in _page_row(outputs, "Grid_RowNum")[1]
    assert "--metadata" in _page_row(qc, "QC_MetadataOnly")[1]
    bbox = _page_row(outputs, "Bbox_CenterRR")[1]
    assert ".. container:: pht-extra" in bbox
    assert "every row itself" in bbox
    assert "Written only when ``include_XYZ=True``." in outputs
    assert "Written only when ``include_xy=True``." in outputs
    assert "Written only when ``include_diagnostics=True``." in outputs
    flag = _page_row(qc, "QC_<name>_Flag")[1]
    assert "``<name>`` is the check's ``name``" in flag
    assert "``<metric>`` is the fitted column" in _page_row(outputs, "ModelMetrics_<metric>_R2")[1]
    # A column with nothing extra has no empty container.
    assert ".. container::" not in _page_row(outputs, "Size_Perimeter")[1]


def test_switch_sentence_is_on_exactly_the_switched_rows(
    ext: Any, reference: dict[str, str], rows: tuple[Any, ...], records: dict[str, Any]
) -> None:
    switched_infos = set()
    for row in (r for r in rows if r.table != "metadata"):
        switched = {
            records[name].switches[row.info]
            for name in row.operations
            if row.info in records[name].switches
        }
        cell = _page_row(reference[ext._TABLE_DOCNAMES[row.table]], row.header)[1]
        assert set(re.findall(r"Written only when ``(\w+)=True``", cell)) == switched, row.header
        if switched:
            switched_infos.add(row.info)
    assert {schema.ColorXYZ, schema.Colorxy, schema.ORIENTATION_ZONE_DIAGNOSTIC} <= switched_infos
    assert "Written only when" not in _page_row(reference["outputs"], "ColorLab_L*Medoid")[1]


def test_body_cells_hold_their_columns(reference: dict[str, str], rows: tuple[Any, ...]) -> None:
    # Unit third and Tier/Stage last (D8), derived here without the extension.
    empty_symbol = {"unitless": "unitless", "not_a_quantity": "—"}
    for docname, table in (("outputs", "outputs"), ("quality_control", "quality-control")):
        for row in (r for r in rows if r.table == table):
            cells = _page_row(reference[docname], row.header)
            unit = row.member.unit
            assert cells[2] == (unit.symbol or empty_symbol[unit.value]), row.header
            last = row.member.use_badge if table == "outputs" else row.stage
            assert cells[5] == last, row.header
    for row in (r for r in rows if r.table == "metadata"):
        cells = _page_row(reference["metadata"], row.header)
        assert cells[2:] == [
            row.group,
            "PhenoTypic" if row.info is schema.IMAGE else "Your metadata table",
            row.member.resolved_rembi_module.value,
        ], row.header


def test_categories_are_named_in_each_row(reference: dict[str, str], rows: tuple[Any, ...]) -> None:
    from phenotypic.schema import CATEGORIES

    seen = 0
    for row in (r for r in rows if r.table == "outputs"):
        cell = _page_row(reference["outputs"], row.header)[1]
        expected = [
            f":ref:`{c.display_name} <{c.anchor}>`" for c in CATEGORIES.in_order(row.member.categories)
        ]
        if expected:
            seen += 1
            assert f"**Categories:** {', '.join(expected)}" in cell, row.header
        else:
            assert "**Categories:**" not in cell, row.header
    assert seen == 8


def test_change_notes_render_on_the_page(reference: dict[str, str]) -> None:
    outputs = reference["outputs"]
    notes = outputs[outputs.index("\nChange notes\n------------\n") :]
    for name in ("SIZE", "INTENSITY", "SHAPE", "TEXTURE"):
        target = f".. _pht-note-{name.lower()}:\n\n.. container:: pht-note\n"
        assert notes.count(target) == 1, name
    assert ".. versionchanged:: 0.20.0" in notes
    assert notes.index("Change notes") < notes.index(".. raw:: html")
    columns = _page_json(outputs)["columns"]
    assert columns["Size_Area"]["note_id"] == "pht-note-size"
    assert columns["Bbox_CenterRR"]["note_id"] is None
    from docutils.nodes import make_id

    for docname in _TABLE_PAGES:
        page = reference[docname]
        for header, column in _page_json(page)["columns"].items():
            noted = bool(getattr(schema, column["schema"]).change_note())
            assert (column["note_id"] is not None) == noted, header
            if noted:
                # The JS finds the note by HTML id, which is make_id of the target.
                assert make_id(column["note_id"]) == column["note_id"]
                assert f".. _{column['note_id']}:\n\n.. container:: pht-note\n" in page


def test_every_schema_on_a_page_is_linked_from_it(reference: dict[str, str]) -> None:
    for docname in _TABLE_PAGES:
        page = reference[docname]
        for schema_name in {c["schema"] for c in _page_json(page)["columns"].values()}:
            assert f":py:class:`{schema_name} <phenotypic.schema.{schema_name}>`" in page


def test_bio_desc_and_image_are_on_the_page(
    ext: Any, reference: dict[str, str], rows: tuple[Any, ...]
) -> None:
    from phenotypic.schema import rst_cell_text

    seen = []
    for row in rows:
        member = row.member
        if not (member.bio_desc or member.image):
            continue
        cell = _page_row(reference[ext._TABLE_DOCNAMES[row.table]], row.header)[1]
        extra = " ".join(cell[cell.index(".. container:: pht-extra") :].split())
        if member.bio_desc:
            assert " ".join(rst_cell_text(member.bio_desc).split()) in extra, row.header
        if member.image:
            assert f".. image:: /_static/measurements/{member.image}" in extra, row.header
        seen.append(row.header)
    assert "Size_Area" in seen
    assert len(seen) >= 3


def test_rembi_is_per_member(reference: dict[str, str]) -> None:
    metadata = reference["metadata"]
    assert _page_row(metadata, "Metadata_Time")[4] == "Biosample"
    assert schema.CULTURE.rembi_module().value != "Biosample"
    assert _page_json(metadata)["columns"]["Metadata_Time"]["rembi"] == "Biosample"
    assert _page_row(metadata, "Metadata_ImageName")[2:4] == ["Image", "PhenoTypic"]


def test_derived_from_reads_size_family(reference: dict[str, str]) -> None:
    derived = []
    for docname in ("outputs", "quality_control"):
        page = reference[docname]
        columns = _page_json(page)["columns"]
        for header, column in columns.items():
            cell = _page_row(page, header)[4]
            if column["derives_from"]:
                assert column["derives_from"] == "SIZE"
                assert cell == "`Size family <outputs.html#family=SIZE>`__"
                derived.append(header)
            else:
                assert cell == ""
    assert len(derived) == 16


def test_unit_display_covers_every_unit(ext: Any) -> None:
    from phenotypic.schema import UNITS

    for unit in UNITS:
        assert ext._unit_display(unit), unit
    # Every empty symbol has its own word; a new one must be added on purpose.
    assert {u.value for u in UNITS if not u.symbol} == set(ext._EMPTY_SYMBOL_UNITS)
    assert ext._unit_display(UNITS.UNITLESS) == "unitless"
    assert ext._unit_display(UNITS.NOT_A_QUANTITY) == "—"
    assert ext._unit_display(UNITS.PX2) == "px²"


def test_family_display_uses_the_metric_family(ext: Any) -> None:
    assert ext._family_display("SIZE") == "Size family"
    assert ext._family_display("LINEAR_LAG_MODEL") == (
        f"{schema.LINEAR_LAG_MODEL.metric_family()} family"
    )


def test_descriptions_escape_rst_markup(reference: dict[str, str]) -> None:
    combined = "\n".join(reference[docname] for docname in _TABLE_PAGES)
    assert ":meth:`" not in combined
    assert ":mod:`" not in reference["metadata"]
    assert r"\|mean\|" in combined
    assert ":math:`" in combined


def test_no_header_only_list_table(reference: dict[str, str]) -> None:
    for docname, text in reference.items():
        for table in re.split(r"\n(?=\.\. list-table::)", text)[1:]:
            body = table.split("\n\n", 1)[1] if "\n\n" in table else ""
            assert body.count("   * - ") >= 2, (docname, table[:80])


# --------------------------------------------------------------------------- #
# Review fixes: operations as page content, guards
# --------------------------------------------------------------------------- #


def _operations_section(text: str) -> str:
    start = text.index("\nOperations\n----------\n")
    return text[start : text.index("\nSchemas\n", start)]


def _operation_block(text: str, name: str) -> str:
    section = _operations_section(text)
    start = section.index(f".. _pht-op-{name.lower()}:\n\n.. container:: pht-op\n")
    end = section.find("\n.. _pht-op-", start + 1)
    return section[start : end if end > 0 else len(section)]


def test_every_operation_on_a_page_has_an_operations_block(
    reference: dict[str, str], records: dict[str, Any]
) -> None:
    for docname in _TABLE_PAGES:
        page = reference[docname]
        names = list(_page_json(page)["operations"])
        if not names:
            assert "\nOperations\n" not in page, docname
            continue
        section = _operations_section(page)
        assert re.findall(r"^\.\. _pht-op-([a-z0-9]+):$", section, re.MULTILINE) == [
            name.lower() for name in names
        ]
        for name in names:
            block = _operation_block(page, name)
            record = records[name]
            assert f"   :py:class:`{name} <{record.api}>`" in block
            assert " ".join(record.summary.split()) in " ".join(block.split())
            for label, text in record.facts:
                assert f"   - **{label}:** {text}" in block, (name, label)
    # Page order: table, Change notes, Operations, Schemas, then the JSON.
    outputs = reference["outputs"]
    order = [outputs.index(f"\n{h}\n") for h in ("Change notes", "Operations", "Schemas")]
    assert order == sorted(order) and order[-1] < outputs.index(".. raw:: html")


def test_operation_blocks_define_the_placeholders_in_their_headers(
    reference: dict[str, str],
) -> None:
    edge = _operation_block(reference["quality_control"], "EdgeCorrector")
    assert "   - ``<column>``: " in edge
    assert "a CLI run does not write it to a file" in edge
    texture = _operation_block(reference["outputs"], "MeasureTexture")
    x = texture.split("   - ``<x>``: ", 1)[1].split("\n   - ", 1)[0]
    assert "``scale05``" in x
    assert "   - ``<direction>``: " in texture
    icc = _operation_block(reference["quality_control"], "ICC")
    assert "   - ``<name>``: " in icc
    model = _operation_block(reference["outputs"], "LogGrowthModel")
    assert "   - ``<metric>``: " in model
    assert "``<x>``" not in _operation_block(reference["outputs"], "MeasureSize")
    for docname in _TABLE_PAGES:
        page = reference[docname]
        for name, op in _page_json(page)["operations"].items():
            tokens = {t for header in op["columns"] for t in re.findall(r"<[^<>]+>", header)}
            defined = set(re.findall(r"^   - ``(<[^<>]+>)``: ", _operation_block(page, name), re.MULTILINE))
            assert defined == tokens, name


def test_operation_ids_survive_docutils(reference: dict[str, str]) -> None:
    from docutils.nodes import make_id

    for docname in _TABLE_PAGES:
        for target in re.findall(r"^\.\. _(pht-op-[^:]+):$", reference[docname], re.MULTILINE):
            assert make_id(target) == target


def test_tier_labels_land_on_the_table_and_section(reference: dict[str, str]) -> None:
    # B1's mechanism, parsed with docutils and the real prose (no Sphinx): the
    # label before the tiers-table include must land on the MyST table, and
    # both labels must reach the document's names, where Sphinx reads them.
    myst = pytest.importorskip("myst_parser.docutils_")
    from docutils.core import publish_doctree

    # The RST parser does not register MyST's settings; an include needs them.
    myst_defaults = {
        option[2]["dest"]: option[2].get("default")
        for option in myst.Parser.settings_spec[2]
        if option[2].get("dest", "").startswith("myst_")
    }

    overview = reference["index"]
    tiers = overview[
        overview.index(".. _measurement-classification:") : overview.index(".. _measurement-categories:")
    ].replace(":parser: myst_parser.sphinx_", ":parser: myst_parser.docutils_")
    doc = publish_doctree(
        tiers,
        source_path=str(_REF_ROOT / "index.rst"),
        settings_overrides={"report_level": 5, "halt_level": 5, **myst_defaults},
    )
    assert doc.nametypes.get("measurement-tiers") is True
    assert doc.nametypes.get("measurement-classification") is True
    assert type(doc.ids["measurement-tiers"]).__name__ == "table"
    assert type(doc.ids["measurement-classification"]).__name__ == "section"
    first_row = next(doc.ids["measurement-tiers"].findall(lambda n: n.tagname == "row"))
    assert first_row.astext().split()[:2] == ["Tier", "Name"]


def test_tiers_prose_describes_the_tables_it_sits_beside() -> None:
    intro = _prose_block(_PROSE_PATH.read_text(encoding="utf-8"), "tiers-intro")
    assert "Every column carries" not in intro
    assert "Tier column" in intro
    assert "Quality" in intro and "Derived" in intro


def test_a_categorised_column_outside_outputs_fails_the_build(monkeypatch: MonkeyPatch) -> None:
    import dataclasses

    extension = _load_extension(monkeypatch)
    pages = extension._operation_pages()
    real_rows = extension._column_rows

    def rows_with_a_categorised_qc_column(given: Any) -> tuple[Any, ...]:
        out = list(real_rows(given))
        index = next(i for i, row in enumerate(out) if row.header == "Size_Area")
        out[index] = dataclasses.replace(out[index], table="quality-control", stage="Quality checks")
        return tuple(out)

    monkeypatch.setattr(extension, "_column_rows", rows_with_a_categorised_qc_column)
    with pytest.raises(RuntimeError, match="Size_Area"):
        extension._check_coverage(extension._documented_infos(pages), pages)


def test_schema_notes_must_name_public_schemas(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    extension = _load_extension(monkeypatch)
    monkeypatch.setitem(extension._SCHEMA_NOTES, "RENAMED_AWAY", "A note.")
    with pytest.raises(RuntimeError, match="_SCHEMA_NOTES names RENAMED_AWAY"):
        extension._build_pages(str(tmp_path))


def test_object_defaults_show_their_class_only(records: dict[str, Any]) -> None:
    center = {r["name"]: r for r in records["MeasureSymZones"].params}["center_detector"]
    assert re.fullmatch(r"[A-Za-z_]\w*\(…\)", center["default"]), center["default"]
    size = {r["name"]: r for r in records["MeasureSize"].params}
    assert size["angular_bins"]["default"] == "360"
    assert all(len(r["default"]) < 200 for rec in records.values() for r in rec.params)
