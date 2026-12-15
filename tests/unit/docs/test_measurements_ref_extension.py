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
_TIER_SYSTEM_PATH = (
    _REPO_ROOT / "docs" / "source" / "measurements_ref" / "tier_system.md"
)
_GROUP_ORDER = ("measure", "qc", "models", "correction")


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


def _class_heading(class_name: str) -> str:
    return (
        f":doc:`{class_name} "
        f"</api_reference/api/phenotypic.schema.{class_name}>`"
    )


def _anchor(info_cls: type) -> str:
    return f".. _measurement-info-{info_cls.__name__.lower().replace('_', '-')}:"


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


def test_one_page_per_table_producer_plus_the_section_pages(
    reference: dict[str, str],
) -> None:
    operation_pages = {
        name for name in reference if name.split("/")[0] in _GROUP_ORDER
    }
    assert {name.split("/")[1] for name in operation_pages} == {
        producer.output_key for producer in measurement_producers()
    }
    assert set(reference) - operation_pages == {
        "index",
        "categories/index",
        "shared/index",
        "metadata/index",
        "outputs",
        "quality_control",
        "metadata",
    }


def test_outlier_removers_have_no_page(reference: dict[str, str]) -> None:
    # They drop rows and add no columns, so there is nothing to document.
    names = {name.split("/")[-1] for name in reference}
    assert "MADOutlierRemover" not in names
    assert "TukeyOutlierRemover" not in names


def test_sidebar_is_overview_block_then_one_captioned_group_per_stage(
    reference: dict[str, str],
) -> None:
    overview = reference["index"]
    assert (
        ".. toctree::\n   :hidden:\n\n"
        "   Overview <self>\n"
        "   Tier System <tier_system>\n"
        "   Categories <categories/index>\n"
        "   Shared columns <shared/index>\n"
        "   Metadata <metadata/index>\n"
    ) in overview
    captions = re.findall(r":caption: (.+)", overview)
    assert captions == [
        "Object measurements",
        "Quality control",
        "Growth models",
        "Plate correction",
    ]
    for slug, caption in zip(_GROUP_ORDER, captions, strict=True):
        block = overview.split(f":caption: {caption}\n\n", 1)[1].split("\n\n", 1)[0]
        entries = [line.strip() for line in block.splitlines()]
        assert entries, caption
        assert all(entry.startswith(f"{slug}/") for entry in entries)


def test_only_the_overview_carries_toctrees(reference: dict[str, str]) -> None:
    for name, text in reference.items():
        if name != "index":
            assert ".. toctree::" not in text, name


def test_setup_generates_pages_before_sphinx_source_discovery(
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
    for page in ("index", "shared/index", "metadata/index", "categories/index"):
        assert (docs_root / f"{page}.rst").is_file()


def test_rebuild_keeps_the_hand_written_tier_page_and_drops_stale_pages(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    docs_root = tmp_path / "measurements_ref"
    (docs_root / "measurements").mkdir(parents=True)
    (docs_root / "measurements" / "index.rst").write_text("stale")
    (docs_root / "tier_system.md").write_text("hand-written")

    _build_reference_tree(tmp_path, monkeypatch)

    assert (docs_root / "tier_system.md").read_text() == "hand-written"
    assert not (docs_root / "measurements").exists()


def test_tier_page_is_tracked_and_carries_the_badge_anchors() -> None:
    text = _TIER_SYSTEM_PATH.read_text(encoding="utf-8")
    assert text.startswith("(measurement-classification)=\n\n# Tier System")
    assert "(measurement-tiers)=" in text
    gitignore = (_REPO_ROOT / ".gitignore").read_text()
    assert "!docs/source/measurements_ref/tier_system.md" in gitignore


# --------------------------------------------------------------------------- #
# Every schema documented once, and only what appears in output tables
# --------------------------------------------------------------------------- #


def test_every_documented_schema_has_exactly_one_anchor(
    reference: dict[str, str], monkeypatch: MonkeyPatch
) -> None:
    extension = _load_extension(monkeypatch)
    combined = "\n".join(reference.values())
    for info_cls in _canonical_public_classes():
        count = combined.count(_anchor(info_cls) + "\n")
        if info_cls.__name__ in extension._NOT_IN_OUTPUT_TABLES:
            assert count == 0, info_cls.__name__
            assert _class_heading(info_cls.__name__) not in combined
        else:
            assert count == 1, info_cls.__name__


def test_schema_anchors_sit_on_the_owning_page(reference: dict[str, str]) -> None:
    assert _anchor(schema.SIZE) in reference["measure/MeasureSize"]
    assert _anchor(schema.BBOX) in reference["measure/MeasureBounds"]
    assert _anchor(schema.QUALITY_ICC) in reference["qc/ICC"]
    for shared in (schema.OBJECT, schema.GRID, schema.QUALITY_CHECK, schema.MODEL_METRICS):
        assert _anchor(shared) in reference["shared/index"], shared.__name__
    for info_cls in _canonical_public_classes():
        if issubclass(info_cls, MetadataInfo):
            assert _anchor(info_cls) in reference["metadata/index"]


def test_shared_schemas_repeat_on_each_producer_page_without_an_anchor(
    reference: dict[str, str],
) -> None:
    for producer in measurement_producers():
        for info_cls in producer.shared_infos:
            text = next(
                body for name, body in reference.items() if name.endswith(f"/{producer.output_key}")
            )
            assert _class_heading(info_cls.__name__) in text
            assert _anchor(info_cls) not in text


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
    assert combined.count(_class_heading("ORIENTATION_ZONE_DIAGNOSTIC")) == 1
    assert _class_heading("ORIENTATION_ZONES") not in combined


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
        VALUE = Entry("Value", "A future metadata value.")

    monkeypatch.setattr(schema, "FUTURE_METADATA", FUTURE_METADATA, raising=False)
    monkeypatch.setattr(schema, "__all__", [*schema.__all__, "FUTURE_METADATA"])

    pages = _all_pages(_build_reference_tree(tmp_path, monkeypatch))
    assert _class_heading("FUTURE_METADATA") in pages["metadata/index"]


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


def test_operation_pages_show_each_producers_emitted_header(
    reference: dict[str, str], monkeypatch: MonkeyPatch
) -> None:
    extension = _load_extension(monkeypatch)
    for producer in measurement_producers():
        text = next(
            body for name, body in reference.items() if name.endswith(f"/{producer.output_key}")
        )
        cells = set(_name_cells(text))
        for info_cls in (*producer.primary_infos, *producer.shared_infos):
            for member in extension._emitted_members(info_cls):
                assert producer.output_header(member) in cells, (producer.output_key, member)


def test_analyzer_pages_never_show_enum_values_that_are_not_written(
    reference: dict[str, str],
) -> None:
    icc = reference["qc/ICC"]
    assert "``QC_ICC_Metric``" in icc
    assert "``QC_Metric``" not in icc
    model = reference["models/LogGrowthModel"]
    assert "``LogGrowthModel_<metric>_r``" in model
    assert "``LogGrowthModel_r``" not in model
    edge = reference["correction/EdgeCorrector"]
    assert "``EdgeCorrection_NewVal-<column>``" in edge


def test_every_placeholder_on_a_page_is_defined_there(reference: dict[str, str]) -> None:
    for name, text in reference.items():
        if name.split("/")[0] not in _GROUP_ORDER:
            continue
        used = {token for cell in _name_cells(text) for token in re.findall(r"<[a-z]+>", cell)}
        defined = set(re.findall(r"^``(<[a-z]+>)``$", text, flags=re.MULTILINE))
        assert used == defined, name


def test_parameter_switched_schemas_say_which_parameter(reference: dict[str, str]) -> None:
    color = reference["measure/MeasureColor"]
    assert "Written only when ``include_XYZ=True``." in color
    assert "Written only when ``include_xy=True``." in color
    assert color.index(_class_heading("ColorLab")) < color.index(_class_heading("ColorXYZ"))
    zones = reference["measure/MeasureOrientationZones"]
    assert "Written only when ``include_diagnostics=True``." in zones


def test_shared_page_defines_its_placeholders(reference: dict[str, str]) -> None:
    shared = reference["shared/index"]
    assert "``QC_<name>_Metric``" in shared
    assert "``<name>`` is the check's ``name``: ``ICC`` writes ``QC_ICC_Metric``" in shared
    assert "``ModelMetrics_<metric>_R2``" in shared
    assert "``<metric>`` is the fitted column" in shared


# --------------------------------------------------------------------------- #
# Tables, change notes, escaping
# --------------------------------------------------------------------------- #


def test_class_section_renders_the_change_note_above_the_table(monkeypatch: MonkeyPatch):
    """Mutation: drop the change_note() line from _class_section -> fails."""
    extension = _load_extension(monkeypatch)
    section = extension._class_section(schema.SIZE)
    marker = ".. versionchanged:: 0.20.0"
    assert marker in section
    assert section.index(marker) < section.index(".. list-table::")
    # TEXTURE carries the single-channel note too; BBOX carries none.
    assert marker not in extension._class_section(schema.BBOX)


def test_generated_tables_escape_rst_markup(reference: dict[str, str]) -> None:
    combined = "\n".join(reference.values())
    # Roles, not the list-table ``:class:`` option the tables carry.
    assert ":mod:`" not in reference["metadata/index"]
    assert ":class:`" not in reference["metadata/index"]
    assert ":meth:`" not in combined
    assert "   :class: phenotypic-measurement-table" in combined
    assert r"\|mean\|" in combined


def test_schema_is_included_in_api_reference_autosummary() -> None:
    api_index = _API_INDEX_PATH.read_text()

    assert "   phenotypic.schema\n" in api_index


# --------------------------------------------------------------------------- #
# Categories
# --------------------------------------------------------------------------- #


def _category_sections(rst: str) -> dict[str, str]:
    """Split the Categories page into one text block per category anchor.

    The parameter is not called ``page``: the CI shard guard
    (``tests/unit/ci/test_pytest_shard_manifest.py``) reads a function
    parameter of that name as Playwright's fixture and would demand a browser
    shard for this module.
    """
    from phenotypic.schema import CATEGORIES

    starts = sorted((rst.index(f".. _{c.anchor}:"), c.anchor) for c in CATEGORIES)
    ends = [start for start, _anchor in starts[1:]] + [len(rst)]
    return {
        anchor: rst[start:end]
        for (start, anchor), end in zip(starts, ends, strict=True)
    }


def test_categories_page_has_one_section_per_category_with_verbatim_desc(
    reference: dict[str, str],
) -> None:
    from phenotypic.schema import CATEGORIES

    text = reference["categories/index"]
    assert text.count(".. _measurement-categories:") == 1
    for category in CATEGORIES:
        assert text.count(f".. _{category.anchor}:") == 1
        assert category.display_name in text
        assert category.desc in text
        assert f"measurements_by_category/{category.label}.csv" in text
    assert "``Size_Area``" in text
    assert ":ref:`Size <measurement-info-size>`" in text


def test_categories_page_lists_every_documented_member_once_with_its_type_badge(
    reference: dict[str, str],
) -> None:
    from phenotypic.schema import CATEGORIES

    sections = _category_sections(reference["categories/index"])
    for category in CATEGORIES:
        section = sections[category.anchor]
        members = category.members()
        assert members, f"{category.label} has no members"
        assert section.count("   * - ``") == len(members)
        for member in members:
            row = f"   * - ``{member.value}``\n"
            assert section.count(row) == 1
            row_block = section[section.index(row) :].split("   * - ", 2)[1]
            assert member.use_badge in row_block


def test_every_category_row_links_to_a_real_schema_anchor(
    reference: dict[str, str],
) -> None:
    combined = "\n".join(reference.values())
    for target in re.findall(r"<(measurement-info-[a-z0-9-]+)>", reference["categories/index"]):
        assert f".. _{target}:" in combined


def test_every_badge_anchor_resolves_on_the_categories_page(
    reference: dict[str, str],
) -> None:
    anchors = {
        match
        for info_cls in _canonical_public_classes()
        for match in re.findall(r"<(measurement-category-[a-z0-9]+)>", info_cls.rst_table())
    }
    assert anchors, "no category badge rendered anywhere"
    for anchor in anchors:
        assert f".. _{anchor}:" in reference["categories/index"]


def test_category_without_members_renders_a_sentence_not_an_empty_table(
    monkeypatch: MonkeyPatch,
) -> None:
    # A header-only list-table is a docutils ERROR that drops the section's
    # table while the build still exits 0; an empty category must not emit one.
    extension = _load_extension(monkeypatch)

    class _EmptyCategory:
        anchor = "measurement-category-empty"
        display_name = "Empty"
        desc = "A category nothing is tagged with yet."
        label = "Empty"

        def members(self) -> tuple[()]:
            return ()

    section = extension._category_section(_EmptyCategory())
    assert ".. _measurement-category-empty:" in section
    assert "A category nothing is tagged with yet." in section
    assert "No columns carry this category yet." in section
    assert ".. list-table::" not in section


# --------------------------------------------------------------------------- #
# Navbar and sidebar resizing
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


# --------------------------------------------------------------------------- #
# Shared page, categories and cleanup follow the data, not a fixed list
# --------------------------------------------------------------------------- #


def test_a_schema_several_operations_declare_is_anchored_once_on_the_shared_page(
    monkeypatch: MonkeyPatch,
) -> None:
    import dataclasses

    extension = _load_extension(monkeypatch)
    pages = extension._operation_pages()
    size = next(page for page in pages if page.name == "MeasureSize")
    twin = dataclasses.replace(
        size, producer=dataclasses.replace(size.producer, output_key="MeasureSizeTwin")
    )
    pages = (*pages, twin)

    assert extension._canonical_docnames(pages)[schema.SIZE] == "shared/index"
    shared = extension._build_shared_page(pages)
    assert shared.count(_anchor(schema.SIZE) + "\n") == 1
    assert "Written by several operations" in shared
    assert ":doc:`../measure/MeasureSize`, :doc:`../measure/MeasureSizeTwin`" in shared
    extension._check_coverage(extension._canonical_docnames(pages))
    assert _anchor(schema.SIZE) not in extension._operation_page(
        size, extension._canonical_docnames(pages)
    )


def test_every_shared_page_section_comes_from_the_layout(monkeypatch: MonkeyPatch) -> None:
    extension = _load_extension(monkeypatch)
    pages = extension._operation_pages()
    shared = extension._build_shared_page(pages)
    for section in extension._shared_layout(pages):
        assert f"{section.heading}\n{'-' * len(section.heading)}" in shared
        for entry in section.entries:
            assert shared.count(_anchor(entry.info) + "\n") == 1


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


def test_category_rows_show_the_written_header_not_the_enum_value(
    monkeypatch: MonkeyPatch,
) -> None:
    extension = _load_extension(monkeypatch)
    headers = extension._written_headers(extension._operation_pages())

    class _QcCategory:
        anchor = "measurement-category-qc"
        display_name = "Qc"
        desc = "A category holding the shared QC metric."
        label = "Qc"

        def members(self) -> tuple[Any, ...]:
            return (schema.QUALITY_CHECK.METRIC, schema.LOG_GROWTH_MODEL.GROWTH_RATE)

    rate = schema.LOG_GROWTH_MODEL.GROWTH_RATE

    section = extension._category_section(_QcCategory(), headers=headers)
    assert "``QC_<name>_Metric``" in section
    assert f"``LogGrowthModel_<metric>_{rate.label}``" in section
    assert "``QC_Metric``" not in section
    assert f"``{rate.value}``" not in section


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
        for member in ext._documented_members(ext._canonical_docnames(pages))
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
        extension._check_coverage(extension._canonical_docnames(pages), pages)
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
    facts = dict(records["EdgeCorrector"].facts)
    assert "a CLI run does not write it to a file" in facts["Written to"]
    assert "<code>analyze()</code>" in facts["Written to"]
    assert "``" not in str(records["MeasureSize"].facts)


def test_facts_name_the_tsv_files_the_cli_writes(records: dict[str, Any]) -> None:
    size = dict(records["MeasureSize"].facts)["Written to"]
    assert "measurements_by_feature/MeasureSize.tsv" in size
    model = dict(records["LogGrowthModel"].facts)["Written to"]
    assert "LogGrowthModel.tsv" in model
    assert ".csv" not in size + model


def test_summaries_are_json_prose(records: dict[str, Any]) -> None:
    for record in records.values():
        assert "``" not in record.summary, record.name
    assert "<code>" in records["ICC"].summary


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
    """The page's column list-table, from its directive to the next section."""
    start = text.index(".. list-table::\n   :header-rows: 1\n   :class: pht-coltable")
    end = text.find("\nChange notes\n", start)
    return text[start : end if end > 0 else len(text)]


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


def test_table_pages_carry_their_labels_and_titles(reference: dict[str, str]) -> None:
    for docname, (label, title) in {
        "outputs": ("measurements-outputs", "Measurement outputs"),
        "quality_control": ("measurements-quality-control", "Quality control"),
        "metadata": ("measurements-metadata", "Metadata"),
    }.items():
        assert reference[docname].startswith(f".. _{label}:\n\n{title}\n{'=' * len(title)}\n")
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
    for docname in _TABLE_PAGES:
        page = reference[docname]
        for column in _page_json(page)["columns"].values():
            if column["note_id"]:
                assert f".. _{column['note_id']}:\n" in page


def test_every_schema_on_a_page_is_linked_from_it(reference: dict[str, str]) -> None:
    for docname in _TABLE_PAGES:
        page = reference[docname]
        for schema_name in {c["schema"] for c in _page_json(page)["columns"].values()}:
            assert f":py:class:`{schema_name} <phenotypic.schema.{schema_name}>`" in page


def test_bio_desc_and_image_are_on_the_page(reference: dict[str, str]) -> None:
    area = _page_row(reference["outputs"], "Size_Area")[1]
    extra = area[area.index(".. container:: pht-extra") :]
    first = " ".join(schema.SIZE.AREA.bio_desc.split())[:60]
    assert first in " ".join(extra.split())
    assert f".. image:: /_static/measurements/{schema.SIZE.AREA.image}" in extra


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
