"""Generate the Measurements reference from the schema and its table producers.

At ``config-inited`` time, before Sphinx discovers source files, this extension
writes the Measurements section of the docs::

    measurements_ref/
      index.rst            Overview: counts, tiers, categories, units
      outputs.rst          Measurement outputs: one row per column
      quality_control.rst  Quality control: one row per column
      metadata.rst         Metadata: ``IMAGE`` and the experimental tags
      _overview_prose.md   hand-written prose the Overview includes (tracked)

The sidebar lists exactly those four pages. Each table page is a real
``list-table`` (so search and the no-JS page keep every row), followed by its
schemas' change notes and a JSON block the enhancer
``_static/measurements-table.js`` reads for the detail drawer. The operations
come from :func:`phenotypic.util.measurement_producers`, the registry that also
drives ``deliverables/measurements_by_feature/``, so a new public measurer or
analyzer gets its rows without any change here; :data:`_PLACEMENT` decides
which table they join.

The reference documents only columns that appear in output tables, under the
header actually written. Each column name comes from the producer's
``output_header``, the method its ``measure``/``analyze`` uses (``QC_ICC_Metric``,
not the ``QUALITY_CHECK`` value ``QC_Metric``). Schemas and members that no
operation or CLI stage writes are listed in :data:`_NOT_IN_OUTPUT_TABLES` and
:data:`_OMITTED_MEMBERS`, with the reason.

Pages are regenerated on every build, so they never drift from the code. Do not
edit generated pages by hand; edit the schema enums, the producers, or this
extension. The one hand-written file, ``_overview_prose.md``, is kept across
builds (see :data:`_HAND_WRITTEN_PAGES`) and re-included in ``.gitignore``. It
holds body prose only: every heading and label of the Overview is generated,
because a label inside a ``:parser:`` include never becomes a Sphinx label.
"""


import html
import inspect
import os
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

#: Files under ``measurements_ref/`` that are written by hand and tracked in git.
#: The generator deletes everything else in the directory before each build.
_HAND_WRITTEN_PAGES = frozenset({"_overview_prose.md"})

#: Schemas whose columns no operation or CLI stage writes, with the reason. They
#: stay public for code that reads them, but the reference omits them. Source:
#: docs/superpowers/reports/2026-09-30-measurements-reference-layout/output-column-audit.md
_NOT_IN_OUTPUT_TABLES: dict[str, str] = {
    "RADIAL_EXPANSION": "No operation or CLI stage writes these columns.",
    "ErrorCategory": (
        "Its labels are values of the ``Curation_Category`` column and names of the "
        "files under ``deliverables/errors/``, not column headers."
    ),
    "ColorComposition": (
        "``MeasureColorComposition`` is not exported from ``phenotypic.measure``, "
        "so no pipeline can run it."
    ),
}

#: Members of a documented schema that are never written to a table, by member name.
_OMITTED_MEMBERS: dict[str, frozenset[str]] = {
    # GridFinder writes the row/column numbers and indices, never the intervals.
    "GRID": frozenset(
        {"ROW_INTERVAL_START", "ROW_INTERVAL_END", "COL_INTERVAL_START", "COL_INTERVAL_END"}
    ),
    # The UUID is private metadata; the parent and format fields are never set.
    "IMAGE": frozenset({"UUID", "PARENT_IMAGE_NAME", "PARENT_UUID", "IMFORMAT"}),
}

#: Schemas that no producer declares but that appear on output rows, as
#: ``(schema, section key, note)``. The key names a :data:`_SHARED_SECTIONS`
#: entry, which :data:`_PLACEMENT` puts in a table. Notes are RST
#: ``str.format`` templates over :func:`_path_names`, shown with each row.
_SHARED_ONLY: tuple[tuple[str, str, str], ...] = (
    ("OBJECT", "rows", ""),
    ("GRID", "rows", "Written on rows from a ``GridImage`` only."),
    (
        "METADATA_MATCH",
        "metadata",
        "Written only when a run is given ``--metadata``. True on a row that "
        "comes from the metadata file alone, with no detected colony.",
    ),
    (
        "CURATION",
        "curation",
        "Written once you curate colonies in the results viewer, to "
        "``{d}/{qc}/{curation_labels}`` and to one ``{d}/{errors}/<category>.parquet`` "
        "per category.",
    ),
)

#: Kinds of shared column, in order, as ``(key, heading)``. ``stages`` expands
#: to one section per stage whose producers share a schema (every quality check
#: writes ``QUALITY_CHECK``); ``several`` holds schemas two or more operations
#: declare as their own.
_SHARED_SECTIONS: tuple[tuple[str, str], ...] = (
    ("rows", "On every measurement row"),
    ("metadata", "With a metadata file"),
    ("stages", ""),
    ("several", "Written by several operations"),
    ("curation", "After curation"),
)

#: The stages operations belong to, as ``(slug, caption, noun, base)``. ``base``
#: is resolved lazily so the extension imports nothing heavy at module load.
_GROUP_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("measure", "Object measurements", "measurement operation", "phenotypic.abc_:MeasureFeatures"),
    ("qc", "Quality control", "quality check", "phenotypic.analysis.abc_:QualityCheck"),
    ("models", "Growth models", "growth model", "phenotypic.analysis.abc_:ModelFitter"),
    (
        "correction",
        "Plate correction",
        "plate correction",
        "phenotypic.analysis.abc_:EdgeCorrection",
    ),
)


@dataclass(frozen=True)
class _Group:
    """One stage of operations: object measurements, quality checks, …"""

    slug: str
    caption: str
    noun: str
    base: type


@dataclass(frozen=True)
class _OperationPage:
    """One operation that writes a table, and its group.

    The name is historical: operations no longer get a page, but a row in a
    table and a record in its detail drawer.
    """

    producer: Any  # phenotypic.util.MeasurementProducer
    group: _Group

    @property
    def name(self) -> str:
        return self.producer.output_key


# --------------------------------------------------------------------------- #
# RST helpers
# --------------------------------------------------------------------------- #


def _heading(title: str, underline: str) -> list[str]:
    """Return an RST heading block."""
    return [title, underline * len(title), ""]


def _emitted_members(info_cls: type[Any]) -> list[Any]:
    """The members of *info_cls* that appear in output tables, in declaration order."""
    omitted = _OMITTED_MEMBERS.get(info_cls.__name__, frozenset())
    return [member for member in info_cls if member.name not in omitted]


def _write(path: Path, contents: str) -> None:
    """Write a generated page, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #


def _public_measurement_info_classes() -> tuple[type[Any], ...]:
    """Return canonical public ``MeasurementInfo`` classes in export order."""
    import phenotypic.schema as schema

    info_base = schema.MeasurementInfo
    infos: list[type[Any]] = []
    seen: set[type[Any]] = set()
    for name in schema.__all__:
        if name == "MeasurementInfo":
            continue
        value = getattr(schema, name, None)
        if (
            isinstance(value, type)
            and issubclass(value, info_base)
            and bool(getattr(value, "__members__", None))
            and value not in seen
        ):
            infos.append(value)
            seen.add(value)
    return tuple(infos)


def _resolve(dotted: str) -> type:
    """Import ``module:attr``."""
    import importlib

    module_name, attr = dotted.split(":")
    return getattr(importlib.import_module(module_name), attr)


def _groups() -> tuple[_Group, ...]:
    return tuple(
        _Group(slug, caption, noun, _resolve(base)) for slug, caption, noun, base in _GROUP_SPECS
    )


def _group_for(producer_cls: type, groups: tuple[_Group, ...]) -> _Group:
    """The first group whose base *producer_cls* subclasses."""
    # Analyzer bases are checked before MeasureFeatures only by declaration
    # order; the two hierarchies are disjoint, so the order never decides.
    for group in groups:
        if issubclass(producer_cls, group.base):
            return group
    raise ValueError(
        f"{producer_cls.__name__} writes a table but belongs to no reference group; "
        "add its base class to _GROUP_SPECS in docs/source/_extensions/measurements_ref.py."
    )


def _operation_pages() -> tuple[_OperationPage, ...]:
    """Every table-producing operation, grouped, in group then registry order."""
    from phenotypic.util import measurement_producers

    groups = _groups()
    pages = [_OperationPage(p, _group_for(p.producer, groups)) for p in measurement_producers()]
    order = {group.slug: index for index, group in enumerate(groups)}
    return tuple(sorted(pages, key=lambda page: order[page.group.slug]))


@dataclass(frozen=True)
class _SharedEntry:
    """One shared schema, how to name its columns, and the note on its rows."""

    info: type
    header_for: Callable[[Any], str] | None
    note: str | None


@dataclass(frozen=True)
class _SharedSection:
    """One kind of shared column.

    ``key`` is its :data:`_SHARED_SECTIONS` key, and ``group_slug`` the
    :data:`_GROUP_SPECS` slug of a ``stages`` section (``None`` otherwise);
    :data:`_PLACEMENT` is keyed on the pair, never on the heading.
    """

    heading: str
    entries: tuple[_SharedEntry, ...]
    key: str
    group_slug: str | None = None


def _path_names() -> dict[str, str]:
    """Output path names the shared notes' templates refer to."""
    from phenotypic.sdk_ import (
        CURATION_LABELS_PARQUET,
        DIR_DELIVERABLES,
        DIR_ERRORS,
        DIR_QC,
    )

    return {
        "d": DIR_DELIVERABLES,
        "qc": DIR_QC,
        "errors": DIR_ERRORS,
        "curation_labels": CURATION_LABELS_PARQUET,
    }


def _owners(pages: tuple[_OperationPage, ...]) -> dict[type, list[_OperationPage]]:
    """Operation pages that declare each schema as their own."""
    owners: dict[type, list[_OperationPage]] = {}
    for page in pages:
        for info in page.producer.primary_infos:
            owners.setdefault(info, []).append(page)
    return owners


def _shared_layout(pages: tuple[_OperationPage, ...]) -> tuple[_SharedSection, ...]:
    """Every kind of shared column, derived from the producers.

    The single description of the columns no one operation owns:
    :func:`_documented_infos` counts each schema listed here as documented,
    :func:`_column_rows` places its rows, and :func:`_written_headers` names
    its columns, so the three cannot disagree.
    """
    import phenotypic.schema as schema

    paths = _path_names()
    by_key: dict[str, list[_SharedEntry]] = {}
    for name, key, note in _SHARED_ONLY:
        by_key.setdefault(key, []).append(
            _SharedEntry(getattr(schema, name), None, note.format(**paths) or None)
        )

    sections: list[_SharedSection] = []
    for key, heading in _SHARED_SECTIONS:
        if key == "stages":
            sections.extend(_stage_sections(pages))
            continue
        if key == "several":
            # The Operation cell names the producers, so no note is needed.
            entries = tuple(
                _SharedEntry(info, owners[0].producer.output_header, None)
                for info, owners in _owners(pages).items()
                if len(owners) > 1
            )
        else:
            entries = tuple(by_key.get(key, ()))
        if entries:
            sections.append(_SharedSection(heading, entries, key))
    return tuple(sections)


def _stage_sections(pages: tuple[_OperationPage, ...]) -> list[_SharedSection]:
    """One section per stage whose producers write a shared schema."""
    sections = []
    for group in _groups():
        infos = list(
            dict.fromkeys(
                info
                for page in pages
                if page.group == group
                for info in page.producer.shared_infos
            )
        )
        if not infos:
            continue
        # The row note defines the group's placeholders for the no-JS page.
        note = " ".join(
            f"``{placeholder}`` is {definition}"
            for placeholder, definition in group.base.output_header_placeholders().items()
        )
        entries = tuple(
            _SharedEntry(info, group.base.output_header, note or None) for info in infos
        )
        sections.append(
            _SharedSection(f"On every {group.noun} table", entries, "stages", group.slug)
        )
    return sections


def _metadata_infos() -> list[type]:
    """The public metadata schemas, in export order."""
    import phenotypic.schema as schema

    return [
        info
        for info in _public_measurement_info_classes()
        if issubclass(info, schema.MetadataInfo)
    ]


def _documented_infos(pages: tuple[_OperationPage, ...]) -> tuple[type, ...]:
    """Every schema the reference documents, each once.

    The schemas operations declare as their own, then those in
    :func:`_shared_layout`, then the metadata schemas: exactly the schemas
    :func:`_column_rows` writes rows for. :func:`_check_coverage` compares it
    with the public schemas.
    """
    infos = list(_owners(pages))
    infos.extend(entry.info for section in _shared_layout(pages) for entry in section.entries)
    infos.extend(_metadata_infos())
    return tuple(dict.fromkeys(infos))


def _written_headers(pages: tuple[_OperationPage, ...]) -> dict[Any, str]:
    """The header each documented member is written under, as its row shows it."""
    headers: dict[Any, str] = {}
    for page in pages:
        for info in page.producer.primary_infos:
            for member in info:
                headers.setdefault(member, page.producer.output_header(member))
    for section in _shared_layout(pages):
        for entry in section.entries:
            for member in entry.info:
                if entry.header_for is not None:
                    headers[member] = entry.header_for(member)
    return headers


def _optional_switches(producer_cls: type) -> dict[type, str]:
    """Schemas a boolean parameter switches on, mapped to that parameter.

    Found by construction rather than declared: build the operation with its
    defaults, then with each ``False``-default boolean set to ``True``, and
    compare the schemas it reports. Only ``MeasureFeatures`` operations report
    per-instance schemas.
    """
    getter = getattr(producer_cls, "get_measurement_infoclasses", None)
    if getter is None:
        return {}
    try:
        default = set(producer_cls().get_measurement_infoclasses())
    except Exception:  # noqa: BLE001 - an op that needs arguments has no switches to find
        return {}
    switches: dict[type, str] = {}
    for field_name, field in producer_cls.model_fields.items():
        if field.annotation is not bool or field.default is not False:
            continue
        try:
            enabled = set(producer_cls(**{field_name: True}).get_measurement_infoclasses())
        except Exception:  # noqa: BLE001
            continue
        for info in enabled - default:
            switches[info] = field_name
    return switches


def _public_path(producer_cls: type) -> str:
    """The public dotted path of an operation class."""
    import phenotypic.analysis
    import phenotypic.measure

    for module in (phenotypic.measure, phenotypic.analysis):
        if getattr(module, producer_cls.__name__, None) is producer_cls:
            return f"{module.__name__}.{producer_cls.__name__}"
    return f"{producer_cls.__module__}.{producer_cls.__qualname__}"


def _summary(producer_cls: type) -> str:
    """The first paragraph of the operation's docstring."""
    doc = inspect.getdoc(producer_cls) or ""
    paragraph = doc.strip().split("\n\n", 1)[0]
    return " ".join(line.strip() for line in paragraph.splitlines())


# --------------------------------------------------------------------------- #
# Column rows and table placement
# --------------------------------------------------------------------------- #

#: The three column tables, in sidebar order.
_TABLES = ("outputs", "quality-control", "metadata")

_TABLE_TITLES = {
    "outputs": "Measurement outputs",
    "quality-control": "Quality control",
    "metadata": "Metadata",
}

#: Each table's page, relative to ``measurements_ref/``.
_TABLE_DOCNAMES = {
    "outputs": "outputs",
    "quality-control": "quality_control",
    "metadata": "metadata",
}

#: Stages within each table, in display order. Metadata rows have a group instead.
_STAGES: dict[str, tuple[str, ...]] = {
    "outputs": ("Object measurements", "Growth models", "Identity"),
    "quality-control": ("Quality checks", "Plate correction", "Curation"),
    "metadata": (),
}

#: Where each source of columns goes, as ``(table, stage)`` (spec §6). Keys are
#: ``("group", <_GROUP_SPECS slug>)`` for an operation's own schemas, and
#: ``(<_SHARED_SECTIONS key>, <group slug or None>)`` for a shared section. A
#: ``several`` schema takes its producers' placement, so it has no key here.
#: :func:`_check_coverage` fails the build when a group or section is missing.
_PLACEMENT: dict[tuple[str, str | None], tuple[str, str]] = {
    ("group", "measure"): ("outputs", "Object measurements"),
    ("group", "models"): ("outputs", "Growth models"),
    ("stages", "models"): ("outputs", "Growth models"),
    ("rows", None): ("outputs", "Identity"),
    ("group", "qc"): ("quality-control", "Quality checks"),
    ("stages", "qc"): ("quality-control", "Quality checks"),
    ("group", "correction"): ("quality-control", "Plate correction"),
    ("metadata", None): ("quality-control", "Curation"),
    ("curation", None): ("quality-control", "Curation"),
}

#: The Operation-cell wording of a shared section that no single producer owns.
#: ``stages`` sections read "Every <group noun>" instead.
_SHARED_WORDING = {
    "rows": "Every row",
    "metadata": "With a metadata file",
    "curation": "After curation",
}

#: Notes on a producer-owned schema whose columns are written beyond that
#: producer, by schema name. Shown with each of its rows.
_SCHEMA_NOTES: dict[str, str] = {
    "BBOX": (
        "The pipeline adds this column to every row itself, whether or not "
        ":py:class:`MeasureBounds <phenotypic.measure.MeasureBounds>` is in your "
        "pipeline."
    ),
}


@dataclass(frozen=True)
class _ColumnRow:
    """One written column: a row of one of the three tables.

    Attributes:
        header: The header as written (:func:`_written_headers`), else the
            member's value (shared-only and metadata members).
        member: The schema member.
        info: The member's schema.
        table: One of :data:`_TABLES`.
        stage: One of ``_STAGES[table]``; ``""`` for metadata rows.
        group: The metadata group (``"Image"``); ``""`` for other rows.
        operations: Every producer that writes the column. For a stage-shared
            schema, every producer listing it in ``shared_infos``.
        shared_wording: The Operation-cell wording for a shared schema
            ("Every quality check", "Every row"), or ``""``.
        note: RST shown with the row: the shared entry's note, or a
            :data:`_SCHEMA_NOTES` note, or ``""``.
    """

    header: str
    member: Any
    info: type
    table: str
    stage: str
    group: str
    operations: tuple[str, ...]
    shared_wording: str
    note: str


def _placed(key: tuple[str, str | None]) -> tuple[str, str]:
    """The ``(table, stage)`` of a group or shared section.

    Raises:
        RuntimeError: *key* has no entry in :data:`_PLACEMENT`.
    """
    try:
        return _PLACEMENT[key]
    except KeyError:
        raise RuntimeError(
            f"{key!r} has no table: add it to _PLACEMENT in "
            "docs/source/_extensions/measurements_ref.py"
        ) from None


def _several_placement(info: type, owners: list[_OperationPage]) -> tuple[str, str]:
    """The placement of a schema several operations declare: their group's.

    Raises:
        RuntimeError: The owners' groups are unplaced or span two tables.
    """
    places = list(dict.fromkeys(_placed(("group", page.group.slug)) for page in owners))
    tables = sorted({table for table, _stage in places})
    if len(tables) > 1:
        names = ", ".join(page.name for page in owners)
        raise RuntimeError(
            f"{info.__name__} is declared by {names}, whose groups span the tables "
            f"{tables}; give it a rule in docs/source/_extensions/measurements_ref.py"
        )
    return places[0]


def _metadata_group(info: type) -> str:
    """The Metadata-table group of a metadata schema: ``IMAGE`` → ``Image``."""
    return info.__name__.replace("_", " ").capitalize()


def _column_rows(pages: tuple[_OperationPage, ...]) -> tuple[_ColumnRow, ...]:
    """Every documented column, placed per spec §6.

    Ordered by table, then stage, then declaration: operations in page order,
    then the shared sections in layout order, then the metadata schemas.

    Raises:
        RuntimeError: A group or section has no placement, or a schema
            several operations declare spans two tables.
    """
    headers = _written_headers(pages)
    owners = _owners(pages)
    nouns = {group.slug: group.noun for group in _groups()}
    layout = _shared_layout(pages)
    in_layout = {entry.info for section in layout for entry in section.entries}
    rows: list[_ColumnRow] = []

    def add(
        info: type,
        place: tuple[str, str],
        group: str,
        operations: tuple[str, ...],
        wording: str,
        note: str,
    ) -> None:
        table, stage = place
        rows.extend(
            _ColumnRow(
                header=headers.get(member, member.value),
                member=member,
                info=info,
                table=table,
                stage=stage,
                group=group,
                operations=operations,
                shared_wording=wording,
                note=note,
            )
            for member in _emitted_members(info)
        )

    for page in pages:
        place = _placed(("group", page.group.slug))
        for info in page.producer.primary_infos:
            if info not in in_layout:
                add(info, place, "", (page.name,), "", _SCHEMA_NOTES.get(info.__name__, ""))

    for section in layout:
        for entry in section.entries:
            if section.key == "several":
                declared_by = owners[entry.info]
                place = _several_placement(entry.info, declared_by)
                add(entry.info, place, "", tuple(p.name for p in declared_by), "", "")
            elif section.key == "stages":
                sharing = tuple(
                    page.name
                    for page in pages
                    if page.group.slug == section.group_slug
                    and entry.info in page.producer.shared_infos
                )
                add(
                    entry.info,
                    _placed(("stages", section.group_slug)),
                    "",
                    sharing,
                    f"Every {nouns[section.group_slug]}",
                    entry.note or "",
                )
            else:
                add(
                    entry.info,
                    _placed((section.key, None)),
                    "",
                    (),
                    _SHARED_WORDING.get(section.key, section.heading),
                    entry.note or "",
                )

    for info in _metadata_infos():
        add(info, ("metadata", ""), _metadata_group(info), (), "", "")

    def position(row: _ColumnRow) -> tuple[int, int]:
        stages = _STAGES[row.table]
        return (_TABLES.index(row.table), stages.index(row.stage) if row.stage else 0)

    return tuple(sorted(rows, key=position))


def _placement_problems(pages: tuple[_OperationPage, ...]) -> list[str]:
    """Every group or shared section that cannot be placed in a table."""
    problems = [
        f"_PLACEMENT puts {key!r} in ({table!r}, {stage!r}), which is not a table stage"
        for key, (table, stage) in _PLACEMENT.items()
        if table not in _STAGES or stage not in _STAGES[table]
    ]
    keys: list[tuple[str, str | None]] = [("group", spec[0]) for spec in _GROUP_SPECS]
    owners = _owners(pages)
    for section in _shared_layout(pages):
        if section.key != "several":
            keys.append((section.key, section.group_slug))
            continue
        for entry in section.entries:
            try:
                _several_placement(entry.info, owners[entry.info])
            except RuntimeError as error:
                problems.append(str(error))
    problems.extend(
        f"{key!r} has no table: add it to _PLACEMENT" for key in keys if key not in _PLACEMENT
    )
    return problems


# --------------------------------------------------------------------------- #
# Operation facts
# --------------------------------------------------------------------------- #


def _group_facts(page: _OperationPage) -> list[tuple[str, str]]:
    """The output facts every operation of a group shares: rows and destination."""
    from phenotypic.sdk_ import (
        DIR_DELIVERABLES,
        DIR_MEASUREMENTS_BY_FEATURE,
        DIR_QC,
        MEASUREMENTS_TSV,
        QC_DUCKDB,
        TSV_SUFFIX,
    )

    name = page.name
    slug = page.group.slug
    if slug == "measure":
        return [
            ("One row per", "detected colony"),
            (
                "Written to",
                f"``{DIR_DELIVERABLES}/{MEASUREMENTS_TSV}`` (every operation, with "
                f"your metadata joined) and ``{DIR_DELIVERABLES}/"
                f"{DIR_MEASUREMENTS_BY_FEATURE}/{name}{TSV_SUFFIX}``, each with a "
                "``.parquet`` beside it",
            ),
        ]
    if slug == "qc":
        return [
            (
                "Written to",
                f"the frame ``analyze()`` returns; a CLI run stores it as one table "
                f"in ``{DIR_DELIVERABLES}/{DIR_QC}/{QC_DUCKDB}``",
            ),
        ]
    if slug == "models":
        return [
            ("One row per", "fitted group (the ``groupby`` columns)"),
            (
                "Written to",
                f"the frame ``analyze()`` returns; when it is the pipeline's model, "
                f"a CLI run writes ``{DIR_DELIVERABLES}/{name}{TSV_SUFFIX}`` and ``.parquet``",
            ),
        ]
    return [
        (
            "Written to",
            "the frame ``analyze()`` returns only; a CLI run does not write it to a file",
        ),
    ]


# --------------------------------------------------------------------------- #
# Operation records for the detail drawer
# --------------------------------------------------------------------------- #

#: An RST interpreted-text role with its text: ``:py:class:`Foo <a.Foo>```.
_ROLE = re.compile(r":[A-Za-z][\w.+-]*(?::[A-Za-z][\w.+-]*)*:`([^`]*)`")
_INLINE_LITERAL = re.compile(r"``(.+?)``")
_STRONG = re.compile(r"\*\*(\S(?:.*?\S)?)\*\*")
#: ``*x*``, but not the ``*`` of ``L*`` or ``a*b``: no word character or ``*`` on
#: the outside, no space on the inside.
_EMPHASIS = re.compile(r"(?<![\w*])\*(?![\s*])(.+?)(?<![\s*])\*(?![\w*])")
#: A directive marker (``.. note::``); its body is kept as plain text.
_DIRECTIVE = re.compile(r"\.\.[ \t]+[\w-]+::[ \t]*")
_CODE_SPAN = re.compile(r"(<code>.*?</code>)", re.DOTALL)
#: ``title <target>`` inside a role, after HTML escaping.
_ROLE_TARGET = re.compile(r"^(.*?)\s*&lt;[^`]*&gt;$", re.DOTALL)
#: A ``<token>`` placeholder in a written header.
_PLACEHOLDER = re.compile(r"<[^<>]+>")


def _role_text(match: re.Match[str]) -> str:
    """The text a role shows: its title, else its target's last segment."""
    text = match.group(1)
    titled = _ROLE_TARGET.match(text)
    if titled and titled.group(1):
        return titled.group(1)
    text = text.lstrip("!")
    if text.startswith("~"):
        return text[1:].rsplit(".", 1)[-1]
    return text


def _json_prose(text: str) -> str:
    """Turn RST prose into the HTML the detail drawer shows.

    JSON is never processed by docutils, so every prose string it carries goes
    through here: escape the HTML, turn ````x```` into ``<code>x</code>``, then,
    outside code, ``**x**`` into ``<strong>``, ``*x*`` into ``<em>``, drop
    directive markers (``.. note::``), and strip any ``:role:`` down to the text
    it shows. The result never contains ``</`` from the input, so it is safe
    inside a ``<script>`` block.
    """
    escaped = html.escape(text, quote=False)
    coded = _INLINE_LITERAL.sub(r"<code>\1</code>", escaped)
    parts = _CODE_SPAN.split(coded)
    for index in range(0, len(parts), 2):
        part = _DIRECTIVE.sub("", parts[index])
        part = _STRONG.sub(r"<strong>\1</strong>", part)
        parts[index] = _EMPHASIS.sub(r"<em>\1</em>", part)
    return _ROLE.sub(_role_text, "".join(parts))


def _schema_type(prop: dict[str, Any], defs: dict[str, Any]) -> str:
    """A short type name for one JSON-schema property: ``integer``, ``a | b``.

    Falls back through ``type`` → ``anyOf`` → ``oneOf`` → ``enum`` → ``"any"``,
    following ``$ref`` into *defs*, except that an ``enum`` is checked first:
    pydantic writes ``"type": "string"`` beside a ``Literal``'s or ``Enum``'s
    values, and the values are what a reader needs.
    """
    ref = prop.get("$ref")
    if isinstance(ref, str) and ref.rsplit("/", 1)[-1] in defs:
        return _schema_type(defs[ref.rsplit("/", 1)[-1]], defs)
    if prop.get("enum"):
        return " | ".join(str(value) for value in prop["enum"])
    kind = prop.get("type")
    if isinstance(kind, str):
        return kind
    if isinstance(kind, list) and kind:
        return " | ".join(str(k) for k in kind)
    for key in ("anyOf", "oneOf"):
        options = prop.get(key)
        if options:
            names = [_schema_type(option, defs) for option in options]
            parts = [part for name in names for part in name.split(" | ")]
            return " | ".join(dict.fromkeys(parts))
    if "const" in prop:
        return str(prop["const"])
    return "any"


_OBJECT_REPR = re.compile(r"([A-Za-z_]\w*)\(")


def _default_text(value: Any) -> str:
    """A parameter default as the drawer shows it.

    The ``repr``, except that an object (an operation such as an
    ``ImagePipeline``, whose ``repr`` runs to hundreds of characters) shows only
    its class: ``ImagePipeline(…)``. Builtins, enums and containers keep theirs.
    """
    text = repr(value)
    match = _OBJECT_REPR.match(text)
    if match and type(value).__module__ != "builtins":
        return f"{match.group(1)}(…)"
    return text


def _param_rows(cls: type) -> tuple[dict[str, Any], ...]:
    """The parameter table of an operation, one dict per pydantic field.

    Keys: ``name``; ``type`` (:func:`_schema_type`); ``default``,
    :func:`_default_text` of the default (a ``default_factory`` is called) or
    ``""`` when required; ``required``; ``desc``, the schema description as
    :func:`_json_prose` HTML.
    """
    schema = cls.model_json_schema()
    properties = schema.get("properties", {})
    defs = schema.get("$defs", {})
    rows = []
    for name, field in cls.model_fields.items():
        prop = properties.get(field.alias or name, {})
        required = field.is_required()
        rows.append(
            {
                "name": name,
                "type": _schema_type(prop, defs),
                "default": (
                    "" if required else _default_text(field.get_default(call_default_factory=True))
                ),
                "required": required,
                "desc": _json_prose(prop.get("description") or field.description or ""),
            }
        )
    return tuple(rows)


@dataclass(frozen=True)
class _OperationRecord:
    """What the detail drawer shows about one operation.

    Attributes:
        name: The operation's class name (``MeasureSize``).
        group_slug: Its :data:`_GROUP_SPECS` slug (``measure``).
        group_caption: That group's caption (``Object measurements``).
        summary: The docstring's first paragraph, as RST.
        api: The public dotted path, for ``:py:class:`` links.
        params: :func:`_param_rows`.
        switches: Schemas a boolean parameter switches on, mapped to it.
        placeholders: ``<token>`` → definition, from the producer and its
            group's base class, as RST.
        facts: ``(label, rst)`` pairs from :func:`_group_facts`.

    Prose is RST, because the page renders it in the Operations section;
    :func:`_operation_json` and :func:`_column_json` convert it with
    :func:`_json_prose` for the drawer.
    """

    name: str
    group_slug: str
    group_caption: str
    summary: str
    api: str
    params: tuple[dict[str, Any], ...]
    switches: dict[type, str]
    placeholders: dict[str, str]
    facts: tuple[tuple[str, str], ...]


def _operation_records(pages: tuple[_OperationPage, ...]) -> dict[str, _OperationRecord]:
    """One record per table-producing operation, keyed by name, in page order."""
    records: dict[str, _OperationRecord] = {}
    for page in pages:
        cls = page.producer.producer
        records[page.name] = _OperationRecord(
            name=page.name,
            group_slug=page.group.slug,
            group_caption=page.group.caption,
            summary=_summary(cls),
            api=_public_path(cls),
            params=_param_rows(cls),
            switches=_optional_switches(cls),
            placeholders={
                **page.group.base.output_header_placeholders(),
                **cls.output_header_placeholders(),
            },
            facts=tuple(_group_facts(page)),
        )
    return records


# --------------------------------------------------------------------------- #
# The column-table pages
# --------------------------------------------------------------------------- #

#: Body columns of each table, after Column and Description (spec §8.1).
_TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    "outputs": ("Unit", "Operation", "Derived from", "Tier"),
    "quality-control": ("Unit", "Operation", "Derived from", "Stage"),
    "metadata": ("Group", "Written by", "REMBI module"),
}

#: Each table's lede. The Metadata lede is :data:`_METADATA_INTRO`, set below.
_TABLE_LEDES = {
    "outputs": (
        "One row per column that PhenoTypic measures or fits. Click a row for its "
        "full description and the operation that writes it, with that operation's "
        "parameters. Filters combine; the search matches the column name, the "
        "measurement name and the description."
    ),
    "quality-control": (
        "Columns that tell you whether to trust a row or a plate, rather than "
        "measure the colony. Quality checks write a flag, a metric and a status "
        "per check; plate correction writes corrected values beside the originals."
    ),
}

#: Display of the units whose symbol is empty. A new one raises ``KeyError``
#: rather than borrowing "—", which means "not a quantity".
_EMPTY_SYMBOL_UNITS = {"unitless": "unitless", "not_a_quantity": "—"}

#: A list-table cell's content column (``"     - "``), and a container's inside it.
_CELL = " " * 7
_EXTRA = " " * 10


def _unit_display(unit: Any) -> str:
    """A unit as the Unit cell shows it: its symbol, or a word for an empty one."""
    if unit is None:
        return "—"
    return unit.symbol or _EMPTY_SYMBOL_UNITS[unit.value]


def _family_display(token: str) -> str:
    """The Derived-from text for a ``derives_from`` token: ``SIZE`` → ``Size family``."""
    import phenotypic.schema as schema

    return f"{getattr(schema, token).metric_family()} family"


def _note_id(info: type) -> str:
    """The id of a schema's change note on its table page (a docutils-safe name)."""
    return "pht-note-" + info.__name__.lower().replace("_", "-")


def _schema_link(info: type) -> str:
    return f":py:class:`{info.__name__} <phenotypic.schema.{info.__name__}>`"


def _written_by(info: type) -> str:
    """The Metadata table's Written-by value for a metadata schema."""
    import phenotypic.schema as schema

    return "PhenoTypic" if info is schema.IMAGE else "Your metadata table"


def _row_extras(row: _ColumnRow, ops: dict[str, _OperationRecord]) -> list[list[str]]:
    """The ``pht-extra`` paragraphs of a row, each as unindented RST lines.

    The shared or schema note, the switch sentence, the categories, then
    ``bio_desc`` and the member image: real page content, so search and the
    no-JS page keep it.
    """
    from phenotypic.schema import CATEGORIES, rst_cell_block, rst_cell_text

    member = row.member
    extras: list[list[str]] = []
    if row.note:
        extras.append(rst_cell_block(row.note, ""))
    switches = dict.fromkeys(
        ops[name].switches[row.info] for name in row.operations if row.info in ops[name].switches
    )
    extras.extend([f"Written only when ``{switch}=True``."] for switch in switches)
    if member.categories:
        links = ", ".join(
            f":ref:`{category.display_name} <{category.anchor}>`"
            for category in CATEGORIES.in_order(member.categories)
        )
        extras.append([f"**Categories:** {links}"])
    if member.bio_desc:
        lines = rst_cell_block(rst_cell_text(member.bio_desc), "")
        extras.append([f"**Biology.** {lines[0]}", *lines[1:]])
    if member.image:
        extras.append(
            [
                f".. image:: /_static/measurements/{member.image}",
                "   :width: 160px",
                f"   :alt: {member.label}",
            ]
        )
    return extras


def _description_cell(row: _ColumnRow, ops: dict[str, _OperationRecord]) -> list[str]:
    """The Description cell: the escaped ``desc``, then a ``pht-extra`` container."""
    from phenotypic.schema import rst_cell_block, rst_cell_text

    lines = rst_cell_block(rst_cell_text(row.member.desc), _CELL)
    extras = _row_extras(row, ops)
    if extras:
        lines.extend(["", f"{_CELL}.. container:: pht-extra", ""])
        for paragraph in extras:
            lines.extend(f"{_EXTRA}{line}" if line else "" for line in paragraph)
            lines.append("")
        lines.pop()
    return lines


def _operation_cell(row: _ColumnRow, ops: dict[str, _OperationRecord]) -> str:
    """Links to each producer's API page, or the shared wording."""
    if row.shared_wording:
        return row.shared_wording
    return ", ".join(f":py:class:`{name} <{ops[name].api}>`" for name in row.operations)


def _body_cells(row: _ColumnRow, ops: dict[str, _OperationRecord]) -> list[str]:
    """The one-line cells after Description, in :data:`_TABLE_COLUMNS` order."""
    member = row.member
    if row.table == "metadata":
        return [row.group, _written_by(row.info), member.resolved_rembi_module.value]
    token = member.derives_from
    derived = f"`{_family_display(token)} <outputs.html#family={token}>`__" if token else ""
    last = member.use_badge if row.table == "outputs" else row.stage
    return [_unit_display(member.unit), _operation_cell(row, ops), derived, last]


def _list_table_row(cells: list[list[str]]) -> list[str]:
    """One list-table row from cells whose lines all start at :data:`_CELL`."""
    out = []
    for index, cell in enumerate(cells):
        marker = "   * - " if index == 0 else "     - "
        out.append((marker + cell[0][len(_CELL) :]).rstrip())
        out.extend(line.rstrip() for line in cell[1:])
    return out


def _plain_row(cells: Sequence[str]) -> list[str]:
    """One list-table row of one-line cells."""
    return _list_table_row([[_CELL + cell] for cell in cells])


def _list_table(header: Sequence[str], css_class: str = "") -> list[str]:
    """A ``list-table`` directive and its header row; the body rows follow it."""
    out = [".. list-table::", "   :header-rows: 1"]
    if css_class:
        out.append(f"   :class: {css_class}")
    return [*out, "", *_plain_row(header)]


def _column_json(row: _ColumnRow, ops: dict[str, _OperationRecord]) -> dict[str, Any]:
    """The facts the detail drawer needs about one row (the markup contract)."""
    from phenotypic.schema import CATEGORIES

    member = row.member
    defined: dict[str, str] = {}
    for name in row.operations:
        defined.update(ops[name].placeholders)
    tokens = dict.fromkeys(_PLACEHOLDER.findall(row.header))
    metadata = row.table == "metadata"
    return {
        "label": member.label,
        "schema": row.info.__name__,
        "stage": row.stage,
        "kind": member.resolved_kind,
        "tier": member.resolved_tier,
        "derivation": member.derivation_type or "",
        "derives_from": member.derives_from or "",
        "family": row.info.metric_family(),
        "categories": [category.label for category in CATEGORIES.in_order(member.categories)],
        "operations": list(row.operations),
        "placeholders": {t: _json_prose(defined[t]) for t in tokens if t in defined},
        "note_id": _note_id(row.info) if row.info.change_note() else None,
        "group": row.group,
        "written_by": _written_by(row.info) if metadata else "",
        "rembi": member.resolved_rembi_module.value if metadata else "",
    }


def _operation_json(record: _OperationRecord, columns: list[str]) -> dict[str, Any]:
    """The drawer's operation view; the record's RST prose becomes HTML."""
    return {
        "group": record.group_slug,
        "group_caption": record.group_caption,
        "summary": _json_prose(record.summary),
        "params": list(record.params),
        "facts": [[label, _json_prose(text)] for label, text in record.facts],
        "columns": columns,
    }


def _json_block(payload: dict[str, Any]) -> list[str]:
    """A ``raw:: html`` script block; ``</`` and ``<!--`` can never end it.

    The JSON is indented, one value per line: docutils refuses a whole
    document with any line over its ``line_length_limit`` (10 000 characters),
    which a one-line payload exceeds.
    """
    import json

    text = json.dumps(payload, ensure_ascii=False, indent=1)
    text = text.replace("</", "<\\/").replace("<!--", "\\u003c!--")
    return [
        ".. raw:: html",
        "",
        '   <script type="application/json" class="pht-coltable-data">',
        *(f"   {line}" for line in text.splitlines()),
        "   </script>",
        "",
    ]


def _change_notes(infos: list[type]) -> list[str]:
    """One ``pht-note`` container per schema with a change note, each with a target."""
    noted = [info for info in infos if info.change_note()]
    if not noted:
        return []
    out = [*_heading("Change notes", "-")]
    for info in noted:
        out.extend(
            [
                f".. _{_note_id(info)}:",
                "",
                ".. container:: pht-note",
                "",
                f"   **{info.metric_family()}** ({_schema_link(info)})",
                "",
                *(f"   {line}" if line else "" for line in info.change_note().splitlines()),
                "",
            ]
        )
    return out


def _operation_id(name: str) -> str:
    """The id of an operation's block on its table page (a docutils-safe name)."""
    return "pht-op-" + name.lower()


def _operation_sections(
    names: list[str], rows: Sequence[_ColumnRow], ops: dict[str, _OperationRecord]
) -> list[str]:
    """One ``pht-op`` container per operation on a page, each with a target.

    The link, group, summary and output facts, then the definition of each
    placeholder in the headers it writes on this page: the operation pages'
    content, kept in the HTML and the search index (spec §8.1).
    """
    from phenotypic.schema import rst_cell_block

    if not names:
        return []
    out = [*_heading("Operations", "-")]
    for name in names:
        record = ops[name]
        tokens = dict.fromkeys(
            token
            for row in rows
            if name in row.operations
            for token in _PLACEHOLDER.findall(row.header)
        )
        out.extend(
            [
                f".. _{_operation_id(name)}:",
                "",
                ".. container:: pht-op",
                "",
                f"   :py:class:`{name} <{record.api}>` · {record.group_caption}",
                "",
                f"   {record.summary}",
                "",
                *(f"   - **{label}:** {text}" for label, text in record.facts),
            ]
        )
        for token in tokens:
            if token in record.placeholders:
                lines = rst_cell_block(record.placeholders[token], "     ")
                out.extend([f"   - ``{token}``: {lines[0].lstrip()}", *lines[1:]])
        out.append("")
    return out


def _build_table_page(
    table: str, rows: Sequence[_ColumnRow], ops: dict[str, _OperationRecord]
) -> str:
    """One column-table page: title, lede, the table, change notes, operations,
    schemas, then the JSON."""
    mine = [row for row in rows if row.table == table]
    if not mine:
        # A header-only list-table is a docutils ERROR; the build still exits 0.
        raise RuntimeError(f"The {table} table has no rows")
    title = _TABLE_TITLES[table]
    # The "On this page" column is hidden by CSS (measurements-table.css), not
    # removed with ``:html_theme.sidebar_secondary.remove:``. Removing it leaves
    # Bootstrap's ScrollSpy without its target, so it scans every link on the
    # page and throws on ``outputs.html#family=SIZE`` ("not a valid selector").
    out = [
        f".. _measurements-{table}:",
        "",
        *_heading(title, "="),
        _TABLE_LEDES.get(table, _METADATA_INTRO),
        "",
        *_list_table(
            ("Column", "Description", *_TABLE_COLUMNS[table]),
            f"pht-coltable pht-coltable-{table}",
        ),
    ]
    for row in mine:
        cells = [[f"{_CELL}``{row.header}``"], _description_cell(row, ops)]
        cells.extend([_CELL + cell] for cell in _body_cells(row, ops))
        out.extend(_list_table_row(cells))
    out.append("")

    infos = list(dict.fromkeys(row.info for row in mine))
    names = list(dict.fromkeys(name for row in mine for name in row.operations))
    out.extend(_change_notes(infos))
    out.extend(_operation_sections(names, mine, ops))
    out.extend(
        [
            *_heading("Schemas", "-"),
            "The columns on this page come from these schemas: "
            + ", ".join(_schema_link(info) for info in infos)
            + ".",
            "",
        ]
    )
    payload = {
        "table": table,
        "columns": {row.header: _column_json(row, ops) for row in mine},
        "operations": {
            name: _operation_json(
                ops[name], [row.header for row in mine if name in row.operations]
            )
            for name in names
        },
    }
    out.extend(_json_block(payload))
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# Overview
# --------------------------------------------------------------------------- #

#: The tracked prose file the Overview includes, under ``measurements_ref/``.
_PROSE_FILE = "_overview_prose.md"

#: Each table's Overview card text (spec §7.2), after its live column count.
_CARD_TEXT = {
    "outputs": (
        "What PhenoTypic measures on each colony (size, shape, colour, texture, "
        "zones), the growth models fitted to those measurements, and the identity "
        "columns on every row."
    ),
    "quality-control": (
        "Columns that tell you whether to trust a row or a plate: quality checks, "
        "plate (edge) correction, and curation flags."
    ),
    "metadata": (
        "Columns that describe the image and the experiment: written by "
        "PhenoTypic, or read from your ``--metadata`` table."
    ),
}

_CATEGORIES_TEXT = (
    "Every measurement column begins with its metric family: ``Size_Area`` is in "
    "the **Size** family. A **category** is a separate, curated list of columns "
    "for a common task, cutting across families; one column can belong to "
    "several. A category tells you where to look first, not how far to trust a "
    "single value, which is the job of the tier. Every run that measures "
    "objects writes one table per category that has a column in the run, "
    "under ``{deliverables}/{split_dir}/``, holding the metadata and position "
    "columns plus that category's columns."
)


def _prose_include(block: str) -> list[str]:
    """The ``.. include::`` lines for one body-only block of :data:`_PROSE_FILE`."""
    return [
        f".. include:: {_PROSE_FILE}",
        "   :parser: myst_parser.sphinx_",
        f"   :start-after: <!-- {block}:start -->",
        f"   :end-before: <!-- {block}:end -->",
        "",
    ]


def _overview_toctree() -> list[str]:
    """The section's one sidebar: the Overview and the three tables."""
    return [
        ".. toctree::",
        "   :hidden:",
        "",
        "   Overview <self>",
        *(f"   {_TABLE_DOCNAMES[table]}" for table in _TABLES),
        "",
    ]


def _cards(counts: dict[str, int]) -> list[str]:
    """Three sphinx-design cards, one per table page, with its live count."""
    out = [".. grid:: 1 1 3 3", "   :gutter: 3", ""]
    for table in _TABLES:
        out.extend(
            [
                f"   .. grid-item-card:: {_TABLE_TITLES[table]}",
                f"      :link: {_TABLE_DOCNAMES[table]}",
                "      :link-type: doc",
                "",
                f"      **{counts[table]} columns.** {_CARD_TEXT[table]}",
                "",
            ]
        )
    return out


def _sources_table(rows: Sequence[_ColumnRow]) -> list[str]:
    """Columns per table and stage. An empty stage gets no row (spec §7.3)."""
    out = _list_table(("Table", "Stage", "Columns"))
    for table in _TABLES:
        link = f":doc:`{_TABLE_TITLES[table]} <{_TABLE_DOCNAMES[table]}>`"
        stages = _STAGES[table] or ("",)
        for stage in stages:
            count = sum(1 for row in rows if row.table == table and row.stage == stage)
            if count:
                out.extend(_plain_row((link, stage or "every group", str(count))))
    out.append("")
    return out


def _files_table() -> list[str]:
    """Where a CLI run writes its tables, named from the ``phenotypic.sdk_`` constants."""
    from phenotypic.sdk_ import (
        CURATION_LABELS_PARQUET,
        DIR_DELIVERABLES,
        DIR_MEASUREMENTS_BY_CATEGORY,
        DIR_MEASUREMENTS_BY_FEATURE,
        DIR_QC,
        MEASUREMENTS_TSV,
        QC_DUCKDB,
        TSV_SUFFIX,
    )

    d = DIR_DELIVERABLES
    return [
        "A CLI run writes these files under its output directory:",
        "",
        *_list_table(("File", "One row per", "Holds")),
        f"   * - ``{d}/{MEASUREMENTS_TSV}`` (and ``.parquet``)",
        "     - detected colony",
        "     - every measurement column, with your metadata joined",
        f"   * - ``{d}/{DIR_MEASUREMENTS_BY_FEATURE}/<Operation>{TSV_SUFFIX}`` (and ``.parquet``)",
        "     - detected colony",
        "     - one measurement operation's columns, plus the metadata and position columns",
        f"   * - ``{d}/{DIR_MEASUREMENTS_BY_CATEGORY}/<Category>{TSV_SUFFIX}`` (and ``.parquet``)",
        "     - detected colony",
        "     - one category's columns (see :ref:`measurement-categories`), plus the "
        "metadata and position columns",
        f"   * - ``{d}/{DIR_QC}/{QC_DUCKDB}``",
        "     - one table per quality check",
        "     - each check's columns; see :doc:`quality_control`",
        f"   * - ``{d}/<Model>{TSV_SUFFIX}`` (and ``.parquet``)",
        "     - fitted group",
        "     - the pipeline's growth-model parameters and fit metrics",
        f"   * - ``{d}/{DIR_QC}/{CURATION_LABELS_PARQUET}``",
        "     - curated colony",
        "     - the category you assigned in the results viewer",
        "",
        "Analyzers you run yourself return the same columns from ``analyze()``.",
        "",
    ]


def _category_lines(category: Any, count: int) -> list[str]:
    """One category: anchor, heading, verbatim desc, count, file and filter link.

    Args:
        category: A ``CATEGORIES`` member.
        count: Its documented columns. With none, a sentence says so, never
            an empty table or a link to an empty filter.
    """
    from phenotypic.sdk_ import DIR_DELIVERABLES, DIR_MEASUREMENTS_BY_CATEGORY, TSV_SUFFIX

    out = [f".. _{category.anchor}:", "", *_heading(category.display_name, "~"), category.desc, ""]
    if not count:
        out.extend(["No columns carry this category yet.", ""])
        return out
    path = f"{DIR_DELIVERABLES}/{DIR_MEASUREMENTS_BY_CATEGORY}/{category.label}{TSV_SUFFIX}"
    out.extend(
        [
            f"{count} columns, written to ``{path}`` (and ``.parquet``). "
            f"`Show them in Measurement outputs <outputs.html#category={category.label}>`__.",
            "",
        ]
    )
    return out


def _build_overview_page(rows: Sequence[_ColumnRow]) -> str:
    """The Overview, in spec §7 order. Every heading and label is generated here."""
    from phenotypic.schema import CATEGORIES
    from phenotypic.sdk_ import DIR_DELIVERABLES, DIR_MEASUREMENTS_BY_CATEGORY, MEASUREMENTS_TSV

    counts = {table: sum(1 for row in rows if row.table == table) for table in _TABLES}
    out = [
        ".. _measurements-overview:",
        "",
        *_heading("Measurements", "="),
        *_overview_toctree(),
        f"Every column PhenoTypic writes to ``{DIR_DELIVERABLES}/{MEASUREMENTS_TSV}`` and "
        "its companion tables, in three searchable tables. Search by name or meaning, "
        "filter, click a row for its full description and the operation that writes it, "
        "and copy the exact header to use in your analysis.",
        "",
        *_cards(counts),
        *_heading("Where the columns come from", "-"),
        *_sources_table(rows),
        *_heading("Reading a measurements table", "-"),
        *_prose_include("reading"),
        *_heading("Where tables are written", "-"),
        *_files_table(),
        ".. _measurement-classification:",
        "",
        *_heading("Tiers", "-"),
        *_prose_include("tiers-intro"),
        # The label sits right before the include whose first node is the
        # tier table, so docutils' PropagateTargets attaches it there (B1).
        ".. _measurement-tiers:",
        "",
        *_prose_include("tiers-table"),
        *_prose_include("tiers-derived"),
        ".. _measurement-categories:",
        "",
        *_heading("Categories", "-"),
        _CATEGORIES_TEXT.format(
            deliverables=DIR_DELIVERABLES, split_dir=DIR_MEASUREMENTS_BY_CATEGORY
        ),
        "",
    ]
    for category in CATEGORIES:
        # Its link filters Measurement outputs, so count that table's rows;
        # _check_coverage refuses a categorised column anywhere else.
        count = sum(
            1 for row in rows if row.table == "outputs" and category in row.member.categories
        )
        out.extend(_category_lines(category, count))
    out.extend([*_heading("Units", "-"), *_prose_include("units")])
    return "\n".join(out)


_METADATA_INTRO = """\
Metadata columns all start with ``Metadata_``. The image bookkeeping columns are
set by PhenoTypic for every image. The experimental tags are the recommended
names for the columns of your ``--metadata`` file: a column named for a tag's
label is recognized as that tag, and any other column is kept as
``Metadata_<Label>`` (see :doc:`/explanation/metadata_namespace`)."""


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #


def _documented_members(infos: Sequence[type]) -> set[Any]:
    """Every member the reference documents somewhere."""
    return {member for info in infos for member in _emitted_members(info)}


def _check_coverage(infos: Sequence[type], pages: tuple[_OperationPage, ...]) -> None:
    """Fail the build when a public schema has no place in the reference.

    Every public schema must be documented (declared by an operation, listed in
    :data:`_SHARED_ONLY`, or metadata) or excluded in
    :data:`_NOT_IN_OUTPUT_TABLES`, never both; every name in
    :data:`_OMITTED_MEMBERS` must still be a member. Every group and shared
    section must also have a table in :data:`_PLACEMENT`, and a
    schema several operations declare must not span two tables. Without this,
    a new schema would drop out of the reference silently.

    Raises:
        RuntimeError: Naming each schema or member out of place.
    """
    import phenotypic.schema as schema

    documented = {info.__name__ for info in infos}
    problems = [
        f"{info.__name__} is public but has no place in the reference: set "
        "_measurement_infoclass on the operation that writes it, or add it to "
        "_SHARED_ONLY or _NOT_IN_OUTPUT_TABLES in docs/source/_extensions/measurements_ref.py"
        for info in _public_measurement_info_classes()
        if info.__name__ not in documented and info.__name__ not in _NOT_IN_OUTPUT_TABLES
    ]
    problems.extend(
        f"{name} is listed in _NOT_IN_OUTPUT_TABLES but an operation declares it"
        for name in _NOT_IN_OUTPUT_TABLES
        if name in documented
    )
    known_sections = {key for key, _heading_text in _SHARED_SECTIONS}
    problems.extend(
        f"_SHARED_ONLY puts {name} in section {key!r}, which _SHARED_SECTIONS lacks"
        for name, key, _note in _SHARED_ONLY
        if key not in known_sections or key in {"stages", "several"}
    )
    for name, members in _OMITTED_MEMBERS.items():
        known = set(getattr(schema, name).__members__)
        problems.extend(
            f"_OMITTED_MEMBERS names {name}.{member}, which is not a member"
            for member in sorted(members - known)
        )
    problems.extend(
        f"_SCHEMA_NOTES names {name}, which is not a public schema"
        for name in _SCHEMA_NOTES
        if not isinstance(getattr(schema, name, None), type)
    )
    problems.extend(_placement_problems(pages))
    if not problems:
        # The Overview's category links filter Measurement outputs only.
        problems.extend(
            f"{row.header} carries a category but sits in the {row.table} table; the "
            "Overview's category link filters Measurement outputs only"
            for row in _column_rows(pages)
            if row.member.categories and row.table != "outputs"
        )
    if problems:
        raise RuntimeError("Measurements reference coverage:\n  " + "\n  ".join(problems))


#: Top-level entries under ``measurements_ref/`` the generator writes.
_GENERATED_ENTRIES = frozenset({"index.rst", "outputs.rst", "quality_control.rst", "metadata.rst"})

#: Entries earlier layouts wrote, removed so stale pages never reach Sphinx.
#: ``measurements`` held the single all-schemas page before 2026-09; the
#: per-operation folders, ``shared``, ``categories``, ``metadata`` (a folder,
#: now ``metadata.rst``) and the hand-written ``tier_system.md`` were the
#: layout before the column tables (2026-12).
_RETIRED_ENTRIES = frozenset(
    {
        "measurements",
        "measure",
        "qc",
        "models",
        "correction",
        "shared",
        "categories",
        "metadata",
        "tier_system.md",
    }
)


def _clean_generated(output_dir: Path) -> None:
    """Remove last build's generated pages, and nothing else.

    Only entries the generator owns are deleted. Anything else that is not a
    registered hand-written page is kept, with a warning: ``.gitignore`` hides
    ``measurements_ref/`` from git except the pages it re-includes, so such a
    file would otherwise sit untracked without anyone noticing.
    """
    import warnings

    if not output_dir.exists():
        return
    owned = _GENERATED_ENTRIES | _RETIRED_ENTRIES
    for path in output_dir.iterdir():
        if path.name in owned:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
        elif path.name not in _HAND_WRITTEN_PAGES:
            warnings.warn(
                f"measurements_ref/{path.name} is not generated and not a registered "
                "hand-written page, so git ignores it. Add it to _HAND_WRITTEN_PAGES "
                "in docs/source/_extensions/measurements_ref.py and re-include it in "
                ".gitignore.",
                stacklevel=2,
            )


def _copy_measurement_assets(srcdir: str) -> None:
    """Copy packaged measurement images into the docs static tree so that
    ``/_static/measurements/...`` references resolve in the built HTML."""
    import phenotypic

    src = Path(phenotypic.__file__).resolve().parent / "_assets" / "measurements"
    if not src.is_dir():
        return
    dest = Path(srcdir) / "_static" / "measurements"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)


def _build_pages(srcdir: str) -> None:
    output_dir = Path(srcdir) / "measurements_ref"
    _clean_generated(output_dir)

    pages = _operation_pages()
    _check_coverage(_documented_infos(pages), pages)
    rows = _column_rows(pages)
    ops = _operation_records(pages)
    _write(output_dir / "index.rst", _build_overview_page(rows))
    for table in _TABLES:
        _write(output_dir / f"{_TABLE_DOCNAMES[table]}.rst", _build_table_page(table, rows, ops))


def _generate(app, _config):
    _copy_measurement_assets(app.srcdir)
    _build_pages(app.srcdir)
    print(f"Generated {os.path.join(app.srcdir, 'measurements_ref')}")


def setup(app):
    app.connect("config-inited", _generate)
    return {
        "version": "0.6",
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }
