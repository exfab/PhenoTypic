# Measurements Reference Tables Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the per-operation Measurements reference with an Overview and three
searchable column tables: Measurement outputs, Quality control and Metadata. Each has
a detail drawer.

**Architecture:** `docs/source/_extensions/measurements_ref.py` keeps generating the
section at `config-inited`. It builds one row record per written column and one record
per operation. Each table page is a real RST `list-table` whose description cells also
hold notes, `bio_desc` and images, so search and the no-JS page keep everything. The
page ends with a Change notes section and a JSON block keyed by header. A vanilla-JS
enhancer, `docs/source/_static/measurements-table.js`, adds search, filters, sorting,
hash state and the drawer. The drawer clones rendered page nodes rather than rendering
markup itself. The Overview is generated RST holding every heading and label, with
body-only prose blocks included from a tracked `_overview_prose.md`.

**Tech Stack:** Python 3.11/3.12, Sphinx 8.2.3, docutils 0.21.2, myst-parser 4.0.1,
pydata-sphinx-theme 0.16.1, sphinx-design (badges), vanilla ES2020 JS, pytest,
pytest-playwright (e2e only), `uv`.

**Spec:** `docs/superpowers/specs/2026-12-14-measurements-reference-tables/design.md`.
Read it before any task; § numbers refer to it.

**Review:** `docs/superpowers/reports/2026-12-14-measurements-reference-tables/spec-plan-review.md`.
Its findings B1, H1–H3, M1–M9 and L1–L11 are folded in below and tagged where they
change a step.

**UI reference:** `docs/superpowers/artifacts/2026-12-14-measurements-reference-tables/prototype/template.html`
(revision 3, agreed with the user). Port its behaviour and look, but not its data layer.

## Global Constraints

- Use `uv run` for everything. Lint with `uv run ruff check --fix <explicit paths>` only.
- Docs builds are Slurm jobs: `sphinx-build -j "$SLURM_CPUS_PER_TASK" -D nbsphinx_execute=never`. Never use `-j auto`, and never build on the interactive node.
- An exit code of 0 is not evidence. Read the built HTML of every page you changed.
- Every row comes from the schema and `phenotypic.util.measurement_producers()`. There is no hand-maintained column list.
- Column order is fixed. Outputs: `Column · Description · Unit · Operation · Derived from · Tier`. QC: `Column · Description · Unit · Operation · Derived from · Stage`. Metadata: `Column · Description · Group · Written by · REMBI module`.
- The sidebar has exactly four entries: Overview, Measurement outputs, Quality control, Metadata.
- These anchors must still resolve: `measurement-classification`, `measurement-tiers`, `measurement-categories`, and every `CATEGORIES` member's `anchor`. Every heading and label on the Overview lives in generated RST, never in an included MyST fragment (B1).
- Anything that is in today's HTML and search index stays there, not only in JSON: change notes, shared-column notes, switches, `bio_desc` and images.
- Use no third-party JS or CSS. Support light and dark modes via the pydata `--pst-color-*` variables. Every control target is at least 36 px.
- Never author `bio_desc` or `image` on any `Entry`. Import schema names from `phenotypic.schema` only, never a private module (M6).
- New module-level names in the extension are `_`-private (L9).
- Commit with explicit paths, never `git add -A`.

## Review Focus

1. **RST markup in a description** (`:math:`, ``` ``code`` ```, `|`). It must render in the cell, and the drawer must show the rendered clone. Owned by Task 3 (escaping helper) and Task 6 (e2e: no literal `:math:` in the drawer).
2. **Pattern headers as ids and hashes** (`EdgeCorrection_NewVal-<column>`, `QC_<name>_Flag`). `#col-…` must open the right drawer, and every `<token>` must be defined. Owned by Task 3 (placeholder test) and Task 6 (e2e by hash).
3. **No JavaScript.** Every row, note, switch, change note and `bio_desc` is in the HTML, and the Operation cell links to the API page. Owned by Task 3 and Task 6 (row count equals JSON count; JS-disabled context).
4. **Sphinx search.** `Size_Area` finds `measurements_ref/outputs`. Owned by Task 6 (`searchindex.js`).
5. **Bad or stale hash** (`#category=bogus`, `#family=NOPE`, `#col-NoSuchColumn`). The table stays unfiltered, no drawer opens, and there is no console error. Owned by Task 5 and the Task 6 e2e.

---

## File Structure

| File | Responsibility |
|---|---|
| `docs/source/_extensions/measurements_ref.py` (modify) | Row and operation records, placement, the JSON converter, page writers, cleanup lists, coverage. Retire the per-operation, shared and categories builders and their helpers. |
| `src/phenotypic/schema/_base/_measurement_info.py` and `src/phenotypic/schema/__init__.py` (modify) | Export `rst_cell_text(text: str) -> str` and `rst_cell_block(text: str, indent: str) -> list[str]`, the public form of `_rst_cell_text`/`_cell_block` (M6). |
| `docs/source/measurements_ref/_overview_prose.md` (create, tracked) | Body-only prose blocks `reading`, `tiers-intro`, `tiers-table`, `tiers-derived` and `units`, each between `<!-- NAME:start -->` and `<!-- NAME:end -->`. No headings, no labels. |
| `docs/source/measurements_ref/tier_system.md` (`git rm`) | Its content moves into the prose blocks. |
| `docs/source/_static/measurements-table.js`, `.css` (create) | The enhancer. It does nothing on a page without `table.pht-coltable`. |
| `docs/source/conf.py` (modify) | Register the JS and CSS; add `measurements_ref/_*.md` to `exclude_patterns` (`:148-154`). |
| `.gitignore` (`:74-80`) | Re-include `_overview_prose.md` instead of `tier_system.md`. |
| `tests/unit/docs/test_measurements_ref_extension.py` (rewrite) | Generator tests. |
| `tests/unit/schema/test_rst_cell_helpers.py` (create) | Tests for the exported helpers. |
| `tests/e2e/docs/__init__.py`, `tests/e2e/docs/test_measurements_tables.py` (create) | Playwright checks against a built tree. |
| `docs/superpowers/plans/2026-12-14-measurements-reference-tables/build_docs.sbatch` (create) | The docs build job. |
| Links and guides (modify) | The spec §9 list, verbatim. |

## Dependency graph

```
T1 rows ─┬─> T3 table pages ─> T4 overview + cleanup ─┐
T2 ops ──┘                                            ├─> T6 build + e2e ─> T7 regression
T5 JS/CSS (markup contract only; new files only) ─────┘   (T5 runs alongside A and B)
```

### Markup contract (T3, T5, T6)

- **Table.** `.. list-table::` with `:class: pht-coltable pht-coltable-{key}`, where `{key}` is `outputs`, `quality-control` or `metadata`. These names are fixed points of `docutils.parsers.rst.directives.class_option` (H1). The JS keys off `pht-coltable` and reads the page's table key from the JSON `"table"` field.
- **Rows.**
  - The first cell of every body row holds exactly one inline literal: the header.
  - The Description cell holds the `desc` paragraph, then `.. container:: pht-extra` with any shared-column note, switch sentence, `bio_desc` and image.
  - The Operation cell holds `:py:class:` links, or the shared wording.
  - The Tier cell holds `member.use_badge`.
- **Change notes.** After the table, a `Change notes` section has one `.. container:: pht-note` per schema with a `change_note()`. Each container is preceded by a target `.. _pht-note-{schema-lowercase}:`, so it carries a stable id.
- **JSON.** A `.. raw:: html` block holding `<script type="application/json" class="pht-coltable-data">…</script>`, with `</` escaped as `<\/` (L6). Its shape is `{"table": key, "columns": {header: ColumnJSON}, "operations": {name: OperationJSON}}`, and the `columns` keys are exactly the table's first-cell headers.
- **ColumnJSON** keys:
  - `label`, `schema`, `stage`;
  - `kind`, `tier` (from `resolved_kind`/`resolved_tier`);
  - `derivation`, `derives_from` (token), `family` (the `metric_family()` of the member's own schema);
  - `categories` (labels), `operations` (names), `placeholders` (`{token: html}`), `note_id` (or `null`);
  - `group`, `written_by`, `rembi` (metadata rows);
  - `""`/`[]`/`null` for keys that don't apply.
- **OperationJSON** keys: `group` (slug), `group_caption`, `summary` (html), `params` (`[{name, type, default, required, desc}]`), `facts` (`[[label, html]]`), `columns` (`[header]`).
- **Prose in JSON** is HTML from `_json_prose(rst_text) -> str`: escape, then turn ``` ``x`` ``` into `<code>x</code>`, then strip any other `:role:` down to its text (M8).
- **Hash.** It holds one of `#col-<encodeURIComponent(header)>`, `#category=<CATEGORIES label>` or `#family=<schema token>` (M2).

---

## Phase 1: records

### Task 1: Column rows and placement

**Files:** Modify `docs/source/_extensions/measurements_ref.py`. Test `tests/unit/docs/test_measurements_ref_extension.py`.

**Interfaces:**
- Consumes (existing): `_operation_pages`, `_written_headers`, `_owners`, `_shared_layout`, `_stage_sections`, `_emitted_members`, `_public_measurement_info_classes`, `_NOT_IN_OUTPUT_TABLES`, `_SharedSection`.
- Changes (M1): `_SharedSection` gains `key: str` and `group_slug: str | None`, set in `_shared_layout`/`_stage_sections`. `stages` sections get `key="stages"` and the group's slug.
- Produces:
  - `_TABLES = ("outputs", "quality-control", "metadata")`
  - `_TABLE_TITLES = {"outputs": "Measurement outputs", "quality-control": "Quality control", "metadata": "Metadata"}`
  - `_TABLE_DOCNAMES = {"outputs": "outputs", "quality-control": "quality_control", "metadata": "metadata"}`
  - `_STAGES = {"outputs": ("Object measurements", "Growth models", "Identity"), "quality-control": ("Quality checks", "Plate correction", "Curation"), "metadata": ()}`
  - `_PLACEMENT: dict[tuple[str, str | None], tuple[str, str]]`. It maps `("group", slug)` or `(section_key, group_slug)` to `(table, stage)`, exactly per spec §6.
  - `@dataclass(frozen=True) class _ColumnRow: header: str; member: Any; info: type; table: str; stage: str; group: str; operations: tuple[str, ...]; shared_wording: str; note: str`
    - `stage` is `""` for metadata rows, and `group` is `""` for others.
    - `header` falls back to `member.value` when `_written_headers` has no entry (L3).
    - `operations` for a stage-shared schema is every producer listing it in `shared_infos` (L8).
    - `shared_wording` is "Every quality check", "Every growth model", "Every row", "With a metadata file" or "After curation", or `""`.
    - `note` is the shared entry's note or section intro, formatted, or `""` (H2).
  - `_column_rows(pages) -> tuple[_ColumnRow, ...]`, ordered by table, then stage, then declaration.

- [ ] **Step 1: Write the failing tests**

```python
def test_every_documented_member_has_exactly_one_row(ext): ...      # documented ∪ metadata members == rows' members, no duplicates
@pytest.mark.parametrize("header, table, stage", [
    ("Size_Area", "outputs", "Object measurements"),
    ("Bbox_CenterRR", "outputs", "Object measurements"),
    ("ModelMetrics_<metric>_R2", "outputs", "Growth models"),
    ("Object_Label", "outputs", "Identity"),
    ("Grid_RowNum", "outputs", "Identity"),
    ("QC_<name>_Flag", "quality-control", "Quality checks"),
    ("EdgeCorrection_NewVal-<column>", "quality-control", "Plate correction"),
    ("Curation_Category", "quality-control", "Curation"),
    ("QC_MetadataOnly", "quality-control", "Curation"),
])
def test_column_goes_in_the_spec_table(ext, header, table, stage): ...
def test_metadata_rows_carry_their_group(ext): ...                  # Metadata_ImageName → table "metadata", group "Image"
def test_table_sizes_at_0_21_1(ext): ...                            # Counter == {"outputs": 265, "quality-control": 38, "metadata": 70}
def test_stage_shared_rows_list_every_sharing_producer(ext): ...    # QC_<name>_Flag.operations == the 8 QC checks; shared_wording "Every quality check"
def test_shared_notes_are_carried(ext): ...                         # Grid_RowNum.note mentions GridImage; QC_MetadataOnly.note mentions --metadata; Bbox_* note says added to every row
def test_an_unplaced_group_or_section_fails_the_build(ext, monkeypatch): ...   # unknown slug/key → RuntimeError naming it, from _check_coverage
def test_a_several_schema_spanning_both_tables_fails_the_build(ext, monkeypatch): ...
```

For the `Bbox_*` note: the `rows` intro is where today's page says it. Attach that
sentence to every `BBOX` member's `note`.

- [ ] **Step 2: Run** `uv run pytest tests/unit/docs/test_measurements_ref_extension.py -k "row or table or placed or several or shared" -p no:cacheprovider -q`. Expected: FAIL (names undefined).
- [ ] **Step 3: Implement** the `_SharedSection` fields, `_PLACEMENT`, `_ColumnRow` and `_column_rows`, and add the placement check to `_check_coverage`.
- [ ] **Step 4: Run the same command.** Expected: PASS.
- [ ] **Step 5: Commit** `docs(measurements): column rows and table placement`.

### Task 2: Operation records and the JSON prose converter

**Files:** Modify `docs/source/_extensions/measurements_ref.py`. Test `tests/unit/docs/test_measurements_ref_extension.py`.

**Interfaces:**
- Consumes (existing): `_operation_pages`, `_summary`, `_public_path`, `_optional_switches`, `_group_facts`, `cls.output_header_placeholders()`, `page.group.base.output_header_placeholders()`.
- Produces:
  - `_json_prose(text: str) -> str`, per the markup contract.
  - `@dataclass(frozen=True) class _OperationRecord: name: str; group_slug: str; group_caption: str; summary: str; api: str; params: tuple[dict[str, Any], ...]; switches: dict[type, str]; placeholders: dict[str, str]; facts: tuple[tuple[str, str], ...]`
    - `placeholders` is the union of the producer's and `group.base`'s `output_header_placeholders()`, as raw RST (H3).
    - `facts` comes from `_group_facts(page)` (M4).
  - `_operation_records(pages) -> dict[str, _OperationRecord]`
  - `_param_rows(cls) -> tuple[dict[str, Any], ...]`, keyed `name, type, default, required, desc` (M7):
    - `required` is `cls.model_fields[n].is_required()`.
    - `default` is `repr(field.get_default(call_default_factory=True))` when not required, else `""`.
    - `type` falls back through the JSON schema's `type` → `anyOf` → `oneOf` → `enum` (values joined with ` | `) → `"any"`.
    - `desc` is `_json_prose` of the schema description.

- [ ] **Step 1: Write the failing tests**

```python
def test_measure_size_record(ext):
    rec = ext._operation_records(ext._operation_pages())["MeasureSize"]
    p = {r["name"]: r for r in rec.params}
    assert p["angular_bins"] == {**p["angular_bins"], "type": "integer", "default": "360", "required": False}
    assert rec.api == "phenotypic.measure.MeasureSize"
    assert rec.summary == "Measure the key size magnitudes of each detected colony."
def test_default_factory_fields_are_not_required(ext): ...           # every QC check's unmatched_groups: required False, default non-empty
def test_oneof_and_untyped_fields_get_a_type(ext): ...               # ExpectedVsDetectedCount.metadata, a linear-lag model's s0_prior: type != ""
def test_every_operation_has_a_record(ext): ...                      # names == page names (24 at 0.21.1)
def test_group_base_placeholders_are_included(ext): ...              # a QC check's placeholders has "<name>"; a model's has "<metric>"
def test_switches_are_found(ext): ...                                # MeasureColor: include_XYZ, include_xy; MeasureOrientationZones: include_diagnostics
def test_facts_say_edge_correction_is_not_written_by_the_cli(ext): ...
def test_json_prose_escapes_and_codes(ext):
    assert ext._json_prose("a ``x<y`` and :class:`Foo`") == "a <code>x&lt;y</code> and Foo"
```

- [ ] **Step 2: Run** `-k "record or required or oneof or placeholders or switches or facts or json_prose"`. Expected: FAIL.
- [ ] **Step 3: Implement.** Facts reuse `_group_facts`, converted with `_json_prose`.
- [ ] **Step 4: Run the same tests.** Expected: PASS.
- [ ] **Step 5: Commit** `docs(measurements): operation records for the detail drawer`.

## Phase 2: pages

### Task 3: Public cell helpers and the table page writer

**Files:**
- Modify: `src/phenotypic/schema/_base/_measurement_info.py`, `src/phenotypic/schema/__init__.py`, `docs/source/_extensions/measurements_ref.py`.
- Create: `tests/unit/schema/test_rst_cell_helpers.py`.
- Test: `tests/unit/docs/test_measurements_ref_extension.py`.

**Interfaces:**
- Consumes: Tasks 1–2; `member.use_badge`, `member.resolved_kind`, `member.resolved_tier`, `member.unit` (`UNITS.symbol`), `member.resolved_rembi_module` (M3), `member.bio_desc`, `member.image`, `info.change_note()`, `info.metric_family()`.
- Produces:
  - `phenotypic.schema.rst_cell_text(text: str) -> str` and `phenotypic.schema.rst_cell_block(text: str, indent: str) -> list[str]`. These are the public forms of `_rst_cell_text`/`_cell_block`. `rst_table` calls the public names, and the private ones go.
  - `_unit_display(unit) -> str`: `unit.symbol`, overridden to "unitless" and "—" for the two empty symbols (L4).
  - `_family_display(token: str) -> str`: `getattr(phenotypic.schema, token).metric_family() + " family"` (L5).
  - `_build_table_page(table: str, rows: Sequence[_ColumnRow], ops: dict[str, _OperationRecord]) -> str`
  - `_column_json(row: _ColumnRow, ops) -> dict`
  - Page labels: `measurements-outputs`, `measurements-quality-control`, `measurements-metadata`.
  - Ledes: the prototype's. The Metadata lede reuses `_METADATA_INTRO`, which links `metadata_namespace` (L2).

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/schema/test_rst_cell_helpers.py
def test_rst_cell_text_escapes_and_keeps_roles(): ...                # pins the current _rst_cell_text behaviour on a :math: + `|` desc
def test_rst_cell_block_dedents_multiline_desc(): ...                # multi-line desc stays a paragraph, not a definition list
def test_rst_table_output_is_unchanged(): ...                        # SIZE.rst_table() before == after (golden from main)

# tests/unit/docs/test_measurements_ref_extension.py
@pytest.mark.parametrize("docname, header", [
    ("outputs", ["Column", "Description", "Unit", "Operation", "Derived from", "Tier"]),
    ("quality_control", ["Column", "Description", "Unit", "Operation", "Derived from", "Stage"]),
    ("metadata", ["Column", "Description", "Group", "Written by", "REMBI module"]),
])
def test_table_columns_are_in_spec_order(reference, docname, header): ...
def test_table_class_names_survive_docutils(reference): ...          # each :class: value == directives.class_option(value) joined (H1)
def test_json_keys_equal_the_table_rows(reference): ...              # per page; same count, same headers
def test_json_never_closes_its_script(reference): ...                # no "</" inside the JSON payload (L6)
def test_rows_show_written_headers(reference): ...                   # "``QC_ICC_Metric``" in quality_control; "``QC_Metric``" absent
def test_operation_cell_links_to_the_api_page(reference): ...        # ":py:class:`MeasureSize <phenotypic.measure.MeasureSize>`" in outputs
def test_every_pattern_token_is_defined(reference): ...              # for every header, each <token> ∈ its JSON placeholders (H3)
def test_shared_notes_and_switches_are_on_the_page(reference): ...   # GridImage note, --metadata note, Bbox note, "Written only when ``include_XYZ=True``" in RST (H2)
def test_change_notes_render_on_the_page(reference): ...             # outputs RST has a Change notes section with SIZE's versionchanged; Size_* rows' note_id points at it (H2)
def test_bio_desc_and_image_are_on_the_page(reference): ...          # SIZE.AREA bio_desc text and "/_static/measurements/" image in outputs RST (M9)
def test_rembi_is_per_member(reference): ...                         # Metadata_Time row shows Biosample, not SpecimenPreparation (M3)
def test_derived_from_reads_size_family(reference): ...              # 16 rows across outputs+QC show "Size family"; JSON derives_from "SIZE"
def test_unit_display_covers_every_unit(ext): ...                    # every UNITS member → non-empty _unit_display (L4)
def test_descriptions_escape_rst_markup(reference): ...              # port of test_generated_tables_escape_rst_markup
def test_no_header_only_list_table(reference): ...                   # no list-table with only its header row, on any page (L11)
```

The `reference` fixture keeps its shape, `{docname: rst}` from `_build_pages`. The
docnames are now `index`, `outputs`, `quality_control` and `metadata`.

- [ ] **Step 2: Run** `uv run pytest tests/unit/schema/test_rst_cell_helpers.py tests/unit/docs/test_measurements_ref_extension.py -p no:cacheprovider -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Export the helpers.** `rst_table`'s output must stay byte-identical. Capture `SIZE.rst_table()` on `main` as the golden first.
- [ ] **Step 4: Implement `_build_table_page` and `_column_json`, and write the three pages from `_build_pages`.**
- [ ] **Step 5: Run the same tests.** Expected: PASS.
- [ ] **Step 6: Commit** `docs(measurements): generate the three column-table pages` (with the schema helper export).

### Task 4: Overview, cleanup, links and guides

**Files:**
- Modify: `docs/source/_extensions/measurements_ref.py` (`_build_overview_page`, `_overview_toctrees`, the cleanup lists, `_build_pages`). Delete the dead builders and helpers: `_operation_page`, `_build_shared_page`, `_build_metadata_page`, `_build_categories_page`, `_category_section`, `_class_section`, `_linked_class_heading`, `_section_label`, `_operation_label`, `_placeholder_block`, `_placeholder_sentence`, `_field_list`, `_OVERVIEW_INTRO`, `_CATEGORIES_INTRO`, and `_canonical_docnames`' docname strings (keep it, or its replacement, as the "documented" source for coverage) (L2).
- Create: `docs/source/measurements_ref/_overview_prose.md`. Run `git rm docs/source/measurements_ref/tier_system.md`.
- Modify: `docs/source/conf.py` (the `exclude_patterns` entry, plus registering Task 5's assets: append `"measurements-table.css"` to `html_css_files` and `("measurements-table.js", {"defer": "defer"})` to `html_js_files` at `:191-199`), `.gitignore`, and every file in spec §9, plus that section's comment and guide list (L1).

**Interfaces:**
- Produces:
  - `_HAND_WRITTEN_PAGES = frozenset({"_overview_prose.md"})`
  - `_GENERATED_ENTRIES = frozenset({"index.rst", "outputs.rst", "quality_control.rst", "metadata.rst"})`
  - `_RETIRED_ENTRIES` adds `measure`, `qc`, `models`, `correction`, `shared`, `categories`, `metadata` (the folder) and `tier_system.md`.
  - `_prose_include(block: str) -> list[str]` returns the `.. include::` lines for one prose block.

- [ ] **Step 1: Write the failing tests**

```python
def test_sidebar_is_exactly_the_four_pages(reference): ...           # one hidden toctree in index: "Overview <self>", outputs, quality_control, metadata
def test_tier_labels_are_in_the_generated_rst(reference):            # B1: labels in index.rst itself, not in the prose
    assert ".. _measurement-classification:" in reference["index"]
    assert re.search(r"\.\. _measurement-tiers:\n\n\.\. include:: _overview_prose\.md", reference["index"])
def test_prose_has_no_headings_or_labels(): ...                      # _overview_prose.md: no line starting "#", no "(…)=" (B1)
def test_every_prose_block_exists_and_is_included(reference): ...    # each block's start/end markers exist once; index includes each
def test_category_anchors_and_links(reference): ...                  # ".. _measurement-categories:", every member anchor, its desc verbatim, "outputs.html#category=StartingMetrics", count 8 (M4, L10)
def test_file_table_uses_tsv_names(reference): ...                   # ".tsv" for by_feature/by_category/<Model>; no ".csv" in that table (M5)
def test_overview_counts_match_the_rows(reference): ...
def test_setup_generates_the_new_pages_before_source_discovery(tmp_path, monkeypatch): ...   # rewrite of the old test (L2)
def test_rebuild_removes_retired_entries_and_keeps_the_prose(tmp_path, monkeypatch): ...
def test_no_file_references_a_retired_label_or_path(): ...           # docs/source (minus _build and generated pages) + src/: no "measurement-op-", "measurement-info-", "measurements_ref/tier_system", "measurements_ref/categories", "measurements_ref/shared", "measurements_ref/metadata/index", "measurements_ref/measure/"
```

Delete these tests, which pin the retired layout (L2):

- `test_one_page_per_table_producer_plus_the_section_pages`
- `test_sidebar_is_overview_block_then_one_captioned_group_per_stage`
- `test_only_the_overview_carries_toctrees`
- `test_setup_generates_pages_before_sphinx_source_discovery` (replaced above)
- `test_tier_page_is_tracked_and_carries_the_badge_anchors`
- `test_every_documented_schema_has_exactly_one_anchor`
- `test_schema_anchors_sit_on_the_owning_page`
- `test_shared_schemas_repeat_on_each_producer_page_without_an_anchor`
- `test_parameter_switched_schemas_say_which_parameter` (now covered by T3)
- `test_every_placeholder_on_a_page_is_defined_there`, `test_shared_page_defines_its_placeholders` and `test_texture_scale_placeholder_is_defined_with_its_default` (now covered by T3's token test; keep the texture default assertion there)
- `test_class_section_renders_the_change_note_above_the_table` (now T3's change-notes test)
- `test_a_schema_several_operations_declare_is_anchored_once_on_the_shared_page`
- `test_every_shared_page_section_comes_from_the_layout`
- `test_categories_page_has_one_section_per_category_with_verbatim_desc`
- `test_categories_page_lists_every_documented_member_once_with_its_type_badge`
- `test_every_category_row_links_to_a_real_schema_anchor`
- `test_every_badge_anchor_resolves_on_the_categories_page`
- `test_category_without_members_renders_a_sentence_not_an_empty_table` (its guard moves to T3's `test_no_header_only_list_table`, plus a "no members" sentence check here)
- `test_category_rows_show_the_written_header_not_the_enum_value`

Keep the others, and re-point them at the new pages where they read page text.

- [ ] **Step 2: Run** the file. Expected: the new tests FAIL.
- [ ] **Step 3: Write `_overview_prose.md`.** Condense `tier_system.md` into `tiers-intro`, `tiers-table` (beginning with the tier table) and `tiers-derived`, as the prototype's overview does. Write the `reading` and `units` blocks from the prototype. No headings, no labels.
- [ ] **Step 4: Implement the overview** in spec §7 order, then the cleanup lists, the `conf.py` exclude pattern and the `.gitignore`. Fix every link and guide in spec §9. In the root `CLAUDE.md`, "one page per table-producing measurer and analyzer … the page summary" becomes "three column tables … the docstring's first paragraph is the drawer summary".
- [ ] **Step 5: Run** `uv run pytest tests/unit/docs tests/unit/schema/test_rst_cell_helpers.py tests/unit/util/test_output_headers.py tests/unit/schema/test_no_metadata_literals.py -p no:cacheprovider -q`. Expected: PASS.
- [ ] **Step 6: Commit** with explicit paths, including the `git rm`: `docs(measurements): overview absorbs tiers and categories; retire operation pages`.

## Phase 3: browser

### Task 5: Enhancer JS and CSS

**Files:**
- Create: `docs/source/_static/measurements-table.js`, `docs/source/_static/measurements-table.css`. Only these two files. Task 4 registers them in `conf.py`, so this task shares no file with any other and runs in parallel.

**Interfaces:**
- Consumes: the markup contract only.
- Produces: the DOM hooks Task 6 drives:
  - `.pht-search`, `.pht-select`, `.pht-chip[aria-pressed]`;
  - `.pht-count`, `.pht-clear`, `.pht-copy`, `th[aria-sort]`;
  - `#pht-drawer.open`, `#pht-drawer .pht-drawer-title`;
  - rows with `id="col-…"`.

- [ ] **Step 1: Implement**, porting the prototype's behaviour:
  - **Data.** Build the rows from the DOM, joined to the JSON by header.
  - **Controls.** Add the controls from spec §8.2 per page. Read stages, groups and REMBI values from the JSON, never hard-coded.
  - **Drawer.** It clones the row's rendered description and `pht-extra`, the `pht-note` container for `note_id`, and the row's `<a>` elements for API links (L6). It never renders JSON as RST.
  - **Hash.** `#col-`, `#category=` and `#family=` work as spec §8.2 says. An unknown value is ignored silently, both on load and on `hashchange`.
  - **Clamping.** Clamp descriptions with CSS, and hide `pht-extra` in rows.
  - **Inert elsewhere.** If no `table.pht-coltable` exists, return immediately.
- [ ] **Step 2:** Run `node --check docs/source/_static/measurements-table.js`. Expected: exit 0, with no output.
- [ ] **Step 3: Commit** `docs(measurements): table enhancer and drawer`.

### Task 6: Build, read the HTML, e2e

**Files:**
- Create: `docs/superpowers/plans/2026-12-14-measurements-reference-tables/build_docs.sbatch`, modelled on `docs/superpowers/plans/2026-09-25-measurement-categories/build_docs_categories.sbatch`. It runs on `short` with 8 CPUs, 32G and 1:30:00, and writes to `docs/_build/measurements-tables`.
- Create: `tests/e2e/docs/__init__.py` and `tests/e2e/docs/test_measurements_tables.py`. The module skips unless both `PLAYWRIGHT=1` and `PHENOTYPIC_DOCS_HTML` are set (L7). It serves the tree with `http.server` from a fixture thread.

- [ ] **Step 1: Write the e2e tests**

```python
def test_rows_and_notes_present_without_js(...)          # JS-disabled context: per page, row count == JSON count; pht-extra and Change notes visible (Focus 3)
def test_search_filters_and_highlights(page)             # "lag" → count changes; <mark> present
def test_chip_and_select_combine(page)                   # Stage=Growth models AND Operation=LogGrowthModel
def test_row_opens_drawer_with_parameters(page)          # Size_Area → MeasureSize, angular_bins, default 360
def test_drawer_description_is_rendered(page)            # a :math: desc → no ":math:" text in the drawer (Focus 1)
def test_hash_opens_pattern_header(page)                 # quality_control.html#col-EdgeCorrection_NewVal-%3Ccolumn%3E; drawer shows <column> defined (Focus 2)
def test_family_link_crosses_pages(page)                 # QC row's "Size family" → outputs.html#family=SIZE, 14 rows, count line names the family
def test_category_link_filters_outputs(page)             # overview Starting Metrics → 8 rows
def test_bad_hash_is_ignored(page)                       # #category=bogus, #family=NOPE, #col-Nope → full table, no drawer, no console error (Focus 5)
def test_escape_closes_drawer_and_restores_focus(page)
def test_search_index_finds_headers()                    # searchindex.js has "size_area" and docname "measurements_ref/outputs" (Focus 4)
def test_api_badge_resolves_to_overview_tiers()          # api_reference/api/phenotypic.schema.SIZE.html badge href ends "measurements_ref/index.html#measurement-tiers" and the id exists there (B1)
```

- [ ] **Step 2: Submit the build.** Run `sbatch --parsable --export=ALL,WORKTREE=$PWD docs/superpowers/plans/2026-12-14-measurements-reference-tables/build_docs.sbatch`. Check that the id matches `^[0-9]+$`, and confirm the job started with `scontrol show job`. Expected: `sphinx-build exit: 0`. Any warning that names `measurements_ref`, an anchor from §7, `_overview_prose`, `myst.header`, or a file changed in Task 4 is a failure.
- [ ] **Step 3: Read the HTML** of the four pages, checking it against spec §7 and §8. Confirm the tier badge `href` on `api_reference/api/phenotypic.schema.SIZE.html` resolves. This is a hard gate.
- [ ] **Step 4: Run the e2e** with `PLAYWRIGHT=1 PHENOTYPIC_DOCS_HTML=docs/_build/measurements-tables uv run pytest tests/e2e/docs -p no:cacheprovider -q`. Expected: all PASS. A skip is reported as a skip, never as a pass.
- [ ] **Step 5: Commit** the sbatch and the e2e: `test(docs): e2e for the measurements tables`.

## Phase 4: gate

### Task 7: Regression (once)

- [ ] **Step 1:** Run the affected surface by importers in one job: `tests/unit/docs`, `tests/unit/schema`, `tests/unit/util/test_output_headers.py`, plus every test that imports `rst_table`, found with `grep -rl "rst_table\|_rst_cell_text\|_cell_block" tests`.
- [ ] **Step 2:** Run the full sharded unit regression once (the `run-phenotypic-test` skill, with the gate env synced with `--extra tune --extra topology`), and compare against `main` at `b84927738`. A new failure, re-run on its own first, is a blocker.
- [ ] **Step 3:** Run `uv run ruff check --fix` and `uv run mypy` on the changed Python files only.

## Execution (orchestration)

| Cluster | Tasks | Model | Gate after |
|---|---|---|---|
| A | T1 → T2 (same file, one agent; Keystone) | Opus | light: diff + focused tests |
| B | T3 → T4 (same file, one agent; Keystone + the anchor Seam) | Opus | light, then deep `implementation-test-reviewer` over A+B: anchors (B1), class names (H1), notes (H2), links, CLAUDE.md wording |
| C | T5 (in parallel with A and B; it touches only its two new files) | Opus | review against the prototype and §8, including a jsdom run on a contract fixture |
| D | T6 + T7 | the orchestrator runs the Slurm jobs; one agent writes the e2e | final whole-branch review, then simplify, then a focused re-run |

Each reviewer writes its report to
`docs/superpowers/reports/2026-12-14-measurements-reference-tables/<what-it-reviewed>.md`.
