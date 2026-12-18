# Spec and plan review: measurements reference as column tables

**Reviewed:** `docs/superpowers/specs/2026-12-14-measurements-reference-tables/design.md`,
`docs/superpowers/plans/2026-12-14-measurements-reference-tables/plan.md`, against the
worktree at `b84927738` plus uncommitted docs work. **Date:** 2026-12-15. **Mode:**
read-only. No `sphinx-build` was run. The feasibility conclusions below come from reading
the installed sources (docutils 0.21.2, Sphinx 8.2.3, myst-parser 4.0.1,
pydata-sphinx-theme 0.16.1, sphinx-design) and from a docutils-only parse of a two-file
fixture in the scratchpad. Counts come from running the extension's own helpers
(`_operation_pages`, `_written_headers`, `_shared_layout`, `_owners`) under `uv run`.

D1–D8 are settled and are not re-argued here.

---

## Section 1: Design forks / open questions for the user

1. **Confirm the "Derived from" link target (spec §3 non-goals, which marks it "Proposed in
   the prototype; not yet confirmed by the user").** This is the spec's own open item,
   repeated here so it is not lost. It is not a new finding.
   - **(a) Link to the family (as specified).** "Derived from: Size" on the 14 growth-model
     columns and the 2 edge-correction columns opens Measurement outputs filtered to the
     Size family. It is cheap and already in the plan. The cost is that the claim is
     schema-level: `derives_from="SIZE"` is declared on the growth-model enums
     (`schema/_analysis/_models/_linear_lag_model.py:35-42` and its siblings), but a model can
     be fitted on any column (`on=`). A reader who fitted on an intensity column sees "Size".
   - **(b) Show the family as plain text, with no link or filter.** This avoids implying
     "these are the inputs". It loses the navigation that D6 asked for.
   - **Recommendation: (a)**, with the cell or drawer saying "Size family" rather than
     "Size", so it reads as a family and not as the fitted column. This choice does not
     block starting T1–T2. It changes only one cell's behaviour in T3/T5. If the user has
     already confirmed this, there are no forks.

The spec's §11 "Calls I made" (Curation stage, Identity stage, ModelMetrics under Growth
models, no redirects, hash state, `col-` anchors) are already addressed to the user. I
found nothing in the code against any of them, so I do not raise them again. One
exception is the "only cross-page state" wording of call 6, which turns out to be
technically false. It is a fixable defect, not a fork: see M2.

---

## Section 2: Defects to fix before execution

Counts: **1 blocker, 3 high, 9 medium, 11 low.**

### Blocker

**B1. MyST `(label)=` targets inside a `:parser: myst_parser.sphinx_` include never become
Sphinx labels. The tier badges across the API reference and the docs would all break.**

- Evidence: docutils' `Include.run`
  (`.venv/.../docutils/parsers/rst/directives/misc.py:201-210`) parses a `:parser:` include
  into a separate dummy document (`utils.new_document(path, settings)`) and returns only
  `document.children`. MyST registers a `(label)=` with
  `self.document.note_explicit_target(...)`
  (`myst_parser/mdit_to_docutils/base.py:1491-1498`). That registration goes on the dummy
  document, so the including document's `nametypes`/`nameids` never contain the label.
  Sphinx's `StandardDomain.process_doc` (`sphinx/domains/std.py:936-965`) builds `labels`
  only from `document.nametypes`. Badges are `:bdg-ref-*:` roles with `reftype: "any"`
  (`sphinx_design/badges_buttons.py`), which resolve only through those std-domain labels.
- Reproduced with docutils alone: an RST file includes a fragment containing
  `(measurement-tiers)=` via `:parser: myst_parser.docutils_` plus
  `:start-after:`/`:end-before:`. The fragment parses, the `<target ids="measurement-tiers">`
  node appears in the tree, and the main document's `nametypes` are
  `{'title': False}`: the label is absent. A `measurement-tiers`_ reference in the same
  file stayed unresolved.
- Two side effects of the same mechanism:
  - A MyST heading in a fragment becomes a `section` appended to whatever RST section is
    open at the include. An included "Tiers" placed after the RST "Where tables are
    written" heading nests under it.
  - A fragment that opens at `##` emits `Document headings start at H2, not H1
    [myst.header]`. Task 6 would count that warning as a failure.
- Plan exposure:
  - The Task 4 test only greps the `.md` text for `(measurement-tiers)=`, so it passes.
    The failure would first surface in the Task 6 build, after T1–T5 are done.
  - Spec §7.6 and §9 (API badges) and plan Global Constraints (anchors must resolve) are all
    unmet.
- Fix (pick one and write it into spec §7 and plan Task 4):
  - **(i)** Generate the Overview as `index.md` (MyST). Pull the prose in with MyST's own
    `{include}`, which renders into the *same* document through `nested_render_text` and
    supports `start-after`/`end-before`/`heading-offset`
    (`myst_parser/mocking.py:344, 434-514`). Wrap the generated RST parts (cards,
    list-tables) in ```` ```{eval-rst} ```` blocks. Then labels and heading levels behave.
  - **(ii)** Keep `index.rst`, but keep every heading and every label in the generated
    RST. The fragments hold body prose only. Split the tiers prose around the table so that
    `.. _measurement-tiers:` (an RST label in the main document) sits immediately before the
    include that starts with the tier table. Docutils' `PropagateTargets` then attaches it
    to the first returned node. The badges carry explicit titles, so a label on a table
    needs no caption.
  - Either way, change the Task 4 test to assert the label in the *generated* page source,
    and add a Task 6 check: the `api_reference/api/phenotypic.schema.SIZE.html` badge `href`
    resolves (Step 3 already says this; make it a hard gate). Recommendation: (ii) is the
    smaller change to the current generator.

### High

**H1. The markup contract's modifier classes do not survive docutils, so the JS, CSS and
e2e selectors would never match.**

- Evidence: list-table `:class:` goes through `directives.class_option`, which calls
  `nodes.make_id` on each name. Checked: `class_option('pht-coltable
  pht-coltable--quality_control pht-coltable--outputs')` returns
  `['pht-coltable', 'pht-coltable-quality-control', 'pht-coltable-outputs']`. The doubled
  `--` collapses, and `_` becomes `-`.
- What does work: the class *does* reach `<table>`. Docutils puts it on `table_node`
  (`directives/tables.py:150`), and pydata's `visit_table`
  (`pydata_sphinx_theme/translator.py:34-64`) passes the node to `starttag`, which merges
  `node['classes']`. pydata wraps the table in `div.pst-scrollable-table-container`.
- Fix: in the plan's markup contract, use `pht-coltable pht-coltable-{outputs|quality-control|metadata}`,
  or have the JS key off only `pht-coltable` and read the table key from the JSON
  `"table"` field. Add a T3 unit test that the emitted class string is a fixed point of
  `class_option`.

**H2. Change notes and shared-column notes are not rendered anywhere on the new pages.**

- Change notes:
  - The spec puts `change_note()` only in the drawer (§8.3), and the plan carries it only
    as a JSON string (`ColumnJSON.change_note`). The notes are RST:
    `SIZE.change_note()` is two `.. versionchanged::` directives with a simple-table
    rename map and `:class:` roles. INTENSITY, SHAPE and TEXTURE carry one too.
  - JSON is not processed by docutils, so the drawer would show raw RST. The no-JS page
    and the search index lose the notes entirely.
  - Today they render on the operation pages via `_class_section`
    (`measurements_ref.py:204-206`).
- Shared-column notes:
  - The `_SharedEntry.note` strings and section intros (`measurements_ref.py:75-112`) have
    no field at all in `ColumnJSON`. They say: `GRID` is "written on rows from a `GridImage`
    only", `METADATA_MATCH` is "written only when a run is given `--metadata`", `CURATION`
    says where it is written, and the `rows` intro says the pipeline adds the ten `Bbox_*`
    columns to every row whether or not `MeasureBounds` is in the pipeline.
  - The new table shows `Bbox_*` with Operation = `MeasureBounds`, which implies the
    opposite of that last point.
- Knock-on: `explanation/measurement_metrics_biological_meaning.md:17` sends readers to
  "the rename table on the SIZE reference". Spec §9 re-points it to
  `measurements_ref/outputs`, which would have no rename table.
- This conflicts with the spec §3 anti-goal (change notes listed by name).
- Fix:
  - Render change notes on the table page, for example a "Change notes" section after the
    table with one collapsed block per schema (`.. dropdown::` or a `.. container::` with
    id `note-<Schema>`). The drawer clones the rendered node, the same way Review Focus 1
    handles descriptions.
  - Add `note` to `ColumnJSON` and render it in the row: a second paragraph in the
    Description cell, or the Operation cell wording.
  - Re-point line 17 to the SIZE API page (`{class}` `phenotypic.schema.SIZE`). Its
    docstring carries the note via `append_change_note` (`_measure/_size.py:147`).

**H3. Placeholder definitions for the shared stage columns come from the group base, which
the plan never reads.**

- Evidence: `ExpectedVsDetectedCount.output_header_placeholders() == {}` (and so for every
  concrete QC check). `<name>` is defined only on `QualityCheck`
  (`analysis/abc_/_quality_check.py:422`) and `<metric>` on `ModelFitter`. Today's
  generator reads them from `group.base` (`_stage_sections`, `measurements_ref.py:391`).
- The plan takes placeholders from `_OperationRecord` (`cls.output_header_placeholders()`).
  The rows `QC_<name>_Flag/Metric/Status` and `ModelMetrics_<metric>_*` would therefore
  carry no definition.
- The new test `any(recs[n].placeholders …)` passes regardless (Texture and the models
  have some). The retired `test_shared_page_defines_its_placeholders` was the guard.
- Fix: column placeholders = every `<token>` in the header, defined from the union of the
  producer's and its group base's `output_header_placeholders()`. Add a T3 test: every
  `<token>` in any row header has a definition in that row's JSON.

### Medium

**M1. `_SharedSection` carries no key and no group, so "place by `_SHARED_SECTIONS` key,
never by caption" cannot be done through the interfaces the plan lists as existing.**

- Evidence: `_SharedSection(heading, intro, entries)` (`measurements_ref.py:302-306`).
  `_stage_sections` builds the heading from `group.noun` (`:393`). The prototype keyed its
  placement by heading strings (`template.html:224-225`, `PLACE`).
- Fix: add `key: str` and `group_slug: str | None` to `_SharedSection`, set them in
  `_shared_layout`/`_stage_sections`, and key `_PLACEMENT` on them. Say so in the T1
  "Consumes" list.

**M2. The Derived-from jump is wrong in two ways.**

- **Count.** Search, as specified, matches header, label *and* description
  (spec §8.2). `Size_` therefore matches **16** output rows, not 14: `Shape_MeanBoundaryDist`
  and `Shape_MedianBoundaryDist` mention `Size_…` in their `desc`. Spec §8.1 ("14 rows")
  and the T6 e2e (`count == 14`) disagree with the spec's own search rule.
- **Cross-page state.** The jump is cross-page from the QC page (the 2 `EdgeCorrection_*`
  rows), but the hash contract defines only `#category=` and `#col-`. Spec §8.2 says
  the category hash is "the only cross-page state", which this contradicts.
- Fix:
  - Make it a family filter, not a search: `#family=SIZE`, matching rows whose schema's
    `metric_family()` equals the target, or whose header starts with `Size_`. Show it in
    the count line, as the category filter is.
  - Add `#family=` to the markup contract and T5, and amend spec §8.2's sentence. The e2e
    `== 14` then holds.

**M3. The REMBI module must be per member, not per schema.**

- Spec §8.1 says "**REMBI module** is the schema's `rembi_module()`". `CULTURE.rembi_module()`
  is SpecimenPreparation, but `Metadata_Time`, `Metadata_TimeUnit`, `Metadata_Timepoint` and
  `Metadata_FrameIndex` override it to Biosample (`Entry(rembi_module=…)`, resolved by
  `member.resolved_rembi_module`, `_measurement_info.py:670-678`). 4 of 70 rows would be
  wrong.
- Fix: use `member.resolved_rembi_module` in spec §8.1 and in T3's "Consumes" list.

**M4. Per-operation output facts, and category descriptions, are dropped.**

- Today every operation page states "One row per" and "Written to" (`_group_facts`,
  `measurements_ref.py:488-533`). Some of these facts appear nowhere else:
  - `EdgeCorrector`: "the frame `analyze()` returns only; a CLI run does not write it to a
    file";
  - growth models: written to `deliverables/<name>` only "when it is the pipeline's
    model".
- The spec's operation view (§8.3) has summary, group, API link, parameters and columns,
  but no output facts. The Categories page also prints each `category.desc` verbatim
  (`:832`). Spec §7.7 lists the column count, the output file and a link, but not the desc.
- Fix:
  - Add `facts: [[label, text]]` to `OperationJSON` from `_group_facts`, and show it in the
    operation view.
  - Add `category.desc` to each §7.7 category line.

**M5. The "kept as is" file table is stale, because the outputs are TSV.**

- `_build_overview_page` (`measurements_ref.py:699-711`) and `_category_section` (`:834`)
  say `measurements_by_feature/<Operation>.csv`, `measurements_by_category/<Category>.csv`
  and `<Model>.csv`. The writers and the README generator say `.tsv`:
  - `_cli/_cli_readme_generator.py:117-118, 295`;
  - `_cli/CLAUDE.md:1944-1945`;
  - analysis tables at `sdk_/_io_constants.py:563`.
- Spec §7.5 keeps the table "as is", and §7.7 prints "its output file".
- Fix: amend §7.5/§7.7 to the `.tsv` names, built from the `phenotypic.sdk_` constants and
  `TSV_SUFFIX`, not literals. The table's `:doc:` link to `categories/index` (`:704`) must
  also go.

**M6. Description escaping would import private schema helpers, against the repo's import
rule.**

- Task 3 says "Description cells reuse whatever `rst_table` uses to escape". That is
  `_rst_cell_text` and `_cell_block` in `schema/_base/_measurement_info.py:191-222`, which
  are private and not exported.
- `src/phenotypic/schema/CLAUDE.md`, "Importing schema classes", binds docs extensions.
  It allows private helpers only in tests that pin them.
- Fix: export a public helper (e.g. `rst_cell_text`, with the dedent/indent of
  `_cell_block`) from `phenotypic.schema`, and say in the plan that this is a code change,
  not a schema-content change. Without `_cell_block`, multi-line `desc` strings turn into
  definition lists (see its docstring).

**M7. `_param_rows` would mislabel defaults and types.**

- The rule "`default` is `repr(default)`, or `"required"` when there is none" reads the
  JSON schema. Fields with `default_factory` have no `default` there:
  - `unmatched_groups` on all 8 QC checks;
  - `center_detector` on `MeasureOrientationZones`/`MeasureSymZones`.
  Both would read "required", though neither is (`required` in the schema lists only `on`
  and `groupby` where relevant).
- Types the plan's rule does not cover:
  - `metadata` (`ExpectedVsDetectedCount`, `GridOccupancy`) uses `oneOf`, not
    `anyOf`/`type`;
  - `s0_prior` (the two linear-lag models) has no `type` at all.
- Fix: required = `cls.model_fields[n].is_required()`; default =
  `field.get_default(call_default_factory=True)`. Type falls back through
  `type` → `anyOf` → `oneOf` → `enum` → `"any"`. Pin `unmatched_groups` in a T2 test.

**M8. Prose in JSON other than parameters carries RST markup.**

- Task 2 strips roles only from parameter descriptions. Other JSON prose also carries RST:
  - op summaries: ICC, MaxModifiedZScore, RelativeMAD, ReplicateAgreement and
    TukeyOutlierFraction contain ``` ``groupby`` ``` / ``` ``(group, time)`` ```;
  - every placeholder definition contains ``` ``code`` ```;
  - `bio_desc` is RST-capable.
- The drawer would show the backticks.
- Fix: send all JSON prose through one converter (escape, then turn ``` ``x`` ``` into
  `<code>`), or render it into the page and clone it (see M9).

**M9. `bio_desc` and member images leave the no-JS page and the search index.**

- Today `rst_table` adds Biology and Image columns when any member sets them
  (`_measurement_info.py:258-293`), so `SIZE.AREA`'s `bio_desc` and `shape/area.png`, and
  `LINEAR_LAG_MODEL` `v`/`s0`'s `bio_desc`, are in the HTML and in `searchindex.js`.
- The new design keeps them only in JSON. On top of that, the JSON `image` is a path
  relative to `_assets/measurements/`, so the JS must build a URL relative to the page's
  content root (`document.documentElement.dataset.content_root`). The plan does not say so.
- Fix: render both inside the Description cell, in a `.. container:: pht-extra` holding
  the `bio_desc` paragraph and `.. image:: /_static/measurements/<img>`. The JS hides it in
  the row and clones it into the drawer. Sphinx then resolves the image path, and search
  keeps the text.

### Low

**L1. Stale references that spec §9 and plan Task 4 miss:**

- `docs/source/index.rst:65-66`: the card says "organized by the operation that writes it".
- `docs/source/_templates/navbar-nav.html:72-74`: a comment lists the retired pages.
- `src/phenotypic/schema/CLAUDE.md`: more than the "tier_system and categories paths" spec
  §9 names. Also `:27-31` (the sidebar groups), `:181-183`, `:206`, `:213-214`
  (`_CATEGORIES_INTRO`, which is deleted), `:240-241`, `:372-373` ("printed under
  Placeholders on the operation's page") and `:390-391` ("a page in the Measurements
  reference").
- src comments: `schema/_base/_categories.py:90`; `_measurement_info.py:70`, `:556`,
  `:712` and `:775-780` (the reference no longer calls `rst_table`);
  `_base/_change_notes.py:4`.
- `tests/unit/util/test_output_headers.py:1-7` (docstring).

**L2. The test bookkeeping in Task 4 is incomplete.**

- The tests to delete, or rewrite as new tests, should include
  `test_category_rows_show_the_written_header_not_the_enum_value`, which calls
  `_category_section` (deleted). The same goes for
  `test_class_section_renders_the_change_note_above_the_table`, which keeps a dead
  `_class_section` alive. Replace it with a test of the H2 rendering.
- `test_setup_generates_pages_before_sphinx_source_discovery` asserts the old page paths.
- The `prose` fixture used by `test_badge_and_category_anchors_resolve_on_the_overview` is
  never defined.
- List the helpers that become dead along with the four builders:
  - `_class_section`, `_linked_class_heading`, `_section_label`, `_operation_label`,
    `_placeholder_block`, `_placeholder_sentence`, `_field_list`;
  - `_OVERVIEW_INTRO`, `_METADATA_INTRO` (reuse it as the Metadata lede, since it links
    `metadata_namespace`), `_CATEGORIES_INTRO`;
  - `_canonical_docnames`' docname strings.

**L3. `_written_headers` has no entry for 7 members:** `Object_Label`, the 4 `Grid_*`,
`QC_MetadataOnly` and `Curation_Category` (shared-only entries have `header_for=None`,
`measurements_ref.py:431-433`). It also has none for the metadata rows. State the
`member.value` fallback in T1.

**L4. `UNIT_DISPLAY` is a hand-maintained duplicate of `UNITS.symbol`.**

- The prototype map (`template.html:216`) differs from the schema's own symbols:
  `of input / time` against `input unit/time`, and `unitless` against `''`. A new `UNITS`
  member would go silently unmapped.
- Fix: derive the display from `.symbol`, with overrides only for the two empty symbols
  (`unitless`, `not_a_quantity`), and test that every `UNITS` member has a non-empty
  display.

**L5. "Derived from" display uses `.title()` on a class token.**

`"SIZE".title()` works, but a multi-word token would render `Linear_Lag_Model`. Use
`getattr(phenotypic.schema, token).metric_family()`.

**L6. JSON and URL hygiene in the raw block.**

- Escape `</` as `<\/` in the JSON, so a description can never close the `<script>`.
- `schema_url`/`api_url` would be hand-built relative paths. The drawer can instead clone
  the Sphinx-resolved `<a>` from the Operation cell.

**L7. e2e gating differs between spec and plan.**

Spec §12 gates on `PLAYWRIGHT=1`. The plan gates on `PHENOTYPIC_DOCS_HTML`, and the gate in
`tests/e2e/gui/conftest.py` does not cover a sibling `tests/e2e/docs/`. Require both
variables.

**L8. The Operation value for stage-shared rows is under-specified.**

- Spec §8.1 says the cell lists "every producer that writes the column". Plan T3 says "or
  the shared section's wording".
- Define it: for `QUALITY_CHECK`/`MODEL_METRICS`, `operations` is every producer that lists
  the schema in `shared_infos`. The cell shows the wording ("Every quality check"), and the
  Operation select still matches those rows.

**L9. Interface loose ends.**

- `_OperationRecord.group` does not say slug or caption.
- `_ColumnRow.stage` doubles as the metadata group while `ColumnJSON` has both `stage` and
  `group`.
- `TABLES`/`TABLE_TITLES`/`STAGES`/`UNIT_DISPLAY` break the module's `_`-private naming.

**L10. The overview's category link must be a raw relative URL.**

`` `…<outputs.html#category=StartingMetrics>`_ ``, because `:doc:` cannot carry a fragment.
This is correct for the `html` builder only. Note it in T4.

**L11. Keep a guard against header-only list-tables.**

A header-only list-table is a docutils ERROR, and the build still exits 0. The retired
`test_category_without_members_renders_a_sentence_not_an_empty_table` guarded that. The
"Where the columns come from" table and the per-stage counts need the same guard (an empty
stage must not emit a table).

---

## Section 3: Claims verified correct

- **Row counts.** 265 / 38 / 70 = 373.
  - Outputs: measure 235 + models 18 + `MODEL_METRICS` 7 + `OBJECT` 1 + `GRID` 4.
  - QC: qc 31 + `QUALITY_CHECK` 3 + correction 2 + `METADATA_MATCH` 1 + `CURATION` 1.
  - Metadata: IMAGE 4 + 8 tag schemas 66.
  - All 373 headers are unique, and none contains a space, `%`, `#`, `?` or `&`.
- **Operations.** 24 operations in four groups (12 / 8 / 3 / 1).
- **Derived from.** 16 `derives_from` columns, all `"SIZE"`: 14 growth-model and 2
  edge-correction. 14 `Size_` headers.
- **Starting Metrics.** It has 8 members, all in the `measure` group, so filtering only
  Measurement outputs by category is complete.
- **Placement examples in Task 1.** All map as the spec says: `Size_Area`,
  `Bbox_CenterRR` (declared by `MeasureBounds`), `ModelMetrics_<metric>_R2`,
  `Object_Label`, `Grid_RowNum`, `QC_<name>_Flag`, `EdgeCorrection_NewVal-<column>`,
  `Curation_Category`, `QC_MetadataOnly`, `Metadata_ImageName`/IMAGE.
- **Shared sections.** The `_GROUP_SPECS` slugs and the `_SHARED_SECTIONS`/`_SHARED_ONLY`
  keys are at `measurements_ref.py:72-121` as cited. At 0.21.1 the `several` section is
  empty.
- **T2 values.**
  - `MeasureSize`: summary "Measure the key size magnitudes of each detected colony.",
    `angular_bins` integer default 360, API path `phenotypic.measure.MeasureSize`.
  - Switches: MeasureColor (`include_XYZ`, `include_xy`) and MeasureOrientationZones
    (`include_diagnostics`).
  - Placeholders on MeasureTexture (`<x>`, `<direction>`), the three models (`<metric>`)
    and EdgeCorrector (`<column>`).
- **File and line references.**
  - `_ANCHOR_TIERS`/`_ANCHOR_PAGE` at `_measurement_info.py:42-43`, with the comment at
    `:39`.
  - Navbar link at `navbar-nav.html:75-76`.
  - `conf.py:148-154` (`exclude_patterns`) and `:191-199` (`html_css_files`,
    `html_js_files`).
  - `.gitignore:74-80`.
  - `index.rst` has 2 links (`:71`, `:127`).
  - The inbound links in `rembi_metadata.md` (`:103`, `:121`) and
    `measurement_metrics_biological_meaning.md` (`:9`, `:17`).
  - The prototype extractor's `plain()` at `tools/extract_columns.py:8-14`.
- **No hidden inbound links.** No other code or doc links to `measurement-op-*` /
  `measurement-info-*` or per-operation paths. The CLI README generator and the GUI link
  only to the docs root (`_cli_readme_generator.py:473`, `_gui/shell/_home.py:140`).
- **Every test the plan names for deletion exists** in
  `tests/unit/docs/test_measurements_ref_extension.py`.
- **Sphinx behaviour.**
  - **Search index.** List-table cell text is indexed (`WordCollector` collects
    `nodes.Text`), while `<script>…</script>` inside `raw:: html` is stripped before
    indexing (`sphinx/search/__init__.py:232-251`). `Size_Area` tokenizes to the single
    word `size_area`, and `-W`-free builds find it.
  - **`exclude_patterns`.** Excluding `measurements_ref/_*.md` does not break an
    `include`. Exclusion affects source discovery only, and the include reads the file
    directly and records it as a dependency (`misc.py:89-101`).
  - **MyST include options.** `myst_parser.sphinx_` exists as the documented `:parser:`
    alias (`myst_parser/sphinx_.py`), and `:start-after:`/`:end-before:` are applied before
    parsing (`misc.py:117-132`). Only label registration fails (B1).
  - **`:class:` placement.** `:class:` on a list-table does land on `<table>` in pydata
    0.16.1 (H1 covers the name mangling).
- **e2e tooling.** `tests/e2e` is outside `testpaths`, so the CI shard-manifest guard does
  not apply to a new `tests/e2e/docs/`. `pytest-playwright` and Chromium are installed
  in the dev group and cache.
