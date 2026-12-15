# Implementation and test review: clusters A and B (Tasks 1–4)

**Reviewed:** `git diff 9ed84494e..HEAD` over the extension, `src/phenotypic/schema`,
the tests, the links and guides (commits c23b8376a, 9ba3f41fe, 327eeea82, a153b08e8;
b0e4d41a0's JS/CSS out of scope). **Against:** spec §5–§10, plan Tasks 1–4, Global
Constraints, Markup contract, and `spec-plan-review.md`. **Date:** 2026-12-15.
**Mode:** read-only. No file in the worktree was edited.

**Evidence gathered**

- Focused tests: `tests/unit/docs/test_measurements_ref_extension.py`,
  `tests/unit/schema/test_rst_cell_helpers.py`, `tests/unit/schema/test_rst_rendering.py`,
  `tests/unit/util/test_output_headers.py`: **180 passed**. All of `tests/unit/schema` plus
  the two other `schema.__all__` iterators (`test_metric_token.py`,
  `test_metadata_cluster_order.py`): **771 passed**. `ruff check` on the changed Python:
  clean.
- The four pages were generated into the scratchpad from HEAD, and today's pages from the
  `b84927738` extension (29 files), for the info-loss comparison.
- **B1 docutils probe** (no Sphinx). The generated Tiers section was parsed with its real
  `_overview_prose.md` includes. Result: `measurement-tiers` and
  `measurement-classification` are in `document.nametypes`, `doc.ids["measurement-tiers"]`
  is a `table` node, and `measurement-classification` is the `section`. The fix works.
  Sphinx 8.2.3 resolves an explicit-title `:ref:`/`:bdg-ref-*:` through `anonlabels`
  (`sphinx/domains/std.py:1070-1074`), and sphinx-design sets `refexplicit`
  (`badges_buttons.py:121`), so a label on a caption-less table resolves.
- **Mutation tests.** 8 mutants of the extension were each loaded by a copy of the test
  file in the scratchpad. 4 real mutants survived (see M-2, M-3, M-5, L-2, L-3); the other
  mutants were equivalent.
- The docs build `33091896` (`meas-tables-docs`) was still writing HTML when this report
  was written. Its warnings file had **no** warning naming `measurements_ref`,
  `_overview_prose`, a §7 anchor, `myst.header` or `pht-` at the end of the read phase. I
  did not read built HTML. That check stays with Task 6.

**Counts: 0 blocker, 0 high, 6 medium, 13 low.**

---

## Design questions for the user

1. **Spec §3 and §8.4 disagree, and the implementation follows §8.4.**
   - §3's anti-goal names "header placeholders" and "per-operation output facts", and says
     "Anything that is in the HTML and search today stays in the HTML and search, not
     only in JSON".
   - §8.4 says "The parameter tables and the placeholder definitions live only in the
     drawer".
   - The plan's Global Constraint lists only change notes, shared notes, switches,
     `bio_desc` and images.

   The result is that four kinds of content the old pages had in HTML and search are now
   JSON-only (finding M-1):
   - operation summaries;
   - output facts, including "EdgeCorrector: a CLI run does not write it to a file" and "a
     model's table is written only when it is the pipeline's model";
   - the definitions of the producers' own placeholders (`<metric>` on `LogGrowthModel_*`,
     `<column>`, `<x>` with its `scale05` default, `<direction>`);
   - per-column category membership.

   Options:
   - **(a) Make them page content.** Add a generated **Operations** section after Change
     notes on each table page. It holds one `.. container:: pht-op` per operation, with
     the target `.. _pht-op-<name>:`, holding the summary, facts and placeholder
     definitions as RST. The drawer clones it, the same way it clones `pht-note`. Then
     drop `summary`, `facts` and `placeholders` from the JSON. That also retires most of
     `_json_prose`'s job (L-5). Category membership could go in each row's `pht-extra`
     ("Categories: Starting Metrics").
   - **(b) Accept JSON-only for these four**, and amend §3 to say so explicitly.

   **Recommendation: (a).** It is about 40 lines in `_build_table_page`, and it removes a
   class of bugs (RST-in-JSON) rather than patching it.

---

## Medium

### M-1. Operation summaries, output facts, producer placeholder definitions and per-column categories are JSON-only

- **Evidence.**
  - `_operation_json` (`docs/source/_extensions/measurements_ref.py:1042-1050`) is the only
    place `summary` and `facts` are emitted.
  - The producers' placeholder definitions reach only `_column_json["placeholders"]`
    (`:1018-1034`).
  - Categories reach only `_column_json["categories"]` (`:1032`).
  - Today's `b84927738` pages had all four in HTML:
    - each operation page's summary, "One row per", "Written to" and a **Placeholders**
      rubric (e.g. `models/LogGrowthModel.rst`, `correction/EdgeCorrector.rst`);
    - the Overview's "Operations" summary table;
    - a Categories column of badges in every operation table;
    - the per-category member lists on `categories/index.rst`.
  - Only the stage-shared rows keep their placeholder definitions in HTML, via the
    `_stage_sections` note (`:336-341`).
- **Impact.**
  - A no-JS reader cannot learn that `EdgeCorrector`'s columns are never in a CLI output
    file.
  - A no-JS reader cannot learn what `<x>` means in `Texture_Contrast-<x>-<direction>`.
  - Site search no longer finds an operation summary, or "Starting Metrics" against a
    column.
- **Fix.** See design question 1. For option (a), add after `_change_notes` in
  `_build_table_page`:

  ```python
  def _operation_sections(names, ops):
      out = [*_heading("Operations", "-")]
      for name in names:
          rec = ops[name]
          out += [f".. _pht-op-{name.lower()}:", "", ".. container:: pht-op", "",
                  f"   **{name}** (:py:class:`{name} <{rec.api}>`). {_summary_rst}", ""]
          out += [f"   - **{label}:** {text_rst}" for label, text_rst in rec.facts_rst]
          out += [f"   - ``{tok}``: {definition}" for tok, definition in rec.placeholders.items()]
          out.append("")
      return out
  ```

  Keep the facts as raw RST in the record, and convert them only for the JSON if you keep
  any.

### M-2. False green: body-cell order is untested past the header row (D8)

- **Evidence.** `test_table_columns_are_in_spec_order`
  (`tests/unit/docs/test_measurements_ref_extension.py:886-900`) checks the header row and
  each row's cell **count**. No test reads the Unit cell (`[2]`) or the Tier/Stage cell
  (`[5]`) of an output or QC row.
- **Mutant `m1`.** `_body_cells` (`measurements_ref.py:996`) returns
  `[last, operation, derived, unit]`, swapping Unit with Tier. All **89/89** tests pass.
- **Impact.** The user's D8 decision (Column · Description · Unit first) can regress
  silently, with a Tier badge under "Unit".
- **Fix.** Add a test that derives every body cell independently of `_body_cells`:

  ```python
  def test_body_cells_hold_their_columns(reference, rows):
      for docname, table in (("outputs", "outputs"), ("quality_control", "quality-control")):
          for row in (r for r in rows if r.table == table):
              cells = _page_row(reference[docname], row.header)
              unit = row.member.unit
              assert cells[2] == (unit.symbol or {"unitless": "unitless"}.get(unit.value, "—"))
              assert cells[5] == (row.member.use_badge if table == "outputs" else row.stage)
  ```

### M-3. False green: the switch sentence is checked on the page, not on its rows

- **Evidence.** `test_shared_notes_and_switches_are_on_the_page` (`:1028-1030`) asserts that
  `"Written only when ``include_XYZ=True``."` occurs anywhere in `outputs`.
- **Mutant `m2`.** `_row_extras` (`measurements_ref.py:948-951`) puts every switch of a
  row's operations on every row of those operations. That labels all of `MeasureColor`'s
  always-written `ColorLab_*`/`ColorHSV_*` columns "Written only when
  ``include_XYZ=True``". All **89/89** pass.
- **Impact.** The reader would be told that default columns are optional.
- **Fix.** Assert per row:

  ```python
  def test_switch_sentence_is_on_exactly_the_switched_rows(ext, reference, rows, records):
      for row in (r for r in rows if r.table != "metadata"):
          switched = {records[n].switches[row.info] for n in row.operations if row.info in records[n].switches}
          cell = _page_row(reference[ext._TABLE_DOCNAMES[row.table]], row.header)[1]
          assert {m for m in re.findall(r"Written only when ``(\w+)=True``", cell)} == switched, row.header
      assert any(...)  # at least ColorXYZ, Colorxy and ORIENTATION_ZONE_DIAGNOSTIC rows are switched
  ```

### M-4. The B1 fix has no always-on guard

- **Evidence.** `test_tier_labels_are_in_the_generated_rst` (`:194-202`) checks text order
  in `index.rst`. Whether docutils' `PropagateTargets` actually lands
  `measurement-tiers` on the MyST table, and whether the label reaches `nametypes`, is
  checked only by the Task 6 e2e. That e2e is gated on `PLAYWRIGHT=1` and a built tree,
  so CI skips it. The CI docs build has no `-W`, and `schema/CLAUDE.md:205-208` notes that
  a broken badge anchor then "would ship as a dead link". It would ship on every API page
  and every table row at once.
- **The property holds today** (probe in the header).
- **Impact.** A MyST or docutils upgrade that changes how a `:parser:` include returns
  nodes (a leading comment or wrapper node, say) would silently unlabel the tier table.
- **Fix.** Add a docutils-only unit test (about 1 s, no Sphinx). Parse the Tiers slice of
  the generated `index.rst` with `:parser: myst_parser.docutils_`, using the real prose
  file. The prose's `{doc}` roles need the MyST docutils settings, or substitute them as
  the probe did. Then assert:

  ```python
  doc = docutils.core.publish_doctree(tiers_rst, source_path=str(_REF_ROOT / "index.rst"),
                                      settings_overrides={"report_level": 4})
  assert doc.nametypes.get("measurement-tiers") is True
  assert type(doc.ids["measurement-tiers"]).__name__ == "table"
  assert type(doc.ids["measurement-classification"]).__name__ == "section"
  ```

### M-5. False green: `note_id` is checked for one row only

- **Evidence.** `test_change_notes_render_on_the_page` (`:1038-1053`) pins
  `Size_Area → pht-note-size` and `Bbox_CenterRR → None`, then checks only that each
  **non-null** `note_id` has a target.
- **Mutant `m5`.** `_column_json` (`measurements_ref.py:1035`) drops `note_id` for every
  `TEXTURE` row. All **89/89** pass.
- **Impact.** The drawer would silently stop showing a schema's change note, which is H2's
  whole point.
- **Fix.**
  - In the test, for every column: `(column["note_id"] is not None) ==
    bool(getattr(schema, column["schema"]).change_note())`.
  - Also assert `docutils.nodes.make_id(note_id) == note_id`. The JS looks the note up by
    the HTML id, which is `make_id` of the target name.

### M-6. The Overview prose says every column carries a Type badge; the QC and Metadata tables show none

- **Evidence.** `_overview_prose.md`, block `tiers-intro`: "Every column carries a **Type**
  badge that says how far a single value can be trusted". But:
  - the Outputs column is headed **Tier**;
  - the QC table has a **Stage** column instead (`_TABLE_COLUMNS`,
    `measurements_ref.py:877-881`);
  - Metadata has neither.
- **What was lost.** Today's QC, correction and shared pages showed each column's Quality
  or Derived badge (e.g. `correction/EdgeCorrector.rst`: `:bdg-ref-info:`Derived …``).
  These are now JSON-only (`kind`).
- **Impact.**
  - The prose misdescribes the page the reader is on.
  - The fact that `EdgeCorrection_*` is a Derived column, not a quality flag, is no longer
    in the HTML.
- **Fix.** Either:
  - word the prose as "Every measurement output carries a **Tier** badge (the Tier
    column)…", and add a sentence that quality-control columns are Quality-kind and
    plate-correction columns Derived; or
  - append `member.use_badge` to the QC Stage cell. The cell is one line, and the badge is
    inline.

---

## Low

### L-1. `test_unit_display_covers_every_unit`'s loop cannot fail

- `_unit_display` (`measurements_ref.py:906-910`) falls back to `"—"` for any unknown empty
  symbol. `assert ext._unit_display(unit)` is therefore always true.
- The equivalent mutant `m8`, which drops `not_a_quantity` from `_EMPTY_SYMBOL_UNITS`,
  confirms that the map entry and the fallback are indistinguishable.
- A future empty-symbol unit (a count, say) would display "—", the "not a quantity" sign.
  This is the silent-unmapped case L4 asked to guard.
- **Fix.** Use `_EMPTY_SYMBOL_UNITS[unit.value]` (a `KeyError` on an unknown unit), and test
  `{u.value for u in UNITS if not u.symbol} == set(ext._EMPTY_SYMBOL_UNITS)`.

### L-2. `test_bio_desc_and_image_are_on_the_page` checks one member

- The test (`:1063-1068`) checks only `SIZE.AREA`.
- **Mutant `m3`** emits `bio_desc` only for `SIZE`, dropping `LINEAR_LAG_MODEL` `v`/`s0`,
  which M9 named. It passes 89/89.
- If `SIZE.AREA.bio_desc` were emptied (a human edit), `first == ""`, so that half of the
  test passes vacuously.
- **Fix.** Loop over every row whose member has a `bio_desc` or an `image`, assert each is
  in that row's `pht-extra`, and assert the loop saw at least 3 members.

### L-3. The `<!--` escape in `_json_block` is never exercised

- No payload contains `<!--`, so mutant `m4`, which removes
  `.replace("<!--", "\\u003c!--")` (`measurements_ref.py:1063`), passes 89/89.
- **Fix.** Add
  `assert "<!--" not in "\n".join(ext._json_block({"x": "<!-- </script> -->"}))`, and
  check that the JSON round-trips.

### L-4. A dead `except ValueError` in `_column_json`

- **Evidence.** `try: kind, tier = member.resolved_kind, member.resolved_tier / except
  ValueError: kind, tier = "", None` (`measurements_ref.py:1014-1017`). It is never taken
  on any of the 373 rows (probed).
- **Impact.** If it ever is taken, a row silently gets kind `""`, and every Tier/Kind chip
  filter drops it.
- **Fix.** Remove the `try`, so an unclassifiable member fails the build. The build
  already enforces classification elsewhere.

### L-5. `_json_prose` leaves other RST in drawer HTML

- Parameter descriptions keep `**bold**`, `*emphasis*` and, for
  `LinearLagModel.prune_saturated` and `LinearCapAndLagModel.shoulder_slope_ratio`, a
  literal `.. note::`. Examples: `MeasureDinoEmbedding.crop_pad_frac` ("**per side**"),
  `FittingWindow.on`, `ICC.subject_label`.
- The `.. note::` comes from an upstream field-description leak: the docstring's note
  block ends up in `prune_saturated`'s pydantic `description`. That predates this change.
- `MeasureSymZones`/`MeasureOrientationZones` `center_detector` shows a 561-character
  `ImagePipeline(...)` repr as its default.
- **Fix.**
  - Option (a) of design question 1 removes most of this.
  - Otherwise add `\*\*(.+?)\*\*` → `<strong>` and `(?<!\w)\*(\S.*?)\*` → `<em>`, and drop
    `.. \w+::` markers.
  - Truncate an object default repr to its class name (`ImagePipeline(…)`).
  - File the description leak separately.

### L-6. Stale comments that the retired-reference test cannot see

- `tests/unit/schema/test_categories.py:241` ("the Categories page and the Measurements
  table render in this order") and `:262` ("The generated Categories page writes each desc
  into RST unescaped"). The page is now the Overview's Categories section. The guard is
  still valid; only the wording is stale.
- `test_no_file_references_a_retired_label_or_path` (`:324-351`):
  - scans only `docs/source` and `src`, not `tests/` or the root `CLAUDE.md`;
  - its needles miss `measurements_ref/qc/`, `/models/`, `/correction/` and `_class_section`.
- **Fix.** Reword the two comments, add `tests` (excluding this test file) and `CLAUDE.md`
  to the scan roots, and add the missing needles.

### L-7. `test_category_anchors_and_links` would fail wrongly for a category with no members

- The loop (`:268-275`) asserts `f"{count} columns"` and the `outputs.html#category=` link
  for every category.
- `_category_lines` (`measurements_ref.py:1305-1307`) correctly writes "No columns carry
  this category yet." and no link when `count == 0`.
- The first empty category would therefore turn this test red against correct code.
  `test_every_category_has_a_member` currently forbids that state, but the generator was
  written to allow it.
- **Fix.** Branch on `count` in the test.

### L-8. The category count spans all tables; its link filters Outputs only

- `_build_overview_page` counts `category in row.member.categories` over every row
  (`:1361`), and `_category_lines` links `outputs.html#category=…`.
- If a QC column is ever categorised, the Overview says N columns, but the link shows
  fewer.
- **Fix.** Count `row.table == "outputs"` only, or have `_check_coverage` fail when a
  categorised member is placed outside Outputs.

### L-9. `_SCHEMA_NOTES` keys are not validated

- `_SCHEMA_NOTES = {"BBOX": …}` (`:484-490`) is looked up with `.get(info.__name__, "")`.
- A rename drops the note silently from the build. `_check_coverage` validates
  `_OMITTED_MEMBERS` names but not these, so only `test_shared_notes_are_carried` catches it.
- **Fix.** Add `problems.extend(f"_SCHEMA_NOTES names {n}, which is not public" for n in
  _SCHEMA_NOTES if not hasattr(schema, n))` to `_check_coverage`.

### L-10. `measurement-tiers` resolves only for explicit-title references

- A label on a caption-less table is registered only in `anonlabels`
  (`sphinx/domains/std.py` `process_doc`, enumerable node with no title → `continue`).
- All current users carry a title: the badges, and
  `measurement_metrics_biological_meaning.md:9`. A future bare
  `` :ref:`measurement-tiers` `` would fail.
- **Fix.** Say so in `src/phenotypic/schema/CLAUDE.md` next to the anchor paragraph
  (`:201-208`).

### L-11. Spec text drift on the note id

- Spec §8.1 says the change-note container has id `note-<Schema>`. The plan's markup
  contract and the code use `pht-note-<schema-lowercase, _→->`
  (`_note_id`, `measurements_ref.py:920-922`).
- **Fix.** Update the spec sentence. The code is right.

### L-12. Tier prose is condensed and drops the trust contract

- Today's `tier_system.md` had "Two questions place every measurement" and "The trust
  contract" (Tier 1 safe to report alone; Tier 2 directional against a control; Tier 3
  judged by separation). Neither section is in `tiers-intro`/`tiers-table`/`tiers-derived`.
- The prototype is condensed the same way, so this matches spec §7.6. It is recorded here
  only so the loss is a known choice. The tier table's "How to use it" column carries most
  of it.

### L-13. Cosmetic

- `_change_notes.py:5` is 128 characters (the reflow left one long line).
- `measurements_ref.py:117`, `:1115` and `:1241` exceed 100 characters.
- `test_rst_cell_helpers.py` has three blank lines after its imports.
- ruff does not flag any of these.

---

## Pre-implementation findings: verified fixed in code

| Finding | Status | Evidence |
|---|---|---|
| **B1** labels in generated RST | Fixed, works | `_build_overview_page` `:1342-1351`. The docutils probe puts `measurement-tiers` on the `table` and in `nametypes`. The prose has no headings or labels (`test_prose_has_no_headings_or_labels`). Guard gap: M-4. |
| **H1** class names | Fixed | `:class: pht-coltable pht-coltable-{table}` (`:1113`), with keys `outputs`/`quality-control`/`metadata`. Fixed point tested (`:913-920`). |
| **H2** change notes and shared notes in HTML | Fixed | `_change_notes` (`:1074-1093`) emits a container per schema with a target. Notes, switches and the Bbox note are in `pht-extra` (`_row_extras` `:936-963`). Explanation link re-pointed to the SIZE API page, whose docstring carries the rename table (verified). Test gaps: M-3, M-5. |
| **H3** group-base placeholders | Fixed | `_operation_records` merges `group.base` and `cls` (`:863-866`). `test_every_pattern_token_is_defined` would fail if the base were dropped. |
| **M2** family hash | Fixed | `` `Size family <outputs.html#family=SIZE>`__ `` (`:994`); 16 rows; JSON `derives_from`/`family`. |
| **M3** per-member REMBI | Fixed | `member.resolved_rembi_module` (`:992`, `:1038`). `Metadata_Time` → Biosample is tested. |
| **M4** facts and category desc | Partly fixed | `category.desc` is verbatim on the Overview. Facts are JSON-only (M-1). |
| **M5** TSV names | Fixed | `_files_table`, `_group_facts` and `_category_lines` are built from `phenotypic.sdk_` constants and `TSV_SUFFIX`. No `.csv` and no `categories/index`. |
| **M6** public helpers, `rst_table` byte-identical | Fixed | `rst_cell_text`/`rst_cell_block` exported. The new `_cell_lines` is provably equal to the old `_cell_block(_rst_cell_text(x))`, empty lines included. The golden test and the per-description re-derivation across every schema (`test_every_description_cell_is_written_as_before`) both pass. `test_rst_rendering.py` now imports the public name. |
| **M7** param rows | Fixed | `is_required()`, `get_default(call_default_factory=True)`, and the `type` fallback chain. `unmatched_groups` and `s0_prior` are pinned. |
| **M8** JSON prose | Fixed to contract | Literals, roles and escaping are handled. Leftover bold, emphasis and directives: L-5. |
| **M9** `bio_desc` and image in page | Fixed | `**Biology.**` paragraph and `.. image:: /_static/measurements/…` in `pht-extra`. Test gap: L-2. |

Also confirmed:

- **Placement and counts.** Rows split 265/38/70 by table. By stage: Outputs 235/25/5,
  QC 34/2/2, Metadata 70.
- **Every table has a row.** `_build_table_page` raises on an empty table, so no
  header-only list-table is written. `_sources_table` skips empty stages.
- **Overview.** It has exactly the four sidebar entries, and its sections are in §7 order.
- **Cleanup.** The cleanup lists match plan Task 4, `.gitignore` re-includes the prose
  file (it is tracked), and `conf.py` excludes `measurements_ref/_*.md` and registers the
  assets.
- **Comments and guides.** Every §9 entry is updated: navbar comment, `index.rst` card,
  `rembi_metadata.md`, both `schema/CLAUDE.md` passages, the src comments,
  `test_output_headers.py`, and the root `CLAUDE.md`.
- **Stale references.** A grep over `src`, `docs/source` (outside the generated pages) and
  `tests` finds no `tier_system`, `_class_section`, `measurement-op-*`, `measurement-info-*`
  or old per-operation path, except the L-6 comments.
