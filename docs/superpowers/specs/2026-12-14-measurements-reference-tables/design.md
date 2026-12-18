# Measurements reference as column tables

**Status:** revised after review (`docs/superpowers/reports/2026-12-14-measurements-reference-tables/spec-plan-review.md`; all findings folded in) · **Date:** 2026-12-14 · **Prototype:**
<https://claude.ai/artifact/6sxE6BmnbNqGHBdEsPKkLk> (revision 3; source in
`docs/superpowers/artifacts/2026-12-14-measurements-reference-tables/prototype/`)

## 1. Intent

The Measurements section of the docs is organised by operation today: one page per
`MeasureFeatures` operation or analyzer (24 pages in four groups), plus pages for
Tier System, Categories, Shared columns and Metadata. A reader who has a column in a
results file, such as `Shape_Circularity`, has to know which operation wrote it before
they can find it.

The section becomes a reference to **columns**, not operations. A reader searches or
filters a single table, the way they would query a database of column definitions,
and gets the column's meaning, unit and tier, the operation that writes it, and that
operation's parameters.

## 2. Decisions already made

These came from the user, either in the conversation or in reply to the prototype's
design questions:

| # | Decision |
|---|---|
| D1 | The section has an **Overview** page like today's, plus table pages. One row per output column, never one page per `MeasureFeatures` class. |
| D2 | **Three** table pages: **Measurement outputs**, **Quality control**, **Metadata**. |
| D3 | Growth models belong in **Measurement outputs**. Quality checks and plate correction go in **Quality control**. |
| D4 | Querying for v1 is **free-text search plus filters**. No column-level filters, saved filter links, CSV download or SQL. |
| D5 | Each operation's overview and parameters appear in a **detail drawer** that opens from a row. There is no page per operation. |
| D6 | A **Derived from** column links a derived column back to the measurement it comes from. |
| D7 | The **Tier System** and **Categories** pages fold into the Overview as sections. |
| D8 | Table columns are ordered **Column, Description, Unit**, then the rest. The Metadata table has no units, so it runs Column, Description, then the rest. |

## 3. Goals, non-goals, anti-goals

**Goals**

- A reader finds any written column by typing part of its name or meaning, in one
  place per kind of column.
- Each table row says what the column is, its unit, and which operation writes it.
  The drawer adds the operation's summary and parameters without leaving the page.
- The tables are generated from the schema and the producer registry at every build,
  as today, so they cannot drift from the code.
- The Sphinx search box still finds a column by name (for example `Size_Area`) and
  lands on the page that holds it.

**Non-goals (v1)**

- Saved or shareable filter states (URL query strings), CSV export, column-level
  filters, and in-browser SQL (D4).
- Redirects from the retired per-operation URLs. Each release's docs are versioned on
  gh-pages, so older versions keep their pages. *(My call; see §11.)*
- Linking **Derived from** to the exact column a model was fitted to. The schema
  records only a family (`derives_from="SIZE"`), so v1 links to the family and words it
  "Size family". Proposed in the prototype and raised with the user, who did not object;
  the review's one fork, resolved as its option (a).
- Changes to what the CLI writes, or to the schema enums' content.

**Anti-goals** (would make this a failure even if it works)

- A table that only exists after JavaScript runs. Without JavaScript the page must
  still show every row, and the Sphinx search index must still contain every column
  name and description.
- Hand-maintained column lists. Every row comes from the schema.
- Losing information the operation pages carry today:
  - parameter-switched schemas ("written only when `x=True`");
  - header placeholders (`<metric>`, `<name>`);
  - change notes and shared-column notes;
  - `bio_desc` and member images;
  - per-operation output facts and category descriptions;
  - the coverage check that fails the build when a public schema has no place.

  Anything that is in the HTML and search today stays in the HTML and search, not only
  in JSON.

## 4. Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A** | **Sphinx-rendered table plus a small vanilla-JS enhancer** *(chosen)*. The extension writes each table as a real `list-table`. A JSON block on the same page carries the per-column facts the drawer needs, keyed by header. About 300 lines of JavaScript add search, filters, sorting and the drawer. | Search indexing, the no-JS page, theme styling and RST markup in descriptions (`:math:`, code) all keep working. The cost is joining DOM rows to JSON records by header text. |
| B | Grid library (Tabulator, AG Grid, Grid.js) fed from JSON | Richer widgets, but the table exists only after JS runs, so the Sphinx search no longer finds columns (anti-goal). It also adds a vendored dependency of 100–500 KB. |
| C | In-browser SQL (DuckDB-wasm or sql.js) | Real queries, but a multi-megabyte download, JS-only rendering, and more than D4 asked for. |

The user said "spec that" and left the how open. **A** is my call: it is the only
approach that meets the search-index anti-goal.

## 5. Section structure

```
measurements_ref/
  index.rst             Overview (generated; pulls in hand-written prose, §7)
  outputs.rst           Measurement outputs table
  quality_control.rst   Quality control table
  metadata.rst          Metadata table
  _overview_prose.md    Hand-written overview prose (tracked; was tier_system.md)
```

The sidebar lists exactly Overview, Measurement outputs, Quality control and Metadata.
Each table page title shows its row count in the sidebar, as the prototype does
(optional; builder's call).

The navbar's **Measurements** link keeps pointing at `measurements_ref/index`
(`docs/source/_templates/navbar-nav.html:75-76`).

## 6. Which table a column goes in

Every documented column goes in exactly one table. The rule uses the generator's
existing structure (`_GROUP_SPECS` slugs and `_shared_layout` section keys), never
caption strings:

| Source of the column | Table · Stage |
|---|---|
| Producer in group `measure` (object measurements) | Measurement outputs · Object measurements |
| Producer in group `models` (growth models) | Measurement outputs · Growth models |
| Shared `stages` section for group `models` (`ModelMetrics_*`) | Measurement outputs · Growth models |
| Shared section `rows` (`Object_Label`, `Grid_*`) | Measurement outputs · Identity |
| Producer in group `qc` (quality checks) | Quality control · Quality checks |
| Shared `stages` section for group `qc` (`QC_<name>_Flag/Metric/Status`) | Quality control · Quality checks |
| Producer in group `correction` (`EdgeCorrector`) | Quality control · Plate correction |
| Shared sections `metadata` and `curation` (`QC_MetadataOnly`, `Curation_Category`) | Quality control · Curation *(my call)* |
| Shared section `several` (a schema two or more producers declare; empty at 0.21.1) | the table and stage of its producers' group; if they span both tables, the build fails and asks for a rule |
| `MetadataInfo` subclasses | Metadata · group = the schema (Image, Study, Sample, …) |

The keys are the `_GROUP_SPECS` slugs and the `_SHARED_SECTIONS`/`_SHARED_ONLY` keys
in `docs/source/_extensions/measurements_ref.py:72-121`. The bounding-box columns
(`Bbox_*`) are declared by `MeasureBounds`, so they fall under Object measurements,
as they do today.

At 0.21.1 this gives 265 output rows, 38 QC rows and 70 metadata rows, 373 in all,
matching the prototype. A unit test pins the rule and fails when a new group or
shared section appears without a table (an extension of today's `_check_coverage`).

## 7. Overview page

`index.rst` is generated. **Every heading and every label on it sits in the generated
RST.** The hand-written prose lives in `_overview_prose.md` as body-only blocks (no
headings, no `(label)=` targets), pulled in with
`.. include:: _overview_prose.md` and `:parser: myst_parser.sphinx_`,
`:start-after:` and `:end-before:`.

This rule exists because a `:parser:` include parses into a throwaway document. Labels
inside it never become Sphinx labels, and its headings nest under whatever section is
open where the include sits (review B1, reproduced with docutils). In order:

1. **Intro**: one generated paragraph on what the section is.
2. **Three cards** with live counts, linking to the three table pages.
3. **Where the columns come from**: rows per table and stage, as a list-table. An
   empty stage emits no row, and a header-only list-table is never emitted, because
   docutils reports it as an ERROR while still exiting 0.
4. **Reading a measurements table**: the four column blocks of `measurements.tsv`
   and how a pattern header expands (`LogGrowthModel_<metric>_r`, `QC_<name>_Flag`).
   The heading is generated; the body is prose block `reading`.
5. **Where tables are written**: today's file table, generated, corrected to the TSV
   names the writers use (`measurements_by_feature/<Operation>.tsv`,
   `measurements_by_category/<Category>.tsv`, `<Model>.tsv`). Every name is built from
   the `phenotypic.sdk_` constants and `TSV_SUFFIX`, never from literals. The old link to
   `categories/index` goes.
6. **Tiers**: the generated heading carries `.. _measurement-classification:`. The prose
   block `tiers-intro` follows it, then `.. _measurement-tiers:` placed immediately
   before the include of block `tiers-table`, which begins with the tier table. Docutils'
   `PropagateTargets` attaches the label to that table, and the badges carry explicit
   titles, so a label on a table needs no caption. Then comes block `tiers-derived` (how
   derived columns inherit). The content is today's `tier_system.md`, condensed as in
   the prototype. The Type badges in the API reference link to both anchors
   (`schema/_base/_measurement_info.py:42-43`), so a build check confirms that a badge
   `href` on `api_reference/api/phenotypic.schema.SIZE.html` resolves to
   `measurements_ref/index.html#measurement-tiers`.
7. **Categories**: generated. It carries `.. _measurement-categories:`, then per
   `CATEGORIES` member its `category.anchor`, display name, `desc` verbatim, column
   count, output file (TSV, from constants), and a link that opens Measurement outputs
   filtered to it. The link is a raw relative URL
   (`` `… <outputs.html#category=StartingMetrics>`_ ``), because `:doc:` cannot carry a
   fragment. This is valid for the `html` builder only, which is the only one the
   project publishes. A category with no members says so in a sentence, never in an
   empty table.
8. **Units**: generated heading; body is prose block `units`.

## 8. Table pages

### 8.1 Table columns

| Page | Columns, in order |
|---|---|
| Measurement outputs | **Column** · **Description** · **Unit** · Operation · Derived from · Tier |
| Quality control | **Column** · **Description** · **Unit** · Operation · Derived from · Stage |
| Metadata | **Column** · **Description** · Group · Written by · REMBI module |

- **Column** is the header as written: the producer's `output_header`
  (`_written_headers`), or `member.value` for shared-only and metadata members, which
  have no producer. It is shown in code style, with a copy button added by JS.
- **Description** is the member's `desc`, rendered by docutils so RST markup works.
  Below it, inside a `pht-extra` container, sit:
  - the shared-column note, when the column has one (`GRID`: "written on rows from a
    `GridImage` only"; `METADATA_MATCH`: "written only when a run is given
    `--metadata`"; `CURATION`: where it is written; and for `Bbox_*`, that the pipeline
    adds these to every row whether or not `MeasureBounds` is in the pipeline);
  - "Written only when `<param>=True`" for a parameter-switched schema;
  - `bio_desc` and the member image (`.. image:: /_static/measurements/<img>`) when set.

  All of this is real page content, so it reaches search and the no-JS page. JS clamps
  the description to two lines, hides the container in the row, and clones it into the
  drawer.
- **Unit** is the member's `unit` (which already falls back to the class default),
  displayed as `UNITS.symbol`. The two members whose symbol is empty
  (`unitless`, `not_a_quantity`) display as "unitless" and "—".
- **Operation** lists every producer that writes the column, each as a `:py:class:`
  link (the no-JS fallback). JS turns each one into a button that opens the operation
  in the drawer. A stage-shared schema (`QUALITY_CHECK`, `MODEL_METRICS`) lists every
  producer that names it in `shared_infos`. The cell then shows the wording "Every
  quality check" or "Every growth model", while the Operation select still matches
  those rows. A shared-only schema with no producer (`OBJECT`, `GRID`,
  `METADATA_MATCH`, `CURATION`) shows its section's wording, "Every row" or "With a
  metadata file".
- **Derived from** shows "\<family\> family" for a member with `derives_from`, where
  the family is `getattr(phenotypic.schema, token).metric_family()`, giving "Size
  family" today. Clicking it opens Measurement outputs filtered to that family
  (`#family=SIZE`; rows whose schema's `metric_family()` matches; 14 rows today). The
  column is empty for primary columns. Today 16 columns set it: 14 growth-model and 2
  edge-correction.
- **Tier** shows the member's `use_badge`, the same badge as the API reference, so it
  links to the tier anchors. JSON carries `resolved_kind` and `resolved_tier` for the
  filter chips (Tier 1, Tier 2, Tier 3, Quality, Identity, Derived).
- **Stage** (QC) and **Group** (Metadata) come from §6.
- **Written by** (Metadata) is "PhenoTypic" for `IMAGE` and "Your metadata table" for
  the experimental tags. **REMBI module** is per member:
  `member.resolved_rembi_module`. Four `CULTURE` members override their schema's
  module.

Under the table, a **Change notes** section renders each schema's `change_note()` once,
as RST, in a container with id `pht-note-<schema>`, the schema name lowercased with `_`
turned into `-` (SIZE, INTENSITY, SHAPE and TEXTURE carry one today). The drawer clones
the right one.

After it, an **Operations** section holds one container per operation on the page
(id `pht-op-<name>`), with these as RST:
- its summary;
- its output facts;
- the definitions of the placeholders in its headers.

This keeps all of them in the HTML and the search index, per the §3 anti-goal. The
drawer may show them from the JSON or by cloning this section. A **Schemas** line then
links every schema on the page to its API page, for the drawer to clone. Each row's
`pht-extra` also names the categories the column belongs to.

### 8.2 Search, filters, sort

| Page | Search | Select | Chips |
|---|---|---|---|
| Measurement outputs | free text | Operation · Unit | Stage · Tier |
| Quality control | free text | Operation | Stage |
| Metadata | free text | REMBI module | Group |

- Search matches, case-insensitively, the header, the member label and the
  description text. Matches are highlighted.
- Filters combine with AND; chips within one group combine with OR. A count line reads
  "N of M columns". **Clear filters** resets the page.
- Clicking a header sorts by that column; clicking again reverses. Ties sort by
  column name.
- Cross-page state travels in the URL hash, which holds one of three values:
  - `#category=<label>`, for example `#category=StartingMetrics`, the member's `label`,
    sent by the Overview's category links;
  - `#family=<TOKEN>`, for example `#family=SIZE`, sent by **Derived from** links,
    including those on the QC page;
  - `#col-<encoded header>`, which opens the drawer (§8.3).

  The count line names an active category or family filter. **Clear filters** drops it.
  An unknown value is ignored: the table stays unfiltered, no drawer opens, and nothing
  throws.

### 8.3 Detail drawer

Clicking a row (anywhere except a button or link) opens a side panel on the right,
about 560 px wide (full width on narrow screens). Esc or × closes it and returns focus
to the row. While open, the row stays highlighted.

**Column view** (an output or QC column):

- the header, then clones of the row's rendered description and `pht-extra`
  container (§8.1);
- a fact list:
  - measurement label;
  - schema, linked to its API page;
  - table and stage, unit and tier;
  - derivation type and Derived from;
  - categories;
- for a pattern header, the definition of each `<token>` in it. Definitions come from
  the union of the producer's and its group base class's
  `output_header_placeholders()`: `<name>` is defined only on `QualityCheck`, and
  `<metric>` only on `ModelFitter`;
- a clone of the schema's change note (§8.1) when it has one;
- **Written by** each producer: the docstring's first paragraph (`_summary`), a link
  to its API page, and its parameters in a collapsible table (name, type, default,
  meaning).

**Operation view** (opened from an Operation button):

- the summary;
- the group;
- the API link;
- the output facts today's operation pages show (`_group_facts`): what one row
  describes and where the table is written, including "`analyze()` only; a CLI run does
  not write it" for `EdgeCorrector`;
- the full parameter table;
- every column it writes, each of which opens that column's view.

**Metadata column view**: description, label, schema, group, written by, REMBI module.

JSON never carries rendered markup. Every prose string in it (summaries, parameter
descriptions, placeholder definitions, facts) goes through one converter. The converter
escapes the HTML, turns ``` ``x`` ``` into `<code>`, and strips the other RST roles to
their text. Links in the drawer are clones of the Sphinx-resolved `<a>` elements on the
page, never hand-built URLs.

Each row carries an `id` (`col-<encoded header>`). Loading a page with that hash opens
the drawer on that column. This is how other pages link to one column (§9).

### 8.4 Without JavaScript

The page shows the full Sphinx table with every row, the descriptions unclamped,
every `pht-extra` block, and the Change notes, Operations and Schemas sections. Only the
parameter tables live solely in the drawer. Each Operation cell is a plain link to the
operation's API page, which documents the parameters. (Revised after the implementation
review's M-1. The earlier wording here, which kept placeholder definitions JSON-only,
contradicted the §3 anti-goal, and the anti-goal governs.)

## 9. Links in and out

| Today | After |
|---|---|
| `docs/source/index.rst:71,127` → `measurements_ref/index` | unchanged. The card text at `:65-66` ("organized by the operation that writes it") is reworded. |
| `how_to/pages/rembi_metadata.md:103,121` → `measurements_ref/metadata/index` and `measurement-info-study` | `measurements_ref/metadata` (Study is a Group chip there) |
| `explanation/measurement_metrics_biological_meaning.md:9` → `measurements_ref/tier_system` | the `measurement-tiers` anchor |
| `explanation/measurement_metrics_biological_meaning.md:17` → `measurement-info-size` ("the rename table") | the `phenotypic.schema.SIZE` API page, whose docstring carries the change note (`_measure/_size.py:147`) |
| API reference badges → `measurement-tiers`, `measurement-classification` | resolved on the Overview (§7.6) |
| `measurement-op-*` and `measurement-info-*` labels | retired. A unit test fails if any file under `docs/source` (except build output) or `src/` still references one, or names a retired `measurements_ref/` path. |

Comments and guides that describe the old layout are updated as well:

- `docs/source/_templates/navbar-nav.html:72-74`: the comment.
- `src/phenotypic/schema/CLAUDE.md`:
  - `:27-31`, `:181-183`, `:206`, `:213-214`, `:240-241`;
  - `:372-373`, "printed under Placeholders on the operation's page";
  - `:390-391`, "a page in the Measurements reference";
  - the tier_system and categories paths.
- src comments:
  - `schema/_base/_categories.py:90`;
  - `schema/_base/_measurement_info.py:39`, `:70`, `:556`, `:712` and `:775-780`;
  - `schema/_base/_change_notes.py:4`.
- The docstring of `tests/unit/util/test_output_headers.py:1-7`.
- The root `CLAUDE.md` paragraph "Measurement docstring split". It says the reference has
  "one page per table-producing measurer and analyzer", with the docstring's first
  paragraph as the page summary. After this change, that first paragraph is the
  **drawer summary**, and it is still the one-sentence overview.

## 10. Constraints

- The pages are generated at `config-inited` as today; the extension stays
  `parallel_read_safe`.
- Today's invariants carry over: `_check_coverage`, `_NOT_IN_OUTPUT_TABLES`,
  `_OMITTED_MEMBERS`, written headers rather than enum values, and placeholder
  definitions.
- `.gitignore` re-includes the new hand-written page instead of `tier_system.md`.
  `_HAND_WRITTEN_PAGES`, `_GENERATED_ENTRIES` and `_RETIRED_ENTRIES` change to match,
  so an old build tree's `measure/`, `qc/`, `models/`, `correction/`, `shared/`,
  `categories/` and `metadata/` folders are removed on the next build.
- JS and CSS live in `docs/source/_static/` and load only on the table pages, or
  globally behind a check for the table class (builder's call). No third-party
  libraries.
- They match the pydata theme in light and dark modes, keep focus visible, use
  targets of at least 36 px, and stack the table on narrow screens, as the prototype
  does.
- The description cells need the same escaping `rst_table` uses, which today is
  private (`_rst_cell_text`, `_cell_block` in `schema/_base/_measurement_info.py:191-222`).
  Docs extensions may not import private schema helpers (`schema/CLAUDE.md`), so this
  change exports a public helper from `phenotypic.schema`. That is a code change, not
  a change to schema content.
- Docs builds run as Slurm jobs with `-j "$SLURM_CPUS_PER_TASK"` and
  `-D nbsphinx_execute=never` for rendering checks.

## 11. Calls I made (check these)

1. Approach A, a Sphinx table plus a vanilla-JS enhancer (§4).
2. `QC_MetadataOnly` and `Curation_Category` go on the Quality control page under a
   "Curation" stage (§6).
3. Shared identity columns (`Object_Label`, `Grid_*`) go in Measurement outputs under
   "Identity" (§6).
4. `ModelMetrics_*` fit diagnostics stay with Growth models rather than QC, because
   they describe a model's fit (§6).
5. No redirects from old per-operation URLs (§3).
6. Cross-page filter state (category, family) and the column deep link travel in the URL hash (§8.2).
7. Row anchors `col-<header>` open the drawer, as the way to link to one column (§8.3).

## 12. Left to the builder

- How the generated `index.rst` and the hand-written prose are stitched together (§7).
- How the JSON block is emitted (a `raw:: html` script tag per page, or a file under
  `_static/`), provided each page loads only its own rows and operations.
- Exact CSS, and whether the sidebar shows row counts.
- Test layout: generator unit tests under `tests/unit/docs/`, and one headless-browser
  check of the built pages, gated on both `PLAYWRIGHT=1` and `PHENOTYPIC_DOCS_HTML`.
