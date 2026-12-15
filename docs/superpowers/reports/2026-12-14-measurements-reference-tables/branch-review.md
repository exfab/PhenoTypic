# Measurements column tables branch review

Reviewed `docs/measurements-column-tables` at `33af00308` against `origin/main` at `b84927738` on December 15, 2026.

## Findings

1. **P2. A growth model's Derived from link can hide every source column.** On Measurement outputs, select the Growth models stage and click a Size family link in the Derived from column. Chromium shows `0 of 265 columns · family: Size`. Reloading the same URL shows all 14 Size-family columns. `filterByHash()` keeps the source stage, and `matches()` intersects it with the destination family. Growth models and Size columns belong to different stages. The reader cannot reach the link's destination by clearing filters, because Clear filters also clears the family filter. Decide how same-page navigation should handle conflicting filters, and cover this path in the browser suite. The existing family-link test starts on Quality control, where navigating to a fresh page clears the source filters. [Filter matching](../../../source/_static/measurements-table.js#L456) · [Hash filtering](../../../source/_static/measurements-table.js#L859) · [Cross-page test](../../../../tests/e2e/docs/test_measurements_tables.py#L400)

2. **P3. An invalid fragment can leave an earlier URL filter active.** Open `outputs.html#family=SIZE`, then change the fragment to `#family=NOPE` without reloading. Chromium still shows `14 of 265 columns · family: Size`. An unknown target leaves the previous hash-derived state in place, while the design calls for unknown fragments to leave the table unfiltered and the drawer closed. Clear the earlier URL-driven state when the replacement fragment cannot be resolved. The existing invalid-fragment test starts with an invalid fragment and only transitions to other invalid values. [Fragment handler](../../../source/_static/measurements-table.js#L868) · [Design](../../specs/2026-12-14-measurements-reference-tables/design.md#L268) · [Invalid-fragment test](../../../../tests/e2e/docs/test_measurements_tables.py#L488)

## Resolution

- Following a family or category link resets the local search and filters before showing its destination. The new same-page family test starts with a search term, a stage chip, and an operation filter, then checks that all 14 Size columns appear.
- An unknown URL fragment clears the previous URL filter and closes the drawer. The extended tests navigate from a valid family with an open drawer to unknown category, family, and column fragments.
- All four regression cases failed against the original HTML and JavaScript. The eight focused navigation checks passed with the fix.

## Verification

- The focused unit run passed all 887 tests across docs, schema, output headers, and MyST directives. The command was `QT_QPA_PLATFORM=offscreen uv run --no-sync pytest tests/unit/docs tests/unit/schema tests/unit/util/test_output_headers.py tests/unit/test_docs_myst_fences.py -q --tb=short --no-header -p no:randomly -o addopts= -m 'not slow'`.
- Both findings reproduced in headless Chromium using the branch's generated RST, production JavaScript and CSS, and the Sphinx HTML theme. This focused build included the four Measurements pages. Full-site verification is recorded separately in the branch's [final gate](final-gate.md).
- `node --check` passed for the table enhancer. `git diff --check` flagged trailing spaces only in the reference fixture that preserves the prior `SIZE.rst_table()` output byte for byte.
