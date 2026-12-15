# Final gate: measurements reference as column tables

**Date:** 2026-12-15 · **Branch:** `worktree-docs-dvc-measurements` · **Base:** `main` @ `b84927738`

## Results

| Check | Where | Result |
|---|---|---|
| Full regression, branch head `b3f9820e4` vs base `b84927738` | 24-shard arrays 33094327 (exfab) and 33094649 (short), `submit_regression_gate.sh`; compared with `2026-09-03-cli-gui-state-tracking/collect_results.py --baseline` | 18,167 tests: **0 regressions**, 2 pre-existing failures (fail at base too), 232 skipped |
| Docs build, final tree `4af278822` | job 33103963, `build_docs.sbatch` (exfab, `-j 8`, notebooks not executed) | exit 0; no warning names `measurements_ref`, `_overview_prose`, a §7 anchor, `myst.*` or a changed file |
| Docs e2e on that build | `PLAYWRIGHT=1 PHENOTYPIC_DOCS_HTML=docs/_build/measurements-tables uv run pytest tests/e2e/docs` | **17 passed** |
| Generator and schema unit tests | `tests/unit/docs` (108) and the plan's focused set (237 at `5cb5ad67f`) | all pass |
| Enhancer, headless jsdom on contract fixtures | `scratchpad/cluster-c/test_enhancer.js` | 107 / 107 |
| Page-level horizontal scroll, built pages, Chromium | 1400×900 and 1024×768, all three table pages | none |
| Tier badges on API pages | `phenotypic.measure.MeasureIntensity.html` badge `href` → `measurements_ref/index.html#measurement-tiers`; id present | resolves |
| `rst_table()` output | golden + every public schema, before vs after | byte-identical |
| mypy on the changed `src/` files | | clean |
| ruff on the changed Python | | 2 errors, both in `docs/source/conf.py` and both present at base (E402, F841) |

The two pre-existing failures:
`tests.unit.cli.test_measure_pass_completion::test_stage4_measure_failure_supersedes_an_older_migrated_record[local]`
and
`tests.unit.measure.test_measure_dino_embedding_sizes::test_load_dino_backbone_passes_the_compute_dtype`.

`4af278822` came after the regression head. It removes two generator lines, adds a CSS
rule and changes one test. Its surface is covered by `tests/unit/docs` and the e2e, both
re-run on it.

## Found by the gates and fixed

- **The e2e on the second build caught a page error** that no unit test could see.
  `html_theme.sidebar_secondary.remove` (added to widen the tables) left Bootstrap's
  ScrollSpy without its target. ScrollSpy then scanned every link on the page and threw
  on `outputs.html#family=SIZE` ("not a valid selector"). The fix (`4af278822`) keeps the
  column in the HTML and hides it with CSS on the three table pages only. A unit test
  now forbids the metadata field on every generated page.
- **The first real build showed the tables squeezed** to two visible columns at 1400 px.
  Fixed by full-width table pages, a compact Column cell with wrapping headers, and the
  hidden right-hand column (`feb1dfe87`, `4af278822`).

## Known, not fixed here

- pydata-sphinx-theme logs `Got invalid theme mode: . Resetting to auto.` on every page
  in a fresh browser profile. It is site-wide and predates this change. The e2e
  allow-lists exactly that string.
- The always-on B1 test (`measurement-tiers` lands on the tier table) skips in CI's PR
  lane, because `myst-parser` is only in the `docs` dependency group. It runs locally,
  and the e2e checks the same anchor against a real build.

## Reviews

- `spec-plan-review.md`: pre-implementation. 1 blocker, 3 high, 9 medium and 11 low, all
  folded into the spec and plan before dispatch.
- `implementation-test-review-ab.md`: clusters A and B. 0 blocker, 0 high, 6 medium and
  13 low, all fixed in `95824b259`. Its one design question was a contradiction inside
  the spec, resolved in favour of the §3 anti-goal (the Operations section).
