# PhenoTypic GUI Module Guide

> **Private package.** `phenotypic._gui` is not a public API. Users start the
> hub only with the `phenotypic-gui` console script (`shell/_launcher.py:main`).
> The per-sub-app `__main__.py` launchers are contributor debugging tools; do
> not document them in user-facing docs, and do not add a `__main__.py` to the
> package root.

The GUI is a Dash-based hub: a shell plus five mounted sub-apps:

| Mount        | Module                              | Purpose                                  |
| ------------ | ----------------------------------- | ---------------------------------------- |
| `/`          | `_gui/shell/`                        | Top-bar chrome, sidebar, home page       |
| `/builder/`  | `_gui/builder/`                      | Pipeline builder (dash-cytoscape graph)  |
| `/results/`  | `_gui/results_viewer/`               | Output viewer (Viv/deck.gl + tables)     |
| `/run/`      | `_gui/run_console/`                  | Run console (form + log tail + recents)  |
| `/analysis/` | `_gui/analysis/`                     | Analyzer runner (via `_AnalysisProxy`)   |
| `/browse/`   | `_gui/browse/`                       | File / output browser                    |

> **Unmounted surfaces.** `_gui/tune/` is **retained on disk and still
> imports**, but the hub no longer composes it, so `/tune/` 404s and the
> **Pipeline ▾** group carries no Tune member. Inside the results viewer the
> **QC**, **Heatmap** and **Error** tabs are unmounted the same way — package,
> unit tests and callbacks intact, no `dbc.Tab` and no callback registration.
> The viewer mounts exactly two tabs: **Plate** and **Colony**. Rationale and
> the re-mount contract are in
> [`docs/superpowers/specs/2026-08-26-gui-simplification-removals/design.md`](../../../docs/superpowers/specs/2026-08-26-gui-simplification-removals/design.md).
> The **Timeline** engine is not in this category — it was **deleted**, not
> unmounted.

Composition lives in [shell/_app.py](shell/_app.py) (`compose_hub`); the
hub's WSGI seam is a `werkzeug.middleware.dispatcher.DispatcherMiddleware`
that strips each mount prefix before forwarding to the sub-app's Flask
server.

---

## Pixel paths — which surface renders how

There are now **two** ways a plate reaches a canvas, and picking the wrong one
is the expensive mistake in this package. They are not interchangeable.

| Surface | Path |
| --- | --- |
| Results **Plate** | store chunks → `/zarr/<ds>/<stem>.ome.zarr/<token>/…` → Viv / deck.gl |
| Results **Colony** | same route, one `OrthographicView` per colony on one shared `zoom` |
| Builder **node preview** | same client, its own route: `/preview-zarr/…` |
| **Browse**, flat image | libvips → DZI → `BrowseCache` → OpenSeadragon |
| **Browse**, OME-Zarr image store | generation-addressed `/assets/.../zarr/` → shared Results Viv facade |
| Builder **point picker** | libvips → DZI → OpenSeadragon |

**The results viewer renders no server-side pyramid and caches no rendered
PNG.** `_tile_routes.py`'s `.dzi` routes are gone; `build_source_spec`
(`results_viewer/_store_source.py`) reads the store's own
`attributes.phenotypic` block and hands the browser a spec, and the browser
does the tiling. Two rules follow, and both have already been got wrong once:

- **Never hard-code `rgb`, `gray`, `detect_mat` or `rgb/labels/objmap`.** The
  primary series is `rgb` when present and `gray` otherwise; the label path is
  read from `phenotypic.labels.objmap` with `.get`, because
  `build_phenotypic_attributes` **omits** the key entirely for a store with no
  label image. The readable series set is derived per store — a real store can
  carry `original`.
- **Never recompute the pyramid.** The level count is recorded in
  `phenotypic.pyramid`; the client picks a level per frame and the façade
  *observes* which one, it does not compute it.

**`_dzi_tiler` stays.** Flat Browse images still need it, and it has **four** consumers — `browse/_preparation.py`,
`browse/_preparation_routes.py`, `browse/_app.py` and
`builder/_point_picker.py` — and spec §9 keeps Browse on libvips → DZI →
`BrowseCache` → OSD deliberately. The node preview left that path in the Viv
rebuild's phase 6, which is what took the count from five to four. Deleting
the module breaks Browse. `_tile_routes.py`'s two shared symbols
(`TILE_NAME_RE`, `json_error`) moved to `_gui/_shared/tiles.py` because the
builder imports them across sub-app boundaries.

**Only `results_viewer/_assets/viv_viewer.js` may touch
`window.__vivBundle`.** It is the one imperative façade — `mount` /
`setSource` / `setViewState` / `setGridViews` / `setLayerVisibility` /
`setLayerOpacity` / `destroy`, all `containerId`-first — and the builder
reaches it through the two-file `_gui/_shared/_viv_assets.py` blueprint at
`/_viv/` rather than committing a second copy of the 2.5 MiB artifact. Dash
serves the façade **before** the bundle (root-level assets sort ahead of
subdirectory ones), so the façade resolves the global lazily inside `ready()`
and never at module scope. The vendored bundle is built outside the repo from
`tools/viv-bundle/` — there is no npm in CI — and `create_app` logs its
version at startup, which is the only signal that the committed artifact has
drifted from its lockfile.

**Viv rendering tests need a real GL stack.** Playwright's default `chromium`
launch uses `chromium_headless_shell`, which ships none:
`canvas.getContext('webgl2')` returns `null` and deck.gl paints nothing. Use
`channel="chromium"` on an `Xvfb` display. Decode tests need neither.

---

## Where to put things

| Need                                     | File                                                  |
| ---------------------------------------- | ----------------------------------------------------- |
| New CLI-produced output filename / dirname (consumed by GUI) | [`phenotypic.sdk_._io_constants`](../sdk_/_io_constants.py) (`MASTER_MEASUREMENTS_PARQUET`, `DIR_RESULTS`, `JOB_METADATA_JSON`, …) |
| New CLI default / port / log format      | [_config.py](_config.py) (`DEFAULT_*`, `LOG_FORMAT`)  |
| New brand color / type / radius / shadow | [_design.py](_design.py) (`COLOR_*`, `TEXT_*`, …)     |
| New mount prefix                         | [_config.py](_config.py) (`MOUNT_*`) + register in [shell/_app.py](shell/_app.py) |
| New `app.server.config` key              | [_config.py](_config.py) (`CFG_*`; pick `CFG_OPERATION_REGISTRY` for the builder, `CFG_RUN_REGISTRY` for the run console) |
| New sandbox/cache subdirectory name      | [_config.py](_config.py) (`SANDBOX_*`, `*_DIRNAME`)   |
| New tool-internal Dash component ID      | tool's own `_ids.py` (e.g. `builder/_ids.py`)         |
| New cross-tool path store ID             | [shell/_ids.py](shell/_ids.py)                        |

**Default rule:** if a string literal would appear in two or more files,
move it to `_config.py` (Python identifiers) or `_design.py` (CSS-shaped values).
Don't re-spell. **For CLI-produced output artifact filenames (anything the
CLI writes that the GUI reads), the canonical home is
`phenotypic.sdk_._io_constants` instead — `_config.py` re-exports the
shared names so existing imports keep working.**

---

## Shared constants — always import, never re-spell

### Launcher defaults

```python
from phenotypic._gui._config import (
    DEFAULT_HOST,        # "127.0.0.1"
    DEFAULT_PORT,        # 8050
    DEFAULT_URL_PREFIX,  # "/"
    LOG_FORMAT,          # logging.basicConfig format
    SSH_TUNNEL_HINT,     # "ssh -N -L 8050:<server-host>:8050 <cluster>"
    add_launcher_args,   # add --host/--port/--debug to a parser
    configure_launcher_logging,  # logging.basicConfig with LOG_FORMAT
    join_url_prefix,           # prepend optional browser-visible base prefix
    normalize_url_prefix,      # canonicalize path-only --url-prefix values
    print_launcher_banner,       # consistent banner (title + url + hint)
)
```

Every `__main__.py` and `_launcher.py` calls `add_launcher_args(parser)`
and `configure_launcher_logging(debug=args.debug)`. Don't re-implement
either or you re-introduce drift like the `"%(name)s:"` vs
`"%(name)s "` inconsistency we cleaned up.

`--url-prefix` is shared by all GUI launchers and defaults to `/`. It is a
path-only browser prefix for reverse proxies (for example Open OnDemand
`/node/hz01/30099/` or `/rnode/hz01/30099/`), not a full URL. Use
`join_url_prefix` for browser-facing links, API fetches, and iframe URLs that
need to survive a proxy prefix. Open OnDemand `/node` forwards the full prefix
to the backend, so the shared URL-prefix WSGI middleware strips that configured
prefix from incoming `PATH_INFO` before Flask, Dash, or `DispatcherMiddleware`
route the request. Open OnDemand `/rnode` usually strips before the backend, so
the middleware is effectively a no-op while generated browser URLs remain
prefixed.

Every GUI app factory that accepts `url_prefix` must finalize the Dash app with
`configure_url_prefix_routing(app, url_prefix)` from
`phenotypic._gui._url_prefix` immediately before returning it. Do not install
prefix-stripping middleware directly in app factories; keep direct
`install_url_prefix_strip_middleware(...)` calls inside `_url_prefix.py` and
its unit tests so future proxy-routing changes have one implementation point.

### Mount prefixes

```python
from phenotypic._gui._config import (
    MOUNT_HOME,             # "/"
    MOUNT_BUILDER,          # "/builder/"
    MOUNT_VIEWER,           # "/results/"
    MOUNT_RUN,              # "/run/"
    MOUNT_ANALYSIS,         # "/analysis/"
    MOUNT_TUNE,             # "/tune/" -- declared; NOT mounted (see above)
    MOUNT_BROWSE,           # "/browse/"
    SANDBOX_API_PREFIX,     # "/sandbox/api"
    RUNS_BLUEPRINT_PREFIX,  # "/runs"
)
```

Every dispatcher mount, tab href, redirect, and Flask blueprint
`url_prefix` must spell these via the constant. The shell layout's
`_TAB_HREFS` dict and the composer's dispatcher mounts BOTH read these
so they can never disagree.

### Flask `app.server.config` keys

```python
from phenotypic._gui._config import (
    CFG_URL_PREFIX,            # current Dash app's mount-point prefix
    CFG_OPERATION_REGISTRY,    # builder's OperationRegistry
    CFG_RUN_REGISTRY,          # run console's RunRegistry (also stashed on shell)
    CFG_RUNNER,                # process-wide LocalRunner
    CFG_IMAGE_ROOT,            # builder image root
    CFG_SANDBOX_ROOT,          # frozen sandbox root (string)
    CFG_OUTPUT_ROOT,           # results viewer OutputRoot
    CFG_FILTERED_STATE,        # results viewer CurationLabels (durable, categorized)
)
```

Reads use `app.server.config[CFG_*]` or `current_app.config.get(CFG_*)`;
writes use the same constant. The two `*_REGISTRY` keys are deliberately
distinct — even though the builder and run-console Dash apps live on
separate Flask servers, naming the keys after the registry's TYPE
prevents a future cross-tool callback from grabbing the wrong handle.

### Sandbox / cache paths

```python
from phenotypic._gui._config import (
    SANDBOX_GUI_DIRNAME,           # ".phenotypic-gui"
    SANDBOX_PRESETS_SUBDIR,        # "presets"
    SANDBOX_BUILDER_TILES_SUBDIR,  # "builder_tiles"
    RUN_LOG_DIRNAME,               # ".gui_log" (inside a run's output dir)
    VIEWER_CACHE_DIRNAME,          # ".viewer_cache" (inside an output root)
    BROWSE_CACHE_SUBDIR,           # "browse_cache" (persistent prepared assets)
    BROWSE_CACHE_HIGH_WATER_BYTES, # 10 GiB: begin LRU pruning
    BROWSE_CACHE_LOW_WATER_BYTES,  # 8 GiB: stop LRU pruning
    BROWSE_RENDER_SCHEMA_VERSION,  # revision identity for render semantics
)

presets = sandbox.root / SANDBOX_GUI_DIRNAME / SANDBOX_PRESETS_SUBDIR
log_dir = output_dir / RUN_LOG_DIRNAME
```

Browse resolves its cache in sandbox, platform-user-cache, then temporary
order. Entries are immutable and keyed by sandbox identity, source revision,
render schema, and DZI parameters. Never wipe this cache at app startup. Use
`BrowsePreparationManager` for selected, nearby, filmstrip, and dataset work;
do not initiate conversion by mounting multiple asset elements directly.

### Branding strings

```python
from phenotypic._gui._config import (
    TITLE_HUB,       # "PhenoTypic GUI"
    TITLE_BUILDER,   # "PhenoTypic Pipeline Builder"
    TITLE_VIEWER,    # "PhenoTypic Results Viewer"
    TITLE_RUN,       # "PhenoTypic Run Console"
)

dash.Dash(..., title=TITLE_BUILDER)
```

### Threading

```python
from phenotypic._gui._config import THREAD_NAME_PREFIX  # "phenotypic-gui"

ThreadPoolExecutor(thread_name_prefix=f"{THREAD_NAME_PREFIX}-slurm")
threading.Thread(name=f"{THREAD_NAME_PREFIX}-idle-release", ...)
```

### CLI-produced output filenames (re-exported from `phenotypic.sdk_`)

```python
from phenotypic._gui._config import (
    MASTER_MEASUREMENTS_PARQUET,  # "master_measurements.parquet"
    MEASUREMENTS_TSV,             # "measurements.tsv" (the text mirror)
    MEASUREMENTS_PARQUET,         # "measurements.parquet" (the GUI's read table)
    MEASUREMENTS_CSV,             # "measurements.csv" (read-only legacy name: no writer since #283)
    PIPELINE_JSON,                # "pipeline.pht-pipe.json" (canonical; a legacy "pipeline.json.pht-pipe" is read only)
    RESULTS_DIRNAME,              # "results"
    PROGRESS_DIRNAME,             # "progress"
    DELIVERABLES_DIRNAME,         # "deliverables"
    DASHBOARD_FILENAME,           # "dashboard.html"
)
```

These are re-exports of the canonical constants in
`phenotypic.sdk_._io_constants`; importing from either location
yields the same string. Use `_config.py` for ergonomic GUI imports; reach
for `phenotypic.sdk_` directly when in non-GUI code that consumes these
filenames (e.g. test fixtures, CLI integration tests).

**Output layout — `deliverables/`.** These are *filenames*, not full
paths. The user-facing run artifacts (`master_measurements.*`,
`measurements.*`, `measurements_by_feature/`, named analysis tables plus
`analysis_manifest.json`,
`dashboard.html`, `README.md`, `pipeline.pht-pipe.json`, and the on-demand
`processing_report.html`, which only `python -m phenotypic.sdk_.generate_report`
writes since 0.21.0) now live under `<output>/deliverables/`
(`DELIVERABLES_DIRNAME` = `"deliverables"`, underlying
`DIR_DELIVERABLES` in `phenotypic.sdk_`). Join them via the
`phenotypic.sdk_` path helpers (`deliverables_dir(output)`,
`master_measurements_parquet_path(output)`, …) so the subfolder stays
single-sourced. Detection overlay PNGs now live under
`deliverables/overlays/<dataset>/` (also accessed via the `phenotypic.sdk_`
path helpers). The durable **QC + curation state** (`qc.duckdb`,
`review_state.json`, `curation_labels.parquet`, `custom_categories.json`) now
lives under `deliverables/qc/` (`DIR_QC` joined on `deliverables_dir(output)`;
resolve via `qc_dir(output)` / `qc_duckdb_path(output)` / … — never hand-join
`qc/`). `run_qc` writes the single `qc.duckdb` (one self-describing table per
QC module plus a `qc_modules` catalog); the QC tabs read it through the
`review/_db.py` catalog-driven API (those tabs are currently unmounted --
the writer, the store and the reader are unaffected). It moved
*into* `deliverables/` so a deliverables bundle is self-contained and portable;
`BundleLayout.qc_dir` still reads the legacy
output-root `qc/` of pre-relocation runs, and `migrate_legacy_qc` MOVES a
legacy `qc/` into `deliverables/qc/` on discovery. The root-level
`RESULTS_DIRNAME` (`results/`, per-image stores/measurements) is **not** a
deliverable. Machine state resolves under `.phenotypic/`: use
`progress_dir(output)` for `.phenotypic/progress/` and
`processing_state_path(output)` for `.phenotypic/processing_state.json`.
The `resolve_*` helpers continue to read pre-migration root-level locations.

---

## State the GUI tracks

The line that matters here, and that was nowhere written down before this
section existed, is **what the GUI owns versus what it only reads**. Getting it
backwards is not a style error: it is how the viewer came to report *its own
writes* as external drift (audit S2), and how a completion predicate that walks
every image ended up on a five-second timer.

Three tables. The split between them is the content.

### (a) GUI-owned durable state — the GUI is the writer

| Artifact | Resolve with | Written by | Read back by |
|---|---|---|---|
| Launch ownership | `gui_launch_owner_path(output)` → `.phenotypic/progress/gui_launch_owner.json` | `RunRegistry._persist_record_locked` (`shell/_runs_registry.py:1371`) | the CLI's freshness guard, and `resolve_run_state`'s liveness rule |
| Curation labels | `curation_labels_parquet_path(output)` | `_curation_labels.py:837` | the GUI, and the CLI re-emits `errors/` from it at finalize |
| Custom categories | `custom_categories_json_path(output)` | `_curation_labels.py:767` | GUI only |
| QC review state | `qc_review_state_path(output)` | the QC review tab | GUI — but **the CLI deletes it at finalize** (`_reset_qc_review_state`, `_cli_output_manager.py:1315`, called from `:1252`), so a fresh run resets review progress |
| Verified rows | `verified_parquet_path(output)` | `_error_tab/_publication.py` | GUI only; finalize never writes it |
| Error categories | `error_category_parquet_path(output, token)` | **both** — `_curation_labels.py:874` live, and the CLI re-emits at finalize | both |
| Measurements mirror | `measurements_parquet_path(output)` and `measurements_tsv_path(output)`; a pre-#283 tree's `measurements.csv` is read-only legacy | **both** — the CLI publishes it, and `CurationLabels._write_curated_mirror` rewrites `.parquet`, then `.tsv`, on every curation save, then retires a legacy `.csv` (a failed TSV write unlinks the text mirror; finalize keeps it, R16) | the viewer's display frame (the Parquet) |

**Launch ownership is a liveness authority, not a note.** It carries `pid` and
`started_at`, and `resolve_run_state` believes it only while that pid is alive
(`sdk_/_run_state.py:947-955`, `_process_is_alive` at `:979`). Nothing in this
codebase deletes it — `RunRegistry.remove` and `.clear` drop the in-memory
record and leave the file — so a GUI killed before it observes its run's exit
used to own the output permanently. `RunRegistry._dead_owner_reason` releases a
record that is *provably* gone; a live pid, a record with no pid, and every
SLURM launch still refuse.

### (b) GUI-owned ephemeral state — dies with the process or the tab

136 `dcc.Store`s, of which only **32** declare a `storage_type` (the rest are
`memory`, the Dash default, and vanish on reload); 14 `dcc.Interval`s; the
`app.server.config` singletons enumerated under
[Flask `app.server.config` keys](#flask-appserverconfig-keys) above; and the
sandbox caches under [Sandbox / cache paths](#sandbox--cache-paths).

**One bound output per process, shared by every browser tab.** `CFG_OUTPUT_ROOT`
is a process-wide singleton, so two tabs are two views of one binding, not two
sessions. Nothing in this change altered that, and a feature that assumes
per-tab isolation is assuming something the hub does not provide.

### (c) State the GUI reads and must never write

**Everything under `.phenotypic/` except the owner record.** Processing state,
progress markers, image success markers, the aggregate proof, the run
completion marker, the SLURM lifecycle ledger — all CLI-owned. The GUI has
exactly one question to ask about any of it, and one function that answers:

```python
from phenotypic.sdk_ import resolve_run_state

state = resolve_run_state(output_dir, depth="shallow")   # poll
state = resolve_run_state(output_dir, depth="deep")      # bind
```

`completion` is one of `complete`, `incomplete`, `failed`, `active` — four
verdicts, total and ordered. **There is no `contradictory`.** A four-state
consistency vocabulary (`coherent`/`active`/`incomplete`/`contradictory`) used
to be derived separately inside the GUI; it and its classifier are deleted.
`depth="shallow"` re-stats a verification cache, `depth="deep"` re-reads
artifact content — a polled surface wants the first.

### What `RunState` cannot answer

`resolve_run_state` answers *"what does this output's own evidence prove?"* It
does **not** answer *"did **this GUI launch** publish?"*, and the difference has
already been designed against once.

The fence for that second question lives on the completion marker, and **the
marker carries two generation fields, written two lines apart**
(`_cli_completion.py:1279-1280`):

```python
        "gui_record_generation": gui_record_generation,          # exact; None off-GUI
        "generation": gui_record_generation or execution_epoch,  # falls back
```

`RunRegistry._local_completion_evidence_conflict` compares the **fallback**
one, not the exact one (`shell/_runs_registry.py:718`):

```python
        if marker.get("generation") != str(record.generation):
```

That is load-bearing rather than incidental: a SLURM launch has no GUI
generation, so `generation` holds `execution_epoch`, the comparison fails, and
"a scheduler launch cannot satisfy a GUI generation" falls out of the fallback
instead of needing a rule of its own. `gui_record_generation` itself is written
and **read by nothing** — every other occurrence in `src/` is a writer argument
or the dashboard manifest, which is a different artifact.

`RunState` reads neither. The run proof is checked for `version`, `status` and
`finalizer_succeeded` only.

**`RunIdentity.owner_generation` looks like the answer and is not.**
`sdk_/_run_state.py:266` reads it from `gui_launch_owner.json` — the file
`_persist_record_locked` writes with `"generation": str(record.generation)`. So
comparing it against a registry record's generation is the registry reading
back its own write. A fence that compares a value to itself is not a weak
fence; it is not a fence. Do not route the launch-generation question through
`RunState` until it grows a reader for one of the marker's two generation
fields. Both are **present on disk**; what is missing is a reader, not a value.

### Run console: never run one output from the CLI and the GUI at once

The claim gate's liveness authorities are a SLURM fence and a GUI owner record
with a live pid. A **local CLI run holds neither**, and the CLI takes no
output-wide lock, so the GUI cannot see one and may claim (Run,
`--retry-failures`, Validate, Measure) an output that a CLI process is
re-running at that moment. Never run the same output from the CLI and the GUI
at once. The same window applies to **curation**: the curated mirror is written
from what the viewer read.

Don't curate an output while a local CLI run is re-running it. If you did, run
the same command again once it finishes, then curate once more: your labels are
kept.

A run that finished with failed images (`complete_with_failures`) is claimable
for a relaunch, whoever launched it. If a GUI relaunch is killed after it
verified an image, the output is refused until the same command is re-run from
the CLI (N7), unless it was a SLURM relaunch whose fence is still `active` and the
scheduler confirms dead: that output is claimable, and a relaunch continues it (user
decision, 2026-12-03). See the DVC how-to and the run tutorials.

### Master versus mirror, and the attribute names that invert them

Two frames, and **`OutputRoot`'s attribute names point the opposite way to the
files**:

| Attribute | Actually holds | Read sites in `gui/` |
|---|---|---|
| `master_df` | the **mirror**, `deliverables/measurements.parquet` (`_output_root.py:449`), falling back to the master when no mirror exists | 23 |
| `clean_master_df` | the **master**, `deliverables/master_measurements.parquet` (`_output_root.py:442`) | 4 |

Feed display, filters, curation and analysis from `master_df` — the
post-applied, metadata-joined mirror. Reach for `clean_master_df` only when you
need the un-joined pre-post object set.

**The mirror is deliberately excluded from the currency check, and that is a
requirement rather than a limitation.** `snapshot_is_current()` re-stats the
processing inventory — master, overlays, `results/` — and *not* the mirror,
because `CurationLabels._write_curated_mirror` rewrites the mirror on every
curation save. Including it would make the viewer report its own write as external drift
and flip the badge to "Changed on disk" when a user marks one colony (audit
S2). This has been got backwards once already, in a docstring that described
the exclusion as a cost. It is not a cost; restoring the mirror to that check
reintroduces the bug.

### Importing readers: `sdk_`, not `_cli`

**Run-state readers come from `phenotypic.sdk_`.** The GUI used to reach into
`phenotypic._cli` for them, which is how an O(N)-in-images completion predicate
ended up on a polling timer (audit §7).

This is a rule about *readers*, not a ban on the package — an absolute would be
false the moment it was written. **a short list of symbols across 9 modules** legitimately
survive, and a reader needs to tell them from a regression:

| Group | Symbols | Where | Why it survives |
|---|---|---|---|
| SLURM lifecycle | `FENCE_CLOSED_BY_FINALIZER`, `SchedulerQueryUnavailable`, `append_lifecycle_entry`, `cancel_generation`, `finished_run_outcome`, `load_slurm_lifecycle`, `mirror_job_to_metadata`, `query_scheduler_comments`, `read_lifecycle_ledger` | `run_console/_slurm.py:26`, `_slurm_observer.py:17,30`, `_callbacks.py` (`_persist_scheduler_binding`, `_cancel_bound_generation`, each inside the function) | DEFERRED D-1 — scheduler polling and the lifecycle ledger stay CLI-side. `FENCE_CLOSED_BY_FINALIZER` is the observer's test of a fence the finalizer closed, which it reads as `reconciling` while the generation's jobs drain |
| Staged orchestration | `load_orchestration_state`, `staged_completion_matches`, `stage3_completion_exists`, `orchestration_state_path`; `fence_is_retirable` | `run_console/_slurm_observer.py`, `shell/_runs_registry.py` (the last in `_foreign_run_conflict`, #282) | the staged GPU engine's state has no `sdk_` reader; the claim gate asks the forward CLI's own predicate (the one `retire_dead_lifecycle_fence` uses) before it lets a local, SLURM or Validate launch claim an output whose dead fence still says `active` (a `dvc checkout`, a finalizer killed outside PhenoTypic; #282). The tree beneath is then not consulted: an unfinished run is claimable and the relaunch continues it (user decision, 2026-12-03) |
| Completion, post-split | `state_requires_success_markers`, `_all_accepted_images_succeeded`, `local_manifest_completion_problem` | `results_viewer/_output_root.py:154`, `shell/_runs_registry.py:620,52` | `core_readable` needs the CLI's half and INV-LAYER keeps `_cli` out of `sdk_`, so the join happens here; the third is the schema-2 manifest arm, which P7 removes with the rest of the legacy read path |
| Launch plan | `load_pipeline_or_none`, `embed_stage_facts`, `decide_embed_stage`, `find_gpu_detectors`, `UnstageableGpuDetectorError`, `reference_operation_paths`, `refuse_measuring_reference_pipeline`, `RunMode` | `run_console/_launch_plan.py`, each inside the function that uses it | the CLI's own pre-launch decisions (the `--embed-stage` resolution and its refusals R1–R3, the staged-GPU refusal, the measure reference refusal), asked so the console and the CLI cannot disagree (#283 PB1–PB3). Launch-time work over the pipeline file, not run-state reading |
| Single-purpose | `scan_directory_structure`, `prepare_metadata_join_keys`, `preload_custom_operation_modules`, `_emit_analysis_outputs` | `run_console/_request_safety.py:17,18`, `shell/_app.py:279`, `analysis/_callbacks.py:904` | launch-time work, not state reading. `pipeline_requires_gpu` is gone from `_callbacks.py`: the launch plan asks `find_gpu_detectors` instead (#283 PB3 T4) |
| Single-purpose (writer) | `upgrade_measurements_download` | `results_viewer/_curation_labels.py`, `_write_curated_mirror` (a lazy import, run before the legacy CSV is retired) | **a writer of a CLI deliverable**, not a reader or a submitter: curation retires a pre-#283 `measurements.csv`, so it points an older SLURM `dashboard.html`'s download at the TSV first, with the same function CLI finalize uses (`_seed_measurements`). One function, so the two writers cannot drift. The import loads the `_cli._dashboard` package on the first curated mark (about 0.6 s and no heavy module once the viewer is loaded; review m8) |

**Three `sdk_` answers cover the run-state questions the GUI asks:**
`run_finished_with_failures(state, output_dir)` answers "did this run finish
with failures, and how many images?" (`None` for anything it cannot confirm,
and never `0`); `measurement_deliverable_exists(output_dir)` answers "is a
measurement table on disk?" for the verdict's no-proof arm and the claim gate;
and `recorded_embed_stage(output_dir)` answers "is this launch a continuation,
and which `--embed-stage` did the run record?" for the launch plan (a plain
read of the state's `config` block, never `load_processing_state`, cached on
the state file's stat; #283 PB2).
The one `_cli` wrapper over the waiter's decision, `finished_run_outcome`,
is called by the SLURM observer alone, because `phenotypic-wait` and the GUI
must agree on a finished SLURM run. It is listed with the SLURM lifecycle
readers above. Its `FinishedRunOutcome` carries `code` and `failed_images`,
plus `generation_failures` (a measure pass's own journalled failures),
`cancelled` and the fence's `terminal_error`, all from one snapshot and one
fence read (#282 PB5, altitude A4). **It decides every finished SLURM run:**
once the fence is inactive and every ledgered job has ended, the observer asks
it for every run, staged or not, published or not; only the `cancelling` arm
and explicit `failed` evidence take precedence, and staged and marker evidence
only drive `reconciling` while jobs drain (#282 PB5, blocker 2). **A fence the
finalizer closed while jobs still drain reads `reconciling`, not
`cancelling`** (#286, `64bc246ca`; FEATURES row "SLURM finalizer
reconciliation"): the finalizer closes the fence before its own job and the
trailing recovery controller exit, so an inactive fence with live jobs is a
cancel only when its `closed_by` is not `FENCE_CLOSED_BY_FINALIZER`. Once the
scheduler confirms every job ended, the arm above hands the run to
`finished_run_outcome`. Pinned by
`test_finalizer_closed_fence_reconciles_until_the_scheduler_job_exits`.

A **new** `_cli` import that answers "is this run finished?" is a regression;
one that submits, cancels or polls a scheduler job is not.

---

## Design tokens — Python and CSS share the same source

[_design.py](_design.py) is the single source of truth for **all** design
tokens. `inject_design_tokens(app)` splices a `<style>` block carrying
`--font-*`, `--font-size-*`, `--color-*`, `--oi-*`, `--text-*`,
`--sp-*`, `--radius-*`, `--shadow-*`, `--ease-*`, and `--transition`
into every Dash app's `index_string`. The hub composer's
`wrap_in_chrome` calls it on every mount, and each sub-app `_app.py`
calls it as well — both paths are idempotent via a marker comment.

### Using tokens in CSS

```css
.my-card {
    background: var(--color-surface);
    color: var(--color-body);
    border: 1px solid var(--color-border);
    padding: var(--sp-3);
    border-radius: var(--radius);
    box-shadow: var(--shadow-sm);
    transition: var(--transition);
}
```

**DO NOT** declare a `:root { --color-* }` block inside a tool's CSS
file — `_design.py`'s injection covers all four mounts. Tool-specific
overrides are fine, but only for values truly unique to that tool. For
example, [builder/assets/builder.css](builder/assets/builder.css)
keeps `--color-interactive: var(--oi-purple)` (point-picker mixin)
which references shared tokens and never redefines a shared value.

### Semantic typography (`--font-size-*` / `FONT_SIZE_*`)

For `font-size` and `font-family`, use the **semantic aliases** —
they read at call sites and survive font-stack swaps without churn.
The raw `--text-*` rem-scale primitives are still injected for
back-compat but new code should reach for the semantic tier:

| Role        | CSS                       | Python                    |
| ----------- | ------------------------- | ------------------------- |
| Display     | `var(--font-size-display)`  | `FONT_SIZE_DISPLAY`     |
| Title       | `var(--font-size-title)`    | `FONT_SIZE_TITLE`       |
| Header 1    | `var(--font-size-header-1)` | `FONT_SIZE_HEADER_1`    |
| Header 2    | `var(--font-size-header-2)` | `FONT_SIZE_HEADER_2`    |
| Body lead   | `var(--font-size-body-lg)`  | `FONT_SIZE_BODY_LG`     |
| Body        | `var(--font-size-body)`     | `FONT_SIZE_BODY`        |
| Data (mono) | `var(--font-size-data)`     | `FONT_SIZE_DATA`        |
| Label       | `var(--font-size-label)`    | `FONT_SIZE_LABEL`       |
| Caption     | `var(--font-size-caption)`  | `FONT_SIZE_CAPTION`     |

For font families: Nunito Sans (`--font-display` / `--font-body`) carries
all general text, and JetBrains Mono (`--font-mono`, at `--font-size-data`)
carries every data value and table value, including plain `html.Table`
cells. CSS uses the existing
`var(--font-display | --font-body | --font-mono)`; Python inline
styles and call sites that don't see CSS variables (Cytoscape
stylesheets, Plotly layouts, `dash_table` `style_cell`) import the
matching `FONT_FAMILY_DISPLAY` / `FONT_FAMILY_BODY` /
`FONT_FAMILY_MONO` string constants. Never hardcode a font-family
literal — the active GUI font is owned by `_design.py` and
swapping it should never require touching call sites.

### Using tokens in Python inline styles

```python
from phenotypic._gui._design import (
    COLOR_BG, COLOR_BLUE, COLOR_GOLD, COLOR_MUTED, COLOR_NAVY,
    COLOR_SURFACE, OI_VERMILION,
)

html.Div(style={"color": COLOR_NAVY, "background": COLOR_SURFACE})
```

**Never** write `"color": "#003660"` inline. Pyright will not catch it,
but a future palette change will. The same goes for `f"1px solid #1b75bc"`
— write `f"1px solid {COLOR_BLUE}"`.

### Palette rules (DESIGN.md)

`COLOR_*` (navy/blue/gold/etc.) are UI-only — never use them as data
series colors. `OI_*` (Okabe-Ito) are data-only — never use them for UI
chrome. On-screen series order is fixed: navy, orange, sky, green, blue,
purple (vermilion reserved for error / alert); static matplotlib figures
follow DESIGN.md "Figures" instead. Yellow may not be used as text on white
backgrounds, and text in a data hue uses its darkened `--oi-*-text`,
`--color-blue-text` or `--color-gold-text` variant, which clears WCAG AA. See [../../../DESIGN.md](../../../DESIGN.md) for
badge contrast variants and prohibited combinations.

---

## Adding a new GUI feature

1. **Update [FEATURES.md](FEATURES.md)** — every user-visible affordance
   gets a row. The `gui-checks` workflow's `features-md-gate` job
   rejects any PR that touches `gui/` without modifying `FEATURES.md`.
2. **If it's an end-to-end flow worth a tutorial**, also update
   [WORKFLOWS.md](WORKFLOWS.md), add `_capture_<id>` in
   `scripts/capture_gui_tutorial_screenshots.py`, and add a walkthrough
   page under `docs/source/tutorials/gui/`. The `gui-checks` workflow's
   `workflows-md-gate` job enforces the round-trip.
3. **Use [_config.py](_config.py)** for any new shared constant.
4. **Use [_design.py](_design.py)** for any color, type size, radius,
   shadow, or motion value.
5. **Re-run `uv run python scripts/capture_gui_tutorial_screenshots.py`**
   after any visible chrome change and commit refreshed PNGs.

### Column-aware analyzer params

Filter / model params that name a column in
`deliverables/measurements.parquet`
should be annotated with `ColumnRef` / `ColumnRefList` from
`phenotypic.sdk_` instead of bare `str` / `list[str]`. Analyzers are
pydantic models, so these are declared as annotated **class-level
fields** (there is no `__init__`):

```python
from phenotypic.sdk_ import ColumnRef, ColumnRefList

class MyFilter(SetAnalyzer):
    on: ColumnRef
    groupby: ColumnRefList
```

The annotation is purely informational at runtime (`Annotated[str,
...]` is still a `str`), but the GUI's `OperationRegistry` walks
`cls.model_fields` and inspects each `FieldInfo.metadata` for the
marker, rendering matching params as dropdowns populated from
`MeasurementSchema.columns_for(...)`. A `ColumnRef | None` union
renders as a two-button "Column / None" RadioItems toggle so the user
can switch dtype without losing the dropdown affordance. No GUI
registry edit is required when adding a new analyzer — the marker
travels with the field annotation.

---

## Common gotchas

- **The builder is built on its first request.** `compose_hub` mounts it through
  `_SessionProxy` over a never-released `ToolSession`, because `builder.create_app`
  discovers every operation, which imports the whole operation library. Do not reach
  for a builder app object at composition time, and do not import `_app` at module level
  from `phenotypic._gui.shell` or its launcher — `tests/unit/gui/shell/test_hub_startup_imports.py`
  and `tests/unit/ci/test_startup_imports.py` fail if either creeps back.
  **A broken builder now presents differently:** it used to abort the launcher before the
  port was bound, and it now surfaces as a 500 on `/builder/` — and because `ToolSession.get()`
  correctly declines to cache a failed build, every subsequent request re-runs the failing
  build and its full import cost. Read the traceback in the server log, not the browser.
- **`requests_pathname_prefix=url_prefix, routes_pathname_prefix=MOUNT_HOME`** — sub-apps
  mounted under `DispatcherMiddleware` see their mount prefix stripped
  before Dash routes. Standalone launches collapse to identical prefixes
  because `url_prefix` defaults to `MOUNT_HOME` ("/").
- **External proxy prefixes are browser-facing and sometimes backend-facing** —
  keep `DispatcherMiddleware` mount keys at the internal `MOUNT_*` paths, build
  Dash `requests_pathname_prefix`, chrome hrefs, shell API fetches, and
  `/runs/...` iframe URLs through `join_url_prefix(base_prefix, path)`, and let
  the URL-prefix WSGI middleware strip configured `/node/...` prefixes before
  routing when the proxy forwards them to the backend.
- **Finalize URL-prefix routing through the shared helper** — factories should
  return `configure_url_prefix_routing(app, url_prefix)` after registering their
  routes, callbacks, static blueprints, and layouts. For the composed hub, call
  the helper only after `DispatcherMiddleware` has replaced
  `shell_app.server.wsgi_app`; wrapping earlier would leave `/node/...`
  requests visible to the dispatcher.
- **Don't import dash from `_config.py` or `_design.py`** — they stay
  cheap to import everywhere, including from blueprint and test code.
- **Registry keys are split by type** — the builder's
  `OperationRegistry` lives under `CFG_OPERATION_REGISTRY`
  (`"pheno_operation_registry"`) and the run console's `RunRegistry`
  lives under `CFG_RUN_REGISTRY` (`"pheno_run_registry"`). They were
  previously overloaded behind a single `pheno_registry` key; the
  rename makes the type explicit at every call site.
- **`inject_design_tokens` is idempotent** — both the sub-app `_app.py`
  factories AND `wrap_in_chrome` call it; only the first call inserts
  the `<style>` block (marker comment de-dupes).
- **`CFG_FILTERED_STATE` now holds `CurationLabels`, not
  `FilteredMeasurements`** — the live results-viewer curation backend was
  swapped to the durable, categorized store. The config key name is
  unchanged (≈12 duck-typed call sites keep working). `FilteredMeasurements`
  (`results_viewer/_filtered_state.py`) is now a **utility / constants
  module only** (`KEY_DATASET` / `KEY_IMAGE_FILE` / `KEY_OBJECT_LABEL` +
  `decode_removed_keys_payload`) — do not extend it; new curation state lives
  on `CurationLabels` (`results_viewer/_curation_labels.py`).
- **A single-`Output` `allow_duplicate` callback returning a list 500s on
  the empty case** — `STORE_REMOVED_KEYS` payloads are lists, and Dash treats
  an `allow_duplicate` output as multi-mode; a bare `[]` (e.g. restoring the
  last labeled object) makes the multi-return validator see *zero* values and
  raise. Wrap the return in a 1-tuple: `return (payload,)`. Same rule for
  wildcard (`MATCH`) outputs returning a single component (e.g. the radial
  popover body) — wrap it: `return (body,)`.
- **Standalone deliverables bundle** — the results viewer boots from a full
  `python -m phenotypic` run **or** a portable, deliverables-only bundle
  (`deliverables/master_measurements.parquet` + mirror + overlays + `qc/`, no
  per-image `results/`). `BundleLayout.detect(root)` resolves which:
  `layout.output_root is None` (and `OutputRoot.has_results` is `False`) for a
  bundle, where the viewer `root` IS the `deliverables/` folder. Every
  deliverables/qc/error path resolves through `layout` (never re-join `root`,
  or you double-join `deliverables/`). The header **mode badge**
  (`build_mode_badge`, `HEADER_MODE_BADGE_ID`) reads `has_results` to show
  "Full run" vs "Standalone bundle"; the sidebar classifier's
  `Capabilities.is_deliverables_bundle` (deliverables/master, no `results/`)
  drives a distinct `bundle` badge so such a directory is recognizable as
  viewer-openable.
- **Pixel-layer toggle is gated on `results/`** — `build_layer_toggle`
  (colony view) returns `None` for a standalone bundle (`has_results is
  False`) because the RGB/Enhanced/Labels layers source per-image
  `results/<ds>/zarr/<stem>.ome.zarr` stores that a bundle does not ship.
  Curation, QC
  review and overlays all still work; the per-image full-res layer switch and
  the Viv deep-zoom stage are what a bundle cannot offer, because both read
  the stores it does not ship. The `STORE_ACTIVE_LAYER` store
  stays mounted regardless so the colony render callback's Input is resolvable
  even when the control is hidden.

---

## Error-category triage (curation)

Per-colony curation is an error-**category radial menu** (not a binary remove),
implemented once for both tile surfaces in `_gui/_shared/_radial.py` — see its
module docstring for the trigger/badge, lazy `dbc.Popover`, `surface` keying,
wedge→`CurationLabels.mark`/`unmark`, and category colors. Two cross-cutting
notes not tied to that component:

- The grid re-render reads `filtered_state.labels` under `filtered_state._lock`
  as a **server-side snapshot** — there is **no** `STORE_LABELS` Dash store.
- On-disk error categories are **dual-owned**: the GUI live-writes
  `deliverables/errors/<category>.parquet` as the user curates, and the CLI
  re-emits them on finalize from the durable `qc/curation_labels.parquet`.
  Resolve every path via `phenotypic.sdk_` helpers, never by hand-joining names.

---

## Error-analysis tab (unmounted)

> **Unmounted, not deleted.** The package, its unit tests and its callbacks are
> intact; the viewer just no longer builds a `dbc.Tab` for it or registers its
> callbacks. Everything below still describes the code on disk. See
> [the removals spec](../../../docs/superpowers/specs/2026-08-26-gui-simplification-removals/design.md).
> The CLI half of this feature -- `reemit_error_deliverables` and the
> `deliverables/errors/` round trip -- is **untouched and still runs**, because
> the Colony radial writes those categories and does not need this tab.

The results viewer's **Error** tab (`results_viewer/_error_tab/`, formerly the
5th tab, `TAB_ERROR_ID`) ranks the measurements that best separate a chosen error category
from a good baseline via `phenotypic.analysis.ErrorCutoffFinder`, recomputing as
the user marks objects on other tabs. The package splits `_data` / `_figure` /
`_layout` / `_callbacks` / `_ids`; the good-baseline toggle, server-side state
(no `STORE_LABELS` store), live persistence, and the CLI re-emit
(`reemit_error_deliverables`) are documented in the `_error_tab` package
docstring. Key gotcha: `verified.parquet` is **GUI-only** — finalize never writes
it.

## Builder preview cache

The builder's `Run preview` caches **PNG bytes, not `Image` instances** — each
intermediate is rendered to PNG at preview-run time. The per-stage channel rule,
the memory rationale (~10–15 MB vs ~1–2 GB), `PreviewRenderError` handling, the
`IntermediatesCache` (`builder/_session.py`), and the `_bake_preview_cache`
integration-test seam (`builder/_callbacks.py`) are all documented on
`builder/_image_renderer.py` (`render_node_preview`).
