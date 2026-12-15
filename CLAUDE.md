# CLAUDE.md

## Agentic AI File Rules

- **Design Specifications** go in @docs/superpowers/specs/ under their own dated folder
  with the topic name
- **Mult-doc design plans** go in @docs/superpowers/plans/ under their own dated folder
  with the topic name
- **html artifacts** go in @docs/superpowers/artifacts/ under their own dated folder
  with the topic name
- **Review and audit reports** go in @docs/superpowers/reports/ under their own dated
  folder with the topic name (same name as the matching spec/plan). One file per
  reviewer, named for what it reviewed — `spec-adherence.md`, `test-review.md`.
  **A reviewer writes its report to a file rather than returning it in a message**: a
  long report truncates in transit, and the truncated half is silently lost — during
  the `cli-gui-state-tracking` P1 gate, three consecutive reports were cut mid-finding
  and only recovered by asking. The file is also what a later phase reads; a finding
  that lived only in a message is gone the moment the session ends. This is the sole
  write an analysis-only reviewer may make.
- **Executable logic-validation scripts** go in @docs/superpowers/logic_validation_scripts/
  under the change's own dated topic folder (same name as the matching spec/plan). One
  runnable script per subject, named `<subject>.py`; it re-derives the load-bearing numeric
  claims from scratch, depends only on the stdlib + numpy/scipy (never imports `phenotypic`),
  exits non-zero on failure, and is committed alongside the spec. Write one whenever a design
  rests on a numeric invariant a reader would otherwise take on faith — it is what keeps
  specs, plans, and tests from drifting apart across a long change. See the
  **`porting-a-reference-algorithm`** skill for the surrounding procedure. Precedent:
  `docs/superpowers/specs/2026-07-08-alt-phase-detection/verify_claims.py` — an existing
  script still co-located with its spec; `logic_validation_scripts/` is the going-forward home.
  **That contract is load-bearing across the whole directory, not per file.** A
  script there that imports the code under test costs a reader the assumption
  that *anything* in the directory is an independent witness, and a docstring
  exception does not give it back — so a check that must drive the shipped code
  (an end-to-end run against real data, say) belongs beside its plan instead,
  with the other executable artifacts of that change.

## Quick Start

**`uv` is the sole package manager and runner.** Never use bare `python` or `pip`.

- `uv run <cmd>` — run commands
- `uv add <package>` (or `--group dev`) — add dependencies
- `uv sync` — sync env (after checkout or in new worktrees)
- `uv sync --group dev --group test-qt --group docs --extra gui --extra napari --extra tune --extra topology` — full
  dev env (without `tune`/`topology`, a suite run shows 24 false failures: optuna-backed
  `tests/unit/tune/` and the astropy-backed `FilFinderDetector` smoke tests)
  (`test-qt` + the `napari` extra are required for the napari/Qt widget tests)
- `source .venv/bin/activate` — manual venv activation

### Running tests

Use the **`run-phenotypic-test`** skill before any non-trivial pytest invocation —
the full `tests/unit` suite, anything on a compute node, anything headless, or any
run whose numbers you intend to quote as a baseline. Four traps here produce a
**wrong answer** rather than a slow one: a missing `QT_QPA_PLATFORM=offscreen`
aborts the interpreter at 79% with no summary; `-n auto` reads the node's core
count instead of the allocation's and manufactures timeout failures; the default
`addopts` streams uncaptured output and can triple the runtime when stdout is a
file on shared storage; and `-x` silently truncates a run that then gets recorded
as a baseline. The suite is ~65 minutes, not two — so it is a Slurm job
(**`slurm-job`** skill), with a committed batch script at
`docs/superpowers/plans/2026-08-18-ome-zarr-image-store/run_unit_suite.sbatch`.

#### Focused between phases; full regression only at the end

**Match the instrument to the stage.** The full suite is the *last* check of an
implementation, never a step-level one:

| Stage | What to run |
|---|---|
| Per step | the step's own guards — seconds |
| Per task | the directly-touched test files — ~1 minute |
| Per phase | the affected surface, **once** |
| End of implementation | the full sharded regression, **once** |

The affected surface is wider than the directory you edited. A change to a
shared test helper reaches every file that imports it — one such helper in
`tests/` has 49 importers across `gui/`, `integration/` and `sdk_`. Derive the
surface from importers, mechanically, rather than from the directory name.

**Why this is a rule and not a preference.** A full run is ~30 minutes on 24
nodes; a step-level question is usually answered by a 15-test file in under a
minute, and running the wide instrument *first* buys nothing except a longer
feedback loop and a result that goes stale before you act on it. Worse, a
mid-implementation full run is thrown away: every later task invalidates it, so
the same 30 minutes is spent again for the same answer.

**A red full suite mid-implementation is also hard to read.** Its failures mix
your change with contamination from unrelated files sharing a shard, and
separating them costs more than the run saved. Run each failing test in
isolation before attributing it — most of them pass.

### Linting & Type Checking

- `uv run mypy src/phenotypic` — type checking
- `uv run ruff check --fix <paths you changed>` — lint + autofix. **Always pass explicit
  paths.** Bare `ruff check --fix` walks the entire repo and rewrites files you never
  touched, burying your change in unrelated churn (and, in a parallel session, clobbering
  someone else's in-flight work). `[tool.ruff] extend-exclude` keeps it off the vendored
  upstream sources under `docs/superpowers/**/refs`, but nothing protects the rest of the
  tree. If you already ran it bare: `git status`, then revert everything outside your
  change before committing.
- `npx @google/design.md@0.4.0 lint DESIGN.md` — checks `DESIGN.md` against the Google
  DESIGN.md format (token types, section order, WCAG AA contrast of every component).
  A manual check, not a CI gate; run it after editing `DESIGN.md` or a color in
  `_gui/_design.py`, whose values the front matter mirrors. The version is pinned
  because the format is alpha.

### CLI

- `uv run python -m phenotypic` — single pipeline on images/directories (parallel,
  SLURM, automatic continuation)
- `uv run python -m phenotypic --mode process --layer {rgb|gray|detect_mat|objmap}` —
  apply-only export: runs `pipeline.apply()` and writes ONE image layer per
  input, mirroring the input tree. **Output is a single-series OME-Zarr store**
  (`<stem>.ome.zarr/`) for `rgb`/`gray`, a float TIFF for `detect_mat`, and a
  16-bit raw-label PNG for `objmap`. `--process-format {tiff,zarr}` overrides;
  `--layer objmap --process-format zarr` and `--layer detect_mat
  --process-format zarr` are both refused, for different reasons — NGFF has no
  standalone label-image form, and PhenoTypic's store writer requires a primary
  series (`rgb` or `gray`). The store carries the pipeline that produced it in
  `attributes.phenotypic.provenance` and omits `image_class`, so
  `Image.load_zarr` refuses it and points at `Image.imread`, which reads any
  OME-Zarr — PhenoTypic's or a third party's — as plain pixels. A published
  store is bit-reproducible: `applied_at_utc` and `duration_seconds` are
  omitted from its journal, so two identical runs **on the same UTC day** write
  byte-identical stores. The day matters because figure run folders are named
  by date. A store also carries the pipeline's per-image figures under
  `figures/<run>/<binding>/<plot>/<file>` (revision 3; descriptor `schema_version` 2 since `feat/plot-subfolders`); flat `tiff` exports carry none. A process
  store's run entry omits the initial call's `initiated_at_utc` and
  `initiated_pid` for the same reason the journal omits its wall-clock times.
  Provenance is cumulative: reading a PhenoTypic store retains its complete
  journal, and each process/full/programmatic invocation appends a separately
  typed application with its own pipeline identity. Process output is therefore
  valid input to the normal CLI and browse GUI without losing the process
  pipeline. A tree of stores is valid `--input`. Runs the `meas` entries
  that need no objects (a grid embedder) and stores their tables in each
  store's run folder; skips object measurers with one warning, and refuses a
  runnable entry with a flat output (its table would be lost) — see
  [_cli/CLAUDE.md](src/phenotypic/_cli/CLAUDE.md) "Process mode runs `meas`".
  Skips post/deliverables/QC/
  dashboard; machine state lives under `.phenotypic/`. Full local + SLURM
  continuation reuse; switching `--process-format` invalidates continuation
  rather than reusing outputs of the other kind. So does a change in what an
  exported layer *means*: the work-id digest carries a
  `PROCESS_LAYER_SEMANTICS_REVISION` (`_cli_failure_tracker.py`), bumped to `2`
  when `--layer objmap` began applying the post-detector op chain, to `3`
  when process stores began carrying figures, and to `4` when single-channel
  integer inputs began to be normalised to float32 `[0, 1]` at construction
  (their `gray` export changed dtype), and to `5` when process mode began
  running the pipeline's `meas` and writing its tables into each store's run
  folder (#281 P5), and to `6` when process stores began binding grid
  embeddings to the exported series and verifying in-place bindings against
  the live pixels, so a tree
  processed under the old semantics is re-derived rather than reused. The
  revision is one integer shared by every layer, so a bump invalidates
  in-flight `--layer gray` continuations too — deliberate; invalidating too much
  is safe. It is scoped to `--mode process` and does not touch `full`/`measure`
  continuation. The `4` change has no full/measure fence: a single-channel run
  started before it must be re-run with `--overwrite`, which the
  `.. versionchanged::` notes on `SIZE`, `INTENSITY` and `TEXTURE` say. Run the same command again after an interruption or when new
  compatible inputs appear; there is no `--resume` flag.
  **In place** (#281 spec E7): `--output` equal to `--input` adds the
  pipeline's run folder to each input store where it is, through the measure
  rewrite's root-last transaction, and never rewrites a pixel (chunks keep
  their inodes). It is for pipelines that detect nothing. Refused in the
  read-only half, one usage error each: `--overwrite` (`--restart` is
  allowed: it clears only `.phenotypic/`, and is the remedy for a second
  pipeline over the same stores), a layer or format that writes no store, an `ObjectDetector` anywhere, an
  `ImageCorrector` in `ops`, a single-store `--input`, a legacy
  machine-state name (`progress/`, `processing_state.json`,
  `processing_events.log`) at the input root, an orphaned `.trash`, a
  symlinked store, a non-PhenoTypic, bundle (`image_class`) or v1 input, a
  `--layer` that is not the primary series. Only the equal case of
  the overlap refusal is lifted; strict containment stays refused.
  `.phenotypic/` then lives under the input root. Run it on a local copy
  (the `/bigdata` mirror), never on the bucket or the NAS tree
  AutoConvertRaw-GC republishes. See
  [_cli/CLAUDE.md](src/phenotypic/_cli/CLAUDE.md) "In-place process runs".
- `uv run python -m phenotypic --mode migrate --output <target>` — explicitly
  migrate a full legacy run, one direct OME-Zarr store, or a process-output tree.
  Full runs keep the metadata → image → seal → optional reclaim → finalizer
  chain; direct stores and process trees run provenance-only store array → seal
  → finalizer work. Use `--njobs N` for local GPFS-latency parallelism, or the
  mode's native repeated `--slurm key=value` options for scheduler dispatch
  (never a custom wrapper; explicit `--njobs` and `--slurm` are incompatible).
  Inventory never descends into Zarr chunks. Each provenance worker reads one
  root `zarr.json` and writes only a schema-v1 journal. Direct-store lifecycle
  state is a hashed sibling below `.phenotypic`, never inside the store.
  Sources are **kept** by default; full-run `--delete-sources` is opt-in and
  value-level gated, while provenance-only targets reject it. Re-running after
  interruption is the recovery procedure. New schema-v2 applications always
  carry a non-empty installed `phenotypic_version`. Only explicit migrate mode
  may emit `phenotypic_version: null`, only for a converted `legacy`
  application whose historical version cannot be recovered. Never substitute
  the migrator's installed version, and never fabricate unknown original/input
  filenames from a store directory. **Every other mode that writes or
  reprocesses (`full`, `measure`, `recompile`, `process`) refuses an unconverted
  tree** with a pointer to this command. Per-image storage is OME-Zarr only:
  `save2zarr` / `load_zarr` / `load_layer_zarr` /
  `save_intermediate_zarr` replaced the HDF quartet outright, and there is no
  `Image.save2hdf5`. See `docs/source/how_to/pages/migrate_ome_zarr.md` and
  `docs/source/how_to/pages/zarr_storage.md`.
- **GPU detectors stage automatically:** when a pipeline contains a `GpuDetector`,
  `python -m phenotypic` runs detection as three internal stages — CPU preprocess →
  resident-model GPU detect → CPU measure — reusing the per-image OME-Zarr store.
  Stage 2 reads that store **read-only** and never writes into it; its result is a
  **Stage-2 signal** under `.phenotypic/progress/`: the retained **raw** detector
  output `stage2_raw/<ds>/<slot>/<stem>.npy` (compressed, same file name;
  readers also accept a pre-compression bare array) plus a consumable **token**
  `stage2_done/<ds>/<slot>/<stem>.json`. `<slot>` is
  `detector_slot(plan.gpu_path)` (`_cli_stage2_token.py`) — the detector's tree
  path, sanitised, plus 8 hex of the exact path, e.g.
  `CompositeDetector__ops-0__dddf3676`. At today's one-detector-per-pipeline
  limit that level carries no behaviour; it exists so supporting N detectors is
  an additive feature rather than a migration of a signal a large run depends
  on. A pre-slot-keying signal is relocated into its slot directory once, by
  `relocate_legacy_stage2_signal`, rather than recomputed on a GPU. Stage 3
  replays the raw array, measures, re-promotes the store, and consumes the token
  and then the raw array. The output folder is identical to a single-pass run,
  except for a `PlotImage` bound to a pre-GPU `ops` entry: Stage 1 draws it
  after the pre-GPU ops only, and Stage 3 keeps it in the run's figure folder.
  Today the only such plot is `CalibrateColorRpcc`, whose overlay comes from its
  own `apply()`. Continuation is content-defined (valid store → complete
  Stage-2 signal → atomic Stage-3 completion marker) and progress is
  stage-tagged. A run whose `--embed-stage {auto,gpu,inline}` resolves `gpu`
  (`auto` does so only on SLURM with a GPU profile, a `GpuDetector` or
  `--gpu-slurm`; a run with no detector then still takes the staged
  controller) adds a **Stage 4**: every
  `MeasureDinoEmbedding` on GPUs after the store is final, Stage 3 deferring the
  embeddings and the per-image record to it — see
  [_cli/CLAUDE.md](src/phenotypic/_cli/CLAUDE.md) "Stage 4" and
  `docs/source/how_to/pages/embeddings.md`.
- **A `GpuDetector` may sit anywhere in the operation tree** — nested inside a
  `CompositeDetector`, a `CompositeEnhance`, or a branch `ImagePipeline` — not
  only at top level. Detection is tree-wide (`find_gpu_detectors`), the detector
  is addressed by its **tree path**, the split cuts at the detector's *top-level
  ancestor*, and Stage 3 substitutes a `ReplayDetector` at that path so the
  enclosing operation runs exactly as it would in a single pass, merging the
  recorded mask with its CPU siblings'. **Only composition primitives may carry
  one:** `ImagePipeline`, `CompositeDetector`, `CompositeEnhance`. A domain
  detector (`FilamentousFungiDetector`, `TwoKFilamentousDetector`) is
  **refused** by name with `UnstageableGpuDetectorError`, as is a subclass of a
  listed composite that overrides `_operate`. So is a `GpuDetector` in **any**
  pipeline's `meas`/`post`/`filters`/`model`, root or nested, at any depth —
  those slots run in Stage 3, after GPU inference. Tree paths spell a slot
  entry with the slot as a colon namespace — `meas:<key>`, `post:<key>`,
  `filters:<key>`, `model:<ClassName>` (e.g.
  `inner/meas:MeasureSymZones/center_detector`) — because a bare `meas` would
  collide with a user-chosen `ops` key. The CLI prints the refusal as one
  usage-error line, **before** `--overwrite` clears the output directory and
  before `--dry-run` exits; the GUI run console shows it in the
  `rc-staged-gpu-refusal` alert and disables Run. This bullet used to say the
  GUI swallowed the refusal and routed the run to CPU; that was wrong about
  the mechanism (the GUI probe only hid the GPU form section, and the launched
  `python -m phenotypic` raised a traceback) — see
  [_cli/CLAUDE.md](src/phenotypic/_cli/CLAUDE.md).
- **Container operations push a per-branch `pipeline_step`.** `CompositeDetector`,
  `CompositeEnhance`, `FilamentousFungiDetector` and `TwoKFilamentousDetector`
  drive their children through `apply_child` (`_core/_provenance.py`), so each
  branch records its own segment (`ops[0]`, `inoculum_detector`, …) and a walker
  path and a recorded `pipeline_step_path` are the same value. **Recorded
  journals are therefore deeper for every pipeline using a container op** than
  they were before this change.
- `--mode process --layer objmap` runs the **post-detector op chain** after
  Stages 1–2, with a `ReplayDetector` substituted at the detector's path, so the
  export is *the objmap your pipeline produces* rather than the detector's raw
  output. For a nested detector the raw array is one *branch* of a composite and
  not an objmap at all, so the old behaviour exported the wrong thing rather
  than merely an unrefined one. The change is fenced by a
  `PROCESS_LAYER_SEMANTICS_REVISION` in the work-id digest
  (`_cli_failure_tracker.py`), so a process run resumed across the upgrade
  re-derives its images instead of reusing outputs that mean something else.
  On SLURM, the stages submit through an **epoch-fenced recoverable controller**:
  Stages 1 & 3 use the CPU `--slurm` profile, and Stage 2 is a GPU array
  of resident-model shard-workers. Stages 1 & 3 auto-split into
  `ceil(n_images / min(MaxArraySize, MaxSubmitJobs - 2))` chunks (Stage 2 is never
  chunked). Only Controller 0 is submitted initially; it pre-arms a dependent recovery
  controller before launching Stage-1 chunk 0. Each controller records the next job in
  an append-only ledger. After a Stage-2 timeout, the controller derives remaining work
  from complete Stage-2 signals and submits another round. No worker signal handler or self-requeue
  is used. **Every SLURM run returns at submission** (0.21.0 removed `--wait`,
  with no shim) and exits `4` (`RunExitCode.SUBMITTED`; the full exit-code
  table is in [_cli/CLAUDE.md](src/phenotypic/_cli/CLAUDE.md)). A full,
  measure or staged run writes the README
  and prints `PROCESSING SUBMITTED`; a process run prints `PROCESS-ONLY
  SUBMITTED` and has no README; recompile and migrate print their own
  submission lines. The submitting CLI never aggregates for a SLURM run, so
  the dependent finalizer is the **sole** publisher of the aggregated outputs
  and the completion marker. (An ordinary submission does write the live
  `dashboard.html` skeleton, which the finalizer regenerates.) `--study` and
  `--no-qc` reach that finalizer through `job_metadata.json` (`study_yaml`,
  `no_qc`). **P5 does not change that.** The forward
  run's dependent finalizer becomes a `0-K` array whose indices `0..K-1`
  aggregate measurement shards and whose index K is the reserved
  `TASK_FINALIZE` entry — running the same command it always ran. The finalizer
  is still the sole publisher; it now has K helpers that publish nothing.
  (Until 0.21.0, `--wait` also aggregated in the submitting process, so the
  outputs were written twice; that case, and the paragraph that justified it,
  are gone.) **No mode writes `processing_report.html` automatically**, local
  included: `python -m phenotypic.sdk_.generate_report <output>` writes it on
  demand.
  Staged GPU flags (Spec 1 §10):
    - `--gpu-slurm key=value` — Stage-2 (and Stage-4) GPU SBATCH profile; **inherits/deltas over
      `--slurm`** (put a separate GPU partition/account here); auto-adds
      `slurm_gpus_per_node=1` (explicit `=0` runs the GPU stage on a CPU partition).
    - `--gpu-shards N` (default 1) — parallel whole-GPU Stage-2 (and Stage-4) tasks (SLURM-only).
    - `--gpu-workers-per-gpu W` (default 1) — reserved for future replica packing;
      the current staged worker runs one resident model per GPU shard.
- `uv run phenotypic-tune run spec.json -i <images> -o <out>` —
  hyperparameter tuning (grid/random + Optuna), distributed via `--slurm`/
  `--storage-url`

#### SLURM array auxiliary work

- Do not submit scheduler **sidecar jobs** in parallel beside an active ordinary
  array. Allocation/submission bounds are already consumed by the array cohort.
- Route ancillary work through reserved trigger entries inside the array task
  list, following the existing `__PHENOTYPIC_CHECKPOINT__` and
  `__PHENOTYPIC_MANIFEST__` dispatch pattern. Count every trigger entry when
  sizing chunks against `MaxArraySize`, and test that no standalone parallel job
  is submitted.
- This rule concerns scheduler jobs, not the staged GPU Stage-2 signal files
  (the retained raw `.npy` and its token). A terminal `afterany` finalizer is
  also not a parallel sidecar.
- See `src/phenotypic/_cli/CLAUDE.md` for the full routing contract. Root
  `AGENTS.md` is a symlink to this file and therefore carries the same rule.

### GUI hub

- `uv run phenotypic-gui --root ./images --port 8050` — unified hub: builder +
  results viewer + run console mounted under one URL via Werkzeug
  `DispatcherMiddleware`. SSH-tunnel from a workstation:
  `ssh -L 8050:localhost:8050 user@cluster`.
  For Open OnDemand-style path-stripping proxies, pass only the browser-visible
  path as `--url-prefix`, e.g.
  `--url-prefix /node/hz01/30099/`, then open the full OOD URL
  `https://ondemand.hpcc.ucr.edu/node/hz01/30099/`.
- `phenotypic-gui` is the hub's **only** entry point. The GUI is the private
  package `phenotypic._gui` — no public import path, no `python -m` form of
  the hub.
- Sub-app debug launchers (contributors only, not in user docs):
  `uv run python -m phenotypic._gui.{builder,results_viewer,run_console,browse,analysis}`.
- Note: `phenotypic gui` (no hyphen, as a subcommand of the existing CLI) is NOT
  supported. Use `phenotypic-gui`.
- **Two pixel paths, not one.** The results viewer's Plate and Colony surfaces
  and the builder's node preview read per-image OME-Zarr chunks in the browser
  through Viv/deck.gl (`/zarr/...`, `/preview-zarr/...`); Browse and the
  builder's point picker keep libvips → DZI → OpenSeadragon. The results viewer
  renders no server-side pyramid and caches no rendered PNG. Which surface uses
  which, and the two rules that go with it (never hard-code the series or label
  path, never recompute the pyramid), are in
  [_gui/CLAUDE.md](src/phenotypic/_gui/CLAUDE.md).

#### Adding GUI features

Two CI-gated ledgers (`FEATURES.md`, `WORKFLOWS.md`) plus the
tutorial-screenshot capture script must stay in sync when you change GUI
chrome — see the **`gui-tutorial-capture`** skill.

---

## Architecture

**Purpose:** Modular image processing for arrayed colony phenotyping on solid media (
agar plates).
**Philosophy:** Accuracy over speed. Be mindful of memory — images are large and
operations copy data; avoid unnecessary intermediate allocations.

### Five Layers

1. **Image Data** — `Image`/`GridImage` with accessor pattern, lazy evaluation, caching
   (`image.rgb[:]`, `image.detect_mat[:]`, `image.color.Lab[:]`).
   See [_core/CLAUDE.md](src/phenotypic/_core/CLAUDE.md).
2. **Operation ABCs** — `_operate(image) -> image` interface.
   See [abc_/CLAUDE.md](src/phenotypic/abc_/CLAUDE.md) for hierarchy and reference
   implementations.
3. **Pipeline** — `ImagePipeline` chains operations, batch execution, YAML/JSON
   serialization, automatic benchmarking.
4. **Enhancement** — preprocessing ops on `detect_mat`; RGB/gray unchanged.
5. **Post-Measurement** — `post/` transforms DataFrames in the final stage of
   `ImagePipeline.measure()`.
   `analysis/` provides standalone statistical tools (edge correction, growth curves,
   outlier removal) for exported data.

### Design Decisions

- **Operations are pydantic v2 models:** every operation and analyzer is a
  `pydantic.BaseModel` rooted at `BaseOperation`. Parameters are **annotated
  class-level fields** — there is no hand-written `__init__`; construction is
  **keyword-only**; invalid input raises `pydantic.ValidationError` (a `ValueError`
  subclass). Algorithm bodies (`_operate`/`apply`/`measure`) are unchanged. Every class
  exposes a machine-readable contract via `model_json_schema()`, with field
  descriptions auto-derived from the Google-style `Args:` docstring. To add a
  parameter, declare a typed field; put input normalization and guards in a
  `field_validator`, never an `__init__`. Raw-array params use the reusable
  `NdArrayField` type; operation-valued params use `OperationField` (both in
  `sdk_/typing_.py`).
- **Public API:** only `__init__.py` exports are public; `_implementation.py` files are
  private.
- **Immutability:** operations return copies; never modify `image.rgb`/`image.gray`
  directly.
- **Explicit:** use `ImagePipeline` for multi-step workflows; no hidden state.
- **Domain-specific:** built for microbe phenotyping; use microbiology context in
  docs/examples.
- **Duck typing** for type checks; **explicit matplotlib** (no implicit pyplot).
- **Reproducibility:** `to_json()`/`from_json()` serialization; fixed random seeds.
- **Cross-platform:** macOS, Windows, Linux; use try/except for platform-specific
  imports.

---

## Code Style

- **Google-style docstrings** everywhere. Order and ImageOperation conventions live
  in [abc_/CLAUDE.md](src/phenotypic/abc_/CLAUDE.md).
- **Measurement docstring split (`MeasureFeatures` vs `MeasurementInfo`):** the two
  carry different documentation. A `MeasureFeatures` op's docstring explains **what
  its parameters mean** and gives a **high-level overview** of the measurements it
  emits (what the operation does, when to use it). The `MeasurementInfo` enum members
  carry the **detailed, per-column explanation** of the measurements themselves —
  what each value is, how it is computed, and **how to read the measurement output**
  (units, range, column header). Don't duplicate the per-column detail onto the
  measurer or the operation overview onto the enum. The deliverables `README.md`
  generator reads the measurer→`MeasurementInfo` mapping and emits each member's
  `desc` as the public column documentation, so the enum `desc` is what users see.
  The docs Measurements reference (three column tables — Measurement outputs,
  Quality control, Metadata — generated by
  `docs/source/_extensions/measurements_ref.py`) uses the same split: the
  operation docstring's **first paragraph** is the drawer summary shown when a
  reader opens the operation from a row, and each enum `desc` is a column row,
  named by the producer's `output_header`
  (see [schema/CLAUDE.md](src/phenotypic/schema/CLAUDE.md), "Dynamic output
  headers"). Keep that first paragraph a one-sentence overview.
  (Authoring rule for enum members — author `label`/`desc` only, never `bio_desc` —
  is in **Gotchas** below.)
- All doctest examples must be **runnable** using `load_synth_yeast_plate()`; use
  microbiology context (colony visibility, edge sharpness, mask quality).
- **Never create** separate example files/notebooks — examples go in docstrings.
- Don't create summary documents unless explicitly asked.
- **Explicit naming:** no generic `main()`, `run()`, `process()` — name after what it
  does.
- Break large functions into smaller, testable helpers with private methods.
- For batch processing, use the CLI (`python -m phenotypic`) not custom scripts.
- Toggle integrity validation via `phenotypic.settings` (`VALIDATE_OPS`,
  `set_validate_ops()`, or the `validation()` context manager).

---

## Module Guides

- [_core/CLAUDE.md](src/phenotypic/_core/CLAUDE.md) — Image class, accessors
- [_cli/CLAUDE.md](src/phenotypic/_cli/CLAUDE.md) — execution strategies, staged GPU
  engine, SLURM chaining
- [abc_/CLAUDE.md](src/phenotypic/abc_/CLAUDE.md) — ABC hierarchy, implementation
- [schema/CLAUDE.md](src/phenotypic/schema/CLAUDE.md) — public measurement schema (
  `MeasurementInfo` base + header enums)
- [sdk_/CLAUDE.md](src/phenotypic/sdk_/CLAUDE.md) — mixins, utilities
- [enhance/CLAUDE.md](src/phenotypic/enhance/CLAUDE.md) — enhancer conventions
- [_gui/CLAUDE.md](src/phenotypic/_gui/CLAUDE.md) — GUI sub-apps, shared `_config.py`
  constants, `_design.py` tokens
- [DESIGN.md](DESIGN.md) — design system in the Google DESIGN.md format: GUI chrome,
  on-screen charts, and the **Figures** defaults for static matplotlib figures
- `src/phenotypic/post/`, `src/phenotypic/analysis/` — no sub-CLAUDE.md

## Key Files

- `src/phenotypic/_core/_image.py` — `Image` class
- `src/phenotypic/_core/_image_pipeline.py` — Pipeline implementation
- `src/phenotypic/abc_/` — Operation interfaces
- `src/phenotypic/__main__.py` — CLI entry point
- `src/phenotypic/_cli/_cli_execution_strategies.py` — strategy dispatch (
  `create_execution_strategy`)
- `src/phenotypic/_cli/_cli_staged_strategy.py`, `_cli_staged_slurm.py`,
  `_cli_staged_workers.py` — staged GPU engine (local + SLURM);
  see [_cli/CLAUDE.md](src/phenotypic/_cli/CLAUDE.md)

## Closed Value Sets & Operation Parameters

Conventions for closed value sets (`Enum`/`Literal`), `MeasurementInfo` /
`ConstantLabels`, parameterized strings, and the tune annotation-coverage gate
live in the **`adding-an-operation`** skill — use it when adding or editing any
operation parameter.

## Porting a Reference Algorithm

Some operations here are **ports** of an external algorithm (a paper, a reference
implementation), not fresh code — e.g. `FocusEdgePhase` and `FocusEdgeMonogenicPhase`
transcribe Kovesi's `phasecong3` / `phasecongmono`. When matching code to an outside
source, use the **`porting-a-reference-algorithm`** skill *before* making any claim about
what that source does. It is a checkable procedure: assemble every reference locally →
cite `file:line` for each claim → diff line-by-line (never inspect-and-summarize) → pin
behaviour with a golden fixture (all outputs) **and** behavioural controls → mutation-test
the suite → prove the fixture fails when the bug it guards is reintroduced → one
drift-register row per deviation, however small. The executable check it produces belongs
under `docs/superpowers/logic_validation_scripts/` (see **Agentic AI File Rules**).

**Vendored reference sources are read-only.** The upstream copies under
`docs/superpowers/specs/*/refs/` are the artifact every `file:line` citation and
line-by-line diff resolves against. They must stay **byte-identical to upstream** — never
lint, format, autofix, "tidy", or fix a real bug in them. Their imports, style, and even
their mistakes are the evidence; edit one and every claim ever cited against it silently
stops meaning anything, with nothing failing to tell you. `[tool.ruff] extend-exclude`
enforces this for ruff, but the rule binds regardless of the tool.

## Gotchas

- **Entry points are lazy — keep them that way.** `import phenotypic`, `phenotypic --help`,
  `phenotypic-gui --help` and the composed GUI hub load none of
  `phenotypic._startup_perf.HEAVY_STARTUP_MODULES`, and `from phenotypic import Image` loads
  none of `DEFERRED_RUNTIME_MODULES`. `phenotypic`, `phenotypic.sdk_`, `phenotypic.abc_` and
  `phenotypic._gui.shell` resolve some re-exports through a module `__getattr__`; import
  colour, numba, h5py, mahotas, cv2, bm3d, plotly or `matplotlib.pyplot` inside the function
  that uses it; and keep every package importable as the first import of a fresh process.
  Pipeline-running entry points call `load_runtime_dependencies()`, so a broken install still
  fails before the first image. Guards: `tests/unit/ci/test_startup_imports.py`,
  `tests/unit/ci/test_deferred_imports.py`, `tests/unit/gui/shell/test_hub_startup_imports.py`.

- **`imread` vs `load_zarr` on an OME-Zarr store:** the verb decides, never the
  file. `Image.imread(store)` always reads plain pixels — PhenoTypic's own
  output, or a napari/QuPath/`bioformats2raw` export — and refuses rather than
  guessing when a store cannot be projected onto a 2-D image (a real `t` or `z`
  axis, a channel count that is neither 1 nor 3, an HCS plate); pass
  `t=`/`z=`/`c=`/`series=` to choose explicitly. `Image.load_zarr(store)`
  always restores run state and raises on a store with no
  `phenotypic.image_class`. NGFF has no RGB type: `rgb` is a 3-length `channel`
  axis ordered **before** the space axes, so stores are planar `(3,H,W)` and
  `imread` transposes to `(H,W,3)`.
- Some packages excluded on Windows: `rawpy`, `pympler`, `jupyter` — use try/except.
- External tools: ExifTool (raw metadata), Pandoc (doc builds), Chrome/Chromium
  (Kaleido PNG export of Plotly figures -- not installed by `uv sync`; without it
  pipeline plots publish HTML only and the results viewer's Scatter PDF export refuses; install
  with `uv run plotly_get_chrome` or set `BROWSER_PATH`).
- **Operations use `.apply()`, not `__call__`:** `op.apply(image)` is correct;
  `op(image)` raises `TypeError`.
- **GPU pipelines stage internally:** a `GpuDetector` in a CLI run triggers the staged
  engine (preprocess → GPU → measure) with a per-image, per-detector-slot Stage-2
  signal (a retained raw `.npy` plus a consumable token under
  `.phenotypic/progress/`), not per-image
  processing; the resident model loads once. The detector may be nested — only
  inside `ImagePipeline`/`CompositeDetector`/`CompositeEnhance`; anything else is
  refused. Notebook `op.apply(image)` is unchanged.
  See [_cli/CLAUDE.md](src/phenotypic/_cli/CLAUDE.md) for the strategy dispatch +
  stages, and
  [contrib_guide/gpu_detectors.md](docs/source/contrib_guide/gpu_detectors.md)
  for authoring one.
- **Staged-GPU env vars:** `PHENOTYPIC_PRELOAD_MODULES` lets every process that
  deserializes a pipeline (the CLI, SLURM workers, local loky workers, the
  finalizer) resolve custom op classes defined outside the `phenotypic` namespace:
  class resolution imports the listed self-registering modules before its first
  lookup (`sdk_/_preload.py`); `PHENOTYPIC_ACCEPT_MODEL_LICENSE` +
  `require_license_acceptance`
  (`detect/nn/_checkpoint_manager.py`) gate gated-weight downloads — the hook for Spec
  2's
  SAM3/DINOv3. Third-party licensing scaffolding: root `NOTICE` + `licenses/` +
  `MANIFEST.in`.
- **Operations are keyword-only constructed:** `OtsuDetector(ignore_zeros=True)`, not
  `OtsuDetector(True)` — pydantic models take no positional args. Unknown kwargs and
  invalid values raise `pydantic.ValidationError`.
- **Measurement columns are family-prefixed:** `Size_Area`, `Shape_Circularity`,
  `Intensity_MeanIntensity`, etc. The header enums are the **public**
  `phenotypic.schema` package (`from phenotypic.schema import SHAPE, SIZE, ...`);
  the old `phenotypic.sdk_.measurement_info` path was removed.
  `MeasurementInfo.get_labels()` returns unprefixed names; `get_headers()` returns the
  prefixed column names used in DataFrames.
- **Import schema classes from `phenotypic.schema`, never from its private
  modules.** Write `from phenotypic.schema import SIZE, QUALITY_ICC, IdentityInfo`,
  not `from phenotypic.schema._measure._size import SIZE` or
  `from phenotypic.schema._base._tiers import IdentityInfo`. The file layout under
  `schema/` (stage folders `_base/`, `_shared/`, `_measure/`, `_analysis/`,
  `_metadata/`) is private and free to change; the package namespace is the
  contract, and `_BackCompatUnpickler` keeps pickles written under an older layout
  loadable.
  The rule binds `src/`, `tests/` and `docs/` alike. If a class you need is not
  importable from the package, export it from `schema/__init__.py` instead of
  reaching into the module. The narrow exceptions (private *helpers* pinned by
  schema tests, and the historical module-path strings in
  `_BackCompatUnpickler._MOVED_CLASSES`, which describe old pickles and must never
  be "corrected") are listed in [schema/CLAUDE.md](src/phenotypic/schema/CLAUDE.md).
- **Ask the schema for the spelling, then assert the column is in the frame.** A
  header the schema defines may belong to a measurer a given run never
  configured — `SIZE.AREA` is a real member and `Size_Area` is this file's own
  example, yet a run whose measurers are `MeasureShape`/`MeasureIntensity`/
  `MeasureColor`/`MeasureTexture` carries no `Size_*` column at all and raises
  `ColumnNotFoundError`. Spellability and presence are different questions, and
  only presence is a property of the run.
- **Metadata queries use schema ownership, never string prefixes:** determine whether a
  header or label is metadata, and which metadata type owns it, with
  `metadata_member_for_header()`, `metadata_owner_for_header()`,
  `metadata_member_for_label()`, or `metadata_owner_for_label()`. When working with
  schema classes directly, check `MetadataInfo` inheritance. Do not use
  `startswith("Metadata_")`, prefix splitting, category-name comparisons, or other
  serialized-string parsing as a semantic metadata check. String handling belongs only
  in the centralized compatibility and canonicalization helpers.
- **Authoring `MeasurementInfo` members:** members are declared with
  `Entry(label, desc, *, bio_desc="", image=None)` (the `Entry` value type in
  `phenotypic.schema`). When adding a new member or editing one, only author/edit
  the **`label`** (name) and **`desc`** (the technical/algorithm description of
  what is computed). **Never author or auto-fill `bio_desc`**, and leave `image`
  unset — biological-relevance claims must be written and verified by a human
  domain author, not generated. Agents may scaffold the `Entry(...)` and populate
  `label`/`desc`, but must leave `bio_desc=""`/`image=None` for human authoring.
  Tagging a member with `categories=CATEGORIES.X` is also agent-authorable (a
  curated grouping, not a biological claim); see `src/phenotypic/schema/CLAUDE.md`.
- **Analysis classes use `.analyze()`:** `EdgeCorrector.analyze(df)`,
  `LogGrowthModel.analyze(df)` — not `.fit()` or `.correct()`.
- **`num_objects` is on `Image`**, not on the `objmap` accessor: use
  `image.num_objects`.
- **Output layout (`deliverables/`):** user-facing run outputs live under
  `<output>/deliverables/` (measurements, analysis, dashboards, overlays, and
  the durable QC + curation state under `deliverables/qc/`); per-image image
  state lives in `results/<ds>/zarr/<stem>.ome.zarr/`, with authoritative
  object measurements at `tables/<n>-<sha12>/measurements/table.parquet`
  inside each store, one folder per measuring pipeline (the v1 flat
  `tables/measurements/` is converted by `--mode migrate` and refused by
  every other mode). Forward runs do not create external per-image
  measurement Parquets.
  `master_measurements.parquet` is the pre-post concatenation of authorized
  embedded tables, each **projected onto its own store's recorded
  `measurement_columns`** first: **un-joined**, carrying intrinsic identity
  only and no user metadata at all. The projection is what stops a migrated
  (pre-inversion) store — whose table still has metadata joined in — from
  re-joining metadata at finalization; a store it cannot project safely is
  excluded with a warning and left out of the aggregate proof (P7 Task 4,
  `project_embedded_measurement_table`). **Parquet only** — D8 deleted
  `master_measurements.csv` along with its constant, its path helper and its
  reader, because the un-joined master is not the file a human opens.
  `measurements.{tsv,parquet}` carries the metadata join, appends
  metadata-only phantoms once, and is the post-applied mirror the GUI
  reads/curates — feed analysis and dashboards from the **mirror**, not the
  master. Generated tables are TSV (spec B2); **two CSVs stay**:
  `metadata.<ext>` (the user's byte-exact snapshot) and `error_analysis.csv`
  (GUI-written, D18). **No PhenoTypic writer produces `measurements.csv`**
  (#283 PA8): finalize writes `.tsv` and `.parquet`, GUI curation writes both
  too, and each retires a pre-#283 tree's `measurements.csv` after the TSV
  lands. Finalize deletes only the stale `.csv` twin of a
  `measurements.tsv`/split/`<AnalysisClass>`/`metadata.canonical` file it just
  republished as `.tsv` (`remove_stale_csv_sibling`, which refuses the two
  names `error_analysis` and `metadata`); readers resolve the mirror with
  `measurements_table_path` (`.tsv`, else a pre-cutover `.csv`, read-only
  legacy).
  `measurements_by_feature/` (one file per measurer) and
  `measurements_by_category/` (one file per `CATEGORIES` member) are both
  written from that mirror's post-applied frame by
  `finalize_post_master_outputs`, the finalization path shared by full,
  measure, recompile and a full-run `--mode migrate`. Always resolve paths via the
  `phenotypic.sdk_` helpers (never hand-join names), and route any FINAL master
  write through `finalize_post_master_outputs`. Full file inventory,
  master-vs-mirror rules, and the finalize/chunk-writer carve-out are in
  [_cli/CLAUDE.md](src/phenotypic/_cli/CLAUDE.md).
- **Reference-metadata ops need a context:** an operation mixing in
  `RefMetadata` (e.g. `SubtractBlank`) holds no table path; it reads the
  active `phenotypic.ReferenceContext`. The CLI's `--metadata` is that
  context (startup writes `.phenotypic/reference_manifest.json`; workers read
  it), and a per-image reference digest enters the work-id only for such
  pipelines. Process mode snapshots the table to
  `.phenotypic/reference_metadata.<ext>`, preserved across `--restart`.
  `--mode measure` refuses a pipeline whose measurers read reference
  metadata. See `docs/source/how_to/pages/reference_metadata.md`.
- **Metadata startup snapshot:** full runs and recompile copy a configured
  `--metadata` table byte-for-byte to `deliverables/metadata.<ext>` before local
  work or SLURM submission. `<ext>` is the input's own suffix, `.csv` or `.tsv`
  (spec B5; any other suffix is a usage error), and a run keeps exactly one:
  find it with `resolve_metadata_snapshot_path`, which refuses a folder holding
  both, never by hand-joining `metadata.csv`. Treat that file as input provenance: **never rewrite
  it as a side effect** of any other operation. Finalization, chunk writers, and
  `--mode recompile` normalize legacy headers **only in memory**.
  **There is no exception, including `--mode migrate`.** An earlier draft of
  this rule carved one out — migrate would rewrite `deliverables/metadata.csv`
  with canonical headers after copying the original to
  `deliverables/metadata.original.csv`. That was **withdrawn** (spec D9 /
  FLOW-4) and never implemented. A snapshot that is sometimes rewritten is not
  provenance, and "the original is recoverable over there" is a weaker
  guarantee than "the bytes you supplied are still the bytes on disk".
  `--mode migrate` instead **emits a canonical view alongside** the snapshot,
  at `deliverables/metadata.canonical.tsv` (a generated table, so TSV), and
  leaves `metadata.<ext>` byte-identical (pinned by
  `test_the_metadata_snapshot_is_byte_unchanged_by_a_full_migrate`).
  `metadata.original.csv` does not exist and must not be created. Generated
  scientific tables still emit only the canonical flat `Metadata_<Label>`
  namespace.
