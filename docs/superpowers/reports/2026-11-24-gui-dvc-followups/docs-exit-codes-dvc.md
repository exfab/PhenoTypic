# Docs: exit-code reference and DVC how-to

Branch `feat/gui-prb-stage4-measure`, worktree `.claude/worktrees/gui-prb`.
Base `0e5cd93b3`; docs commit `72ed8bae7`. Nothing pushed.

## Authoritative table

`docs/source/api_reference/cli_reference.rst`, section **Exit Codes**
(label `cli-exit-codes`; sub-labels `cli-wait-exit-codes`, and
`cli-phenotypic-wait` for the new command section). It holds:

- every `RunExitCode` plus `2` and `130` for `python -m phenotypic`;
- a mode x local/SLURM table of which codes each mode returns;
- `phenotypic-wait`'s codes: `0`, `3`, `5`, `6`, `1`, `130`, `2`, and the
  launch form's pass-through (`128 + N`, `127`, `126`, an interrupted submit's
  own code), with `--accept-failures` mapping only a final `3`;
- the seven exit-5 lines verbatim, in the order the code checks them
  (`_ended_unpublished_explanation`, then `_unpublished_line`,
  `src/phenotypic/_cli/_cli_wait.py:599-736`), including the I-1
  all-failed-after-`--restart` line and the excluded-store line.

Every other page summarises for its own workflow and links here:
`dvc.md` (what each code does to a DVC stage, plus DVC's own `255`),
`embeddings.md` (its Stage-4 table, unchanged, now prefaced by the link),
`cli_batch_processing.md` (a five-row table), `slurm_pipelines.md` (one
sentence). The reference links back to the DVC page twice. `_cli/CLAUDE.md`'s
exit-code section now names the reference and says a changed code, exit site
or exit-5 line updates it in the same change.

## Pages changed

| File | Now covers |
|---|---|
| `docs/source/api_reference/cli_reference.rst` | SLURM paragraph corrected; new `phenotypic-wait` section (options, launch/attach, refusals); new Exit Codes section as above |
| `docs/source/how_to/pages/dvc.md` | new **Install DVC** (`uv add --dev "dvc>=3,<4"` recommended, why; `pip` into the same env; `uvx` for one-offs); new **Quick Start** (git/dvc init, `dvc add data`, stage, first repro, what to `git add`, metrics, re-run after new images / a pipeline change / nothing); new **Read metrics, parameters and plots**; **Change Parameters** rewritten; **After Curation** corrected; exit-code section replaced by a DVC-focused table; the SLURM-stage exit-5 bullet condensed to a link; code blocks use `uv run dvc`; section labels added |
| `docs/source/tutorials/pages/cli_batch_processing.md` | new "Exit Codes" and "Track Runs with DVC" sections |
| `docs/source/how_to/pages/embeddings.md` | exit-code section links the reference and the DVC page |
| `docs/source/how_to/pages/slurm_pipelines.md` | "Monitor Completion": exit `4`, `phenotypic-wait`, links |
| `src/phenotypic/_gui/CLAUDE.md` | SLURM-observer paragraph: a finalizer-closed fence with jobs draining reads `reconciling` (`64bc246ca`, `_slurm_observer.py:681-694`, FEATURES "SLURM finalizer reconciliation") |
| `src/phenotypic/_cli/CLAUDE.md` | exit-code section points at the user-facing reference |

`how_to/index.rst` already lists `pages/dvc` under "CLI & Infrastructure",
titled "Track a Run with DVC"; unchanged.

## Stale or wrong statements corrected

1. **`cli_reference.rst`: "A submission exit code of zero does not certify
   that image processing has completed."** Every SLURM submission exits `4`:
   `phenotypicCLI.py:4442` and `:4459` (`sys.exit(RunExitCode.SUBMITTED)`),
   `_cli_migrate.py:2437` (migrate, `--dry-run` included). Rewritten.
2. **`cli_reference.rst`: "The `--wait` option was removed in version
   0.21.0."** True: no `--wait` option exists in `phenotypicCLI.py` (module
   docstring `:135-141`, command docstring `:2758`). Kept, clarified that
   `phenotypic-wait` is a separate read-only command.
3. **`dvc.md` "Change Parameters" recommended `dvc exp run -S` to change a
   value.** Over an output that already holds a run it fails: the CLI refuses
   a different pipeline (`_cli_state_management.py:514`, exit `1` at
   `phenotypicCLI.py:3444-3457`). Reproduced (job 32695270):
   `Error: Cannot continue - Pipeline contents changed since the original run`,
   DVC `exited with 1`, `dvc exp run` rc 255; a plain `dvc repro` after editing
   the file fails the same way. The documented recipe is now: run the stage's
   command with `--restart` by hand, then `uv run dvc commit -f`. Verified
   (jobs 32695270, 32695309): `dvc status` up to date afterwards, `dvc repro`
   skips, `params diff` shows `ignore_zeros False -> True`. The page also says
   why `--restart` must not go into `cmd`: every DVC-triggered re-run would
   reprocess every image, including a SLURM relaunch after the `dvc repro`
   job's walltime (which the page documents as an instant continuation).
4. **`dvc.md` "After Curation": `dvc commit`.** DVC 3.67.1 refuses it even
   when only an out changed: `ERROR: failed to commit - unable to commit
   changed stage: 'run'. Use -f|--force to force.` (rc 1, reproduced in the
   job-32695309 project after editing a file in `out/deliverables`);
   `dvc commit -f` records it. Corrected to `uv run dvc commit -f` plus
   `git add dvc.lock`.
5. **Duplicated exit-5 prose** in `dvc.md` (the table row and the SLURM-stage
   bullet) restated the waiter's cases in a different order from the code and
   omitted the I-1 line's exact wording and the fence `terminal_error` line;
   both now defer to the reference.

## Verification

- **Quick start, end to end** on synthetic data (two and then three copies of
  `yeast_plate_rgb.png`, an `OtsuDetector` + `MeasureSize` pipeline), in a
  fresh `uv init` project with PhenoTypic at `0e5cd93b3` and
  `uv add --dev "dvc>=3,<4"` (resolved DVC 3.67.1, Python 3.12). Jobs
  32695270, 32695295, 32695309 on `short`; logs in
  `/bigdata/exfab/anguy344/gate-results/guiplan/docs-exit/<job>.log`.
  Confirmed: `dvc init` auto-stages `.dvc/config`, `.dvc/.gitignore`,
  `.dvcignore`; `dvc add data` asks for `data.dvc .gitignore`; `dvc repro`
  asks for `dvc.lock` and `out/.gitignore`; first run exit 0; `dvc metrics
  show`, `metrics diff`, `params diff`, `plots show` (TSV, writes
  `dvc_plots/index.html`), `status`; a new image continues with
  `Continuing processing (1 images remaining)`; `git checkout HEAD~2` +
  `dvc checkout` restores the first run's outs and `dvc status`/`repro` read
  up to date, and back again. DVC 3.67.1 has no `dvc params show` (rc 254), so
  the page says so.
- **Docs build**, Slurm, `-D nbsphinx_execute=never`, detached worktrees:
  base `0e5cd93b3` job 32695039, **722** warnings; `72ed8bae7` job 32695346,
  **722** warnings. The normalised warning lists are identical (`diff` empty):
  **delta 0**, none on a changed page.
- **Rendered HTML** (`html-72ed8bae7`): `cli_reference.html` has 4 tables
  (the 3 exit-code list-tables and the exit-5 line table) and anchors
  `cli-exit-codes`, `cli-wait-exit-codes`, `cli-phenotypic-wait`; `dvc.html`
  has 3 tables and every new anchor; 0 broken internal links across the five
  changed pages (171 checked); no unrendered `{ref}`/`:ref:`; the
  cross-links from the batch tutorial, embeddings and SLURM pages resolve to
  `cli_reference.html#cli-exit-codes` and `dvc.html`.
- **Doc-pinning tests**, job 32695347 at `72ed8bae7`:
  `tests/unit/test_docs_preflight_codes.py`, `test_docs_staged_cli.py`,
  `test_docs_foundation.py`, `tests/unit/ci/test_doc_links_resolve.py`,
  `tests/unit/docs/`: **54 passed**. (`tests/unit/cli/test_docs_preflight_codes.py`
  does not exist; the test lives at `tests/unit/test_docs_preflight_codes.py`.)

## Not confirmed in code or by a run

- The exit codes by mode are read from code, not executed per mode; only
  local `full` `0` and the continuation-refusal `1` (and DVC's `255`) were
  observed.
- The `--restart` + `dvc commit -f` recipe was run locally only. The SLURM
  form (the stage's `phenotypic-wait ... -- ... --slurm ... --restart`, then
  `dvc commit -f`) follows by construction and was not run on SLURM.
- `uv add --dev "dvc>=3,<4"` was resolved against PhenoTypic's base
  dependencies only, on Python 3.12; not with the optional extras.

## Found, not changed (out of scope)

- `cli_reference.rst` `--layer` still says `rgb` writes an integer TIFF; the
  default for `rgb`/`gray` is now an OME-Zarr store (`--process-format`).
  The page also has no option entry for `--process-format`,
  `--image-manifest`, `--durable-writes`, `--embed-stage` or
  `--delete-sources` (the last two are only mentioned in passing). A
  CLI-reference refresh is its own change.
- A design question for the owner: a changed pipeline cannot be re-run by a
  DVC stage at all, so `dvc exp run -S` (spec #281 G1) only works on an empty
  output. The page documents the manual recipe; whether the CLI should offer a
  DVC-friendly path (for example, starting over automatically when the
  pipeline digest changed and an opt-in flag is set) is not decided here.

## CLI reference options

Docs commits `aa8313f7f` (the refresh) and `4bade6859` (moves
`--random-seed` back beside `--sample`; a reorder, verified by `diff` of
the sorted lines). Base `35ad78974`. Nothing pushed. Every entry was checked
against `uv run python -m phenotypic --help` and the code that handles the
option; where the two disagree, the code was followed.

### Entries added

| Option | Section | Source read |
|---|---|---|
| `--image-manifest` | Path Options | `phenotypicCLI.py:2917-2933` (full/process only, needs `--input`, refuses `--sample`), `:3370-3375` (empty manifest is a usage error), `:3484-3512` (`--restart` with a different manifest); `_cli_directory_scanner.py:249-364` (entry rules; a bad entry exits `1` via `:3586-3588`); `_cli_state_management.py:530-542` (continuation needs the same digest) |
| `--process-format` | Execution Options | `_cli_process_only.py:51-115` (per-layer default, the two refusals and their reasons); `_cli_process_meas.py:148-190` (an embedder that runs in process mode refuses a flat output); `_cli_failure_tracker.py:395-414` (format in the work id) |
| `--durable-writes / --no-durable-writes` | Execution Options | `phenotypicCLI.py:2879-2888`, `:431-433` (rejected by recompile, migrate); `sdk_/ngff_.py:1597-1648` (auto-detect reads `SLURM_JOB_ID` or `SLURM_CPUS_PER_TASK`) |
| `--drop-originals` | Execution Options | `phenotypicCLI.py:2799-2802` (full only); `_cli_state_management.py:549-563` (continuation must match) |
| `--embed-stage` | GPU Staging Options | `_cli_embed_stage.py` (`resolve_embed_stage`, R1-R3, `adopt_recorded_embed_stage`, `prepare_stage4_environment`); links the embeddings how-to |
| `--delete-sources` | new Migrate Options | `phenotypicCLI.py:2841-2844`; `_cli_migrate.py:1426`, `:1603-1606`, `:1983`, `:2494-2498` |
| `--revert` | new Migrate Options | `phenotypicCLI.py:2845-2848`; `_cli_migrate.py:2145-2207` (refuses `--dry-run`, `--delete-sources`, `--slurm`, explicit `--njobs`; exit `1` on its own refusals) |

`--drop-originals` and `--revert` were not on the brief's list but had no
entry either.

### Entries corrected

- **`--layer`**: `rgb` no longer "an integer TIFF". `rgb`/`gray` default to a
  single-series OME-Zarr store (provenance, figures, no `image_class`;
  `load_zarr` refuses it, `imread` reads it); with `--process-format tiff`,
  `rgb` is an integer TIFF and `gray` a float TIFF; `detect_mat` a float
  TIFF; `objmap` a 16-bit PNG of the post-detector objmap.
- **`--mode process`**: grid embedders run and write into the store;
  `--metadata` is ignored only when the pipeline reads no reference metadata
  (`phenotypicCLI.py:3181-3190`), not always.
- **`--mode migrate`**: now three targets (full legacy run, direct store,
  process tree), rejects `--pipeline` too, local or SLURM attempt, links the
  migrate how-to.
- **`-p/--pipeline`**: also rejected by `migrate`; legacy `.json` accepted.
- **`-i/--input`**: a file or directory; also rejected by `migrate`; a tree
  of stores is valid process input, and `--output` equal to `--input` runs in
  place (links the OME-Zarr how-to); other overlaps refused
  (`phenotypicCLI.py:2858-2873`).
- **`--bit-depth`**: was "Force bit depth"; now says when to pass it (help
  text).
- **`--force-local`**: was "even if SLURM is available"; the CLI never
  auto-detects SLURM, it ignores `--slurm`.
- **`--dry-run`**: now the help's definition, and `--mode migrate --dry-run`
  is accepted (`phenotypicCLI.py:2832-2840`); its SLURM form submits and
  exits `4`.
- **`--sample`**: rejected by measure and with `--image-manifest`.
- **`--retry-failures`, `--restart`, `--overwrite`**: measure refuses each;
  `--restart`/`--overwrite` are mutually exclusive (`:3016-3019`); in-place
  refuses `--overwrite`; both refuse a delete that reaches a run input.
- **Continuation and Recovery intro**: which settings a continuation must
  match, and the `Cannot continue` exit `1` (`:3439-3457`).
- **`--slurm`**: `time` was "an integer number of minutes"; it also takes
  `HH:MM:SS` and `D-HH:MM:SS` (`sdk_/slurm/_sbatch.py:27-67`).
- **GPU Staging intro** ("These flags tune Stage 2") and **`--gpu-slurm`**
  (explicit `slurm_gpus_per_node=0`, `_cli_staged_slurm.py:140-160`).
- **`--study`**: was "silently ignored by recompile"; it has no effect in
  recompile, process or migrate (process exits before the finalizer reads it,
  `phenotypicCLI.py:4497`, before `:4514`).
- **`--skip-validation`**: was "Skip pipeline validation"; now the help's
  definition plus the refusals it does not skip.

Checked and unchanged: `-o`, `--image-type`, `--nrows`, `--ncols`,
`--detect-mode`, `--ext`, `--njobs`, `--checkpoint-interval`,
`--gpu-shards`, `--gpu-workers-per-gpu`, `--overlay-alpha`,
`--no-dataset-column`, `--metadata`, `--no-qc`, and the `full`, `measure`,
`recompile` mode entries.

### Code versus brief or `CLAUDE.md`

1. **The brief said `auto` gives `gpu` on "a local CUDA device".** The code
   does not: `resolve_embed_stage` returns `inline` for any non-SLURM run
   (`_cli_embed_stage.py:257`), and `prepare_stage4_environment` says "a
   local `auto` never resolves `gpu`". A local Stage 4 needs an explicit
   `--embed-stage gpu`. The page follows the code, as `embeddings.md` already
   did. A `GpuDetector` counts as a GPU profile only in `--mode full`; in
   measure only `--gpu-slurm` does.
2. **Root `CLAUDE.md` lists `PROCESS_LAYER_SEMANTICS_REVISION` up to `4`;**
   the code is at `6` (`_cli_failure_tracker.py:337-344`: `5` process mode
   runs `meas` embedders, `6` embedding binding). Root `CLAUDE.md` also
   calls the mirror `measurements.{csv,parquet}`; the code writes
   `measurements.tsv` (`sdk_/_io_constants.py:464`). Neither changed here.
3. **A code inconsistency, not changed:** a continuation rewrites
   `processing_state.json` config without `process_format`
   (`phenotypicCLI.py:4264-4300`; `create_initial_state` records it,
   `_cli_state_management.py:389`). `validate_resume_compatibility` skips an
   absent key (`:549-563`), so the format check fires only on the first
   continuation; after that only the work id catches a switch. The page's
   wording ("never reuses outputs of the other kind") holds either way.
4. **`--help` layout:** the command docstring's `recompile`/`process` lines
   are re-wrapped by Click into one run-on paragraph ("`--input or
   --pipeline ...   process Apply-only export`"); the mode list lacks a
   `\b` guard there. Cosmetic.
5. `tutorials/pages/cli_modes.md`'s mode table still describes `migrate` as
   only "A legacy `.h5` output tree converted to OME-Zarr stores, in place".
   Out of scope for a reference refresh.

### Verification

- **Docs build**, Slurm job 32698522 on `short`, detached worktree
  `gate-worktrees/docs-cliref-aa8313f7f`, `-D nbsphinx_execute=never`:
  `sphinx rc=0`, **722** warnings. The normalised warning list (worktree
  prefix and line numbers stripped, sorted) is identical to `72ed8bae7`'s:
  **delta 0**, none on `cli_reference.rst`. Log and HTML under
  `/bigdata/exfab/anguy344/gate-results/guiplan/docs-cliref/`.
- **Rendered HTML** (`html-aa8313f7f/api_reference/cli_reference.html`), read
  as text: every new and corrected entry renders as a definition-list item;
  the `--layer` bullets and the `--embed-stage` bullets render as lists; the
  new **Migrate Options** heading is present; the links to `zarr_storage`,
  `migrate_ome_zarr` and `embeddings` resolve to existing pages. Reading it
  is what found the `--random-seed` placement fixed in `4bade6859`.
- **Doc-pinning tests**, job 32698523 at `aa8313f7f`:
  `tests/unit/test_docs_preflight_codes.py`, `test_docs_staged_cli.py`,
  `test_docs_foundation.py`, `tests/unit/ci/test_doc_links_resolve.py`,
  `tests/unit/docs/`: **54 passed in 26.47s**.
- `4bade6859` was not rebuilt: it moves two whole entries, and the sorted
  line sets of the two commits are identical.
