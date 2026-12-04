# Track a Run with DVC

Make a PhenoTypic run a [DVC](https://dvc.org) pipeline stage, so that the
inputs, the pipeline parameters, the outputs and the run's summary metrics are
versioned together. This page starts with a quick start, then covers a local
stage, a SLURM stage, a process-mode stage, reading metrics and parameters,
changing parameters, curating results in the GUI, and returning to an earlier
revision. The exit codes a stage acts on are summarised
{ref}`below <dvc-exit-codes>` and listed in full in the
{ref}`CLI reference <cli-exit-codes>`.

(dvc-install)=
## Install DVC

DVC is not a dependency of PhenoTypic, and PhenoTypic never imports it. Install
it **into the same environment as PhenoTypic**, so that `dvc repro` and the
`python -m phenotypic` it runs see the same installation:

- **With uv** (recommended), from the project that depends on PhenoTypic:

  ```bash
  uv add --dev "dvc>=3,<4"
  ```

  `--dev` records DVC as a development tool rather than a dependency of your
  analysis code, and `uv.lock` pins its exact version, so a collaborator who
  runs `uv sync` gets the DVC that wrote your `dvc.lock`. Run it as
  `uv run dvc ...`.
- **Without uv**, activate the environment PhenoTypic is installed in and run
  `pip install "dvc>=3,<4"`. Then run `dvc ...` and drop the `uv run` prefix
  from the commands on this page.
- **For a one-off command** without changing the project, `uvx --from
  'dvc>=3,<4' dvc ...` runs DVC from a temporary environment of its own. The
  stage commands then need their `uv run` prefix, as explained next.

The commands on this page were checked against DVC 3.67.1.

**Every stage command starts with `uv run`.** A stage runs with DVC's own
environment, and a DVC run through `uvx` puts its own Python first on `PATH`,
even when your project's environment is activated. A bare
`python -m phenotypic` then starts a Python without PhenoTypic
(`No module named 'phenotypic'`). A bare `phenotypic-wait` is found only when
your environment is activated, and even then the `python` it launches after
`--` is DVC's. `uv run` resolves both from the project's environment, and a
command `phenotypic-wait` launches inherits that `PATH`.

(dvc-quick-start)=
## Quick Start

You need a uv project in which `uv run python -m phenotypic --help` works, your
plate images under `data/` (one subfolder per dataset, as for any
`--input`), and a pipeline saved with `pipeline.to_json("pipeline.pht-pipe.json")`.

1. Install DVC (see {ref}`above <dvc-install>`) and set up the repository:

   ```bash
   uv add --dev "dvc>=3,<4"
   git init                 # skip if the project is already a Git repository
   uv run dvc init          # stages .dvc/config, .dvc/.gitignore and .dvcignore
   git add pyproject.toml uv.lock
   git commit -m "Initialize DVC"
   ```

2. Version the images in DVC's cache rather than in Git:

   ```bash
   uv run dvc add data
   git add data.dvc .gitignore
   ```

3. Write `dvc.yaml`. The stage in {ref}`dvc-local-stage` is a complete one;
   for a cluster run use {ref}`dvc-slurm-stage` instead.

4. Run it, then commit what DVC recorded:

   ```bash
   uv run dvc repro
   git add dvc.yaml dvc.lock out/.gitignore pipeline.pht-pipe.json
   git commit -m "First run"
   ```

   `dvc.lock` records the hashes of the inputs, the pipeline file and the
   outputs; `out/.gitignore` keeps the outputs out of Git.

5. Read the summary (see {ref}`dvc-read-results`):

   ```bash
   uv run dvc metrics show
   ```

6. Re-run after a change:
   - **New images:** run `uv run dvc add data`, then `uv run dvc repro`. The run
     continues, processing only the images it has not seen.
   - **A changed pipeline:** a plain `dvc repro` is refused; see
     {ref}`dvc-change-parameters`.
   - **Nothing changed:** `dvc repro` skips the stage
     (`Stage 'run' didn't change, skipping`).

   Then commit `dvc.lock` (and `data.dvc` or the pipeline file) again.

To return to an earlier revision, `git checkout` it and run
`uv run dvc checkout`; see {ref}`dvc-checkout`. After curating results in the
GUI, run `uv run dvc commit -f`; see {ref}`dvc-after-curation`.

(dvc-three-outputs)=
## The Three Outputs

A run writes three directories under `--output`, and nothing else at the root
(process mode differs: see {ref}`dvc-process-mode`):

| Out | Holds |
|---|---|
| `out/deliverables` | measurements, analysis, dashboards, QC, `metrics.json`, `schema.json` |
| `out/results` | one OME-Zarr store per image |
| `out/.phenotypic` | machine state: progress, failure journal, event log, pipeline copy |

Declare all three with `persist: true`. Continuation, figure run folders and
embeddings depend on outputs surviving a re-run, and DVC deletes a stage's outs
before running it unless they are persisted. `--overwrite` remains the only
thing that wipes an output.

DVC treats a declared out that is missing after the command as a failure:

```text
ERROR: failed to reproduce 'run': output 'out/results' does not exist
```

(exit code 255). An existing but empty out only warns
(`WARNING: 'out/results' is empty.`). PhenoTypic creates all three outs in every
mode except process mode, even when every image fails, so a stage whose images
all fail ends with the run's own exit code (see {ref}`dvc-exit-codes`) and not
with this error. A process-mode stage declares a different out; see
{ref}`dvc-process-mode`.

(dvc-local-stage)=
## A Local Stage

```yaml
# dvc.yaml
stages:
  run:
    cmd: uv run python -m phenotypic -i data -o out -p pipeline.pht-pipe.json --njobs 16
    deps:
      - data
    params:
      - pipeline.pht-pipe.json:
    outs:
      - out/deliverables:
          persist: true
      - out/results:
          persist: true
      - out/.phenotypic:
          persist: true

metrics:
  - out/deliverables/metrics.json

plots:
  - out/deliverables/measurements.tsv:
      x: Metadata_ImageName
      y: Size_Area
```

- `params: - pipeline.pht-pipe.json:` with no keys tracks every key in the file.
- `metrics:` and `plots:` are top-level sections. They may point inside an out,
  so they do not create overlapping outputs.
- The plot columns are examples. `Metadata_ImageName` is in every mirror;
  `Size_Area` exists only when the pipeline has a `MeasureSize` measurer. Plot
  a column your own run produced.
  `dvc plots` reads CSV, TSV, JSON and YAML but not Parquet, so point it at
  the TSV tables.

The tables are TSV, and curation in the GUI rewrites both `measurements.parquet`
and `measurements.tsv`, so a curated edit reaches the TSV you plot. Excel
opens a `.tsv` through its import dialog (Data > From Text/CSV, or File > Open
with "All Files"), not by double-click on every platform. Three points follow:

- **`measurements.csv` is retired.** No run or curation writes it. A tree
  written before this change keeps its old `measurements.csv` until its next
  finalize or curation, which unlinks it after the TSV is published.
- **After upgrading, curate once (or re-run) a tree that an older GUI
  curated.** Until then its `measurements.tsv` holds the **uncurated** rows,
  because the older GUI wrote the curation to the CSV and the Parquet only.
  PhenoTypic's own readers use the Parquet and are unaffected; DVC `plots:` and
  anyone opening the TSV are not.
- **A failed TSV write during finalize keeps the previous text mirror.** The
  run is then not published, so no PhenoTypic reader trusts it, but
  `measurements.tsv` can still hold rows from an earlier run (possibly another
  pipeline or `--metadata`). The next successful finalize replaces it.

Run it:

```bash
uv run dvc repro
```

(dvc-metrics)=
### Metrics and the column schema

`deliverables/metrics.json` is written when the run finalizes. Its keys:

```json
{
  "images": {"accepted": 3, "failed": 1, "succeeded": 2},
  "metadata": {"phantoms": 0},
  "objects": {"measured": 180},
  "phenotypic_version": "0.21.0",
  "pipeline_sha256": null,
  "schema_version": 1
}
```

`pipeline_sha256` is the digest of the pipeline that produced every aggregated
table, and it **may be `null`**: it is `null` whenever the tables do not all
record the same pipeline digest or do not record one. Do not rely on a value.
When an embedding step ran, an `embeddings` block adds `{rows, stale_skipped}`
per entry.

After a `--mode measure` run, `images.failed` counts the images whose
re-measure failed in that run, so it agrees with the exit code `3`, and
`images.succeeded` leaves them out. A re-measure that fails before it replaces
the image's table leaves the store as it was, so that image's **previous**
measurements are still in the tables.

`deliverables/schema.json` lists every column of each published table with its
dtype, producing measurer, and `MeasurementInfo` description.

Both files are byte-stable: no timestamps, sorted keys, so identical runs give
identical bytes and `dvc metrics diff` is meaningful.

(dvc-read-results)=
### Read metrics, parameters and plots

```bash
uv run dvc metrics show     # metrics.json of the workspace, one column per key
uv run dvc metrics diff     # what changed since the last commit
uv run dvc params diff      # which pipeline parameters changed since the last commit
uv run dvc plots show       # writes dvc_plots/index.html from the plots: section
uv run dvc status           # whether the stage is up to date, and why not
```

`dvc params diff` names each parameter by its path in the pipeline file, for
example `pipe_cfgs.detect.params.ignore_zeros`: `pipe_cfgs.<OpKey>` for an
operation under the pipeline's `ops`, and `meas.<key>` for a measurer. Give one
revision (`uv run dvc params diff HEAD~1`) to compare it with the workspace, or
two to compare two commits; `dvc metrics diff` takes the same arguments. DVC 3
has no `dvc params show`; `dvc params diff` is the command.

(dvc-slurm-stage)=
## A SLURM Stage

A SLURM run returns exit code `4` at submission, long before it finishes. DVC
hashes a stage's outs the moment its command exits, and it fails a stage whose
command exits non-zero. So a SLURM stage is one command: `phenotypic-wait`
launches the submission itself, then waits for the run to end.

```yaml
stages:
  run:
    cmd: uv run phenotypic-wait --output out -- python -m phenotypic -i data -o out -p pipeline.pht-pipe.json --slurm slurm_partition=intel --slurm mem_gb=16 --slurm time=240
    deps:
      - data
    params:
      - pipeline.pht-pipe.json:
    outs:
      - out/deliverables:
          persist: true
      - out/results:
          persist: true
      - out/.phenotypic:
          persist: true
```

Everything after `--` is the submit command. `phenotypic-wait` runs it as a
child process (no shell) in its own working directory, environment and
terminal, so the bare `python` after `--` is the one `uv run` put first on
`PATH`. It then acts on the child's exit code:

- `4` (submitted): it waits for the run, as described below;
- `0` or `3` (the command ran locally and already finished): returned as-is,
  with no waiting;
- any other code is returned as-is, and nothing is waited for. A submit killed
  by signal N returns `128 + N`, the shell's convention; a submit command that
  cannot be found returns `127`.

It refuses to launch, with a usage error (exit `2`), when:

- nothing follows `--`;
- the submit command names an output (`-o`/`--output`) that resolves to a
  different directory from `--output` (a relative path resolves against the
  current directory, which the child shares);
- the submit command runs `--mode migrate`.

Only the options after the program `phenotypic` (`python -m phenotypic …` or the
`phenotypic` console script) are read, so a wrapper's own options before it,
such as `srun -o slurm.log`, are not taken as the run's. A command that runs no
`phenotypic` program by name, such as a wrapper script, is launched unchecked.
`--timeout-seconds` bounds the wait, never the submit.

**If a job of `--output` is already running**, `phenotypic-wait` does not launch
the submit. It prints that it is attaching, names the run's lifecycle
generation and active jobs, and waits for that run exactly as after a `4`. Only
one SLURM run per output can be live, so this is the run the stage started
earlier. The waiter cannot check that it uses the same pipeline; the message
names the generation so you can.

If you submit separately, `phenotypic-wait --output out` without `--` only
waits. In a `dvc.yaml` that form needs the submit to count as success, because
DVC stops a `cmd` list at the first command that exits non-zero:
`cmd: ["uv run python -m phenotypic ... --slurm ...; test $? -eq 4", "uv run phenotypic-wait --output out"]`.

Once the run is submitted, `phenotypic-wait` polls the scheduler and the run
state every `--poll-seconds` (default 60) and exits with the code the run would
have returned locally:

- `0` once this submission published and no image failed terminally;
- `3` once it published, some images failed terminally, every accepted
  image has a result (a success or a terminal failure), **and the published
  outputs still cover the run** (see {ref}`dvc-accept-failures` to complete the
  stage anyway). A run where every image failed published nothing and is `3`
  as well;
- `5` when no job is alive and the run **ended without finishing**. The waiter
  prints one line that says why and what to run next: images that were never
  attempted, a finalizer that failed or never ran, a cancelled run, outputs
  that no longer cover the run (for example because the finalizer left out a
  store it could not project), or every image failed after a `--restart` that
  kept an earlier run's results. Most say to re-run the same command; every
  line and its remedy is listed under {ref}`phenotypic-wait exit codes
  <cli-wait-exit-codes>`;
- `6` after `--timeout-seconds` (default: wait indefinitely). Nothing is
  cancelled;
- `1` when the poll itself fails five times in a row (an unreadable state file,
  a scheduler command that raises); each failure is printed and retried first.
  `130` when the waiter is interrupted. Neither cancels anything, and the run
  goes on.

Details that matter:

- **After cancelling a SLURM run and continuing it locally, use the CLI's own
  exit code, not `phenotypic-wait`'s.** The waiter reads the fence on disk at its
  first poll, a local run writes none, and so the waiter keeps following the
  cancelled generation and can exit `5` even though the local run exits `3`.
- "Published" is bound to **this submission's lifecycle generation**, read at the
  first poll. A re-submission whose finalizer dies does not read as published
  because an earlier run's outputs still match.
- A `--mode measure` resubmission keeps no run state, so its terminal failures
  are counted from the failure journal rows its own jobs wrote. It exits `3`
  when one of its images failed, as a local `--mode measure` does.
- Any live job keeps it waiting. A scheduler that cannot be queried also keeps it
  waiting; it never guesses.
- It never aggregates, publishes or cancels, and the only thing it submits is
  the command you give it after `--`. Its only write is
  refreshing `.phenotypic/verification_cache.json`, which the run-state check
  already does and which is harmless.
- Ctrl-C (or DVC's interrupt) while the submit runs waits for the submit to
  exit, so it can record what it submitted, and returns the submit's code
  without waiting for the run. Run the same command again to attach to it.
- It does **not** serve `--mode migrate`.

(dvc-repro-in-slurm)=
### Run `dvc repro` itself inside a Slurm job

Head nodes kill long-running processes, and the waiter may poll for days. Run the
whole `dvc repro` inside a small, long-walltime job:

```bash
sbatch --partition=intel --cpus-per-task=1 --mem=4G --time=7-00:00:00 \
    --output=dvc-repro-%j.log --wrap='uv run dvc repro'
```

**If that job hits its walltime**, or DVC is killed, the SLURM run keeps going
without anything waiting for it, and DVC records nothing. Submit the same
`sbatch` line again. The stage's `phenotypic-wait` finds the run's jobs still
active, attaches to that run instead of submitting a second one, and the stage
completes when the run ends. If the run ended in the meantime, the stage
launches the submit again, which is an ordinary continuation: with every image
done it exits `0` or `3` at once, and otherwise it submits only what is left,
which the waiter then waits for.

(dvc-process-mode)=
## A Process-Mode Stage

`--mode process` exports one layer per image and mirrors the input tree. It
writes no `deliverables/` and no `results/`: the exported layers sit under the
output root itself, beside `.phenotypic/`. So the out is the whole `out` root:

```yaml
stages:
  export:
    cmd: uv run python -m phenotypic --mode process --layer gray -i data -o out -p pipeline.pht-pipe.json --njobs 16
    deps:
      - data
    params:
      - pipeline.pht-pipe.json:
    outs:
      - out:
          persist: true
```

(There is no `metrics:` here: process mode produces no `metrics.json`.)

**An in-place process run is not a DVC stage.** When `--output` equals
`--input`, the input tree would also be the out, and a DVC stage must write new
stores rather than rewrite its own dependency.

## Cache Type

Keep DVC's default `cache.type`, `reflink,copy`. Reflinks need Btrfs, XFS or OCFS2,
so on GPFS this resolves to **a copy**: every out is copied into the cache once,
and checked out by copy again. That is the cost of the default.

`hardlink` and `symlink` are unsupported. DVC makes linked files read-only, and
`.phenotypic/` holds files appended in place by concurrent writers (the
failure journal, the event log, the SLURM ledger), as do some files under
`deliverables/` (the QC database, GUI curation). The run preflight warns
(`PF-DVC-LINKED-CACHE`) when the enclosing project selects either link type. It
reads only the project's `.dvc/config` and `.dvc/config.local`, not the global or
system DVC config, so set the type in the project.

## Should `results/` Be Cached?

A directory out is hashed file by file and copied into the cache. On a large run
that is the dominant cost. It was measured, not guessed: a bounded subset of a
real run (303 of 6,657 stores, 17,101 files, 60.16 GB; one cold node, DVC 3.67.1,
default copy cache) gave:

| Step | Measured (303 stores) | Extrapolated to 6,657 stores |
|---|---|---|
| `dvc add out/results` | 1,909.7 s | about 11.7 h |
| `dvc status`, cold | 13.7 s | about 5.0 min |
| `dvc status`, warm | 6.1 s | about 2.2 min |
| `dvc commit` after one modified file | 10.4 s | about 3.8 min |
| Cache size | 60.12 GB | about 1.32 TB |

The extrapolation is linear by store count and assumes uniform stores; the
`status` and `commit` figures are upper bounds because DVC re-hashes only what
changed.

For a tree of this size, set `cache: false` on `out/results`:

```yaml
    outs:
      - out/deliverables:
          persist: true
      - out/results:
          persist: true
          cache: false
      - out/.phenotypic:
          persist: true
```

DVC still records the out's hash in `dvc.lock` and still detects changes, but
the stores are not copied into the cache, saving about 1.3 TB. **This does not
make the first hash free.** The split of the measured `add` time between hashing
and copying was not measured, so `cache: false` saves the copy only. The first
hash of a full tree still costs part of that time. Note also that
`cache: false` on any out disables DVC's run cache for the stage, and an
uncached out cannot be restored by `dvc checkout`. For small runs, keep the
default. Keep `deliverables` and `.phenotypic` cached either way.

(dvc-change-parameters)=
## Change Parameters

The pipeline JSON is the stage's params file, so editing it makes the stage
out of date:

```text
$ uv run dvc status
run:
	changed deps:
		pipeline.pht-pipe.json:
			modified:           pipe_cfgs
```

**The stage's own command cannot run a changed pipeline over the outputs it
already wrote.** PhenoTypic refuses to continue a run with a different
pipeline, so a plain `dvc repro` fails, and DVC records nothing:

```text
Error: Cannot continue - Pipeline contents changed since the original run
ERROR: failed to reproduce 'run': failed to run: uv run python -m phenotypic -i data -o out -p pipeline.pht-pipe.json --njobs 16, exited with 1
```

`dvc exp run -S 'pipeline.pht-pipe.json:pipe_cfgs.detect.params.ignore_zeros=true'`
edits the file and then runs the same command, so it fails the same way once
the output holds a run.

Run the stage's command with `--restart`. Keep other writers out of `out/`
until the restart, verification, and DVC commit finish. `dvc commit -f` records
the files currently in the workspace, so verify that they came from the new
run before calling it.

Define these shell helpers. The first reads the restart epoch, processing
generation, and SLURM generation from the output. The second commits only
after the waiter confirms the same run and the aggregate proof is current.

```bash
run_identity_token() {
  uv run python -c '
from pathlib import Path
from sys import argv

from phenotypic.sdk_ import run_identity

identity = run_identity(Path(argv[1]))
if identity is None or not identity.processing_generation:
    raise SystemExit("No readable processing generation")
scheduler_epoch = identity.scheduler_epoch or "-"
print(f"{identity.restart_epoch}:{identity.processing_generation}:{scheduler_epoch}")
' "$1"
}

commit_verified_restart() {
  local expected=$1
  shift
  test "$(run_identity_token out)" = "$expected" &&
    uv run phenotypic-wait --output out "$@" &&
    test "$(run_identity_token out)" = "$expected" &&
    uv run python -c '
from pathlib import Path

from phenotypic.sdk_ import aggregate_proof_is_current

if not aggregate_proof_is_current(Path("out")):
    raise SystemExit("No current aggregate publication for the restart")
' &&
    uv run dvc commit -f run &&
    git add dvc.lock pipeline.pht-pipe.json &&
    git commit -m "Detect with ignore_zeros"
}
```

For a local stage, use the stage's local options. The waiter checks current
publication after the command exits. Each check must pass before DVC records
the new parameters and outputs.

```bash
(
  set -e
  before=$(run_identity_token out)
  uv run python -m phenotypic -i data -o out -p pipeline.pht-pipe.json --njobs 16 --restart
  after=$(run_identity_token out)
  test "${after%%:*}" -gt "${before%%:*}"
  commit_verified_restart "$after"
)
```

- `--restart` clears the machine state under `out/.phenotypic/` and processes
  every image again with the new pipeline. The stores and `deliverables/` stay
  in place and are rewritten as each image and the finalize complete.
- `dvc commit` without `-f` refuses a stage that changed
  (`unable to commit changed stage: 'run'. Use -f|--force to force.`). Afterwards `dvc status` reports the stage up to date, and
  `dvc params diff` and `dvc metrics diff` compare the new run with the last
  commit.

For a SLURM stage, wait separately for any earlier run to drain before starting
the restart. Use the stage's SLURM options and submit directly inside a SLURM
job as in {ref}`dvc-repro-in-slurm`. The `phenotypic-wait ... -- <command>`
form can attach to an earlier live run and skip the new command. After the
direct submission returns `4`, save its new identity in a receipt under the
Git metadata directory. This keeps it available if the wrapper job times out.

```bash
(
  set -e
  receipt=$(git rev-parse --git-path phenotypic-dvc-restart)
  if test -e "$receipt"; then
    printf 'A restart receipt already exists at %s. Resume that wait first.\n' "$receipt" >&2
    exit 1
  fi
  before=$(run_identity_token out)
  submit_status=0
  uv run python -m phenotypic -i data -o out -p pipeline.pht-pipe.json --restart \
    --slurm slurm_partition=intel --slurm mem_gb=16 --slurm time=240 || submit_status=$?
  test "$submit_status" -eq 4
  after=$(run_identity_token out)
  test "${after%%:*}" -gt "${before%%:*}"
  test "${after##*:}" != '-'
  test "${after##*:}" != "${before##*:}"
  (set -C; printf '%s\n' "$after" > "$receipt")
)
```

Then run this wait-and-commit block. If the wait times out, rerun only this
block. The receipt remains until verification and commit succeed.

```bash
(
  set -e
  receipt=$(git rev-parse --git-path phenotypic-dvc-restart)
  expected=$(cat "$receipt")
  commit_verified_restart "$expected"
  rm -- "$receipt"
)
```

The examples require exit `0`. To accept a finished run with terminal image
failures, explicitly allow exit `3` from the local restart and use
`--accept-failures` as the second argument to `commit_verified_restart`.
The identity and aggregate checks still apply. A run with no published
aggregate cannot be committed through this recipe.

Do not put `--restart` in the stage's `cmd`. DVC re-runs the stage for any
changed dependency, and with `--restart` every such run processes every image
again: a few new images in `data/` would re-run the whole dataset instead of
continuing, and a SLURM stage relaunched after its `dvc repro` job hit its
walltime would start the run over instead of returning at once.

When you edit the file by hand, the path DVC shows for a value is
`pipe_cfgs.<OpKey>.params.<field>`, where `<OpKey>` is the key the operation has
in the pipeline's `ops`. An op key that contains a `.` cannot be addressed with
`dvc exp run -S`, because DVC splits the path on dots.

(dvc-after-curation)=
## After Curation in the GUI

Curating results in the GUI changes files inside `out/deliverables`, so
`dvc status` reports that out as modified. That is intended. Record the curated
state, and commit the updated lock file:

```bash
uv run dvc commit -f
git add dvc.lock
git commit -m "Curated"
```

The `-f` is needed: DVC 3.67.1 refuses a plain `dvc commit` of a stage whose
outs changed (`unable to commit changed stage: 'run'. Use -f|--force to
force.`) even when its command and dependencies did not.

Curated edits reach `measurements.tsv` and `measurements.parquet` alike.

**Curate after the last `dvc repro`.** A re-run of a stage whose run has failed
images re-finalizes and reseeds the mirror **without** your curation. The
labels survive in `deliverables/qc/curation_labels.parquet`, and the viewer
re-applies them at its next curation write, but until then the mirror shows the
uncurated rows. A complete run's re-run is a no-op and keeps the curated mirror.

**Never run the same output from the CLI and the GUI at once.** Nothing
records a local CLI run's liveness, so the GUI cannot see it and may claim an
output a CLI process is still writing.

Don't curate an output while a local CLI run is re-running it. If you did, run
the same command again once it finishes, then curate once more: your labels are
kept.

(dvc-exit-codes)=
## Exit Codes

The exit code is a contract: a DVC stage acts on it without parsing logs. The
reference table, with each code's meaning by mode, every `phenotypic-wait`
code, and every line the waiter prints when it exits `5`, is
{ref}`Exit Codes in the CLI reference <cli-exit-codes>`. What each code does
to a DVC stage:

| Code | Stage outcome |
|---|---|
| `0` (`COMPLETE`) | succeeds; DVC writes `dvc.lock` |
| `3` (`COMPLETE_WITH_FAILURES`) | fails, while the outputs of the images that succeeded stay on disk; see below, and {ref}`dvc-accept-failures` to complete it anyway |
| `4` (`SUBMITTED`) | fails at submission, long before the run ends, if the stage runs a SLURM submission directly; launch it through `phenotypic-wait` (see {ref}`dvc-slurm-stage`) |
| `5` (`ENDED_UNPUBLISHED`) | fails; the line the waiter printed above it says why, and what to run next |
| `1`, `2`, `6`, `130` | fails: an error, a refused option, a `--timeout-seconds` that elapsed, an interrupt |
| `255` | DVC's own code: a declared out is missing (see {ref}`dvc-three-outputs`) |

`phenotypic-wait --output out -- <submit>` returns the submit's own code
whenever the submit does not exit `4`, so any PhenoTypic code can come from it,
as can `128 + N` for a submit killed by signal N.

DVC treats any non-zero code as a failed stage, so by default `3` fails the
stage while the outputs of the images that succeeded remain on disk. DVC writes
no `dvc.lock` entry, and the next `dvc repro` runs the stage again, which exits
`3` again, because a recorded terminal failure is not retried.

(dvc-accept-failures)=
### Completing a stage that has terminal failures

A dataset with one plate that cannot be measured, such as an empty plate that
raises `NoObjectsError`, exits `3` on every run. To let its stage complete, add
`--accept-failures` to `phenotypic-wait`:

```yaml
    cmd: uv run phenotypic-wait --output out --accept-failures -- python -m phenotypic -i data -o out -p pipeline.pht-pipe.json --slurm slurm_partition=intel
```

A final `3` becomes `0`, after the waiter prints how many images failed
terminally. That holds whether the `3` came from the wait or from a submit that
ran locally, so the launch form also serves a **local** stage: drop the
`--slurm` options and keep the rest. No other code changes; `1`, `2`, `5` and
`6` still fail the stage, including a `5` for a run whose published outputs left
out an unreadable store.

What it costs:

- **DVC records the run as successful.** `dvc.lock` is written, `dvc status`
  reports the stage up to date, and downstream stages run on the images that
  succeeded. An image that failed in a full run is absent from every table;
  one whose `--mode measure` re-measure failed usually keeps its previous
  measurements (see {ref}`dvc-metrics`).
- **The failures are visible only in the outputs.** `metrics.json`'s
  `images.failed` holds the count, and `dvc metrics diff` shows it changing.
  The failures themselves are in `.phenotypic/terminal_failures.jsonl`.
- **A clean `dvc repro` does not retry them.** The stage is up to date, so
  nothing runs. To retry, add `--retry-failures` to the submit command, which
  changes the stage and makes DVC run it.

Without the flag, the exit-code contract is unchanged.

(dvc-checkout)=
## After `dvc checkout` of Another Revision

A `dvc checkout` restores `out/.phenotypic` from that revision along with the
other outs. What it restores is checked before it is trusted:

- A per-image record names the digests of the store it describes. A record
  restored beside a store it does not describe is rejected, and that image
  runs again. The outcome can be behind, never wrong.
- The lifecycle fence `out/.phenotypic/progress/slurm_lifecycle.json` may be
  restored as `active`, naming SLURM jobs from that revision's run. The next
  run asks the scheduler about those jobs rather than trusting the flag, so
  ended jobs do not block it.

That breaks down once SLURM has forgotten the jobs. After its `MinJobAge` and
`PurgeJobAfter` limits, `squeue` reports `Invalid job id` and `sacct` returns
no rows. PhenoTypic then cannot tell whether a job is running, and it never
calls an unknown job ended. Every run over that output refuses with
`Ledgered SLURM jobs are unverified: <ids>`, and `phenotypic-wait` waits
instead of attaching. There is no override flag. To recover by hand:

1. Confirm that none of the listed jobs is running, from a node where
   `squeue` works: `squeue --jobs <ids>` and `sacct -j <ids>`. Then confirm no
   unrecorded submission is queued:
   `squeue --noheader --format='%i|%k' | grep phenotypic:`.
2. Mark the restored fence inactive:

   ```bash
   uv run python - <<'PY'
   import json, pathlib
   fence = pathlib.Path("out/.phenotypic/progress/slurm_lifecycle.json")
   state = json.loads(fence.read_text(encoding="utf-8"))
   state["active"] = False
   fence.write_text(json.dumps(state, indent=2), encoding="utf-8")
   PY
   ```

Do **not** delete the file instead. Without a fence, every generation in the
job ledger is checked, so the same unverified jobs still refuse the run. The
next run replaces the inactive fence with its own.

## Reclaim Cache Space

Tracking `.phenotypic/` makes the cache grow: it changes on every run. Remove
cache entries no revision refers to with:

```bash
uv run dvc gc --workspace
```

`--workspace` keeps only what the current workspace uses; add `--all-branches`
or `--all-tags` to keep what other revisions need. Read `dvc gc --help` before
running it on a shared cache.
