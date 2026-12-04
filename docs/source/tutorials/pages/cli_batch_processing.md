# CLI Batch Processing

Process an entire directory of plate images using the PhenoTypic command-line
interface.

This is the condensed recipe for the default `full` mode. For what the other
three modes (`measure`, `recompile`, `process`) produce and which flags each
one accepts, see [CLI Execution Modes](cli_modes.md).

## Basic Usage

```bash
python -m phenotypic --mode full --pipeline pipeline.json --input /path/to/plates/ --output /path/to/output/
```

**Required path options:**

1. `--pipeline pipeline.json` — Pipeline configuration (created with `pipeline.to_json()`)
2. `--input /path/to/plates/` — Folder containing plate images
3. `--output /path/to/output/` — Where results are saved

## Grid Plates

`--image-type` already defaults to `GridImage`; pass `--nrows` / `--ncols` to
set the grid. Without them the pipeline's grid preset is used, falling back to
8 × 12. A pipeline that presets both `nrows` and `ncols` lays out that grid
again when it measures, so a full run refuses flags that disagree with it:
match the preset, or remove it from the pipeline file.

```bash
python -m phenotypic --mode full --pipeline pipeline.json --input /plates/ --output /output/ \
    --image-type GridImage --nrows 8 --ncols 12
```

## Parallelism

```bash
python -m phenotypic --mode full --pipeline pipeline.json --input /plates/ --output /output/ --njobs 4
```

Omit `--njobs` to use all available CPU cores. Each worker loads its own
copy of any model the pipeline runs, so memory grows with `--njobs`: a
`MeasureDinoEmbedding(size="base")` is about 350 MB per worker.

## Continue After Interruption

```bash
python -m phenotypic --mode full --pipeline pipeline.json --input /plates/ --output /output/
```

Run the same command again to continue compatible unfinished work. Add
`--retry-failures` to also re-process images that previously failed, instead of
skipping them.

## Testing

```bash
# Dry run: validate pipeline and list images without processing
python -m phenotypic --mode full --pipeline pipeline.json --input /plates/ --output /output/ --dry-run

# Process 5 random images per dataset as a test
python -m phenotypic --mode full --pipeline pipeline.json --input /plates/ --output /output/ \
    --sample 5 --random-seed 42
```

`--sample` draws N images from *each* dataset (each first-level subdirectory of
`--input`). Pass `--random-seed` to draw the same subset every time.

## Exit Codes

A script can act on the exit code instead of reading the log:

| Code | Meaning |
|---|---|
| `0` | finished, no image failed |
| `1` | an error stopped the run; the message says what to do |
| `2` | a refused option, before anything was written |
| `3` | finished, but some images failed and are left out of the outputs |
| `4` | submitted to SLURM (`--slurm`); not finished yet |

With `--slurm` the command returns `4` as soon as the jobs are queued. To wait
for the run and get its own code (`0`, `3`, or `5` when it ended without
finishing), run `phenotypic-wait --output /path/to/output/`. Every code, by mode,
and every message `phenotypic-wait` prints, is in the
{ref}`exit-code reference <cli-exit-codes>`.

## Track Runs with DVC

To version the inputs, the pipeline parameters and the outputs together, and
re-run only what changed, make the command a DVC stage: see
[Track a Run with DVC](../../how_to/pages/dvc.md).

## Embedding on GPUs

A pipeline's `MeasureDinoEmbedding` steps can run on GPUs, in a **Stage 4**
after each image's store is final, instead of beside the other measurers:

```bash
python -m phenotypic --mode full --pipeline pipeline.json --input /plates/ --output /output/ \
    --slurm slurm_partition=intel \
    --gpu-slurm slurm_partition=exfab --gpu-slurm slurm_account=exfab --gpu-shards 2
```

`--embed-stage {auto,gpu,inline}` chooses, and defaults to `auto`:

| Run | `auto` resolves to |
|---|---|
| SLURM, with a `GpuDetector` in the pipeline or `--gpu-slurm` given (`--mode measure`: `--gpu-slurm` only) | `gpu` |
| SLURM without either, any local run, `--mode process` | `inline` |
| an embedder pinned to `device="cpu"`, or one that is not a `MeasureDinoEmbedding` | `inline`, with a note |

- **Refusals** (each one usage-error line, exit `2`, before anything is
  written): `--embed-stage gpu` with `--mode process`; `--embed-stage gpu` with
  an embedder pinned to the CPU or with no GPU encoder; and a continuation given
  an explicit `--embed-stage` other than the one its run started with. Under
  `auto` a continuation keeps the stage its run started with.
- **Resources:** Stage 4 runs on the `--gpu-slurm` profile, one whole GPU per
  task, with `--gpu-shards` tasks. Each GPU shard pays one model load, measured
  at about 40–300 s with cached weights, so prefer few `--gpu-shards` for a small run.
  Pre-stage the weights and set `HF_HUB_OFFLINE=1`, and pin `revision=` on the
  embedder.
- **Locally**, `--embed-stage gpu` checks for a usable CUDA device before Stage 1
  and exits `1` without one. The check imports torch, so a `--dry-run` with that
  flag pays the import too. `CUBLAS_WORKSPACE_CONFIG` may be unset (the CLI sets
  `:4096:8`), `:4096:8` or `:16:8`.
- **Waiting:** `phenotypic-wait` returns only after every job of the submission
  has ended, the last recovery controller included. Stage-1 and Stage-3 tasks
  killed without a result are resubmitted; after two retry rounds that change
  nothing the run ends with exit `5`.
- **`--mode measure --embed-stage gpu`** re-embeds a finished run. Exit `0` means
  every image was re-measured and re-embedded; an image left neither re-embedded
  nor recorded as failed makes the pass exit `5`, and the finalizer's log names
  it (locally, exit `1`). An unpinned `revision` reuses the run's recorded
  commit; pin `revision=` to move. A measure step killed before it finished is
  re-run, never certified. Concurrent local invocations over one `--output` are
  unsupported, as before.
- **Two known limitations:** an image whose objects sprawl across the plate gives
  multi-thousand-pixel crops whose preparation can take minutes per image (up to
  about 35 min for one image in the live smoke); every round still makes some
  progress, so the stall rule never ends such a run. And an image that crashes
  its shard every round (for example by exhausting the host's memory) ends the
  run with exit `5` once only it remains, and a re-run repeats that.

The full guide, with the measured repeatability across GPUs and the exit codes,
is [Embed colonies on GPUs](../../how_to/pages/embeddings.md).

## Run Preflight Checks

Before any image is processed, and before anything under `--output` is created,
cleared, or submitted, the CLI runs a **run preflight**: read-only checks of
the pipeline, the environment, the cluster profile, the input files' headers,
the metadata CSV, and the output location. The preflight never decodes a
pixel, so a single bad image cannot make it fail.

Each problem is reported as a finding with a code, the affected paths, and a
remedy:

```text
✗ Error [PF-GRID-IMAGE]: grid operation(s) meas:spread require a GridImage, but the run uses --image-type Image; each such image would fail with GridImageInputError
    → Run with --image-type GridImage (and --nrows/--ncols for your plate layout), or remove the grid operations listed above.
```

- An **error** refuses the run. The CLI exits with status 1 and says that
  nothing under `--output` was changed.
- A **warning** is printed and the run continues.
- A finding about input files is an error when it affects every input, and a
  warning listing the affected files when it affects only some of them: the
  other images can still be processed.

`--dry-run` runs the same preflight, so it is the way to check a
configuration without starting a run. `--skip-validation` skips validation:
the execution-configuration check, the pipeline load check, and the run
preflight. It does not skip the checks that protect the output folder or that
the run cannot proceed without: the GPU placement refusal (a GPU detector in
a position the staged GPU engine cannot run), the refusal of a `--restart` or
`--overwrite` that would delete the run's own inputs, and the parsing of
`--metadata`, `--bit-depth`, and `--gpu-slurm` values.

`--metadata` must be a `.csv` or `.tsv` table; the delimiter follows the
suffix. Any other suffix is refused as a usage error (exit 2) in every mode.
Earlier releases read any suffix in `--mode full`, so a comma-separated
`plates.txt` that used to work must now be renamed `plates.csv`.

| Code | Reported when | Severity | Remedy |
|---|---|---|---|
| `PF-PIPELINE-LOAD` | The pipeline file cannot be read: invalid JSON, a duplicated key, or invalid parameters | error | Fix the pipeline file |
| `PF-CUSTOM-OP` | The pipeline names a class that is not in the `phenotypic` namespace | error | List a self-registering module in `PHENOTYPIC_PRELOAD_MODULES` |
| `PF-GRID-IMAGE` | A grid operation or grid measurer runs on images read as plain `Image` | by reach | `--image-type GridImage`, or remove the grid operations |
| `PF-GRID-PRESET` | The pipeline's `nrows` and `ncols` preset adds a grid finder, but images are read as plain `Image` | by reach | `--image-type GridImage`, or remove the preset |
| `PF-NO-DETECTOR` | A `full` run has no object detector in the pipeline's operations | error | Add a detector, or use `--skip-validation` if a custom operation writes the object map |
| `PF-MISSING-MODULE` | An operation needs a package that is not installed | error | Install the extra the message names |
| `PF-LICENSE` | A detector needs gated weights whose license the run has not accepted | error | `export PHENOTYPIC_ACCEPT_MODEL_LICENSE=<name>` |
| `PF-WEIGHTS-UNCACHED` | A detector's weights are not in the local cache | warning | Pre-download them on a node with network access |
| `PF-EMBED-REVISION-UNPINNED` | A `MeasureDinoEmbedding` the mode runs sets no `revision`, so each process loads the hub's latest weights and vectors may change between runs or workers | warning | Pin `revision` to a commit hash. With pre-staged weights and `HF_HUB_OFFLINE=1`, pinning is the only safe pairing: an online submitter resolves the hub's current commit, which a shard's older offline snapshot may not hold, so every shard fails and the run stalls (exit `5`) |
| `PF-SBATCH-REJECTED` | `sbatch --test-only` names a configuration fault in a profile the run submits: an invalid partition, account, QoS, GRES or option | error | Fix the option `sbatch` names |
| `PF-SBATCH-UNAVAILABLE` | A profile could not be confirmed: no `sbatch`, a timeout, a controller fault, or a failure a real submission may queue through (e.g. every node of the partition drained) | warning | Read `sbatch`'s message; a real submission still reports real failures |
| `PF-TIME-OVER-PARTITION` | The requested time exceeds the partition's `MaxTime` (for a partition list, per the cluster's `EnforcePartLimits`) | warning | Lower the time, or choose another partition |
| `PF-SLURM-LIMIT` | The staged GPU engine cannot fit the cluster's `MaxSubmitJobs` or array limit | error | Reduce `--gpu-shards`, or ask for a higher limit |
| `PF-GPU-PARTITION` | `sinfo` lists the GRES of the partition a GPU job runs in, and none is a GPU | error | `--gpu-slurm slurm_partition=<gpu-partition>` (or `--slurm` for `--mode process`) |
| `PF-EMBED-RESOURCES` | The Stage-4 GPU profile's `--mem` (or `--mem-per-cpu` times its CPUs) is below what its loader workers need for the largest input plate: one plate and its crops per worker, one worker per CPU after the first | warning | Raise `mem_gb` in `--gpu-slurm`, or lower `slurm_cpus_per_task` there |
| `PF-HEADER-UNREADABLE` | An input file's header cannot be read | by reach | Replace or remove the files listed |
| `PF-CHANNELS` | An input has 2, or 5 or more, channels, which `Image.imread` refuses | by reach | Convert the files to grayscale or RGB(A) |
| `PF-DETECT-MODE-GRAY` | A color `--detect-mode` is set, but inputs are grayscale | by reach | `--detect-mode gray`, or supply RGB images |
| `PF-RGB-OP-GRAY` | A color operation or measurer runs on grayscale inputs | by reach | Supply RGB images, or remove the color operations |
| `PF-BIT-DEPTH` | `--bit-depth` contradicts the depth the files store (JPEG is exempt: it is always read as 8-bit) | by reach | Drop `--bit-depth`, or set it to the stored depth |
| `PF-RAW-NO-RAWPY` | RAW inputs, but `rawpy` is not installed (it is not installed on Windows) | by reach | Install `rawpy`, or convert the RAW files to TIFF |
| `PF-STEM-COLLISION` | Two inputs in one dataset share a name without extension (e.g. `a.png`, `a.tif`) | error | Rename or move one file of each pair |
| `PF-META-PARSE` | The `--metadata` CSV does not parse | error | Fix the CSV |
| `PF-META-ALIAS` | The CSV has a legacy and a current spelling of one column, with conflicting values | error | Keep one spelling |
| `PF-META-NO-KEYS` | The CSV shares no column that identifies an image | error; warning when its keys may be measurement columns such as `Grid_RowNum`, or metadata the images carry themselves (PhenoTypic exports, custom operations) | Add an `ImageName` column; if the message says the table looks comma- or tab-separated, fix its suffix |
| `PF-META-DUP-KEYS` | A join key repeats in the CSV | as `PF-META-NO-KEYS` | Make each key unique |
| `PF-META-UNMATCHED` | Some images have no metadata row | warning | Add rows, or match `ImageName` to the file names |
| `PF-META-ORPHANS` | Some metadata rows match no image | warning | Expected for wells that grew nothing |
| `PF-META-UNVERIFIED` | The CSV joins on columns only measurements carry | warning | None needed; the join is checked at finalization |
| `PF-REF-NO-TABLE` | The pipeline has an operation that reads reference metadata (e.g. `SubtractBlank`), no `--metadata` was given, and the run has no snapshot to fall back to | error | Pass `--metadata` with the reference columns |
| `PF-REF-TABLE` | The reference table cannot be read or has no `ImageName` column | error | Fix the table |
| `PF-REF-COLUMN` | The table lacks a column an operation reads | error | Add the column, or change the operation's column parameter |
| `PF-REF-UNMATCHED` | Some images have no row in the reference table | warning (error if all) | Add rows, or leave the images out with `--image-manifest` |
| `PF-REF-AMBIGUOUS` | Some images' rows are empty or disagree for a reference column | warning (error if all) | Give each image one value |
| `PF-REF-UNRESOLVED` | A named reference image matches no single file in the image's directory, or a reference file path is not an existing image | warning (error if all) | Name an existing file, by stem or full name, or give a path to one |
| `PF-OUTPUT-UNWRITABLE` | `--output` (or its nearest existing parent) is not writable | error | Choose another `--output`, or fix permissions |
| `PF-OUTPUT-SPACE` | A `full` run's output disk has less free space than the inputs' size (a heuristic) | warning | Free space, or choose another `--output` |
| `PF-NODE-LOCAL` | On a SLURM run, a path workers read or write is on node-local storage | warning | Move it to shared storage |
| `PF-DVC-LINKED-CACHE` | `--output` is inside a DVC project whose `.dvc/config` or `.dvc/config.local` sets `cache.type` to `hardlink` or `symlink` (global and system DVC config are not read) | warning | Keep DVC's default `reflink,copy` |
| `PF-CHECK-CRASHED` | A check itself failed | warning | Report it; the run is not blocked |

"By reach" means an error when every input is affected, and a warning listing
the affected inputs otherwise.

### Changes that can refuse a run that used to start

These came with the run preflight. Each refusal replaces a run that would have
failed, or silently produced the wrong result, later:

- **SAM3 needs an explicit license acceptance.** Set
  `PHENOTYPIC_ACCEPT_MODEL_LICENSE=sam3` (comma-separate several models, e.g.
  `sam3,dinov3`). No GPU detector prompts for a license during a run any more;
  an unaccepted license is reported as `PF-LICENSE` before the run starts.
- **Camera RAW files are decoded as sensor data through `rawpy`.** Where
  `rawpy` is not installed, which includes Windows, RAW inputs are refused
  (`PF-RAW-NO-RAWPY`) instead of being read as the embedded preview image.
  Convert them to TIFF first on such a machine. A resumed run re-processes its
  RAW images, because they now decode to different pixels; other images are
  reused as before.
- **A pipeline file with a duplicated JSON key no longer loads**, in every
  mode including `--mode recompile`, and in `ImagePipeline.from_json`. Such a
  file never ran as written: the last duplicate silently replaced the first and
  ran in the first one's position. Remove the duplicate.
- **Custom operations** defined outside PhenoTypic resolve in every process
  that loads the pipeline, including local parallel workers, once a module that
  registers them is listed in `PHENOTYPIC_PRELOAD_MODULES` (`PF-CUSTOM-OP`
  otherwise). A module name that cannot be imported stops the run at startup.
