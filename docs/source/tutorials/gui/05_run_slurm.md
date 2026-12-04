# Run on SLURM

The same Run console form submits to SLURM when you toggle `Mode` from
`Local` to `SLURM`. The hub shells out to the existing
`phenotypic._cli._cli_slurm_submission` pathway — the same code path used
by `phenotypic --pipeline pipeline.pht-pipe.json --input input/ -o output/
--slurm partition=general --slurm time=240`.

## Switch to SLURM mode

Click the `SLURM` radio in the form. The `SLURM config` collapse opens
with the typed common fields:

![Run console with SLURM mode selected.](../../_static/gui_images/run_slurm/01_slurm_mode.png)

| Field | Maps to | Notes |
|-------|---------|-------|
| `Partition` | `--slurm partition=…` | Required. Use the partition your cluster admin assigned. |
| `Time (HH:MM:SS)` | `--slurm time=…` | SLURM walltime cap. |
| `Memory` | `--slurm mem=…` | Per-node memory (e.g. `16G`, `64G`). |
| `CPUs / task` | `--slurm cpus_per_task=…` | Maps to `--cpus-per-task` in `sbatch`. |
| `GPUs` | `--slurm gpus=…` | Set to 0 unless your pipeline needs a GPU: a GPU detector (Stage 2) or a GPU embedding stage (Stage 4). See "GPU stages" below. |
| `Extra SLURM (one key=value per line)` | repeated `--slurm key=value` | Free-form pass-through for anything not in the common fields (`account`, `qos`, `mail-user`, etc.). The example screenshot uses `account=lab` and `qos=normal`. |

## GPU stages

![The GPU stages section for a pipeline that only embeds, with Embed stage Auto.](../../_static/gui_images/run_slurm/02_gpu_stages.png)

The `GPU stages` section covers the two stages that can use a GPU: Stage 2
(detection by a `GpuDetector`) and Stage 4 (embedding, for example
`MeasureDinoEmbedding`). It appears only in SLURM mode, and only when the CLI
could use a GPU for this pipeline:

- the pipeline holds a `GpuDetector` and `CLI mode` is Full;
- or the pipeline's embedder would run in Stage 4 if a GPU profile were given,
  so a pipeline that only embeds shows it (the screenshot);
- or a continuation of a run recorded as `gpu`, under Auto with no profile,
  would be refused: the section appears with the refusal so you can enter the
  profile, and entering one clears it.

In Full mode, a `GpuDetector` exposes the section for Stage 2 even when the
pipeline has no embedder or its embedder is pinned to the CPU. In Measure mode,
the detector is skipped and `--gpu-slurm` supplies the Stage 4 profile.

- `GPU-stage delta profile` takes `key=value` lines that change the `--slurm`
  profile for the GPU jobs (`partition`, `account`, `time`, …) and sends them
  as `--gpu-slurm`. For a new run on SLURM, `Embed stage` Auto resolves to `gpu`
  when the pipeline's embedders are eligible for Stage 4 and a GPU profile is
  available. In Full mode a `GpuDetector` also supplies that profile. Measure
  mode requires `--gpu-slurm` for Auto to resolve to `gpu`.
- `GPU shards` sets `--gpu-shards`: how many whole GPUs share the work, with one
  resident model per GPU shard, for Stage 2 and Stage 4 alike.

While the section is hidden its text stays in the form but is neither sent nor
counted as a profile, so the CLI never sees a GPU profile you cannot see. It is
sent again when the section reappears.

The `Embed stage` radio (Auto, GPU, Inline) and its hint are described in
[Run Locally](04_run_local.md) under "Embed stage". On SLURM, GPU with a CPU-pinned or
stageless embedder, and an explicit stage that conflicts with the one a run
recorded, are refused in the red alert above Run with the CLI's text, as is a
`GpuDetector` nested where the staged engine cannot run it.

## Submit

Clicking `Run` starts a short local submitter that calls `phenotypic …
--slurm key=value …` against your cluster. The run registry allocates a
durable generation before submission. Recent Runs then follows
generation-bound scheduler, controller, and finalizer evidence through
`queued`, `reconciling`, running, terminal, and `cancelling` states. This
works for ordinary arrays and staged GPU controller lifecycles without
confusing an older attempt with a new one.

```{warning}
This page captures a fully selected pipeline, input, and output plus form-valid
SLURM fields. The capture does not launch a dry-run generation or submit to a
scheduler.
Submitting requires `sbatch` on `PATH` and a real SLURM cluster — neither
exists on the workstation that captured these screenshots. To verify your
form values translate to the right CLI invocation, click
`Validate (dry-run)`: the dry-run validates the selected paths and prints the
argv the hub would pass to `phenotypic`. In SLURM mode Validate passes the same
`--slurm`, `--gpu-slurm`, and `--gpu-shards` options Run would (the GPU ones
only while the "GPU stages" section is shown), so the
{ref}`run preflight <Run Preflight Checks>` tests
that exact profile with `sbatch --test-only`, including the Stage-4 GPU profile
when there is one. Nothing is submitted. Validate is disabled in
measure mode (see "Measure mode on SLURM" below), which has no dry run. Once you're
satisfied, click `Run`.
```

## Measure mode on SLURM

`CLI mode` Measure submits `--mode measure` to SLURM: it re-measures an existing
output without reprocessing images, and it is where Stage 4 re-embeds. The form
rules, the refusals and the six things the console cannot do for a measure pass
are listed under "Measure mode" in [Run Locally](04_run_local.md); every one holds
on SLURM, and Validate is disabled, so there is no `sbatch --test-only` check
before the submission.

What Recent Runs shows for a SLURM measure run (`slurm-<job-id> · measure`) is
derived from the output's own files once the scheduler jobs have ended:

- a clean pass reads `complete` ("measure pass complete");
- a pass with its own failures reads `complete · N failed` ("N images failed to
  re-measure; their previous measurements and embeddings are kept"), and a clean
  pass over a run that still has failed images says the run still has them,
  which a measure pass does not retry;
- a pass that ends with unfinished images reads `failed` with the finalizer's
  message, which ends "re-run the same command". It is terminal, so the output
  is claimable for that re-run;
- a cancelled run says it was cancelled.

A staged measure pass (Stage 4 on a GPU) reads the same way: the console decides
from the outputs once every job has ended, and never waits for a staged-completion
marker that a measure pass does not write.

## What SLURM submission writes

A successful submission writes lifecycle evidence under the output directory.
The submit script uses `sbatch --export=ALL`. PhenoTypic also snapshots the
caller's `PYTHONPATH` internally as `PHENOTYPIC_SLURM_PYTHONPATH`; generated
ordinary, staged, and recovery scripts restore that snapshot before starting
Python on clusters that filter `PYTHONPATH`. Users set `PYTHONPATH` normally and
do not set the internal variable themselves.

An explicit GUI cancellation remains authoritative until it settles, even if
publication becomes visible. When there was no explicit cancellation, an
ordinary run whose scheduler fence is inactive but whose successful publication
is visible reconciles through the finalizer and is never autonomously reported
as cancelled.

Key artifacts are:

- `<output_dir>/.phenotypic/progress/job_metadata.json` with the array primary job id
  and per-chunk job ids. The hub reads this file to surface the
  `slurm-<id>` row in Recent Runs — it does **not** parse Rich-formatted
  stdout (locale and terminal-width fragile).
- `<output_dir>/deliverables/dashboard.html`, created when the run is submitted
  so its Progress tab can track live work and failures. Normal and staged
  finalization refresh the same artifact; its Download tab retains the
  root-relative `wget` commands.

## A SLURM run that finishes with failed images

A finished SLURM run with failed images reads `complete · N failed` in Recent
Runs, the status banner and the no-dashboard message, as a local run does (see
[Run Locally](04_run_local.md)): the failed images have no measured rows (with
`--metadata`, their metadata rows remain, flagged `QC_MetadataOnly`), and the
rest are published. The count comes from the output's own files, not from the
scheduler. A run whose evidence does not confirm it stays `failed`, and a
cancelled run is never shown as complete.

Launching the same output again submits nothing only when there is nothing left
to do. When the run is complete, the console records the result and no job
appears; the same holds for a run whose every image failed. When it finished
with failed images and at least one image verified, **Run submits a recompile
job**, which re-finalizes the output: `measurements.{parquet,tsv}` are rewritten
without your curation, your labels are kept, and the viewer applies them again
at its next curation save. Curate after that recompile finishes. To try the
failed images again, run with `--retry-failures`. If a relaunch is killed after it verified
an image, the console refuses the output; resume it from the CLI by running the
same command again. The exception is a run whose jobs were killed outside
PhenoTypic (`scancel`, or an out-of-memory kill of its finalizer) while its
SLURM fence stayed active: once the console has recorded the run as ended and
SLURM reports every one of its jobs ended, the console accepts the output again,
and Run continues it, as re-running the command from the CLI would. An all-failed run after a `--restart` that kept an earlier
run's results cannot be relaunched from the console: run `--retry-failures`
from the CLI until an image verifies, or start over with `--overwrite`.

Never run the same output from the CLI and the GUI at once: a local CLI run
leaves no record the console can see.

Don't curate an output while a local CLI run is re-running it. If you did, run the same command again once it finishes, then curate once more: your labels are kept.

## Operational restart guidance

Restarting the GUI does not cancel submitted work. On startup it rehydrates
durable output records and reattaches only when it can prove the matching
generation. If a restart occurs during submission, wait for scheduler metadata
and use Refresh rather than launching the same output again. Keep
`.phenotypic/progress/` and staged-controller ledgers intact when redeploying
the hub.

For deeper SLURM operational detail (chunk sizing, incremental recompile,
per-chunk cgroups), see [SLURM Pipelines](../../how_to/pages/slurm_pipelines.md).

Next: [View Results](06_view_results.md).
