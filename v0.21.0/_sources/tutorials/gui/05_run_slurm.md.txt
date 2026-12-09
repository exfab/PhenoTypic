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
| `GPUs` | `--slurm gpus=…` | Set to 0 unless your pipeline needs a GPU detector. |
| `Extra SLURM (one key=value per line)` | repeated `--slurm key=value` | Free-form pass-through for anything not in the common fields (`account`, `qos`, `mail-user`, etc.). The example screenshot uses `account=lab` and `qos=normal`. |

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
`--slurm`, `--gpu-slurm`, and `--gpu-shards` options Run would, so the
{ref}`run preflight <Run Preflight Checks>` tests
that exact profile with `sbatch --test-only`. Nothing is submitted. Once you're satisfied, click `Run`.
```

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
