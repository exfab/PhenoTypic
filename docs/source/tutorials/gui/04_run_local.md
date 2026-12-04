# Run Locally

The Run console drives a single CLI invocation as a subprocess of the GUI.
Stdout streams into a 5000-line ring buffer and onto disk under
`<output_dir>/.gui_log/stdout.log`; once the dashboard is written, an iframe
panel shows the live progress dashboard.

## Open the run console

Click the `Run` tab (or navigate to `/run/`):

![Run console form.](../../_static/gui_images/run_local/01_run_console_form.png)

The form has three pickers (Pipeline JSON, Input directory, Output
directory), a Local/SLURM mode radio, a Full/Measure `CLI mode` radio (see
"Measure mode" below), two short-flag checkboxes (Dry-run and
Retry terminal failures), an `Embed stage` radio (see "Embed stage" below), an `Advanced` collapse for the long-tail flags (`--sample`,
`--nrows`, `--ncols`, `--image-type`, `Workers` → `--njobs`), and a
`SLURM config` collapse covered on the [next page](05_run_slurm.md).
The `Log level` field in `Advanced` is reserved — the GUI accepts a
value but the CLI does not currently expose `--log-level`, so the field
is a no-op until that flag lands. The
right pane shows the dashboard preview slot and the log tail.

## Pick the pipeline and dataset

You can fill in the pickers two ways:

**From the sidebar (hand-off).** Click `pipeline.pht-pipe.json` in the sidebar; the
hand-off banner above the form activates with `Set as pipeline`. Click it —
the picker label updates. Then click `plates/` and use `Set as input dir`,
and finally choose a fresh output folder and use `Set as output dir`.

**From the inline modal browser.** Click any `Browse…` button. A modal
opens rooted at the sandbox:

![Input directory picker modal.](../../_static/gui_images/run_local/02_input_picker_modal.png)

Click into the directory you want and use `Use this directory`. The modal
respects the same hidden-files / external-symlinks toggles as the sidebar.

## Validate before running

`Validate (dry-run)` spawns `python -m phenotypic --mode full <args> --dry-run`. The
CLI parses the pipeline JSON, lists the images it would process, runs the
{ref}`run preflight <Run Preflight Checks>`, then
exits without writing any output. Preflight errors and warnings appear in the
log tail with their codes and remedies. The log tail shows the dry-run output.
Use this whenever you're not sure the form values match what the CLI
expects — the dry-run takes seconds, a bad real run can waste minutes.

Validate and Run share one action path. The server durably records the run ID
and generation UUID before it attempts a process spawn or scheduler submission.
After the callback response reaches the page, the action notice displays that
receipt. If acknowledgement is delayed or lost, the notice says the launch
outcome is unknown and tells you not to submit again. Check Recent Runs and the
selected output before taking further action.

## Run

Clicking `Run` spawns `python -m phenotypic --mode full <args>` (no `--dry-run`).
Repeating a compatible run automatically continues its existing lifecycle and
processes newly eligible work; there is no separate continuation checkbox.
While the subprocess is alive:

- The log tail polls the ring buffer on a short interval. Lines arrive in
  order with stderr merged in.
- Once the CLI writes `<output_dir>/deliverables/dashboard.html`, the
  iframe panel points at `/runs/<rel>/deliverables/dashboard.html` and the
  live progress dashboard renders directly, without a tab bar, inside the run
  console. Use the Results Viewer or `/analysis/` app after publication for
  result exploration.
- Only one local run can be active at a time; the `Run` button stays
  disabled until the current run exits or you click `Cancel` (which
  sends SIGTERM, then SIGKILL after a 10-second grace period).

Every status, log, dashboard, and Cancel update is matched to the displayed
run ID and generation. Cancel disables when that generation becomes terminal;
its final status and log tail remain visible.

## Embed stage

Pipelines that embed objects (for example `MeasureDinoEmbedding`) can run the
embedding as its own GPU stage, Stage 4. The `Embed stage` radio beside the
checkboxes sets `--embed-stage`:

- **Auto** (the default) sends no flag. The CLI chooses: `gpu` on SLURM when a
  GPU profile is given, otherwise `inline`. A local run is `inline` unless you
  choose GPU, or it continues a run recorded as `gpu`: a continuation keeps the
  stage its run recorded.
- **GPU** sends `--embed-stage gpu`. It applies to a local run too. On a host
  with no CUDA the run fails, and its status shows the CLI's one-line message
  as the run's detail.
- **Inline** sends `--embed-stage inline`: the embedder runs inside the
  measurement step.

Under Auto, a hint below the radio says what the CLI will run, for example
`Auto → inline`, followed by the CLI's own note. Typical notes: a measurer
pinned to `device="cpu"` makes Auto resolve to inline; on a continuation of a
run started before Stage 4 existed, the run keeps embedding inline. The radio
is disabled, with the help "This pipeline has no embedder; nothing runs in
Stage 4", when the pipeline has no embedder. Some choices are refused before
anything starts, in the red alert above Run, with the CLI's text: GPU with a
CPU-pinned or stageless embedder; and, when the output already holds a run, an
explicit stage that conflicts with the one that run recorded. On SLURM the
extra GPU controls are on the [next page](05_run_slurm.md).

## Measure mode

`CLI mode` set to **Measure** re-measures an output that a previous run
wrote, with the pipeline you select, instead of processing images again. It
sends `python -m phenotypic --mode measure --pipeline … --output …`.

![Run console with CLI mode set to Measure over a finished run.](../../_static/gui_images/run_local/04_measure_mode.png)

What the form does in Measure mode:

- The Input directory picker is hidden and never sent: measure reads the
  images' stores in the output.
- The output folder must exist and hold a previous run. Otherwise Run is
  disabled with "Measure re-measures an existing output; choose a folder a
  previous run wrote".
- Dry-run, Retry terminal failures and Sample are disabled, because the CLI
  refuses them with `--mode measure`. They keep the value they had in Full. If
  one is still set, Run refuses the launch and tells you to switch to Full,
  clear it and switch back, rather than silently dropping it: dropping Dry-run
  would turn a request for no writes into a re-measure.
- `Validate (dry-run)` is disabled ("Measure has no dry run"), because the CLI
  has no measure dry run.
- A metadata table you include is joined to the re-measured rows but not
  snapshotted: `deliverables/metadata.csv` (or `.tsv`) keeps the table the
  forward run started with. Switching between Full and Measure resets the
  metadata choice to Omit.
- Workers, rows and columns, image type, `Embed stage` and the SLURM options are
  sent as in Full mode.

Measure mode refuses, before anything starts, with the CLI's own text:

- a pipeline whose measurers read reference metadata (for example
  `SubtractBlank`);
- `Embed stage` GPU with a CPU-pinned or stageless embedder.

It also refuses, with the console's own text, an output holding both
`metadata.csv` and `metadata.tsv`, even when you pick a table.

What the console cannot do for a measure pass:

1. **No Validate**, so no `sbatch --test-only` check of a SLURM measure's
   profile.
2. **No measure beside a live run.** The CLI allows it; the console holds one
   run per output and refuses an output another run claims.
3. **No measure over an unfinished run.** A run with unresolved images, or one
   whose publication no longer covers it, is refused. A run that finished with
   failed images can be measured.
4. **No reference-metadata pipelines** (the CLI refuses them).
5. **No per-image list of leftovers.** A SLURM pass's unfinished images are
   named in the finalizer's log; the console shows a one-line status and points
   at the log.
6. **No exit code `5`.** The console derives the waiter's verdict, so an
   unfinished pass appears when the console next polls, not at a process exit.

A finished local measure pass reads by its exit code alone: `0` is `complete`
("measure pass complete"), `3` is `complete · some images failed` ("measure pass
complete with failures; see the log"), and an error exit is `failed`. Recent
Runs and the status banner show `measure` beside the mode (`local · measure`).
If Measure cannot publish the master table, a measurement mirror, or the run
README, the status reads `failed` and names the deliverable. After a GUI restart, a Measure process
that is known to be gone without a recorded exit reads `failed` with the
detail that its outcome could not be verified.

## What a failed run says

When a local run exits with an error (a positive code other than `3`), its
status detail is the CLI's last output line, so a refused option or a host
without a GPU reads as the CLI's own message rather than a bare exit code. Exit
`3` never shows that line: it is the completion tail ("Results saved to: …"),
which states no failure.

A run killed by a signal never printed a reason, so its detail names the signal
instead, for example "local process was killed by signal 9 (SIGKILL; often out
of memory)". `SIGKILL` is often the system's out-of-memory killer; fewer
workers use less memory.

## Recent Runs

The Recent Runs panel below the form lists every run associated with this
sandbox — both runs from the current session and historical runs
rehydrated from the sandbox at boot time. The screenshot below shows the
panel populated with the synthetic dataset's run:

![Recent Runs panel after one local completion.](../../_static/gui_images/run_local/03_recent_runs_panel.png)

Each row carries the output directory, mode (`local` or `slurm-<job-id>`, with `· measure` added for a measure run),
status (rendered uppercase by CSS, stored lowercase as one of `queued`,
`reconciling`, `running`, `cancelling`, `complete`, `complete · N failed`,
`incomplete`, `failed`, `cancelled`, `unknown`), and a `Dashboard`
indicator. Clicking a row re-points the iframe at that run's dashboard
so you can re-visit historical results without leaving the page.

Ambient metadata selected in Settings is visible in the preflight but is not
added to this Run automatically. Choose **Include metadata** to opt in, review
the resolved image-identity column, and let preflight recheck that selection
before launch.

The status comes from `<output_dir>/.phenotypic/progress/manifest.json`; the dashboard
indicator is true when `deliverables/dashboard.html` is present. The hub
registers a `/runs/<rel>/<file>` route on the shell's Flask server so the
iframe URLs work regardless of which tab is currently active.

### A run that finishes with failed images

`complete · N failed` is not `failed`. It means the run finished and published,
but N images could not be processed: the failed images have no measured rows
in the measurements (with `--metadata`, their metadata rows remain, flagged
`QC_MetadataOnly`), and every other image does. `failed` means the run did not
finish, or its evidence does not add up. The CLI reports the same difference
as exit code `3`, which the console reads together with the output's own
files; an exit `3` the files do not confirm still reads `failed`. When the
count is not known (a measure-mode run, or a process run) the label reads
`complete · some images failed`.

An output in this state can be launched again from the console: **Run**
continues it and skips the recorded failures, and `--retry-failures` tries the
failed images again. If a relaunch is killed after it verified at least one
image, the console refuses the output, because it can no longer tell whether
the run finished. Resume it by running the same command again from the CLI.
A relaunch that verified nothing leaves the output as it was, still
relaunchable. An output whose images all failed after a `--restart` that kept
an earlier run's results cannot be relaunched from the console: run
`--retry-failures` from the CLI until an image verifies, or start over with
`--overwrite`.

Never run the same output from the CLI and the GUI at once. Nothing records a
local CLI run's liveness, so the console cannot see it and may start a second
writer on the same output.

Don't curate an output while a local CLI run is re-running it. If you did, run the same command again once it finishes, then curate once more: your labels are kept.

For SLURM submissions, see [Run on SLURM](05_run_slurm.md).
