# Run Locally

The Run console drives a single CLI invocation as a subprocess of the GUI.
Stdout streams into a 5000-line ring buffer and onto disk under
`<output_dir>/.gui_log/stdout.log`; once the dashboard is written, an iframe
panel shows the live progress dashboard.

## Open the run console

Click the `Run` tab (or navigate to `/run/`):

![Run console form.](../../_static/gui_images/run_local/01_run_console_form.png)

The form has three pickers (Pipeline JSON, Input directory, Output
directory), a Local/SLURM mode radio, two short-flag checkboxes (Dry-run and
Retry terminal failures), an `Advanced` collapse for the long-tail flags (`--sample`,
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

## Recent Runs

The Recent Runs panel below the form lists every run associated with this
sandbox — both runs from the current session and historical runs
rehydrated from the sandbox at boot time. The screenshot below shows the
panel populated with the synthetic dataset's run:

![Recent Runs panel after one local completion.](../../_static/gui_images/run_local/03_recent_runs_panel.png)

Each row carries the output directory, mode (`local` or `slurm-<job-id>`),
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
