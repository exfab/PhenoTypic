# DVC how-to: changing the pipeline — verification

**Change:** `docs/source/how_to/pages/dvc.md` adds three things:

- a "Change the Pipeline" section, which replaces "Change Parameters";
- a section on why `--mode measure` and `--mode recompile` cannot be stages of their own;
- a paragraph on pointing downstream stages at files rather than at an out.

**Base:** `origin/main` `b84927738` (PhenoTypic 0.21.1). **Tools:** DVC 3.67.1 (`uvx`), git 2.43.7. **Job:** Slurm 33058297 on `exfab`, COMPLETED 0:0 in 1 min 30 s.

**Script:** [`verify_dvc_restart.sh`](verify_dvc_restart.sh). Each scenario runs in a fresh git and DVC project with two synthetic plates (`load_synth_yeast_plate`) and an `OtsuDetector` plus `MeasureSize` pipeline. Run it with `ONLY=S1`…`S4` to run a single scenario.

## Checked against real DVC

| Doc claim | Scenario | Result |
|---|---|---|
| The documented stage plus `dvc exp run -S` on the pipeline fails with `Cannot continue - Pipeline contents changed` | S1 | PASS: `exp run` exits 255, and the CLI exits 1 with that line |
| `--restart` on a first run, with no `out/` yet, works | S2 | PASS |
| With `--restart`, `exp run -S` succeeds and the store gains a second `tables/<n>-<sha12>/` folder | S2, S3 | PASS |
| With `--restart` always in the command, adding one image re-processes existing images | S2 | PASS: `plate_1`'s root was rewritten |
| The params-flag recipe (`${run.restart}`, empty by default) works with `-S 'run.restart=--restart'` | S3 | PASS |
| Resetting the flag (`-S 'run.restart=""'`) re-processes nothing | S3 | PASS: `plate_1` was untouched |
| With the flag reset, adding an image processes only the new image | S3 | PASS: `plate_1` untouched, `plate_3` written |
| DVC refuses a `--mode measure` stage over the same outs (`output 'out/deliverables' is specified in: …`) | S4 | PASS |

The first submission (job 33057594) passed S1–S3. Its S4 failed on a YAML error in the script itself, which was fixed and re-run. Job 33058297 is the clean run of all four scenarios.

## Derived from code, not run

- **`--restart` in a `phenotypic-wait` submit.** No SLURM stage was run. The doc's two claims follow from the waiter's documented attach-or-launch rule and from `clear_machine_state` (`sdk_/_io_constants.py`):
  - the parameter works after `--`;
  - re-launching an `--restart` submit re-processes a finished run.
- **A re-run after exit `3` re-processes every succeeded image.** `--restart` clears every per-image record and keeps only `terminal_failures.jsonl` (`_PRESERVED_ON_RESTART`).
- **Downstream dependencies:** the byte-stable set is the one `tests/integration/cli/test_deliverables_byte_stable.py` pins, which exempts reports, dashboards and `.phenotypic/`. `README.md` writes `Generated: {timestamp}` (`_cli_readme_generator.py:95`).

## Rendering

The edited page was built alone with Sphinx and `myst_parser` (`uv run --group docs sphinx-build -q`), with no warnings. The anchors `dvc-pipeline-change`, `dvc-local-stage` and `dvc-slurm-repro-job` exist, and every in-page link resolves. A full docs build was not run.
