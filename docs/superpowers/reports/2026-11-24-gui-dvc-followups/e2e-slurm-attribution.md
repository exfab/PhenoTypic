# E2E fake-SLURM failures: attribution (#283 PR A)

Scope: the three `tests/e2e/gui/test_run_console_fake_slurm.py` failures C13 reported
(`c13-ledgers.md`). Question: did PR A cause each one? **Verdict: none of them.** No PR A
code change and no commit.

The file is byte-identical across the three SHAs compared (`git log 49a8a82a6..b647c3da2 --
tests/e2e/gui/test_run_console_fake_slurm.py` is empty). So any difference between SHAs
would have to come from production code.

## Method

- Three detached worktrees, each with the full
  `uv sync --group dev --group test-qt --group docs --extra gui --extra napari --extra tune --extra topology`:
  - `49a8a82a6`: before any PR A code (labelled *pre*);
  - `0ff07b1dc`: PR A's base, which already holds PA1 (*pa1base*);
  - `b647c3da2`: HEAD (*head*).
- Each test ran alone with
  `PLAYWRIGHT=1 QT_QPA_PLATFORM=offscreen uv run pytest -q --no-header -p no:randomly -o addopts= -n 0 -rfE`.
- `--basetemp` and `TMPDIR` were on `/bigdata`, so the GUI submitter logs, the hub log and
  the fake scheduler state survive every run. C13's runs lost these on node-local
  `/scratch`.
- Logs: `/bigdata/exfab/anguy344/gate-results/guiplan/dbg-e2e/`. Scripts: `run_sha.sh`,
  `run_load_and_patch.sh`, `run_patched.sh`.

| Job | Node | What ran |
|---|---|---|
| 32647342 / 32647343 / 32647344 | `batch --exclusive`, c21/c23/c24, load ≈ 1–5 | pre / pa1base / head: test 1 ×6, tests 2 and 3 ×3 each |
| 32647694 / 32647695 | `batch`, 4 CPU, shared, c07/c09, **load 70–85 on 64 cores** | pre / head: test 1 ×5 quiet + ×5 with two busy-loop hogs (C13's job shape) |
| 32648550 / 32648551 | `batch --exclusive`, c21/c23 | pre / head: tests 2 and 3 unpatched ×1, then with a one-line assertion change ×5 each (throwaway edit, restored) |

## Test 1: `test_ordinary_slurm_submit_and_cancel_is_generation_fenced`

**Verdict: pre-existing and environmental, not caused by PR A.** It fails the same way at
`49a8a82a6`, with the same assertion. Once the venv and the node are warm and the node is
idle, it passes every run at all three SHAs.

### Evidence

The failing assertion, `test_run_console_fake_slurm.py:366` (from `_wait_for_status` at
`:507`), at **`49a8a82a6`**:

```
E  AssertionError: owner did not reach ['queued', 'reconciling', 'running']: {... 'status': 'submitting',
   'status_detail': 'awaiting explicit scheduler lifecycle generation binding', ...}
```

This assertion fired in job 32647342 r2, and in 32647694 `quiet2` and `hog4`. It is the
same signature C13 saw at HEAD.

| SHA | Exclusive idle node (32647342-4) | Shared loaded node, 4 CPU (32647694-5) |
|---|---|---|
| pre `49a8a82a6` | r1 boot timeout, r2 **owner stuck `submitting`**, r3–r6 pass (4/4 warm) | 4/10 pass (4 boot timeouts, 2 `submitting` stalls) |
| pa1base `0ff07b1dc` | r1 **owner stuck `submitting`**, r2–r6 pass (5/5 warm) | not run |
| head `b647c3da2` | r1 boot timeout, r2 **owner stuck `submitting`**, r3–r6 pass (4/4 warm) | 5/10 pass (3 boot timeouts, 2 `submitting` stalls) |

### Root cause

Two fixed 20 s wall-clock budgets in the harness:

1. `_wait_for_http_200(..., timeout=20.0)` for hub boot, at `tests/e2e/gui/conftest.py:299`.
2. `_wait_for_status(..., timeout=20.0)`, at `test_run_console_fake_slurm.py:354`. This one
   covers a whole fresh `python -m phenotypic` submitter: interpreter start, imports,
   pipeline load, preflight and `sbatch`.

Both are exceeded under two conditions:

- **A cold venv or node.** Every first-run failure, at every SHA, is on a fresh worktree
  venv or a node seeing that venv for the first time.
  - The submitter's stderr carries mahotas `SyntaxWarning`s. Python emits those only while
    compiling a `.py` that has no `.pyc` yet.
  - They appear in exactly the stalled runs (pre r2, pa1base r1, head r2), and in no
    passing run.
  - In the pa1base r1 stall, the submitter had printed only import warnings 11 s in, and had
    called no `sbatch` by the end of the window (`fake-slurm-state.json` is
    `{"jobs": {}}`).
  - The hub in pre r1 logged `Composing GUI hub…` and nothing more before the 20 s boot
    budget ran out.
- **An oversubscribed node.** c07/c09 ran at load 70–85 on 64 cores (other users' jobs).
  - With warm `.pyc`s there (zero compile warnings), the time from launch to `sbatch` was
    10.0–20.1 s when it landed, and some submitters were still loading the pipeline at 22 s.
  - The hub sometimes did not answer within 20 s.

Measured headroom, warm and idle, from the owner's `created_at` to the
`slurm_jobs.jsonl` write:

| SHA | Launch to `sbatch` | Hub compose |
|---|---|---|
| pre | 6.5–8.0 s | 3.8–5.1 s |
| pa1base | 6.2–10.3 s | 3.8–6.5 s |
| head | 6.2–9.6 s | 3.8–5.4 s |

PR A does not shift this distribution. About 10 s of the 20 s budget is left on a good node
and nothing on a bad one.

### Why C13 saw the stall "only at HEAD"

C13 ran HEAD in the warm main worktree on a 4-CPU shared node, where the stall shows up
about half the time (table above). C13's base runs were in freshly created worktrees, so
their hub never booted within 20 s (cold) and they never reached the assertion. It was an
asymmetry of setup, not of code.

PA1's change to `submit_slurm` (exit 4 is the normal path, and `_generation_before_launch`
is snapshotted) is not involved:

- In all 7 stalled runs, at every SHA, the fake scheduler was still
  `{"next_id": 4700, "jobs": {}}` when the assertion fired. The submitter had not yet
  called `sbatch`, let alone exited, so no exit code was classified.
- The fixture writes `fake-slurm-state.json` (`:298`), not a lifecycle fence. There is no
  pre-launch generation for `_generation_before_launch` to find.
- `submit_slurm` reads that fence once, before spawn. It is not on the slow path.

### Recommendation

No change in PR A.

- For the PR A e2e gate:
  - run on an idle node (`--exclusive`);
  - do one warm-up pass in the gate worktree first (an import of `phenotypic._gui.shell` and
    `phenotypic.phenotypicCLI`, or a discarded first run);
  - attribute a `Live server did not respond` or a `submitting` timeout only after a warm
    rerun.
- Not a `ci_flaky` candidate under the skill's rules: there is no CI evidence, and the
  budget is the issue, not a CI runner.
- Follow-up issue, optional: make the submit wait condition-based (on the submitter's exit)
  rather than a fixed 20 s.

## Tests 2 and 3: `test_process_export_finalizer_waits_for_successful_chunk`, `test_process_export_finalizer_runs_after_failed_chunk_without_marker`

**Verdict: pre-existing, caused by #281, not PR A.** The test's expectation is stale against
#281's exit-code contract.

### Evidence

At `49a8a82a6`: 3/3 failures each (job 32647342), plus 1/1 each on an exclusive node (job
32648550). It is the same at pa1base (32647343) and head (32647344, 32648551).

```
tests/e2e/gui/test_run_console_fake_slurm.py:456
>       assert submitted.returncode == 0, submitted.stderr
E       assert 4 == 0
```

### Root cause

- `11ceb5255` (#281 P2 T1, "exit codes are a contract") made every SLURM submission exit
  `RunExitCode.SUBMITTED` (4), process mode included.
- That commit updated the unit and integration tests that pinned exit 0:
  `test_cli_slurm_submission_summary.py`, `test_cli_migrate_mode.py`,
  `test_cli_provenance_migration_slurm.py` and others.
- It missed `tests/e2e/gui/`, which is outside `testpaths` and gated behind
  `PLAYWRIGHT=1`.
- `_submit_process_export` (`:395-457`) still asserts 0.
- PR A changed neither the CLI's exit nor this file.

### The fix is one line, verified

The change below was made in throwaway detached worktrees and restored afterwards
(`restored: 0 dirty paths`):

```diff
+from phenotypic.sdk_ import RunExitCode
-    assert submitted.returncode == 0, submitted.stderr
+    assert submitted.returncode == RunExitCode.SUBMITTED, submitted.stderr
```

With it, both tests pass 5/5 at `49a8a82a6` (job 32648550) and 5/5 at HEAD `b647c3da2`
(job 32648551), on exclusive nodes. Nothing else behind the exit code is broken. The rest of
each test passes: `afterany` on the finalizer, `COMPLETED` or `FAILED`, the marker present
or absent, and the finalizer starting after the chunk.

### Recommendation

The fix belongs with #281's exit-code contract (`feat/dvc-embeddings-refactor`, open). The
lead decides which branch carries it:

- #281 is still open, and PR A stacks on it. Landing the line in #281 keeps the contract
  change and its test together.
- If #281 is frozen, it is a 2-line test-only commit that PR A can carry with a note. It
  does not belong in the follow-up issue: it is a known-red e2e test with a verified
  one-line fix.

## Incidental finding (pre-existing, out of scope; for the follow-up issue)

`ImagePipeline.from_json` mis-handles a `Path` of 256 or more characters.

- `_core/_pipeline_parts/_serializable_pipeline.py:266` reads the argument as a file only
  when `len(str(json_data)) < 256`. A longer `Path` falls through to `json.loads(Path)`,
  which raises `TypeError: the JSON object must be str, bytes or bytearray, not PosixPath`.
- The process-mode worker passes the worklist pipeline path as a `Path`
  (`_cli/_cli_process_only.py:449`). With a deep output directory, that path passes 255
  characters, and every image fails as a `PerImageScientificError`.
- I hit this with a long `--basetemp`, where the worklist path was 265 characters (it is 179
  under `/scratch`). See job 32647695 `patched1`,
  `process-output/.phenotypic/terminal_failures.jsonl`.
- It has been in `main` since 2026-02-11 (`1fc3321241`), so it is not PR A's and not
  #281's.
- A real user output root nested deeply enough would hit it. The fix is to trust a `Path`
  instance as a path regardless of length.

## Housekeeping

- Detached worktrees `dbg-e2e-{pre,pa1base,head}` are removed by Slurm job 32648710
  (`short`, 1 h).
- Jobs 32647694/32647695 were cancelled once their test-1 data was in. Their patched halves
  had tripped the long-path bug above. The throwaway assertion edit in their worktrees was
  restored by hand (`git checkout --` in my own detached worktrees, 0 dirty paths after).
  Clean, short-path patched results come from 32648550/32648551.
