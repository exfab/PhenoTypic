# PR 288 scheduler reconciliation verification

Implementation commit `d4dbb11c31391b3bf8fcc7578171df4a0327b0ea` on the local branch `codex/pr-288-review-fixes`. The run started from `d343ceb59ac06c25849407aeb654a4313ac98019`. [Implementation plan](../../plans/2026-12-04-slurm-intent-reconciliation/README.md) · [Independent plan review](plan-review.md) · [Independent implementation review](implementation-review.md)

## Implemented behavior

- Scheduler reconciliation adds newly discovered IDs to the existing generation ledger. The observer and claim checks use the shared chronological rules for terminal rows, including legacy rows without an ID.
- Cancellation records confirmed absences after a successful live-queue response and signals jobs discovered during a rescan or later observer poll. The observer uses the winning scheduler fence outcome and preserves a failed finalizer's exact reason.
- The observer rechecks scheduler evidence through its terminal owner write. Full and Validate check newer ledger entries through the replacement owner write. Forced tuning finalization checks for scheduler evidence added after cancellation. A GUI submitter whose generation was superseded follows the existing submission error path.

The claim guard covers scheduler evidence recorded through the allocation write. The launcher subsequently establishes its own lifecycle fence.

## Local verification

| Check | Result |
| --- | --- |
| Reported and planned failure cases on the starting commit | 14 failures reproduced and one control passed |
| Frozen five-file implementation selection | 415 passed in 9.80 seconds |
| Independent verification of the review corrections | 20 passed |
| Combined thirteen-file regression | 871 passed, three skipped in 131.83 seconds against the frozen commit |
| Ruff and whitespace | Explicit-path Ruff and `git diff --check` passed |

The local tests used fake scheduler responses with real ledger writes and owner changes. An earlier combined run overlapped a formatting edit. Its source-inspection test read `_observe_loop` when asking for `_observe_record`. The test passed in isolation on the frozen source, and the full combined selection was repeated from that commit. The combined selection added GUI scheduler startup wiring, CLI Measure entry points, the SDK signature guard, run completion with failures, and startup imports to the plan's eight test files.

## UCR cluster regression

Environment preparation job `32711200` passed. Full regression job `32711362` uses a clean isolated checkout of the implementation commit in `/bigdata/exfab/anguy344/gate-results/codex-reconciliation.KyNkqw/`. It uses 24 shards on the `short` CPU partition with 12 CPUs and 16 GB per shard. The isolated environment used the pinned development, GUI, foundation, and related test extras. Each shard verifies the exact source revision and local package import path.

The wrapper sorts the test files under `tests/unit`, `tests/gui`, `tests/integration`, and `tests/smoke` alongside two migration tests, then assigns them to shards by file index. After reading the allocation and shard parameters, it clears ambient Slurm job and array IDs so tests that simulate local execution see a local environment. It runs the repository's captured `pytest` command with `QT_QPA_PLATFORM=offscreen` and `-m 'not slow'`. Logs are under `logs/regression-32711362_*.log`.

All 24 shards finished and reported a pytest summary. The suite recorded **18,400 passed, 14 failed, 46 skipped, 24 expected failures, and 626 deselected**. The failures match the inherited fixtures and timing case below.

## Regression failure attribution

All 13 staged-worker fixture failures reproduced on the starting commit. Twelve cases in `test_cli_figures_run_date.py`, `test_lifecycle_publication_races.py`, and `test_cli_durable_writes_transport.py` patch a worker attribute already absent on that commit. The case in `test_embed_stage_refusals.py` omits the required controller configuration.

Shard 0 reproduced the known 10-second timeout in `test_immediate_local_exit_terminalizes_allocated_generation`. That test passed in isolation on the starting commit in 1.55 seconds and on the frozen implementation in 1.42 seconds. [Prior regression evidence](../2026-12-03-pr-288-review-fixes/execution-results.md#regression-failure-attribution)
