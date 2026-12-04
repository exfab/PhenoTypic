# Task 4 SLURM lifecycle review

Both P2 findings are resolved in the revised working-tree diff against `392e76788`. Six focused regression cases passed in the independent recheck. An additional interleaving probe confirmed that replacement of a generation immediately before the scheduler signal preserves the replacement's files. All scheduler responses were simulated.

## Resolved P2. Stale cleanup overwrote a replacement's scheduler metadata

The original reproduction submitted job `701`, closed its dispatcher's fence, installed a new generation with job `902` for the same chunk, and resumed the old cleanup. The old generation had replaced the new job in `job_metadata.json`. The fix checks the generation under the lifecycle lock before reading or changing the ledger or metadata. It checks again under that lock before issuing each cancellation signal. Observer recovery also revalidates the generation and the intent's latest ledger row under the lock. [Cancellation ownership check](../../../../src/phenotypic/_cli/_cli_slurm_lifecycle.py#L782) · [Signal ownership check](../../../../src/phenotypic/_cli/_cli_slurm_lifecycle.py#L847) · [Observer recovery writes](../../../../src/phenotypic/_cli/_cli_slurm_lifecycle.py#L909)

The replacement retained job `902` in the regression test. In a separate probe, the replacement arrived after the old cleanup's reconciliation lock was released and immediately before it acquired the signal lock. The fake scheduler received no cancellation, cleanup reported incomplete, and the replacement's ledger and metadata remained byte-identical after an additional stale observer recovery attempt. [Replacement regression](../../../../tests/unit/cli/test_slurm_lifecycle.py#L813)

## Resolved P2. An outage left Recent Runs reconciling permanently

The original reproduction left a blocked chunk intent beside one cancelled job. An outage prevented cleanup from resolving the intent. Once the scheduler recovered, successful empty queue queries still left the registry reconciling indefinitely. The revised observer checks whether the live queue answered and whether the generation's dispatcher had closed the fence before the lookup began. A lookup satisfying both conditions can resolve an absent token. An empty accounting-only response preserves the blocked token. [Queue evidence](../../../../src/phenotypic/_cli/_cli_slurm_lifecycle.py#L381) · [Observer lookup](../../../../src/phenotypic/_gui/run_console/_slurm_observer.py#L585) · [Ledger transition](../../../../src/phenotypic/_cli/_cli_slurm_lifecycle.py#L918)

The recheck exercised an accounting-only response followed by successful live-queue recovery. With no matching job, the ledger recorded `reconciled-no-job` and Recent Runs showed the dispatcher's failure reason. With a matching job, the observer waited while it was `COMPLETING` and reported failure after `CANCELLED`. A query begun before the close could not clear an intent. A separate control retained the submitting state for an active fence. [Outage and recovery](../../../../tests/unit/gui/run_console/test_slurm_observer.py#L2251) · [Close during lookup](../../../../tests/unit/gui/run_console/test_slurm_observer.py#L2295) · [Active-fence control](../../../../tests/unit/gui/run_console/test_slurm_observer.py#L456)

## Verification

The independent command below passed all six cases. Two earlier attempts stopped in unrelated automatic pytest plugins during setup. The rerun disabled plugin autoload for these filesystem and scheduler tests. The implementer separately reported 299 passing target tests and four passing Measure observer checks.

```sh
QT_QPA_PLATFORM=offscreen PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  uv run --offline --no-sync pytest -q --no-header -o addopts= -m 'not slow' \
  tests/unit/cli/test_slurm_lifecycle.py::test_late_cleanup_cannot_cancel_jobs_or_replace_current_metadata \
  tests/unit/cli/test_slurm_lifecycle.py::test_dispatch_cleanup_cannot_resolve_absent_job_from_accounting_alone \
  tests/unit/gui/run_console/test_slurm_observer.py::test_dispatch_cleanup_recovers_blocked_token_after_queue_outage \
  tests/unit/gui/run_console/test_slurm_observer.py::test_preclose_comment_query_cannot_clear_an_intent \
  tests/unit/gui/run_console/test_slurm_observer.py::test_empty_comment_query_retains_submitting
```

The wider Task 4 diff retains the atomic first failure write, first-close precedence, and the existing process-mode exit `3` rule. The wait-only regression checks exit `5` and the dispatcher explanation when the fence closes during the scheduler query. [Lifecycle tests](../../../../tests/unit/cli/test_slurm_lifecycle.py#L670) · [Process-mode observer test](../../../../tests/unit/gui/run_console/test_slurm_observer.py#L2148) · [Waiter test](../../../../tests/unit/cli/test_cli_wait.py#L2243)
