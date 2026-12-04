# PR 288 simplification review

The review against `392e76788` found one cancellation defect. The fix and the behavior-preserving changes below passed all 248 tests in the three focused files. The scheduler responses in the new regression were simulated. [Cancellation regression](../../../../tests/unit/cli/test_slurm_lifecycle.py#L581)

## Cancellation during a scheduler outage

Two recovered jobs can share a submission token. With queue and accounting lookups unavailable, cancellation retained only the last job ID. A terminal row for either job removed both. Before the fix, four of the five new cases failed. In the case with no terminal row, the scheduler received a cancellation for job `702` alone. [Regression cases](../../../../tests/unit/cli/test_slurm_lifecycle.py#L571)

Cancellation and the claim checks now use one ledger reader. It retains each pending job under its epoch and token. A terminal row carrying an ID releases that job. An older terminal row omitting the ID releases a job only when the token has exactly one pending job. The outage still leaves quiescence unconfirmed. [Ledger reader](../../../../src/phenotypic/_cli/_cli_slurm_lifecycle.py#L307) · [Cancellation](../../../../src/phenotypic/_cli/_cli_slurm_lifecycle.py#L804) · [Claim checks](../../../../src/phenotypic/_cli/_cli_staged_orchestration.py#L1076)

## Behavior-preserving changes and review decisions

- Cancellation already removes each resolved token from the unresolved set. The live-queue absence check now uses that set directly. The waiter also uses its existing generation-aware terminal-error reader for the finalizer message. [Cancellation](../../../../src/phenotypic/_cli/_cli_slurm_lifecycle.py#L836) · [Waiter](../../../../src/phenotypic/_cli/_cli_wait.py#L642)
- The observer checks ownership before and after a scheduler query. The first read determines whether an empty live queue can resolve an intent. The second detects a close or replacement during the query. Both reads serve distinct purposes. [Observer](../../../../src/phenotypic/_gui/run_console/_slurm_observer.py#L583)
- The registry already shares local Measure recovery between startup and dead-owner release. The output manager's two mirror writes need different follow-up behavior because successful TSV publication permits retirement of a legacy CSV. Further consolidation in either module would add indirection. [Registry](../../../../src/phenotypic/_gui/shell/_runs_registry.py#L1812) · [Mirror publication](../../../../src/phenotypic/_cli/_cli_output_manager.py#L1018)

## Verification

The following focused run passed all 248 tests. Ruff passed for the three reviewed modules and the edited lifecycle test. The whitespace check passed for the edited code and test.

```sh
QT_QPA_PLATFORM=offscreen PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  MPLCONFIGDIR=/private/tmp/pr288-simplify-mpl UV_CACHE_DIR=/private/tmp/pr288-simplify-uv \
  uv run --no-sync --offline pytest -q --no-header -o addopts= -m 'not slow' \
  tests/unit/cli/test_slurm_lifecycle.py tests/unit/cli/test_cli_wait.py \
  tests/unit/gui/run_console/test_slurm_observer.py
```
