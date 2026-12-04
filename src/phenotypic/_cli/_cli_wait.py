"""``phenotypic-wait``: block until a SLURM run ends, then exit with its code.

A SLURM run returns ``SUBMITTED`` (``4``) the moment it is queued. An
orchestrator that hashes outputs when a command exits, such as a DVC stage,
needs a second command that returns only once the run is over. This module is
that command (#281 spec C3). Its exit code is the one the run would have
returned locally (spec C10):

* ``0`` (``COMPLETE``) once this submission has published and no image failed
  terminally;
* ``3`` (``COMPLETE_WITH_FAILURES``) once it has published, some images failed
  terminally, **every accepted image is resolved** (a success or a terminal
  failure record), and the sdk_ verdict ``run_finished_with_failures`` finds
  the published outputs still cover the run (#283 D14), or nothing was
  published because every image failed (D16). ``--accept-failures`` maps a
  final ``3`` to ``0``, and nothing else;
* ``5`` (``ENDED_UNPUBLISHED``) when no job is alive and the run ended without
  finishing: this submission published nothing (a finalizer killed for running
  out of memory, or one that refused an unreadable embedding), it published
  outputs that no longer cover the run (a store the finalize excluded as
  unprojectable, which the line names, or a change after it), or some images
  were never attempted. The run state cannot say why a finalizer failed, so
  the waiter names the folder of its log (``slurm_logs_dir``). Re-run the
  same command once the cause is fixed. One ``5`` is not a failed finalizer:
  every image failed beside an earlier generation's master (a ``--restart``
  keeps ``deliverables/``), which a re-run leaves as it is; its line says to
  re-run with ``--retry-failures`` until an image verifies, or to start over
  with ``--overwrite``;
* ``6`` (``WAIT_TIMEOUT``) after ``--timeout-seconds``;
* ``1`` (``ERROR``) when polling itself kept failing, and ``130`` when the
  waiter is interrupted. Neither cancels anything.

**It returns only once every job of this submission has ended** (U15/D4,
#282 smoke F1). Once the run's outcome is decided, it keeps polling the
generation's ledgered jobs, the trailing recovery controller that every
controller pre-arms included, until none is queued, running or unanswered,
and then returns that outcome. A teardown it triggers (a DVC stage's
environment, a venv swap, a worktree cleanup) therefore cannot race that
controller.

**It is read-only.** It never aggregates, publishes or cancels. Its only write
is the verification cache that :func:`resolve_run_state` already refreshes, so
the double publication of the old ``--wait`` cannot come back.

**The launch form** (``phenotypic-wait --output out -- <submit...>``) runs the
submit command itself, because DVC aborts a stage whose command exits
non-zero and every SLURM submission exits ``4``. The child's ``4`` starts the
wait; any other child code is returned without polling (spec C3, "Launch").
That child is the only thing the waiter ever runs. When a job of the output is
already live, the waiter **attaches** to that run instead of launching (spec
C3, P2 review F2): that is the recovery after the job running ``dvc repro``
hits its walltime.

**Why it lives in ``_cli``.** :func:`resolve_run_state` takes an ``active``
lifecycle fence at face value and never asks the scheduler, so a dead finalizer
would read ``active`` forever. The scheduler query that tells a running run
from a dead one is :func:`live_slurm_job_ids`, which is in ``_cli``, and
``sdk_`` may not import ``_cli``.

**It does not serve ``--mode migrate``.** Migration keeps its lifecycle under
an external control root, so :func:`live_slurm_job_ids` sees none of its jobs.

Every scheduler and state read goes through a module-level wrapper
(``_run_snapshot``, ``_live_jobs``, ``_ledgered_jobs``, ``_fence_generation``,
``_published``, ``_cancelled``, ``_generation_failures``, ``_is_process_run``). Each imports
lazily, so ``phenotypic-wait --help`` loads no heavy module, and each is a
seam a test can replace.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import click

from phenotypic.sdk_ import RunExitCode

if TYPE_CHECKING:
    from ._cli_staged_orchestration import LiveSlurmJobs

__all__ = [
    "FinishedRunOutcome",
    "RunSnapshot",
    "check_submit_argv",
    "decide_wait_outcome",
    "finished_run_outcome",
    "main",
    "wait_for_run",
]

#: The default interval between polls, in seconds (spec C3).
DEFAULT_POLL_SECONDS = 60.0

#: Consecutive polls that may raise before the waiter exits ``ERROR``
#: (P2 review M5). A success resets the count.
MAX_CONSECUTIVE_POLL_ERRORS = 5

#: The exit code of an interrupted waiter, the one ``python -m phenotypic``
#: uses for an interrupt.
EXIT_INTERRUPTED = 130


class RunSnapshot(NamedTuple):
    """One poll's view of the run state.

    Attributes:
        completion: ``resolve_run_state(...).completion``.
        accepted: Accepted images in the run's inventory.
        verified: Of those, images with a valid success record.
        failed: Of those, images whose current outcome is a terminal failure.
        finished_with_failures: ``run_finished_with_failures`` over the same
            state: the failed count when the run finished with failures and
            its publication still covers it, else ``None`` (#283 PA4, D14).
        excluded_stores: ``excluded_store_names`` over the same state: the
            stores a finalize leaves out because they declare no table it
            can project (D15).
    """

    completion: str
    accepted: int = 0
    verified: int = 0
    failed: int = 0
    finished_with_failures: int | None = None
    excluded_stores: tuple[str, ...] = ()

    @property
    def unresolved(self) -> int:
        """Accepted images with neither a success nor a terminal failure."""
        return self.accepted - self.verified - self.failed


# ---------------------------------------------------------------------------
# Seams: each one reads, imports lazily, and is what tests replace
# ---------------------------------------------------------------------------


def _run_snapshot(output_dir: Path) -> RunSnapshot:
    """Return the completion verdict and the image counts of one shallow pass.

    One :func:`resolve_run_state` call per poll, so the verdict, the counts,
    the finished-with-failures verdict and the excluded-store names all
    describe the same instant (#283 N1, R2-I4).
    """
    from phenotypic.sdk_ import (
        excluded_store_names,
        resolve_run_state,
        run_finished_with_failures,
    )

    state = resolve_run_state(output_dir, depth="shallow")
    return RunSnapshot(
        completion=state.completion,
        accepted=state.diagnostics.accepted,
        verified=state.diagnostics.verified,
        failed=state.diagnostics.failed,
        finished_with_failures=run_finished_with_failures(state, output_dir),
        excluded_stores=excluded_store_names(state.images),
    )


class _InactiveJobMemo:
    """``scheduler_job_is_active``, remembering every ``False`` answer.

    A job SLURM reports ended never runs again under the same id, so that
    answer is final. Ordinary chunks and dispatchers never get a terminal
    ledger row, so without the memo every poll of a long drip-feed chain asks
    ``squeue`` (and ``sacct``, for a purged job) about every job the chain
    ever ran (P2 review M6). Only ``False`` is kept; ``True`` and ``None``
    are asked again. It lives for one waiter process, writes nothing and
    changes no verdict.
    """

    def __init__(self) -> None:
        self._inactive: set[str] = set()

    def __call__(self, job_id: str) -> bool | None:
        if job_id in self._inactive:
            return False
        from . import _cli_staged_orchestration

        state = _cli_staged_orchestration.scheduler_job_is_active(job_id)
        if state is False:
            self._inactive.add(job_id)
        return state

    def clear(self) -> None:
        """Forget every remembered answer."""
        self._inactive.clear()


#: The waiter process's one memo of ended jobs.
_INACTIVE_JOBS = _InactiveJobMemo()


def _live_jobs(output_dir: Path) -> "LiveSlurmJobs":
    """Return the jobs that may still own *output_dir*, from the scheduler."""
    from ._cli_staged_orchestration import live_slurm_job_ids

    return live_slurm_job_ids(output_dir, is_active=_INACTIVE_JOBS)


def _ledgered_jobs(output_dir: Path, generation: str | None) -> "LiveSlurmJobs":
    """Return the jobs *generation*'s ledger still owns, even after its fence closed.

    No generation (no SLURM submission was bound) owns none.
    """
    from ._cli_staged_orchestration import LiveSlurmJobs, ledgered_jobs_of_generation

    if generation is None:
        return LiveSlurmJobs()
    return ledgered_jobs_of_generation(
        output_dir, generation, is_active=_INACTIVE_JOBS
    )


class _FenceUnread:
    """The default of a seam's ``lifecycle=``: the seam reads the fence itself."""


#: Passed (by default) as a seam's ``lifecycle=``: read the fence afresh.
_UNREAD = _FenceUnread()


def _read_fence(
    output_dir: Path, lifecycle: Mapping[str, Any] | None | _FenceUnread
) -> Mapping[str, Any] | None:
    """Return *lifecycle*, or the fence on disk when it is :data:`_UNREAD`."""
    if not isinstance(lifecycle, _FenceUnread):
        return lifecycle
    from ._cli_slurm_lifecycle import load_slurm_lifecycle

    return load_slurm_lifecycle(output_dir)


def _fence_generation(output_dir: Path) -> str | None:
    """Return the lifecycle fence's generation, or ``None`` with no fence."""
    from ._cli_slurm_lifecycle import load_slurm_lifecycle

    lifecycle = load_slurm_lifecycle(output_dir)
    return None if lifecycle is None else str(lifecycle["generation"])


def _published(
    output_dir: Path,
    generation: str | None,
    *,
    lifecycle: Mapping[str, Any] | None | _FenceUnread = _UNREAD,
) -> bool:
    """Return whether the submission fenced by *generation* published.

    **This is the one place the "published by this submission" rule lives**
    (spec C3). With no fence at the first poll there is no SLURM submission
    to bind to (the run before it was local), so the run state alone decides
    and this returns ``True``. Otherwise any one of these is enough, and each
    names *generation* itself, so no clock is compared:

    * that generation's fence was closed by its finalizer: same generation,
      ``active: false``, ``closed_by`` is
      :data:`~phenotypic._cli._cli_slurm_lifecycle.FENCE_CLOSED_BY_FINALIZER`
      and no ``terminal_status``. A cancel leaves ``closed_by`` unset, so a
      cancelled resubmission ends unpublished;
    * the run completion marker is a finished one whose ``execution_epoch`` is
      that generation;
    * the aggregate proof is current and its ``execution_epoch`` is that
      generation. A proof written before the stamp existed has no
      ``execution_epoch`` and never counts.

    Matching state alone is deliberately not enough: a ``--mode measure``
    resubmission keeps no run state, so an earlier run's aggregate proof
    would still match it after the new finalizer died.

    **A fence of that generation carrying a ``terminal_status`` overrides all
    three** (#282 U16): the generation itself was declared failed. The
    measure finalizer closes its fence so when its pass left images neither
    republished nor journalled, after it has already stamped the aggregate
    proof with the generation, because those images' forward records still
    verify and the run state alone would read complete.

    *lifecycle* is the fence a caller already read
    (:func:`finished_run_outcome`'s one read); by default this reads it.
    """
    if generation is None:
        return True
    from phenotypic.sdk_ import run_completion_marker_path

    from ._cli_completion import valid_aggregate_snapshot
    from ._cli_slurm_lifecycle import FENCE_CLOSED_BY_FINALIZER

    lifecycle = _read_fence(output_dir, lifecycle)
    if (
        lifecycle is not None
        and lifecycle.get("generation") == generation
        and lifecycle.get("terminal_status")
    ):
        return False
    if (
        lifecycle is not None
        and lifecycle.get("generation") == generation
        and lifecycle.get("active") is False
        and lifecycle.get("closed_by") == FENCE_CLOSED_BY_FINALIZER
        and not lifecycle.get("terminal_status")
    ):
        return True
    try:
        marker = json.loads(
            run_completion_marker_path(output_dir).read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        marker = None
    if (
        isinstance(marker, dict)
        and marker.get("status") == "complete"
        and marker.get("finalizer_succeeded") is True
        and marker.get("execution_epoch") == generation
    ):
        return True
    aggregate = valid_aggregate_snapshot(output_dir)
    return (
        aggregate is not None
        and aggregate.get("execution_epoch") == generation
    )


def _cancelled(
    output_dir: Path,
    generation: str | None,
    *,
    lifecycle: Mapping[str, Any] | None | _FenceUnread = _UNREAD,
) -> bool:
    """Return whether *generation*'s fence has a cancellation-style close.

    That is a cancel (``cancel_generation``, ``deactivate_orchestration``), a
    legacy failure teardown, or a retirement by a later run: each closes the fence
    and leaves ``closed_by`` unset. ``False`` with no generation and while the
    fence is still active. *lifecycle* is as for :func:`_published`.
    """
    if generation is None:
        return False
    from ._cli_slurm_lifecycle import (
        FENCE_CLOSED_BY_DISPATCHER,
        FENCE_CLOSED_BY_FINALIZER,
    )

    lifecycle = _read_fence(output_dir, lifecycle)
    return (
        lifecycle is not None
        and lifecycle.get("generation") == generation
        and lifecycle.get("active") is False
        and lifecycle.get("closed_by")
        not in (FENCE_CLOSED_BY_FINALIZER, FENCE_CLOSED_BY_DISPATCHER)
    )


def _generation_failures(output_dir: Path, generation: str | None) -> int:
    """Return how many images failed terminally under *generation*.

    Read from the terminal-failure journal. A SLURM worker records the
    generation it ran under in each row's ``lifecycle_epoch``
    (``PHENOTYPIC_SLURM_GENERATION``, the fence's own generation), so this is
    the SLURM twin of a local run's "failures this invocation recorded". It
    is also the only count that sees a ``--mode measure`` resubmission's
    failures: their work ids carry mode ``measure``, outside the forward
    inventory that :func:`resolve_run_state` counts (P2 review I5). Distinct
    work ids, so a retried image counts once. ``0`` with no generation.
    """
    if generation is None:
        return 0
    from ._cli_failure_tracker import terminal_failure_work_ids_under_epoch

    return len(terminal_failure_work_ids_under_epoch(output_dir, generation))


def _proof_published_by(
    output_dir: Path, generation: str | None
) -> dict[str, object] | None:
    """Return the aggregate marker *generation* published, or ``None``.

    The marker read raw, not validated: the question is whether this
    submission published, not whether its outputs still match. With
    *generation* ``None`` (no fence at the first poll) any marker counts;
    otherwise only one whose ``execution_epoch`` is *generation*. It decides
    only which exit-5 line prints (#283 PA4, plan review C1).
    """
    from phenotypic.sdk_ import aggregate_publication_marker_path

    try:
        marker = json.loads(
            aggregate_publication_marker_path(output_dir).read_text(
                encoding="utf-8"
            )
        )
    except (OSError, ValueError):
        return None
    if not isinstance(marker, dict):
        return None
    if generation is not None and marker.get("execution_epoch") != generation:
        return None
    return marker


def _measure_refused(output_dir: Path) -> bool | None:
    """Return whether ``--mode measure`` would refuse the run's pipeline.

    It refuses, un-skippably, a pipeline whose measurers read reference
    metadata (``_cli_reference.refuse_measuring_reference_pipeline``), so the
    exit-5 line must not send the user there.

    **``None`` when the run's pipeline config cannot be read or loaded**, and
    the line then names both remedies (PR A final review Minor 8). Failing
    open -- ``False``, so the line names ``--mode measure`` alone -- picked
    the remedy measure mode refuses for every reference-metadata pipeline the
    waiter could not load.

    The config is read here and its **text** handed to
    :meth:`ImagePipeline.from_json`, never the path: ``from_json`` reads a
    path of 256 characters or more as JSON text, and a deep output root
    reaches that length.
    """
    try:
        from phenotypic import ImagePipeline
        from phenotypic.sdk_ import resolve_pipeline_config_path

        from ._cli_reference import reference_operation_paths

        text = resolve_pipeline_config_path(output_dir).read_text(
            encoding="utf-8"
        )
        pipeline = ImagePipeline.from_json(text)
        return bool(reference_operation_paths(pipeline, "measure"))
    except Exception:  # noqa: BLE001 -- unknown, so the line names both remedies
        return None


def _stale_all_failed(output_dir: Path, snapshot: RunSnapshot) -> int | None:
    """Return the failed count when every image failed beside old deliverables.

    The R3-I2 state (spec PA4 step 4): every accepted image's verdict is
    ``failed`` and a master or mirror Parquet is on disk. An all-failed
    finalize writes no deliverable, so one there was left by an earlier
    generation, and ``--restart`` keeps ``deliverables/``. The verdict
    refuses such a run, so it ends ``5`` although its finalizer published.
    The counts come from the poll's own snapshot and the existence check is
    the claim gate's, ``measurement_deliverable_exists``, so the waiter and
    the GUI name the same remedy for the same tree. ``None`` otherwise.
    """
    if not (
        snapshot.completion == "failed"
        and snapshot.accepted > 0
        and snapshot.failed == snapshot.accepted
    ):
        return None
    from phenotypic.sdk_ import measurement_deliverable_exists

    if not measurement_deliverable_exists(output_dir):
        return None
    return snapshot.failed


def _is_process_run(output_dir: Path) -> bool:
    """Return whether the run config records a ``--mode process`` layer."""
    from phenotypic.sdk_ import resolve_processing_state_path

    try:
        raw = json.loads(
            resolve_processing_state_path(output_dir).read_text(
                encoding="utf-8"
            )
        )
    except (OSError, ValueError):
        return False
    config = raw.get("config") if isinstance(raw, dict) else None
    return isinstance(config, dict) and bool(config.get("process_only_layer"))


# ---------------------------------------------------------------------------
# The decision and the loop
# ---------------------------------------------------------------------------


def decide_wait_outcome(
    completion: str,
    live: "LiveSlurmJobs",
    *,
    published: bool,
    process_run: bool,
    unresolved: int = 0,
    generation_failures: int = 0,
    cancelled: bool = False,
    finished_with_failures: int | None = None,
) -> RunExitCode | None:
    """Return the exit code for one poll, or ``None`` to keep waiting.

    Applied top to bottom (spec C3):

    1. Any ``live``, ``unverified`` or ``unresolved`` job keeps it waiting,
       **before** any completion check. A measure or same-metadata recompile
       resubmission leaves the previous run's proof current, so ``complete``
       alone does not mean this submission finished. A scheduler that cannot
       answer is never read as "nothing running".
    2. ``complete`` and published: ``COMPLETE``, or ``COMPLETE_WITH_FAILURES``
       when this generation journalled terminal failures. Only a
       ``--mode measure`` resubmission gets there: the forward run state
       cannot see its failures (P2 review I5).
    3. ``failed``, every accepted image resolved, published, and the sdk_
       verdict ``run_finished_with_failures`` confirms it:
       ``COMPLETE_WITH_FAILURES``. An image with neither a success nor a
       failure record was never attempted (an array task killed before it
       wrote one), so such a run did not finish (P2 review I1, F5). A
       publication that no longer covers the run -- a finalize that excluded
       an unprojectable store, a metadata change after it -- is ``5``, not
       ``3`` (#283 D14): exit ``3`` always means the published outputs are
       current, as the GUI and a DVC stage read it.
    4. The same in a process run that was not cancelled:
       ``COMPLETE_WITH_FAILURES``. Process mode publishes no aggregate proof
       and no run proof over a failure, so there is nothing more to wait for.
    5. Anything else: ``ENDED_UNPUBLISHED``, meaning "ended without
       finishing; re-run the same command".

    Args:
        completion: ``resolve_run_state(...).completion``.
        live: The scheduler's answer from :func:`live_slurm_job_ids`.
        published: Whether this submission published (see ``_published``).
        process_run: Whether the run is a ``--mode process`` run.
        unresolved: Accepted images with neither a success nor a terminal
            failure record (:attr:`RunSnapshot.unresolved`).
        generation_failures: Images journalled as terminal failures under
            this submission's generation (see ``_generation_failures``).
        cancelled: Whether this submission has a cancellation-style fence close
            (see ``_cancelled``).
        finished_with_failures: ``run_finished_with_failures`` over the poll's
            run state (:attr:`RunSnapshot.finished_with_failures`), taken as
            a value so this function stays pure.
    """
    if live:
        return None
    if published and completion == "complete":
        if generation_failures:
            return RunExitCode.COMPLETE_WITH_FAILURES
        return RunExitCode.COMPLETE
    if (
        completion == "failed"
        and unresolved == 0
        and (
            (published and finished_with_failures is not None)
            or (process_run and not cancelled)
        )
    ):
        return RunExitCode.COMPLETE_WITH_FAILURES
    return RunExitCode.ENDED_UNPUBLISHED


def _describe_jobs(live: "LiveSlurmJobs") -> str:
    """Return the live-job groups and why each keeps the waiter waiting."""
    if not live:
        return "no live SLURM job"
    parts = []
    if live.live:
        parts.append(f"active: {', '.join(live.live)}")
    if live.unverified:
        parts.append(
            f"unverified (the scheduler could not answer for them): "
            f"{', '.join(live.unverified)}"
        )
    if live.unresolved:
        parts.append(
            "unresolved (the scheduler could not be queried for these "
            f"submissions): {', '.join(live.unresolved)}"
        )
    return "; ".join(parts)


def _accepted_failures_line(count: int | None) -> str:
    """The line ``--accept-failures`` prints when it turns a ``3`` into ``0``."""
    counted = (
        f"{count} image(s) failed terminally"
        if count
        else "some images failed terminally"
    )
    return (
        f"phenotypic-wait: --accept-failures: {counted}; exiting "
        f"{int(RunExitCode.COMPLETE)} instead of "
        f"{int(RunExitCode.COMPLETE_WITH_FAILURES)}. The terminal-failure "
        "journal still records them."
    )


def _unpublished_line(
    output_dir: Path,
    *,
    cancelled: bool,
    generation: str | None = None,
    published_proof: Mapping[str, object] | None = None,
    excluded_stores: tuple[str, ...] = (),
    measure_refused: bool | None = False,
    stale_failed: int | None = None,
    lifecycle: Mapping[str, Any] | None | _FenceUnread = _UNREAD,
) -> str:
    """Why an ``ENDED_UNPUBLISHED`` run with every image resolved ended.

    The run state records **that** the finalizer did not publish, never
    **why**: a non-stale embedding it could not read, a finalizer killed for
    running out of memory or time. So the line names where the finalizer's
    log is (#281 P4 review Q2), unless the submission was cancelled.

    **When this submission did publish** (*published_proof*, see
    :func:`_proof_published_by`), its outputs no longer cover the run (#283
    D14), and the line says so instead (N3). It names a store only when
    *excluded_stores* -- the per-image unprojectable predicate,
    ``excluded_store_names`` -- names one, never from "verified minus
    sources", which a rolling input reaches with nothing wrong (R2-C1). The
    remedy is ``--mode measure``, or ``--restart`` when *measure_refused*
    (the pipeline reads reference metadata, which measure mode refuses), or
    both when it is ``None`` (the pipeline could not be loaded to ask).

    **When every accepted image failed beside an earlier generation's
    master or mirror** (*stale_failed*, the failed count; spec PA4 step 4,
    plan re-review R3-I2), the finalizer did publish as it should, and a
    plain re-run leaves the tree as it is, so the line names neither the
    finalizer nor a re-run. It gives the claim gate's remedy instead (PR A
    final review I-1).

    **When a finalizer ended its own pass unfinished** (#282 U16: a fence
    carrying a ``terminal_status`` and its ``terminal_error``, not cancelled),
    the line repeats the finalizer's own reason, **before** the
    *published_proof* arm: the SLURM ``--mode measure`` finalizer stamps the
    aggregate proof with the generation and only then closes the fence
    failed, so this submission did publish, yet the gap wording would hide
    the reason the finalizer recorded. A cancel keeps its own line, as it did
    before #283. Only *generation*'s own fence counts, the match
    :func:`_published` makes: a fence another invocation published after
    this one closed (its run started while the trailing controller drained)
    never lends this submission its ``terminal_error`` (merge review m1).
    """
    from phenotypic.sdk_ import slurm_logs_dir

    error = _terminal_error(_read_fence(output_dir, lifecycle), generation)
    if error and not cancelled:
        # A finalizer that ended its own pass unfinished says why (U16).
        return (
            f"phenotypic-wait: this submission ended unfinished: "
            f"{error} The finalizer log under "
            f"{slurm_logs_dir(output_dir)} names each image."
        )
    if published_proof is not None:
        if excluded_stores:
            if measure_refused is None:
                remedy = (
                    "Re-measure those stores with `--mode measure`; its "
                    "finalize republishes the outputs. The run's pipeline "
                    "could not be loaded to check: if it reads reference "
                    "metadata, which `--mode measure` refuses, re-run those "
                    "stores' images with `--restart` instead."
                )
            elif measure_refused:
                remedy = (
                    "Re-run those stores' images with `--restart`; a "
                    "pipeline that reads reference metadata cannot be "
                    "re-measured with `--mode measure`."
                )
            else:
                remedy = (
                    "Re-measure those stores with `--mode measure`; its "
                    "finalize republishes the outputs."
                )
            return (
                "phenotypic-wait: the published outputs leave out "
                f"{', '.join(excluded_stores)}, because their stores declare "
                "no table the finalizer can project (its log under "
                f"{slurm_logs_dir(output_dir)} says why). {remedy}"
            )
        return (
            "phenotypic-wait: this submission published, but its published "
            "outputs no longer cover the run: images verified after it "
            "published, or the metadata, pipeline or input set changed. "
            "Re-run the same command."
        )
    if stale_failed is not None:
        return (
            f"phenotypic-wait: output has {stale_failed} failed image(s) and "
            "a master from an earlier run, so it cannot be read as finished; "
            "re-run with --retry-failures until an image verifies, or start "
            "over with --overwrite."
        )
    if cancelled:
        return (
            "phenotypic-wait: this submission was cancelled before it "
            "published. Re-run the same command to finish the run."
        )

    return (
        "phenotypic-wait: no job is alive and this submission published "
        "nothing, so its finalizer failed or never ran; see the finalizer "
        f"log under {slurm_logs_dir(output_dir)} for why. Re-run the same "
        "command once that cause is fixed."
    )


def _ended_unpublished_explanation(
    output_dir: Path,
    snapshot: RunSnapshot,
    *,
    cancelled: bool,
    generation: str | None,
) -> str:
    """The line that says why an ``ENDED_UNPUBLISHED`` run ended.

    Called at the poll that decides the outcome, with that poll's
    *snapshot*, so every input it reads -- *snapshot*'s ``excluded_stores``
    (#283 R2-I4), the proof this submission published, the stale-master
    check, the measure refusal and the fence -- is read in the same pass as
    the outcome, never after the U15 drain (merge review m2).
    """
    from ._cli_slurm_lifecycle import FENCE_CLOSED_BY_DISPATCHER

    lifecycle = _read_fence(output_dir, _UNREAD)
    if lifecycle and lifecycle.get("closed_by") == FENCE_CLOSED_BY_DISPATCHER:
        error = _terminal_error(lifecycle, generation)
        if error:
            return f"phenotypic-wait: this submission ended unfinished: {error}"
    if snapshot.unresolved > 0:
        return (
            f"phenotypic-wait: {snapshot.unresolved} accepted image(s) have "
            "neither a success nor a terminal failure record, so the run "
            "did not finish. Re-run the same command to process them."
        )
    published_proof = _proof_published_by(output_dir, generation)
    names_stores = published_proof is not None and bool(snapshot.excluded_stores)
    return _unpublished_line(
        output_dir,
        cancelled=cancelled,
        generation=generation,
        published_proof=published_proof,
        excluded_stores=snapshot.excluded_stores,
        measure_refused=names_stores and _measure_refused(output_dir),
        stale_failed=_stale_all_failed(output_dir, snapshot),
        lifecycle=lifecycle,
    )


def _report_outcome(
    outcome: RunExitCode,
    snapshot: RunSnapshot,
    generation_failures: int,
    *,
    accept_failures: bool,
    echo: Callable[[str], object],
    unpublished_line: str | None = None,
) -> RunExitCode:
    """Print why the wait ended, apply ``--accept-failures``, return the code.

    For ``ENDED_UNPUBLISHED`` it prints *unpublished_line*, which
    :func:`_ended_unpublished_explanation` built at the deciding poll.
    """
    if outcome is RunExitCode.COMPLETE_WITH_FAILURES:
        count = (
            snapshot.failed
            if snapshot.completion == "failed"
            else generation_failures
        )
        echo(f"phenotypic-wait: {count} image(s) failed terminally.")
        if accept_failures:
            echo(_accepted_failures_line(count))
            outcome = RunExitCode.COMPLETE
    elif outcome is RunExitCode.ENDED_UNPUBLISHED and unpublished_line:
        echo(unpublished_line)
    echo(f"phenotypic-wait: {outcome.name} (exit {int(outcome)})")
    return outcome


def _ended_outcome(
    output_dir: Path,
    generation: str | None,
    snapshot: RunSnapshot,
    live: "LiveSlurmJobs",
    *,
    lifecycle: Mapping[str, Any] | None | _FenceUnread = _UNREAD,
) -> tuple[RunExitCode | None, int, bool]:
    """Decide one poll from *snapshot* and the other seams.

    *lifecycle*, when given, is the fence the caller read once, handed to
    ``_published`` and ``_cancelled`` so both judge that one read
    (:func:`finished_run_outcome`). The waiter's loop leaves it unread, so
    those seams keep their two-argument form, the one tests replace.

    Returns:
        ``(outcome, generation failures, cancelled)``: the outcome, and the
        two seam values the report needs again.
    """
    fence: dict[str, Any] = (
        {} if isinstance(lifecycle, _FenceUnread) else {"lifecycle": lifecycle}
    )
    failures = _generation_failures(output_dir, generation)
    cancelled = _cancelled(output_dir, generation, **fence)
    outcome = decide_wait_outcome(
        snapshot.completion,
        live,
        published=_published(output_dir, generation, **fence),
        process_run=_is_process_run(output_dir),
        unresolved=snapshot.unresolved,
        generation_failures=failures,
        cancelled=cancelled,
        finished_with_failures=snapshot.finished_with_failures,
    )
    return outcome, failures, cancelled


class FinishedRunOutcome(NamedTuple):
    """What :func:`finished_run_outcome` decided, from one snapshot.

    Every field comes from the same snapshot and the same fence read as the
    code, so the SLURM observer reads a run's outcome, its counts and its
    reason as one instant, and imports nothing private from this module
    (#282 PB5, altitude A4). The defaults keep a two-field construction
    valid.

    Attributes:
        code: The exit code the run ended with (``None`` only for a live
            job, which :func:`finished_run_outcome` never passes).
        failed_images: :attr:`RunSnapshot.finished_with_failures` from the
            same snapshot the code was decided on: the run's N when the
            verdict confirms it finished with failures, else ``None``.
        generation_failures: Images journalled as terminal failures under
            the generation (``_generation_failures``): a ``--mode measure``
            pass's own count, outside the forward inventory.
        cancelled: Whether the generation's fence was closed other than by
            its finalizer (``_cancelled``).
        terminal_error: The fence's ``terminal_error`` when **this
            generation's** fence carries a ``terminal_status`` (#282 U16, a
            measure pass that ended unfinished; or a forward fence a failed
            chunk submission closed), else ``None``. A fence another
            generation now owns never lends its reason (merge review m1).
    """

    code: RunExitCode | None
    failed_images: int | None
    generation_failures: int = 0
    cancelled: bool = False
    terminal_error: str | None = None


def _terminal_error(
    lifecycle: Mapping[str, Any] | None, generation: str | None
) -> str | None:
    """Return *generation*'s own fence's ``terminal_error``, or ``None``."""
    if (
        generation is None
        or lifecycle is None
        or lifecycle.get("generation") != generation
        or not lifecycle.get("terminal_status")
    ):
        return None
    error = lifecycle.get("terminal_error")
    return str(error) if error else None


def finished_run_outcome(
    output_dir: Path, generation: str | None
) -> FinishedRunOutcome:
    """Return the exit code the run under *generation* ended with, and its N.

    :func:`decide_wait_outcome` over one :func:`_run_snapshot` and the other
    seams, with the live-jobs check left to the caller: the SLURM observer
    calls this only once it has confirmed every job of *generation* inactive
    (#283 PA4). The observer's one ``_cli`` reader of this question, so the
    GUI and ``phenotypic-wait`` cannot disagree about a run's code.

    The failed-image count rides on the result from the same snapshot (#283
    PA1 T5), so the observer can record N without a second
    ``resolve_run_state`` of its own, and the code and N describe one instant.
    So do this generation's failure count, whether its fence was cancelled,
    and its ``terminal_error`` (#282 PB5): the fence is read **once** here
    and handed to every seam that judges it.

    Args:
        output_dir: The run's ``--output`` root.
        generation: The generation the caller is bound to, or ``None``.

    Returns:
        A :class:`FinishedRunOutcome`; its ``code`` is never ``None`` in
        practice, since no live job is passed.
    """
    from ._cli_staged_orchestration import LiveSlurmJobs

    snapshot = _run_snapshot(output_dir)
    lifecycle = _read_fence(output_dir, _UNREAD)
    code, failures, cancelled = _ended_outcome(
        output_dir, generation, snapshot, LiveSlurmJobs(), lifecycle=lifecycle
    )
    return FinishedRunOutcome(
        code,
        snapshot.finished_with_failures,
        generation_failures=failures,
        cancelled=cancelled,
        terminal_error=_terminal_error(lifecycle, generation),
    )


def wait_for_run(
    output_dir: Path,
    *,
    poll_seconds: float = DEFAULT_POLL_SECONDS,
    timeout_seconds: float | None = None,
    accept_failures: bool = False,
    sleep: Callable[[float], object] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    echo: Callable[[str], object] = click.echo,
) -> RunExitCode:
    """Poll *output_dir* until its run ends, and return the run's exit code.

    The fence's generation is read **once, at the first poll**, and every
    later "did this submission publish?" question is asked about that
    generation. A fence that a later invocation replaces cannot then be
    mistaken for this one.

    Each poll reads the scheduler **before** the run state. If no job is
    alive at the first read, the state read after it already reflects
    everything those jobs wrote. In the other order, a finalizer that ends
    between the two reads would be judged on the state from before it
    published.

    Once a poll decides the run, that outcome is kept, and the waiter goes on
    polling the generation's ledgered jobs (``_ledgered_jobs``) until none is
    live, unverified or unresolved, under the same interval and timeout; then
    it returns the outcome (U15/D4). Every controller pre-arms a recovery
    controller, the one after the finalizer included, and the finalizer's
    fence close makes :func:`live_slurm_job_ids` answer empty while that
    controller is still queued (#282 smoke F1).

    Each poll prints one line: the completion verdict, the live-job groups
    and the elapsed time. A poll that raises prints its reason instead and is
    retried at the next interval. :data:`MAX_CONSECUTIVE_POLL_ERRORS` in a
    row end the wait with ``ERROR``, naming the last reason, so a broken
    read does not end days of waiting with a bare traceback (P2 review M5).

    Args:
        output_dir: The run's ``--output`` root.
        poll_seconds: Seconds between polls.
        timeout_seconds: Give up with ``WAIT_TIMEOUT`` after this long, or
            never when ``None``. Nothing is cancelled.
        accept_failures: Return ``COMPLETE`` where the run ended
            ``COMPLETE_WITH_FAILURES``, after printing the failure count
            (spec C3, P2 review F1).
        sleep: Injected for tests.
        clock: A monotonic clock, injected for tests.
        echo: Where poll lines go, injected for tests.

    Returns:
        The :class:`RunExitCode` the run ended with.
    """
    output_dir = Path(output_dir)
    start = clock()
    generation: str | None = None
    bound = False
    errors = 0
    # (outcome, snapshot, generation failures, exit-5 line), frozen at the
    # first poll that decides the run; later polls only drain its jobs.
    ended: tuple[RunExitCode, RunSnapshot, int, str | None] | None = None
    while True:
        lingering = None
        decided_now = False
        try:
            if not bound:
                generation = _fence_generation(output_dir)
                bound = True
            if ended is None:
                live = _live_jobs(output_dir)
                snapshot = _run_snapshot(output_dir)
                if not live:
                    outcome, failures, cancelled = _ended_outcome(
                        output_dir, generation, snapshot, live
                    )
                    if outcome is not None:
                        line = (
                            _ended_unpublished_explanation(
                                output_dir,
                                snapshot,
                                cancelled=cancelled,
                                generation=generation,
                            )
                            if outcome is RunExitCode.ENDED_UNPUBLISHED
                            else None
                        )
                        ended = (outcome, snapshot, failures, line)
                        decided_now = True
            if ended is not None:
                lingering = _ledgered_jobs(output_dir, generation)
        except Exception as exc:  # noqa: BLE001 -- every poll error is retried
            errors += 1
            elapsed = clock() - start
            reason = f"{type(exc).__name__}: {exc}"
            if errors >= MAX_CONSECUTIVE_POLL_ERRORS:
                echo(
                    f"phenotypic-wait: {errors} consecutive polls failed; "
                    f"giving up after {elapsed:.0f}s. Last reason: {reason}. "
                    "Nothing was cancelled, and the run may still be going. "
                    f"{RunExitCode.ERROR.name} (exit {int(RunExitCode.ERROR)})"
                )
                return RunExitCode.ERROR
            echo(
                f"phenotypic-wait: poll failed ({reason}); retrying "
                f"({errors} of {MAX_CONSECUTIVE_POLL_ERRORS}); "
                f"elapsed={elapsed:.0f}s"
            )
        else:
            errors = 0
            elapsed = clock() - start
            if ended is None or decided_now:
                echo(
                    f"phenotypic-wait: poll completion={snapshot.completion}; "
                    f"{_describe_jobs(live)}; elapsed={elapsed:.0f}s"
                )
            if ended is None:
                pass
            elif not lingering:
                outcome, snapshot, failures, line = ended
                return _report_outcome(
                    outcome,
                    snapshot,
                    failures,
                    accept_failures=accept_failures,
                    echo=echo,
                    unpublished_line=line,
                )
            else:
                # The run is over, but a job of this submission (the trailing
                # recovery controller, U15/D4) has not ended. An unanswered
                # job keeps it waiting, as it does before the run ends.
                echo(
                    f"phenotypic-wait: the run ended ({ended[0].name}); "
                    "waiting for this submission's ledgered jobs to end: "
                    f"{_describe_jobs(lingering)}; elapsed={elapsed:.0f}s"
                )
        if timeout_seconds is not None and elapsed >= timeout_seconds:
            echo(
                f"phenotypic-wait: gave up after {elapsed:.0f}s "
                f"(--timeout-seconds {timeout_seconds:g}); nothing was "
                f"cancelled. {RunExitCode.WAIT_TIMEOUT.name} "
                f"(exit {int(RunExitCode.WAIT_TIMEOUT)})"
            )
            return RunExitCode.WAIT_TIMEOUT
        interval = poll_seconds
        if timeout_seconds is not None:
            interval = min(interval, timeout_seconds - elapsed)
        sleep(interval)


# ---------------------------------------------------------------------------
# The launch form: phenotypic-wait --output <out> -- <submit...>
# ---------------------------------------------------------------------------

#: The shell's codes for a command that cannot be found or cannot be run.
_EXIT_NOT_FOUND = 127
_EXIT_NOT_EXECUTABLE = 126


class SubmitInterrupted(Exception):
    """The waiter was interrupted while the submit ran; ``code`` is the submit's."""

    def __init__(self, code: int) -> None:
        super().__init__(code)
        self.code = code


def _run_submit(argv: Sequence[str]) -> int:
    """Run the submit command and return its exit code.

    The command runs as an argv list, never through a shell, with the
    waiter's working directory, environment and standard streams. A child
    killed by signal N returns ``128 + N``, the shell's convention, and a
    program that cannot be found or executed returns ``127`` or ``126``.

    **An interrupt waits for the child** (P2 review M4). Ctrl-C reaches the
    child too (it shares the terminal's process group), and the child's own
    interrupt path is what records a submission it has already made.
    ``subprocess.run`` would kill the child a quarter of a second after the
    interrupt, possibly between its ``sbatch`` and its ledger row, so the
    child is waited for, however many interrupts arrive, and its code is
    raised as :class:`SubmitInterrupted` so the caller returns it without
    starting a wait.

    Raises:
        SubmitInterrupted: The waiter was interrupted; carries the child's
            code.
    """
    try:
        child = subprocess.Popen(list(argv))
    except FileNotFoundError as exc:
        click.echo(f"phenotypic-wait: cannot run the submit: {exc}", err=True)
        return _EXIT_NOT_FOUND
    except OSError as exc:
        click.echo(f"phenotypic-wait: cannot run the submit: {exc}", err=True)
        return _EXIT_NOT_EXECUTABLE
    interrupted = False
    while True:
        try:
            code = child.wait()
            break
        except KeyboardInterrupt:
            interrupted = True
            click.echo(
                "phenotypic-wait: interrupted; waiting for the submit to "
                "exit, so it can record what it submitted.",
                err=True,
            )
    code = 128 - code if code < 0 else code
    if interrupted:
        raise SubmitInterrupted(code)
    return code


#: Program names whose following tokens are PhenoTypic CLI arguments.
_PHENOTYPIC_PROGRAMS = frozenset({"phenotypic", "phenotypic.exe"})


def _phenotypic_arguments(argv: Sequence[str]) -> list[str] | None:
    """Return the tokens after the program ``phenotypic`` in *argv*.

    The program is the first ``-m phenotypic`` (or ``-mphenotypic``), or the
    first token whose file name is ``phenotypic`` (the console script, bare
    or by path). Everything before it belongs to a wrapper (``srun -o log``,
    ``uv run``, ``python``), whose options are not the run's (P2 review M3).

    Returns:
        The tokens after the program, or ``None`` when *argv* names none (a
        wrapper script), which is then not checked.
    """
    for index, token in enumerate(argv):
        if token == "-m" and index + 1 < len(argv):
            if argv[index + 1] == "phenotypic":
                return list(argv[index + 2 :])
        elif token == "-mphenotypic" or (
            not token.startswith("-")
            and Path(token).name in _PHENOTYPIC_PROGRAMS
        ):
            return list(argv[index + 1 :])
    return None


def _option_values(tokens: Sequence[str], long: str, short: str) -> list[str]:
    """Return every value *tokens* pass to *long* / *short*.

    Recognises ``--long X``, ``--long=X``, ``-s X`` and ``-sX``. Scanning
    stops at a ``--``, after which nothing is an option.
    """
    values = []
    for i, token in enumerate(tokens):
        if token == "--":
            break
        if token in (long, short):
            if i + 1 < len(tokens):
                values.append(tokens[i + 1])
        elif token.startswith(long + "="):
            values.append(token[len(long) + 1 :])
        elif token.startswith(short) and not token.startswith("--"):
            values.append(token[len(short) :])
    return values


def check_submit_argv(argv: Sequence[str], output_dir: Path) -> None:
    """Refuse a submit command the waiter could not wait for.

    Raised before anything runs, as a usage error (exit ``2``), for:

    * an empty command after ``--``;
    * a child running ``--mode migrate`` (``--mode=migrate``, ``-m migrate``,
      ``-mmigrate``), whose lifecycle the waiter cannot see;
    * a child naming an output (``-o X``, ``--output X``, ``--output=X``,
      ``-oX``) that resolves to a different path from *output_dir*. A
      relative path resolves against the current directory, which the child
      inherits.

    Only the tokens after the program ``phenotypic`` (or ``-m phenotypic``)
    are read, so a wrapper's own ``-o`` (``srun -o log python -m phenotypic
    ...``) is not taken as the run's output. A command that runs no
    ``phenotypic`` program by name, such as a wrapper script, is not checked.

    Args:
        argv: The submit command, everything after ``--``.
        output_dir: The waiter's own ``--output``.

    Raises:
        click.UsageError: For any of the cases above.
    """
    if not argv:
        raise click.UsageError(
            "nothing follows '--': give the submit command after it, e.g. "
            "'phenotypic-wait --output out -- python -m phenotypic ... "
            "-o out --slurm ...'."
        )
    tokens = _phenotypic_arguments(argv)
    if tokens is None:
        return
    if "migrate" in _option_values(tokens, "--mode", "-m"):
        raise click.UsageError(
            "phenotypic-wait does not serve --mode migrate: its lifecycle "
            "lives under an external control root the waiter cannot see."
        )
    expected = output_dir.resolve()
    for value in _option_values(tokens, "--output", "-o"):
        if Path(value).resolve() != expected:
            raise click.UsageError(
                f"the submit command writes to {value!r} "
                f"({Path(value).resolve()}), but --output is {expected}; "
                "the waiter would watch the wrong run."
            )


def _live_run_to_attach(output_dir: Path) -> str | None:
    """Describe a run of *output_dir* the scheduler reports live, or ``None``.

    Only jobs the scheduler reports **active** count (``LiveSlurmJobs.live``).
    With only ``unverified`` or ``unresolved`` jobs the submit is launched
    as usual and its own live-run guard refuses with the remedy, rather than
    the waiter attaching, possibly forever, to a run whose history SLURM has
    purged. A check that raises is reported and the submit is launched: the
    submit's guard asks the same question.
    """
    if not output_dir.is_dir():
        return None
    try:
        live = _live_jobs(output_dir)
        if not live.live:
            return None
        generation = _fence_generation(output_dir)
    except Exception as exc:  # noqa: BLE001 -- the submit's guard decides
        click.echo(
            f"phenotypic-wait: could not check for a live run "
            f"({type(exc).__name__}: {exc}); launching the submit, whose own "
            "guard refuses a live run."
        )
        return None
    label = generation if generation is not None else "unknown (no fence)"
    return f"generation {label}; active jobs {', '.join(live.live)}"


def _child_failure_count(output_dir: Path) -> int | None:
    """The run state's failure count after a local child exited ``3``."""
    try:
        return _run_snapshot(output_dir).failed
    except Exception:  # noqa: BLE001 -- the count is only printed
        return None


#: The ``ctx.meta`` key under which :class:`_WaitCommand` keeps the raw args.
_RAW_ARGS_KEY = "phenotypic_wait.raw_args"


class _WaitCommand(click.Command):
    """A command that keeps its raw arguments for the ``--`` check.

    Click consumes the ``--`` separator, so without the raw arguments the
    waiter could not tell ``-- cmd`` from a stray positional ``cmd``.
    """

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        ctx.meta[_RAW_ARGS_KEY] = list(args)
        return super().parse_args(ctx, args)


def _introduced_by_dashdash(raw_args: Sequence[str], n_submit: int) -> bool:
    """Return whether the trailing *n_submit* raw args follow a ``--``."""
    index = len(raw_args) - n_submit - 1
    return index >= 0 and raw_args[index] == "--"


def _launch_or_attach(
    submit_argv: Sequence[str], output_dir: Path, *, accept_failures: bool
) -> None:
    """Attach to a live run, or run the submit; return only to start waiting.

    Exits (``SystemExit``) with the submit's code whenever the submit did
    not exit ``4``, after mapping a ``3`` under ``--accept-failures``.
    """
    attach = _live_run_to_attach(output_dir)
    if attach is not None:
        click.echo(
            f"phenotypic-wait: a run of {output_dir} is already live "
            f"({attach}); attaching to it instead of launching the submit. "
            "The waiter cannot check that it runs the same pipeline."
        )
        return
    click.echo(f"phenotypic-wait: launching: {shlex.join(submit_argv)}")
    try:
        submitted = _run_submit(submit_argv)
    except SubmitInterrupted as exc:
        click.echo(
            f"phenotypic-wait: interrupted; the submit exited {exc.code}. "
            "Not waiting. Run the same command again to attach to a run it "
            "submitted."
        )
        raise SystemExit(exc.code) from None
    if submitted == RunExitCode.SUBMITTED:
        return
    if submitted == RunExitCode.COMPLETE_WITH_FAILURES and accept_failures:
        click.echo(_accepted_failures_line(_child_failure_count(output_dir)))
        raise SystemExit(int(RunExitCode.COMPLETE))
    click.echo(
        f"phenotypic-wait: the submit exited {submitted}, not "
        f"{int(RunExitCode.SUBMITTED)} (submitted); returning its "
        "code without waiting."
    )
    raise SystemExit(submitted)


@click.command(
    name="phenotypic-wait",
    cls=_WaitCommand,
    context_settings={
        "help_option_names": ["-h", "--help"],
        # The first positional ends the waiter's options, so a child's -o
        # or -h is never parsed as the waiter's own.
        "allow_interspersed_args": False,
    },
)
@click.option(
    "--output",
    "-o",
    "output_dir",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="The run's --output directory. Without '--' it must exist; with "
    "'--' the submit may create it.",
)
@click.option(
    "--poll-seconds",
    type=click.FloatRange(min=0, min_open=True),
    default=DEFAULT_POLL_SECONDS,
    show_default=True,
    help="Seconds between polls.",
)
@click.option(
    "--timeout-seconds",
    type=click.FloatRange(min=0),
    default=None,
    help="Give up after this many seconds (exit 6). Nothing is cancelled. "
    "Default: wait indefinitely.",
)
@click.option(
    "--accept-failures",
    is_flag=True,
    default=False,
    help="Exit 0 instead of 3 when the run finished with terminal image "
    "failures, after printing how many. Applies to a waited run and to a "
    "submit that ran locally; other codes are unchanged.",
)
@click.argument(
    "submit_argv",
    nargs=-1,
    type=click.UNPROCESSED,
    metavar="[-- SUBMIT_COMMAND...]",
)
def main(
    output_dir: Path,
    poll_seconds: float,
    timeout_seconds: float | None,
    accept_failures: bool,
    submit_argv: tuple[str, ...],
) -> None:
    """Wait for a SLURM PhenoTypic run to end, and exit with its code.

    \b
    Launch and wait (one command, e.g. a DVC stage's cmd):
      phenotypic-wait --output out -- python -m phenotypic -i data -o out
          -p pipeline.pht-pipe.json --slurm slurm_partition=intel
    Wait for a run submitted separately:
      phenotypic-wait --output out

    Everything after -- is the submit command, run without a shell. If it
    exits 4 (submitted), the waiter waits; any other exit code is returned
    as-is, without waiting (a signal N gives 128+N). If a job of --output is
    already running, the submit is skipped and the waiter attaches to that
    run. Refused with exit 2 before launching: nothing after --, a submit
    with --mode migrate, or a submit whose -o/--output (read after the
    program 'phenotypic') is a different directory from --output.

    Exit codes once the run ends: 0 complete; 3 complete with terminal image
    failures (0 with --accept-failures, which maps only this 3); 5 the run
    ended without finishing (nothing was published, images were never
    attempted, or the published outputs no longer cover the run, for example
    because a store the finalizer could not project was left out): re-run the
    same command, or re-measure the stores the message names; when every
    image failed beside an earlier run's master (after --restart), re-run
    with --retry-failures until an image verifies, or use --overwrite;
    6 --timeout-seconds elapsed (it bounds the wait, never the submit);
    1 polling kept failing; 130 interrupted.

    It never aggregates, publishes or cancels, and submits only the command
    after --. It does not serve --mode migrate.
    """
    raw_args = click.get_current_context().meta.get(_RAW_ARGS_KEY, [])
    if submit_argv or _introduced_by_dashdash(raw_args, 0):
        if not _introduced_by_dashdash(raw_args, len(submit_argv)):
            raise click.UsageError(
                f"unexpected argument {submit_argv[0]!r}; put the submit "
                "command after '--'."
            )
        check_submit_argv(submit_argv, output_dir)
        _launch_or_attach(
            submit_argv, output_dir, accept_failures=accept_failures
        )
    elif not output_dir.is_dir():
        raise click.BadParameter(
            f"Directory '{output_dir}' does not exist.",
            param_hint="'--output' / '-o'",
        )
    try:
        code = wait_for_run(
            output_dir,
            poll_seconds=poll_seconds,
            timeout_seconds=timeout_seconds,
            accept_failures=accept_failures,
        )
    except KeyboardInterrupt:
        click.echo(
            "phenotypic-wait: interrupted. Nothing was cancelled; the run "
            "goes on. Run the same command again to wait for it."
        )
        raise SystemExit(EXIT_INTERRUPTED) from None
    raise SystemExit(int(code))
