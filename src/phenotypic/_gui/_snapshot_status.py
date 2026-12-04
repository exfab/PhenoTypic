"""Shared status presentation for refreshable output snapshots.

**The badge answers two questions, not one** (spec §11, CAN-18). "Is the run
finished?" comes from :func:`~phenotypic.sdk_.resolve_run_state`; "does the
snapshot this session is holding still match disk?" comes from
``OutputRoot.snapshot_is_current``. Collapsing them loses a real state: a
re-finalize over an unchanged inventory rewrites the deliverables while
``completion`` stays ``complete``, so a badge driven by ``completion`` alone
reads "Current" over a stale mirror.

What this module no longer does is re-derive completion from
``inspect_output_consistency`` and re-hash the consumed-state
deliverables (``measurements.parquet``, ``measurements.tsv``, a legacy
``measurements.csv``, ``pipeline.pht-pipe.json``, ``curation_labels.parquet``,
``custom_categories.json``, ``qc.duckdb``, ``review_state.json``) on every
5-10 s poll. Dropping that
second read also fixes audit S2: the GUI's own curation write is no longer
reported back to the user as external drift, because the currency axis is
``snapshot_is_current``, which deliberately excludes GUI-owned mutable
state.

**A run that finished with failures** (#283 D3, I4) is ``failed`` by
completion, but when the sdk_ verdict
:func:`~phenotypic.sdk_.run_finished_with_failures` confirms it over the same
shallow state, its badge is a *finished* one and is asked the currency
question like ``complete``: "Run complete · N images failed" while the
snapshot is current, "Changed on disk" once it is not.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from phenotypic.sdk_ import resolve_run_state, run_finished_with_failures

if TYPE_CHECKING:
    from phenotypic._gui.results_viewer._output_root import OutputRoot
    from phenotypic.sdk_ import RunState

__all__ = ["finished_with_failures_label", "snapshot_refresh_status"]

#: The unfinished half of the badge: ``completion`` -> (label, colour).
#:
#: ``complete`` and ``active`` are deliberately absent, for opposite reasons.
#: ``complete`` is the only completion whose badge still depends on the second
#: axis, so it is answered by the currency check below. ``active`` is answered
#: by the liveness branch above, which owns the three different labels an
#: active run gets depending on whether Refresh is wired and whether the
#: binding was captured mid-run.
#:
#: ``test_every_completion_literal_has_a_badge`` binds this to
#: :data:`~phenotypic.sdk_._run_state.Completion`, so a fifth literal is a
#: failing test rather than a ``KeyError`` on a poll.
_UNFINISHED_BADGE: Mapping[str, tuple[str, str]] = {
    "incomplete": ("Run incomplete", "warning"),
    "failed": ("Run failed", "danger"),
}


def snapshot_refresh_status(
    output_root: "OutputRoot",
    *,
    refresh_supported: bool,
) -> tuple[str, str, bool]:
    """Return the snapshot label, color, and Refresh disabled state.

    Args:
        output_root: The bound output handle backing this session.
        refresh_supported: Whether an in-place Refresh is wired. ``False`` in
            the standalone apps, where the only remedy is a restart, so every
            branch reports a restart action and leaves the button disabled.

    Returns:
        ``(label, bootstrap colour, Refresh disabled)``.
    """
    state = _run_state(output_root)
    completion = state.completion if state is not None else None
    if output_root.active_run_is_currently_running() or completion == "active":
        if not refresh_supported:
            return (
                "Active run detected · restart app after it finishes",
                "warning",
                True,
            )
        if output_root.snapshot.active_run:
            return "Active run snapshot", "warning", True
        return "Active run detected · refresh snapshot", "warning", False
    if output_root.snapshot.active_run:
        if not refresh_supported:
            return "Run finished · restart standalone app", "info", True
        return "Run finished · refresh snapshot", "info", False
    failed_images = _confirmed_failed_images(state, output_root)
    unfinished = _UNFINISHED_BADGE.get(completion or "")
    if unfinished is not None and failed_images is None:
        label, color = unfinished
        return (
            f"{label} · {_remedy(refresh_supported)}",
            color,
            not refresh_supported,
        )
    # A confirmed run with failures falls through to the currency check, as
    # `complete` does (I4): returning above would badge a stale snapshot.
    if output_root.snapshot_is_current():
        if failed_images is not None:
            label = finished_with_failures_label(failed_images)
            if not refresh_supported:
                return f"{label} · restart app to refresh", "warning", True
            return label, "warning", False
        if not refresh_supported:
            return "Current · restart app to refresh", "success", True
        return "Current", "success", False
    if not refresh_supported:
        return "Changed on disk · restart standalone app", "danger", True
    return "Changed on disk", "danger", False


def finished_with_failures_label(failed_images: int | None) -> str:
    """Return the badge text for a run that finished with failures.

    "Run complete · N images failed" ("N images" is the spec's fixed copy,
    not pluralised), or "Run complete · some images failed" when N is
    unknown, so the badge never prints ``None`` (#283 review-pa1 I-3). The
    badge's own N comes from the verdict, which confirms a count or returns
    ``None``, so :func:`snapshot_refresh_status` passes a number today.

    Args:
        failed_images: The run's failed-image count, or ``None``.

    Returns:
        The label, without the standalone app's restart suffix.

    Example:
        >>> finished_with_failures_label(2)
        'Run complete · 2 images failed'
        >>> finished_with_failures_label(None)
        'Run complete · some images failed'
    """
    if failed_images is None:
        return "Run complete · some images failed"
    return f"Run complete · {failed_images} images failed"


def _run_state(output_root: "OutputRoot") -> "RunState | None":
    """Return the run's shallow state, or ``None`` for a standalone bundle.

    The whole state, not only its completion, so the finished-with-failures
    verdict judges the same instant the badge's completion describes
    (#283 N1).

    ``None`` fires on exactly one input: a portable ``deliverables/`` bundle,
    where :class:`~phenotypic.sdk_.BundleLayout` resolves ``output_root`` to
    ``None`` because there is no run directory above the deliverables and so
    no machine state to read. Passing that ``None`` to ``resolve_run_state``
    would raise ``TypeError`` out of a status poll; reporting it as
    ``incomplete`` would be worse, permanently badging every bundle as an
    unfinished run. A bundle has no completion question, so the badge skips
    to the currency question -- which is what the retired
    ``inspect_output_consistency`` did for a bundle too.

    ``depth="shallow"`` re-stats the verification cache rather than re-reading
    artifact bytes. The first poll of a session is cold and pays for a deep
    pass; every subsequent poll is served from the in-process cache.
    """
    root = output_root.layout.output_root
    if root is None:
        return None
    return resolve_run_state(root, depth="shallow")


def _confirmed_failed_images(
    state: "RunState | None", output_root: "OutputRoot"
) -> int | None:
    """Return N when the verdict confirms a ``failed`` run finished, else ``None``.

    Asked only of a ``failed`` state, over the state :func:`_run_state`
    already resolved, so it adds no ``resolve_run_state`` call.
    """
    if state is None or state.completion != "failed":
        return None
    root = output_root.layout.output_root
    if root is None:
        return None
    return run_finished_with_failures(state, root)


def _remedy(refresh_supported: bool) -> str:
    """Return the action clause for a session that can or cannot refresh."""
    if refresh_supported:
        return "refresh snapshot"
    return "restart standalone app"
