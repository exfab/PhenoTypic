"""Recent Runs scanner — sandbox-driven, classifier-typed.

The Run console's "Recent Runs" side panel is rehydrated on every
sandbox refresh by walking the sandbox tree, classifying each directory,
and surfacing those with ``has_dashboard`` (the iframe link) or
``is_cli_output`` (a complete run that may have no dashboard left
behind).

This is a thin wrapper over :class:`RunRegistry.rehydrate_from_sandbox`
that returns view-friendly rows (relative paths, status icons, last-
modified timestamps) without leaking the registry implementation into
the UI layer.
"""
from __future__ import annotations

import logging
import threading
import weakref
from dataclasses import dataclass
from pathlib import Path

from phenotypic._gui.shell._classifier import classify
from phenotypic._gui.shell._runs_registry import (
    CliMode,
    RunMode,
    RunRegistry,
    RunStatus,
)
from phenotypic._gui.shell._sandbox import SandboxRoot

logger = logging.getLogger(__name__)

__all__ = ["RecentRunRow", "scan_recent_runs"]

_CACHE_LOCK = threading.Lock()
_REGISTRY_ROWS: weakref.WeakKeyDictionary[
    RunRegistry, tuple[Path, int, int, tuple["RecentRunRow", ...]]
] = weakref.WeakKeyDictionary()


@dataclass(frozen=True)
class RecentRunRow:
    """One row in the Run console's Recent Runs panel.

    Attributes:
        rel_path: Path of the output dir relative to sandbox root. Used
            both as a display label and as the iframe-src component
            (``/runs/<rel>/deliverables/dashboard.html``).
        status: One of :data:`RunStatus`. The six this surface can show are
            ``"running"``, ``"complete"``, ``"complete_with_failures"``
            (rendered ``complete · N failed``, #283 PA4), ``"incomplete"``,
            ``"failed"`` and ``"cancelled"``, plus ``"unknown"``, which means
            **this directory
            holds no run of ours** and nothing else. ``"incomplete"`` -- a run
            the verdict knows did not finish -- was folded into ``"unknown"``
            until O-4, which is what made a run killed by OOM look the same as
            a foreign folder.
        has_dashboard: Whether ``<rel>/deliverables/dashboard.html``
            exists. The UI disables the "Open dashboard" link when
            ``False``.
        last_modified_seconds: Unix epoch (seconds) of the directory's
            most recent modification. Lets the UI sort by recency.
        mode: ``"local"`` / ``"slurm"`` / ``"unknown"``, from the CLI's
            ``job_metadata.json`` submission record. **Not from
            ``manifest.json``** -- spec §4.2 demoted it and P6 Task 4
            removed the last reader, so an output with no submission
            record reads ``"unknown"`` rather than defaulting to
            ``"local"``.
        failed_images: The record's N for ``"complete_with_failures"``, else
            ``None``; rendered through
            :func:`~phenotypic._gui.shell._runs_registry.status_label`.
        cli_mode: The record's CLI mode (#282 PB5). ``"measure"`` is shown
            beside :attr:`mode` in the Mode cell, never in the status label.
    """

    rel_path: str
    status: RunStatus
    has_dashboard: bool
    last_modified_seconds: float
    mode: RunMode
    failed_images: int | None = None
    cli_mode: CliMode = "full"


def scan_recent_runs(
    sandbox: SandboxRoot,
    *,
    registry: RunRegistry | None = None,
    max_depth: int = 3,
    refresh: bool = False,
) -> list[RecentRunRow]:
    """Scan the sandbox + return recent-run rows sorted by recency.

    Args:
        sandbox: Sandbox root.
        registry: Optional :class:`RunRegistry` to update with newly
            discovered output dirs. If supplied, the registry is
            rehydrated as a side effect (cheap; idempotent on existing
            ``run_id`` keys).
        max_depth: How many levels below the root to scan. Default 3
            matches the spec's ``--scan-depth``.
        refresh: Explicitly rescan the sandbox before reading the registry.
            Normal interval redraws leave this false and use registry revision.

    Returns:
        List of :class:`RecentRunRow`, newest first. Empty if no output
        directories are found.
    """
    if registry is not None:
        root = sandbox.root.resolve(strict=False)
        with _CACHE_LOCK:
            cached = _REGISTRY_ROWS.get(registry)
        needs_initial_scan = cached is None
        if refresh or needs_initial_scan:
            try:
                registry.rehydrate_from_sandbox(
                    sandbox, max_depth=max_depth
                )
            except (PermissionError, FileNotFoundError, OSError):
                logger.warning(
                    "Recent-runs refresh skipped an unreadable path",
                    exc_info=True,
                )
        revision = registry.revision
        with _CACHE_LOCK:
            cached = _REGISTRY_ROWS.get(registry)
            if (
                cached is not None
                and cached[0] == root
                and cached[1] == max_depth
                and cached[2] == revision
            ):
                return list(cached[3])
        records = registry.list()
    else:
        # Standalone path (no registry stash): build records lazily.
        tmp_registry = RunRegistry()
        try:
            tmp_registry.rehydrate_from_sandbox(
                sandbox, max_depth=max_depth
            )
        except (PermissionError, FileNotFoundError, OSError):
            logger.warning(
                "Recent-runs scan skipped an unreadable path",
                exc_info=True,
            )
        records = tmp_registry.list()

    rows: list[RecentRunRow] = []
    for record in records:
        try:
            stat_info = record.output_dir.stat()
        except OSError:
            continue
        caps = classify(record.output_dir)
        rows.append(
            RecentRunRow(
                rel_path=record.rel_path,
                status=record.status,
                has_dashboard=caps.has_dashboard,
                last_modified_seconds=stat_info.st_mtime,
                mode=record.mode,
                failed_images=record.failed_images,
                cli_mode=record.cli_mode,
            )
        )
    rows.sort(key=lambda r: r.last_modified_seconds, reverse=True)
    if registry is not None:
        with _CACHE_LOCK:
            _REGISTRY_ROWS[registry] = (
                sandbox.root.resolve(strict=False),
                max_depth,
                registry.revision,
                tuple(rows),
            )
    return rows


# Re-export Path for type-hint clarity in callers that need to construct
# absolute paths from the rel_path.
_ = Path
