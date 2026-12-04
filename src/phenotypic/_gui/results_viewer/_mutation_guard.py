"""Central authorization for persistent Results and Analysis mutations.

Read-only output discovery intentionally accepts incomplete, failed and
active runs so users can still inspect whatever artifacts are present. That
is separate from write authority. Every GUI mutation must obtain a fresh
receipt from :class:`OutputMutationGuard` immediately before writing.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Final

from flask import current_app, has_app_context, has_request_context, request

from phenotypic._gui._binding_generation import (
    BINDING_GENERATION_PAYLOAD_KEY,
)
from phenotypic._gui._config import CFG_OUTPUT_MUTATION_GUARD
from phenotypic._gui.results_viewer._output_root import (
    resolve_output_run_state,
)
from phenotypic.sdk_ import RunState, run_finished_with_failures

if TYPE_CHECKING:
    from phenotypic._gui.results_viewer._output_root import OutputRoot

_PRESENTED_FROM_REQUEST: Final = object()


# `resolve_output_run_state` returns None for a standalone deliverables
# bundle. `OutputRoot` centralizes that for the state it holds; these helpers
# do the same for a state resolved fresh inside `authorize`, so the bundle
# case is decided once per question rather than at each comparison.


def mutation_failed_images(
    state: RunState | None, output_dir: Path | None
) -> int | None:
    """Return N for a run the verdict confirms finished with N failures.

    ``None`` for a bundle, a ``complete`` run, and every run the verdict
    does not confirm. The verdict is asked only for a ``failed`` run, so a
    complete run's write costs no aggregate-proof read.

    Args:
        state: A resolved run state, or ``None`` for a bundle.
        output_dir: The run output root *state* was resolved from, or
            ``None`` for a bundle.
    """
    if state is None or output_dir is None or state.completion != "failed":
        return None
    return run_finished_with_failures(state, output_dir)


def judge_mutation(
    state: RunState | None, output_dir: Path | None
) -> tuple[bool, int | None]:
    """Return ``(run_permits_mutation, mutation_failed_images)`` in one read.

    The guard needs both answers about the same instant, so the verdict is
    asked once and both are derived from it. Output discovery
    (``OutputRoot._discover_snapshot``) needs the same pair for the bound
    state (N, and whether the processing inventory may be reused), and asks
    here once for the same reason: each verdict on a ``failed`` run hashes
    every enforced descriptor of the aggregate proof (review-pa4-pa5 M-2).
    """
    if state is None or state.completion == "complete":
        return True, None
    failed = mutation_failed_images(state, output_dir)
    return failed is not None, failed


def run_permits_mutation(
    state: RunState | None, output_dir: Path | None
) -> bool:
    """Whether a run state authorizes a persistent GUI write (#283 PA10).

    ``True`` for exactly three inputs:

    * a standalone bundle (``state is None``): it has no run directory, so
      there is no run to be unfinished -- the answer the retired classifier
      gave by returning ``coherent`` for ``standalone_bundle=True``;
    * ``completion == "complete"``;
    * a run :func:`~phenotypic.sdk_.run_finished_with_failures` confirms
      over **that** ``state`` (N1): every accepted image verified or failed,
      and the aggregate publication still covers the run (or, for an
      all-failed run, nothing was published). The verdict carries the
      currency check with it, so a stale publication is not writable (C1).

    Never ``completion != "active"`` (CAN-17): an ``incomplete`` or an
    unconfirmed ``failed`` run is safe to read, not safe to write.

    Args:
        state: The caller's own resolved state, or ``None`` for a bundle.
        output_dir: The run output root *state* was resolved from.
    """
    return judge_mutation(state, output_dir)[0]


def _completion(state: RunState | None) -> str:
    """The completion token for a diagnostic, or ``"complete"`` for a bundle."""
    return "complete" if state is None else state.completion


def _advisories(state: RunState | None) -> tuple[str, ...]:
    """A freshly resolved state's advisories, or empty for a bundle."""
    return () if state is None else state.advisories


def _identity_digest(state: RunState | None) -> str:
    """A run's fencing digest, or ``""`` for a bundle."""
    return "" if state is None else state.identity.digest()


class OutputMutationBlocked(RuntimeError):
    """Raised before a write when the bound output is not authoritative."""


@dataclass(frozen=True)
class OutputMutationReceipt:
    """Fresh evidence authorizing one mutation attempt."""

    action: str
    binding_generation: str | None
    processing_fingerprint: str
    run_identity_digest: str
    #: N for a run the verdict confirmed finished with N failed images,
    #: ``None`` for a complete run or a bundle (#283 spec §9 call 14).
    failed_images: int | None
    authorized_at: datetime


@dataclass(frozen=True)
class OutputMutationGuard:
    """Bind one output snapshot and browser generation to every GUI write."""

    output_root: OutputRoot
    binding_generation: str | None

    def authorize(
        self,
        action: str,
        *,
        presented_generation: str | None | object = _PRESENTED_FROM_REQUEST,
    ) -> OutputMutationReceipt:
        """Return a fresh receipt or fail closed before the caller writes.

        Args:
            action: Reader-facing mutation name used in diagnostics.
            presented_generation: Browser generation to compare with this
                bound app. The default reads Dash's request payload. Tests and
                non-request callers may pass an explicit value.

        Returns:
            An immutable receipt recording the evidence checked immediately
            before the mutation.

        Raises:
            OutputMutationBlocked: If generation, run state, ownership, or
                the processing snapshot is stale.
        """
        supplied = (
            _presented_request_generation(self.binding_generation)
            if presented_generation is _PRESENTED_FROM_REQUEST
            else presented_generation
        )
        if supplied != self.binding_generation:
            raise OutputMutationBlocked(
                f"{action} blocked: this page belongs to an older output "
                "binding. Reload before retrying."
            )

        # A binding discovered from an unfinished run never gains write
        # authority in place. It carries only bounded structural processing
        # assurance and must be refreshed after the run completes.
        if not self.output_root.run_permits_mutation:
            detail = "; ".join(self.output_root.run_advisories)
            raise OutputMutationBlocked(
                f"{action} blocked: run state is "
                f"{self.output_root.run_completion}. {detail}"
            )
        if not self.output_root.has_exhaustive_processing_inventory:
            raise OutputMutationBlocked(
                f"{action} blocked: this read-only binding does not carry an "
                "exhaustive processing inventory. Refresh Results and Analysis."
            )

        # Check completion evidence on both sides of the exhaustive inventory
        # verification. This closes the mutation receipt over owner/manifest
        # changes without making read-only bindings walk unrelated artifacts.
        output_dir = self.output_root.layout.output_root
        fresh_state = resolve_output_run_state(
            self.output_root.layout, depth="deep"
        )
        fresh_digest = _identity_digest(fresh_state)
        fresh_permits, fresh_failed = judge_mutation(fresh_state, output_dir)
        if not fresh_permits:
            detail = "; ".join(_advisories(fresh_state))
            raise OutputMutationBlocked(
                f"{action} blocked: run state is "
                f"{_completion(fresh_state)}. {detail}"
            )
        if fresh_digest != _identity_digest(self.output_root.run_state):
            raise OutputMutationBlocked(
                f"{action} blocked: the run identity changed after this "
                "snapshot was bound. Refresh Results and Analysis."
            )
        # N is part of the verdict (PA10 check 4): a write authorized
        # against "N failed" is refused if the fresh verdict says otherwise.
        bound_failed = self.output_root.run_failed_images
        if fresh_failed != bound_failed:
            raise OutputMutationBlocked(
                f"{action} blocked: the failed image count changed from "
                f"{bound_failed} to {fresh_failed} after this snapshot was "
                "bound. Refresh Results and Analysis."
            )
        if self.output_root.active_run_is_currently_running():
            raise OutputMutationBlocked(
                f"{action} blocked: a nonterminal output owner is active."
            )
        if not self.output_root.snapshot_is_current():
            raise OutputMutationBlocked(
                f"{action} blocked: processing artifacts changed after this "
                "snapshot was bound. Refresh Results and Analysis."
            )
        verified_state = resolve_output_run_state(
            self.output_root.layout, depth="deep"
        )
        verified_permits, verified_failed = judge_mutation(
            verified_state, output_dir
        )
        # `has_active_owner` was `owner_status in {...}` with NO liveness
        # probe. `active_run_is_currently_running()` is that same predicate
        # and it survives Task 2, so it is used here rather than
        # `completion == "active"`, which additionally requires a live pid or
        # a SLURM lifecycle record and would therefore stop tripping on the
        # pid-less owner records a SLURM launch writes.
        if (
            not verified_permits
            or _identity_digest(verified_state) != fresh_digest
            or self.output_root.active_run_is_currently_running()
        ):
            raise OutputMutationBlocked(
                f"{action} blocked: the run changed while processing "
                "artifacts were verified. Refresh Results and Analysis."
            )
        # Its own check and message, not a fourth conjunct above: for a
        # failed run an unconfirmed verdict also reads as N = None, so
        # folding the two together would let either stand in for the other.
        if verified_failed != fresh_failed:
            raise OutputMutationBlocked(
                f"{action} blocked: the failed image count changed from "
                f"{fresh_failed} to {verified_failed} while processing "
                "artifacts were verified. Refresh Results and Analysis."
            )
        return OutputMutationReceipt(
            action=action,
            binding_generation=self.binding_generation,
            processing_fingerprint=(
                self.output_root.snapshot.processing_fingerprint
            ),
            run_identity_digest=fresh_digest,
            failed_images=fresh_failed,
            authorized_at=datetime.now(timezone.utc),
        )


def require_output_mutation(
    action: str,
    *,
    output_root: OutputRoot | None = None,
) -> OutputMutationReceipt:
    """Authorize one mutation through the app guard or an explicit snapshot.

    ``output_root`` is only a fallback for direct, non-request helper calls.
    Browser callbacks always use the guard installed on the current Flask
    application, which also carries the renderer binding generation.
    """
    guard = (
        current_app.config.get(CFG_OUTPUT_MUTATION_GUARD)
        if has_app_context()
        else None
    )
    if guard is None and output_root is not None:
        guard = OutputMutationGuard(output_root, None)
    if not isinstance(guard, OutputMutationGuard):
        raise OutputMutationBlocked(
            f"{action} blocked: no current output mutation authority exists."
        )
    return guard.authorize(action)


def output_mutations_disabled(output_root: OutputRoot) -> bool:
    """Return whether persistent controls must render disabled."""
    return (
        not output_root.run_permits_mutation or output_root.snapshot.active_run
    )


def output_read_only_diagnostic(output_root: OutputRoot) -> str | None:
    """Return a visible diagnostic for a browsable but non-mutable output."""
    if not output_mutations_disabled(output_root):
        return None
    reasons = "; ".join(output_root.run_advisories)
    return (
        f"Read-only output: run state is "
        f"{output_root.run_completion}. {reasons} Persistent QC, "
        "curation, Error, and Analysis actions are disabled. Browsing remains "
        "available; this viewer will not repair or resume the run."
    )


def _presented_request_generation(
    bound_generation: str | None,
) -> str | None:
    """Read Dash's renderer-injected generation from the current request."""
    if not has_request_context():
        # Direct internal calls are already bound to this guard instance.
        # Actual browser requests always take the strict payload branch below.
        return bound_generation
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return None
    value = payload.get(BINDING_GENERATION_PAYLOAD_KEY)
    return value if isinstance(value, str) else None


__all__ = [
    "OutputMutationBlocked",
    "OutputMutationGuard",
    "OutputMutationReceipt",
    "judge_mutation",
    "mutation_failed_images",
    "output_mutations_disabled",
    "output_read_only_diagnostic",
    "require_output_mutation",
    "run_permits_mutation",
]
