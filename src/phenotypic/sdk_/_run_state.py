"""Read-only resolution of a run's completion state.

**Readers only.** Spec §5.2 makes the read/write asymmetry structural: every
function that *publishes* state stays in :mod:`phenotypic._cli`, so a GUI
import of this module cannot reach one. INV-LAYER
(``tests/unit/sdk_/test_run_state_layering.py``) enforces both halves -- no
``phenotypic._cli`` import, and no writer in ``__all__``.

This module reads ``processing_state.json`` as plain JSON and never replays the
event log. That is possible because spec §4.2 demotes the event log out of the
evidence set and deletes ``processing_state.datasets.{completed,failed,started}``
from the file: what remains that a verdict depends on is ``config.work_ids``
and the digests, all literal JSON fields. See OPEN-QUESTIONS Q4.

The four frozen dataclasses are defined in
:mod:`phenotypic.sdk_._state_types` and re-exported here, which is where the
spec's function surface puts them. They live one module down so that
:mod:`phenotypic.sdk_._verification_cache` can cache whole ``ImageState``
objects without this module and that one importing each other.

**On the validation logic duplicated from ``_cli_completion``.** The marker
and proof readers below re-derive what ``valid_image_success``,
``valid_aggregate_snapshot`` and ``valid_run_completion`` decide today. That
is a second home for a format, which this change otherwise exists to remove,
and it is here because INV-LAYER forbids importing the CLI half while P1
moves no consumers. Two things keep it honest until **P6 Task 7** deletes the
CLI copies: every constant either side branches on lives in
``sdk_/_io_constants`` and is imported by both (``SUCCESS_MARKER_VERSION``,
the two artifact kinds, the two proof versions), and
``test_the_sdk_reader_agrees_with_the_cli_validator`` compares the two
implementations image by image over a real tree and its tamperings.
"""

from __future__ import annotations

import hashlib
import json
import stat
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

from . import _schema_shape
from ._digests import canonical_digest
from ._image_record import (
    PROVENANCE_MIGRATED,
    STAGE_MEASURED,
    read_image_record,
    record_provenance,
    record_rejection,
)
from ._io_constants import (
    AGGREGATE_PROOF_VERSION,
    ARTIFACT_KIND_FILE,
    ARTIFACT_KIND_STORE,
    MIGRATION_REMEDY,
    RUN_PROOF_VERSION,
    SUCCESS_MARKER_VERSION,
    aggregate_publication_marker_path,
    datasets_needing_migration,
    gui_launch_owner_path,
    image_record_path,
    master_measurements_parquet_path,
    measurements_parquet_path,
    resolve_processing_state_path,
    run_completion_marker_path,
    slurm_lifecycle_path,
    source_image_stem,
    terminal_failures_jsonl_path,
    zarr_store_path,
)
from ._state_types import (
    IDENTITY_DIGEST_FIELDS,
    Completion,
    Depth,
    ImageState,
    RunDiagnostics,
    RunIdentity,
    RunState,
    Verdict,
)
from ._verification_cache import (
    CachedVerification,
    clear_verification_cache,
    entry_is_still_current,
    persist_states,
    remember_states,
    warm_states,
)

# Module scope, unlike this module's other `ngff_` imports, because the two
# constants below are module-level bindings and cannot be resolved lazily.
# `ngff_` imports only `._atomic_io` at module scope, so there is no cycle,
# and it is `phenotypic.sdk_` -- INV-LAYER is untouched.
from .ngff_ import PhenotypicAttr as _PhenotypicAttr

#: Grows one name at a time, in the task that defines it. ``run_identity``,
#: ``assert_identity_current``, ``finalization_input_object`` and
#: ``resolve_run_state`` are named by spec §5.2 and belong here, but listing a
#: name this module does not yet bind is ruff **F822** -- an error under the
#: default ``F`` rule set this repo runs -- so each arrives with its own
#: implementation. Keeping the two in step is also what keeps every commit
#: importable, which is the phase-gate contract.
#:
#: ``clear_verification_cache`` is re-exported rather than defined here for the
#: same reason the four types are: spec §5.2 declares the public surface as
#: ``phenotypic.sdk_._run_state``, and the module split below it is a
#: cycle-breaking mechanism, not an interface change. It clears in-process
#: memory and touches no file, so it is not the kind of writer INV-LAYER keeps
#: out of this module.
__all__ = [
    "ImageState",
    "RunDiagnostics",
    "RunIdentity",
    "EMBED_STAGE_CONFIG_KEY",
    "RecordedEmbedStage",
    "RunState",
    "accepted_finalization_digests",
    "aggregate_proof_is_current",
    "assert_identity_current",
    "clear_verification_cache",
    "excluded_store_names",
    "fenced_artifact_path",
    "finalization_input_digest",
    "finalization_input_object",
    "marker_rejection",
    "recorded_embed_stage",
    "resolve_run_state",
    "run_finished_with_failures",
    "run_identity",
    "run_proof",
    "run_proof_is_current",
    "staged_image_is_complete",
]

#: Spec §5.5's object schema. A new finalization input is a bump handled by
#: the reader, never a second tree migration.
FINALIZATION_INPUT_SCHEMA_VERSION = 1


def _read_state_config(output_dir: Path) -> dict[str, object] | None:
    """Return ``processing_state.json``'s ``config`` block, or ``None``.

    Plain JSON, no event-log replay -- see the module docstring and
    OPEN-QUESTIONS Q4. Every failure returns ``None`` rather than raising,
    which is INV-VERDICT's degrade half at its lowest level: an unreadable
    state file must make a run look *less* finished, not make a caller
    explode.

    Args:
        output_dir: Run output root. May be any directory.

    Returns:
        The ``config`` mapping, or ``None`` when the file is absent,
        unreadable, not JSON, not an object, or carries no ``config`` object.
    """
    try:
        raw = json.loads(
            resolve_processing_state_path(output_dir).read_text(
                encoding="utf-8"
            )
        )
    except (OSError, ValueError, TypeError):
        return None
    config = raw.get("config") if isinstance(raw, dict) else None
    return config if isinstance(config, dict) else None


#: The ``processing_state.json`` config key holding a run's resolved
#: ``--embed-stage`` (#282). Defined here, the one layer the CLI and the GUI
#: may both import; ``_cli_embed_stage`` re-exports it (#283 PB2).
EMBED_STAGE_CONFIG_KEY = "embed_stage"


class RecordedEmbedStage(NamedTuple):
    """The ``--embed-stage`` a run recorded in its processing state.

    Attributes:
        stage: The recorded value, or ``None`` for a state written before
            #282, which the CLI reads as ``"inline"``.
    """

    stage: str | None


def recorded_embed_stage(output_dir: Path) -> RecordedEmbedStage | None:
    """The stage *output_dir*'s run recorded, or ``None`` when it holds no readable state.

    A plain read of the state's ``config`` block (:func:`_read_state_config`),
    never ``load_processing_state``, which migrates legacy files and replays
    the event log: the run console's launch plan asks this on a form change
    (#283 PB2, spec PB3). ``None`` means the launch is not a continuation.

    Args:
        output_dir: Any directory. Never raises.

    Returns:
        ``None`` with no readable ``processing_state.json``; otherwise the
        recorded value, ``RecordedEmbedStage(None)`` when the key is absent or
        not a string.
    """
    config = _read_state_config(output_dir)
    if config is None:
        return None
    value = config.get(EMBED_STAGE_CONFIG_KEY)
    return RecordedEmbedStage(stage=value if isinstance(value, str) else None)


def _read_json_object(path: Path) -> dict[str, object] | None:
    """Return one JSON object from ``path``, or ``None`` for anything else.

    The shared degrade path for every small sidecar this module reads -- the
    run proof, the aggregate proof, a per-image marker, the two liveness
    records. A truncated write, a directory in place of a file, a JSON array
    where an object belongs: all of them are ``None``, and none of them
    raise.
    """
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


def _optional_str(value: object) -> str | None:
    """Return ``value`` when it is a non-empty string, else ``None``."""
    return value if isinstance(value, str) and value else None


def _finalization_inputs(config: Mapping[str, object]) -> dict[str, object]:
    """Build spec §5.5's object from an already-read ``config`` block.

    Threaded rather than re-read: :func:`resolve_run_state` would otherwise
    open ``processing_state.json`` four times per call -- once for the
    config, once inside :func:`run_identity`, and twice more for the two
    finalization digests -- on a path the GUI polls every five seconds.
    """
    return {
        "schema_version": FINALIZATION_INPUT_SCHEMA_VERSION,
        "metadata_sha256": config.get("metadata_sha256"),
        "include_dataset_column": config.get("include_dataset_column"),
        "no_qc": config.get("no_qc", False),
    }


def finalization_input_digest(config: Mapping[str, object]) -> str:
    """Return the digest a **newly written** proof must carry.

    One spelling, always the versioned one. This is the publishers' half of a
    deliberate pair: publishers call this, validators call
    :func:`accepted_finalization_digests`. Keeping only this one would reject
    every proof already on disk; keeping only the tolerant one would let a
    publisher emit a spelling no validator was ever told about.

    Splitting them is also what makes P4's bump a one-line change here rather
    than a coordinated edit across two modules that nothing pins together --
    the failure mode gate finding F4 describes, where
    ``current_aggregate_is_current`` computes the unversioned spelling *only*
    and every completion surface in the product returns "not complete" on the
    day the publishers move.

    Args:
        config: An already-read ``processing_state.json`` ``config`` block.

    Returns:
        The canonical digest of the versioned finalization-input object.
    """
    return canonical_digest(_finalization_inputs(config))


def finalization_input_object(output_dir: Path) -> dict[str, object]:
    """Return the versioned finalization-input object (spec §5.5).

    The object, not its digest: a caller that needs the digest passes this to
    :func:`phenotypic.sdk_._digests.canonical_digest`, and a caller that needs
    to *explain* a mismatch -- "the metadata snapshot changed" rather than
    "the digest changed" -- reads the fields.

    ``schema_version`` is what makes adding a fourth input a reader-side bump
    instead of a second tree migration.

    Args:
        output_dir: Run output root.

    Returns:
        ``{"schema_version", "metadata_sha256", "include_dataset_column",
        "no_qc"}``. Every value comes from ``config`` via ``.get`` and is
        ``None`` when the run never recorded it -- a shape with no state file
        at all still returns the four keys.
    """
    return _finalization_inputs(_read_state_config(output_dir) or {})


def _scheduler_epoch(output_dir: Path) -> str | None:
    """Return the SLURM launch generation currently fencing this output.

    Read here rather than imported from ``_cli_slurm_lifecycle`` because
    INV-LAYER forbids this module naming :mod:`phenotypic._cli`. The field is
    read for its *value*, not its liveness -- :func:`_liveness` is what asks
    whether the generation is still running.

    ``generation`` falls back to ``epoch``, matching the v1 records
    ``load_slurm_lifecycle`` still accepts.
    """
    record = _read_json_object(slurm_lifecycle_path(output_dir))
    if record is None:
        return None
    return _optional_str(record.get("generation")) or _optional_str(
        record.get("epoch")
    )


def _owner_generation(output_dir: Path) -> str | None:
    """Return the GUI launch generation recorded for this output."""
    record = _read_json_object(gui_launch_owner_path(output_dir))
    if record is None:
        return None
    return _optional_str(record.get("generation"))


def run_identity(output_dir: Path) -> RunIdentity | None:
    """Return this output's run identity, or ``None`` when it has no state.

    In P1 the tokens are read from the fields today's writers already
    produce: ``processing_generation`` (still a ``uuid4().hex`` until P2),
    ``pipeline_sha256``, the three finalization inputs, and ``work_ids``.
    ``restart_epoch`` defaults to ``0`` because P2 introduces its writer.
    That is what makes this phase independently landable -- the reader works
    on today's trees, before any writer moves.

    ``scheduler_epoch`` and ``owner_generation`` come from the two liveness
    records and are deliberately **outside** :meth:`RunIdentity.digest`: they
    are facts about processes, not about configuration, and folding them in
    would discard the verification cache every time a job is submitted
    against unchanged work.

    Args:
        output_dir: Run output root. May be any directory, including one this
            package has never written to.

    Returns:
        A :class:`RunIdentity`, or ``None`` when there is no readable
        processing state. Never raises.
    """
    config = _read_state_config(output_dir)
    if config is None:
        return None
    return _identity_from(output_dir, config)


def _identity_from(
    output_dir: Path, config: Mapping[str, object]
) -> RunIdentity:
    """Compose the identity from an already-read ``config`` block."""
    restart_epoch = config.get("restart_epoch", 0)
    return RunIdentity(
        processing_generation=str(config.get("processing_generation") or ""),
        # A non-integer is a corrupt field, and INV-VERDICT's degrade half
        # says a corrupt field must not raise out of a reader. `bool` is
        # excluded explicitly because it is an `int` subclass, and `True` is
        # not a restart epoch.
        restart_epoch=(
            restart_epoch
            if isinstance(restart_epoch, int)
            and not isinstance(restart_epoch, bool)
            else 0
        ),
        scheduler_epoch=_scheduler_epoch(output_dir),
        owner_generation=_owner_generation(output_dir),
        inventory_digest=canonical_digest(config.get("work_ids", {})),
        scientific_config_digest=str(config.get("pipeline_sha256") or ""),
        finalization_input_digest=canonical_digest(
            _finalization_inputs(config)
        ),
    )


def assert_identity_current(output_dir: Path, identity: RunIdentity) -> None:
    """Raise unless ``identity`` still describes ``output_dir``'s state.

    D6: a configuration change hard-errors, and it names the **specific**
    token that moved. A generic "identity changed" would make the
    content-derived generation a worse diagnostic than the ``uuid4`` it
    replaces, which would be a strange thing to ship in a change whose
    argument is that content-derived identity is better.

    Only the five tokens :meth:`RunIdentity.digest` folds in are compared --
    see :data:`IDENTITY_DIGEST_FIELDS`.

    Args:
        output_dir: Run output root.
        identity: The identity the caller believes is current.

    Raises:
        RuntimeError: If the output has no readable processing state, or if
            any fenced token differs. The message names the first differing
            token and both values.
    """
    current = run_identity(output_dir)
    if current is None:
        raise RuntimeError(
            f"Run identity is unavailable: no readable processing state in "
            f"{output_dir}"
        )
    for field in IDENTITY_DIGEST_FIELDS:
        expected = getattr(identity, field)
        found = getattr(current, field)
        if expected != found:
            raise RuntimeError(
                f"{field} changed: expected {expected!r}, found {found!r}"
            )


# ---------------------------------------------------------------------------
# Per-image verification
# ---------------------------------------------------------------------------

#: ``metadata_table.snapshot_sha256`` in a run entry of a store's root
#: ``zarr.json`` (``attributes.phenotypic.tables.runs.<run>``; it sat at the
#: root of ``attributes.phenotypic`` until #281 P3, spec D3) -- which metadata
#: snapshot that run's embedded tables were built against (D-A). A run built
#: without ``--metadata`` has no block, and the divergence advisory below
#: simply never fires for it, which is the correct behaviour for a run that
#: has not recorded the fact.
#:
#: The key is ``metadata_table`` and not ``metadata``, because
#: ``phenotypic.metadata`` is already taken by the ``{protected, public,
#: imported}`` image-metadata sections (``ngff_.py``'s
#: ``PhenotypicAttr.METADATA``). It is read from the **root**, not from the
#: Parquet footer where the digest lives today: a Parquet open per store, on
#: the deep path, from ``sdk_``, is not "one attribute read from a value the
#: store already carries".
#:
#: **Bound, not respelled.** P4 Task 2 made the writer emit these keys, so the
#: strings now have a producer and a consumer. They are declared once, on
#: ``PhenotypicAttr`` beside every other ``attributes.phenotypic`` key, and
#: the two names below are local bindings to those members -- one value, two
#: references, rather than two literals that can drift apart silently.
_METADATA_TABLE_ATTR = _PhenotypicAttr.METADATA_TABLE
_SNAPSHOT_SHA256_ATTR = _PhenotypicAttr.SNAPSHOT_SHA256

#: The measurement-table descriptor's column list, inside a run entry's
#: ``measurements`` descriptor (``attributes.phenotypic.tables.runs.<run>``).
#:
#: Spelled here rather than bound to a member, because this key has **no**
#: shared constant: its writer
#: (``_measurement_tables.build_measurement_table_descriptor``) and its three
#: readers there, plus ``_cli_parquet_agg``'s projection, all spell the
#: literal. Adding the member belongs with those five sites, not with a sixth
#: literal declared beside a comment claiming it is the home.
_MEASUREMENT_COLUMNS_KEY = "measurement_columns"

#: The artifact name a per-image record gives its embedded measurement table.
#: ``authorized_measurement_sources`` selects a store as a master source by
#: exactly this key, so a record carrying it is a record that promises the
#: finalizer a table.
_MEASUREMENTS_ARTIFACT = "measurements"

#: Two projections this reader adds to the ``measured`` stage, for the
#: advisory that names a store the master will exclude. They are a pair on
#: purpose: **either alone is not a defect.** A record with no measurements
#: artifact is a process run or a measure-less image and is never a master
#: source; a store with no projectable descriptor that nothing selects is a
#: store nothing asks to aggregate. The inconsistency FU-1 is about is the
#: conjunction -- a record promising a table the store does not declare.
_DECLARES_MEASUREMENTS = "declares_measurements"
_PROJECTABLE_MEASUREMENTS = "projectable_measurements"

#: U-10's marking. ``--mode migrate`` (P7) publishes per-image records
#: carrying this, and such a record is accepted on **artifact validity alone**
#: -- no ``work_id`` comparison, because a pre-markers tree never had one to
#: compare against. :func:`resolve_run_state` says so in an advisory.
#: ``PROVENANCE_MIGRATED`` and ``STAGE_MEASURED`` were spelled again here as
#: private constants until P3. They are now imported from
#: :mod:`._image_record`, the record vocabulary's single home -- both modules
#: are ``sdk_``, so the import crosses no layer, and the call sites below use
#: the public names directly rather than through a private alias. An alias
#: would be a second *name* for one value, which is the same defect as a
#: second value in a thinner disguise.
#:
#: The stage constant's old comment said it stood "until P3 replaces the
#: reader". P3 is where that reader arrives, so a private copy surviving it
#: would be a second home the code had already labelled temporary.
#:
#: The single-key ``stages`` projection is unchanged, and is a consequence of
#: what today's **marker** records rather than of the design: spec §6.1's
#: record carries ``stage1``/``stage2``/``stage3``/``measured``, and swapping
#: the reader touches no caller.

#: Statuses in the GUI owner record that assert work is in flight. Named
#: rather than derived from the registry's ``_RUN_STATUSES`` minus its
#: terminal set, because ``"unknown"`` is in neither: it is the absence of a
#: claim, and an absent claim must not read as a live worker.
_OWNER_STATUSES_IN_FLIGHT = frozenset({"running", "submitting"})

#: The identity a tree with no readable processing state gets. Every token is
#: empty, so it can never equal a real one and can never match a proof.
#: ``RunState.identity`` is not optional -- a caller that must branch on "is
#: this even a run?" reads the advisory, or calls :func:`run_identity`.
_UNIDENTIFIED = RunIdentity(
    processing_generation="",
    restart_epoch=0,
    scheduler_epoch=None,
    owner_generation=None,
    inventory_digest="",
    scientific_config_digest="",
    finalization_input_digest="",
)


def _stat_tuple(path: Path) -> tuple[int, int] | None:
    """Return ``(size, mtime_ns)`` for a regular file, else ``None``.

    ``ctime_ns`` is absent by design (audit S3) -- it moves on ``chmod``,
    ownership change, hardlink and ``rsync -a``, all routine on GPFS.
    """
    try:
        info = path.stat()
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return (info.st_size, info.st_mtime_ns)


def _digest_file(path: Path) -> str | None:
    """Return one file's SHA-256 hex digest, or ``None`` if unreadable.

    Streamed in 1 MiB chunks: a marker-bound artifact may be a multi-gigabyte
    Parquet, and the deep path walks every one of them.
    """
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def fenced_artifact_path(
    output_root: Path, descriptor: Mapping[str, object]
) -> str | None:
    """Verify one marker-bound artifact and return the path that fences it.

    The return value is deliberately the path to **stat next time**, not a
    bool: for a ``store`` descriptor that is the root ``zarr.json`` and not
    the store directory. A directory's ``mtime_ns`` tracks only its own
    entries, so rewriting ``tables/<run>/measurements/table.parquet`` inside a
    promoted store would leave a directory-fenced entry looking current --
    spec §0's "a valid root does not imply unchanged contents", reached
    through the cache. ``entry_is_still_current`` refuses directories outright
    (its CONTRACT FOR CALLERS), so getting this wrong costs a permanent cache
    miss rather than a wrong answer; returning the root here is what makes the
    cache work at all.

    Args:
        output_root: The strictly-resolved run output root.
        descriptor: One entry from a marker's ``artifacts`` map.

    Returns:
        The run-root-relative POSIX path to fence on, or ``None`` when the
        descriptor is malformed, escapes the root, or no longer matches disk.
    """
    from .ngff_ import STORE_ROOT_JSON

    if not isinstance(descriptor, dict):
        return None
    relative = descriptor.get("path")
    if not isinstance(relative, str):
        return None
    try:
        resolved = (output_root / relative).resolve()
        resolved.relative_to(output_root)
    except (OSError, ValueError):
        return None
    kind = descriptor.get("kind", ARTIFACT_KIND_FILE)
    if kind == ARTIFACT_KIND_STORE:
        root_json = resolved / STORE_ROOT_JSON
        digest = _digest_file(root_json)
        # `file_fingerprint`'s versioned "sha256:<hex>" spelling, which is
        # what `_artifact_descriptor` writes for a store and only for a store.
        if digest is None or f"sha256:{digest}" != descriptor.get("sha256"):
            return None
        if _stat_tuple(root_json) is None:
            return None
        return f"{relative}/{STORE_ROOT_JSON}"
    if kind == ARTIFACT_KIND_FILE:
        tuples = _stat_tuple(resolved)
        if tuples is None or tuples[0] != descriptor.get("size"):
            return None
        if _digest_file(resolved) != descriptor.get("sha256"):
            return None
        return relative
    # Fail closed: an unrecognized kind is a marker this build cannot
    # certify, never a file descriptor by default.
    return None


def marker_rejection(
    marker: Mapping[str, object],
    *,
    work_id: str,
    dataset: str,
    image_stem: str,
) -> str | None:
    """Return why a legacy ``image_complete/`` marker cannot certify an image.

    > **THE LEGACY HALF OF THE PREDICATE PAIR.** Its counterpart is
    > :func:`~phenotypic.sdk_._image_record.record_rejection`, which judges
    > the record P3 replaced the marker with; this one judges the
    > ``image_complete/`` marker a pre-P3 tree still carries.
    >
    > **Its caller is ``_cli_completion._sources_without_state``**, the arm of
    > ``authorized_measurement_sources`` that serves trees with no
    > ``success_markers_required`` in their state -- legacy trees and
    > stateless worker invocations. That arm scans both shapes and gates each
    > on its own predicate.
    >
    > An earlier draft of this note said, emphatically, that there were
    > **no** callers in ``src/`` and that a reader who grepped and deleted it
    > would be right on the evidence. That was true for exactly one window:
    > P3's clean break moved both forward readers onto the record, and the
    > repoint of this arm was missed in the same sweep -- so during that
    > window arm 1 opened a *legacy marker* and asked a *record* predicate
    > whether it was valid, which silently returned ``{}`` for every legacy
    > tree. The note documented the gap as if it were the design.
    >
    > Two other would-be callers remain, and are still deferred:
    > ``_cli_completion.refresh_success_markers_after_metadata_migration``
    > open-codes these exact clauses inline (gate finding **REUSE-F10**,
    > deferred because rewiring it changes what that function *does* on a
    > migrated marker), and P7's migrator.

    A sentence, not a bool, because the sentence lands in
    ``ImageState.reason`` and is what makes "which images are missing, and
    why?" answerable without re-running anything.

    **The single implementation of legacy marker validity**, and the
    ``provenance: "migrated"`` branch below is why it had to become one.
    ``_cli_completion.valid_image_success`` compared ``work_id``
    unconditionally, so on U-10's migrated marker the two readers returned
    opposite verdicts -- ``resolve_run_state`` reporting ``complete`` while
    every CLI resume path reprocessed the same images, undoing a migration
    while the GUI insisted it was done. That is not a hole in either reader:
    the migrated branch is a *ruling*, because a pre-markers tree never had a
    ``work_id`` to match against, and the unconditional comparison rejects
    every migrated image by construction.

    ``valid_image_success`` now reads this and keeps its ``bool`` signature,
    so its ~20 callers are untouched and there is one answer rather than two.
    """
    if marker.get("version") != SUCCESS_MARKER_VERSION:
        return (
            f"marker schema version {marker.get('version')!r} is not "
            f"{SUCCESS_MARKER_VERSION}"
        )
    if marker.get("dataset") != dataset:
        return "marker was written for a different dataset"
    if marker.get("image_stem") != image_stem:
        return "marker was written for a different image"
    if marker.get("provenance") != PROVENANCE_MIGRATED:
        if marker.get("work_id") != work_id:
            return "marker was written for a different work_id"
    artifacts = marker.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        return "marker declares no artifacts"
    return None


def staged_image_is_complete(
    output_dir: Path,
    dataset: str,
    image_stem: str,
    *,
    markers_required: bool,
    resume: bool,
) -> bool:
    """Return whether a staged image needs no further stage.

    The completeness signal that exists **only** when Stage-3 markers are
    switched off. With ``staged_stage3_markers=False`` there is no Stage-3
    marker by construction, so the measurement table is the entire evidence
    base -- which is why the two sides of the SLURM loop reading *different
    files* for it (gate finding F12) stranded finished images rather than
    merely wasting a stat.

    **THE table is the embedded one**, inside the store, in the run folder
    the image's own save wrote: ``tables/<n>-<sha12>/measurements/
    table.parquet`` for the pipeline its journal records
    (:func:`~phenotypic.sdk_._table_runs.journal_measurement_table`, the
    probe the staged resume classifiers use). Not the store's latest run: a
    ``--mode measure`` with another pipeline adds a newer folder that this
    staged run did not write, so its presence says nothing about whether
    Stage 3 finished. The legacy
    ``results/<ds>/measurements/<stem>.parquet`` that the recovery controller
    stats is migration input: ``_cli/CLAUDE.md`` says forward, staged Stage 3
    and measure runs never write it, so that disjunct is dead on every run it
    guards -- a guard that cannot fire on its own subject, not a variant to
    be reconciled.

    Both flags are **required keywords with no default**, because neither has
    a value that is safe to assume. ``markers_required=True`` means "the
    marker is the signal, not this file", so this returns ``False`` and the
    image is routed back through a stage -- the conservative answer.
    ``resume`` is a parameter rather than a normalized-away conjunct because
    the staged classifier is called on paths where resuming is not a
    meaningful notion.

    F12's *second* half -- the same config key read with two different
    defaults at three sites -- is **not** settled here, and no caller has
    been migrated onto this function yet. Reading
    ``stage3_markers_required`` with a default at all is the defect; which
    default is the wrong argument to have. See the P2 gate notes.

    Args:
        output_dir: Run output root.
        dataset: Dataset name.
        image_stem: Source image stem.
        markers_required: Whether Stage-3 markers are in force for this run.
        resume: Whether this invocation may adopt prior work.

    Returns:
        ``True`` only when markers are off, this is a resume, and the store
        carries its journal's run folder's embedded measurement table. An
        unreadable or corrupt root answers ``False``, never raises.
    """
    from ._table_runs import journal_measurement_table

    if markers_required or not resume:
        return False
    store = zarr_store_path(output_dir, dataset, image_stem)
    return journal_measurement_table(store) is not None


def _store_phenotypic_block(
    output_dir: Path, dataset: str, image_stem: str
) -> Mapping[str, object] | None:
    """Return one store's ``attributes.phenotypic`` block, or ``None``.

    **One read of the root ``zarr.json`` per image, for every fact the deep
    pass projects out of a store.** Both projections below live in the same
    document, and giving the second one its own reader would double a
    per-image ``open`` on a tree of ~6,500 stores to learn nothing new --
    which on GPFS is latency, not bytes. It is the same small document the
    record already digests, so it is warm in the page cache by the time this
    is called.
    """
    from .ngff_ import STORE_ROOT_JSON, PhenotypicAttr

    payload = _read_json_object(
        zarr_store_path(output_dir, dataset, image_stem) / STORE_ROOT_JSON
    )
    attributes = None if payload is None else payload.get("attributes")
    if not isinstance(attributes, dict):
        return None
    block = attributes.get(PhenotypicAttr.ROOT)
    return block if isinstance(block, dict) else None


def _certified_tables_entry(
    block: Mapping[str, object] | None,
    *,
    store_relative: str,
    measurements_artifact: str | None,
) -> Mapping[str, object] | None:
    """Return the tables entry of the run an image's record certifies (#281 D6a).

    Since #281 P3 a store holds one run folder per measuring pipeline, and
    each run's entry under ``tables.runs`` carries that run's
    ``measurements`` descriptor and ``metadata_table`` block (spec D3). The
    deep pass projects both out of **the run the record certifies**: the one
    whose ``measurements`` path is the record's ``measurements`` artifact.
    That is the folder finalization aggregates for the image, so the
    exclusion advisory and the snapshot advisory describe the table the
    master actually reads -- never the store's latest run, which after a
    ``--mode measure`` with another pipeline is not the certified one.

    A record that declares no ``measurements`` artifact (a process run, a
    measure-less image) certifies no run, and the reader falls back to spec
    D6a's record-less default, the highest-numbered run that holds
    ``measurements``, for the metadata snapshot. The projectable flag is
    consulted only together with a declared artifact, so the fallback never
    reaches the exclusion advisory.

    A store still in the v1 flat layout (tables schema 1, before
    ``--mode migrate``) has one table and no runs; its "entry" is its flat
    ``tables.measurements`` descriptor and the root-level ``metadata_table``
    block, where v1 keeps them
    (:func:`~phenotypic.sdk_._table_runs.declared_measurement_tables`).

    A projection over the block :func:`_store_phenotypic_block` already read:
    it opens nothing, and it never raises -- a corrupt or newer-version
    tables descriptor certifies nothing.

    Args:
        block: The store's ``attributes.phenotypic`` block, or ``None``.
        store_relative: The store directory, relative to the run root, as a
            POSIX path.
        measurements_artifact: The run-root-relative POSIX path the record's
            ``measurements`` artifact fences on, or ``None`` when the record
            declares none.

    Returns:
        The run's entry, or ``None`` when no run matches.
    """
    from pathlib import PurePosixPath

    from ._table_runs import (
        declared_measurement_tables,
        record_less_measurement_table,
    )

    if block is None:
        return None
    try:
        if measurements_artifact is None:
            default = record_less_measurement_table(Path(store_relative), block)
            return None if default is None else default.entry
        declared = declared_measurement_tables(Path(store_relative), block)
    except ValueError:
        return None
    certified = PurePosixPath(measurements_artifact)
    for table in declared:
        if PurePosixPath(store_relative) / table.relative_path == certified:
            return table.entry
    return None


def _store_metadata_snapshot(
    entry: Mapping[str, object] | None,
) -> str | None:
    """Return which metadata snapshot a run's tables were built against, if it says.

    ``None`` means the run does not record the fact: a metadata-free run, or
    no certified run at all. A projection over the run entry
    :func:`_certified_tables_entry` picked out of the block
    :func:`_store_phenotypic_block` already read, rather than a reader of its
    own -- it opens nothing.
    """
    table = None if entry is None else entry.get(_METADATA_TABLE_ATTR)
    if not isinstance(table, Mapping):
        return None
    return _optional_str(table.get(_SNAPSHOT_SHA256_ATTR))


def _store_declares_projectable_table(
    entry: Mapping[str, object] | None,
) -> bool:
    """Return whether the certified run declares a table the master can project.

    The **store's** half of FU-1's inconsistency. ``finalize_run`` projects
    every authorized embedded table onto the recorded ``measurement_columns``
    of the run that declares it, and excludes the store when there is no such
    list to project onto -- no run declaring the certified table (the
    ``measurements`` descriptor is absent), or a descriptor whose
    ``measurement_columns`` is not a list of strings. Those are exactly the
    two refusals this predicate re-derives, over the run entry
    :func:`_certified_tables_entry` took from the one document the deep pass
    already reads.

    **Deliberately only two of the projection's four exclusions.** The other
    two are properties of the Parquet payload -- a metadata-joined table that
    repeats rows with no target column, and one whose same-label rows
    disagree -- and answering them means opening a per-image Parquet from a
    reader the GUI polls. Those stay visible through the count clause of the
    advisory (which needs no per-image work at all) and through the
    finalization log. A reader that opened every table to name them would
    make ``resolve_run_state`` cost what finalization costs.

    It is also **not** a call into
    :func:`~phenotypic.sdk_._measurement_tables.read_embedded_measurement_descriptor`,
    for two reasons: that reader re-opens the root, and it raises
    ``ValueError`` on a store written by a newer build. A store this build
    cannot decode is not an excluded store -- the projection raises on it and
    fails the whole finalization -- so calling it here would both cost a read
    and answer a different question, inside a function whose contract is that
    it never raises.
    """
    from .ngff_ import MEASUREMENT_TABLE_GROUP

    descriptor = None if entry is None else entry.get(MEASUREMENT_TABLE_GROUP)
    if not isinstance(descriptor, Mapping):
        return False
    columns = descriptor.get(_MEASUREMENT_COLUMNS_KEY)
    return isinstance(columns, list) and all(
        isinstance(column, str) for column in columns
    )


def _verify_image(
    output_dir: Path,
    output_root: Path,
    *,
    dataset: str,
    image_name: str,
    work_id: str,
    failures: Mapping[str, str],
) -> CachedVerification:
    """Deep-verify one accepted image and record what fences the result.

    Args:
        output_dir: Run output root, as the caller spelled it.
        output_root: The same root, strictly resolved, for containment
            checks.
        dataset: Dataset name from the accepted inventory.
        image_name: Image filename from the accepted inventory.
        work_id: The work id the inventory accepted for that image.
        failures: ``work_id -> exception type`` from the terminal-failure
            journal.

    Returns:
        A :class:`CachedVerification`. Its ``stat_tuples`` are empty for
        anything not verified, which makes such an entry permanently
        non-current and so re-verified on every shallow pass -- exactly what
        an image that might yet succeed needs.
    """
    image_stem = source_image_stem(Path(image_name))
    record_path = image_record_path(output_dir, dataset, image_stem)
    marker = read_image_record(output_dir, dataset, image_stem)
    fence: dict[str, tuple[int, int]] = {}
    reason: str | None = "no readable image record"
    measurements_fenced: str | None = None
    if marker is not None:
        reason = record_rejection(
            marker, work_id=work_id, dataset=dataset, image_stem=image_stem
        )
        marker_tuple = _stat_tuple(record_path)
        if reason is None and marker_tuple is None:
            reason = "image record is not a readable regular file"
        elif reason is None and marker_tuple is not None:
            key = record_path.relative_to(output_dir).as_posix()
            fence[key] = marker_tuple
        artifacts = marker.get("artifacts")
        if reason is None and isinstance(artifacts, dict):
            for name, descriptor in artifacts.items():
                fenced = fenced_artifact_path(output_root, descriptor)
                if fenced is None:
                    reason = (
                        f"declared artifact {name!r} no longer matches disk"
                    )
                    break
                fenced_tuple = _stat_tuple(output_root / fenced)
                if fenced_tuple is None:
                    reason = f"declared artifact {name!r} cannot be stat'd"
                    break
                fence[fenced] = fenced_tuple
                if name == _MEASUREMENTS_ARTIFACT:
                    measurements_fenced = fenced

    if reason is None and marker is not None:
        # THE RECORD'S OWN STAGES, not a single-key projection. The comment
        # that used to stand here said the one `measured` key was "a
        # consequence of what today's marker records, not the design, and P3
        # swaps the reader without touching any caller" -- this is that swap,
        # so a run's `stage1`/`stage2`/`stage3` entries now reach
        # `ImageState.stages` verbatim.
        #
        # The `measured` entry is then ENRICHED rather than replaced: `mode`,
        # the metadata snapshot and the provenance are projections this
        # reader adds, and `_stage_value` reads them from exactly there. A
        # record with no `measured` entry cannot reach this branch, because
        # `record_rejection` refuses a record with no artifacts (CAN-23).
        # Typed as the nested shape `ImageState.stages` declares, not as
        # `dict[str, object]`. The looser annotation type-checked at the
        # comprehension and failed at the constructor 19 lines later, which
        # is the tell that it described the container rather than the payload:
        # a stage entry is itself a mapping, and every reader below indexes
        # into one. The inner comprehension also coerces the payload keys to
        # `str`, which `dict(entry)` did not -- JSON keys always are, but the
        # type had no way to say so.
        raw_stages = marker.get("stages")
        stages: dict[str, dict[str, object]] = (
            {
                str(name): {
                    str(key): value for key, value in entry.items()
                }
                for name, entry in raw_stages.items()
                if isinstance(entry, Mapping)
            }
            if isinstance(raw_stages, Mapping)
            else {}
        )
        stage: dict[str, object] = dict(stages.get(STAGE_MEASURED) or {})
        stage.setdefault("at", marker.get("completed_at"))
        stage["mode"] = marker.get("mode")
        # Derived, never tracked (D-A): the store already carries which
        # metadata snapshot it was built against, so the divergence advisory
        # is a projection over `images` rather than a second file to keep in
        # sync -- and it costs the shallow path nothing, because the value
        # rides in the cached ImageState.
        #
        # FU-1's two facts ride the same way, and out of the same single read
        # of the root. Recording them HERE rather than computing them in
        # `_advisories` is what makes the exclusion advisory depth-invariant:
        # a warm shallow pass never opens a store, so an advisory that asked
        # a store anything at advisory time would exist on the deep path and
        # silently vanish on the one the GUI actually polls.
        #
        # Since #281 P3 both live per run folder, so they are read from the
        # run this record certifies (`_certified_tables_entry`), out of the
        # same single read of the root.
        declares = isinstance(artifacts, Mapping) and isinstance(
            artifacts.get(_MEASUREMENTS_ARTIFACT), Mapping
        )
        entry = _certified_tables_entry(
            _store_phenotypic_block(output_dir, dataset, image_stem),
            store_relative=zarr_store_path(output_dir, dataset, image_stem)
            .relative_to(output_dir)
            .as_posix(),
            measurements_artifact=measurements_fenced if declares else None,
        )
        snapshot = _store_metadata_snapshot(entry)
        if snapshot is not None:
            stage[_SNAPSHOT_SHA256_ATTR] = snapshot
        stage[_DECLARES_MEASUREMENTS] = declares
        stage[_PROJECTABLE_MEASUREMENTS] = _store_declares_projectable_table(
            entry
        )
        # Unconditional, and the guard it replaces was dead. This block is
        # only reachable with a non-`None` marker -- it dereferences one two
        # statements above -- and `record_provenance` returns FORWARD or
        # MIGRATED, never `None`, because an absent or unrecognised value is
        # the fence-keeping default rather than a missing answer. So
        # `if provenance is not None` could not fail, while reading as though
        # it could: a dead guard costs the next reader the work of proving it
        # dead, and invites a "defensive" second one beside it.
        stage["provenance"] = record_provenance(marker)
        stages[STAGE_MEASURED] = stage
        return CachedVerification(
            state=ImageState(
                work_id=work_id,
                dataset=dataset,
                image_stem=image_stem,
                stages=stages,
                verdict="verified",
            ),
            stat_tuples=fence,
        )

    failure = failures.get(work_id)
    verdict: Verdict = "failed" if failure is not None else "unverified"
    return CachedVerification(
        state=ImageState(
            work_id=work_id,
            dataset=dataset,
            image_stem=image_stem,
            stages={},
            verdict=verdict,
            reason=(
                f"terminal failure ({failure}); {reason}"
                if failure is not None
                else reason
            ),
        ),
        stat_tuples={},
    )


# ---------------------------------------------------------------------------
# The written authorities (spec §4.1)
# ---------------------------------------------------------------------------


def _accepted_inventory(
    work_ids: object,
) -> tuple[tuple[str, str, str], ...]:
    """Flatten ``config.work_ids`` into ``(dataset, image, work_id)`` rows.

    The **accepted inventory** authority. A directory listing is a different
    question -- "what is on disk" rather than "what did this run accept" --
    so nothing here walks the tree. Malformed rows are skipped rather than
    raised on, so a partially corrupt inventory degrades toward
    ``incomplete``.
    """
    if not isinstance(work_ids, dict):
        return ()
    rows: list[tuple[str, str, str]] = []
    for dataset, images in work_ids.items():
        if not isinstance(dataset, str) or not isinstance(images, dict):
            continue
        for image_name, work_id in images.items():
            if isinstance(image_name, str) and isinstance(work_id, str):
                rows.append((dataset, image_name, work_id))
    return tuple(rows)


def _terminal_failures(output_dir: Path) -> dict[str, str]:
    """Return ``work_id -> exception type`` from the terminal journal.

    The **terminal failures** authority: a failure leaves no artifact, so it
    cannot be derived from the tree.

    Read as plain lines rather than under ``_cli_file_locking``'s reader
    (INV-LAYER). The journal is append-only with whole-line atomic appends,
    so a concurrent write can at worst leave a torn final line, which parses
    as malformed and is skipped -- and an unreadable journal degrades to "no
    failures", which moves the verdict from ``failed`` toward ``incomplete``
    and never the other way.
    """
    try:
        content = terminal_failures_jsonl_path(output_dir).read_text(
            encoding="utf-8"
        )
    except (OSError, ValueError):
        return {}
    failures: dict[str, str] = {}
    for line in content.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        work_id = _optional_str(row.get("work_id"))
        if work_id is None:
            continue
        failures[work_id] = str(row.get("exception_type") or "unknown")
    return failures


def _live_authority(
    output_dir: Path,
    identity: RunIdentity,
    quiescent_scheduler_generation: str | None,
) -> str | None:
    """Return a liveness authority that reports work in flight, or ``None``.

    **Rule 2's FIRST half, which P1 could not build** (spec Q2 /
    ``README.md:113-114``): an authority counts only when it reports work in
    flight *for the current identity*. P1 shipped the second half only -- the
    pid probe below -- and that was correct then and stops being correct now.
    Before ``restart_epoch`` existed, ``identity.scheduler_epoch`` and this
    function's ``active`` flag were read from the *same file*, so the
    comparison would have been a value against itself.

    Once a restart can bump the epoch the halves come apart, and the failure
    the first half excludes is specific: a ``--restart`` mints a new epoch, a
    worker from the previous epoch is still draining, and its lifecycle record
    still says ``active``. Without the fence rule 2 fires and the run reads
    ``active`` on the strength of a worker the restart already abandoned --
    a stale authority outranking a valid verdict.

    A record with no ``restart_epoch`` reads as ``0``: an authority written
    before this field existed still counts on a never-restarted run, and is
    fenced on a restarted one. Both are the answers those trees should get.

    **Only the lifecycle record is epoch-fenced, and that is a decision.** The
    GUI owner record carries no epoch -- its writer is the GUI, which has no
    restart to be on the far side of -- and it does not need one: it is a
    *local process* claim, already believed only while the pid it names is
    alive. A GUI still running across a restart is genuinely still running,
    which is not the stale-authority case this fence is for. Adding an epoch
    there would fence a live process on the strength of a counter it never
    read.

    Rule 2 of the verdict ladder has **two** halves, and the second is not
    decoration (CAN-24): nothing in this codebase repairs
    ``gui_launch_owner.json``, so a SIGKILLed GUI pins ``status: "running"``
    forever (audit S7, verified). An authority that is merely *asserting*
    work must therefore also be shown to be alive, or rule 2 pins the verdict
    at ``active`` permanently and the ladder is unsound.

    The SLURM lifecycle fence is the scheduler's claim, and the scheduler is
    the external system that owns it -- this module does not shell out to
    ``squeue`` (DEFERRED D-1 keeps the observer's decision tree out of this
    change), so an ``active`` fence is taken at face value. The GUI owner
    record is a *local process* claim, so it is only believed while the
    process it names is alive. A record with no ``pid`` -- a SLURM launch, or
    one rehydrated from disk -- cannot be probed and is therefore not
    believed here; the lifecycle fence is that run's liveness authority.

    Returns:
        The filename of the authority reporting live work, or ``None``.
    """
    lifecycle = _read_json_object(slurm_lifecycle_path(output_dir))
    if (
        lifecycle is not None
        and lifecycle.get("active") is True
        and _record_restart_epoch(lifecycle) >= identity.restart_epoch
        and (
            quiescent_scheduler_generation is None
            or lifecycle.get("generation", lifecycle.get("epoch"))
            != quiescent_scheduler_generation
        )
    ):
        return slurm_lifecycle_path(output_dir).name
    owner = _read_json_object(gui_launch_owner_path(output_dir))
    if owner is not None and owner.get("status") in _OWNER_STATUSES_IN_FLIGHT:
        pid = owner.get("pid")
        if (
            isinstance(pid, int)
            and not isinstance(pid, bool)
            and _process_is_alive(pid)
        ):
            return gui_launch_owner_path(output_dir).name
    return None


def _record_restart_epoch(record: Mapping[str, object]) -> int:
    """Return the restart epoch a liveness record was published under.

    ``0`` for an absent, corrupt or non-integer field -- the same degrade the
    identity reader applies to ``config.restart_epoch``, and for the same
    reason: a corrupt field must not raise out of a reader. ``bool`` is
    excluded explicitly because it is an ``int`` subclass and ``True`` is not
    an epoch.

    Note the direction this degrade points. Reading ``0`` makes a record look
    *older* than it may be, so a doubtful authority is fenced rather than
    believed -- which moves the verdict away from ``active`` and toward
    ``incomplete``, INV-VERDICT's direction.
    """
    epoch = record.get("restart_epoch")
    if not isinstance(epoch, int) or isinstance(epoch, bool):
        return 0
    return epoch


def _process_is_alive(pid: int) -> bool:
    """Return whether ``pid`` names a live process on this host.

    ``psutil`` is already a hard dependency of the CLI half; an environment
    without it degrades to "not alive", which moves the verdict away from
    ``active`` and toward ``incomplete`` -- INV-VERDICT's direction.
    """
    if pid <= 0:
        return False
    try:
        import psutil
    except ImportError:  # pragma: no cover - psutil is a hard dependency
        return False
    try:
        return bool(psutil.pid_exists(pid))
    except OSError:  # pragma: no cover - defensive
        return False


# ---------------------------------------------------------------------------
# The content proofs
# ---------------------------------------------------------------------------


def run_proof(output_dir: Path) -> dict[str, object] | None:
    """Return the run proof when it is structurally valid, else ``None``.

    **Structural validity only** -- ``version``, ``status``,
    ``finalizer_succeeded``. Whether the proof still *covers* the run's
    current inputs is a separate question with a separate function
    (:func:`run_proof_is_current`), and the split is deliberate: forcing a
    caller that only asks "is this file a run proof at all?" to load
    processing state is what pushed four readers into open-coding this
    predicate, and every one of those four dropped the ``version`` check on
    the way.

    Dropping it is not merely lax. ``RUN_PROOF_VERSION`` is 2 and version-1
    proofs exist on trees written by an earlier release, so a reader that
    skips the comparison certifies a proof this build cannot interpret --
    against ``_cli/CLAUDE.md``'s stated policy that "a version mismatch
    invalidates rather than migrates".
    """
    marker = _read_json_object(run_completion_marker_path(output_dir))
    if marker is None:
        return None
    if marker.get("version") != RUN_PROOF_VERSION:
        return None
    if marker.get("status") != "complete":
        return None
    if marker.get("finalizer_succeeded") is not True:
        return None
    return marker


def run_proof_is_current(output_dir: Path) -> bool:
    """Return whether the run proof's bindings still match the run's inputs.

    The other half of :func:`run_proof`, and the comparisons
    ``_cli_completion.valid_run_completion`` makes once it has the marker:
    ``inventory_digest``, ``scientific_config_digest``,
    ``finalization_input_digest`` and -- since U-4 replaced the opaque
    ``publication_id`` -- ``source_set_digest``.

    **Not** the per-image walk. ``valid_run_completion`` also requires
    ``current_run_is_complete``, and that is a separate conjunct kept at the
    caller on purpose: it is O(N) in images, this is O(1), and a GUI surface
    polling every five seconds wants to ask the cheap question.

    Two details of the non-process arm are deliberate rather than incidental:

    * ``finalization_input_digest`` is compared against **the aggregate
      proof's** value, not against :func:`accepted_finalization_digests`.
      This binds the two proofs to each other, which is a strictly stronger
      claim than each agreeing with config, and it is why F4's
      versioned/unversioned tolerance question does not arise on this path.
    * the aggregate is read through :func:`_valid_aggregate_proof` rather
      than the CLI's ``valid_aggregate_snapshot``. They are **not**
      equivalent: this one skips :data:`_GUI_WRITTEN_PROOF_DESCRIPTORS`
      (O-3), so a curated tree passes here and fails the CLI's check, which
      hashes every descriptor. It also dispatches on ``kind``, so it stays
      correct if an aggregate output ever becomes a store (gate finding F9).

    ``success_markers_required`` is not consulted. Whether the bindings are
    *required* is the caller's policy -- ``valid_run_completion`` waives them
    for legacy state -- and folding that waiver in here would make a
    verdict-improving default out of a function whose whole job is to ask one
    question honestly.

    Args:
        output_dir: Run output root.

    Returns:
        ``True`` only when a structurally valid proof's four bindings all
        match. Every unreadable or absent input returns ``False``, which is
        INV-VERDICT's degrade half: missing evidence makes a run look less
        finished, never more.
    """
    proof = run_proof(output_dir)
    if proof is None:
        return False
    config = _read_state_config(output_dir)
    if config is None:
        return False
    if proof.get("inventory_digest") != canonical_digest(
        config.get("work_ids", {})
    ):
        return False
    if proof.get("scientific_config_digest") != config.get("pipeline_sha256"):
        return False
    process_layer = config.get("process_only_layer")
    if process_layer:
        # The `publication_id is None` conjunct that opened this arm is
        # DELETED, not repointed (U-4). With the field cut it would read
        # `None is None` -- true unconditionally -- and the arm would silently
        # lose half its test while still looking like a two-part check.
        return proof.get("finalization_input_digest") == canonical_digest(
            {"process_only_layer": process_layer}
        )
    aggregate = _valid_aggregate_proof(output_dir)
    if aggregate is None:
        return False
    # `source_set_digest` replaces `publication_id` here for the same reason:
    # after the cut, `proof.get("publication_id") == aggregate.get(...)` is
    # `None == None`, true for every input, and only the
    # `finalization_input_digest` half would have survived. This function is
    # exported with no in-repo caller, so nothing in the tree would have
    # failed to report the loss.
    return proof.get("source_set_digest") == aggregate.get(
        "source_set_digest"
    ) and proof.get("finalization_input_digest") == aggregate.get(
        "finalization_input_digest"
    )


#: Aggregate-proof descriptors that a **GUI** writer also owns (O-3).
#:
#: ``publish_aggregate_snapshot`` fences ``master_parquet``,
#: ``measurements_tsv`` and ``measurements_parquet`` by size + sha256, and
#: ``CurationLabels._write_curated_mirror`` rewrites the last two on every
#: curation save while republishing nothing. The proof's claim about those
#: two -- *these are the bytes finalization published* -- becomes **false the
#: moment a user marks one colony**, and it
#: becomes false **by design**: the curated mirror is deliberately not the
#: CLI's output. The response to a certificate whose statement has become
#: false is to stop making the statement, not to re-issue it under a weaker
#: meaning (which would put a publisher call on the GUI side of one-writer)
#: and not to mint a second one (``curation_labels.parquet`` is already the
#: durable authority for what changed).
#:
#: **The proof still RECORDS all of them.** Only enforcement narrows: the marker
#: stays a complete record of what finalization published, which is
#: provenance worth keeping, and being reader-side is what repairs the trees
#: already on disk. *Record what happened; enforce what must not change.*
#:
#: **Named rather than derived, and unknown descriptors are ENFORCED.** A
#: descriptor this module has never heard of is checked, because a fence
#: whose default is "do not check" is not a fence. ``master_parquet`` has no
#: GUI writer, so its claim survives curation and goes on being enforced --
#: which is what makes this a narrowing rather than a disabling.
#:
#: ``measurements_csv`` is kept **only for proofs written before #283 PA8**.
#: No writer produces the CSV any more, but such a proof still records it, and
#: a curation retires the file while republishing nothing (a finalize writes a
#: new proof without it); dropping the name would unfence every curated
#: pre-PA8 run. Do not prune it as dead, and do not prune
#: ``measurements_tsv`` as speculative: curation rewrites it.
#: Pinned by ``test_curation_does_not_unfence_the_run.py::
#: test_curating_a_run_leaves_it_discoverable`` and
#: ``test_deliverables_tsv.py::test_a_curation_does_not_stale_the_proof``
#: (the TSV entry; review PA3 R1), and by
#: ``test_deliverables_tsv.py::test_a_pre_pa8_proof_still_validates_after_the_csv_goes``
#: (the CSV entry). The CLI's ``valid_aggregate_snapshot`` enforces every
#: descriptor, so to the CLI a curated tree is not current and its next
#: forward continuation re-finalizes (D11).
_GUI_WRITTEN_PROOF_DESCRIPTORS: frozenset[str] = frozenset(
    {"measurements_csv", "measurements_tsv", "measurements_parquet"}
)


def _aggregate_proof_state(
    output_dir: Path,
) -> tuple[dict[str, object] | None, str | None]:
    """Return ``(proof, refusal reason)`` -- exactly one of them is ``None``.

    The refusal reason exists because this predicate used to return a bare
    ``None`` for five distinguishable causes, so nothing downstream -- a user,
    a log, a support request -- could tell *"your master was tampered with"*
    from *"your curation broke it"*, and those two have opposite dispositions.

    **A reason is for reporting, never for downgrading the verdict.** Every
    caller still treats any refusal as a refusal; see
    :func:`aggregate_proof_refusal`.
    """
    marker_path = aggregate_publication_marker_path(output_dir)
    marker = _read_json_object(marker_path)
    if marker is None:
        return None, (
            f"no readable aggregate publication marker at {marker_path}"
        )
    version = marker.get("version")
    if version != AGGREGATE_PROOF_VERSION:
        return None, (
            f"aggregate proof version {version!r}, expected "
            f"{AGGREGATE_PROOF_VERSION!r}"
        )
    outputs = marker.get("required_outputs")
    if not isinstance(outputs, dict) or not outputs:
        return None, "aggregate proof lists no required outputs"
    try:
        output_root = Path(output_dir).resolve()
    except OSError:
        return None, f"run output root is unreadable: {output_dir}"
    for name, descriptor in outputs.items():
        if name in _GUI_WRITTEN_PROOF_DESCRIPTORS:
            continue
        if fenced_artifact_path(output_root, descriptor) is None:
            return None, (
                f"required output {name!r} no longer matches the bytes it "
                "was published with"
            )
    return marker, None


def aggregate_proof_refusal(output_dir: Path) -> str | None:
    """Return why the aggregate proof is not current, or ``None`` if it is.

    The reporting half of :func:`_valid_aggregate_proof`. Deliberately a
    separate function: folding the reason into the predicate's return value
    would tempt a caller into branching on *which* cause and treating some of
    them as recoverable. They are not -- ``core_readable`` stays a boolean and
    still refuses on every one of them.

    Not yet exported from :mod:`phenotypic.sdk_`, and its user-facing consumer
    is not yet wired: the message a user sees comes from
    ``OutputRoot.discover``, and improving that string has to wait for the
    remedy it should name (O-3). This is the capability, not its wiring.
    """
    return _aggregate_proof_state(output_dir)[1]


def _valid_aggregate_proof(output_dir: Path) -> dict[str, object] | None:
    """Return the aggregate proof when every enforced output still matches.

    This is the only place the deep path hashes a *run-level* artifact, and
    the cost is O(1) in images -- three or four deliverables -- which is why
    the shallow path re-checks it rather than caching it. Audit §4's cost is
    the ~10^4 per-image reads and hashes, and those are what the verification
    cache removes.

    **Enforced, not listed** (O-3): the descriptors in
    :data:`_GUI_WRITTEN_PROOF_DESCRIPTORS` are recorded by the writer and
    skipped here, because a GUI writer owns them too. See that constant for
    why, and ``aggregate_proof_refusal`` for the cause when this returns
    ``None``.
    """
    return _aggregate_proof_state(output_dir)[0]


def aggregate_proof_is_current(output_dir: Path) -> bool:
    """Return whether a valid aggregate proof still covers the deliverables.

    The boolean half of :func:`_valid_aggregate_proof`, exported because the
    GUI's ``core_readable`` asks exactly this question and spec §5.2 makes
    this module the public reader surface. Named to match
    :func:`run_proof_is_current`: the two ask the same shape of question about
    the run proof and the aggregate proof respectively.

    **Returns ``False`` on:** an absent
    ``.phenotypic/aggregate_publication.json``, one whose ``version`` is not
    :data:`AGGREGATE_PROOF_VERSION`, one with an empty or non-mapping
    ``required_outputs``, or one naming a required output whose bytes on disk
    no longer match the descriptor it was published with.

    This is O(1) in images -- three or four run-level deliverables -- which is
    why callers re-ask it rather than caching the answer.
    """
    return _valid_aggregate_proof(output_dir) is not None


def accepted_finalization_digests(
    config: Mapping[str, object],
) -> frozenset[str]:
    """Return every spelling of the finalization-input digest a proof may use.

    Two, for one release only. Spec §5.5 makes the object **versioned**, and
    :func:`finalization_input_object` returns that form; today's publishers
    (``_cli_completion.publish_aggregate_snapshot``) digest the same three
    values with no ``schema_version`` key. §5.5's own rule is that a schema
    change is *handled by the reader*, so the reader accepts both rather than
    requiring a tree migration. **P4 bumps the publishers and drops the
    unversioned spelling from this set.**

    Accepting both weakens nothing: both digests are functions of exactly
    ``metadata_sha256``, ``include_dataset_column`` and ``no_qc``, so a
    change to any of the three moves both.
    """
    versioned = _finalization_inputs(config)
    unversioned = {
        key: value
        for key, value in versioned.items()
        if key != "schema_version"
    }
    return frozenset(
        {canonical_digest(versioned), canonical_digest(unversioned)}
    )


def _run_proof_covers_current_inventory(
    output_dir: Path,
    config: Mapping[str, object],
    identity: RunIdentity,
    images: Mapping[str, ImageState],
    *,
    inventory_present: bool,
) -> bool:
    """Rule 1 of the verdict ladder, with **both** of §4.3's clauses (U-2).

    Clause 1 -- every accepted image has a valid proof -- is what makes
    completion O(N) in per-image proofs, and therefore what makes the
    verification cache load-bearing rather than marginal.

    Clause 2 is the **five** comparisons ``current_aggregate_is_current``
    makes today, not the one an earlier draft kept (CAN-4). Each is
    load-bearing: without ``inventory_digest`` a new image under a rolling
    input never invalidates completion; without
    ``finalization_input_digest`` §7.4's late-metadata guarantee stops
    working, since a metadata edit leaves ``work_ids`` untouched and nothing
    else notices; without ``scientific_config_digest`` a pipeline edit leaves
    the run reading ``complete``; without ``source_set_digest`` a partial
    shard set is undetectable (CAN-5); and ``source_image_count`` is a cheap
    arity cross-check on the same.

    ``--mode process`` takes a **different rule 1** and always has: a process
    run publishes no aggregate proof at all, so its ``source_set_digest`` and
    ``source_image_count`` do not exist and its ``finalization_input_digest``
    digests ``{"process_only_layer": ...}``. Three of the five comparisons
    are inapplicable rather than merely different, and ``_cli_completion``
    carries five carve-outs for exactly this. A flat conjunction that ignored
    them would make every process tree read ``incomplete`` forever (N-4).
    """
    if not inventory_present:
        # U-6: the pre-markers shape is schema 2.0.0 with no `work_ids`. There
        # is no accepted inventory for a proof to cover, so rule 1 cannot
        # fire -- and `requires_conversion` is what turns that into an
        # actionable message.
        return False
    if not all(image.verdict == "verified" for image in images.values()):
        return False
    proof = run_proof(output_dir)
    if proof is None:
        return False
    if not _identity_digests_match(proof, identity):
        return False

    process_layer = config.get("process_only_layer")
    if process_layer:
        return str(proof.get("finalization_input_digest") or "") == (
            canonical_digest({"process_only_layer": process_layer})
        )

    if (
        str(proof.get("finalization_input_digest") or "")
        not in accepted_finalization_digests(config)
    ):
        return False

    binding = _source_set_binding(output_dir, proof)
    if binding is None:
        return False
    return _source_set_matches(binding, _verified_work_ids(images))


def _verified_work_ids(images: Mapping[str, ImageState]) -> list[str]:
    """The work ids of the ``verified`` images, sorted."""
    return sorted(
        work_id
        for work_id, image in images.items()
        if image.verdict == "verified"
    )


def _identity_digests_match(
    proof: Mapping[str, object], identity: RunIdentity
) -> bool:
    """Return whether *proof* was published over this inventory and pipeline.

    Two of clause 2's five comparisons, shared by rule 1 (against the run
    proof) and :func:`run_finished_with_failures` (against the aggregate
    proof), so the two cannot drift (#283 PA4). Without ``inventory_digest``
    a new image under a rolling input never invalidates a publication;
    without ``scientific_config_digest`` a pipeline edit leaves it standing.
    """
    return (
        str(proof.get("inventory_digest") or "") == identity.inventory_digest
        and str(proof.get("scientific_config_digest") or "")
        == identity.scientific_config_digest
    )


def _source_set_matches(
    binding: Mapping[str, object], verified: Sequence[str]
) -> bool:
    """Return whether *binding* certifies exactly the *verified* work ids.

    The source-set pair of clause 2, shared like
    :func:`_identity_digests_match`. *binding* is whichever proof carries
    ``source_set_digest``/``source_image_count`` -- rule 1's
    :func:`_source_set_binding`, or the aggregate proof itself. The count is
    an arity cross-check on the digest: both move with the verified set, so
    no tree separates them.
    """
    ordered = sorted(verified)
    return binding.get("source_set_digest") == canonical_digest(
        ordered
    ) and binding.get("source_image_count") == len(ordered)


def measurement_deliverable_exists(output_dir: Path) -> bool:
    """Return whether ``deliverables/`` holds the master or the mirror Parquet.

    The verdict's no-proof arm (D16) and the GUI claim gate (PA11) ask the
    same question of an all-failed run: an all-failed finalize writes
    neither, so either one on disk was left by another generation. This is
    its one spelling, so the two existence checks cannot drift (#283
    review-pa1 Minor 4).

    Args:
        output_dir: The run output root.

    Returns:
        ``True`` when ``master_measurements.parquet`` or
        ``measurements.parquet`` exists.
    """
    return (
        master_measurements_parquet_path(output_dir).exists()
        or measurements_parquet_path(output_dir).exists()
    )


def run_finished_with_failures(
    state: RunState, output_dir: Path
) -> int | None:
    """Return N when *state* is a run that finished with N failed images.

    The failed-run twin of rule 1 (#283 spec PA4): every accepted image is
    resolved, at least one failed terminally, and the run's aggregate
    publication still covers the run as it now stands -- or, for a run in
    which every image failed, no publication exists at all. ``None``
    otherwise, including for anything still live.

    **It judges the caller's state** (N1): it never resolves one of its own
    and never reads ``processing_state.json``, so each caller's verdict
    describes the instant that caller resolved, at its own depth. The
    configuration it needs rides on the state
    (:attr:`RunState.finalization_digests`,
    :attr:`RunState.process_only_layer`). Its disk reads are the aggregate
    proof, and in the no-proof arm only, three existence checks.

    1. ``completion == "failed"``: no liveness authority, and an image
       failed.
    2. Every accepted image is ``verified`` or ``failed``, stated over
       ``state.images`` and never over ``diagnostics``. N is the number of
       ``failed`` verdicts.
    3. **The proof arm** (an image verified): the GUI-tolerant
       :func:`_valid_aggregate_proof` -- never ``valid_aggregate_snapshot``,
       whose strict hashing a curation save defeats -- and rule 1's clause 2
       against it: the inventory and scientific digests, the finalization
       input digest, and the source set and its count.
    4. **The no-proof arm** (D16, no image verified): no aggregate marker
       file exists, **tested by path** (an absent, wrong-version, empty or
       tampered marker are all ``None`` to ``_valid_aggregate_proof``, and
       any marker beside zero verified images is not a finished all-failed
       run), and neither ``master_measurements.parquet`` nor
       ``measurements.parquet`` exists: an all-failed finalize writes no
       deliverable, so one on disk was left by another generation
       (``--restart`` keeps ``deliverables/``). **No fence is read**
       (R3-I1): a fence may belong to an earlier SLURM generation that a
       local continuation, which writes none, outlived.
    5. Not a ``--mode process`` run (N4): no caller needs a process arm.

    Args:
        state: The caller's own :func:`resolve_run_state` result.
        output_dir: The run output root *state* was resolved from.

    Returns:
        The number of failed images, or ``None``.
    """
    if state.completion != "failed":
        return None
    if any(
        image.verdict not in ("verified", "failed")
        for image in state.images.values()
    ):
        return None
    failed = sum(
        1 for image in state.images.values() if image.verdict == "failed"
    )
    if failed == 0:
        # "N, or None", never 0: a falsy 0 reads as unconfirmed to an
        # ``if n:`` caller and as confirmed to an ``is not None`` one.
        # ``resolve_run_state`` reads ``failed`` only beside a failed image,
        # so no real tree reaches this (#283 review-pa1 Minor 1).
        return None
    if state.process_only_layer:
        return None
    verified = _verified_work_ids(state.images)
    if not verified:
        if aggregate_publication_marker_path(output_dir).exists():
            return None
        if measurement_deliverable_exists(output_dir):
            return None
        return failed
    proof = _valid_aggregate_proof(output_dir)
    if proof is None:
        return None
    if not _identity_digests_match(proof, state.identity):
        return None
    if (
        str(proof.get("finalization_input_digest") or "")
        not in state.finalization_digests
    ):
        return None
    if not _source_set_matches(proof, verified):
        return None
    return failed


def _source_set_binding(
    output_dir: Path, proof: Mapping[str, object]
) -> Mapping[str, object] | None:
    """Return the proof carrying ``source_set_digest``/``source_image_count``.

    U-4 cuts ``publication_id`` and puts ``source_set_digest`` in the **run**
    proof, so the aggregate-to-run binding is stated directly instead of
    through an opaque hash. **That writer change landed in P4**; a run proof
    written before it carries neither field, and the values live in the
    aggregate proof, bound to the run proof by ``publication_id``.

    Both shapes are read here so that P1 lands on today's trees and keeps
    working across P4's writer bump, with no window in which the two
    comparisons silently stop being made -- which is the failure CAN-5 names.

    PRE-P4 RUN-PROOF ARM -- DELETE WHEN: no run proof predating P4 is still
    readable, i.e. every run proof in the wild carries ``source_set_digest``
    directly.

    **Narrower than it looks, and deliberately kept anyway.** P4 also bumped
    ``AGGREGATE_PROOF_VERSION``, so on a wholly pre-P4 tree
    :func:`_valid_aggregate_proof` rejects the aggregate and this arm returns
    ``None`` before the ``publication_id`` comparison is reached. What it
    still covers is the transient inside a re-finalization: the aggregate
    proof is re-published (new shape, no ``publication_id``) before the run
    proof is, and during that window an old run proof's ``publication_id``
    compares unequal to the new aggregate's absent one, so the binding
    reports "not current" -- which is the correct verdict, because it is not.
    Deleting the arm would make that window return the aggregate as a binding
    and read a half-migrated pair as complete.
    """
    if "source_set_digest" in proof:
        return proof
    aggregate = _valid_aggregate_proof(output_dir)
    if aggregate is None:
        return None
    if proof.get("publication_id") != aggregate.get("publication_id"):
        return None
    return aggregate


# ---------------------------------------------------------------------------
# Advisories -- derived, and never a gate
# ---------------------------------------------------------------------------


def _advisories(
    output_dir: Path,
    config: Mapping[str, object],
    images: Mapping[str, ImageState],
) -> tuple[str, ...]:
    """Return this run's advisories (spec §4.3).

    **An advisory is never a gate.** Each entry names a thing a reader may
    want to act on; none of them changes ``completion``. Today a
    half-migrated tree reaches ``contradictory`` and flags the whole output
    read-only for a reason the user cannot act on, which is the behaviour
    this replaces.

    **Depth-invariant, by construction.** Every per-image clause is a
    projection over ``images`` with no I/O; the run-level clauses read small
    sidecars, none of them per-image. A ``"shallow"`` call therefore emits
    exactly the advisories a ``"deep"`` one does, which is the property that
    makes them usable from the surfaces that only ever poll shallowly --
    and it is why a clause that needs a per-image fact records that fact
    during verification instead of asking for it here.
    """
    notes: list[str] = []

    # The schema-shape advisory, which is §4.3's READER half of the same
    # detection `_cli_schema_gate.refuse_unconverted_schema` uses as its
    # writer half. It replaces a hand-rolled test of signal 5 (`work_ids`
    # absent) that lived here: one detection, two audiences, one home.
    #
    # `SCHEMA_GATE_ARMED` is read through the module rather than imported as a
    # value ON PURPOSE. It is the flag's one mutable home, so a test arming
    # the advisory patches `_schema_shape` and this call sees it; binding the
    # value at import here would silently stop the test controlling anything,
    # which `test_the_gui_reports_rather_than_refuses` would then fail.
    #
    # Why it is gated at all: at P1 the legacy shape and the current shape are
    # the same shape, so `requires_conversion` returns CONVERT for every tree
    # the running build writes. An ungated advisory would banner "run
    # `--mode migrate`" on every GUI output until P3 -- advice the user cannot
    # act on, since migrate does not convert `.phenotypic/` until P7 Tasks 2,
    # 2b and 3. An advisory that is always on teaches people to ignore the one
    # that will matter.
    if _schema_shape.SCHEMA_GATE_ARMED:
        conversion = _schema_shape.describe_conversion_advisory(output_dir)
        if conversion is not None:
            notes.append(conversion)

    datasets = datasets_needing_migration(output_dir)
    if datasets:
        notes.append(
            f"Unconverted .h5 results remain in {', '.join(datasets)}. Run "
            f"`{MIGRATION_REMEDY}` to convert them; this is advisory and "
            "does not gate the verdict."
        )

    current_metadata = config.get("metadata_sha256")
    diverged = sorted(
        f"{image.dataset}/{image.image_stem}"
        for image in images.values()
        if _stage_value(image, _SNAPSHOT_SHA256_ATTR)
        not in (None, current_metadata)
    )
    if diverged:
        notes.append(
            "These stores were built against an earlier metadata snapshot "
            f"than the run's current one: {', '.join(diverged)}. Their "
            "measurements are valid; their embedded metadata predates the "
            "current deliverables/metadata.csv. Advisory only."
        )

    verified = sum(
        1 for image in images.values() if image.verdict == "verified"
    )
    certified = _certified_source_count(output_dir)
    if certified is not None and certified < verified:
        # REPORTS THE GAP, NEVER DIAGNOSES IT. The same shortfall is
        # produced by an excluded store and by the wholly ordinary case of
        # an image finishing after the master was published -- a rolling
        # input reaches that state on its own, with nothing wrong -- and
        # this clause cannot tell them apart, because the proof records a
        # digest and a count rather than the set. Wording it as an
        # accusation would make the common, benign case read as a defect,
        # and an advisory that cries wolf is how the one that matters stops
        # being read. The clause below is what accuses, and only where a
        # store is demonstrably inconsistent.
        notes.append(
            f"The published master certifies {certified} of this run's "
            f"{verified} verified images, and completion requires the two "
            "sets to agree. This note reports the gap, not its cause: an "
            "image is missing from the master either because it was "
            "verified after the master was published, which re-running "
            "finalization resolves, or because the projection excluded its "
            "store, which re-running finalization reaches again. Any "
            "excluded store this reader can identify is named separately. "
            "Advisory only."
        )

    excluded = excluded_store_names(images)
    if excluded:
        notes.append(
            "These images have a record that authorizes an embedded "
            "measurement table, but a store that declares no column list to "
            f"project it onto: {', '.join(excluded)}. Finalization excludes "
            "such a store from the master and from the source set the "
            "aggregate proof certifies, so re-running it reaches the same "
            "verdict rather than repairing this; the store has to be "
            "re-measured. Advisory only."
        )

    migrated = sorted(
        f"{image.dataset}/{image.image_stem}"
        for image in images.values()
        if _stage_value(image, "provenance") == PROVENANCE_MIGRATED
    )
    if migrated:
        notes.append(
            "The configuration fence is unavailable for these migrated "
            f"images: {', '.join(migrated)}. They were accepted on artifact "
            "validity alone because the tree they came from never recorded a "
            "work_id, so a later run under a different pipeline will reuse "
            "them rather than reprocess them. Reprocessing any of them "
            "clears the marking. Advisory only."
        )
    return tuple(notes)


def excluded_store_names(
    images: Mapping[str, ImageState],
) -> tuple[str, ...]:
    """Return ``"<dataset>/<image_stem>"`` of every store a finalize excludes.

    A verified image whose record authorizes an embedded table
    (``declares_measurements is True``) but whose store declares no column
    list to project it onto (``projectable_measurements is False``). The
    projection leaves such a store out of the master and out of the source
    set the aggregate proof certifies, so re-running finalization reaches the
    same verdict; the store has to be re-measured.

    **Named from per-image stage facts, never from a set difference** (#283
    plan re-review R2-C1): "verified minus the proof's sources" measures the
    rolling-input gap too, and would name healthy stores. The one predicate,
    shared by :func:`_advisories` and ``phenotypic-wait``'s exit-5 line. No
    I/O: the facts were recorded during verification, so the answer is
    depth-invariant.

    Args:
        images: ``RunState.images``.

    Returns:
        The names, sorted; empty when no store is demonstrably excluded.
    """
    return tuple(
        sorted(
            f"{image.dataset}/{image.image_stem}"
            for image in images.values()
            if image.verdict == "verified"
            and _stage_value(image, _DECLARES_MEASUREMENTS) is True
            and _stage_value(image, _PROJECTABLE_MEASUREMENTS) is False
        )
    )


def _certified_source_count(output_dir: Path) -> int | None:
    """Return how many images the published master's proof certifies.

    FU-1's **detection** half, and the one that does not depend on knowing
    *why* a store was left out. ``source_image_count`` is the arity of the
    source set ``publish_aggregate_snapshot`` was given, so comparing it
    against the live verified count is the same comparison rule 1 makes on
    ``source_set_digest`` -- stated in a form a reader can be told.

    **The set itself is not recoverable from the proof.** The proof records
    the digest of the sorted work ids and their count, never the list, so
    "which images" cannot be read back out of it and has to be derived from
    the tree instead (see :func:`_store_declares_projectable_table`). The
    count is what the proof does answer, and it answers it for all four of
    the projection's exclusions rather than the two a store can be asked
    about.

    Read from the **aggregate** proof, which is the publisher of record for
    the source set; the run proof carries a copy. Read **raw** rather than
    through :func:`_valid_aggregate_proof`, and that is deliberate twice
    over: validating hashes the master on every call, including the GUI's
    shallow poll, and a proof whose deliverables no longer match is still
    the proof that says how many images the master was built from. An
    advisory suppressed by a *second*, unrelated problem is an advisory that
    goes missing on exactly the trees with the most wrong with them.

    Returns:
        The certified image count, or ``None`` when there is no readable
        aggregate proof of this version, or it records no plain integer
        count -- every one of which means "no comparison to make" rather
        than "zero".
    """
    payload = _read_json_object(aggregate_publication_marker_path(output_dir))
    if payload is None or payload.get("version") != AGGREGATE_PROOF_VERSION:
        return None
    count = payload.get("source_image_count")
    if not isinstance(count, int) or isinstance(count, bool):
        return None
    return count


def _stage_value(image: ImageState, key: str) -> object | None:
    """Read one value out of an image's ``measured`` stage, if present.

    Every **per-image** advisory is a projection over ``images`` with **no
    I/O** -- which is what lets the shallow path emit exactly the same
    advisories as the deep path it reuses, instead of losing them or paying
    a per-image read to keep them. The run-level clauses read a sidecar, but
    O(1) of them rather than one per image; see :func:`_advisories`.
    """
    stage = image.stages.get(STAGE_MEASURED)
    if not isinstance(stage, Mapping):
        return None
    return stage.get(key)


# ---------------------------------------------------------------------------
# The one reader
# ---------------------------------------------------------------------------


def _resolve_images(
    output_dir: Path,
    identity: RunIdentity,
    inventory: Sequence[tuple[str, str, str]],
    failures: Mapping[str, str],
    requested_depth: Depth,
) -> tuple[dict[str, ImageState], Depth]:
    """Resolve every accepted image, reusing the cache where it is current.

    Returns the images and **the depth actually performed**, which is not
    always the depth asked for: a ``"shallow"`` request over a cold or stale
    cache is a deep pass and says so. ``depth`` is what a caller reads to
    know whether the answer is authoritative, and "mostly shallow" is not a
    useful third value -- so any escalation at all reports ``"deep"``.

    ``warm_states`` reads tier 1 (in process) and falls back to tier 2 (
    ``.phenotypic/verification_cache.json``, U-11) -- but the loop below does
    not know or care which tier an entry came from, because both are gated by
    the same :func:`entry_is_still_current` call. That is what keeps the
    on-disk tier a cache: it changes which pass is skipped and never which
    verdict is reached.
    """
    try:
        output_root = Path(output_dir).resolve()
    except OSError:
        output_root = Path(output_dir).absolute()
    warm = (
        warm_states(output_dir, identity.digest())
        if requested_depth == "shallow"
        else None
    )
    entries: dict[str, CachedVerification] = {}
    escalated = False
    for dataset, image_name, work_id in inventory:
        entry = warm.get(work_id) if warm is not None else None
        if entry is not None and entry_is_still_current(output_dir, entry):
            entries[work_id] = entry
            continue
        escalated = True
        entries[work_id] = _verify_image(
            output_dir,
            output_root,
            dataset=dataset,
            image_name=image_name,
            work_id=work_id,
            failures=failures,
        )
    # Wholesale replacement under the current identity (CAN-28): entries
    # minted under any other identity are already unusable, so there is no
    # eviction policy to get wrong.
    remember_states(output_dir, identity.digest(), entries)
    # Tier 2 is written only when this pass actually deep-verified something
    # (U-11). A fully warm shallow pass changed nothing on disk, so rewriting
    # the file would put a per-image-sized write on the observer's 2 s tick
    # and the viewer's 5-10 s poll -- the two cadences the cache exists to
    # make cheap.
    if escalated:
        persist_states(output_dir, identity.digest(), entries)
    performed: Depth = (
        "shallow"
        if requested_depth == "shallow" and warm is not None and not escalated
        else "deep"
    )
    return {
        work_id: entry.state for work_id, entry in entries.items()
    }, performed


def resolve_run_state(
    output_dir: Path,
    *,
    depth: Depth = "deep",
) -> RunState:
    """Resolve one run's completion state (spec §4.3, §9).

    Verdict precedence is total and ordered (OPEN-QUESTIONS Q2):
    ``complete`` > ``active`` > ``failed`` > ``incomplete``. First match
    wins. ``contradictory`` does not exist.

    ``complete`` outranks ``active`` because a run proof covers the
    **current** inventory: a live worker at that point is either fenced by
    ``restart_epoch`` or belongs to a new invocation that has already changed
    the inventory, in which case rule 1 does not fire and this is not the
    case being decided. ``active`` outranks ``failed`` so that a failure from
    a previous attempt cannot mask an attempt currently retrying it.

    ``depth="shallow"`` re-stats the verification cache's recorded tuples --
    tier 1 in process, tier 2 from ``.phenotypic/verification_cache.json``
    when tier 1 is cold (U-11) -- and falls through to a deep pass for any
    image that is absent from the cache, moved, minted under a different
    identity, or unreadable. It **never** yields a positive verdict from a
    cache entry alone (INV-VERDICT): a cached entry can only ever license
    *skipping* a re-verification the caller already performed, and the
    run-level proofs are re-verified on every call regardless. A pass that
    deep-verified anything rewrites tier 2; a fully warm one writes nothing.

    Args:
        output_dir: Run output root. May be any directory, including one this
            package has never written to.
        depth: ``"deep"`` re-verifies every declared artifact's content and
            repopulates the cache. ``"shallow"`` re-stats instead. See spec
            §9's caller/depth table.

    Returns:
        A :class:`RunState`. **Never raises** for an unreadable or absent
        tree -- every parse failure degrades toward ``incomplete``
        (INV-VERDICT's degrade half). ``RunState.depth`` reports the depth
        actually performed, which for a cold ``"shallow"`` call is
        ``"deep"``.
    """
    return _resolve_run_state(output_dir, depth=depth)


def _resolve_run_state(
    output_dir: Path,
    *,
    depth: Depth,
    quiescent_scheduler_generation: str | None = None,
) -> RunState:
    """Resolve state with an optional, independently verified scheduler exception.

    A caller supplying a generation must revalidate its fence and ledger
    before acting on the verdict.
    """
    output_dir = Path(output_dir)
    config = _read_state_config(output_dir)
    identity = None if config is None else _identity_from(output_dir, config)
    now = datetime.now(timezone.utc)
    if config is None or identity is None:
        return RunState(
            completion="incomplete",
            identity=_UNIDENTIFIED,
            images={},
            advisories=(
                "No readable processing state under this directory, so it "
                "has no run identity and no completion to establish.",
            ),
            diagnostics=RunDiagnostics(accepted=0, verified=0, failed=0),
            depth="deep",
            verified_at=now,
        )

    # `.get`, never a subscript, on every read of this mapping (flow-r4 N-4):
    # U-6's detection signal is the ABSENCE of `work_ids`, so a subscript
    # would raise KeyError from inside the one function whose job is to
    # classify that tree -- and this function's contract is that it never
    # raises.
    inventory_present = isinstance(config.get("work_ids"), dict)
    inventory = _accepted_inventory(config.get("work_ids"))
    images, performed = _resolve_images(
        output_dir,
        identity,
        inventory,
        _terminal_failures(output_dir),
        depth,
    )

    if _run_proof_covers_current_inventory(
        output_dir,
        config,
        identity,
        images,
        inventory_present=inventory_present,
    ):
        completion: Completion = "complete"
    elif _live_authority(output_dir, identity, quiescent_scheduler_generation) is not None:
        completion = "active"
    elif any(image.verdict == "failed" for image in images.values()):
        completion = "failed"
    else:
        completion = "incomplete"

    return RunState(
        completion=completion,
        identity=identity,
        images=images,
        advisories=_advisories(output_dir, config, images),
        diagnostics=RunDiagnostics(
            accepted=len(images),
            verified=sum(
                1 for image in images.values() if image.verdict == "verified"
            ),
            failed=sum(
                1 for image in images.values() if image.verdict == "failed"
            ),
        ),
        depth=performed,
        verified_at=now,
        finalization_digests=accepted_finalization_digests(config),
        process_only_layer=_optional_str(config.get("process_only_layer")),
    )
