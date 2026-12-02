"""External persistent inventory cache for immutable processing products."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import stat as stat_module
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from phenotypic._gui.results_viewer._discovery_contracts import (
    DiscoveryPhase,
    OutputDiscoveryCancellation,
    OutputDiscoveryProgressCallback,
    report_discovery_progress,
)
from phenotypic.sdk_ import (
    DIR_OVERLAYS,
    DIR_RESULTS,
    BundleLayout,
    RunState,
    source_cache_key,
)
from phenotypic.sdk_.ngff_ import STORE_ROOT_JSON, STORE_SUFFIX

_CACHE_SCHEMA_VERSION = 3
_PROGRESS_INTERVAL = 256
logger = logging.getLogger(__name__)

InventoryEntryKind = Literal["file", "directory", "missing"]
ProcessingInventoryAssurance = Literal["exhaustive", "read_only_bounded"]


@dataclass(frozen=True)
class ProcessingInventoryEntry:
    """Path/type/size/time identity of one immutable processing product.

    ``ctime_ns`` is recorded for diagnostics only. Currency comparison uses
    ``kind``, ``size`` and ``mtime_ns`` — see :func:`_inventory_is_current`.
    """

    relative_path: str
    kind: InventoryEntryKind
    size: int
    mtime_ns: int
    ctime_ns: int


@dataclass(frozen=True)
class ProcessingInventory:
    """One verified processing-product inventory."""

    entries: tuple[ProcessingInventoryEntry, ...]
    fingerprint: str
    cache_hit: bool
    assurance: ProcessingInventoryAssurance = "exhaustive"


def processing_inventory_cache_path(
    source_root: Path,
    *,
    cache_root: Path,
) -> Path:
    """Return the stable external inventory-cache path for one output."""
    source = Path(source_root).resolve()
    owner = Path(cache_root).resolve()
    if owner == source or owner.is_relative_to(source):
        raise ValueError(
            "Viewer cache root must be external to the selected output: "
            f"cache_root={owner!s}, output={source!s}"
    )
    key = source_cache_key(source, "processing-inventory-v1")
    return owner / f"{key}.processing-inventory.json"


def load_or_scan_processing_inventory(
    layout: BundleLayout,
    *,
    source_root: Path,
    cache_root: Path,
    run_state: RunState | None,
    reusable: bool,
    cancellation: OutputDiscoveryCancellation,
    progress: OutputDiscoveryProgressCallback | None,
) -> ProcessingInventory:
    """Reuse a valid terminal inventory or scan a fresh read-only snapshot.

    Persistent reuse is deliberately restricted to terminal runs the GUI may
    write to. The caller passes the mutation guard's own answer for
    ``run_state`` as ``reusable``: ``run_permits_mutation`` (#283 PA10),
    true for a complete run, for a run that ``run_finished_with_failures``
    confirms, and for a standalone bundle (``run_state is None``), which has
    no run to be unfinished. Active, incomplete and unconfirmed failed
    outputs are scanned on every discovery and never update a persistent
    cache record. The answer is passed in rather than asked here so that
    discovery asks the verdict once for N and for this rule together
    (review-pa4-pa5 M-2); asking it here too hashed the aggregate proof a
    second time.

    Args:
        layout: The resolved bundle topology.
        source_root: The output (or bundle) root being inventoried.
        cache_root: The viewer's external cache root.
        run_state: The bound run state, or ``None`` for a bundle.
        reusable: ``run_permits_mutation(run_state, layout.output_root)``.
        cancellation: Discovery cancellation token.
        progress: Optional discovery progress callback.
    """
    cache_path = processing_inventory_cache_path(
        source_root,
        cache_root=cache_root,
    )
    if reusable:
        cached = _load_cached_inventory(
            cache_path,
            source_root=source_root,
            run_state=run_state,
        )
        if cached is not None and _inventory_is_current(
            cached,
            source_root=source_root,
            cancellation=cancellation,
            progress=progress,
            phase="inventory",
        ):
            report_discovery_progress(
                progress,
                phase="inventory",
                detail="Reused unchanged terminal processing inventory.",
                completed=len(cached.entries),
                total=len(cached.entries),
                cache_hit=True,
            )
            return ProcessingInventory(
                entries=cached.entries,
                fingerprint=cached.fingerprint,
                cache_hit=True,
                assurance="exhaustive",
            )

    if not reusable:
        entries = _scan_read_only_inventory(
            layout,
            source_root=source_root,
            cancellation=cancellation,
            progress=progress,
        )
        assurance: ProcessingInventoryAssurance = "read_only_bounded"
    else:
        entries = _scan_processing_inventory(
            layout,
            source_root=source_root,
            cancellation=cancellation,
            progress=progress,
        )
        assurance = "exhaustive"
    inventory = ProcessingInventory(
        entries=entries,
        fingerprint=_inventory_fingerprint(entries, assurance=assurance),
        cache_hit=False,
        assurance=assurance,
    )
    cancellation.raise_if_cancelled()
    if reusable:
        try:
            _persist_inventory(
                cache_path,
                source_root=source_root,
                run_state=run_state,
                inventory=inventory,
            )
        except OSError:
            logger.warning(
                "Could not persist external processing inventory at %s",
                cache_path,
                exc_info=True,
            )
    return inventory


def inventory_is_current(
    inventory: ProcessingInventory,
    *,
    source_root: Path,
    cancellation: OutputDiscoveryCancellation,
    progress: OutputDiscoveryProgressCallback | None,
) -> bool:
    """Return whether every inventoried path retains its captured metadata.

    See :func:`_inventory_is_current` for exactly what makes this ``False``,
    and for why ``ctime_ns`` is recorded but not compared.
    """
    return _inventory_is_current(
        inventory,
        source_root=source_root,
        cancellation=cancellation,
        progress=progress,
        phase="verifying",
    )


def _scan_processing_inventory(
    layout: BundleLayout,
    *,
    source_root: Path,
    cancellation: OutputDiscoveryCancellation,
    progress: OutputDiscoveryProgressCallback | None,
) -> tuple[ProcessingInventoryEntry, ...]:
    """Stat processing-product trees without reading their file contents."""
    candidates: dict[str, Path] = {}

    def _add(path: Path) -> None:
        try:
            relative = path.resolve(strict=False).relative_to(
                source_root.resolve()
            )
        except ValueError:
            relative = Path(os.path.relpath(path, source_root))
        candidates[relative.as_posix()] = path

    _add(layout.master_parquet)
    report_discovery_progress(
        progress,
        phase="inventory",
        detail="Scanning processing-product paths.",
    )
    overlays_root = layout.deliverables_base / DIR_OVERLAYS
    _add(overlays_root)
    if overlays_root.exists():
        for path in overlays_root.rglob("*"):
            cancellation.raise_if_cancelled()
            _add(path)
    results_root = (
        layout.output_root / DIR_RESULTS
        if layout.output_root is not None
        else None
    )
    if results_root is not None:
        _add(results_root)
    if results_root is not None and results_root.is_dir():
        _walk_results_without_descending_into_stores(
            results_root, add=_add, cancellation=cancellation
        )

    entries: list[ProcessingInventoryEntry] = []
    for index, (relative_path, path) in enumerate(
        sorted(candidates.items()),
        start=1,
    ):
        cancellation.raise_if_cancelled()
        try:
            stat_result = path.stat()
        except OSError:
            entries.append(
                ProcessingInventoryEntry(
                    relative_path=relative_path,
                    kind="missing",
                    size=0,
                    mtime_ns=0,
                    ctime_ns=0,
                )
            )
            continue
        kind: InventoryEntryKind = (
            "directory"
            if stat_module.S_ISDIR(stat_result.st_mode)
            else "file"
        )
        entries.append(
            ProcessingInventoryEntry(
                relative_path=relative_path,
                kind=kind,
                size=stat_result.st_size,
                mtime_ns=stat_result.st_mtime_ns,
                ctime_ns=stat_result.st_ctime_ns,
            )
        )
        if index % _PROGRESS_INTERVAL == 0:
            report_discovery_progress(
                progress,
                phase="inventory",
                detail="Recording processing-product metadata.",
                completed=index,
                total=len(candidates),
            )
    report_discovery_progress(
        progress,
        phase="inventory",
        detail="Processing inventory captured.",
        completed=len(entries),
        total=len(entries),
    )
    return tuple(entries)


def _walk_results_without_descending_into_stores(
    results_root: Path,
    *,
    add: "Callable[[Path], None]",
    cancellation: OutputDiscoveryCancellation,
) -> None:
    """Walk ``results/``, recording each store by its root rather than entering it.

    A per-image OME-Zarr store is enumerated as exactly two entries -- the
    store directory and its root ``zarr.json`` -- and is never descended
    into. Everything else under ``results/`` (dataset dirs, ``measurements/``
    parquets, anything a future writer adds) is walked exhaustively as
    before.

    **User ruling, 2026-08-20.** What this detects and what it does not:

    * It detects **every** write PhenoTypic makes to a store. The commit
      protocol writes the root ``zarr.json`` LAST and promotes by directory
      rename, and nothing anywhere opens a promoted store for writing -- so
      a store's contents change only via a promote, and a promote always
      moves both entries recorded here.
    * It does **not** detect out-of-contract external modification: a
      hand-edited chunk, or a store rsynced while its chunks were still in
      flight. Those leave the root untouched. That is the accepted cost.

    The cost it buys back is the reason. A 4000x3000 plate's store holds 58
    entries (36 files, 22 directories) where the per-image ``.h5`` it
    replaced was 1, so an exhaustive walk goes from ~10,000 to ~580,000
    stat calls at 10k images -- on a shared HPC filesystem, on every viewer
    open and every revalidation.

    This matches the decision already locked in for per-image completion
    markers (Task 3.8), which fingerprint a store by its root ``zarr.json``
    alone for the same reason. Two subsystems now answer "did this store
    change?" identically, which is the point.

    **Do not "fix" this back to a recursive walk.** It reads like an
    oversight and is not one.

    Args:
        results_root: The ``results/`` directory.
        add: Callback recording one path as an inventory candidate.
        cancellation: Cooperative cancellation handle, polled per directory.
    """
    # ``os.walk`` rather than ``rglob`` because pruning is the whole point:
    # trimming ``dirnames`` in place is what stops the descent, and there is
    # no equivalent for a glob. ``followlinks`` stays False, matching
    # ``rglob``'s default.
    for dirpath, dirnames, filenames in os.walk(results_root):
        cancellation.raise_if_cancelled()
        current = Path(dirpath)
        store_names = [
            name for name in dirnames if name.endswith(STORE_SUFFIX)
        ]
        if store_names:
            # In place, so os.walk itself never scandirs the store.
            dirnames[:] = [
                name for name in dirnames if not name.endswith(STORE_SUFFIX)
            ]
            for name in store_names:
                store = current / name
                add(store)
                add(store / STORE_ROOT_JSON)
        for name in dirnames:
            add(current / name)
        for name in filenames:
            add(current / name)


def _scan_read_only_inventory(
    layout: BundleLayout,
    *,
    source_root: Path,
    cancellation: OutputDiscoveryCancellation,
    progress: OutputDiscoveryProgressCallback | None,
) -> tuple[ProcessingInventoryEntry, ...]:
    """Capture bounded structural anchors for a mutation-ineligible output.

    Incomplete, active, and failed outputs cannot authorize writes.
    Recursively inventorying every unrelated HDF and per-image parquet would
    therefore add no mutation safety, while making large read-only outputs
    impractical to inspect. The files actually used by a pixel request are
    checked separately at that request boundary.
    """
    candidates: dict[str, Path] = {}
    source_anchor = source_root.resolve()

    def _add(path: Path) -> None:
        cancellation.raise_if_cancelled()
        resolved = path.resolve(strict=False)
        try:
            relative = resolved.relative_to(source_anchor)
        except ValueError:
            relative = Path(os.path.relpath(path, source_root))
        candidates[relative.as_posix()] = path

    _add(layout.master_parquet)
    overlays_root = layout.deliverables_base / DIR_OVERLAYS
    _add(overlays_root)
    if overlays_root.is_dir():
        for dataset_dir in overlays_root.iterdir():
            cancellation.raise_if_cancelled()
            if dataset_dir.is_dir():
                _add(dataset_dir)

    results_root = (
        layout.output_root / DIR_RESULTS
        if layout.output_root is not None
        else None
    )
    if results_root is not None:
        _add(results_root)
        if results_root.is_dir():
            for dataset_dir in results_root.iterdir():
                cancellation.raise_if_cancelled()
                if dataset_dir.is_dir():
                    _add(dataset_dir)

    report_discovery_progress(
        progress,
        phase="inventory",
        detail="Capturing bounded read-only processing anchors.",
        completed=0,
        total=len(candidates),
    )
    entries = _stat_inventory_candidates(
        candidates,
        cancellation=cancellation,
        progress=progress,
        detail="Read-only processing anchors captured.",
        track_directory_metadata=False,
    )
    return entries


def _stat_inventory_candidates(
    candidates: dict[str, Path],
    *,
    cancellation: OutputDiscoveryCancellation,
    progress: OutputDiscoveryProgressCallback | None,
    detail: str,
    track_directory_metadata: bool = True,
) -> tuple[ProcessingInventoryEntry, ...]:
    """Stat sorted inventory candidates and report bounded progress."""
    entries: list[ProcessingInventoryEntry] = []
    for relative_path, path in sorted(candidates.items()):
        cancellation.raise_if_cancelled()
        try:
            stat_result = path.stat()
        except OSError:
            entries.append(
                ProcessingInventoryEntry(
                    relative_path=relative_path,
                    kind="missing",
                    size=0,
                    mtime_ns=0,
                    ctime_ns=0,
                )
            )
            continue
        kind: InventoryEntryKind = (
            "directory"
            if stat_module.S_ISDIR(stat_result.st_mode)
            else "file"
        )
        track_metadata = kind != "directory" or track_directory_metadata
        entries.append(
            ProcessingInventoryEntry(
                relative_path=relative_path,
                kind=kind,
                size=stat_result.st_size if track_metadata else 0,
                mtime_ns=stat_result.st_mtime_ns if track_metadata else 0,
                ctime_ns=stat_result.st_ctime_ns if track_metadata else 0,
            )
        )
    report_discovery_progress(
        progress,
        phase="inventory",
        detail=detail,
        completed=len(entries),
        total=len(entries),
    )
    return tuple(entries)


def _inventory_is_current(
    inventory: ProcessingInventory,
    *,
    source_root: Path,
    cancellation: OutputDiscoveryCancellation,
    progress: OutputDiscoveryProgressCallback | None,
    phase: DiscoveryPhase,
) -> bool:
    """Return whether every inventoried path retains its captured metadata.

    Returns ``False`` for a path that changed kind, size or ``mtime_ns``, one
    that now exists where the inventory recorded ``missing``, or one recorded
    as present that can no longer be stat'd. Under ``read_only_bounded``
    assurance a directory is checked for kind alone, because that mode records
    structural anchors rather than an exhaustive walk.

    ``ctime_ns`` is recorded but deliberately **not** compared (audit S3). It
    moves on any inode metadata change — ``chmod``, ``chown``, a hardlink, an
    ``rsync -a`` that preserves mtime — all routine on a shared HPC
    filesystem, and each one otherwise made the whole binding report "Changed
    on disk". ``size`` plus ``mtime_ns`` already covers every write the
    processing contract makes.
    """
    total = len(inventory.entries)
    for index, entry in enumerate(inventory.entries, start=1):
        cancellation.raise_if_cancelled()
        path = source_root / entry.relative_path
        try:
            stat_result = path.stat()
        except OSError:
            if entry.kind == "missing":
                continue
            return False
        if entry.kind == "missing":
            return False
        kind: InventoryEntryKind = (
            "directory"
            if stat_module.S_ISDIR(stat_result.st_mode)
            else "file"
        )
        if (
            inventory.assurance == "read_only_bounded"
            and entry.kind == "directory"
        ):
            if kind != "directory":
                return False
            continue
        if (
            kind != entry.kind
            or stat_result.st_size != entry.size
            or stat_result.st_mtime_ns != entry.mtime_ns
        ):
            return False
        if index % _PROGRESS_INTERVAL == 0:
            report_discovery_progress(
                progress,
                phase=phase,
                detail="Verifying processing inventory.",
                completed=index,
                total=total,
                cache_hit=inventory.cache_hit,
            )
    return True


def _inventory_fingerprint(
    entries: tuple[ProcessingInventoryEntry, ...],
    *,
    assurance: ProcessingInventoryAssurance = "exhaustive",
) -> str:
    digest = hashlib.sha256()
    digest.update(f"assurance:{assurance}\n".encode())
    for entry in entries:
        payload = (
            f"{entry.relative_path}\0{entry.kind}\0"
            f"{entry.size}\0{entry.mtime_ns}\0{entry.ctime_ns}\n"
        ).encode("utf-8")
        digest.update(payload)
    return f"sha256:{digest.hexdigest()}"


def _cached_identity_digest(state: RunState | None) -> str:
    """Return the cache-keying digest for a run, or ``""`` for a bundle.

    Replaces the retired ``evidence_fingerprint`` as the value that decides
    whether a persisted inventory still describes the same run. A bundle
    keys on ``""`` and is distinguished from a run by ``source_root``, which
    is compared alongside it.
    """
    return "" if state is None else state.identity.digest()


def _load_cached_inventory(
    cache_path: Path,
    *,
    source_root: Path,
    run_state: RunState | None,
) -> ProcessingInventory | None:
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            not isinstance(payload, dict)
            or payload.get("schema_version") != _CACHE_SCHEMA_VERSION
            or payload.get("source_root") != str(source_root.resolve())
            or payload.get("run_identity_digest")
            != _cached_identity_digest(run_state)
        ):
            return None
        raw_entries = payload.get("entries")
        if not isinstance(raw_entries, list):
            return None
        entries = tuple(
            ProcessingInventoryEntry(
                relative_path=str(raw["relative_path"]),
                kind=_entry_kind(raw["kind"]),
                size=int(raw["size"]),
                mtime_ns=int(raw["mtime_ns"]),
                ctime_ns=int(raw["ctime_ns"]),
            )
            for raw in raw_entries
            if isinstance(raw, dict)
        )
        if len(entries) != len(raw_entries):
            return None
        fingerprint = payload.get("fingerprint")
        if (
            not isinstance(fingerprint, str)
            or fingerprint != _inventory_fingerprint(
                entries,
                assurance="exhaustive",
            )
        ):
            return None
    except (OSError, ValueError, TypeError, json.JSONDecodeError, KeyError):
        return None
    return ProcessingInventory(
        entries=entries,
        fingerprint=fingerprint,
        cache_hit=True,
        assurance="exhaustive",
    )


def _entry_kind(value: object) -> InventoryEntryKind:
    if value == "file":
        return "file"
    if value == "directory":
        return "directory"
    if value == "missing":
        return "missing"
    raise ValueError(f"Unsupported inventory entry kind: {value!r}")


def _persist_inventory(
    cache_path: Path,
    *,
    source_root: Path,
    run_state: RunState | None,
    inventory: ProcessingInventory,
) -> None:
    """Atomically publish one external cache record."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": _CACHE_SCHEMA_VERSION,
        "source_root": str(source_root.resolve()),
        "run_identity_digest": _cached_identity_digest(run_state),
        "fingerprint": inventory.fingerprint,
        "entries": [asdict(entry) for entry in inventory.entries],
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=cache_path.parent,
            prefix=f".{cache_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_name = handle.name
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        Path(temp_name).replace(cache_path)
    finally:
        if temp_name is not None:
            Path(temp_name).unlink(missing_ok=True)
