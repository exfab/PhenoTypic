"""Lazy column-name cache for the analysis sub-app's column-aware widgets.

The analysis page renders column-name parameters (``on``, ``groupby``,
``time_label``, …) as dropdowns populated from the live measurements
schema on disk. Reading the schema is cheap when going via the parquet
footer, but cheap-times-N becomes noticeable when filter/model stacks
rebuild on every keystroke. This cache reads a source again only when the
identity of a file it resolves to changes (path, inode, size, mtime or ctime
of the Parquet and of the selected text mirror), so subsequent calls are O(1).

Resolution order is parquet-first, then the text mirror: ``measurements.tsv``,
or an older run's ``measurements.csv`` when no TSV exists
(:meth:`~phenotypic.sdk_.BundleLayout.measurements_table_path`), read with the
delimiter its suffix implies. A missing file returns an empty list and the
GUI surfaces a tooltip; the page does not raise so the analysis sub-app stays
usable on partially-seeded output roots.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from phenotypic._gui._config import (
    MASTER_MEASUREMENTS_PARQUET,
    MEASUREMENTS_PARQUET,
)
from phenotypic.sdk_ import BundleLayout, deliverables_dir, read_delimited

if TYPE_CHECKING:
    from phenotypic.sdk_ import ColumnSource

logger = logging.getLogger(__name__)


#: ``source -> (parquet filename, has a text mirror)``. Resolution always
#: prefers the parquet footer; the text mirror is the no-pyarrow fallback,
#: resolved by :meth:`BundleLayout.measurements_table_path` (``.tsv``, then a
#: legacy ``.csv``).
#:
#: **The master has no text half since D8** -- ``master_measurements.csv`` is
#: not written any more, so naming it here would only make the schema cache
#: stat a path that never exists. The mirror keeps its fallback, and the
#: mirror is the file a human opens.
_FILES_BY_SOURCE: "dict[ColumnSource, tuple[str, bool]]" = {
    "measurements": (MEASUREMENTS_PARQUET, True),
    "master_measurements": (MASTER_MEASUREMENTS_PARQUET, False),
}
_FileIdentity = tuple[Path, int, int, int, int]


@dataclass
class MeasurementSchema:
    """Lazy cache of column-name lists keyed by source and file identities.

    Attributes:
        output_root: Path to the CLI output directory whose
            ``deliverables/`` subdirectory holds
            ``measurements.{parquet,tsv}`` (or an older run's
            ``measurements.csv``) and / or
            ``master_measurements.parquet`` (the master has no CSV half --
            see ``_FILES_BY_SOURCE`` above).
        _layout: The bundle topology every path resolves through. Set by
            :meth:`from_layout` to the caller's own layout, so a standalone
            bundle (``output_root`` is already the deliverables folder, and
            ``layout.output_root is None``) neither double-joins
            ``deliverables/`` nor claims an output root it does not have.
            ``None`` means a full run: ``__post_init__`` builds the layout
            once from ``output_root``.
    """

    output_root: Path
    _layout: BundleLayout | None = None
    _cache: dict[str, tuple[tuple[_FileIdentity | None, ...], list[str]]] = field(
        default_factory=dict
    )
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        if self._layout is None:
            self._layout = BundleLayout(
                deliverables_base=deliverables_dir(self.output_root),
                output_root=self.output_root,
            )

    @classmethod
    def from_layout(cls, layout: "BundleLayout") -> "MeasurementSchema":
        """Build a cache anchored on a resolved :class:`BundleLayout`.

        Resolves measurements from ``layout.deliverables_base`` directly, so a
        standalone deliverables bundle (``layout.output_root is None``) reads
        the column schema from inside the bundle rather than via
        ``deliverables_dir(output_root)`` (which would double-join).

        Args:
            layout: Resolved bundle topology.

        Returns:
            A :class:`MeasurementSchema` reading from the bundle's deliverables.
        """
        base = layout.deliverables_base
        return cls(
            output_root=layout.output_root if layout.output_root is not None else base,
            _layout=layout,
        )

    def columns_for(self, source: "ColumnSource | str") -> list[str]:
        """Return the column list for ``source``.

        Uses the parquet footer when available and falls back to a
        zero-row read of the text mirror (``.tsv``, else a legacy
        ``.csv``). Missing files return ``[]`` so the dropdown renders blank
        rather than crashing the page.

        Concurrency: the lock spans both the cache lookup AND the
        ``_read_columns`` call so concurrent readers serialize while a
        miss is materializing. Reads are footer-only (a few ms in
        practice) so the contention window is small.

        Args:
            source: ``"measurements"`` or ``"master_measurements"``.

        Returns:
            List of column names in file order. Empty when neither the
            parquet nor a text mirror exists.
        """
        source_str = str(source)
        # Cast through `Any`-compatible str lookup since the typed dict only
        # accepts `ColumnSource`; users can pass either form per the signature.
        files = _FILES_BY_SOURCE.get(source_str)  # type: ignore[arg-type]
        if files is None:
            logger.warning("Unknown column source %r; returning []", source_str)
            return []

        layout = self._layout
        assert layout is not None  # set by __post_init__
        parquet_path = layout.deliverables_base / files[0]
        with self._lock:
            text_path = layout.measurements_table_path() if files[1] else None
            # The selected path can change even when its timestamp predates
            # the previous mirror's (for example, when restoring a TSV).
            identity = (_file_identity(parquet_path), _file_identity(text_path))
            cached = self._cache.get(source_str)
            if cached is not None and cached[0] == identity:
                return cached[1]
            columns = _read_columns(parquet_path, text_path)
            self._cache[source_str] = (identity, columns)
            return columns

    def invalidate(self) -> None:
        """Drop every cached entry. Forces a fresh read on the next call."""
        with self._lock:
            self._cache.clear()


def _file_identity(path: Path | None) -> _FileIdentity | None:
    """Identify a selected file without reading its contents.

    Args:
        path: The file the cache would read, or ``None`` when the source has
            no text mirror.

    Returns:
        ``(path, inode, size, mtime_ns, ctime_ns)``, or ``None`` when *path*
        is ``None`` or does not exist. The path matters as much as the
        timestamps: a restored TSV can carry the cached CSV's exact mtime.
    """
    if path is None:
        return None
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return path, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _read_columns(parquet_path: Path, text_path: Path | None) -> list[str]:
    """Read the column list from parquet (preferred) or the text mirror.

    ``text_path`` is ``None`` for a source that has no text half -- the
    master, since D8. Otherwise it is a ``.tsv`` or ``.csv``, read with the
    delimiter its suffix implies.
    """
    if parquet_path.exists():
        try:
            return pl.scan_parquet(parquet_path).collect_schema().names()
        except Exception:  # noqa: BLE001
            logger.warning(
                "Failed to scan parquet %s; falling back to the text mirror",
                parquet_path,
                exc_info=True,
            )

    if text_path is not None and text_path.exists():
        try:
            return [str(name) for name in read_delimited(text_path, nrows=0).columns]
        except Exception:  # noqa: BLE001
            logger.warning(
                "Failed to read the header of %s",
                text_path,
                exc_info=True,
            )

    return []


__all__ = ["MeasurementSchema"]
