"""
Structured failure tracking for PhenoTypic CLI processing.

Writes structured JSONL records to ``progress/failures.jsonl`` for both local
and SLURM execution modes.  Each line is a self-contained JSON object that can
be read by the live dashboard or post-hoc analysis tools.
"""

from __future__ import annotations

import contextlib
import json
import hashlib
import logging
import os
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, Iterator, List, Literal, NamedTuple, TYPE_CHECKING

from ._cli_file_locking import atomic_append, atomic_read, FileLockTimeout
from phenotypic.sdk_ import (
    CommitGuard,
    FAILURES_JSONL,
    is_zarr_store_name,
    publication_commit,
    read_image_record,
    source_image_stem,
    terminal_failures_jsonl_path,
)
from phenotypic.sdk_._digests import canonical_digest
from phenotypic.sdk_.constants_ import IO
from phenotypic.sdk_.typing_ import FailureSource

if TYPE_CHECKING:
    from ._cli_types import ExecutionConfig

logger = logging.getLogger(__name__)

TERMINAL_FAILURE_SCHEMA_VERSION = 1
WORK_ID_SCHEMA_VERSION = 1

#: ``failed_stage`` of a ``--mode measure`` re-measure's terminal record
#: (#281 P2 C11d, spec C3). Distinct from the staged engine's ``"stage3"``
#: measure stage, which is a forward run's.
MEASURE_FAILURE_STAGE = "measure"


@dataclass(frozen=True)
class TerminalFailureRecord:
    """Durable terminal outcome for one exact image computation."""

    version: int
    work_id: str
    dataset: str
    relative_image_path: str
    failed_stage: str
    exception_type: str
    exception_message: str
    attempt_id: str
    lifecycle_epoch: str
    timestamp: str
    traceback: str = ""
    slurm_job_id: str = ""


class PerImageScientificError(Exception):
    """Wrap an exception raised inside a per-image scientific boundary."""

    def __init__(self, stage: str, cause: Exception) -> None:
        super().__init__(str(cause))
        self.stage = stage
        self.cause = cause


class TerminalFailureJournalError(RuntimeError):
    """Raised when authoritative terminal-failure state cannot be read."""


def is_terminal_scientific_exception(exception: Exception) -> bool:
    """Return whether a caught scientific exception may be terminal."""
    if isinstance(exception, (MemoryError, TimeoutError)):
        return False
    torch_module = sys.modules.get("torch")
    cuda_module = getattr(torch_module, "cuda", None)
    oom_type = getattr(cuda_module, "OutOfMemoryError", None)
    return not (
        isinstance(oom_type, type) and isinstance(exception, oom_type)
    )


#: Launch-scoped memo for :func:`file_sha256` -- ``(pid, {stat key: digest})``,
#: or ``None`` when no launch is active. See :func:`launch_digest_cache`.
_LAUNCH_DIGESTS: tuple[int, dict[tuple, str]] | None = None


@contextlib.contextmanager
def launch_digest_cache() -> Iterator[None]:
    """Memoize unchanged file digests during ordinary SLURM submission.

    A forward launch derives every image's digest several times over -- the
    work ID during selection, the state/manifest pass, and again (twice) while
    writing the SLURM identity arrays -- and each derivation streams the whole
    file. On a 10,476-photo run of ~135 MB TIFFs that was ~4 TB of reads and
    ~10 h before the first worker was submitted. Inside this context
    :func:`file_sha256` returns the digest it already computed for a regular
    file whose ``(resolved path, st_dev, st_ino, st_size, st_mtime_ns,
    st_ctime_ns)`` is unchanged, so each image is read once per launch.

    Ordinary SLURM workers run in separate processes and stream the input
    bytes to check the submitted digest. The cache is bound to the process
    that opened it, so a forked child also ignores the memo. Local execution
    and staged GPU launches do not open this context. OME-Zarr directories
    are never memoized because no single stat covers a tree. Windows uses
    creation time for ``st_ctime_ns`` on supported Python versions, so the
    context leaves hashing uncached there. The outermost context owns the memo.

    **Limit.** File timestamps are coarse-grained (the kernel's coarse clock,
    ~1-10 ms), so a same-size rewrite inside the same tick as the hash it
    follows leaves every key field unchanged and the launch keeps the earlier
    digest. That needs an input edited *during* the launch, within
    milliseconds of being hashed; under SLURM the worker's own byte re-hash
    then fails the task ("Input changed after SLURM worklist creation")
    rather than processing it under a stale identity.
    """
    global _LAUNCH_DIGESTS
    if sys.platform == "win32":
        yield
        return
    if _LAUNCH_DIGESTS is not None and _LAUNCH_DIGESTS[0] == os.getpid():
        yield
        return
    _LAUNCH_DIGESTS = (os.getpid(), {})
    try:
        yield
    finally:
        _LAUNCH_DIGESTS = None


def _launch_digest_memo() -> dict[tuple, str] | None:
    """The active launch memo of *this* process, or ``None``."""
    active = _LAUNCH_DIGESTS
    if active is None or active[0] != os.getpid():
        return None
    return active[1]


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of *path* without retaining file contents.

    A ``*.ome.zarr`` input is a **directory**, so the streaming read raises
    ``IsADirectoryError``. A store is digested over its whole tree: every
    member's type, store-relative path, content length, and content, in sorted
    path order. Variable-length fields are length-framed so member bytes cannot
    forge the boundary before the next member.

    **Not the root ``zarr.json`` alone.** An earlier version did that, on the
    reasoning that the promote protocol writes the root last so it fingerprints
    completeness, and that it "changes whenever any published content does".
    The first half is true; the second is false, and verified so by execution.
    The root carries the schema version, the series map, the pyramid geometry,
    the metadata sections and the provenance journal -- none of which move when
    pixels do. Two stores whose images differ entirely produced one digest::

        pixels genuinely differ : True (mean 0.640 vs 0.500)
        shard bytes differ      : True
        root zarr.json identical: True
        file_sha256 differs     : False

    That silently breaks content-change detection for a store input: the
    digest feeds :func:`work_id_for_image` and the SLURM identity ledger, so
    an edited store would keep its work ID and continuation would reuse stale
    output. The flat-file path digests every pixel byte; the store path must
    not be weaker.

    The walk is also not the cost the earlier reasoning assumed. A store holds
    roughly a dozen files whose bytes are the same bytes an equivalent TIFF
    would carry, so digesting the tree reads about as much as digesting that
    TIFF -- plus a directory walk, which is what buys the guarantee.

    Paths are folded in alongside content so that moving a chunk between
    members, or renaming one, changes the digest. Sorting makes it independent
    of filesystem iteration order.

    A directory that is not a store still raises ``IsADirectoryError``. It has
    no meaningful content fingerprint, and inventing one would let a
    mis-specified ``--input`` produce a stable work ID for something that is
    not an image.

    A directory that merely *looks* like a store -- named ``*.ome.zarr`` with
    no root ``zarr.json`` -- is **not** refused here, and deliberately so: this
    function digests bytes, and ``_is_store_dir`` matches by name precisely so
    that no scan opens a store. Such a directory digests to whatever its
    members happen to be, so two empty store-shaped directories share the
    same domain-separated empty-tree digest. Nothing downstream is harmed by
    that, because the run never gets far enough to care: ``Image.imread``
    raises ``FileNotFoundError`` naming the missing ``zarr.json``, which is
    the loud later failure ``_is_store_dir``'s docstring promises. Pinned by
    ``test_a_store_shaped_directory_digests_and_fails_in_imread``.

    Args:
        path: An input image file, or a ``*.zarr`` store directory.

    Returns:
        The hex digest.

    Raises:
        IsADirectoryError: If *path* is a directory that is not an OME-Zarr
            store.
    """
    target = Path(path)
    memo = _launch_digest_memo()
    if memo is not None and not target.is_dir():
        st = target.stat()
        key = (
            os.fspath(target.resolve()),
            st.st_dev,
            st.st_ino,
            st.st_size,
            st.st_mtime_ns,
            st.st_ctime_ns,
        )
        cached = memo.get(key)
        if cached is None:
            cached = memo[key] = _stream_sha256(target)
        return cached
    return _stream_sha256(target)


def _stream_sha256(target: Path) -> str:
    """Uncached body of :func:`file_sha256`."""
    if target.is_dir():
        if not is_zarr_store_name(target):
            raise IsADirectoryError(
                f"{target} is a directory but not an OME-Zarr store; "
                f"it has no content fingerprint"
            )
        return store_tree_sha256(target, domain=_STORE_TREE_DOMAIN)

    digest = hashlib.sha256()
    _feed_file(digest, target)
    return digest.hexdigest()


#: Domain tag of :func:`file_sha256` over a store. Changing it changes every
#: store input's work id.
_STORE_TREE_DOMAIN = b"phenotypic-store-tree-v2\0"


def _feed_file(digest: Any, file_path: Path) -> None:
    """Stream one file into *digest* without retaining its contents."""
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)


def store_tree_sha256(
    store: Path,
    *,
    domain: bytes,
    skip: "Callable[[PurePosixPath], bool] | None" = None,
) -> str:
    """The length-framed tree digest :func:`file_sha256` takes of a store.

    Every member's type, store-relative path, content length and content, in
    sorted path order, after *domain*. *skip* leaves out each member, file or
    directory, whose store-relative path it accepts. It is asked of every
    member, so leaving out a subtree means accepting its root and everything
    below it. The in-place work id uses it to leave out the bytes an in-place
    run writes (#281 spec E7). A caller that skips anything passes its own
    *domain*, so the two digests never coincide.

    Args:
        store: A ``*.ome.zarr`` directory.
        domain: The domain-separation tag fed first.
        skip: Store-relative paths to leave out, or ``None``.

    Returns:
        The hex digest.

    Raises:
        OSError: On a symlink or a non-regular member.
    """
    digest = hashlib.sha256()
    members = sorted(
        store.rglob("*"),
        key=lambda p: p.relative_to(store).as_posix(),
    )
    digest.update(domain)
    for member in members:
        relative_path = PurePosixPath(member.relative_to(store).as_posix())
        if skip is not None and skip(relative_path):
            continue
        if member.is_symlink():
            raise OSError(f"OME-Zarr store contains a symlink: {member}")
        member_type = b"d" if member.is_dir() else b"f"
        if member_type == b"f" and not member.is_file():
            raise OSError(
                f"OME-Zarr store contains a non-regular member: {member}"
            )
        relative = relative_path.as_posix().encode("utf-8")
        digest.update(member_type)
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        if member_type == b"d":
            digest.update((0).to_bytes(8, "big"))
            continue
        digest.update(member.stat().st_size.to_bytes(8, "big"))
        _feed_file(digest, member)
    return digest.hexdigest()


#: Bumped when the semantics of a PROCESS-MODE EXPORTED LAYER change, so a
#: process run resumed across the upgrade re-derives its images instead of
#: reusing outputs that mean something different.
#:
#: Scope is deliberately narrow: this governs ``--mode process --layer <L>``
#: outputs ONLY. It is NOT the package version (that would invalidate
#: continuation on every patch release, breaking legitimate resume), and it is
#: NOT a general "output semantics" dial -- read broadly, that is what argues
#: for the base payload, which is wrong. See the placement note at the
#: insertion point below.
#:
#: 1 -> 2: ``--layer objmap`` now applies the post-detector op chain, so the
#:         export is the pipeline's objmap rather than the detector's raw
#:         output (spec 2026-09-15-nested-gpu-staging §8).
#: 2 -> 3: process-mode stores now carry the pipeline's per-image figures
#:         (spec 2026-09-22-figures-in-ome-zarr §3). Also invalidates in-flight
#:         ``tiff`` continuations -- deliberate; invalidating too much is safe.
#: 3 -> 4: a single-channel integer input is normalised to float32 [0, 1] at
#:         construction, so its ``--layer gray`` export changes dtype (uint8/16
#:         -> float32) and its ``detect_mat``/``objmap`` exports change values.
#:         RGB inputs are byte-identical; their continuations are invalidated
#:         too, which is safe.
#: 4 -> 5: process mode runs the pipeline's ``meas`` and writes its tables
#:         into each store's run folder (#281 spec E4). It used to ignore
#:         ``meas``, so a tree whose pipeline already had a grid embedder
#:         would otherwise resume onto stores that lack the tables it now
#:         writes.
#: 5 -> 6: copy exports bind embeddings to their exported pixels, and in-place
#:         runs verify the live level-0 binding before reusing an owned run.
PROCESS_LAYER_SEMANTICS_REVISION = 6

#: What decoding a camera-RAW input means. Revision 1 is implicit: before spec
#: 2026-09-24-cli-preflight §10.1, RAW suffixes were routed to skimage/Pillow,
#: which returned an 8-bit embedded preview. Revision 2 decodes the sensor data
#: through rawpy. Folded into the work id of RAW inputs ONLY, inside
#: :func:`compute_work_id` -- the one function both work-id producers call
#: (``work_id_for_image`` and the SLURM worker's ``_worker_work_identity``),
#: so they cannot disagree (review R3). Every other input's work id is
#: byte-identical to before, so non-RAW continuations are untouched.
RAW_DECODE_REVISION = 2


def processing_configuration_digest_from_values(
    *,
    image_type: str,
    nrows: int | None,
    ncols: int | None,
    bit_depth: int | None,
    detect_mode: str,
    process_only_layer: str | None,
    ext: str,
    process_format: str,
    include_dataset_column: bool,
    overlay_alpha: float,
    save_overlays: bool,
    drop_originals: bool = False,
    in_place: bool = False,
) -> str:
    """Hash explicit settings that affect one image's scientific outputs.

    *in_place* (``--mode process`` with ``--output`` equal to ``--input``,
    #281 spec E7) adds ``in_place: true`` to the process-only payload, so an
    in-place run never reuses a copy run's continuation. It is added only
    when true, so every copy run's digest is unchanged.
    """
    payload: dict[str, object] = {
        "image_type": image_type,
        "nrows": nrows,
        "ncols": ncols,
        "bit_depth": bit_depth,
        "detect_mode": detect_mode,
        "drop_originals": drop_originals,
    }
    if process_only_layer is not None:
        payload.update(
            {
                "process_only_layer": process_only_layer,
                "ext": ext,
                # Beside `ext` and NOT in the base payload: a full or measure
                # run has no process format, and folding it into the base
                # would change every existing run's digest and cold-start
                # every continuation in flight.
                "process_format": process_format,
                # Beside `process_format` and NOT in the base payload, for the
                # reason the comment above it already gives: the behaviour
                # change this tracks is scoped to `--mode process`, and a
                # base-payload placement would cold-start every in-flight
                # `full` and `measure` continuation for no correctness gain.
                #
                # The value names the layer, but note what that does NOT buy:
                # the revision is ONE integer, so a bump moves `gray:1` to
                # `gray:2` exactly as it moves `objmap:1` to `objmap:2`, and a
                # `--layer gray` continuation is invalidated by an `objmap`
                # semantics change. Only a per-layer revision would confine the
                # bump to the layer whose meaning changed; the layer prefix
                # here keeps the payload ready for that without claiming it.
                # Invalidating too much is safe, so this is a cost, not a bug.
                "layer_semantics": (
                    f"{process_only_layer}:{PROCESS_LAYER_SEMANTICS_REVISION}"
                ),
            }
        )
        if in_place:
            payload["in_place"] = True
    else:
        payload.update(
            {
                "include_dataset_column": include_dataset_column,
                "overlay_alpha": overlay_alpha,
                "save_overlays": save_overlays,
            }
        )
    return canonical_digest(payload)


def config_in_place(config: Any) -> bool:
    """Whether *config* describes an in-place process run (#281 spec E7).

    :attr:`~._cli_types.ExecutionConfig.in_place`, read with a ``False``
    default so a config double without the property hashes as a copy run.
    The one reading behind every work id's configuration and input digest.
    """
    return bool(getattr(config, "in_place", False))


def processing_configuration_digest(config: "ExecutionConfig") -> str:
    """Hash settings that affect per-image science or required artifacts."""
    return processing_configuration_digest_from_values(
        image_type=config.image_type,
        nrows=config.nrows,
        ncols=config.ncols,
        bit_depth=config.bit_depth,
        detect_mode=config.detect_mode,
        process_only_layer=config.process_only_layer,
        ext=config.ext,
        process_format=config.process_format,
        include_dataset_column=config.include_dataset_column,
        overlay_alpha=config.overlay_alpha,
        save_overlays=config.save_overlays,
        drop_originals=config.drop_originals,
        in_place=config_in_place(config),
    )


def input_sha256_for(image_path: Path, *, in_place: bool) -> str:
    """The input digest a work id carries: :func:`file_sha256`, or the in-place one.

    An in-place process run (#281 spec E7) writes into its own input, so its
    work id takes
    :func:`~phenotypic._cli._cli_process_in_place.in_place_input_digest`,
    which leaves out the bytes the run writes. Every producer of a work id's
    input digest calls this, so selection, the SLURM worklist and the SLURM
    worker cannot disagree.

    Args:
        image_path: The input image or store.
        in_place: Whether the run is an in-place process run.
    """
    if in_place:
        from ._cli_process_in_place import in_place_input_digest

        return in_place_input_digest(Path(image_path))
    return file_sha256(image_path)


def compute_work_id(
    *,
    dataset: str,
    relative_image_path: str,
    input_sha256: str,
    pipeline_fingerprint: str,
    processing_config_digest: str,
    mode: str,
    reference_digest: str | None = None,
) -> str:
    """Return the stable identity of one exact per-image computation.

    A camera-RAW input (by the suffix of ``relative_image_path``) also carries
    :data:`RAW_DECODE_REVISION`, so a run resumed across the RAW decoding fix
    re-derives those images instead of reusing outputs decoded the old way.
    ``reference_digest`` is the image's entry in the run's reference manifest
    (:func:`image_reference_digest`), ``None`` when the run reads no
    reference metadata.
    """
    payload: dict[str, Any] = {
        "schema_version": WORK_ID_SCHEMA_VERSION,
        "dataset": dataset,
        "relative_image_path": Path(relative_image_path).as_posix(),
        "input_sha256": input_sha256,
        "pipeline_fingerprint": pipeline_fingerprint,
        "processing_configuration_digest": processing_config_digest,
        "mode": mode,
    }
    if Path(relative_image_path).suffix.lower() in _RAW_SUFFIXES:
        payload["raw_decode_revision"] = RAW_DECODE_REVISION
    if reference_digest is not None:
        # Present only for pipelines that read reference metadata, so every
        # existing work-id is unchanged. Per image, not per table: editing one
        # plate's blank re-runs that plate's frames and nothing else.
        payload["reference_digest"] = reference_digest
    return canonical_digest(payload)


def image_reference_digest(
    output_dir: Path | None, dataset: str, image_path: Path, mode: str
) -> str | None:
    """The image's reference digest for its work-id, read from the run's manifest.

    The one reader both work-id producers share -- selection
    (:func:`work_id_for_image`) and the SLURM worker
    (``_cli_process_single._worker_work_identity``) -- so the two cannot
    disagree. Measure mode applies no operation and its runs never touch the
    manifest, so its work-ids never carry the digest.
    """
    if mode == "measure":
        return None
    from phenotypic.sdk_._io_constants import source_image_stem

    from ._cli_reference import reference_digest_for

    return reference_digest_for(
        output_dir, dataset, source_image_stem(Path(image_path))
    )


#: Lower-cased camera-RAW suffixes, from the one list the reader uses.
_RAW_SUFFIXES = frozenset(suffix.lower() for suffix in IO.RAW_FILE_EXTENSIONS)


def _normalized_input_relative_path(
    input_root: Path | None, image: Path
) -> Path:
    """Return a stable input-relative identity for a source image.

    ``Path.relative_to`` returns ``Path(".")`` when a direct OME-Zarr input is
    its own input root. A direct image must retain its filename identity, just
    like a flat-file input whose root takes the ``is_file`` branch.

    Args:
        input_root: Configured input file, directory, store, or ``None`` in a
            worker invoked without an input root.
        image: Source image path.

    Returns:
        A relative source path, falling back to the image name when the paths
        are unrelated or identify the same direct input.
    """
    source = Path(image)
    if input_root is None:
        return Path(source.name)
    root = Path(input_root)
    if root.is_file():
        return Path(source.name)
    try:
        relative = source.relative_to(root)
    except ValueError:
        return Path(source.name)
    return Path(source.name) if relative == Path(".") else relative


class WorkIdentity(NamedTuple):
    """An image's work-id, its input-relative path, and the reference digest in it.

    ``reference_digest`` is what a worker pins its reference context to
    (``_cli_reference.ReferencePin``), so the plan it applies is the plan its
    work-id names.
    """

    work_id: str
    relative_path: str
    reference_digest: str | None


def work_id_for_image(
    config: "ExecutionConfig", dataset: str, image_path: Path
) -> tuple[str, str]:
    """Return ``(work_id, normalized_relative_path)`` for an input image.

    A ``*.ome.zarr`` store is a directory, so ``--input`` naming one directly
    does not take the ``is_file`` branch. It falls through to ``relative_to``,
    which yields ``Path(".")`` when the two paths are the same -- see the
    degenerate-path recovery below.
    """
    identity = work_identity_for_image(config, dataset, image_path)
    return identity.work_id, identity.relative_path


def work_identity_for_image(
    config: "ExecutionConfig", dataset: str, image_path: Path
) -> WorkIdentity:
    """:func:`work_id_for_image`, keeping the reference digest it was computed from.

    A worker that applies the pipeline computes this once, before the apply,
    and uses it for the context pin and for its success or failure record:
    the manifest is rewritten by every forward startup, so recomputing after
    the apply could name a plan the apply never used (review F1).
    """
    relative_path = _normalized_input_relative_path(
        config.input_path, image_path
    )
    mode = (
        "measure"
        if config.measure_only
        else "process"
        if config.process_only_layer is not None
        else "full"
    )
    from ._cli_staged_resume import submitted_pipeline_digest

    pipeline_fingerprint = submitted_pipeline_digest(config) or file_sha256(config.pipeline_json)
    reference_digest = image_reference_digest(
        getattr(config, "output_dir", None), dataset, image_path, mode
    )
    return WorkIdentity(
        compute_work_id(
            dataset=dataset,
            relative_image_path=relative_path.as_posix(),
            input_sha256=input_sha256_for(
                image_path, in_place=config_in_place(config)
            ),
            pipeline_fingerprint=pipeline_fingerprint,
            processing_config_digest=processing_configuration_digest(config),
            mode=mode,
            reference_digest=reference_digest,
        ),
        relative_path.as_posix(),
        reference_digest,
    )


def append_terminal_failure(
    output_dir: Path,
    *,
    work_id: str,
    dataset: str,
    relative_image_path: str,
    failed_stage: str,
    exception: Exception,
    attempt_id: str,
    lifecycle_epoch: str,
    traceback: str = "",
    slurm_job_id: str = "",
    commit_guard: CommitGuard | None = None,
    measure_pass: Literal["local", "slurm"] | None = None,
) -> bool:
    """Durably append one terminal failure without an unlocked fallback.

    Args:
        measure_pass: The active measure pass that produced this failure.
            SLURM can recognize a successful republish by its epoch. Local
            measure keeps the earlier record's epoch, so an earlier success
            cannot supersede a failure caught by this invocation. A missing
            value retains the work-ID guard for forward work and legacy import.

    Returns:
        ``True`` only after the complete JSON line has been flushed and
        ``fsync``ed. A false return leaves the image pending.
    """
    if not is_terminal_scientific_exception(exception):
        return False
    from ._cli_completion import valid_image_success, valid_measure_image_record

    image_stem = source_image_stem(Path(relative_image_path))
    if measure_pass == "slurm" and valid_measure_image_record(
        output_dir,
        read_image_record(output_dir, dataset, image_stem),
        dataset=dataset,
        image_stem=image_stem,
        lifecycle_epoch=lifecycle_epoch,
    ):
        return False
    if measure_pass is None and valid_image_success(
        output_dir, dataset=dataset, image_stem=image_stem, work_id=work_id
    ):
        return False
    record = TerminalFailureRecord(
        version=TERMINAL_FAILURE_SCHEMA_VERSION,
        work_id=work_id,
        dataset=dataset,
        relative_image_path=Path(relative_image_path).as_posix(),
        failed_stage=failed_stage,
        exception_type=type(exception).__name__,
        exception_message=str(exception),
        attempt_id=attempt_id,
        lifecycle_epoch=lifecycle_epoch,
        timestamp=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        traceback=traceback,
        slurm_job_id=slurm_job_id,
    )
    line = json.dumps(
        asdict(record), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ) + "\n"
    try:
        atomic_append(
            terminal_failures_jsonl_path(output_dir),
            line,
            timeout=60.0,
            durable=True,
            repair_incomplete_line=True,
            commit_guard=commit_guard,
        )
    except (FileLockTimeout, OSError, ValueError):
        logger.error("Failed to commit terminal failure", exc_info=True)
        return False
    return True


def read_terminal_failures(output_dir: Path) -> List[TerminalFailureRecord]:
    """Read valid terminal records, ignoring malformed or incomplete lines."""
    path = terminal_failures_jsonl_path(output_dir)

    def _parse(content: str) -> List[TerminalFailureRecord]:
        records: List[TerminalFailureRecord] = []
        for line_number, raw_line in enumerate(content.splitlines(), 1):
            if not raw_line.strip():
                continue
            try:
                row = json.loads(raw_line)
                if not isinstance(row, dict):
                    raise TypeError("terminal record is not an object")
                normalized = {
                    field: row[field]
                    for field in (
                        "work_id",
                        "dataset",
                        "relative_image_path",
                        "failed_stage",
                        "exception_type",
                        "exception_message",
                        "attempt_id",
                        "lifecycle_epoch",
                        "timestamp",
                    )
                }
                normalized["version"] = row.get(
                    "version", row.get("schema_version")
                )
                normalized["traceback"] = row.get("traceback", "")
                normalized["slurm_job_id"] = row.get("slurm_job_id", "")
                record = TerminalFailureRecord(**normalized)
            except (json.JSONDecodeError, TypeError, KeyError):
                logger.warning(
                    "Ignoring malformed terminal-failure line %d in %s",
                    line_number,
                    path,
                )
                continue
            if record.version != TERMINAL_FAILURE_SCHEMA_VERSION:
                logger.warning(
                    "Ignoring unsupported terminal-failure schema %s in %s",
                    record.version,
                    path,
                )
                continue
            records.append(record)
        return records

    try:
        return atomic_read(path, _parse, timeout=60.0)
    except (FileLockTimeout, OSError) as exc:
        raise TerminalFailureJournalError(
            f"Cannot read authoritative terminal-failure journal: {path}"
        ) from exc


def terminal_failure_index(
    output_dir: Path,
) -> Dict[str, TerminalFailureRecord]:
    """Return the latest valid terminal record for each ``work_id``."""
    return {record.work_id: record for record in read_terminal_failures(output_dir)}


def terminal_failure_work_ids_under_epoch(
    output_dir: Path, epoch: str, *, stage: str | None = None
) -> set[str]:
    """Return the distinct work ids journalled as terminal failures under *epoch*.

    A SLURM worker records the generation it ran under in each row's
    ``lifecycle_epoch`` (``PHENOTYPIC_SLURM_GENERATION``, the fence's own
    generation), so this is the SLURM twin of "the failures this invocation
    recorded". Distinct work ids, so a retried image counts once. It is the
    one count behind both ``phenotypic-wait``'s ``_generation_failures`` and a
    SLURM measure finalizer's ``metrics.json`` (#281 P2 review I5, C11d),
    which is how a SLURM ``--mode measure`` resubmission's failures, keyed by
    measure work ids outside the forward inventory, are seen at all.

    Args:
        output_dir: Run output root.
        epoch: The generation to match against ``lifecycle_epoch``.
        stage: Only rows with this ``failed_stage`` when given, e.g.
            :data:`MEASURE_FAILURE_STAGE`; every stage when ``None``.

    Returns:
        The matching work ids.
    """
    return {
        record.work_id
        for record in read_terminal_failures(output_dir)
        if record.lifecycle_epoch == epoch
        and (stage is None or record.failed_stage == stage)
    }


def migrate_legacy_terminal_failures(
    output_dir: Path,
    *,
    valid_work_ids: set[str],
) -> int:
    """Durably import only fully identified legacy scientific failures.

    Ambiguous dashboard rows, scheduler-derived status, and the old
    ``DatasetState.failed`` projection are deliberately ignored.
    """
    from phenotypic.sdk_ import failures_jsonl_path, progress_dir

    sources = (
        failures_jsonl_path(output_dir),
        progress_dir(output_dir) / "stage2_terminal_failures.jsonl",
    )
    existing = set(terminal_failure_index(output_dir))
    migrated = 0
    excluded_types = {"MemoryError", "OutOfMemoryError", "TimeoutError"}
    excluded_terms = {
        "cancel",
        "preempt",
        "node_loss",
        "node loss",
        "timeout",
        "out_of_memory",
        "oom",
        "lock",
        "fence",
        "staging",
        "artifact",
        "publication",
        "aggregate",
        "finaliz",
        "missing_prereq",
    }
    for source in sources:
        try:
            content = atomic_read(source, lambda raw: raw, timeout=60.0)
        except (FileLockTimeout, OSError):
            continue
        for raw_line in content.splitlines():
            try:
                row = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            work_id = row.get("work_id")
            classification = row.get(
                "failure_classification", row.get("classification")
            )
            exception_type = row.get("exception_type", row.get("error_type"))
            trusted_boundary = bool(
                row.get("caught_per_image_exception") is True
                or row.get("failure_boundary") == "per_image_scientific"
            )
            diagnostic_text = " ".join(
                str(row.get(key, "")).lower()
                for key in (
                    "failed_stage",
                    "exception_type",
                    "exception_message",
                    "error_message",
                    "failure_source",
                )
            )
            if (
                not isinstance(work_id, str)
                or work_id not in valid_work_ids
                or work_id in existing
                or classification not in {"per_image_scientific", "scientific"}
                or exception_type in excluded_types
                or not trusted_boundary
                or any(term in diagnostic_text for term in excluded_terms)
            ):
                continue
            required = (
                "dataset",
                "relative_image_path",
                "failed_stage",
                "attempt_id",
                "lifecycle_epoch",
                "timestamp",
            )
            if any(not isinstance(row.get(key), str) for key in required):
                continue
            message = row.get("exception_message", row.get("error_message"))
            if not isinstance(message, str) or not isinstance(exception_type, str):
                continue
            exception_class = type(exception_type, (Exception,), {})
            if append_terminal_failure(
                output_dir,
                work_id=work_id,
                dataset=row["dataset"],
                relative_image_path=row["relative_image_path"],
                failed_stage=row["failed_stage"],
                exception=exception_class(message),
                attempt_id=row["attempt_id"],
                lifecycle_epoch=row["lifecycle_epoch"],
                traceback=str(row.get("traceback", "")),
                slurm_job_id=str(row.get("slurm_job_id", "")),
            ):
                existing.add(work_id)
                migrated += 1
    return migrated


def append_failure(
    progress_dir: Path,
    *,
    dataset: str,
    image: str,
    error_type: str,
    error_message: str,
    traceback: str = "",
    slurm_job_id: str = "",
    failure_source: FailureSource = "python",
    commit_guard: CommitGuard | None = None,
) -> None:
    """
    Atomically append a structured failure record to ``failures.jsonl``.

    Args:
        progress_dir: Directory containing ``failures.jsonl``.
        dataset: Dataset name.
        image: Image filename.
        error_type: Exception class name or SLURM failure category
            (e.g. ``"OUT_OF_MEMORY"``).
        error_message: Human-readable error summary.
        traceback: Full Python traceback string (empty for SLURM-detected failures).
        slurm_job_id: SLURM job ID including array index (e.g. ``"12345_42"``).
        failure_source: ``"python"`` for caught exceptions, ``"slurm"`` for
            failures detected via ``sacct``.
    """
    progress_dir.mkdir(parents=True, exist_ok=True)
    failures_path = progress_dir / FAILURES_JSONL

    record: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="milliseconds"),
        "dataset": dataset,
        "image": image,
        "error_type": error_type,
        "error_message": error_message,
        "traceback": traceback,
        "slurm_job_id": slurm_job_id,
        "failure_source": failure_source,
    }

    line = json.dumps(record, ensure_ascii=False) + "\n"

    # Use file-locked atomic append for thread/process safety, consistent
    # with how append_event() works for the event log.
    try:
        atomic_append(
            failures_path, line, timeout=10.0, commit_guard=commit_guard
        )
    except FileLockTimeout:
        # Fallback: best-effort direct append (still safe for single writes
        # on most POSIX systems).
        try:
            with publication_commit(commit_guard):
                with open(failures_path, "a", encoding="utf-8") as f:
                    f.write(line)
                    f.flush()
        except OSError as exc:
            logger.error("Failed to write failure record: %s", exc)


def categorize_failures(failures: List[Dict[str, Any]]) -> Dict[str, int]:
    """
    Group failures by ``error_type`` and return counts.

    Args:
        failures: Failure record dicts, one per ``failures.jsonl`` line.

    Returns:
        Mapping of error type to occurrence count, sorted descending by count.
    """
    counts = Counter(
        f.get("error_type") or f.get("exception_type") or "Unknown"
        for f in failures
    )
    return dict(counts.most_common())
