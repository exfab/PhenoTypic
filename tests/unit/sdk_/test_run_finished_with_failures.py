"""``run_finished_with_failures``: the failed-run twin of rule 1 (#283 PA4, PA1 T1).

Every tree here is built by ``tests._output_layout.build_run_with_failures``
through the real publishers. Each small helper below is one call to a real
writer (the lifecycle writers, ``clear_machine_state``, the terminal-failure
journal, the image publisher) or an ``unlink``. The one hand-edit is
``write_marker``'s two invalid kinds: no writer produces an invalid aggregate
marker, so it can only be built by editing one the real publisher wrote.
None of them edits the failure journal by hand.
"""

from __future__ import annotations

import json
import subprocess

import pytest

from phenotypic.sdk_ import (
    aggregate_publication_marker_path,
    clear_verification_cache,
    excluded_store_names,
    master_measurements_parquet_path,
    measurements_parquet_path,
    resolve_processing_state_path,
    resolve_run_state,
    run_finished_with_failures,
)
from phenotypic.sdk_ import _run_state as run_state_module
from phenotypic.sdk_._run_state import accepted_finalization_digests
from tests._output_layout import (
    FIXTURE_DATASET,
    _fixture_measurements_frame,
    build_complete_run,
    build_run_with_failures,
    bump_metadata_snapshot_digest,
    bump_scientific_config_digest,
    publish_verified_image,
    record_terminal_failure,
    write_master,
    write_measurements_mirror,
    write_processing_state,
)


@pytest.fixture(autouse=True)
def _isolate_cache():
    """The verification cache is a module global; a leaked entry would let a
    test judge a tree another test built."""
    clear_verification_cache()
    yield
    clear_verification_cache()


def _state(out):
    return resolve_run_state(out, depth="deep")


# ---------------------------------------------------------------------------
# Small helpers: each one real writer, or an unlink
# ---------------------------------------------------------------------------


def read_config(out):
    payload = json.loads(
        resolve_processing_state_path(out).read_text(encoding="utf-8")
    )
    return payload["config"]


def _work_ids(out):
    return read_config(out)["work_ids"]


def hold_active_fence(out):
    """A SLURM generation's live fence: rule 2's liveness authority."""
    from phenotypic._cli._cli_slurm_lifecycle import initialize_slurm_lifecycle

    initialize_slurm_lifecycle(out, generation="gen-live", mode="full")


def publish_image_success_for(out, stem):
    """A ``--retry-failures`` relaunch that verified *stem*."""
    publish_verified_image(out, stem)


def append_retry_attempt_without_result(out, stem):
    """A ``--retry-failures`` relaunch killed mid-image: its ``started`` event.

    The only trace such an attempt leaves. The failure journal is append-only,
    so *stem*'s earlier failure row stays where it was.
    """
    from phenotypic._cli._cli_update_state import append_event
    from phenotypic.sdk_ import event_log_path

    append_event(
        event_log_path(out),
        FIXTURE_DATASET,
        f"{stem}.tif",
        "started",
        attempt_id=f"retry-{stem}",
        work_id=f"work-{stem}",
    )


def accept_and_fail(out, stem):
    """A rolling input accepts *stem*, and it fails terminally."""
    work_ids = _work_ids(out)
    work_ids[FIXTURE_DATASET][f"{stem}.tif"] = f"work-{stem}"
    write_processing_state(out, work_ids=work_ids)
    record_terminal_failure(out, stem)


def rewrite_mirror_rows(out):
    """A curation save: the GUI rewrites the mirror's rows in place."""
    frame = _fixture_measurements_frame(
        {FIXTURE_DATASET: {"a.tif": "work-a"}}
    )
    write_measurements_mirror(out, frame.with_columns(QC_Curated=True))


def write_marker(out, *, kind):
    """Leave an aggregate publication marker beside an all-failed run.

    ``valid``: the real publisher writes it while ``a`` is verified, over a
    real master and mirror; ``a``'s record is then unlinked, so its earlier
    journal row makes it ``failed`` again. The marker stays valid, and so the
    master it fences stays on disk.

    ``wrong_version`` and ``empty_outputs``: the same, then the deliverables
    are unlinked and the marker hand-edited -- **the one hand-edit here**, as
    no writer produces an invalid marker. With the deliverables gone, only the
    marker's presence is left for the verdict to refuse on.
    """
    from phenotypic._cli._cli_completion import publish_aggregate_snapshot
    from phenotypic.sdk_ import image_record_path

    publish_verified_image(out, "a")
    frame = _fixture_measurements_frame({FIXTURE_DATASET: {"a.tif": "work-a"}})
    write_master(out, frame)
    write_measurements_mirror(out, frame)
    publish_aggregate_snapshot(out, source_work_ids=["work-a"])
    image_record_path(out, FIXTURE_DATASET, "a").unlink()
    if kind == "valid":
        assert run_state_module._valid_aggregate_proof(out) is not None
        return
    for path in out.joinpath("deliverables").iterdir():
        if path.is_file():
            path.unlink()
    marker_path = aggregate_publication_marker_path(out)
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if kind == "wrong_version":
        marker["version"] = -1
    elif kind == "empty_outputs":
        marker["required_outputs"] = {}
    else:  # pragma: no cover - a typo in a parameter
        raise ValueError(kind)
    marker_path.write_text(json.dumps(marker), encoding="utf-8")
    assert run_state_module._valid_aggregate_proof(out) is None


def restart_and_fail_everything(out, *, clear_deliverables=False):
    """``--restart`` over a once-published tree, then every image fails.

    ``clear_machine_state`` is the restart's own clearing function: it removes
    ``.phenotypic/`` (records and marker included) except the append-only
    failure journal, and keeps ``deliverables/``.
    """
    import shutil

    from phenotypic._cli._cli_failure_tracker import read_terminal_failures
    from phenotypic.sdk_ import clear_machine_state, deliverables_dir

    work_ids = _work_ids(out)
    failed = {record.work_id for record in read_terminal_failures(out)}
    assert clear_machine_state(out)
    if clear_deliverables:
        shutil.rmtree(deliverables_dir(out))
    write_processing_state(out, work_ids=work_ids)
    for image in work_ids[FIXTURE_DATASET]:
        stem = image.removesuffix(".tif")
        if f"work-{stem}" not in failed:
            record_terminal_failure(out, stem)


def close_fence(out, *, how):
    """Close a SLURM generation's fence the way *how* closes it."""
    from phenotypic._cli._cli_slurm_lifecycle import (
        FENCE_CLOSED_BY_FINALIZER,
        cancel_generation,
        deactivate_generation,
        initialize_slurm_lifecycle,
        mark_generation_failed,
    )

    initialize_slurm_lifecycle(out, generation="gen-old", mode="full")
    if how == "finalizer":
        deactivate_generation(
            out, "gen-old", closed_by=FENCE_CLOSED_BY_FINALIZER
        )
    elif how == "cancelled":
        cancel_generation(
            out,
            "gen-old",
            run_command=lambda c, **k: subprocess.CompletedProcess(
                c, 0, "", ""
            ),
        )
    elif how == "finalizer_failed":
        mark_generation_failed(out, "gen-old", "finalizer failed")
    else:  # pragma: no cover - a typo in a parameter
        raise ValueError(how)


def continue_locally_all_failed(out):
    """A local continuation over the same inventory: it rewrites the run
    state and writes no fence (``phenotypicCLI.py:1152-1168``); every image
    is already journalled failed, so nothing else changes."""
    write_processing_state(out, work_ids=_work_ids(out))


def _explode(*args, **kwargs):
    raise AssertionError("the verdict must judge the caller's state")


# ---------------------------------------------------------------------------
# The verdict
# ---------------------------------------------------------------------------


def test_a_finished_run_with_failures_returns_n(tmp_path):
    out = build_run_with_failures(tmp_path)  # a verified, b failed
    assert run_finished_with_failures(_state(out), out) == 1


def test_a_live_run_returns_none(tmp_path):  # step 1
    out = build_run_with_failures(tmp_path)
    hold_active_fence(out)
    assert _state(out).completion == "active"
    assert run_finished_with_failures(_state(out), out) is None


def test_an_unresolved_image_beside_a_current_proof_returns_none(tmp_path):
    # step 2
    out = build_run_with_failures(tmp_path, unresolved_stems=("c",))
    assert run_finished_with_failures(_state(out), out) is None


def test_no_aggregate_proof_with_a_verified_image_returns_none(tmp_path):
    out = build_run_with_failures(tmp_path)
    aggregate_publication_marker_path(out).unlink()
    assert run_finished_with_failures(_state(out), out) is None


def test_a_retry_that_verified_one_image_returns_none(tmp_path):
    # source set (R2-I3)
    out = build_run_with_failures(tmp_path, failed_stems=("b", "c"))
    publish_image_success_for(out, "b")  # c still failed
    assert _state(out).completion == "failed"  # so step 1 does not kill it
    assert run_finished_with_failures(_state(out), out) is None


def test_a_killed_retry_that_verified_nothing_stays_confirmed(tmp_path):
    """R2-I2, N7. **Documentation only** (R3-M4): no writer leaves a
    verdict-relevant row for an attempt with no outcome, so this tree equals
    the base case and the test cannot fail. Not in the mutation table."""
    out = build_run_with_failures(tmp_path)
    append_retry_attempt_without_result(out, "b")  # the journal row stays
    assert run_finished_with_failures(_state(out), out) == 1


def test_a_killed_metadata_change_returns_none(tmp_path):
    # finalization digest
    out = build_run_with_failures(tmp_path)
    bump_metadata_snapshot_digest(out)
    assert run_finished_with_failures(_state(out), out) is None


def test_an_edited_pipeline_returns_none(tmp_path):  # scientific digest
    out = build_run_with_failures(tmp_path)
    bump_scientific_config_digest(out)
    assert run_finished_with_failures(_state(out), out) is None


def test_a_new_image_that_failed_returns_none(tmp_path):  # inventory digest
    out = build_run_with_failures(tmp_path)
    accept_and_fail(out, "c")
    assert run_finished_with_failures(_state(out), out) is None


def test_an_unprojectable_store_returns_none_and_is_named(tmp_path):  # R2-C1
    out = build_run_with_failures(tmp_path, unprojectable_stems=("c",))
    state = _state(out)
    assert run_finished_with_failures(state, out) is None
    assert excluded_store_names(state.images) == ("plate/c",)


def test_a_late_image_returns_none_and_names_no_store(tmp_path):
    # rolling input
    out = build_run_with_failures(tmp_path, late_stems=("c",))
    state = _state(out)
    assert run_finished_with_failures(state, out) is None
    assert excluded_store_names(state.images) == ()


def test_a_process_run_returns_none(tmp_path):  # N4
    out = build_run_with_failures(tmp_path, process_only_layer="gray")
    assert run_finished_with_failures(_state(out), out) is None
    # The tree above has a verified image and no aggregate proof, so step 3
    # already refuses it. A process run in which every image failed has
    # nothing for step 3 or step 4 to refuse -- no proof and no deliverable
    # is what a process run always leaves -- so only step 5 decides it.
    every = build_run_with_failures(
        tmp_path / "all", failed_stems=("a", "b"), process_only_layer="gray"
    )
    assert _state(every).completion == "failed"
    assert run_finished_with_failures(_state(every), every) is None


def test_a_curated_mirror_does_not_move_the_verdict(tmp_path):
    out = build_run_with_failures(tmp_path)
    rewrite_mirror_rows(out)
    assert run_finished_with_failures(_state(out), out) == 1


def test_an_all_failed_run_is_finished_with_failures(tmp_path):
    # D16, Review Focus 1
    out = build_run_with_failures(tmp_path, failed_stems=("a", "b"))
    assert run_finished_with_failures(_state(out), out) == 2


@pytest.mark.parametrize("marker", ["valid", "wrong_version", "empty_outputs"])
def test_an_all_failed_run_beside_any_marker_returns_none(tmp_path, marker):
    # R2-I2: the marker is tested by path
    out = build_run_with_failures(tmp_path, failed_stems=("a", "b"))
    write_marker(out, kind=marker)
    assert _state(out).diagnostics.verified == 0
    assert run_finished_with_failures(_state(out), out) is None


def test_an_all_failed_restart_beside_an_old_master_returns_none(tmp_path):
    # R2-I2: another generation
    out = build_run_with_failures(tmp_path)  # a once-published tree
    restart_and_fail_everything(out)  # clears .phenotypic/, keeps deliverables/
    assert master_measurements_parquet_path(out).exists()
    assert not aggregate_publication_marker_path(out).exists()
    assert run_finished_with_failures(_state(out), out) is None


def test_an_all_failed_restart_with_no_deliverables_is_confirmed(tmp_path):
    out = build_run_with_failures(tmp_path)
    restart_and_fail_everything(out, clear_deliverables=True)
    assert not measurements_parquet_path(out).exists()
    assert run_finished_with_failures(_state(out), out) == 2


@pytest.mark.parametrize("fence", ["finalizer", "cancelled", "finalizer_failed"])
def test_an_all_failed_run_ignores_any_fence(tmp_path, fence):  # R3-I1
    out = build_run_with_failures(tmp_path, failed_stems=("a", "b"))
    close_fence(out, how=fence)
    assert run_finished_with_failures(_state(out), out) == 2


def test_a_cancelled_slurm_generation_then_a_local_all_failed_run_is_confirmed(
    tmp_path,
):  # R3-I1
    out = build_run_with_failures(tmp_path, failed_stems=("a", "b"))
    close_fence(out, how="cancelled")  # an earlier SLURM generation, cancelled
    continue_locally_all_failed(out)  # a local continuation writes no fence
    assert run_finished_with_failures(_state(out), out) == 2


def test_an_all_failed_run_with_an_unresolved_image_returns_none(tmp_path):
    out = build_run_with_failures(
        tmp_path, failed_stems=("a",), unresolved_stems=("b",)
    )
    assert run_finished_with_failures(_state(out), out) is None


def test_the_verdict_reads_neither_state_nor_config(monkeypatch, tmp_path):
    # N1, I1
    out = build_run_with_failures(tmp_path)
    state = _state(out)
    monkeypatch.setattr(run_state_module, "resolve_run_state", _explode)
    monkeypatch.setattr(run_state_module, "_read_state_config", _explode)
    assert run_finished_with_failures(state, out) == 1


def test_resolve_fills_the_finalization_digests(tmp_path):
    out = build_run_with_failures(tmp_path)
    assert _state(out).finalization_digests == accepted_finalization_digests(
        read_config(out)
    )


def test_resolve_fills_the_process_only_layer(tmp_path):
    out = build_run_with_failures(tmp_path, process_only_layer="gray")
    assert _state(out).process_only_layer == "gray"
    assert _state(build_run_with_failures(tmp_path / "full")).process_only_layer is None


def test_rule_one_still_proves_a_complete_run(tmp_path):
    assert _state(build_complete_run(tmp_path)).completion == "complete"


def test_a_failed_state_with_no_images_returns_none_not_zero(tmp_path):
    """Review Minor 1 / probe P1: the verdict is "N, or ``None``", never ``0``.

    No real tree reaches it (``resolve_run_state`` reads ``failed`` only
    when an image's verdict is ``failed``), but the function is exported, and
    ``0`` is falsy, so an ``if n:`` caller would read a confirmed run as
    unconfirmed while an ``is not None`` caller reads it as confirmed.
    """
    import dataclasses

    out = build_run_with_failures(tmp_path, failed_stems=("a", "b"))
    state = _state(out)
    assert run_finished_with_failures(state, out) == 2  # the control
    empty = dataclasses.replace(state, images={})
    assert empty.completion == "failed"
    assert run_finished_with_failures(empty, out) is None
