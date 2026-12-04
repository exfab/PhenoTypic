"""A SLURM ``--mode measure`` pass ends by its own leftovers (#282 U16, U18). Torch-free.

U16: a measure pass that leaves any forward-published manifest image neither
republished under its epoch nor journalled ends unfinished. The image keeps
its forward record, which verifies, so the run state alone reads complete;
the measure finalizer counts those images, names them in its log, and
closes its fence failed, so ``phenotypic-wait`` returns 5. Exit 0 means every
image really was re-measured and re-embedded.

U18: a measure step leaves a per-epoch measure-done marker after its table
rewrite. An image without one was not re-measured by this pass: the
controller resubmits it (U15), Stage 4 never takes it, and U16 counts it.

Every exit code here is read from the real fence, the real run state and
the real journal, through ``_run_finalize`` and ``wait_for_run``; only the
scheduler is replaced, by "nothing live".
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from phenotypic._cli import _cli_wait
from phenotypic._cli._cli_checkpoint_handler import _run_finalize
from phenotypic._cli._cli_slurm_lifecycle import FENCE_CLOSED_BY_FINALIZER
from phenotypic._cli._cli_staged_controller import _classify_stage4, _dead_stage3_indices
from phenotypic._cli._cli_staged_orchestration import LiveSlurmJobs, load_orchestration_state
from phenotypic._cli._cli_staged_resume import (
    measure_done_marker_exists,
    measure_done_marker_path,
)
from phenotypic.sdk_ import RunExitCode, progress_dir
from tests._tiny_run import (
    build_measure_epoch_tree,
    fence_of,
    journal_measure_failure,
)


def _forward_pipeline(out):
    """The forward run's own pipeline file: a same-pipeline measure (the C17 case)."""
    return out.parent / "tiny_run.pht-pipe.json"


def _finalize_and_wait(tree, monkeypatch) -> tuple[RunExitCode, list[str]]:
    """The finalizer, then ``phenotypic-wait`` over the real fence and run state."""
    _run_finalize(tree.out, progress_dir(tree.out), epoch=tree.epoch)
    monkeypatch.setattr(_cli_wait, "_live_jobs", lambda d: LiveSlurmJobs())
    monkeypatch.setattr(_cli_wait, "_ledgered_jobs", lambda d, g: LiveSlurmJobs())
    lines: list[str] = []
    code = _cli_wait.wait_for_run(tree.out, sleep=lambda s: None, echo=lines.append)
    return code, lines


def _assert_unfinished_close(tree) -> None:
    fence = fence_of(tree.out)
    assert fence["active"] is False and fence["closed_by"] == FENCE_CLOSED_BY_FINALIZER
    assert fence["terminal_status"] == "failed"
    assert load_orchestration_state(tree.out)["phase"] == "terminal_incomplete"


# ---------------------------------------------------------------------------
# U16: the three ways a pass leaves an image unfinished, each exit 5
# ---------------------------------------------------------------------------


def test_a_same_pipeline_stage4_stall_exits_5(tmp_path, finished_tiny_run, monkeypatch, caplog):
    """Deviation 1: Stage 4 republished image 0 and stalled on image 1 (U7)."""
    tree = build_measure_epoch_tree(tmp_path, finished_tiny_run, prior_pass=True,
                                    pipeline=_forward_pipeline(finished_tiny_run))
    tree.republish(0)
    retryable, _terminal = _classify_stage4(tree.config, tree.entries)
    assert [e.stem for e in retryable] == [tree.entries[1].stem]       # left by the stall
    with caplog.at_level(logging.WARNING):
        code, lines = _finalize_and_wait(tree, monkeypatch)
    assert code is RunExitCode.ENDED_UNPUBLISHED, lines
    _assert_unfinished_close(tree)
    # The finalizer names the image, and the waiter points at that log.
    assert any(tree.entries[1].image_name in r.getMessage() for r in caplog.records)
    assert not any(f"unfinished: ds/{tree.entries[0].image_name}" in r.getMessage()
                   for r in caplog.records)
    assert any("ended unfinished" in line and "1 image(s)" in line for line in lines), lines


@pytest.mark.parametrize("same_pipeline", [True, False], ids=["same-pipeline", "differing-pipeline"])
def test_dead_measure_steps_after_u15_gives_up_exit_5(tmp_path, finished_tiny_run, monkeypatch, same_pipeline):
    """Row 3 of C1: both measure steps died before writing anything, and U15's retries gave up.

    No marker (U18), so they are dead tasks for U15, and Stage 4 never takes
    them; once U15 stops resubmitting, the finalizer counts both.
    """
    kwargs = {"prior_pass": True, "pipeline": _forward_pipeline(finished_tiny_run)} if same_pipeline else {}
    tree = build_measure_epoch_tree(tmp_path, finished_tiny_run, measure=False, **kwargs)
    assert _dead_stage3_indices(tree.config, tree.entries) == [0, 1]
    retryable, terminal = _classify_stage4(tree.config, tree.entries)
    assert not retryable and len(terminal) == 2
    code, lines = _finalize_and_wait(tree, monkeypatch)
    assert code is RunExitCode.ENDED_UNPUBLISHED, lines
    _assert_unfinished_close(tree)


def test_a_differing_pipeline_stall_exits_5(tmp_path, finished_tiny_run, monkeypatch):
    """Exit 5 here no longer rests on the root having changed: the finalizer's count says so."""
    tree = build_measure_epoch_tree(tmp_path, finished_tiny_run)
    tree.republish(0)
    code, lines = _finalize_and_wait(tree, monkeypatch)
    assert code is RunExitCode.ENDED_UNPUBLISHED, lines
    _assert_unfinished_close(tree)


# ---------------------------------------------------------------------------
# The controls: every image republished is 0; a journalled one is 3
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("same_pipeline", [True, False], ids=["same-pipeline", "differing-pipeline"])
def test_every_image_republished_exits_0(tmp_path, finished_tiny_run, monkeypatch, same_pipeline):
    kwargs = {"prior_pass": True, "pipeline": _forward_pipeline(finished_tiny_run)} if same_pipeline else {}
    tree = build_measure_epoch_tree(tmp_path, finished_tiny_run, **kwargs)
    for index in range(len(tree.entries)):
        tree.republish(index)
    code, lines = _finalize_and_wait(tree, monkeypatch)
    assert code is RunExitCode.COMPLETE, lines
    fence = fence_of(tree.out)
    assert fence["closed_by"] == FENCE_CLOSED_BY_FINALIZER and not fence.get("terminal_status")
    assert load_orchestration_state(tree.out)["phase"] == "complete"


def test_a_journalled_image_and_a_republished_one_exit_3(tmp_path, finished_tiny_run, monkeypatch):
    """Image 1 failed in Stage 4 as U8 has it: journalled, then its record republished over what was carried."""
    tree = build_measure_epoch_tree(tmp_path, finished_tiny_run)
    tree.republish(0)
    journal_measure_failure(tree, image=1)
    tree.republish(1)
    code, lines = _finalize_and_wait(tree, monkeypatch)
    assert code is RunExitCode.COMPLETE_WITH_FAILURES, lines


@pytest.mark.parametrize("pass_kind", ["inline", "image_failure", "stage4"])
def test_local_measure_master_write_failure_exits_error(
    finished_tiny_run: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    pass_kind: str,
) -> None:
    """Required publication takes precedence over the image failure count."""
    from phenotypic import sdk_
    from phenotypic.sdk_ import (
        aggregate_publication_marker_path,
        master_measurements_parquet_path,
    )
    from tests._tiny_run import (
        break_store_for_measure,
        run_cli,
        with_stage4_dino_objects,
    )

    out = finished_tiny_run
    master = master_measurements_parquet_path(out)
    proof = aggregate_publication_marker_path(out)
    original = master.read_bytes(), proof.read_bytes()
    pipeline = None
    extra: tuple[str, ...] = ()
    if pass_kind == "stage4":
        request.getfixturevalue("stage4_cpu")
        pipeline = with_stage4_dino_objects(out.parent)
        extra = ("--embed-stage", "gpu")
    elif pass_kind == "image_failure":
        break_store_for_measure(out)

    write = sdk_.atomic_write_with_writer

    def refuse_master(target, writer, *args, **kwargs):
        if target == master:
            raise PermissionError("master is read-only")
        return write(target, writer, *args, **kwargs)

    monkeypatch.setattr(sdk_, "atomic_write_with_writer", refuse_master)
    result = run_cli(None, out, mode="measure", pipeline=pipeline, extra=extra)

    assert result.exit_code == RunExitCode.ERROR, result.output
    assert result.output.rstrip().splitlines()[-1] == (
        "Error: Measure finalization failed. Could not publish master measurements."
    )
    assert "PROCESSING COMPLETE" not in result.output
    assert (master.read_bytes(), proof.read_bytes()) == original


@pytest.mark.parametrize("mirror_suffix", ["tsv", "parquet"])
def test_local_measure_mirror_write_failure_cannot_publish_a_proof(
    finished_tiny_run: Path,
    monkeypatch: pytest.MonkeyPatch,
    mirror_suffix: str,
) -> None:
    """A prior mirror's bytes cannot stand in for this pass's deliverable."""
    from phenotypic._cli import _cli_output_manager
    from phenotypic.sdk_ import aggregate_publication_marker_path, deliverables_dir
    from tests._tiny_run import run_cli

    out = finished_tiny_run
    mirror = deliverables_dir(out) / f"measurements.{mirror_suffix}"
    proof = aggregate_publication_marker_path(out)
    original_mirror = mirror.read_bytes()
    original_proof_time = proof.stat().st_mtime_ns
    if mirror_suffix == "tsv":
        def fail_tsv(_frame, _path):
            raise PermissionError("mirror is read-only")

        monkeypatch.setattr(_cli_output_manager, "write_tsv", fail_tsv)
    else:
        write_parquet = _cli_output_manager.atomic_write_with_writer

        def fail_parquet(target, writer, *args, **kwargs):
            if target == mirror:
                raise PermissionError("mirror is read-only")
            return write_parquet(target, writer, *args, **kwargs)

        monkeypatch.setattr(_cli_output_manager, "atomic_write_with_writer", fail_parquet)

    result = run_cli(None, out, mode="measure")

    assert result.exit_code == RunExitCode.ERROR, result.output
    assert result.output.rstrip().splitlines()[-1] == (
        f"Error: Measure finalization failed. Could not publish {mirror.name}."
    )
    assert mirror.read_bytes() == original_mirror
    assert proof.stat().st_mtime_ns == original_proof_time


@pytest.mark.parametrize("slurm", [False, True], ids=["local", "scheduled"])
def test_stage4_measure_failure_supersedes_an_older_migrated_record(
    tmp_path, finished_tiny_run, monkeypatch, slurm
):
    from phenotypic._cli._cli_completion import valid_image_success
    from phenotypic._cli._cli_failure_tracker import MEASURE_FAILURE_STAGE, read_terminal_failures
    from phenotypic._cli._cli_output_manager import OutputManager
    from phenotypic._cli._cli_stage4_worker import _Stage4Context, _fail_image
    from phenotypic._cli._cli_staged_resume import measure_table_run
    from phenotypic.sdk_ import image_record_path
    from phenotypic.sdk_._image_record import PROVENANCE_MIGRATED

    tree = build_measure_epoch_tree(
        tmp_path, finished_tiny_run, prior_pass=True, pipeline=_forward_pipeline(finished_tiny_run)
    )
    entry = tree.entries[1]
    record_path = image_record_path(tree.out, entry.dataset, entry.stem)
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["provenance"] = PROVENANCE_MIGRATED
    record_path.write_text(json.dumps(record), encoding="utf-8")
    assert record["work_id"] != entry.work_id
    assert valid_image_success(tree.out, dataset=entry.dataset, image_stem=entry.stem, work_id=entry.work_id)

    epoch = tree.epoch if slurm else record["lifecycle_epoch"]
    ctx = _Stage4Context(
        output_dir=tree.out,
        output_manager=OutputManager.from_config(tree.out, ".tiff"),
        lifecycle_epoch=epoch,
        active_check=None,
        commit_guard=None,
        republish=True,
        pipeline_sha256=tree.sha,
        republish_epoch=tree.epoch if slurm else None,
    )
    run = measure_table_run(tree.store(1), tree.sha)
    assert run is not None
    assert _fail_image(ctx, entry, ValueError("non-finite embeddings"), run_id=run.run_id) == (
        "failed", "ValueError"
    )
    failures = read_terminal_failures(tree.out)
    assert [(row.work_id, row.failed_stage, row.lifecycle_epoch) for row in failures] == [
        (entry.work_id, MEASURE_FAILURE_STAGE, epoch)
    ]
    republished = json.loads(record_path.read_text(encoding="utf-8"))
    assert republished["lifecycle_epoch"] == epoch
    assert republished["work_id"] == record["work_id"]
    assert republished["provenance"] == PROVENANCE_MIGRATED

    if slurm:
        # A late worker must leave this pass's already verified publication alone.
        _fail_image(ctx, entry, ValueError("late worker"), run_id=run.run_id)
        assert read_terminal_failures(tree.out) == failures
        tree.republish(0)
        assert _classify_stage4(tree.config, tree.entries) == ([], [])
        code, lines = _finalize_and_wait(tree, monkeypatch)
        assert code is RunExitCode.COMPLETE_WITH_FAILURES, lines


def test_a_journalled_measure_step_failure_is_not_unfinished(tmp_path, finished_tiny_run, monkeypatch):
    """A measure step that failed before writing is journalled and never republished: a failure, not a leftover.

    Same pipeline, so its forward record still verifies and the run state
    reads complete: only the journal row stops U16 counting it, and the
    pass exits 3.
    """
    tree = build_measure_epoch_tree(tmp_path, finished_tiny_run, prior_pass=True,
                                    pipeline=_forward_pipeline(finished_tiny_run))
    tree.republish(0)
    entry = tree.entries[1]
    measure_done_marker_path(tree.out, tree.epoch, entry.dataset, entry.stem).unlink()
    journal_measure_failure(tree, image=1)
    code, lines = _finalize_and_wait(tree, monkeypatch)
    assert code is RunExitCode.COMPLETE_WITH_FAILURES, lines
    assert not fence_of(tree.out).get("terminal_status")


def test_an_image_with_no_forward_record_is_not_the_pass_s_to_count(tmp_path, finished_tiny_run, monkeypatch):
    """U16 counts forward-published images only: one the forward run never certified is its own state's."""
    from phenotypic.sdk_ import image_record_path

    tree = build_measure_epoch_tree(tmp_path, finished_tiny_run)
    tree.republish(0)
    entry = tree.entries[1]
    image_record_path(tree.out, entry.dataset, entry.stem).unlink()
    from phenotypic._cli._cli_staged_controller import unfinished_measure_entries

    assert unfinished_measure_entries(tree.out, tree.entries, pipeline_sha256=tree.sha,
                                      epoch=tree.epoch) == []


# ---------------------------------------------------------------------------
# U18: the measure-done marker
# ---------------------------------------------------------------------------


def test_a_step_killed_after_its_table_rewrite_is_re_measured(tmp_path, finished_tiny_run):
    """The core rewrote the table, and the step died before its marker: it is dead, and Stage 4 skips it.

    The same-pipeline case, where the run folder alone cannot tell (P6
    review I1); a real ``run_measure_step`` then writes the marker, and the
    image is Stage 4's.
    """
    from phenotypic._cli._cli_output_manager import OutputManager
    from phenotypic._cli._cli_process_single import process_single_store_measure_core
    from phenotypic._cli._cli_staged_slurm_worker import run_measure_step

    tree = build_measure_epoch_tree(tmp_path, finished_tiny_run, measure=False, prior_pass=True,
                                    pipeline=_forward_pipeline(finished_tiny_run))
    manager = OutputManager.from_config(tree.out, ".tiff", save_overlays=False, durable_writes=False)
    for entry in tree.entries:                       # the table rewrite, then the kill
        process_single_store_measure_core(
            pipeline_path=tree.pipeline, store_path=tree.store(tree.entries.index(entry)),
            output_dir=tree.out, dataset_name=entry.dataset, image_type="GridImage",
            output_manager=manager, defer_embeddings=True,
        )
    assert _dead_stage3_indices(tree.config, tree.entries) == [0, 1]
    retryable, terminal = _classify_stage4(tree.config, tree.entries)
    assert not retryable and len(terminal) == 2      # Stage 4 never takes an unmarked image

    run_measure_step(tree.pipeline, tree.out, "GridImage", tree.entries, 0, epoch=tree.epoch,
                     durable_writes=False)
    assert measure_done_marker_exists(tree.out, tree.epoch, tree.entries[0].dataset, tree.entries[0].stem)
    assert _dead_stage3_indices(tree.config, tree.entries) == [1]
    retryable, _terminal = _classify_stage4(tree.config, tree.entries)
    assert [e.stem for e in retryable] == [tree.entries[0].stem]


def test_a_marker_of_another_epoch_does_not_count(tmp_path, finished_tiny_run):
    tree = build_measure_epoch_tree(tmp_path, finished_tiny_run)
    entry = tree.entries[0]
    marker = measure_done_marker_path(tree.out, tree.epoch, entry.dataset, entry.stem)
    other = measure_done_marker_path(tree.out, "an-earlier-pass", entry.dataset, entry.stem)
    other.parent.mkdir(parents=True, exist_ok=True)
    marker.rename(other)
    assert _dead_stage3_indices(tree.config, tree.entries) == [0]


def test_the_marker_lives_under_progress_never_in_the_store(tmp_path, finished_tiny_run):
    tree = build_measure_epoch_tree(tmp_path, finished_tiny_run)
    entry = tree.entries[0]
    marker = measure_done_marker_path(tree.out, tree.epoch, entry.dataset, entry.stem)
    assert marker.is_file() and marker.is_relative_to(progress_dir(tree.out))
    assert not marker.is_relative_to(tree.store(0))


def test_a_new_measure_submission_clears_old_markers(tmp_path, finished_tiny_run):
    from phenotypic._cli._cli_staged_resume import clear_measure_done_markers

    tree = build_measure_epoch_tree(tmp_path, finished_tiny_run)
    entry = tree.entries[0]
    assert measure_done_marker_exists(tree.out, tree.epoch, entry.dataset, entry.stem)
    clear_measure_done_markers(tree.out)
    assert not measure_done_marker_exists(tree.out, tree.epoch, entry.dataset, entry.stem)

@pytest.mark.parametrize("failure_state", ["journal-refused", "journalled", "repaired"])
def test_interruption_between_failure_journal_and_fallback_record(
    tmp_path, finished_tiny_run, monkeypatch, failure_state
):
    from phenotypic._cli._cli_failure_tracker import read_terminal_failures
    from phenotypic._cli._cli_output_manager import OutputManager
    from phenotypic._cli._cli_stage4_worker import run_stage4
    from phenotypic._cli import _cli_stage4_worker

    tree = build_measure_epoch_tree(tmp_path, finished_tiny_run)
    tree.republish(0)
    entry = tree.entries[1]
    if failure_state == "journal-refused":
        from phenotypic._cli import _cli_failure_tracker

        def reject_append(*args, **kwargs):
            raise OSError("terminal journal unavailable")

        monkeypatch.setattr(_cli_failure_tracker, "atomic_append", reject_append)
    journal_measure_failure(tree, image=1)
    if failure_state == "journal-refused":
        assert not read_terminal_failures(tree.out)
    assert _classify_stage4(tree.config, tree.entries) == ([entry], [])
    if failure_state == "repaired":
        monkeypatch.setattr(_cli_stage4_worker, "_embed_backbone",
                            lambda *a, **k: pytest.fail("fallback ran inference"))
        outcome = run_stage4(
            tree.pipeline, tree.out, [entry], image_type="GridImage", num_workers=0,
            output_manager=OutputManager.from_config(tree.out, ".tiff"),
            epoch=tree.epoch, republish=True, republish_epoch=tree.epoch, pipeline_sha256=tree.sha,
        )
        assert outcome.failed == {entry.identity: "ValueError"}
        assert len(read_terminal_failures(tree.out)) == 1
        assert _classify_stage4(tree.config, tree.entries) == ([], [])
    code, lines = _finalize_and_wait(tree, monkeypatch)
    assert code == (RunExitCode.COMPLETE_WITH_FAILURES if failure_state == "repaired" else RunExitCode.ENDED_UNPUBLISHED), lines


# ---------------------------------------------------------------------------
# #282 PB5 / PB3 T3, blocker 2: the GUI reads a finished staged measure pass
# as the waiter does.
#
# The measure controller keeps the forward run's staged-completion marker and
# the measure finalizer writes none of its own, so the observer's staged
# evidence stayed `reconciling`, was returned before the inactive-fence
# branch, and turned terminal `failed` when the publication grace expired:
# `finished_run_outcome` was never asked. These trees are the waiter's own,
# finalized by the real `_run_finalize`; only the scheduler is faked.
# ---------------------------------------------------------------------------

#: The observer's publication grace in these tests, and a clock well past it.
_GRACE_SECONDS = 5.0


class _AllEnded:
    """A scheduler that reports every ledgered job ``COMPLETED``."""

    def query(self, job_ids):
        from phenotypic._gui.run_console._slurm_observer import SchedulerQueryResult

        return SchedulerQueryResult(states=dict.fromkeys(job_ids, "COMPLETED"))

    def find_by_comments(self, generation, tokens):
        from phenotypic._gui.run_console._slurm_observer import SchedulerCommentQueryResult

        return SchedulerCommentQueryResult(matches={})


def _gui_measure_pass(tmp_path, out, monkeypatch, **tree_kwargs):
    """Claim *out* for a GUI SLURM measure launch, then build its pass's tree.

    The real order: the GUI claims the finished forward run, then the
    submitter writes the pass's manifest, controller config and fence. The
    pass's epoch is a UUID, as ``new_orchestration_epoch`` mints one, since
    the observer binds the record to it.
    """
    from uuid import uuid4

    import tests._tiny_run as tiny_run
    from phenotypic._gui.shell._runs_registry import RunRegistry

    monkeypatch.setattr(tiny_run, "MEASURE_EPOCH", uuid4().hex)
    registry = RunRegistry()
    record = registry.allocate(
        mode="slurm", output_dir=out, rel_path=out.name, command_digest="measure",
        status="submitting", cli_mode="measure",
    )
    tree = build_measure_epoch_tree(tmp_path, out, **tree_kwargs)
    return registry, record, tree


def _observe_bound_gui_record(registry, record, tree, *, past_grace):
    """Bind the record to the pass's fence, ledger its ended jobs, and observe.

    One observation at t=10 s and, with *past_grace*, one more after the
    grace has run out, as the GUI's poll does.
    """
    from uuid import UUID

    from phenotypic._cli._cli_slurm_lifecycle import append_lifecycle_entry
    from phenotypic._gui.run_console._slurm_observer import SlurmLifecycleObserver

    for token, job_id, role in (("stage3-0", "7101", "stage3"), ("finalizer", "7102", "finalizer")):
        append_lifecycle_entry(tree.out, generation=tree.epoch, token=token, role=role,
                               status="submitted", job_id=job_id)
    now = [10.0]
    observer = SlurmLifecycleObserver(
        registry, _AllEnded(), reconciliation_grace_seconds=_GRACE_SECONDS,
        monotonic=lambda: now[0],
    )
    observer.bind_generation(run_id=record.run_id, record_generation=record.generation,
                             scheduler_generation=UUID(tree.epoch))
    observer.observe_once()
    if past_grace:
        now[0] += 10 * _GRACE_SECONDS
        observer.observe_once()
    return registry.get(record.run_id)


@pytest.mark.parametrize("same_pipeline", [True, False], ids=["same-pipeline", "differing-pipeline"])
def test_the_gui_reads_a_clean_staged_measure_pass_complete(tmp_path, finished_tiny_run, monkeypatch,
                                                            same_pipeline):
    kwargs = {"prior_pass": True, "pipeline": _forward_pipeline(finished_tiny_run)} if same_pipeline else {}
    registry, record, tree = _gui_measure_pass(tmp_path, finished_tiny_run, monkeypatch, **kwargs)
    for index in range(len(tree.entries)):          # as test_every_image_republished_exits_0
        tree.republish(index)
    code, lines = _finalize_and_wait(tree, monkeypatch)
    assert code is RunExitCode.COMPLETE, lines

    got = _observe_bound_gui_record(registry, record, tree, past_grace=True)

    assert (got.status, got.failed_images) == ("complete", None)   # `failed` before the fix
    assert got.status_detail == "measure pass complete"


def test_the_gui_reads_a_staged_pass_with_journalled_failures_with_the_pass_wording(
    tmp_path, finished_tiny_run, monkeypatch
):
    registry, record, tree = _gui_measure_pass(tmp_path, finished_tiny_run, monkeypatch)
    tree.republish(0)                                # as test_a_journalled_image_and_a_republished_one_exit_3
    journal_measure_failure(tree, image=1)
    tree.republish(1)
    code, lines = _finalize_and_wait(tree, monkeypatch)
    assert code is RunExitCode.COMPLETE_WITH_FAILURES, lines

    got = _observe_bound_gui_record(registry, record, tree, past_grace=True)

    assert (got.status, got.failed_images) == ("complete_with_failures", 1)
    assert got.status_detail.startswith("1 images failed to re-measure")


def test_the_gui_reads_an_unfinished_staged_pass_failed_with_its_reason(
    tmp_path, finished_tiny_run, monkeypatch
):
    """U16 on a real staged tree: `failed`, terminal, the finalizer's own line (D13)."""
    from phenotypic._cli._cli_staged_controller import unfinished_measure_line

    registry, record, tree = _gui_measure_pass(tmp_path, finished_tiny_run, monkeypatch)
    tree.republish(0)                                # as test_a_differing_pipeline_stall_exits_5
    code, lines = _finalize_and_wait(tree, monkeypatch)
    assert code is RunExitCode.ENDED_UNPUBLISHED, lines

    got = _observe_bound_gui_record(registry, record, tree, past_grace=False)

    assert got.status == "failed" and got.terminal_at is not None
    assert got.status_detail == fence_of(tree.out)["terminal_error"] == unfinished_measure_line(1)
