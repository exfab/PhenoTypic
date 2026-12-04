"""``phenotypic-wait``: the read-only SLURM run waiter (#281 spec C3, P2 T2).

The decision is a pure function (:func:`decide_wait_outcome`) so its table is
pinned without a scheduler. The loop (:func:`wait_for_run`) is driven through
the module-level seams ``_run_snapshot``/``_live_jobs``/``_fence_generation``/
``_published``/``_cancelled``/``_generation_failures``/``_is_process_run``, and
the seams themselves are pinned against real lifecycle files written by the
real lifecycle writers.

The P2 review fixes (Task 2b, C11b) are pinned by tests that name the review
finding they would have caught: I1, I5, F1, F2, M3, M4, M5, M6.
"""

from __future__ import annotations

import json
import sys

import pytest
from click.testing import CliRunner

from phenotypic._cli import (
    _cli_slurm_lifecycle,
    _cli_staged_orchestration,
    _cli_wait,
)
from phenotypic._cli._cli_slurm_lifecycle import (
    FENCE_CLOSED_BY_FINALIZER,
    SchedulerQueryUnavailable,
    append_lifecycle_entry,
    cancel_generation,
    deactivate_generation,
    initialize_slurm_lifecycle,
    load_slurm_lifecycle,
    mark_generation_failed,
)
from phenotypic._cli._cli_staged_orchestration import LiveSlurmJobs
from phenotypic._cli._cli_wait import (
    RunSnapshot,
    decide_wait_outcome,
    main,
    wait_for_run,
)
from phenotypic.sdk_ import (
    RunExitCode,
    aggregate_publication_marker_path,
    run_completion_marker_path,
)

NONE = LiveSlurmJobs()
LIVE = LiveSlurmJobs(live=("123",))


@pytest.fixture(autouse=True)
def _fresh_inactive_job_memo():
    # The memo is per waiter process; each test is its own waiter.
    _cli_wait._INACTIVE_JOBS.clear()
    yield
    _cli_wait._INACTIVE_JOBS.clear()


@pytest.fixture
def ledgered_jobs_ended(monkeypatch):
    """Every ledgered job has ended in SLURM (U15/D4).

    Once a run ends the waiter drains its generation's ledger, which asks
    the scheduler even after the fence closed; a test whose submission is
    over says so here rather than reach the real ``squeue``.
    """
    monkeypatch.setattr(
        _cli_staged_orchestration, "scheduler_job_is_active", lambda job: False
    )


def _snapshot_seam(completion):
    """A ``_run_snapshot`` stand-in reading *completion*, all images resolved."""
    return lambda d: RunSnapshot(completion)


# ---------------------------------------------------------------------------
# The decision table
# ---------------------------------------------------------------------------


def test_a_live_job_keeps_waiting_even_when_complete():
    # a measure resubmission over a completed run: the old proof is still current
    assert (
        decide_wait_outcome(
            "complete", LIVE, published=False, process_run=False
        )
        is None
    )


def test_a_live_job_keeps_waiting_even_when_published():
    assert (
        decide_wait_outcome(
            "complete", LIVE, published=True, process_run=False
        )
        is None
    )


def test_unqueryable_scheduler_keeps_waiting():
    assert (
        decide_wait_outcome(
            "active",
            LiveSlurmJobs(unresolved=("phenotypic:g:t",)),
            published=False,
            process_run=False,
        )
        is None
    )


def test_an_unverified_job_keeps_waiting():
    assert (
        decide_wait_outcome(
            "failed",
            LiveSlurmJobs(unverified=("77",)),
            published=True,
            process_run=False,
        )
        is None
    )


def test_complete_and_published_is_0():
    assert (
        decide_wait_outcome(
            "complete", NONE, published=True, process_run=False
        )
        is RunExitCode.COMPLETE
    )


def test_failed_and_published_is_3():
    assert (
        decide_wait_outcome(
            "failed",
            NONE,
            published=True,
            process_run=False,
            finished_with_failures=1,
        )
        is RunExitCode.COMPLETE_WITH_FAILURES
    )


def test_a_stale_proof_with_a_dead_finalizer_is_5():
    assert (
        decide_wait_outcome("failed", NONE, published=False, process_run=False)
        is RunExitCode.ENDED_UNPUBLISHED
    )


def test_complete_but_unpublished_is_5():
    assert (
        decide_wait_outcome(
            "complete", NONE, published=False, process_run=False
        )
        is RunExitCode.ENDED_UNPUBLISHED
    )


def test_a_process_run_with_one_failure_is_3():
    assert (
        decide_wait_outcome("failed", NONE, published=False, process_run=True)
        is RunExitCode.COMPLETE_WITH_FAILURES
    )


def test_a_process_run_complete_but_unpublished_is_still_5():
    # The process carve-out is for `failed` only: a process run that reads
    # `complete` has a run proof, and this submission must have published it.
    assert (
        decide_wait_outcome(
            "complete", NONE, published=False, process_run=True
        )
        is RunExitCode.ENDED_UNPUBLISHED
    )


def test_dead_finalizer_with_active_fence_ends_unpublished():
    # Review Focus 4: the fence still says active, but no job is alive
    assert (
        decide_wait_outcome("active", NONE, published=False, process_run=False)
        is RunExitCode.ENDED_UNPUBLISHED
    )


@pytest.mark.parametrize("completion", ["active", "incomplete"])
def test_neither_complete_nor_failed_is_5_even_when_published(completion):
    assert (
        decide_wait_outcome(completion, NONE, published=True, process_run=True)
        is RunExitCode.ENDED_UNPUBLISHED
    )


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


def _patch_seams(
    monkeypatch,
    *,
    completion,
    jobs,
    generations=("g",),
    published=None,
    process_run=False,
):
    def _as_snapshot(value):
        return value if isinstance(value, RunSnapshot) else RunSnapshot(value)

    completions = iter(completion) if isinstance(completion, list) else None
    monkeypatch.setattr(
        _cli_wait,
        "_run_snapshot",
        (lambda d: _as_snapshot(next(completions)))
        if completions
        else (lambda d: _as_snapshot(completion)),
    )
    job_iter = iter(jobs)
    monkeypatch.setattr(_cli_wait, "_live_jobs", lambda d: next(job_iter))
    generation_iter = iter(generations)
    monkeypatch.setattr(
        _cli_wait, "_fence_generation", lambda d: next(generation_iter)
    )
    if published is not None:
        monkeypatch.setattr(_cli_wait, "_published", published)
    monkeypatch.setattr(_cli_wait, "_is_process_run", lambda d: process_run)
    monkeypatch.setattr(_cli_wait, "_cancelled", lambda d, g: False)
    monkeypatch.setattr(_cli_wait, "_generation_failures", lambda d, g: 0)


def test_measure_resubmission_waits_then_binds_to_its_own_generation(
    monkeypatch, tmp_path
):
    jobs = iter([LIVE, LIVE, NONE])
    monkeypatch.setattr(_cli_wait, "_run_snapshot", _snapshot_seam("complete"))
    monkeypatch.setattr(_cli_wait, "_live_jobs", lambda d: next(jobs))
    generations = iter(["g-measure", "g-later"])
    monkeypatch.setattr(
        _cli_wait, "_fence_generation", lambda d: next(generations)
    )
    seen = []
    monkeypatch.setattr(
        _cli_wait, "_published", lambda d, g: seen.append(g) or True
    )
    monkeypatch.setattr(_cli_wait, "_is_process_run", lambda d: False)
    sleeps = []
    assert (
        wait_for_run(
            tmp_path, poll_seconds=5, sleep=sleeps.append, echo=lambda *_: None
        )
        is RunExitCode.COMPLETE
    )
    assert sleeps == [5, 5] and set(seen) == {
        "g-measure"
    }  # read once, at the first poll


def test_jobs_are_read_before_completion_each_poll(monkeypatch, tmp_path):
    # A finalizer that ends between the two reads must not be judged on the
    # completion it saw before it published: liveness is read first.
    order = []
    monkeypatch.setattr(
        _cli_wait, "_live_jobs", lambda d: order.append("jobs") or NONE
    )
    monkeypatch.setattr(
        _cli_wait,
        "_run_snapshot",
        lambda d: order.append("completion") or RunSnapshot("complete"),
    )
    monkeypatch.setattr(
        _cli_wait, "_fence_generation", lambda d: order.append("fence") or "g"
    )
    monkeypatch.setattr(
        _cli_wait, "_published", lambda d, g: order.append("published") or True
    )
    monkeypatch.setattr(_cli_wait, "_is_process_run", lambda d: False)
    assert (
        wait_for_run(tmp_path, sleep=lambda s: None, echo=lambda *_: None)
        is RunExitCode.COMPLETE
    )
    assert order[:3] == ["fence", "jobs", "completion"]


def test_each_poll_prints_one_line_naming_completion_jobs_and_elapsed(
    monkeypatch, tmp_path
):
    _patch_seams(
        monkeypatch,
        completion="active",
        jobs=[
            LiveSlurmJobs(live=("123",), unresolved=("phenotypic:g:t",)),
            NONE,
        ],
        published=lambda d, g: False,
    )
    lines = []
    clock = iter([0.0, 0.0, 60.0])
    result = wait_for_run(
        tmp_path,
        poll_seconds=60,
        sleep=lambda s: None,
        clock=lambda: next(clock),
        echo=lines.append,
    )
    assert result is RunExitCode.ENDED_UNPUBLISHED
    poll_lines = [
        line for line in lines if line.startswith("phenotypic-wait: poll")
    ]
    assert len(poll_lines) == 2
    assert "completion=active" in poll_lines[0]
    assert "123" in poll_lines[0] and "phenotypic:g:t" in poll_lines[0]
    assert "elapsed=0s" in poll_lines[0] and "elapsed=60s" in poll_lines[1]
    assert any("could not be queried" in line for line in lines)


def test_timeout_returns_6_and_cancels_nothing(monkeypatch, tmp_path):
    cancelled = []
    monkeypatch.setattr(
        _cli_slurm_lifecycle,
        "cancel_generation",
        lambda *a, **k: cancelled.append(a),
    )
    clock = iter([0.0, 10.0, 20.0])
    monkeypatch.setattr(_cli_wait, "_run_snapshot", _snapshot_seam("active"))
    monkeypatch.setattr(_cli_wait, "_live_jobs", lambda d: LIVE)
    monkeypatch.setattr(_cli_wait, "_fence_generation", lambda d: "g")
    assert (
        wait_for_run(
            tmp_path,
            poll_seconds=10,
            timeout_seconds=15,
            clock=lambda: next(clock),
            sleep=lambda s: None,
            echo=lambda *_: None,
        )
        is RunExitCode.WAIT_TIMEOUT
    )
    assert cancelled == []


def test_the_last_sleep_never_overshoots_the_timeout(monkeypatch, tmp_path):
    monkeypatch.setattr(_cli_wait, "_run_snapshot", _snapshot_seam("active"))
    monkeypatch.setattr(_cli_wait, "_live_jobs", lambda d: LIVE)
    monkeypatch.setattr(_cli_wait, "_fence_generation", lambda d: "g")
    clock = iter([0.0, 0.0, 50.0, 70.0])
    sleeps = []
    assert (
        wait_for_run(
            tmp_path,
            poll_seconds=50,
            timeout_seconds=70,
            clock=lambda: next(clock),
            sleep=sleeps.append,
            echo=lambda *_: None,
        )
        is RunExitCode.WAIT_TIMEOUT
    )
    assert sleeps == [50, 20]


# ---------------------------------------------------------------------------
# The seams, against real lifecycle files
# ---------------------------------------------------------------------------


def test_an_intent_only_ledger_row_keeps_waiting(monkeypatch, tmp_path):
    initialize_slurm_lifecycle(tmp_path, generation="g", mode="full")
    append_lifecycle_entry(
        tmp_path, generation="g", token="t", role="finalizer", status="intent"
    )
    monkeypatch.setattr(
        _cli_staged_orchestration,
        "query_scheduler_comments",
        lambda **_: (_ for _ in ()).throw(SchedulerQueryUnavailable("down")),
    )
    assert (
        decide_wait_outcome(
            "active",
            _cli_wait._live_jobs(tmp_path),
            published=False,
            process_run=False,
        )
        is None
    )


def test_fence_generation_is_none_without_a_fence(tmp_path):
    assert _cli_wait._fence_generation(tmp_path) is None
    initialize_slurm_lifecycle(tmp_path, generation="g1", mode="full")
    assert _cli_wait._fence_generation(tmp_path) == "g1"


def test_a_fence_closed_by_its_finalizer_is_published(tmp_path):
    initialize_slurm_lifecycle(tmp_path, generation="g", mode="full")
    assert not _cli_wait._published(tmp_path, "g")
    deactivate_generation(tmp_path, "g", closed_by=FENCE_CLOSED_BY_FINALIZER)
    assert _cli_wait._published(tmp_path, "g")


def test_a_fence_closed_without_a_reason_is_not_published(tmp_path):
    # Every cancel path closes the fence with no `closed_by`.
    initialize_slurm_lifecycle(tmp_path, generation="g", mode="full")
    deactivate_generation(tmp_path, "g")
    assert not _cli_wait._published(tmp_path, "g")


def test_a_fence_marked_failed_is_not_published(tmp_path):
    initialize_slurm_lifecycle(tmp_path, generation="g", mode="full")
    mark_generation_failed(tmp_path, "g", "boom")
    assert not _cli_wait._published(tmp_path, "g")


def test_a_closed_fence_of_another_generation_is_not_published(tmp_path):
    initialize_slurm_lifecycle(tmp_path, generation="g-old", mode="full")
    deactivate_generation(
        tmp_path, "g-old", closed_by=FENCE_CLOSED_BY_FINALIZER
    )
    assert not _cli_wait._published(tmp_path, "g-new")


def test_a_run_proof_from_this_generation_is_published(tmp_path):
    initialize_slurm_lifecycle(tmp_path, generation="g", mode="full")
    marker = run_completion_marker_path(tmp_path)
    marker.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "complete",
        "finalizer_succeeded": True,
        "execution_epoch": "g-other",
    }
    marker.write_text(json.dumps(payload), encoding="utf-8")
    assert not _cli_wait._published(tmp_path, "g")
    payload["execution_epoch"] = "g"
    marker.write_text(json.dumps(payload), encoding="utf-8")
    assert _cli_wait._published(tmp_path, "g")


def test_with_no_fence_at_the_first_poll_the_run_state_decides(tmp_path):
    # The run before it was local: there is no submission to bind to.
    assert _cli_wait._published(tmp_path, None)


def _aggregate_proof(out):
    return json.loads(
        aggregate_publication_marker_path(out).read_text(encoding="utf-8")
    )


def _resubmit(out, generation, *, finalizer_job="999"):
    """Fence *out* for a new SLURM generation whose finalizer job is ledgered."""
    initialize_slurm_lifecycle(out, generation=generation, mode="measure")
    append_lifecycle_entry(
        out,
        generation=generation,
        token="fin",
        role="finalizer",
        status="intent",
    )
    append_lifecycle_entry(
        out,
        generation=generation,
        token="fin",
        role="finalizer",
        status="submitted",
        job_id=finalizer_job,
    )


def test_an_aggregate_proof_stamped_with_this_generation_is_published(
    finished_tiny_run,
):
    from phenotypic._cli._cli_output_manager import aggregate_measurements

    out = finished_tiny_run
    _resubmit(out, "g")
    assert not _cli_wait._published(out, "g")
    aggregate_measurements(
        output_dir=out, dataset_names=["ds"], execution_epoch="g"
    )
    assert _aggregate_proof(out)["execution_epoch"] == "g"
    assert _cli_wait._published(out, "g")
    assert not _cli_wait._published(out, "g-later")


def test_an_aggregate_proof_without_the_stamp_is_not_published(
    finished_tiny_run,
):
    # A proof written before the stamp existed never counts for a submission.
    from phenotypic.sdk_ import aggregate_proof_is_current

    out = finished_tiny_run
    _resubmit(out, "g")
    path = aggregate_publication_marker_path(out)
    proof = _aggregate_proof(out)
    proof.pop("execution_epoch", None)
    path.write_text(json.dumps(proof), encoding="utf-8")
    assert aggregate_proof_is_current(out)  # still byte-current
    assert not _cli_wait._published(out, "g")


def test_a_local_run_stamps_no_generation(finished_tiny_run):
    assert _aggregate_proof(finished_tiny_run)["execution_epoch"] is None


def test_dead_finalizer_over_an_active_fence_exits_5_end_to_end(
    monkeypatch, tmp_path
):
    # Review Focus 4 through the real seams: the finalizer was OOM-killed, so
    # the fence stays active and the only ledgered job is gone from SLURM.
    _resubmit(tmp_path, "g")
    monkeypatch.setattr(
        _cli_staged_orchestration, "scheduler_job_is_active", lambda job: False
    )
    assert (
        wait_for_run(tmp_path, sleep=lambda s: None, echo=lambda *_: None)
        is RunExitCode.ENDED_UNPUBLISHED
    )


def test_measure_resubmission_whose_finalizer_died_exits_5(
    monkeypatch, finished_tiny_run
):
    # A measure resubmission keeps no run state, so the earlier run's proofs
    # still match it and the run still reads `complete`. Only the generation
    # binding tells the dead finalizer apart from a finished one.
    out = finished_tiny_run
    _resubmit(out, "g-measure")
    monkeypatch.setattr(
        _cli_staged_orchestration, "scheduler_job_is_active", lambda job: False
    )
    lines = []
    assert wait_for_run(out, sleep=lambda s: None, echo=lines.append) is (
        RunExitCode.ENDED_UNPUBLISHED
    )
    assert "completion=complete" in lines[0]


def test_cancelled_resubmission_exits_5(monkeypatch, finished_tiny_run, ledgered_jobs_ended):
    import subprocess

    out = finished_tiny_run
    _resubmit(out, "g-cancel")
    scancelled = []

    def fake_scheduler(command, **_kwargs):
        if command[0] == "scancel":
            scancelled.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    cancel_generation(out, "g-cancel", run_command=fake_scheduler)
    lifecycle = load_slurm_lifecycle(out)
    assert lifecycle["active"] is False and "closed_by" not in lifecycle
    lines = []
    assert wait_for_run(out, sleep=lambda s: None, echo=lines.append) is (
        RunExitCode.ENDED_UNPUBLISHED
    )
    assert "completion=complete" in lines[0]


def test_a_finished_resubmission_exits_0(monkeypatch, finished_tiny_run, ledgered_jobs_ended):
    out = finished_tiny_run
    _resubmit(out, "g-done")
    deactivate_generation(out, "g-done", closed_by=FENCE_CLOSED_BY_FINALIZER)
    assert (
        wait_for_run(out, sleep=lambda s: None, echo=lambda *_: None)
        is RunExitCode.COMPLETE
    )


def test_a_stamped_aggregate_proof_alone_exits_0(
    monkeypatch, finished_tiny_run
):
    # The finalizer published, then died before closing the fence: the
    # generation stamp in the aggregate proof is what still binds it.
    from phenotypic._cli._cli_output_manager import aggregate_measurements

    out = finished_tiny_run
    _resubmit(out, "g-stamped")
    aggregate_measurements(
        output_dir=out, dataset_names=["ds"], execution_epoch="g-stamped"
    )
    monkeypatch.setattr(
        _cli_staged_orchestration, "scheduler_job_is_active", lambda job: False
    )
    assert load_slurm_lifecycle(out)["active"] is True
    assert (
        wait_for_run(out, sleep=lambda s: None, echo=lambda *_: None)
        is RunExitCode.COMPLETE
    )


def test_a_finalized_resubmission_with_a_failure_exits_3(
    tiny_inputs_one_bad, tmp_path, ledgered_jobs_ended
):
    from tests._tiny_run import run_cli

    out = tmp_path / "out"
    assert (
        run_cli(tiny_inputs_one_bad, out).exit_code
        == RunExitCode.COMPLETE_WITH_FAILURES
    )
    _resubmit(out, "g-failed")
    deactivate_generation(out, "g-failed", closed_by=FENCE_CLOSED_BY_FINALIZER)
    lines = []
    assert wait_for_run(out, sleep=lambda s: None, echo=lines.append) is (
        RunExitCode.COMPLETE_WITH_FAILURES
    )
    assert "completion=failed" in lines[0]


def test_is_process_run_is_false_without_run_state(tmp_path):
    assert not _cli_wait._is_process_run(tmp_path)


def test_is_process_run_true_for_a_process_tree(tmp_path):
    from tests._output_layout import build_complete_run

    assert _cli_wait._is_process_run(
        build_complete_run(tmp_path, process_only_layer="gray")
    )
    assert not _cli_wait._is_process_run(build_complete_run(tmp_path / "full"))


# ---------------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------------


def test_cli_exit_code_matches(finished_tiny_run):
    assert (
        CliRunner()
        .invoke(main, ["--output", str(finished_tiny_run)])
        .exit_code
        == 0
    )


def test_cli_refuses_a_missing_output(tmp_path):
    result = CliRunner().invoke(main, ["--output", str(tmp_path / "absent")])
    assert result.exit_code == 2


def test_cli_rejects_a_non_positive_poll(tmp_path):
    result = CliRunner().invoke(
        main, ["-o", str(tmp_path), "--poll-seconds", "0"]
    )
    assert result.exit_code == 2


def test_cli_timeout_exits_6(monkeypatch, tmp_path):
    monkeypatch.setattr(_cli_wait, "_run_snapshot", _snapshot_seam("active"))
    monkeypatch.setattr(_cli_wait, "_live_jobs", lambda d: LIVE)
    monkeypatch.setattr(_cli_wait, "_fence_generation", lambda d: "g")
    result = CliRunner().invoke(
        main,
        ["-o", str(tmp_path), "--poll-seconds", "1", "--timeout-seconds", "0"],
    )
    assert result.exit_code == RunExitCode.WAIT_TIMEOUT, result.output


# ---------------------------------------------------------------------------
# The launch form: phenotypic-wait --output <out> -- <submit> (spec C3, P2 T2a)
# ---------------------------------------------------------------------------


def _refuse_launch(monkeypatch):
    monkeypatch.setattr(
        _cli_wait, "_run_submit", lambda argv: pytest.fail("launched")
    )
    monkeypatch.setattr(
        _cli_wait, "wait_for_run", lambda *a, **k: pytest.fail("polled")
    )


def test_submit_exit_4_then_waits(monkeypatch, tmp_path):
    calls, waits = [], []
    monkeypatch.setattr(
        _cli_wait, "_run_submit", lambda argv: calls.append(list(argv)) or 4
    )
    monkeypatch.setattr(
        _cli_wait,
        "wait_for_run",
        lambda d, **k: waits.append((d, k))
        or RunExitCode.COMPLETE_WITH_FAILURES,
    )
    r = CliRunner().invoke(
        main,
        [
            "--output",
            str(tmp_path),
            "--timeout-seconds",
            "9",
            "--",
            "python",
            "-m",
            "phenotypic",
            "-o",
            str(tmp_path),
            "--slurm",
            "partition=intel",
        ],
    )
    assert r.exit_code == 3, r.output
    assert calls == [
        [
            "python",
            "-m",
            "phenotypic",
            "-o",
            str(tmp_path),
            "--slurm",
            "partition=intel",
        ]
    ]
    # --timeout-seconds bounds the wait, never the submit
    assert len(waits) == 1 and waits[0][1]["timeout_seconds"] == 9


@pytest.mark.parametrize("code", [0, 1, 2, 3, 130])
def test_any_other_submit_exit_is_returned_without_polling(
    monkeypatch, tmp_path, code
):
    monkeypatch.setattr(_cli_wait, "_run_submit", lambda argv: code)
    monkeypatch.setattr(
        _cli_wait, "wait_for_run", lambda *a, **k: pytest.fail("polled")
    )
    assert (
        CliRunner().invoke(main, ["-o", str(tmp_path), "--", "true"]).exit_code
        == code
    )


@pytest.mark.parametrize(
    "flag", ["--output={}", "-o {}", "--output {}", "-o{}"]
)
def test_a_child_naming_a_different_output_is_refused_before_launch(
    monkeypatch, tmp_path, flag
):
    _refuse_launch(monkeypatch)
    child = flag.format(tmp_path / "b").split(" ")
    r = CliRunner().invoke(
        main,
        [
            "-o",
            str(tmp_path / "a"),
            "--",
            "python",
            "-m",
            "phenotypic",
            *child,
        ],
    )
    assert r.exit_code == 2
    assert str(tmp_path / "b") in r.output


def test_a_relative_child_output_naming_the_same_dir_is_accepted(
    monkeypatch, tmp_path
):
    (tmp_path / "out").mkdir()
    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr(
        _cli_wait, "_run_submit", lambda argv: calls.append(argv) or 0
    )
    r = CliRunner().invoke(
        main,
        [
            "-o",
            str(tmp_path / "out"),
            "--",
            "python",
            "-m",
            "phenotypic",
            "-o",
            "out",
        ],
    )
    assert r.exit_code == 0, r.output
    assert len(calls) == 1


def test_a_child_naming_no_output_is_not_checked(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        _cli_wait, "_run_submit", lambda argv: calls.append(argv) or 0
    )
    r = CliRunner().invoke(main, ["-o", str(tmp_path), "--", "./submit.sh"])
    assert r.exit_code == 0, r.output
    assert calls == [("./submit.sh",)] or calls == [["./submit.sh"]]


@pytest.mark.parametrize(
    "mode",
    [
        ["--mode", "migrate"],
        ["--mode=migrate"],
        ["-m", "migrate"],
        ["-mmigrate"],
    ],
)
def test_a_migrate_child_is_refused(monkeypatch, tmp_path, mode):
    _refuse_launch(monkeypatch)
    r = CliRunner().invoke(
        main,
        [
            "-o",
            str(tmp_path),
            "--",
            "python",
            "-m",
            "phenotypic",
            *mode,
            "-o",
            str(tmp_path),
        ],
    )
    assert r.exit_code == 2
    assert "migrate" in r.output


def test_an_empty_command_after_dashdash_is_refused(monkeypatch, tmp_path):
    _refuse_launch(monkeypatch)
    r = CliRunner().invoke(main, ["-o", str(tmp_path), "--"])
    assert r.exit_code == 2
    assert "--" in r.output


def test_a_command_not_introduced_by_dashdash_is_refused(
    monkeypatch, tmp_path
):
    _refuse_launch(monkeypatch)
    r = CliRunner().invoke(
        main, ["-o", str(tmp_path), "python", "-m", "phenotypic"]
    )
    assert r.exit_code == 2


def test_child_options_after_dashdash_are_not_the_waiters(
    monkeypatch, tmp_path
):
    # the child's own --poll-seconds/--timeout-seconds/-h never reach the waiter
    calls, waits = [], []
    monkeypatch.setattr(
        _cli_wait, "_run_submit", lambda argv: calls.append(list(argv)) or 4
    )
    monkeypatch.setattr(
        _cli_wait,
        "wait_for_run",
        lambda d, **k: waits.append(k) or RunExitCode.COMPLETE,
    )
    r = CliRunner().invoke(
        main,
        ["-o", str(tmp_path), "--", "./x", "--timeout-seconds", "1", "-h"],
    )
    assert r.exit_code == 0, r.output
    assert calls == [["./x", "--timeout-seconds", "1", "-h"]]
    assert waits[0]["timeout_seconds"] is None


def test_the_launch_form_accepts_an_output_the_submit_will_create(
    monkeypatch, tmp_path
):
    out = tmp_path / "out"
    monkeypatch.setattr(
        _cli_wait, "_run_submit", lambda argv: out.mkdir() or 4
    )
    monkeypatch.setattr(
        _cli_wait, "wait_for_run", lambda d, **k: RunExitCode.COMPLETE
    )
    r = CliRunner().invoke(
        main,
        ["-o", str(out), "--", "python", "-m", "phenotypic", "-o", str(out)],
    )
    assert r.exit_code == 0, r.output


def test_without_dashdash_it_only_waits(monkeypatch, tmp_path):
    monkeypatch.setattr(
        _cli_wait, "_run_submit", lambda argv: pytest.fail("launched")
    )
    monkeypatch.setattr(
        _cli_wait, "wait_for_run", lambda d, **k: RunExitCode.COMPLETE
    )
    assert CliRunner().invoke(main, ["-o", str(tmp_path)]).exit_code == 0


def test_run_submit_maps_a_signal_to_128_plus_n():
    assert (
        _cli_wait._run_submit(
            [
                sys.executable,
                "-c",
                "import os,signal; os.kill(os.getpid(), signal.SIGTERM)",
            ]
        )
        == 128 + 15
    )


def test_run_submit_passes_through_a_real_exit_code():
    assert (
        _cli_wait._run_submit([sys.executable, "-c", "raise SystemExit(4)"])
        == 4
    )


def test_run_submit_reports_a_missing_program_as_127(tmp_path):
    assert _cli_wait._run_submit([str(tmp_path / "no-such-program")]) == 127


def test_check_submit_argv_refuses_and_passes(tmp_path):
    import click

    _cli_wait.check_submit_argv(
        ["python", "-m", "phenotypic", "-o", str(tmp_path)], tmp_path
    )
    _cli_wait.check_submit_argv(["./wrapper.sh"], tmp_path)
    # a command running no `phenotypic` program by name is a wrapper: unchecked
    _cli_wait.check_submit_argv(
        ["./wrapper.sh", "--output", str(tmp_path / "z")], tmp_path
    )
    for bad in (
        [],
        ["python", "-m", "phenotypic", "--output", str(tmp_path / "z")],
        ["phenotypic", "--mode", "migrate"],
    ):
        with pytest.raises(click.UsageError):
            _cli_wait.check_submit_argv(bad, tmp_path)


# ---------------------------------------------------------------------------
# P2 review fixes (Task 2b, C11b)
# ---------------------------------------------------------------------------


def _wait_quietly(out, **kwargs):
    lines = []
    code = wait_for_run(out, sleep=lambda s: None, echo=lines.append, **kwargs)
    return code, lines


def _scheduler_says_all_ended(monkeypatch):
    monkeypatch.setattr(
        _cli_staged_orchestration, "scheduler_job_is_active", lambda job: False
    )


# I1 / F5: `3` needs every accepted image resolved; otherwise `5`.


def test_i1_a_failure_beside_an_unattempted_image_is_5():
    # An array task OOM-killed before its image wrote any record: the run
    # reads `failed` (one image failed) but one image was never attempted.
    assert (
        decide_wait_outcome(
            "failed",
            NONE,
            published=True,
            process_run=False,
            unresolved=1,
        )
        is RunExitCode.ENDED_UNPUBLISHED
    )


def test_i1_failed_and_unverified_with_a_finalizer_closed_fence_exits_5(
    tiny_inputs_one_bad, tmp_path, ledgered_jobs_ended
):
    # The review's scenario end to end: {failed: 1, unverified: 1}, and the
    # finalizer found the run incomplete and closed the fence as `finalizer`.
    from phenotypic.sdk_ import image_record_path
    from tests._tiny_run import run_cli

    out = tmp_path / "out"
    assert (
        run_cli(tiny_inputs_one_bad, out).exit_code
        == RunExitCode.COMPLETE_WITH_FAILURES
    )
    image_record_path(out, "ds", "plate_1").unlink()
    _resubmit(out, "g-oom")
    deactivate_generation(out, "g-oom", closed_by=FENCE_CLOSED_BY_FINALIZER)
    snapshot = _cli_wait._run_snapshot(out)
    assert snapshot.completion == "failed" and snapshot.failed == 1
    assert snapshot.unresolved == 1
    code, lines = _wait_quietly(out)
    assert code is RunExitCode.ENDED_UNPUBLISHED
    assert any("1 accepted image(s) have neither" in line for line in lines)


def test_i1_a_cancelled_process_run_with_a_failure_is_5():
    assert (
        decide_wait_outcome(
            "failed", NONE, published=False, process_run=True, cancelled=True
        )
        is RunExitCode.ENDED_UNPUBLISHED
    )


def test_i1_a_process_run_with_an_unattempted_image_is_5():
    assert (
        decide_wait_outcome(
            "failed", NONE, published=False, process_run=True, unresolved=2
        )
        is RunExitCode.ENDED_UNPUBLISHED
    )


def test_i1_cancelled_reads_only_a_non_finalizer_close_of_this_generation(
    tmp_path,
):
    import subprocess

    assert not _cli_wait._cancelled(tmp_path, None)
    _resubmit(tmp_path, "g")
    assert not _cli_wait._cancelled(tmp_path, "g")  # still active
    cancel_generation(
        tmp_path,
        "g",
        run_command=lambda c, **k: subprocess.CompletedProcess(c, 0, "", ""),
    )
    assert _cli_wait._cancelled(tmp_path, "g")
    assert not _cli_wait._cancelled(tmp_path, "g-other")
    _resubmit(tmp_path, "g2")
    deactivate_generation(tmp_path, "g2", closed_by=FENCE_CLOSED_BY_FINALIZER)
    assert not _cli_wait._cancelled(tmp_path, "g2")


def test_i1_a_cancelled_process_run_with_a_failure_exits_5_end_to_end(
    tiny_inputs_one_bad, tmp_path, ledgered_jobs_ended
):
    # Before the fix a cancelled process run with one recorded failure exited
    # 3: `process_run` alone licensed the code.
    import subprocess

    from tests._tiny_run import run_cli

    out = tmp_path / "out"
    result = run_cli(
        tiny_inputs_one_bad, out, mode="process", extra=["--layer", "gray"]
    )
    assert result.exit_code == RunExitCode.COMPLETE_WITH_FAILURES, (
        result.output
    )
    assert _cli_wait._is_process_run(out)
    _resubmit(out, "g-proc")
    cancel_generation(
        out,
        "g-proc",
        run_command=lambda c, **k: subprocess.CompletedProcess(c, 0, "", ""),
    )
    code, lines = _wait_quietly(out)
    assert "completion=failed" in lines[0]
    assert code is RunExitCode.ENDED_UNPUBLISHED


# I5: a SLURM measure resubmission's failures are outside the forward
# inventory; the waiter counts the ones journalled under its generation.


def _journal_failure(out, *, work_id, generation, image="plate_1.tif"):
    from phenotypic._cli._cli_failure_tracker import (
        MEASURE_FAILURE_STAGE,
        append_terminal_failure,
    )

    assert append_terminal_failure(
        out,
        work_id=work_id,
        dataset="ds",
        relative_image_path=image,
        failed_stage=MEASURE_FAILURE_STAGE,
        exception=ValueError("no colonies to measure"),
        attempt_id="attempt",
        lifecycle_epoch=generation,
    )


def test_i5_slurm_measure_resubmission_with_a_failure_exits_3(
    monkeypatch, finished_tiny_run
):
    # End to end through the real seams (C11d): the row is written by the
    # real SLURM measure array worker under this generation, the real
    # finalizer path publishes, and the waiter reads both. Before C11d the
    # worker journalled nothing, which a hand-written row here had hidden.
    from phenotypic._cli._cli_output_manager import aggregate_measurements
    from tests._tiny_run import break_store_for_measure, run_slurm_measure_worker

    out = finished_tiny_run
    _resubmit(out, "g-measure")
    store, _ = break_store_for_measure(out)
    worker = run_slurm_measure_worker(
        out, store, monkeypatch, generation="g-measure"
    )
    assert worker.exit_code == 1, worker.output
    aggregate_measurements(
        output_dir=out, dataset_names=["ds"], execution_epoch="g-measure"
    )
    _scheduler_says_all_ended(monkeypatch)
    code, lines = _wait_quietly(out)
    assert "completion=complete" in lines[0]  # the forward state cannot see it
    assert code is RunExitCode.COMPLETE_WITH_FAILURES
    assert any("1 image(s) failed terminally" in line for line in lines)
    images = json.loads(
        (out / "deliverables" / "metrics.json").read_text(encoding="utf-8")
    )["images"]
    assert images["failed"] == 1  # metrics.json agrees with the waiter's 3


def test_i5_a_failure_journalled_by_another_generation_does_not_count(
    monkeypatch, finished_tiny_run
):
    from phenotypic._cli._cli_output_manager import aggregate_measurements

    out = finished_tiny_run
    _journal_failure(out, work_id="old-measure-id", generation="g-old")
    _resubmit(out, "g-measure")
    aggregate_measurements(
        output_dir=out, dataset_names=["ds"], execution_epoch="g-measure"
    )
    _scheduler_says_all_ended(monkeypatch)
    assert _wait_quietly(out)[0] is RunExitCode.COMPLETE


def test_i5_generation_failures_count_distinct_work_ids(finished_tiny_run):
    out = finished_tiny_run
    assert _cli_wait._generation_failures(out, None) == 0
    _journal_failure(out, work_id="a", generation="g")
    _journal_failure(out, work_id="a", generation="g")
    _journal_failure(out, work_id="b", generation="g", image="plate_2.tif")
    _journal_failure(out, work_id="c", generation="g-other")
    assert _cli_wait._generation_failures(out, "g") == 2


def test_i5_a_published_measure_with_generation_failures_is_3():
    assert (
        decide_wait_outcome(
            "complete",
            NONE,
            published=True,
            process_run=False,
            generation_failures=1,
        )
        is RunExitCode.COMPLETE_WITH_FAILURES
    )


def test_i5_generation_failures_without_publication_are_still_5():
    assert (
        decide_wait_outcome(
            "complete",
            NONE,
            published=False,
            process_run=False,
            generation_failures=1,
        )
        is RunExitCode.ENDED_UNPUBLISHED
    )


# F1: --accept-failures maps a final 3 to 0, printing the count.


def _failed_run_seams(monkeypatch, *, published=True):
    _patch_seams(
        monkeypatch,
        completion=RunSnapshot(
            "failed",
            accepted=3,
            verified=2,
            failed=1,
            finished_with_failures=1,
        ),
        jobs=[NONE],
        published=lambda d, g: published,
    )


def test_f1_accept_failures_maps_a_waited_3_to_0_and_prints_the_count(
    monkeypatch, tmp_path
):
    _failed_run_seams(monkeypatch)
    monkeypatch.setattr(_cli_wait, "_run_submit", lambda argv: 4)
    monkeypatch.setattr(_cli_wait, "_live_run_to_attach", lambda d: None)
    r = CliRunner().invoke(
        main, ["-o", str(tmp_path), "--accept-failures", "--", "./submit.sh"]
    )
    assert r.exit_code == 0, r.output
    assert "1 image(s) failed terminally" in r.output
    assert "--accept-failures" in r.output


def test_f1_without_the_flag_a_waited_3_stays_3(monkeypatch, tmp_path):
    _failed_run_seams(monkeypatch)
    r = CliRunner().invoke(main, ["-o", str(tmp_path)])
    assert r.exit_code == RunExitCode.COMPLETE_WITH_FAILURES, r.output
    assert "1 image(s) failed terminally" in r.output


def test_f1_accept_failures_maps_a_local_child_3_to_0(monkeypatch, tmp_path):
    monkeypatch.setattr(_cli_wait, "_run_submit", lambda argv: 3)
    monkeypatch.setattr(_cli_wait, "_live_run_to_attach", lambda d: None)
    monkeypatch.setattr(
        _cli_wait,
        "_run_snapshot",
        lambda d: RunSnapshot("failed", accepted=3, verified=1, failed=2),
    )
    monkeypatch.setattr(
        _cli_wait, "wait_for_run", lambda *a, **k: pytest.fail("polled")
    )
    r = CliRunner().invoke(
        main, ["-o", str(tmp_path), "--accept-failures", "--", "./run.sh"]
    )
    assert r.exit_code == 0, r.output
    assert "2 image(s) failed terminally" in r.output


@pytest.mark.parametrize("code", [0, 1, 2, 5, 6, 130])
def test_f1_accept_failures_leaves_every_other_child_code_alone(
    monkeypatch, tmp_path, code
):
    monkeypatch.setattr(_cli_wait, "_run_submit", lambda argv: code)
    monkeypatch.setattr(_cli_wait, "_live_run_to_attach", lambda d: None)
    monkeypatch.setattr(
        _cli_wait, "wait_for_run", lambda *a, **k: pytest.fail("polled")
    )
    r = CliRunner().invoke(
        main, ["-o", str(tmp_path), "--accept-failures", "--", "./run.sh"]
    )
    assert r.exit_code == code


def test_f1_accept_failures_leaves_a_waited_5_alone(monkeypatch, tmp_path):
    _failed_run_seams(monkeypatch, published=False)
    r = CliRunner().invoke(main, ["-o", str(tmp_path), "--accept-failures"])
    assert r.exit_code == RunExitCode.ENDED_UNPUBLISHED, r.output


def test_f1_accept_failures_leaves_a_waited_6_and_1_alone(tmp_path):
    lines = []
    clock = iter([0.0, 10.0])
    with pytest.MonkeyPatch.context() as mp:
        _patch_seams(mp, completion="active", jobs=[LIVE])
        assert (
            wait_for_run(
                tmp_path,
                timeout_seconds=5,
                accept_failures=True,
                clock=lambda: next(clock),
                sleep=lambda s: None,
                echo=lines.append,
            )
            is RunExitCode.WAIT_TIMEOUT
        )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            _cli_wait,
            "_fence_generation",
            lambda d: (_ for _ in ()).throw(OSError("boom")),
        )
        assert (
            wait_for_run(
                tmp_path,
                accept_failures=True,
                sleep=lambda s: None,
                echo=lines.append,
            )
            is RunExitCode.ERROR
        )


# F2: a live job of the same output means attach, not launch.


def test_f2_a_live_job_attaches_without_launching(monkeypatch, tmp_path):
    monkeypatch.setattr(_cli_wait, "_live_jobs", lambda d: LIVE)
    monkeypatch.setattr(_cli_wait, "_fence_generation", lambda d: "g-live")
    monkeypatch.setattr(
        _cli_wait, "_run_submit", lambda argv: pytest.fail("launched")
    )
    waits = []
    monkeypatch.setattr(
        _cli_wait,
        "wait_for_run",
        lambda d, **k: waits.append(d) or RunExitCode.COMPLETE,
    )
    r = CliRunner().invoke(
        main,
        [
            "-o",
            str(tmp_path),
            "--",
            "python",
            "-m",
            "phenotypic",
            "-o",
            str(tmp_path),
        ],
    )
    assert r.exit_code == 0, r.output
    assert waits == [tmp_path]
    assert "attaching" in r.output and "g-live" in r.output
    assert "123" in r.output


def test_f2_attach_through_the_real_ledger(monkeypatch, tmp_path):
    # The recovery after the `dvc repro` job hit its walltime: the run's
    # finalizer is still queued, so re-running the stage attaches to it.
    _resubmit(tmp_path, "g-live", finalizer_job="4242")
    monkeypatch.setattr(
        _cli_staged_orchestration, "scheduler_job_is_active", lambda job: True
    )
    monkeypatch.setattr(
        _cli_wait, "_run_submit", lambda argv: pytest.fail("launched")
    )
    monkeypatch.setattr(
        _cli_wait, "wait_for_run", lambda d, **k: RunExitCode.COMPLETE
    )
    r = CliRunner().invoke(main, ["-o", str(tmp_path), "--", "./submit.sh"])
    assert r.exit_code == 0, r.output
    assert "generation g-live" in r.output and "4242" in r.output


@pytest.mark.parametrize(
    "jobs",
    [
        NONE,
        LiveSlurmJobs(unverified=("77",)),
        LiveSlurmJobs(unresolved=("phenotypic:g:t",)),
    ],
)
def test_f2_without_an_active_job_the_submit_is_launched(
    monkeypatch, tmp_path, jobs
):
    # unverified/unresolved: the submit's own guard refuses with its remedy,
    # rather than the waiter attaching, possibly forever, to a purged run.
    monkeypatch.setattr(_cli_wait, "_live_jobs", lambda d: jobs)
    calls = []
    monkeypatch.setattr(
        _cli_wait, "_run_submit", lambda argv: calls.append(argv) or 1
    )
    r = CliRunner().invoke(main, ["-o", str(tmp_path), "--", "./submit.sh"])
    assert r.exit_code == 1 and len(calls) == 1


def test_f2_a_missing_output_is_launched_without_asking_the_scheduler(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        _cli_wait, "_live_jobs", lambda d: pytest.fail("asked the scheduler")
    )
    monkeypatch.setattr(_cli_wait, "_run_submit", lambda argv: 0)
    r = CliRunner().invoke(
        main, ["-o", str(tmp_path / "new"), "--", "./submit.sh"]
    )
    assert r.exit_code == 0, r.output


def test_f2_a_failing_live_check_launches_the_submit(monkeypatch, tmp_path):
    monkeypatch.setattr(
        _cli_wait,
        "_live_jobs",
        lambda d: (_ for _ in ()).throw(PermissionError("squeue")),
    )
    monkeypatch.setattr(_cli_wait, "_run_submit", lambda argv: 0)
    r = CliRunner().invoke(main, ["-o", str(tmp_path), "--", "./submit.sh"])
    assert r.exit_code == 0, r.output
    assert "could not check for a live run" in r.output


# M3: only the tokens after the program `phenotypic` are read.


def test_m3_a_wrappers_own_o_is_not_the_runs_output(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        _cli_wait, "_run_submit", lambda argv: calls.append(argv) or 0
    )
    r = CliRunner().invoke(
        main,
        [
            "-o",
            str(tmp_path),
            "--",
            "srun",
            "-o",
            "slurm.log",
            "python",
            "-m",
            "phenotypic",
            "-o",
            str(tmp_path),
        ],
    )
    assert r.exit_code == 0, r.output
    assert len(calls) == 1


@pytest.mark.parametrize(
    "argv",
    [
        ["srun", "-o", "log", "python", "-m", "phenotypic", "-o", "{other}"],
        ["uv", "run", "phenotypic", "--output={other}"],
        ["uv", "run", "/x/.venv/bin/phenotypic", "-o", "{other}"],
        ["srun", "-o", "{out}", "phenotypic", "--mode", "migrate"],
        ["python", "-mphenotypic", "-m", "migrate"],
    ],
)
def test_m3_the_run_s_own_options_are_still_checked(tmp_path, argv):
    import click

    filled = [
        token.format(other=tmp_path / "other", out=tmp_path) for token in argv
    ]
    with pytest.raises(click.UsageError):
        _cli_wait.check_submit_argv(filled, tmp_path)


def test_m3_python_dash_m_phenotypic_is_not_a_mode_value(tmp_path):
    # `-m phenotypic` is python's module flag, not the run's --mode.
    assert _cli_wait._phenotypic_arguments(
        ["python", "-m", "phenotypic", "-m", "measure"]
    ) == ["-m", "measure"]
    assert _cli_wait._phenotypic_arguments(["./wrapper.sh", "-o", "x"]) is None


# M4: Ctrl-C during the submit waits for the child; an interrupted wait is 130.


class _InterruptedChild:
    """A ``Popen`` whose first ``wait`` is interrupted, then exits ``code``."""

    def __init__(self, code, interrupts=1):
        self.code = code
        self.interrupts = interrupts
        self.waits = 0

    def __call__(self, argv):
        return self

    def wait(self):
        self.waits += 1
        if self.waits <= self.interrupts:
            raise KeyboardInterrupt
        return self.code


def test_m4_ctrl_c_during_the_submit_waits_for_the_child(monkeypatch):
    import subprocess

    child = _InterruptedChild(130, interrupts=2)
    monkeypatch.setattr(subprocess, "Popen", child)
    with pytest.raises(_cli_wait.SubmitInterrupted) as caught:
        _cli_wait._run_submit(["./submit.sh"])
    assert caught.value.code == 130
    assert child.waits == 3  # never killed: waited through both interrupts


@pytest.mark.parametrize("code", [130, 4, 1])
def test_m4_ctrl_c_during_the_submit_returns_the_childs_code_unpolled(
    monkeypatch, tmp_path, code
):
    # Even a child that had already submitted (4) is not waited for: the
    # user interrupted, and re-running the command attaches.
    import subprocess

    monkeypatch.setattr(subprocess, "Popen", _InterruptedChild(code))
    monkeypatch.setattr(
        _cli_wait, "wait_for_run", lambda *a, **k: pytest.fail("polled")
    )
    r = CliRunner().invoke(main, ["-o", str(tmp_path), "--", "./submit.sh"])
    assert r.exit_code == code, r.output
    assert "interrupted" in r.output


def test_m4_an_interrupted_wait_exits_130(monkeypatch, tmp_path):
    def interrupted(*_a, **_k):
        raise KeyboardInterrupt

    monkeypatch.setattr(_cli_wait, "wait_for_run", interrupted)
    r = CliRunner().invoke(main, ["-o", str(tmp_path)])
    assert r.exit_code == 130, r.output
    assert "Nothing was cancelled" in r.output


# M5: a poll exception is retried, bounded, then exits 1 with the reason.


def test_m5_a_poll_exception_is_retried_then_the_wait_goes_on(
    monkeypatch, tmp_path
):
    answers = iter([PermissionError("squeue: permission denied"), NONE])

    def flaky(d):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    _patch_seams(
        monkeypatch,
        completion="complete",
        jobs=[],
        published=lambda d, g: True,
    )
    monkeypatch.setattr(_cli_wait, "_live_jobs", flaky)
    sleeps = []
    lines = []
    assert (
        wait_for_run(
            tmp_path, poll_seconds=7, sleep=sleeps.append, echo=lines.append
        )
        is RunExitCode.COMPLETE
    )
    assert sleeps == [7]
    assert "PermissionError: squeue: permission denied" in lines[0]
    assert "retrying (1 of 5)" in lines[0]


def test_m5_repeated_poll_exceptions_exit_1_with_the_reason(
    monkeypatch, tmp_path
):
    # A fence missing its `generation` key: a KeyError every poll.
    def broken(d):
        raise KeyError("generation")

    monkeypatch.setattr(_cli_wait, "_fence_generation", broken)
    sleeps = []
    lines = []
    assert (
        wait_for_run(tmp_path, sleep=sleeps.append, echo=lines.append)
        is RunExitCode.ERROR
    )
    assert len(sleeps) == _cli_wait.MAX_CONSECUTIVE_POLL_ERRORS - 1
    assert "KeyError: 'generation'" in lines[-1]
    assert "Nothing was cancelled" in lines[-1] and "exit 1" in lines[-1]


def test_m5_a_successful_poll_resets_the_error_count(monkeypatch, tmp_path):
    errors_then_live = (
        [OSError("x")] * 4 + [LIVE] + [OSError("y")] * 4 + [NONE]
    )
    answers = iter(errors_then_live)

    def flaky(d):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    _patch_seams(
        monkeypatch,
        completion="complete",
        jobs=[],
        published=lambda d, g: True,
    )
    monkeypatch.setattr(_cli_wait, "_live_jobs", flaky)
    assert _wait_quietly(tmp_path)[0] is RunExitCode.COMPLETE


# M6: a job answered not-active is not asked again within one waiter process.


def test_m6_a_job_answered_not_active_is_not_asked_again(
    monkeypatch, tmp_path
):
    _resubmit(tmp_path, "g", finalizer_job="999")
    asked = []
    monkeypatch.setattr(
        _cli_staged_orchestration,
        "scheduler_job_is_active",
        lambda job: asked.append(job) or False,
    )
    assert not _cli_wait._live_jobs(tmp_path)
    assert not _cli_wait._live_jobs(tmp_path)
    assert asked == ["999"]


@pytest.mark.parametrize("answer", [True, None])
def test_m6_an_active_or_unknown_answer_is_asked_again(
    monkeypatch, tmp_path, answer
):
    _resubmit(tmp_path, "g", finalizer_job="999")
    asked = []
    monkeypatch.setattr(
        _cli_staged_orchestration,
        "scheduler_job_is_active",
        lambda job: asked.append(job) or answer,
    )
    _cli_wait._live_jobs(tmp_path)
    _cli_wait._live_jobs(tmp_path)
    assert asked == ["999", "999"]


# ---------------------------------------------------------------------------
# #281 P4 review Q2: an unpublished end points at the finalizer log
# ---------------------------------------------------------------------------


def test_an_unpublished_end_points_at_the_finalizer_log(monkeypatch, tmp_path):
    """The run state cannot say why the finalizer failed (a corrupt
    embedding, an out-of-memory kill), so the waiter names where its log is."""
    from phenotypic.sdk_ import slurm_logs_dir

    _patch_seams(monkeypatch, completion="complete", jobs=[NONE], published=lambda d, g: False)
    lines = []
    assert (
        wait_for_run(tmp_path, sleep=lambda s: None, echo=lines.append)
        is RunExitCode.ENDED_UNPUBLISHED
    )
    (hint,) = [line for line in lines if "finalizer" in line]
    assert str(slurm_logs_dir(tmp_path)) in hint
    assert "published nothing" in hint


def test_a_cancelled_end_does_not_blame_the_finalizer(monkeypatch, tmp_path):
    _patch_seams(monkeypatch, completion="complete", jobs=[NONE], published=lambda d, g: False)
    monkeypatch.setattr(_cli_wait, "_cancelled", lambda d, g: True)
    lines = []
    assert (
        wait_for_run(tmp_path, sleep=lambda s: None, echo=lines.append)
        is RunExitCode.ENDED_UNPUBLISHED
    )
    assert not [line for line in lines if "finalizer log" in line]
    assert any("cancelled" in line for line in lines)


# ---------------------------------------------------------------------------
# #283 PA4 (PA1 T2): rule 3 composes the sdk_ verdict (D14), the exit-5
# variant (N3, D15), and the all-failed run (D16)
# ---------------------------------------------------------------------------

NO_LIVE = NONE


def count_calls(monkeypatch, target):
    """Wrap *target* (``module.attr``) so each call appends ``1``."""
    import importlib

    module_name, attr = target.rsplit(".", 1)
    module = importlib.import_module(module_name)
    real = getattr(module, attr)
    calls = []

    def _counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, attr, _counting)
    return calls


def no_live_jobs(monkeypatch):
    """Stub only the scheduler; every run-state rule is read for real."""
    monkeypatch.setattr(_cli_wait, "_live_jobs", lambda d: NONE)
    return {"sleep": lambda s: None, "echo": print}


def no_live_jobs_published(monkeypatch, out):
    """:func:`no_live_jobs`, asserting no fence is on disk.

    So the waiter binds ``generation is None`` and the real ``_published``
    returns ``True``. Neither ``_published`` nor ``_cancelled`` is stubbed.
    """
    assert load_slurm_lifecycle(out) is None
    return no_live_jobs(monkeypatch)


def finish_slurm_generation_all_failed(out):
    """The ordinary SLURM finalizer over a run in which every image failed.

    Its two real steps: ``aggregate_measurements`` finds nothing to publish
    (no aggregate proof), and ``_publish_run_completion_marker`` closes the
    fence ``closed_by: "finalizer"``, terminal-incomplete, with no run proof.
    """
    from phenotypic._cli._cli_checkpoint_handler import (
        _publish_run_completion_marker,
    )
    from phenotypic._cli._cli_output_manager import aggregate_measurements

    generation = "gen-all-failed"
    initialize_slurm_lifecycle(out, generation=generation, mode="full")
    assert (
        aggregate_measurements(
            output_dir=out, dataset_names=["plate"], execution_epoch=generation
        )
        is None
    )
    assert _publish_run_completion_marker(out, generation) is False
    lifecycle = load_slurm_lifecycle(out)
    assert lifecycle["active"] is False
    assert lifecycle["closed_by"] == FENCE_CLOSED_BY_FINALIZER
    assert not aggregate_publication_marker_path(out).exists()
    return generation


def write_run_pipeline(out, *, with_reference_measurer):
    """Write the run's pipeline config; optionally one whose measurer reads
    reference metadata (``SubtractBlank`` inside ``MeasureSymZones``'s
    private detector), which ``--mode measure`` refuses."""
    from phenotypic import ImagePipeline
    from phenotypic.detect import OtsuDetector
    from phenotypic.enhance import SubtractBlank
    from phenotypic.measure import MeasureSize, MeasureSymZones
    from tests._output_layout import write_pipeline_json

    if with_reference_measurer:
        private = ImagePipeline(ops={"sb": SubtractBlank(), "det": OtsuDetector()})
        pipeline = ImagePipeline(
            ops={"det": OtsuDetector()},
            meas={"zones": MeasureSymZones(center_detector=private)},
        )
    else:
        pipeline = ImagePipeline(
            ops={"det": OtsuDetector()}, meas={"size": MeasureSize()}
        )
    write_pipeline_json(out, pipeline)


def test_failed_published_and_current_is_3():
    assert (
        decide_wait_outcome(
            "failed",
            NO_LIVE,
            published=True,
            process_run=False,
            unresolved=0,
            finished_with_failures=2,
        )
        is RunExitCode.COMPLETE_WITH_FAILURES
    )


def test_failed_published_but_not_current_is_5():  # D14
    assert (
        decide_wait_outcome(
            "failed",
            NO_LIVE,
            published=True,
            process_run=False,
            unresolved=0,
            finished_with_failures=None,
        )
        is RunExitCode.ENDED_UNPUBLISHED
    )


def test_a_process_run_keeps_rule_four():
    assert (
        decide_wait_outcome(
            "failed",
            NO_LIVE,
            published=False,
            process_run=True,
            unresolved=0,
            finished_with_failures=None,
        )
        is RunExitCode.COMPLETE_WITH_FAILURES
    )


def test_the_verdict_comes_from_the_same_pass(monkeypatch, tmp_path):  # N1
    from tests._output_layout import build_run_with_failures

    out = build_run_with_failures(tmp_path)
    calls = count_calls(monkeypatch, "phenotypic.sdk_.resolve_run_state")
    snap = _cli_wait._run_snapshot(out)
    assert calls == [1]
    assert snap.finished_with_failures == 1


def test_an_unprojectable_store_exits_5_naming_it(
    monkeypatch, tmp_path, capsys
):  # N3, D15, R2-C1
    from tests._output_layout import build_run_with_failures

    out = build_run_with_failures(tmp_path, unprojectable_stems=("c",))
    code = wait_for_run(out, **no_live_jobs_published(monkeypatch, out))
    text = capsys.readouterr().out
    assert code is RunExitCode.ENDED_UNPUBLISHED
    assert "leave out plate/c" in text and "--mode measure" in text
    assert "remove them from the input" not in text  # R3-M1


def test_a_rolling_input_gap_exits_5_naming_no_store(
    monkeypatch, tmp_path, capsys
):  # R2-C1
    from tests._output_layout import build_run_with_failures

    out = build_run_with_failures(tmp_path, late_stems=("c",))
    assert (
        wait_for_run(out, **no_live_jobs_published(monkeypatch, out))
        is RunExitCode.ENDED_UNPUBLISHED
    )
    text = capsys.readouterr().out
    assert "no longer cover the run" in text and "plate/" not in text


def test_a_stale_publication_exits_5_with_the_gap_line(
    monkeypatch, tmp_path, capsys
):
    from tests._output_layout import (
        build_run_with_failures,
        bump_metadata_snapshot_digest,
    )

    out = build_run_with_failures(tmp_path)
    bump_metadata_snapshot_digest(out)
    assert (
        wait_for_run(out, **no_live_jobs_published(monkeypatch, out))
        is RunExitCode.ENDED_UNPUBLISHED
    )
    assert "no longer cover the run" in capsys.readouterr().out


def test_the_variant_needs_a_published_proof(
    monkeypatch, tmp_path, capsys
):  # C1
    from tests._output_layout import build_run_with_failures

    out = build_run_with_failures(tmp_path)
    aggregate_publication_marker_path(out).unlink()
    wait_for_run(out, **no_live_jobs_published(monkeypatch, out))
    text = capsys.readouterr().out
    assert "published nothing" in text
    assert "no longer cover the run" not in text


def test_the_excluded_names_come_from_the_same_pass(
    monkeypatch, tmp_path
):  # R2-I4
    from tests._output_layout import build_run_with_failures

    out = build_run_with_failures(tmp_path, unprojectable_stems=("c",))
    calls = count_calls(monkeypatch, "phenotypic.sdk_.resolve_run_state")
    snap = _cli_wait._run_snapshot(out)
    assert calls == [1] and snap.excluded_stores == ("plate/c",)


def test_an_all_failed_run_exits_3(monkeypatch, tmp_path):  # D16, RF 1
    from tests._output_layout import build_run_with_failures

    out = build_run_with_failures(tmp_path, failed_stems=("a", "b"))
    assert _cli_wait.finished_run_outcome(
        out, None
    ) == _cli_wait.FinishedRunOutcome(RunExitCode.COMPLETE_WITH_FAILURES, 2)
    assert (
        wait_for_run(out, **no_live_jobs_published(monkeypatch, out))
        is RunExitCode.COMPLETE_WITH_FAILURES
    )


def test_an_all_failed_slurm_run_exits_3(tmp_path):  # D16 on SLURM, R2-M3
    from tests._output_layout import build_run_with_failures

    out = build_run_with_failures(tmp_path, failed_stems=("a", "b"))
    gen = finish_slurm_generation_all_failed(out)
    assert _cli_wait._published(out, gen) is True
    assert _cli_wait.finished_run_outcome(
        out, gen
    ) == _cli_wait.FinishedRunOutcome(RunExitCode.COMPLETE_WITH_FAILURES, 2)


def test_an_all_failed_restart_beside_an_old_master_exits_5_naming_the_real_remedy(
    monkeypatch, tmp_path, capsys
):  # PR A final review I-1, R3-I2
    """``--restart``, every image fails, and an earlier generation's master
    survives in ``deliverables/``: the finalizer did its job, so the line
    must not blame it, and a plain re-run leaves the tree so (spec PA4 step
    4). The remedy is the claim gate's: ``--retry-failures`` until an image
    verifies, or ``--overwrite``."""
    from phenotypic.sdk_ import master_measurements_parquet_path
    from tests._output_layout import (
        build_run_with_failures,
        restart_and_fail_everything,
    )

    out = build_run_with_failures(tmp_path)  # a once-published tree
    restart_and_fail_everything(out)  # clears .phenotypic/, keeps deliverables/
    gen = finish_slurm_generation_all_failed(out)
    assert master_measurements_parquet_path(out).exists()
    assert _cli_wait._published(out, gen) is True

    assert _cli_wait.finished_run_outcome(
        out, gen
    ) == _cli_wait.FinishedRunOutcome(RunExitCode.ENDED_UNPUBLISHED, None)
    assert (
        wait_for_run(out, **no_live_jobs(monkeypatch))
        is RunExitCode.ENDED_UNPUBLISHED
    )
    text = capsys.readouterr().out
    assert "earlier run" in text
    assert "--retry-failures" in text and "--overwrite" in text
    assert "Re-run the same command" not in text
    assert "published nothing" not in text
    assert "finalizer failed" not in text


def test_a_cancelled_slurm_then_local_all_failed_run_waiter_binds_the_stale_fence(
    monkeypatch, tmp_path, capsys
):  # R15
    import subprocess

    from phenotypic.sdk_ import resolve_run_state, run_finished_with_failures
    from tests._output_layout import (
        build_run_with_failures,
        write_processing_state,
    )

    out = build_run_with_failures(tmp_path, failed_stems=("a", "b"))
    # close_fence(out, how="cancelled"): an earlier SLURM generation
    initialize_slurm_lifecycle(out, generation="gen-old", mode="full")
    cancel_generation(
        out,
        "gen-old",
        run_command=lambda c, **k: subprocess.CompletedProcess(c, 0, "", ""),
    )
    # continue_locally_all_failed(out): a local continuation writes no fence
    payload = json.loads(
        _processing_state_path(out).read_text(encoding="utf-8")
    )
    write_processing_state(out, work_ids=payload["config"]["work_ids"])
    assert (
        wait_for_run(out, **no_live_jobs(monkeypatch))
        is RunExitCode.ENDED_UNPUBLISHED
    )  # the real _published
    assert "cancelled before it published" in capsys.readouterr().out
    assert (
        run_finished_with_failures(
            resolve_run_state(out, depth="shallow"), out
        )
        == 2
    )  # the verdict still confirms


def test_a_reference_metadata_pipeline_gets_the_restart_remedy(
    monkeypatch, tmp_path, capsys
):  # rev-4 confirm item 3
    from tests._output_layout import build_run_with_failures

    out = build_run_with_failures(tmp_path, unprojectable_stems=("c",))
    write_run_pipeline(out, with_reference_measurer=True)
    wait_for_run(out, **no_live_jobs_published(monkeypatch, out))
    text = capsys.readouterr().out
    assert "with `--restart`" in text and "cannot be re-measured" in text
    assert "Re-measure those stores with `--mode measure`" not in text


def test_a_plain_pipeline_keeps_the_measure_remedy(
    monkeypatch, tmp_path, capsys
):  # the control for the test above
    from tests._output_layout import build_run_with_failures

    out = build_run_with_failures(tmp_path, unprojectable_stems=("c",))
    write_run_pipeline(out, with_reference_measurer=False)
    wait_for_run(out, **no_live_jobs_published(monkeypatch, out))
    text = capsys.readouterr().out
    assert "Re-measure those stores with `--mode measure`" in text
    assert "with `--restart`" not in text


def test_a_reference_metadata_pipeline_under_a_deep_output_gets_the_restart_remedy(
    monkeypatch, tmp_path, capsys
):  # PR A final review Minor 8
    """``ImagePipeline.from_json(Path)`` reads a path of 256 characters or
    more as JSON text, so a deep output used to fail the load, read as "not
    refused", and print the remedy measure mode refuses."""
    from phenotypic.sdk_ import resolve_pipeline_config_path
    from tests._output_layout import build_run_with_failures

    deep = tmp_path / ("d" * 100) / ("e" * 100)
    out = build_run_with_failures(deep, unprojectable_stems=("c",))
    write_run_pipeline(out, with_reference_measurer=True)
    assert len(str(resolve_pipeline_config_path(out))) >= 256
    wait_for_run(out, **no_live_jobs_published(monkeypatch, out))
    text = capsys.readouterr().out
    assert "with `--restart`" in text and "cannot be re-measured" in text
    assert "Re-measure those stores with `--mode measure`" not in text


@pytest.mark.parametrize("damage", ["unparseable", "missing"])
def test_an_unloadable_pipeline_names_both_remedies(
    monkeypatch, tmp_path, capsys, damage
):  # PR A final review Minor 8: fail closed
    """With no pipeline to ask, the waiter cannot tell whether measure mode
    would refuse, so it names both remedies rather than guessing one."""
    from phenotypic.sdk_ import resolve_pipeline_config_path
    from tests._output_layout import build_run_with_failures

    out = build_run_with_failures(tmp_path, unprojectable_stems=("c",))
    write_run_pipeline(out, with_reference_measurer=False)
    config = resolve_pipeline_config_path(out)
    if damage == "unparseable":
        config.write_text("{not json", encoding="utf-8")
    else:
        config.unlink()
    wait_for_run(out, **no_live_jobs_published(monkeypatch, out))
    text = capsys.readouterr().out
    assert "leave out plate/c" in text
    assert "`--mode measure`" in text and "`--restart`" in text
    assert "could not be loaded" in text


def test_accept_failures_stays_strict(monkeypatch, tmp_path):  # D15
    from tests._output_layout import build_run_with_failures

    out = build_run_with_failures(tmp_path, unprojectable_stems=("c",))
    assert (
        wait_for_run(
            out,
            accept_failures=True,
            **no_live_jobs_published(monkeypatch, out),
        )
        is RunExitCode.ENDED_UNPUBLISHED
    )


def _processing_state_path(out):
    from phenotypic.sdk_ import resolve_processing_state_path

    return resolve_processing_state_path(out)


# ---------------------------------------------------------------------------
# #283 PA1 review I-2: the exit-5 variant under a **bound** generation. Every
# test above that reaches the variant binds ``generation is None``, where "any
# marker counts" is the spec'd reading, so ``_proof_published_by``'s
# generation filter and the variant's precedence over ``cancelled`` were
# never exercised (review mutants MA and ME). These bind a real fence, and
# leave ``_published``, ``_cancelled`` and ``_proof_published_by`` unstubbed.
# ---------------------------------------------------------------------------


def test_an_earlier_generations_marker_is_not_this_submissions(
    monkeypatch, tmp_path, capsys
):  # review I-2, mutant MA
    """G1 published; G2, a ``--retry-failures`` resubmission, published nothing.

    G2's finalizer was killed after its array verified image ``c``, so the
    verified set grew past G1's aggregate proof, and G2's fence is still
    active (an OOM kill closes nothing). The marker on disk is G1's. The
    line must send the user to the finalizer's log, not tell them G2
    published.
    """
    from phenotypic._cli._cli_completion import publish_aggregate_snapshot
    from tests._output_layout import build_run_with_failures

    out = build_run_with_failures(tmp_path, late_stems=("c",))
    publish_aggregate_snapshot(
        out, source_work_ids=["work-a"], execution_epoch="g1"
    )
    assert _aggregate_proof(out)["execution_epoch"] == "g1"
    initialize_slurm_lifecycle(out, generation="g2", mode="full")

    code = wait_for_run(out, **no_live_jobs(monkeypatch))

    text = capsys.readouterr().out
    assert code is RunExitCode.ENDED_UNPUBLISHED
    assert "published nothing" in text
    assert "no longer cover the run" not in text
    assert "leave out" not in text


@pytest.mark.parametrize("closed_by", ["finalizer", "cancel"])
def test_the_variant_under_a_bound_generation_names_the_excluded_store(
    monkeypatch, tmp_path, capsys, closed_by
):  # review I-2: N3 under G; mutant ME on the "cancel" row
    """The realistic N3 shape: G's finalizer excluded unprojectable ``c``.

    It published an aggregate proof stamped G that leaves ``c`` out, so the
    verdict is ``None`` and the run exits 5. The fence is then closed by the
    finalizer's own closer, or by a cancel that raced it after the proof
    was published. Either way G **did** publish, so the published line wins
    over "cancelled before it published", which would be false: the
    precedence the code has, pinned (spec PA4 prints the variant whenever
    this generation published a proof and the verdict is ``None``).
    """
    import subprocess

    from phenotypic._cli._cli_checkpoint_handler import (
        _publish_run_completion_marker,
    )
    from phenotypic._cli._cli_completion import publish_aggregate_snapshot
    from tests._output_layout import build_run_with_failures

    out = build_run_with_failures(tmp_path, unprojectable_stems=("c",))
    initialize_slurm_lifecycle(out, generation="g", mode="full")
    publish_aggregate_snapshot(
        out, source_work_ids=["work-a"], execution_epoch="g"
    )
    if closed_by == "finalizer":
        assert _publish_run_completion_marker(out, "g") is False
        assert load_slurm_lifecycle(out)["closed_by"] == (
            FENCE_CLOSED_BY_FINALIZER
        )
    else:
        cancel_generation(
            out,
            "g",
            run_command=lambda c, **k: subprocess.CompletedProcess(
                c, 0, "", ""
            ),
        )
        assert _cli_wait._cancelled(out, "g") is True

    code = wait_for_run(out, **no_live_jobs(monkeypatch))

    text = capsys.readouterr().out
    assert code is RunExitCode.ENDED_UNPUBLISHED
    assert "leave out plate/c" in text
    assert "cancelled before it published" not in text
# U15/D4 (#282 smoke F1): the waiter returns only once every ledgered job of
# the generation has ended, the trailing recovery controller included.


def _finalized_with_a_trailing_controller(out, generation="g-trailing"):
    """A finished resubmission whose finalizer closed the fence, plus its pre-armed controller."""
    _resubmit(out, generation, finalizer_job="999")
    append_lifecycle_entry(
        out, generation=generation, token="controller-after-998",
        role="controller", status="submitted", job_id="1000",
    )
    deactivate_generation(out, generation, closed_by=FENCE_CLOSED_BY_FINALIZER)


def test_a_trailing_controller_still_running_delays_the_return(monkeypatch, finished_tiny_run):
    out = finished_tiny_run
    _finalized_with_a_trailing_controller(out)
    answers = {"999": iter([False]), "1000": iter([True, True, False])}
    asked = []
    monkeypatch.setattr(
        _cli_staged_orchestration, "scheduler_job_is_active",
        lambda job: asked.append(job) or next(answers[job]),
    )
    sleeps, lines = [], []
    code = wait_for_run(out, poll_seconds=7, sleep=sleeps.append, echo=lines.append)
    assert code is RunExitCode.COMPLETE
    assert sleeps == [7, 7]                      # two polls found the controller running
    assert asked.count("1000") == 3
    waiting = [line for line in lines if "waiting for this submission's ledgered jobs" in line]
    assert len(waiting) == 2 and all("active: 1000" in line and "COMPLETE" in line for line in waiting)
    assert lines[-1] == "phenotypic-wait: COMPLETE (exit 0)"


def test_a_scheduler_that_cannot_answer_keeps_it_waiting_until_the_timeout(monkeypatch, finished_tiny_run):
    out = finished_tiny_run
    _finalized_with_a_trailing_controller(out)
    monkeypatch.setattr(
        _cli_staged_orchestration, "scheduler_job_is_active",
        lambda job: False if job == "999" else None,
    )
    clock = iter([0.0, 0.0, 30.0, 60.0])
    lines = []
    code = wait_for_run(out, poll_seconds=30, timeout_seconds=60, sleep=lambda s: None,
                        clock=lambda: next(clock), echo=lines.append)
    assert code is RunExitCode.WAIT_TIMEOUT       # never read as "ended"
    assert any("unverified (the scheduler could not answer for them): 1000" in line for line in lines)


def test_an_unanswered_job_that_then_ends_returns_the_frozen_outcome(monkeypatch, finished_tiny_run):
    out = finished_tiny_run
    _finalized_with_a_trailing_controller(out)
    answers = iter([None, False])
    monkeypatch.setattr(
        _cli_staged_orchestration, "scheduler_job_is_active",
        lambda job: False if job == "999" else next(answers),
    )
    code, lines = _wait_quietly(out)
    assert code is RunExitCode.COMPLETE
    assert sum("waiting for this submission's ledgered jobs" in line for line in lines) == 1


def test_a_run_with_no_bound_generation_drains_nothing(monkeypatch, tmp_path):
    _patch_seams(monkeypatch, completion="complete", jobs=[NONE], generations=(None,),
                 published=lambda d, g: True)
    monkeypatch.setattr(
        _cli_staged_orchestration, "ledgered_jobs_of_generation",
        lambda *a, **k: pytest.fail("no generation was bound, so there is no ledger to drain"),
    )
    assert wait_for_run(tmp_path, sleep=lambda s: None, echo=lambda *_: None) is RunExitCode.COMPLETE


# #283 x #282 (PB0 rebase gate, spec §1 step 4, R13): PR A's composed rule 3
# and #282's U15 drain and U16 terminal fence hold together after the merge.


def _measure_pass_closed_unfinished(out, generation="g-u16"):
    """A measure pass whose finalizer stamped the aggregate proof, then closed its fence failed.

    The order the SLURM measure finalizer takes (``_run_finalize``, U16):
    ``aggregate_measurements`` under the epoch, then
    ``mark_generation_failed(..., closed_by=FENCE_CLOSED_BY_FINALIZER)``.
    """
    from phenotypic._cli._cli_output_manager import aggregate_measurements

    _resubmit(out, generation)
    aggregate_measurements(
        output_dir=out, dataset_names=["ds"], execution_epoch=generation
    )
    assert _cli_wait.finished_run_outcome(out, generation).code is RunExitCode.COMPLETE
    mark_generation_failed(
        out,
        generation,
        "1 image(s) of this measure pass were neither republished nor journalled.",
        closed_by=FENCE_CLOSED_BY_FINALIZER,
    )
    return generation


def test_finished_run_outcome_is_5_for_a_finalizer_fence_with_terminal_status(
    finished_tiny_run,
):
    out = finished_tiny_run
    generation = _measure_pass_closed_unfinished(out)
    outcome = _cli_wait.finished_run_outcome(out, generation)
    assert outcome.code is RunExitCode.ENDED_UNPUBLISHED
    assert outcome.failed_images is None


def test_the_u16_line_is_not_shadowed_by_the_published_proof_variant(
    finished_tiny_run, ledgered_jobs_ended
):
    # The submission did publish (its marker carries the epoch), so PR A's
    # D14 arm would print the gap wording; the finalizer's own reason wins.
    out = finished_tiny_run
    generation = _measure_pass_closed_unfinished(out)
    assert _cli_wait._proof_published_by(out, generation) is not None
    code, lines = _wait_quietly(out)
    assert code is RunExitCode.ENDED_UNPUBLISHED
    assert any(
        "ended unfinished" in line and "neither republished nor journalled" in line
        for line in lines
    ), lines
    assert not [line for line in lines if "no longer cover" in line]


def test_waiter_reports_dispatch_failure_during_scheduler_query(
    finished_tiny_run, monkeypatch
):
    out = finished_tiny_run
    generation = "g-dispatch"
    _resubmit(out, generation)

    def scheduler_ends_job(job_id):
        mark_generation_failed(
            out, generation, "sbatch refused chunk", closed_by="dispatcher"
        )
        return False

    monkeypatch.setattr(
        _cli_staged_orchestration, "scheduler_job_is_active", scheduler_ends_job
    )
    code, lines = _wait_quietly(out)

    assert code is RunExitCode.ENDED_UNPUBLISHED
    assert any("sbatch refused chunk" in line for line in lines)
    assert not any("cancelled" in line or "finalizer log" in line for line in lines)


def test_a_cancel_keeps_its_line_over_a_later_terminal_error(
    finished_tiny_run, ledgered_jobs_ended
):  # merge review I2, mutant M5
    """A cancel outranks the U16 line, even when the fence carries an error.

    ``_cli_slurm_lifecycle`` failure teardown calls ``cancel_generation``,
    then ``mark_generation_failed(..., terminal_error)``: a fence closed with
    no ``closed_by`` that carries a ``terminal_status`` and
    ``terminal_error``. The submission was cancelled, so the line says so,
    never "ended unfinished" with the teardown's error.
    """
    import subprocess

    out = finished_tiny_run
    generation = "g-cancel-then-fail"
    _resubmit(out, generation)
    cancel_generation(
        out,
        generation,
        run_command=lambda c, **k: subprocess.CompletedProcess(c, 0, "", ""),
    )
    assert mark_generation_failed(out, generation, "boom") is True
    lifecycle = load_slurm_lifecycle(out)
    assert lifecycle["terminal_error"] == "boom"
    assert "closed_by" not in lifecycle
    assert _cli_wait._cancelled(out, generation) is True

    code, lines = _wait_quietly(out)

    assert code is RunExitCode.ENDED_UNPUBLISHED
    assert any("cancelled before it published" in line for line in lines), lines
    assert not [line for line in lines if "ended unfinished" in line]
    assert not [line for line in lines if "boom" in line]


@pytest.mark.parametrize(
    ("finished_with_failures", "expected"),
    [
        (1, RunExitCode.COMPLETE_WITH_FAILURES),
        (None, RunExitCode.ENDED_UNPUBLISHED),
    ],
)
def test_the_ledger_drain_keeps_the_composed_rule_3_outcome(
    monkeypatch, tmp_path, finished_with_failures, expected
):
    # Rule 3 is decided once (with the sdk_ verdict as a value), frozen, and
    # returned only after the generation's ledgered jobs have ended (U15).
    snapshot = RunSnapshot(
        "failed",
        accepted=2,
        verified=1,
        failed=1,
        finished_with_failures=finished_with_failures,
    )
    _patch_seams(
        monkeypatch,
        completion=snapshot,
        jobs=[NONE],
        published=lambda d, g: True,
    )
    drains = iter([LIVE, NONE])
    asked = []
    monkeypatch.setattr(
        _cli_wait,
        "_ledgered_jobs",
        lambda d, g: asked.append(g) or next(drains),
    )
    code, lines = _wait_quietly(tmp_path)
    assert code is expected
    assert asked == ["g", "g"]
    waiting = [line for line in lines if "waiting for this submission's ledgered jobs" in line]
    assert len(waiting) == 1 and expected.name in waiting[0]


def test_the_exit_5_line_is_read_at_the_deciding_poll(monkeypatch, tmp_path):
    # Merge review m2: the outcome is frozen at the deciding poll, and so is
    # the line that explains it. A proof that appears during the U15 drain
    # does not turn "published nothing" into the published-outputs variant.
    _patch_seams(
        monkeypatch,
        completion=RunSnapshot("complete"),
        jobs=[NONE],
        published=lambda d, g: False,
    )
    proofs = iter([None, {"execution_epoch": "g"}])
    monkeypatch.setattr(
        _cli_wait, "_proof_published_by", lambda d, g: next(proofs)
    )
    drains = iter([LIVE, NONE])
    monkeypatch.setattr(_cli_wait, "_ledgered_jobs", lambda d, g: next(drains))

    code, lines = _wait_quietly(tmp_path)

    assert code is RunExitCode.ENDED_UNPUBLISHED
    assert any("published nothing" in line for line in lines), lines
    assert not [line for line in lines if "no longer cover" in line]
    assert next(proofs) == {"execution_epoch": "g"}  # asked once, at the decision


def test_the_u16_line_needs_this_submissions_own_fence(tmp_path):
    # Merge review m1: a terminal_error on another generation's fence (a run
    # started while this one's trailing controller drained) is not this
    # submission's reason, as `_published` already requires.
    initialize_slurm_lifecycle(tmp_path, generation="g-other", mode="measure")
    assert mark_generation_failed(tmp_path, "g-other", "someone else's") is True

    line = _cli_wait._unpublished_line(
        tmp_path, cancelled=False, generation="g-mine"
    )
    assert "ended unfinished" not in line and "someone else's" not in line

    own = _cli_wait._unpublished_line(
        tmp_path, cancelled=False, generation="g-other"
    )
    assert "ended unfinished: someone else's" in own


# #282 PB5 / PB3 T3 (altitude A4): ``FinishedRunOutcome`` carries the seams
# the SLURM observer needs -- this generation's failure count, whether its
# fence was cancelled, and its ``terminal_error`` -- from the one snapshot
# and ONE fence read the code was decided on, so the observer imports nothing
# private from this module and never re-reads the fence.


def test_finished_run_outcome_carries_the_seams_from_one_read(
    finished_tiny_run, monkeypatch
):
    from phenotypic._cli._cli_failure_tracker import (
        MEASURE_FAILURE_STAGE,
        append_terminal_failure,
    )

    out = finished_tiny_run
    generation = _measure_pass_closed_unfinished(out)
    assert append_terminal_failure(
        out,
        work_id="measure-work-x",
        dataset="ds",
        relative_image_path="ds/x.tif",
        failed_stage=MEASURE_FAILURE_STAGE,
        exception=ValueError("planted"),
        attempt_id="attempt",
        lifecycle_epoch=generation,
    )
    fence_reads = count_calls(
        monkeypatch,
        "phenotypic._cli._cli_slurm_lifecycle.load_slurm_lifecycle",
    )

    outcome = _cli_wait.finished_run_outcome(out, generation)

    assert fence_reads == [1]
    assert outcome == _cli_wait.FinishedRunOutcome(
        RunExitCode.ENDED_UNPUBLISHED,
        None,
        generation_failures=1,
        cancelled=False,
        terminal_error=(
            "1 image(s) of this measure pass were neither republished nor "
            "journalled."
        ),
    )


def test_finished_run_outcome_reports_a_cancel_without_a_terminal_error(tmp_path):
    import subprocess

    from tests._output_layout import build_run_with_failures

    out = build_run_with_failures(tmp_path)
    initialize_slurm_lifecycle(out, generation="g-cancelled", mode="full")
    cancel_generation(
        out,
        "g-cancelled",
        run_command=lambda c, **k: subprocess.CompletedProcess(c, 0, "", ""),
    )

    outcome = _cli_wait.finished_run_outcome(out, "g-cancelled")

    assert (outcome.code, outcome.generation_failures) == (
        RunExitCode.ENDED_UNPUBLISHED,
        0,
    )
    assert (outcome.cancelled, outcome.terminal_error) == (True, None)


def test_finished_run_outcome_never_lends_another_generations_terminal_error(
    tmp_path,
):
    # Merge review m1, as `_unpublished_line` holds it: a terminal_error on a
    # fence another invocation now owns is not this generation's reason.
    initialize_slurm_lifecycle(tmp_path, generation="g-other", mode="measure")
    assert mark_generation_failed(tmp_path, "g-other", "someone else's") is True

    assert _cli_wait.finished_run_outcome(tmp_path, "g-mine").terminal_error is None
    assert (
        _cli_wait.finished_run_outcome(tmp_path, "g-other").terminal_error
        == "someone else's"
    )
    assert _cli_wait.finished_run_outcome(tmp_path, None).terminal_error is None


def test_a_terminal_status_without_an_error_lends_no_text(tmp_path):
    initialize_slurm_lifecycle(tmp_path, generation="g", mode="measure")
    assert mark_generation_failed(tmp_path, "g", "") is True

    assert _cli_wait.finished_run_outcome(tmp_path, "g").terminal_error is None


def test_a_terminal_error_needs_a_terminal_status(tmp_path):
    # The reason is the fence's only while the fence says the generation
    # failed: a `terminal_error` left on a fence with no `terminal_status`
    # (hand-repaired, or a writer that set one key) is not this run's reason.
    from phenotypic._cli._cli_slurm_lifecycle import lifecycle_state_path
    from phenotypic.sdk_ import atomic_write_json

    initialize_slurm_lifecycle(tmp_path, generation="g", mode="measure")
    assert mark_generation_failed(tmp_path, "g", "the pass ended unfinished") is True
    assert _cli_wait.finished_run_outcome(tmp_path, "g").terminal_error == (
        "the pass ended unfinished"
    )
    fence = load_slurm_lifecycle(tmp_path)
    del fence["terminal_status"]
    atomic_write_json(lifecycle_state_path(tmp_path), fence)

    assert _cli_wait.finished_run_outcome(tmp_path, "g").terminal_error is None
