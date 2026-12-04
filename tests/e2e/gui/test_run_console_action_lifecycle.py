"""Browser regression coverage for Run Console action acknowledgements.

The SLURM-shaped case injects a submitter that fails in memory. No scheduler
command, SSH connection, or fake scheduler executable is used by this module.
"""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

import pytest
from dash import dcc, html
from playwright.sync_api import Page, Route, expect
from werkzeug.serving import make_server

from phenotypic._gui.run_console._app import create_app
from phenotypic._gui.run_console._slurm import (
    SlurmFinishedWithoutSubmission,
    SlurmSubmitError,
    SlurmSubmitResult,
)
from phenotypic._gui.shell._runs_registry import RunRecord
from phenotypic._gui.shell._ids import (
    SHELL_METADATA_CSV_STORE,
    SHELL_SOURCE_IMAGE_ROOT_STORE,
)
from phenotypic._gui.shell._sandbox import SandboxRoot
from phenotypic.sdk_ import gui_launch_owner_path
from tests.e2e.gui.test_run_console import (
    _prepare_action_paths,
    _set_action_controls,
    _wait_for_owner_status,
)


def _mock_submit_failure(
    *_args: object, **_kwargs: object
) -> SlurmSubmitResult | SlurmFinishedWithoutSubmission:
    """Fail at the injected submit seam without invoking scheduler code.

    Typed as the seam's full result union (#283 PA1), so it stands in for
    :func:`~phenotypic._gui.run_console._slurm.submit_slurm` exactly.
    """
    raise SlurmSubmitError("mock submit seam rejected the request")


@contextmanager
def _serve_action_hub(
    root: Path,
    *,
    action_acknowledgement_hook: Callable[[RunRecord], None] | None = None,
) -> Iterator[tuple[str, Path]]:
    """Serve one standalone Run app with injectable acknowledgement timing."""
    sandbox = root / "sandbox"
    sandbox.mkdir()
    plate = sandbox / "plate1"
    plate.mkdir()
    (plate / "image.tif").write_bytes(b"one-image")
    app = create_app(
        SandboxRoot.from_path(sandbox),
        slurm_submitter=_mock_submit_failure,
        action_acknowledgement_hook=action_acknowledgement_hook,
        start_slurm_observer=False,
    )
    app.layout = html.Div(
        [
            dcc.Store(id=SHELL_SOURCE_IMAGE_ROOT_STORE, data=None),
            dcc.Store(id=SHELL_METADATA_CSV_STORE, data=None),
            app.layout,
        ]
    )
    server = make_server(
        "127.0.0.1",
        0,
        app.server,
        threaded=True,
    )
    thread = threading.Thread(
        target=server.serve_forever,
        name="run-action-e2e-server",
        daemon=True,
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", sandbox
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


@pytest.fixture()
def action_hub(tmp_path: Path) -> Iterator[tuple[str, Path]]:
    """Serve a standalone Run app with a no-scheduler submit dependency."""
    with _serve_action_hub(tmp_path) as served:
        yield served


@pytest.fixture()
def slow_ack_action_hub(tmp_path: Path) -> Iterator[tuple[str, Path]]:
    """Delay a post-launch response long enough to exercise uncertainty."""

    def _delay_acknowledgement(_record: RunRecord) -> None:
        time.sleep(6.5)

    with _serve_action_hub(
        tmp_path,
        action_acknowledgement_hook=_delay_acknowledgement,
    ) as served:
        yield served


def _capture_browser_failures(
    page: Page,
) -> tuple[list[str], list[str], list[int]]:
    """Capture page errors and callback-network outcomes for one test."""
    page_errors: list[str] = []
    failed_callbacks: list[str] = []
    callback_statuses: list[int] = []
    page.on("pageerror", lambda error: page_errors.append(str(error)))
    page.on(
        "requestfailed",
        lambda request: (
            failed_callbacks.append(request.url)
            if "_dash-update-component" in request.url
            else None
        ),
    )
    page.on(
        "response",
        lambda response: (
            callback_statuses.append(response.status)
            if "_dash-update-component" in response.url
            else None
        ),
    )
    return page_errors, failed_callbacks, callback_statuses


def test_same_page_validate_then_local_run_records_each_generation(
    page: Page,
    action_hub: tuple[str, Path],
) -> None:
    """Validate and Run share one callback without a same-page silent no-op."""
    hub_url, sandbox = action_hub
    page_errors, failed_callbacks, callback_statuses = (
        _capture_browser_failures(page)
    )
    validate_pipeline, input_dir, validate_output = _prepare_action_paths(
        sandbox,
        name="ValidateAction",
    )
    local_pipeline, _, local_output = _prepare_action_paths(
        sandbox,
        name="LocalAction",
    )
    page.goto(hub_url + "/")
    page.wait_for_selector("#rc-btn-validate")

    _set_action_controls(
        page,
        pipeline=validate_pipeline,
        input_dir=input_dir,
        output_dir=validate_output,
        modes=["local"],
    )
    page.locator("#rc-btn-validate").click()
    validate_owner = _wait_for_owner_status(validate_output, terminal=True)
    expect(page.locator("#rc-action-feedback")).to_contain_text(
        str(validate_owner["generation"])
    )
    expect(page.locator("#rc-btn-cancel")).to_be_disabled(timeout=10_000)

    _set_action_controls(
        page,
        pipeline=local_pipeline,
        input_dir=input_dir,
        output_dir=local_output,
        modes=["local"],
    )
    page.locator("#rc-btn-run").click()
    local_owner = _wait_for_owner_status(local_output, terminal=True)
    expect(page.locator("#rc-action-feedback")).to_contain_text(
        str(local_owner["generation"])
    )
    expect(page.locator("#rc-status-banner")).to_contain_text(
        f"generation={local_owner['generation']}"
    )
    expect(page.locator("#rc-status-banner")).to_contain_text("status=failed")
    expect(page.locator("#rc-btn-cancel")).to_be_disabled(timeout=10_000)
    expect(page.locator("#rc-log-tail")).not_to_have_text("(no log yet)")

    assert validate_owner["generation"] != local_owner["generation"]
    assert page_errors == []
    assert failed_callbacks == []
    assert callback_statuses
    assert all(status < 400 for status in callback_statuses)


def test_fresh_page_mock_submit_seam_records_failed_generation(
    page: Page,
    action_hub: tuple[str, Path],
) -> None:
    """A fresh SLURM-shaped click reaches the injected seam and stays visible."""
    hub_url, sandbox = action_hub
    page_errors, failed_callbacks, callback_statuses = (
        _capture_browser_failures(page)
    )
    pipeline, input_dir, output_dir = _prepare_action_paths(
        sandbox,
        name="MockSubmitAction",
    )
    page.goto(hub_url + "/")
    page.wait_for_selector("#rc-btn-run")
    _set_action_controls(
        page,
        pipeline=pipeline,
        input_dir=input_dir,
        output_dir=output_dir,
        modes=["slurm"],
    )
    page.locator("#rc-btn-run").click()

    owner = _wait_for_owner_status(output_dir, terminal=True)
    assert owner["mode"] == "slurm"
    assert owner["status"] == "failed"
    expect(page.locator("#rc-action-feedback")).to_contain_text(
        str(owner["generation"])
    )
    expect(page.locator("#rc-status-banner")).to_contain_text(
        f"generation={owner['generation']}"
    )
    expect(page.locator("#rc-status-banner")).to_contain_text("status=failed")
    expect(page.locator("#rc-btn-cancel")).to_be_disabled(timeout=10_000)

    assert page_errors == []
    assert failed_callbacks == []
    assert callback_statuses
    assert all(status < 400 for status in callback_statuses)


def test_slow_local_action_acknowledgement_is_uncertain_then_receipted(
    page: Page,
    slow_ack_action_hub: tuple[str, Path],
) -> None:
    """A slow response warns against duplicates without denying the launch."""
    hub_url, sandbox = slow_ack_action_hub
    page_errors, failed_callbacks, callback_statuses = (
        _capture_browser_failures(page)
    )
    pipeline, input_dir, output_dir = _prepare_action_paths(
        sandbox,
        name="SlowLocalAction",
    )
    page.goto(hub_url + "/")
    page.wait_for_selector("#rc-btn-run")
    _set_action_controls(
        page,
        pipeline=pipeline,
        input_dir=input_dir,
        output_dir=output_dir,
        modes=["local"],
    )
    page.locator("#rc-btn-run").click()

    expect(page.locator("#rc-action-feedback")).to_contain_text(
        "launch outcome is unknown; do not submit again",
        timeout=10_000,
    )
    owner = _wait_for_owner_status(output_dir, terminal=True)
    expect(page.locator("#rc-action-feedback")).to_contain_text(
        str(owner["generation"]),
        timeout=10_000,
    )
    assert page_errors == []
    assert failed_callbacks == []
    assert callback_statuses
    assert all(status < 400 for status in callback_statuses)


def test_local_action_response_lost_after_launch_is_uncertain(
    page: Page,
    action_hub: tuple[str, Path],
) -> None:
    """A post-launch lost response never invites a duplicate retry."""
    hub_url, sandbox = action_hub
    page_errors, failed_callbacks, _callback_statuses = (
        _capture_browser_failures(page)
    )
    pipeline, input_dir, output_dir = _prepare_action_paths(
        sandbox,
        name="LostResponseLocalAction",
    )
    aborted = False

    def _drop_action_response_after_fetch(route: Route) -> None:
        nonlocal aborted
        request = route.request
        payload = request.post_data_json if request.post_data else {}
        output = json.dumps(payload.get("output", ""))
        if (
            not aborted
            and request.method == "POST"
            and "rc-store-action-result.data" in output
        ):
            route.fetch()
            aborted = True
            route.abort("failed")
            return
        route.continue_()

    page.route(
        "**/_dash-update-component",
        _drop_action_response_after_fetch,
    )
    page.goto(hub_url + "/")
    page.wait_for_selector("#rc-btn-run")
    _set_action_controls(
        page,
        pipeline=pipeline,
        input_dir=input_dir,
        output_dir=output_dir,
        modes=["local"],
    )
    page.locator("#rc-btn-run").click()
    page.wait_for_timeout(1_000)

    owner = _wait_for_owner_status(output_dir, terminal=True)
    expect(page.locator("#rc-action-feedback")).to_contain_text(
        "launch outcome is unknown; do not submit again",
        timeout=10_000,
    )
    feedback = page.locator("#rc-action-feedback").inner_text()
    assert "retry" not in feedback.lower()
    assert owner["generation"]
    assert gui_launch_owner_path(output_dir).exists()
    assert aborted is True
    assert page_errors == []
    assert any("_dash-update-component" in url for url in failed_callbacks)
