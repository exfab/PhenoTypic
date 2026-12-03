"""Tests for Run Console form discovery and staged-GPU controls."""

from __future__ import annotations

from typing import Any

from phenotypic._gui import _config
from phenotypic._gui.run_console import _form, _ids
from phenotypic._gui.shell._sandbox import SandboxRoot


def test_input_tree_uses_canonical_image_extensions(
    tmp_path, monkeypatch
) -> None:
    captured: dict[str, object] = {}

    def fake_directory_tree(*args: Any, **kwargs: Any) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(_form, "directory_tree", fake_directory_tree)
    sandbox = SandboxRoot.from_path(tmp_path)

    result = _form.render_input_tree(sandbox)

    assert result is not None
    assert captured["extensions"] is _config.IMAGE_EXTS
    assert captured["select_files"] is False
    assert ".cr3" in _config.IMAGE_EXTS
    assert ".raw" not in _config.IMAGE_EXTS


def test_staged_gpu_form_controls_are_mounted_hidden(tmp_path) -> None:
    form = _form.build_form(SandboxRoot.from_path(tmp_path))
    components = list(_walk_components(form))
    by_id = {
        component.id: component
        for component in components
        if getattr(component, "id", None) is not None
    }

    assert by_id[_ids.RC_STAGED_GPU_SECTION].style == {"display": "none"}
    assert by_id[_ids.RC_INPUT_GPU_SHARDS].value == 1
    assert _ids.RC_INPUT_GPU_SLURM in by_id
    cpu_gpu_labels = [
        component
        for component in components
        if getattr(component, "html_for", None)
        == _ids.RC_INPUT_SLURM_GPUS
    ]
    assert len(cpu_gpu_labels) == 1
    assert cpu_gpu_labels[0].children == "CPU-stage GPUs"


def test_staged_gpu_refusal_alert_is_mounted_closed_outside_the_gpu_section(
    tmp_path,
) -> None:
    """The refusal applies in Local mode too, where the GPU section is hidden.

    Mounted inside that section, the alert would be invisible for exactly the
    Local-mode refusals it exists to explain.
    """
    form = _form.build_form(SandboxRoot.from_path(tmp_path))
    by_id = {
        component.id: component
        for component in _walk_components(form)
        if getattr(component, "id", None) is not None
    }

    alert = by_id[_ids.RC_STAGED_GPU_REFUSAL]
    assert alert.is_open is False
    inside_section = {
        getattr(component, "id", None)
        for component in _walk_components(by_id[_ids.RC_STAGED_GPU_SECTION])
    }
    assert _ids.RC_STAGED_GPU_REFUSAL not in inside_section


def test_metadata_preflight_is_visible_and_defaults_to_omit(tmp_path) -> None:
    form = _form.build_form(SandboxRoot.from_path(tmp_path))
    by_id = {
        component.id: component
        for component in _walk_components(form)
        if getattr(component, "id", None) is not None
    }

    assert _ids.RC_METADATA_PREFLIGHT in by_id
    assert by_id[_ids.RC_METADATA_CHOICE].value == "omit"
    assert by_id[_ids.RC_METADATA_ACKNOWLEDGEMENT].value == []


def _by_id(form: Any) -> dict[str, Any]:
    return {
        component.id: component
        for component in _walk_components(form)
        if getattr(component, "id", None) is not None
    }


def _texts(component: Any) -> list[str]:
    return [
        node for node in _walk_components(component) if isinstance(node, str)
    ]


def _parent_of(form: Any, component_id: str) -> Any:
    for node in _walk_components(form):
        children = getattr(node, "children", None)
        if isinstance(children, (list, tuple)) and any(
            getattr(child, "id", None) == component_id for child in children
        ):
            return node
    raise AssertionError(f"{component_id} is not mounted")


def test_the_section_header_and_the_shards_help_name_both_stages(
    tmp_path,
) -> None:
    form = _form.build_form(SandboxRoot.from_path(tmp_path))
    section = _by_id(form)[_ids.RC_STAGED_GPU_SECTION]
    texts = _texts(section)

    assert "GPU stages" in texts
    assert not any("Staged GPU detection" in text for text in _texts(form))
    (shards_help,) = [text for text in texts if "resident model" in text]
    assert "Stage 2" in shards_help and "Stage 4" in shards_help


def test_the_embed_stage_radio_sits_beside_retry_failures(tmp_path) -> None:
    """Always visible: ``gpu`` applies to a local run too (spec PB1, U2)."""
    form = _form.build_form(SandboxRoot.from_path(tmp_path))
    by_id = _by_id(form)

    radio = by_id[_ids.RC_RADIO_EMBED_STAGE]
    assert radio.value == "auto"
    assert [option["value"] for option in radio.options] == [
        "auto",
        "gpu",
        "inline",
    ]
    assert _ids.RC_EMBED_STAGE_HINT in by_id
    flags_row = _parent_of(form, _ids.RC_CHECKS_FLAGS)
    row_ids = {getattr(node, "id", None) for node in _walk_components(flags_row)}
    assert {_ids.RC_RADIO_EMBED_STAGE, _ids.RC_EMBED_STAGE_HINT} <= row_ids
    for hidden in (_ids.RC_COLLAPSE_SLURM, _ids.RC_STAGED_GPU_SECTION):
        inside = {
            getattr(node, "id", None)
            for node in _walk_components(by_id[hidden])
        }
        assert _ids.RC_RADIO_EMBED_STAGE not in inside


def test_the_cli_mode_radio_sits_beside_the_execution_mode(tmp_path) -> None:
    form = _form.build_form(SandboxRoot.from_path(tmp_path))
    radio = _by_id(form)[_ids.RC_RADIO_CLI_MODE]

    assert radio.value == "full"
    assert [option["value"] for option in radio.options] == ["full", "measure"]
    mode_row = _parent_of(form, _ids.RC_RADIO_MODE)
    assert _ids.RC_RADIO_CLI_MODE in {
        getattr(child, "id", None) for child in mode_row.children
    }


def test_the_gpu_textarea_is_debounced(tmp_path) -> None:
    """The launch plan reads it; a keystroke must not re-plan (efficiency 2)."""
    form = _form.build_form(SandboxRoot.from_path(tmp_path))
    assert _by_id(form)[_ids.RC_INPUT_GPU_SLURM].debounce is True


def _walk_components(component: Any):
    yield component
    children = getattr(component, "children", None)
    if isinstance(children, (list, tuple)):
        for child in children:
            yield from _walk_components(child)
    elif children is not None:
        yield from _walk_components(children)
