"""Every mounted pipeline surface lists pipelines and nothing else (spec PA6, plan review I4).

The canonical typed suffixes all end in ``.json`` (``x.pht-tune.json``,
``x.pht-op.json``, ``x.pht-cc.json``), and plain ``.json`` is a legacy pipeline
suffix, so a surface that filters by ``PIPELINE_CONFIG_SUFFIXES`` alone offers a
tuning spec as a pipeline. Each test drives the surface's real entry point, not
the shared ``directory_tree``, so a caller that forgets the predicate fails here.

The fixture folder carries every spelling: the three pipeline names (canonical,
legacy typed, plain V1) must stay listed, which is the legacy-name read check
for this surface family.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pytest

pytest.importorskip("dash")
pytest.importorskip("dash_bootstrap_components")

PIPELINE_NAMES = {"a.pht-pipe.json", "b.json.pht-pipe", "c.json"}
NON_PIPELINE_NAMES = {
    "s.pht-tune.json",
    "t.json.pht-tune",
    "o.pht-op.json",
    "k.pht-cc.json",
}


def _seed(root: Path) -> None:
    for name in PIPELINE_NAMES | NON_PIPELINE_NAMES:
        (root / name).write_text("{}", encoding="utf-8")


def _listed_names(node: Any) -> set[str]:
    """Return the file names a rendered tree offers for selection."""
    names: set[str] = set()

    def walk(item: Any) -> None:
        children = getattr(item, "children", None)
        if isinstance(children, (list, tuple)):
            for child in children:
                walk(child)
        elif children is not None:
            walk(children)
        nid = getattr(item, "id", None)
        if isinstance(nid, dict) and nid.get("kind") == "file":
            names.add(Path(nid["path"]).name)

    if isinstance(node, (list, tuple)):
        for item in node:
            walk(item)
    else:
        walk(node)
    return names


@pytest.fixture(scope="module")
def registry():
    from phenotypic._gui._operation_registry import OperationRegistry

    reg = OperationRegistry()
    reg.discover()
    return reg


def _builder_render_tree_body(root: Path, monkeypatch, registry) -> Any:
    """The builder's Load picker, JSON page, re-rendered on navigation.

    Goes through ``render_load_picker``, the callback that calls
    ``_render_tree_body`` (``builder/_callbacks.py``).
    """
    from phenotypic._gui.builder import _preview_cache as pc
    from phenotypic._gui.builder._app import create_app

    monkeypatch.setattr(pc, "preview_cache_root", lambda: root / ".preview-cache")
    app = create_app(image_root=root, registry=registry)
    callback = next(
        spec["callback"].__wrapped__
        for spec in app.callback_map.values()
        if getattr(spec.get("callback"), "__wrapped__", None) is not None
        and spec["callback"].__wrapped__.__name__ == "render_load_picker"
    )
    with app.server.app_context():
        return callback("json", str(root))


def _builder_initial_tree_body(root: Path, monkeypatch, registry) -> Any:
    """The builder's Load picker, JSON page, as first mounted.

    Goes through ``_json_page``, which calls ``_initial_tree_body``
    (``builder/_modal_browser.py``).
    """
    from phenotypic._gui.builder._modal_browser import _json_page

    return _json_page(root)


def _run_console_pipeline_tree(root: Path, monkeypatch, registry) -> Any:
    """The run console's own pipeline picker (``run_console/_form.py``)."""
    from phenotypic._gui.run_console._form import render_pipeline_tree
    from phenotypic._gui.shell._sandbox import SandboxRoot

    return render_pipeline_tree(SandboxRoot.from_path(root))


RENDERERS: dict[str, Callable[..., Any]] = {
    "builder_render_tree_body": _builder_render_tree_body,
    "builder_initial_tree_body": _builder_initial_tree_body,
    "run_console_pipeline_tree": _run_console_pipeline_tree,
}


@pytest.mark.parametrize("render", sorted(RENDERERS))
def test_every_pipeline_picker_hides_a_tune_spec(
    tmp_path: Path, monkeypatch, registry, render: str
) -> None:
    _seed(tmp_path)

    listed = _listed_names(RENDERERS[render](tmp_path, monkeypatch, registry))

    assert listed == PIPELINE_NAMES


def _handoff_banner(tmp_path: Path) -> Callable[..., Any]:
    from phenotypic._gui.run_console._app import create_app
    from phenotypic._gui.shell._sandbox import SandboxRoot

    app = create_app(SandboxRoot.from_path(tmp_path))
    return next(
        spec["callback"].__wrapped__
        for spec in app.callback_map.values()
        if getattr(spec.get("callback"), "__wrapped__", None) is not None
        and spec["callback"].__wrapped__.__name__ == "populate_handoff_banner"
    )


@pytest.mark.parametrize(
    "name,can_set_pipeline",
    [
        ("a.pht-pipe.json", True),
        ("b.json.pht-pipe", True),
        ("c.json", True),
        ("s.pht-tune.json", False),
        ("o.pht-op.json", False),
        ("k.pht-cc.json", False),
    ],
)
def test_the_run_console_handoff_offers_set_as_pipeline_only_for_a_pipeline(
    tmp_path: Path, name: str, can_set_pipeline: bool
) -> None:
    """The suffix arm of the run console's pipeline check (``_callbacks.py``).

    The classifier's ``has_pipeline_json`` is absent from the selection, so the
    suffix test alone decides whether "Set as pipeline" is enabled.
    """
    populate = _handoff_banner(tmp_path)
    selection = {"path": str(tmp_path / name), "is_dir": False, "capabilities": {}}

    _style, _label, pipeline_disabled, _input, _output = populate(selection)

    assert pipeline_disabled is (not can_set_pipeline)
