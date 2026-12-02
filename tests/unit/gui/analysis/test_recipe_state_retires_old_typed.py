"""``RecipeState.save`` leaves one current pipeline file per folder (spec PA6, #281 A4).

Saving publishes the canonical ``pipeline.pht-pipe.json``. An old-typed
``pipeline.json.pht-pipe`` beside it is retired after that publish, as
``QcRecipe._retire_old_typed_sibling`` does; a plain ``pipeline.json`` is never
removed, and a failed publish removes nothing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from phenotypic import ImagePipeline
from phenotypic._gui.analysis import _recipe_state
from phenotypic._gui.analysis._recipe_state import RecipeState
from phenotypic.analysis import EdgeCorrector
from phenotypic.sdk_ import deliverables_dir, pipeline_config_candidates


def _pipeline_json() -> str:
    pipeline = ImagePipeline(
        name="seeded",
        filters={
            "edge": EdgeCorrector(on="Size_Area", groupby=["Metadata_Strain"])
        },
    )
    return pipeline.to_json() or ""


def _seed(output_dir: Path, *names: str) -> None:
    folder = deliverables_dir(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_text(_pipeline_json(), encoding="utf-8")


def test_recipe_save_retires_the_old_typed_pipeline(tmp_path: Path) -> None:
    _seed(tmp_path, "pipeline.json.pht-pipe")
    new, old_typed, _plain = pipeline_config_candidates(tmp_path)

    assert RecipeState.load(tmp_path).save() is True

    assert new.is_file()
    assert new.name == "pipeline.pht-pipe.json"
    assert not old_typed.exists()


def test_recipe_save_never_removes_a_plain_pipeline_json(tmp_path: Path) -> None:
    _seed(tmp_path, "pipeline.json")
    new, _old_typed, plain = pipeline_config_candidates(tmp_path)

    assert RecipeState.load(tmp_path).save() is True

    assert new.is_file()
    assert plain.is_file()


def test_recipe_save_retires_only_the_old_typed_twin_beside_a_plain_one(
    tmp_path: Path,
) -> None:
    _seed(tmp_path, "pipeline.json.pht-pipe", "pipeline.json")
    new, old_typed, plain = pipeline_config_candidates(tmp_path)

    assert RecipeState.load(tmp_path).save() is True

    assert new.is_file()
    assert not old_typed.exists()
    assert plain.is_file()


def test_a_failed_recipe_publish_keeps_the_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path, "pipeline.json.pht-pipe")
    new, old_typed, _plain = pipeline_config_candidates(tmp_path)
    state = RecipeState.load(tmp_path)

    def _refuse(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(_recipe_state, "atomic_write_text", _refuse)

    assert state.save() is False
    assert old_typed.is_file()
    assert not new.exists()


def test_a_failed_retirement_still_reports_the_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The canonical file is on disk and readers resolve it first.

    An unlink that fails after the publish is logged, not raised, so the
    caller is told the edit reached disk.
    """
    _seed(tmp_path, "pipeline.json.pht-pipe")
    new, old_typed, _plain = pipeline_config_candidates(tmp_path)
    state = RecipeState.load(tmp_path)

    class _Unremovable:
        def unlink(self, missing_ok: bool = False) -> None:
            raise PermissionError("read-only folder")

    monkeypatch.setattr(
        _recipe_state, "old_typed_config_sibling", lambda path: _Unremovable()
    )

    assert state.save() is True
    assert new.is_file()
    assert old_typed.is_file()
