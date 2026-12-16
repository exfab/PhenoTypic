"""Verify the types and members shown in the rendered operation API."""

from pathlib import Path

import pytest


_EXTENSION_DIR = (
    Path(__file__).resolve().parents[3] / "docs" / "source" / "_extensions"
)
_TEMPLATE_DIR = _EXTENSION_DIR.parent / "_templates"


def test_formatter_unwraps_tuned_types_and_preserves_unrelated_annotations(
    monkeypatch,
):
    pytest.importorskip("sphinx")
    monkeypatch.syspath_prepend(str(_EXTENSION_DIR))
    from typehint_formatter import _without_tune_spec

    assert _without_tune_spec(
        "(value: ~typing.Annotated[tuple[int, int], TuneSpec(categories=((1, 2),)), Extra], "
        "label: Annotated[str, Extra], "
        "name: str = 'Annotated[int, TuneSpec()]')"
    ) == (
        "(value: tuple[int, int], label: Annotated[str, Extra], "
        "name: str = 'Annotated[int, TuneSpec()]')"
    )


def test_operation_api_shows_input_types_and_hides_pydantic_members(tmp_path):
    pytest.importorskip("sphinx")
    pytest.importorskip("sphinx_design")
    from sphinx import addnodes
    from sphinx.application import Sphinx
    from sphinx.util.docutils import docutils_namespace

    from phenotypic.correction import CropImage
    from phenotypic.detect import FilFinderDetector
    from phenotypic.sdk_.typing_ import TuneSpec

    source = tmp_path / "source"
    source.mkdir()
    (source / "conf.py").write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(_EXTENSION_DIR)!r})\n"
        'extensions = ["sphinx.ext.autodoc", "sphinx.ext.autosummary", '
        '"sphinx.ext.napoleon", "sphinx_design", "operation_members", '
        '"typehint_formatter"]\n'
        f"templates_path = [{str(_TEMPLATE_DIR)!r}]\n"
        "autosummary_generate = True\n"
        'autodoc_default_options = {"inherited-members": True, '
        '"special-members": "__iter__"}\n'
        'autodoc_typehints = "both"\n'
        'autodoc_typehints_format = "short"\n',
        encoding="utf-8",
    )
    (source / "index.rst").write_text(
        "Operation API\n"
        "=============\n\n"
        ".. autosummary::\n"
        "   :toctree: api\n"
        "   :template: class.rst\n\n"
        "   phenotypic.correction.CropImage\n"
        "   phenotypic.detect.FilFinderDetector\n"
        "   phenotypic.enhance.BlurGauss\n"
        "   phenotypic.measure.MeasureSize\n"
        "   phenotypic.ImagePipeline\n",
        encoding="utf-8",
    )
    with docutils_namespace():
        app = Sphinx(
            source, source, tmp_path / "html", tmp_path / "doctrees", "html"
        )
        app.build()

    def signatures_for(qualified_name):
        doctree = app.env.get_doctree(f"api/{qualified_name}")
        signatures = {
            node["fullname"]: node.astext()
            for node in doctree.findall(addnodes.desc_signature)
        }
        return doctree, signatures

    cropper = "phenotypic.correction.CropImage"
    doctree, signatures = signatures_for(cropper)
    for name in ("left", "right", "top", "bottom"):
        assert f"{name}: int | None = None" in signatures["CropImage"]
        assert signatures[f"CropImage.{name}"] == f"{name}: int | None"
        assert f"{name} (int | None)" in doctree.astext()
        assert any(
            isinstance(item, TuneSpec)
            for item in CropImage.model_fields[name].metadata
        )
    assert "TuneSpec" not in doctree.astext()
    blur_doc, blur_signatures = signatures_for("phenotypic.enhance.BlurGauss")
    assert "sigma: float = 2.0" in blur_signatures["BlurGauss"]
    assert "TuneSpec" not in blur_doc.astext()
    detector_doc, detector_signatures = signatures_for(
        "phenotypic.detect.FilFinderDetector"
    )
    assert (
        "branch_threshold_px: float | None = None"
        in detector_signatures["FilFinderDetector"]
    )
    assert (
        detector_signatures["FilFinderDetector.branch_threshold_px"]
        == "branch_threshold_px: float | None"
    )
    assert "branch_threshold_px (float | None)" in detector_doc.astext()
    assert "TuneSpec" not in detector_doc.astext()
    assert any(
        isinstance(item, TuneSpec)
        for item in FilFinderDetector.model_fields[
            "branch_threshold_px"
        ].metadata
    )

    members = ("__init__", "__iter__", "model_dump", "model_fields")
    for qualified_name, method in (
        (cropper, "apply"),
        ("phenotypic.measure.MeasureSize", "measure"),
    ):
        cls = qualified_name.rsplit(".", 1)[-1]
        _, signatures = signatures_for(qualified_name)
        stub = (source / "api" / f"{qualified_name}.rst").read_text(
            encoding="utf-8"
        )
        assert f"{cls}.{method}" in signatures
        assert f"~{cls}.{method}" in stub
        for member in members:
            assert f"{cls}.{member}" not in signatures
            assert f"~{cls}.{member}" not in stub

    _, pipeline_signatures = signatures_for("phenotypic.ImagePipeline")
    for member in ("__iter__", "model_dump", "model_fields"):
        assert f"ImagePipeline.{member}" in pipeline_signatures
    pipeline_stub = (
        source / "api" / "phenotypic.ImagePipeline.rst"
    ).read_text(encoding="utf-8")
    assert "~ImagePipeline.model_dump" in pipeline_stub
