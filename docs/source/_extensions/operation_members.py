"""Keep Pydantic internals out of operation member lists in the API docs."""

from dataclasses import dataclass
from importlib import import_module

from pydantic import BaseModel
from sphinx.ext.autodoc import ClassDocumenter, ObjectMember


_PYDANTIC_MEMBERS = frozenset(vars(BaseModel))


def _hidden_members(cls: object) -> frozenset[str]:
    """Return inherited Pydantic names to hide for a documented operation."""
    from phenotypic.abc_ import BaseOperation

    if not isinstance(cls, type) or not issubclass(cls, BaseOperation):
        return frozenset()

    from phenotypic._core._pipeline_parts._image_pipeline_core import (
        ImagePipelineCore,
    )

    if issubclass(cls, ImagePipelineCore):
        return frozenset()
    return _PYDANTIC_MEMBERS


class _OperationClassDocumenter(ClassDocumenter):
    """Filter documented members using the class that owns the API page."""

    def filter_members(
        self, members: list[ObjectMember], want_all: bool
    ) -> list[tuple[str, object, bool]]:
        """Remove Pydantic members before autodoc evaluates inherited members."""
        hidden = _hidden_members(self.object)
        visible = [
            member for member in members if member.__name__ not in hidden
        ]
        return super().filter_members(visible, want_all)


@dataclass(frozen=True)
class _SummaryMemberFilter:
    """A callable autosummary context value that Sphinx can cache."""

    def __call__(self, module: str, objname: str) -> frozenset[str]:
        """Look up the class identified by an autosummary template."""
        cls = import_module(module)
        for part in objname.split("."):
            cls = getattr(cls, part)
        return _hidden_members(cls)


def _configure_autosummary(app, config):
    """Use the same exclusions in autosummary's Methods and Attributes lists."""
    config.autosummary_context["hidden_operation_members"] = (
        _SummaryMemberFilter()
    )


def setup(app):
    """Install operation-specific filters for autodoc and autosummary."""
    app.add_autodocumenter(_OperationClassDocumenter, override=True)
    app.connect("config-inited", _configure_autosummary)
    return {
        "version": "0.1",
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }
