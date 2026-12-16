"""
Sphinx extension to format type hints consistently.
"""

import re
from io import StringIO
from tokenize import NAME, OP, TokenError, generate_tokens

from docutils import nodes
from sphinx.ext.autodoc import AttributeDocumenter


# Pattern that matches top-level phenotypic subpackages whose import names
# end in a trailing underscore (``phenotypic.sdk_``, ``phenotypic.abc_``)
# when they appear in a fully qualified Python path
# (i.e. followed by a dot). docutils reads the trailing underscore as a
# hyperlink-reference marker (``name_`` -> reference to target ``name``) and
# emits ``WARNING: Unknown target name: "phenotypic.<pkg>"`` for every
# autodoc-generated ``:type:`` field that mentions these subpackages (the
# dataclasses in ``phenotypic.sdk_.branch_pathfinding._dataclasses`` are
# the canonical trigger). Escaping the underscore (``tools\_``) keeps the
# rendered output identical while stopping docutils from parsing it as a
# reference.
_UNDERSCORE_PKG_RE = re.compile(r"phenotypic\.(\w+)_(?=\.)")
_ANNOTATED_RE = re.compile(
    r"(?<![\w.])(?:~?typing(?:_extensions)?\.)?Annotated\["
)
_TUNE_SPEC_RE = re.compile(
    r"(?:~?phenotypic\.(?:sdk_\.typing_|tune)\.)?TuneSpec\("
)


def _annotation_arguments(text: str) -> tuple[list[str], int]:
    """Split a generated ``[type, metadata, ...]`` at its outer commas."""
    depth = 0
    start = 1
    args = []
    for token in generate_tokens(StringIO(text).readline):
        if token.type != OP:
            continue
        offset = token.start[1]
        if depth == 1 and token.string in {",", "]"}:
            argument = text[start:offset].strip()
            if argument:
                args.append(argument)
            if token.string == "]":
                return args, offset + 1
            start = offset + 1
        elif token.string in {"[", "(", "{"}:
            depth += 1
        elif token.string in {"]", ")", "}"}:
            depth -= 1
    raise TokenError("Unclosed Annotated type")


def _without_tune_spec(text: str) -> str:
    """Hide tuning metadata in Sphinx type text while retaining the input type."""
    if "TuneSpec(" not in text:
        return text

    try:
        type_offsets = {
            token.end[1]
            for token in generate_tokens(StringIO(text).readline)
            if token.type == NAME and token.string == "Annotated"
        }
    except TokenError:
        return text

    for match in reversed(list(_ANNOTATED_RE.finditer(text))):
        opening = match.end() - 1
        if opening not in type_offsets:
            continue
        try:
            args, length = _annotation_arguments(text[opening:])
        except TokenError:
            continue
        metadata = args[1:]
        visible = [item for item in metadata if not _TUNE_SPEC_RE.match(item)]
        if visible == metadata:
            continue
        replacement = args[0]
        if visible:
            replacement = (
                match.group() + ", ".join([replacement, *visible]) + "]"
            )
        text = text[: match.start()] + replacement + text[opening + length :]
    return text


class _AttributeDocumenter(AttributeDocumenter):
    """Format types emitted directly in generated attribute directives."""

    def add_line(self, line: str, source: str, *lineno: int) -> None:
        """Hide tuning metadata in the directive's type option."""
        if line.startswith("   :type: "):
            line = _without_tune_spec(line)
        super().add_line(line, source, *lineno)


def setup(app):
    """
    Setup function for the extension.
    """
    # Connect to the autodoc-process-signature event
    app.connect("autodoc-process-signature", process_signature)
    app.add_autodocumenter(_AttributeDocumenter, override=True)
    # Run after autodoc adds its generated parameter and return type fields.
    app.connect(
        "object-description-transform", format_type_fields, priority=600
    )
    # Connect to autodoc-process-docstring to escape trailing underscores in
    # fully qualified type paths (see _UNDERSCORE_PKG_RE docstring).
    app.connect("autodoc-process-docstring", escape_underscore_package_refs)

    return {
        "version": "0.2",
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }


def process_signature(
    app, what, name, obj, options, signature, return_annotation
):
    """
    Process the signature to clean up type hints.
    """
    # Define replacements for common problematic type hints
    replacements = {
        "matplotlib.axes._axes.Axes": "matplotlib.axes.Axes",
        "<class 'matplotlib.axes._axes.Axes'>": "matplotlib.axes.Axes",
        "matplotlib.figure.Figure": "matplotlib.figure.Figure",
        "<class 'matplotlib.figure.Figure'>": "matplotlib.figure.Figure",
    }

    # Process return annotation
    if return_annotation:
        return_annotation = _without_tune_spec(return_annotation)
        for old, new in replacements.items():
            if old in return_annotation:
                return_annotation = return_annotation.replace(old, new)

    # Process signature
    if signature:
        signature = _without_tune_spec(signature)
        for old, new in replacements.items():
            if old in signature:
                signature = signature.replace(old, new)

    return signature, return_annotation


def format_type_fields(app, domain, objtype, contentnode):
    """Hide tuning metadata in the Python domain's generated type fields."""
    if domain != "py":
        return

    for field_list in contentnode.children:
        if not isinstance(field_list, nodes.field_list):
            continue
        for name, body in field_list:
            field_kind = name.astext().split(maxsplit=1)[0]
            if field_kind not in {"type", "rtype", "vartype"}:
                continue
            for text in body.findall(nodes.Text):
                formatted = _without_tune_spec(str(text))
                if formatted != text:
                    text.parent.replace(text, nodes.Text(formatted))


def escape_underscore_package_refs(app, what, name, obj, options, lines):
    """Escape trailing-underscore phenotypic subpackages in type paths.

    Autodoc emits ``:type:`` field bodies as raw text. When the type is
    fully qualified under ``phenotypic.<pkg>_.<subpkg>...`` docutils reads
    the trailing underscore as an anonymous hyperlink reference and fails
    to resolve it, producing a ``WARNING: Unknown target name:
    "phenotypic.<pkg>"`` warning. Rewriting ``<pkg>_.`` to ``<pkg>\\_.``
    keeps the rendered text identical while neutralising the reference
    parse.
    """
    for i, line in enumerate(lines):
        if _UNDERSCORE_PKG_RE.search(line):
            lines[i] = _UNDERSCORE_PKG_RE.sub(r"phenotypic.\1\\_", line)
