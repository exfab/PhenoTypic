"""The public RST cell helpers, and that ``rst_table`` still renders as it did.

``rst_cell_text`` and ``rst_cell_block`` are the public forms of the helpers
``rst_table`` uses to put a description into a list-table cell, exported so the
Measurements reference generator need not import private schema helpers.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

import phenotypic.schema as schema
from phenotypic.schema import SIZE, MeasurementInfo, rst_cell_block, rst_cell_text

_GOLDEN = Path(__file__).parent / "_goldens" / "size_rst_table_b84927738.rst"


def test_rst_cell_text_escapes_and_keeps_roles() -> None:
    text = (
        "Ratio :math:`4\\pi A / P^2` from :class:`~phenotypic.measure.MeasureShape` "
        "and :py:meth:`Image.objects`, as |x| in H\\ :sub:`2`\\ O."
    )
    assert rst_cell_text(text) == (
        "Ratio :math:`4\\pi A / P^2` from ``~phenotypic.measure.MeasureShape`` "
        "and ``Image.objects``, as \\|x\\| in H\\ :sub:`2`\\ O."
    )


def test_rst_cell_text_leaves_plain_text_alone() -> None:
    assert rst_cell_text("Total number of pixels.") == "Total number of pixels."


def test_rst_cell_block_dedents_multiline_desc() -> None:
    desc = """First line of the description,
        continued on an indented source line.

        A second paragraph."""
    assert rst_cell_block(desc, "   ") == [
        "   First line of the description,",
        "   continued on an indented source line.",
        "   ",
        "   A second paragraph.",
    ]


def test_rst_cell_block_of_one_line_is_one_line() -> None:
    assert rst_cell_block("One line.", "  ") == ["  One line."]
    assert rst_cell_block("", "  ") == ["  "]


def test_rst_table_output_is_unchanged() -> None:
    # Captured from SIZE.rst_table() at b84927738, before the helpers went public.
    assert SIZE.rst_table() == _GOLDEN.read_text(encoding="utf-8")


def _old_cell(text: str) -> str:
    """The cell text ``rst_table`` wrote at b84927738, re-derived independently."""
    import re

    safe = {"math", "sub", "sup"}

    def flatten(match: re.Match[str]) -> str:
        return match.group(0) if match.group(1) in safe else f"``{match.group(2)}``"

    escaped = re.sub(r":([a-zA-Z0-9_.:]+):`([^`]+)`", flatten, text).replace("|", r"\|")
    return inspect.cleandoc(escaped).replace("\n", "\n" + " " * 7)


@pytest.mark.parametrize(
    "info",
    [
        value
        for name in schema.__all__
        if isinstance(value := getattr(schema, name), type)
        and issubclass(value, MeasurementInfo)
        and getattr(value, "__members__", None)
    ],
    ids=lambda info: info.__name__,
)
def test_every_description_cell_is_written_as_before(info: type[MeasurementInfo]) -> None:
    table = info.rst_table()
    for member in info:
        assert f"     - {_old_cell(member.desc)}\n" in table + "\n", member.name
