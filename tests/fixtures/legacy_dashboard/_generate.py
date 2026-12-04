"""Generate the frozen pre-#283 SLURM dashboard that the download-upgrade tests read.

Run as a script to rebuild ``slurm_dashboard_pre_tsv.html`` beside this file::

    uv run python tests/fixtures/legacy_dashboard/_generate.py

The page is the output of the **real** dashboard generator as it stood
immediately before #283 PA3 T1 (``c8243524e^``), the commit that moved the
download tab from ``measurements.csv`` to ``measurements.tsv``. The generator
module is read from git at that commit and executed, so the fixture is the old
producer's bytes rather than a page derived from the current template by
undoing the upgrade (review of ``64bc246ca``, m10: such a derivation is
circular, because it inverts the very replacements under test).

The logo data URI is blanked to keep the fixture small; the download block,
the only part the upgrade touches, is byte-for-byte the old producer's.

A regeneration at any commit gives the same bytes, because the source is
pinned to ``c8243524e^`` rather than read from the working tree.
"""

from __future__ import annotations

import subprocess
import types
from pathlib import Path

_LEGACY_COMMIT = "c8243524e^"
_GENERATOR = "src/phenotypic/_cli/_dashboard/_generator.py"
_TARGET = Path(__file__).resolve().parent / "slurm_dashboard_pre_tsv.html"


def build_legacy_slurm_dashboard() -> str:
    """Return the SLURM dashboard HTML the pre-#283 generator produced."""
    repo = Path(__file__).resolve().parents[3]
    source = subprocess.run(
        ["git", "show", f"{_LEGACY_COMMIT}:{_GENERATOR}"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    module = types.ModuleType("legacy_dashboard_generator")
    exec(compile(source, f"{_LEGACY_COMMIT}:{_GENERATOR}", "exec"), module.__dict__)
    module._load_logo_data_uri = lambda: ""
    return module._build_html("slurm")


if __name__ == "__main__":
    html = build_legacy_slurm_dashboard()
    assert 'id="cmd-csv"' in html and "'deliverables/measurements.csv'" in html
    _TARGET.write_text(html, encoding="utf-8", newline="")
    print(f"wrote {_TARGET} ({len(html.encode('utf-8'))} bytes)")
