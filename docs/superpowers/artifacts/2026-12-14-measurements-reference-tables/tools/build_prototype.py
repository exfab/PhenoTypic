"""Inline cols.json into template.html, writing the self-contained prototype/index.html."""
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent.parent / "prototype"
template = (here / "template.html").read_text()
data = json.dumps(json.load((here / "cols.json").open()), separators=(",", ":")).replace("</", "<\\/")
marker = "<!--COLS-DATA-->"
if template.count(marker) != 1:
    sys.exit(f"template.html must hold exactly one {marker}")
tag = f'<script id="cols-data" type="application/json">{data}</script>'
(here / "index.html").write_text(template.replace(marker, tag))
print(f"wrote {here / 'index.html'}")
