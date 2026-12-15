"""Spike: dump every documented output column and metadata column to JSON (throwaway)."""
import json, re, sys
from pathlib import Path
sys.path.insert(0, "docs/source/_extensions")
import measurements_ref as mr
import phenotypic.schema as schema

def plain(t):
    t = t or ""
    t = re.sub(r":math:`([^`]*)`", r"\1", t)
    t = re.sub(r":[a-z:]+:`~?([^`<]*?)(?:\s*<[^>]*>)?`", r"\1", t)
    t = re.sub(r"``([^`]*)``", r"\1", t)
    t = re.sub(r"\*\*([^*]*)\*\*", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()

pages = mr._operation_pages()
headers = mr._written_headers(pages)
owners = mr._owners(pages)
shared = {e.info: s.heading for s in mr._shared_layout(pages) for e in s.entries}
canon = mr._canonical_docnames(pages)
out, meta = [], []
for info in mr._public_measurement_info_classes():
    if info.__name__ in mr._NOT_IN_OUTPUT_TABLES:
        continue
    is_meta = issubclass(info, schema.MetadataInfo)
    for m in mr._emitted_members(info):
        e = m.entry if hasattr(m, "entry") else None
        cats = sorted(c.name.replace("_", " ").title() for c in (getattr(m, "categories", None) or ()))
        def call(x):
            return x() if callable(x) else x
        unit = getattr(m, "unit", None)
        if unit is None and hasattr(info, "default_unit"):
            unit = call(info.default_unit)
        unit = getattr(unit, "value", unit) or ""
        row = dict(
            column=headers.get(m, m.value if isinstance(m.value, str) else str(m)),
            label=getattr(m, "label", m.name),
            schema=info.__name__,
            desc=plain(getattr(m, "desc", "")),
            tier=(lambda t: getattr(t, "value", t))(
                getattr(m, "resolved_tier", None) if getattr(m, "resolved_tier", None) is not None
                else call(getattr(info, "tier", None))),
            derivation=getattr(m, "derivation_type", None) or "",
            derives_from=getattr(m, "derives_from", None) or "",
            categories=cats,
            unit=unit,
        )
        if is_meta:
            row["owner"] = info.__name__
            row["rembi"] = str(getattr(call(getattr(info, "rembi_module", None)), "value", "") or "")
            meta.append(row)
        else:
            ops = owners.get(info, [])
            row["operations"] = [p.name for p in ops] or (["(shared)"] if info in shared else [])
            row["stage"] = ops[0].group.caption if ops else (shared.get(info) or "Shared")
            out.append(row)
def params(cls):
    props = cls.model_json_schema().get("properties", {})
    rows = []
    for name, spec in props.items():
        typ = spec.get("type") or " | ".join(
            str(a.get("type") or a.get("$ref", "").rsplit("/", 1)[-1] or "?") for a in spec.get("anyOf", []))
        if "enum" in spec:
            typ = " | ".join(map(str, spec["enum"]))
        rows.append(dict(name=name, type=typ or "object", default=repr(spec.get("default", "")) if "default" in spec else "required",
                         desc=plain(spec.get("description", ""))))
    return rows

ops = {}
for pg in pages:
    cls = pg.producer.producer
    ops[pg.name] = dict(group=pg.group.caption, summary=plain(mr._summary(cls)),
                        api=mr._public_path(cls), params=params(cls))
Path(sys.argv[1]).write_text(json.dumps({"outputs": out, "metadata": meta, "operations": ops}, indent=0))
print(len(out), len(meta))
