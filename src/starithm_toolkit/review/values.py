"""The values.json format: every value a study used, where it came from and where the paper uses it.

An assistant writes this file while it does a study; the review screen shows each value next to the paper so the
researcher can approve it, mark it wrong or unsure. Pure Python checks, no dependencies. See values.schema.json.

    {"study": {"title": "Kilonova limits from GCN Circulars"},
     "values": [{"id": "grb211106a-R-limit", "label": "VLT R limit", "value": 26.2, "unit": "Vega mag", "band": "R",
                 "time": "2.92 d", "event": "GRB 211106A", "quantity": "magnitude", "kind": "upper_limit",
                 "source": {"type": "starithm", "circular": 31070, "quote": "R > 26.2 (Vega)"},
                 "used_in": [{"where": "Table 1", "page": 4}, {"where": "Section 3"}]}]}
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

SOURCE_TYPES = ("starithm", "paper", "model", "file", "other")
KINDS = ("detection", "upper_limit", "lower_limit", "measurement", "derived", "parameter", "assumption", "other")
VALUE_FIELDS = {"id", "label", "value", "error", "unit", "band", "time", "event", "quantity", "kind", "source",
                "used_in", "notes", "paper_text"}
SOURCE_FIELDS = {"type", "circular", "arxiv", "doi", "quote", "url", "name", "file"}
USED_IN_FIELDS = {"where", "page"}
SCHEMA_PATH = Path(__file__).resolve().parent / "values.schema.json"
_ARXIV = re.compile(r"^(?:arxiv:)?\s*(\d{4}\.\d{4,5}(?:v\d+)?|[a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)$", re.I)


class ValuesError(ValueError):
    """values.json does not follow the format. `errors` lists every problem, one line each."""

    def __init__(self, errors: list[str], path: str | None = None):
        self.errors = errors
        where = f"{path}: " if path else ""
        super().__init__(f"{where}{len(errors)} problem(s) in values.json:\n- " + "\n- ".join(errors))


def circular_number(c: Any) -> int | None:
    """31070, "31070", "GCN 31070", "GCN-31070", "GCN Circ. 31070" -> 31070."""
    if c is None or isinstance(c, bool):
        return None
    if isinstance(c, int):
        return c if c > 0 else None
    m = re.fullmatch(r"\s*(?:gcn(?:\s*circ(?:ular)?\.?)?[\s\-#:]*)?(\d{1,6})\s*", str(c), re.I)
    return int(m.group(1)) if m else None


def arxiv_id(a: Any) -> str | None:
    """"arXiv:2309.03000", "2309.03000v2", "astro-ph/0601001" -> the bare id."""
    if not isinstance(a, str):
        return None
    m = _ARXIV.match(a.strip())
    return m.group(1) if m else None


def source_links(src: dict) -> dict:
    """The page a reader opens to check the source: the GCN Circular, the arXiv abstract, the DOI, or the given url."""
    out = {}
    n = circular_number(src.get("circular"))
    if n:
        out["circular_url"] = f"https://gcn.nasa.gov/circulars/{n}"
    a = arxiv_id(src.get("arxiv"))
    if a:
        out["arxiv_url"] = f"https://arxiv.org/abs/{a}"
    if isinstance(src.get("doi"), str) and src["doi"].strip():
        out["doi_url"] = "https://doi.org/" + re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", src["doi"].strip(), flags=re.I)
    if isinstance(src.get("url"), str) and re.match(r"^https?://", src["url"].strip()):
        out["url"] = src["url"].strip()
    return out


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _check_value(v: Any, i: int, errors: list[str], warnings: list[str]) -> None:
    tag = f"values[{i}]"
    if not isinstance(v, dict):
        errors.append(f"{tag}: each value must be an object, got {type(v).__name__}")
        return
    vid = v.get("id")
    if not isinstance(vid, str) or not vid.strip():
        errors.append(f"{tag}: 'id' is required: a short string that stays the same when the study is rerun "
                      "(e.g. \"grb211106a-R-2.92d\"); verdicts are kept by id")
    else:
        tag = f"values[{i}] (id {vid!r})"
    if "value" not in v:
        errors.append(f"{tag}: 'value' is required (a number, or a string such as \"0.39-0.41\")")
    elif not (_is_num(v["value"]) or isinstance(v["value"], str)):
        errors.append(f"{tag}: 'value' must be a number or a string, got {type(v['value']).__name__}")
    if "error" in v and v["error"] is not None:
        e = v["error"]
        ok = _is_num(e) or isinstance(e, str) or (isinstance(e, list) and len(e) == 2 and all(_is_num(x) for x in e))
        if not ok:
            errors.append(f"{tag}: 'error' must be a number, [minus, plus] or a string")
    for k in ("label", "unit", "band", "event", "quantity", "notes", "paper_text"):
        if v.get(k) is not None and not isinstance(v[k], str):
            errors.append(f"{tag}: '{k}' must be a string")
    if v.get("time") is not None and not (isinstance(v["time"], str) or _is_num(v["time"])):
        errors.append(f"{tag}: 'time' must be a string such as \"2.92 d\" (or a number)")
    if v.get("kind") is not None and v["kind"] not in KINDS:
        errors.append(f"{tag}: 'kind' must be one of {', '.join(KINDS)}; got {v['kind']!r}")
    extra = set(v) - VALUE_FIELDS
    if extra:
        warnings.append(f"{tag}: unknown field(s) {', '.join(sorted(extra))} are shown but not checked")

    src = v.get("source")
    if not isinstance(src, dict):
        errors.append(f"{tag}: 'source' is required: an object with 'type' ({'|'.join(SOURCE_TYPES)}) "
                      "and the circular / arxiv / quote it came from")
    else:
        t = src.get("type")
        if t not in SOURCE_TYPES:
            errors.append(f"{tag}: source.type must be one of {', '.join(SOURCE_TYPES)}; got {t!r}")
        if t == "starithm" and circular_number(src.get("circular")) is None:
            errors.append(f"{tag}: a starithm source needs source.circular, the GCN Circular number (e.g. 31070)")
        if src.get("circular") is not None and circular_number(src.get("circular")) is None:
            errors.append(f"{tag}: source.circular {src['circular']!r} is not a GCN Circular number")
        if src.get("arxiv") is not None and arxiv_id(src.get("arxiv")) is None:
            errors.append(f"{tag}: source.arxiv {src['arxiv']!r} is not an arXiv id (e.g. 2309.03000)")
        if t == "paper" and not (src.get("arxiv") or src.get("doi") or src.get("url")):
            errors.append(f"{tag}: a paper source needs source.arxiv, source.doi or source.url")
        for k in ("quote", "url", "name", "file", "doi"):
            if src.get(k) is not None and not isinstance(src[k], str):
                errors.append(f"{tag}: source.{k} must be a string")
        if t in ("starithm", "paper") and not src.get("quote"):
            warnings.append(f"{tag}: no source.quote; the reviewer cannot see the sentence the value came from")
        extra = set(src) - SOURCE_FIELDS
        if extra:
            warnings.append(f"{tag}: unknown source field(s) {', '.join(sorted(extra))}")

    used = v.get("used_in")
    if used is None or used == []:
        warnings.append(f"{tag}: no 'used_in'; it is grouped under \"Not placed\"")
    elif not isinstance(used, list):
        errors.append(f"{tag}: 'used_in' must be a list such as [{{\"where\": \"Table 1\", \"page\": 4}}]")
    else:
        for j, u in enumerate(used):
            if isinstance(u, str):
                continue  # "Table 1" is accepted as {"where": "Table 1"}
            if not isinstance(u, dict) or not isinstance(u.get("where"), str) or not u["where"].strip():
                errors.append(f"{tag}: used_in[{j}] needs 'where', e.g. \"Figure 2\", \"Table 1\" or \"Section 3\"")
                continue
            p = u.get("page")
            if p is not None and not (isinstance(p, int) and not isinstance(p, bool) and p >= 1):
                errors.append(f"{tag}: used_in[{j}].page must be a page number from 1")


def validate(doc: Any, path: str | None = None) -> dict:
    """Check a values document (the parsed JSON). Returns {"study", "values", "warnings"} with used_in entries made
    uniform; raises ValuesError listing every problem. A bare list of values is accepted too."""
    errors: list[str] = []
    warnings: list[str] = []
    if isinstance(doc, list):
        doc = {"values": doc}
    if not isinstance(doc, dict):
        raise ValuesError(["the file must hold an object {\"values\": [...]} or a list of values"], path)
    values = doc.get("values")
    if not isinstance(values, list):
        raise ValuesError(["'values' must be a list of value objects"], path)
    if not values:
        warnings.append("'values' is empty")
    study = doc.get("study") or {}
    if not isinstance(study, dict):
        errors.append("'study' must be an object such as {\"title\": \"...\"}")
        study = {}
    extra = set(doc) - {"study", "values", "$schema"}
    if extra:
        warnings.append(f"unknown top-level field(s) {', '.join(sorted(extra))}")
    seen: dict[str, int] = {}
    for i, v in enumerate(values):
        _check_value(v, i, errors, warnings)
        if isinstance(v, dict) and isinstance(v.get("id"), str):
            if v["id"] in seen:
                errors.append(f"values[{i}]: id {v['id']!r} is used twice (also values[{seen[v['id']]}]); ids must be unique")
            seen.setdefault(v["id"], i)
    if errors:
        raise ValuesError(errors, path)
    out = []
    for v in values:
        v = dict(v)
        v["used_in"] = [{"where": u} if isinstance(u, str) else dict(u) for u in (v.get("used_in") or [])]
        v["source"] = dict(v["source"])
        n = circular_number(v["source"].get("circular"))
        if n:
            v["source"]["circular"] = n
        a = arxiv_id(v["source"].get("arxiv"))
        if a:
            v["source"]["arxiv"] = a
        v["links"] = source_links(v["source"])
        out.append(v)
    return {"study": study, "values": out, "warnings": warnings}


def load_values(path: str | Path) -> dict:
    """Read and check values.json. Raises ValuesError (bad format) or FileNotFoundError."""
    p = Path(path)
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValuesError([f"not valid JSON: {e.msg} at line {e.lineno}, column {e.colno}"], str(p)) from e
    return validate(doc, str(p))
