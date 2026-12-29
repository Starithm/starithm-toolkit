"""review.json: the researcher's verdicts, kept next to values.json so the assistant can read them.

    {"version": 1, "values_file": "values.json", "updated": "2026-12-29T12:00:00+00:00",
     "verdicts": {"<value id>": {"verdict": "approved" | "wrong" | "unsure", "correct_value": "26.7",
                                 "note": "...", "value_seen": 26.2, "at": "..."}}}

`value_seen` is the value on screen when the verdict was given. If the assistant changes that value and reruns, the
verdict is "stale": the value counts as unchecked again until the researcher looks at it.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

from .values import load_values

VERDICTS = ("approved", "wrong", "unsure")
_LOCK = threading.Lock()
MAX_TEXT = 4000


def review_path(values_path: str | Path) -> Path:
    return Path(values_path).resolve().parent / "review.json"


def read_review(values_path: str | Path) -> dict:
    p = review_path(values_path)
    if not p.exists():
        return {"version": 1, "values_file": Path(values_path).name, "verdicts": {}}
    doc = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("verdicts"), dict):
        raise ValueError(f"{p} is not a review file (no 'verdicts' object)")
    return doc


def _write_atomic(path: Path, doc: dict) -> None:
    fd, tmp = tempfile.mkstemp(prefix=".review-", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2, ensure_ascii=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def save_verdict(values_path: str | Path, value_id: str, verdict: str | None, correct_value: Any = None,
                 note: str | None = None) -> dict:
    """Record (or with verdict=None, clear) one verdict and write review.json atomically. The id must be in
    values.json. Returns the stored entry (or None when cleared)."""
    if verdict is not None and verdict not in VERDICTS:
        raise ValueError(f"verdict must be one of {', '.join(VERDICTS)} or null")
    for name, x in (("correct_value", correct_value), ("note", note)):
        if x is not None and not isinstance(x, (str, int, float)):
            raise ValueError(f"{name} must be text")
        if isinstance(x, str) and len(x) > MAX_TEXT:
            raise ValueError(f"{name} is longer than {MAX_TEXT} characters")
    with _LOCK:
        values = {v["id"]: v for v in load_values(values_path)["values"]}
        if value_id not in values:
            raise KeyError(f"no value with id {value_id!r} in {Path(values_path).name}")
        doc = read_review(values_path)
        now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        if verdict is None and not note:
            doc["verdicts"].pop(value_id, None)
            entry = None
        else:
            entry = {"verdict": verdict, "value_seen": values[value_id].get("value"), "at": now}
            if verdict == "wrong" and correct_value not in (None, ""):
                entry["correct_value"] = correct_value
            if note:
                entry["note"] = note
            doc["verdicts"][value_id] = entry
        doc["version"] = 1
        doc["values_file"] = Path(values_path).name
        doc["updated"] = now
        _write_atomic(review_path(values_path), doc)
        return entry


def _state(v: dict, entry: dict | None) -> str:
    if not entry or not entry.get("verdict"):
        return "unchecked"
    if entry.get("value_seen") != v.get("value"):
        return "stale"
    return entry["verdict"]


def review_status(values_path: str | Path) -> dict:
    """Summary of the verdicts, and the values marked wrong or unsure (with the right value and note the researcher
    gave) for the assistant to fix. Stale = checked before the value changed; look again."""
    vals = load_values(values_path)
    doc = read_review(values_path)
    verdicts = doc["verdicts"]
    counts = {"approved": 0, "wrong": 0, "unsure": 0, "unchecked": 0, "stale": 0}
    flagged, stale = [], []
    for v in vals["values"]:
        e = verdicts.get(v["id"])
        s = _state(v, e)
        counts[s] += 1
        row = {"id": v["id"], "label": v.get("label"), "value": v.get("value"), "unit": v.get("unit"),
               "event": v.get("event"), "source": {k: v["source"][k] for k in ("type", "circular", "arxiv", "name", "file")
                                                   if v["source"].get(k)},
               "used_in": [u["where"] for u in v["used_in"]]}
        if s in ("wrong", "unsure"):
            flagged.append({**row, "verdict": s, "correct_value": e.get("correct_value"), "note": e.get("note")})
        elif s == "stale":
            stale.append({**row, "previous_verdict": e["verdict"], "value_seen": e.get("value_seen")})
    total = len(vals["values"])
    checked = counts["approved"] + counts["wrong"] + counts["unsure"]
    orphans = sorted(set(verdicts) - {v["id"] for v in vals["values"]})
    out = {"values_path": str(Path(values_path).resolve()), "review_path": str(review_path(values_path)),
           "total": total, "checked": checked, **counts,
           "done": total > 0 and counts["unchecked"] == 0 and counts["stale"] == 0,
           "summary": f"{checked} of {total} checked, {counts['wrong']} wrong, {counts['unsure']} unsure"
                      + (f", {counts['stale']} changed since checked" if counts["stale"] else ""),
           "wrong_or_unsure": flagged}
    if stale:
        out["stale"] = stale
    if orphans:
        out["verdicts_for_removed_ids"] = orphans
    return out
