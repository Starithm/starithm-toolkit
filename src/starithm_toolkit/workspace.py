"""A local folder for your photometry, plots and FITS index: $STARITHM_WORKSPACE, or ~/starithm-workspace.
Tables are saved as ECSV with a note, the time saved and the sources they cite. Nothing leaves your machine."""
from __future__ import annotations

import datetime as dt
import math
import os
import re
from pathlib import Path

from astropy.table import Table

from .photometry import COLUMNS


def workspace_dir(create: bool = True) -> Path:
    d = Path(os.environ.get("STARITHM_WORKSPACE") or Path.home() / "starithm-workspace").expanduser()
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def _safe(name: str) -> str:
    n = re.sub(r"[^A-Za-z0-9._-]+", "-", (name or "").strip()).strip("-.")
    if not n:
        raise ValueError("give a name made of letters, digits, '.', '_' or '-'")
    return n[:-5] if n.lower().endswith(".ecsv") else n


def resolve(name: str) -> Path | None:
    """The saved table called `name`, if there is one."""
    try:
        p = workspace_dir(create=False) / f"{_safe(name)}.ecsv"
    except ValueError:
        return None
    return p if p.exists() else None


def save_table(table, name: str, note: str = "", overwrite: bool = False) -> Path:
    """Save a photometry table as <workspace>/<name>.ecsv and return its path."""
    p = workspace_dir() / f"{_safe(name)}.ecsv"
    if p.exists() and not overwrite:
        raise FileExistsError(f"{p.name} exists; pass overwrite=True or pick another name")

    def num(v):
        return float("nan") if v is None or (isinstance(v, float) and not math.isfinite(v)) else float(v)
    cols = {}
    for c in COLUMNS:
        vals = [row[c] for row in table]
        cols[c] = [num(v) for v in vals] if c in ("t", "mjd", "mag", "mag_err", "flux", "flux_err") else \
                  [bool(v) for v in vals] if c == "limit" else ["" if v is None else str(v) for v in vals]
    out = Table(cols, names=COLUMNS)
    out.meta = {"note": note, "saved_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "sources": sorted({s for s in cols["source"] if s}), **{k: v for k, v in table.meta.items() if isinstance(v, (str, int, float, dict, list))}}
    out.write(p, format="ascii.ecsv", overwrite=True)
    return p


def list_workspace() -> dict:
    """Saved tables (name, rows, bands, note, saved time, number of sources) and other files in the workspace."""
    d = workspace_dir()
    tables, other = [], []
    for p in sorted(d.iterdir()):
        if p.suffix.lower() == ".ecsv":
            try:
                t = Table.read(p, format="ascii.ecsv")
                tables.append({"name": p.stem, "rows": len(t), "bands": sorted({str(b) for b in t["band"]}) if "band" in t.colnames else [],
                               "note": t.meta.get("note", ""), "saved_at": t.meta.get("saved_at", ""), "n_sources": len(t.meta.get("sources", []))})
            except Exception as e:  # noqa: BLE001 - list what is there even if one file is broken
                tables.append({"name": p.stem, "error": str(e)[:120]})
        elif p.is_file():
            other.append(p.name)
        elif p.is_dir():
            other.append(p.name + "/")
    return {"workspace": str(d), "tables": tables, "other": other}
