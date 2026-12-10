"""Photometry in one shape, from wherever it comes: Starithm MCP output (get_event_values rows, get_light_curve
bands), a CSV / ECSV file, or plain rows. Every point keeps where it came from, so a fit or a plot can cite it.

The table's columns (astropy Table):
    t           seconds after the event's T0 (or None when only an MJD is known; see mjd)
    mjd         Modified Julian Date (or None)
    band        filter / band as written ("r", "ZTF g", "0.3-10 keV")
    mag         AB / Vega magnitude, or NaN for a flux point
    mag_err     its 1-sigma error (NaN when not given)
    flux        flux or flux density in `flux_unit` (NaN for a magnitude point)
    flux_err
    flux_unit
    limit       True for an upper limit (mag / flux is the limit)
    system      "AB", "Vega" or "" (unknown)
    telescope
    source      where the value came from: "GCN 45825", "ATLAS forced photometry", a file name
    quote       the sentence it was read from, when there is one
"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

from astropy.table import Table

COLUMNS = ["t", "mjd", "band", "mag", "mag_err", "flux", "flux_err", "flux_unit", "limit", "system", "telescope", "source", "quote"]
NAN = float("nan")


def _num(v: Any) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else NAN
    except (TypeError, ValueError):
        return NAN


def _system(unit: str | None) -> str:
    u = (unit or "").lower()
    return "Vega" if "vega" in u else "AB" if "ab" in u else ""


def _source(src: Any) -> str:
    if isinstance(src, dict):
        if src.get("circular"):
            k = str(src["circular"])
            return k.replace("GCN-", "GCN ").replace("ATel-", "ATel ")
        if src.get("catalog"):
            return str(src["catalog"])
    return str(src) if src else ""


def _row(**kw: Any) -> dict:
    r = {c: None for c in COLUMNS}
    r.update(kw)
    for c in ("mag", "mag_err", "flux", "flux_err"):
        r[c] = _num(r[c])
    r["limit"] = bool(r["limit"])
    for c in ("band", "flux_unit", "system", "telescope", "source", "quote"):
        r[c] = "" if r[c] is None else str(r[c])
    return r


def from_starithm_values(rows: Iterable[dict]) -> list[dict]:
    """Rows as the Starithm MCP's get_event_values returns them (magnitudes, fluxes, flux densities, limits)."""
    out = []
    for v in rows:
        q, kind = v.get("quantity"), v.get("kind")
        if q not in ("magnitude", "flux", "flux_density", "count_rate") or kind not in ("detection", "upper_limit", None):
            continue
        err = v.get("error")
        if err is None and v.get("error_plus") is not None and v.get("error_minus") is not None:
            err = (float(v["error_plus"]) + float(v["error_minus"])) / 2
        common = dict(t=v.get("time_since_trigger_s"), band=v.get("band"), limit=kind == "upper_limit",
                      telescope=" / ".join(x for x in (v.get("telescope"), v.get("instrument")) if x),
                      source=_source(v.get("source")), quote=v.get("quote"))
        if q == "magnitude":
            out.append(_row(mag=v.get("value"), mag_err=err, system=_system(v.get("unit")), **common))
        else:
            # Prefer Starithm's normalised value: a circular's "(1.63 ± 0.32)e-12 erg cm^-2 s^-1" is stored as 1.63 with
            # the unit "1e-12 erg cm^-2 s^-1"; normalised it is 1.63e-12 in erg/cm2/s. The error scales with it.
            val, unit = v.get("value"), v.get("unit")
            n = v.get("normalised") or {}
            if n.get("value") is not None and n.get("unit") and val not in (None, 0):
                scale = float(n["value"]) / float(val)
                val, unit = n["value"], n["unit"]
                err = None if err is None else float(err) * scale
            out.append(_row(flux=val, flux_err=err, flux_unit=unit, **common))
    return out


def from_starithm_light_curve(lc: dict) -> list[dict]:
    """One light curve as the Starithm MCP's get_light_curve returns it: optical bands with points [mjd, mag, err] and
    limits [mjd, limit], or Swift-XRT series [t, t+, t-, flux, f+, f-] in seconds after its t0."""
    out = []
    credit = lc.get("credit") or lc.get("source") or ""
    if lc.get("source") == "swift_xrt":
        for s in lc.get("series", []):
            for p in s.get("points", []):
                out.append(_row(t=p[0], band="0.3-10 keV", flux=p[3], flux_err=(abs(p[4]) + abs(p[5])) / 2 if len(p) > 5 else NAN,
                                flux_unit=lc.get("unit") or "erg/cm2/s", limit=bool(s.get("upper_limit")), source=credit, telescope="Swift / XRT"))
        return out
    for b in lc.get("bands", []):
        for p in b.get("points", []):
            out.append(_row(mjd=p[0], band=b.get("band"), mag=p[1], mag_err=p[2] if len(p) > 2 else NAN, system="AB", source=credit))
        for p in b.get("limits", []):
            out.append(_row(mjd=p[0], band=b.get("band"), mag=p[1], limit=True, system="AB", source=credit))
    return out


# Sources that are literature or archives, not the user's own data ("this work" in a figure).
_LITERATURE = re.compile(r"^(GCN|ATel)\b|Swift Science Data Centre|ATLAS|ALeRCE|Transient Name Server|\bTNS\b|Fink|"
                         r"Lasair|Fermi GBM|catalog|catalogue|fermigbrst|swift_grb_table", re.IGNORECASE)


def is_own(row, table=None) -> bool:
    """Whether a row is the user's own data: its source is in table.meta["own_sources"] when that is set (a source
    marked {"own": true} when loading), else any source that is not a Circular, Telegram, catalogue or archive."""
    src = str(row["source"] or "")
    own = (getattr(table, "meta", {}) or {}).get("own_sources") if table is not None else None
    if own is not None:
        return src in own
    return bool(src) and not _LITERATURE.search(src)


def _is_source(x: Any) -> bool:
    """One item of a list of sources (rather than one photometry row): a path / saved-table name / JSON string, a
    Starithm MCP answer, or {"data": ..., "own": bool, "label": "..."}."""
    if isinstance(x, (str, Path)):
        return True
    return isinstance(x, dict) and ("data" in x or "values" in x or "light_curves" in x or "bands" in x or "series" in x)


def load_photometry(data: Any, t0_mjd: float | None = None) -> Table:
    """Photometry from: a path to a CSV / ECSV / JSON file, the name of a table saved in the workspace, a JSON
    string, a get_event_values answer (dict with `values`), a get_light_curve answer (dict with `light_curves`), or a
    list of rows (Starithm-shaped or already in this module's columns).

    t0_mjd: the event's T0 as an MJD; rows with only an MJD (get_light_curve's optical bands) get t = (mjd − T0) days
    in seconds, so the fits can use them."""
    if isinstance(data, list) and data and all(_is_source(x) for x in data):
        t = _combine(data)
    else:
        t = _load(data)
    if t0_mjd is not None:
        for row in t:
            if (row["t"] is None or row["t"] != row["t"]) and row["mjd"] is not None and row["mjd"] == row["mjd"]:
                row["t"] = (float(row["mjd"]) - float(t0_mjd)) * 86400.0
        t.meta["t0_mjd"] = float(t0_mjd)
    return t


def _combine(sources: list) -> Table:
    """Several sources in one table (the user's file + Starithm's circular values + an archive light curve). Each row
    keeps its source; {"data": ..., "label": "LT/IO:O"} renames a source, {"own": true / false} says whether it is the
    user's own data (default: anything not a Circular, Telegram, catalogue or archive)."""
    from astropy.table import vstack
    parts, own, explicit = [], set(), False
    for item in sources:
        spec = item if isinstance(item, dict) and "data" in item else {"data": item}
        t = _load(spec["data"])
        if spec.get("label"):
            for row in t:
                row["source"] = spec["label"]
        srcs = {str(r["source"] or "") for r in t}
        if "own" in spec:
            explicit = True
            if spec["own"]:
                own |= srcs
        else:
            own |= {s for s in srcs if s and not _LITERATURE.search(s)}
        parts.append(t)
    out = vstack(parts, metadata_conflicts="silent") if parts else _table([])
    out.meta = {"sources": len(parts)}
    for p in parts:
        for k in ("extinction", "xray_conversion", "ignored_columns"):
            if k in p.meta:
                out.meta.setdefault(k, p.meta[k])
    if explicit or own:
        out.meta["own_sources"] = sorted(own)
    return out


def _load(data: Any) -> Table:
    if isinstance(data, str) and not data.lstrip().startswith(("{", "[")) and not Path(data).exists():
        from .workspace import resolve
        saved = resolve(data)
        if saved is None:
            raise FileNotFoundError(f"no file and no saved table called {data!r}")
        data = saved
    if isinstance(data, (str, Path)) and Path(str(data)).exists():
        p = Path(str(data))
        if p.suffix.lower() == ".ecsv":
            raw = Table.read(p, format="ascii.ecsv")
            t = _normalise_table(raw, source=p.name)
            t.meta.update({k: v for k, v in raw.meta.items()})
            return t
        if p.suffix.lower() == ".json":
            return _load(json.loads(p.read_text()))
        with p.open(newline="") as f:
            return _from_rows(list(csv.DictReader(f)), default_source=p.name)
    if isinstance(data, str):
        return _load(json.loads(data))
    if isinstance(data, dict):
        if "values" in data:
            return _table(from_starithm_values(data["values"]))
        if "light_curves" in data:
            return _table([r for lc in data["light_curves"] for r in from_starithm_light_curve(lc)])
        if "bands" in data or "series" in data:
            return _table(from_starithm_light_curve(data))
        raise ValueError("unrecognised JSON: expected `values`, `light_curves`, or a list of rows")
    if isinstance(data, list):
        return _from_rows(data)
    raise TypeError(f"cannot load photometry from {type(data).__name__}")


# Other names people (and assistants) use for the same columns.
ALIASES = {"t": ("t", "t_s", "t_since_t0_s", "time_since_trigger_s", "time_s", "dt", "t_since_t0"),
           "mag_err": ("mag_err", "magerr", "err", "error", "mag_error", "e_mag", "sigma", "mag_unc", "dmag"),
           "band": ("band", "filter", "filt"), "flux_err": ("flux_err", "flux_error", "e_flux", "fluxerr"),
           "telescope": ("telescope", "instrument", "tel"), "source": ("source", "circular", "ref", "reference"),
           "limit": ("limit", "upper_limit", "is_limit", "ul")}
KNOWN = {a for names in ALIASES.values() for a in names} | {"mjd", "mag", "flux", "flux_unit", "system", "quote", "magnitude"}


def _pick(g: dict, col: str):
    for name in ALIASES[col]:
        if g.get(name) not in (None, ""):
            return g[name]
    return None


def _from_rows(rows: list[dict], default_source: str = "") -> Table:
    if rows and "quantity" in rows[0]:
        return _table(from_starithm_values(rows))
    out = []
    ignored = set()
    for r in rows:
        g = {k.strip().lower(): v for k, v in r.items()}
        ignored |= {k for k in g if k not in KNOWN}
        g["t"], g["mag_err"], g["band"], g["flux_err"] = _pick(g, "t"), _pick(g, "mag_err"), _pick(g, "band"), _pick(g, "flux_err")
        g["telescope"], g["source"], g["limit"] = _pick(g, "telescope"), _pick(g, "source"), _pick(g, "limit")
        if g.get("mag") in (None, "") and g.get("magnitude") not in (None, ""):
            g["mag"] = g["magnitude"]
        limit = str(g.get("limit", "")).strip().lower() in ("1", "true", "yes", "y", ">")
        out.append(_row(t=_num(g.get("t", g.get("t_since_t0_s"))) if g.get("t", g.get("t_since_t0_s")) not in (None, "") else None,
                        mjd=_num(g.get("mjd")) if g.get("mjd") not in (None, "") else None, band=g.get("band", g.get("filter")),
                        mag=g.get("mag"), mag_err=g.get("mag_err", g.get("magerr")), flux=g.get("flux"), flux_err=g.get("flux_err"),
                        flux_unit=g.get("flux_unit"), limit=limit, system=g.get("system"), telescope=g.get("telescope"),
                        source=g.get("source") or default_source, quote=g.get("quote")))
    t = _table(out)
    if ignored:
        t.meta["ignored_columns"] = sorted(ignored)
    return t


def _normalise_table(t: Table, source: str) -> Table:
    return _from_rows([dict(zip(t.colnames, row)) for row in t], default_source=source)


def _table(rows: list[dict]) -> Table:
    t = Table(rows=[[r[c] for c in COLUMNS] for r in rows], names=COLUMNS, dtype=[object] * len(COLUMNS)) if rows else Table(names=COLUMNS, dtype=[object] * len(COLUMNS))
    return t


def to_rows(t: Table) -> list[dict]:
    """The table back to JSON-safe rows (NaN → None)."""
    out = []
    for row in t:
        r = {}
        for c in t.colnames:
            v = row[c]
            if isinstance(v, float) and not math.isfinite(v):
                v = None
            r[c] = v
        out.append(r)
    return out


def _src_key(x: Any) -> str:
    """"GCN 45835", "GCN-45835", "45835" → "gcn 45835"; other sources lower-cased."""
    t = str(x or "").strip().lower().replace("-", " ")
    return f"gcn {t}" if t.isdigit() else t


def select_rows(table: Table, bands: list[str] | None = None, exclude_bands: list[str] | None = None,
                sources: list[str] | None = None, exclude_sources: list[str] | None = None,
                t_min_s: float | None = None, t_max_s: float | None = None) -> Table:
    """The rows to use: by band (a family name matches its variants: "r" takes r, r', SDSS r, ZTF r), by source ("GCN
    45835" or "45835", a file or label) and by time after T0. The choice is recorded in table.meta["selection"] so a
    fit, a figure and its caption say what was left out."""
    from .convert import band_key
    fam = lambda b: band_key(str(b or "")).lower()  # noqa: E731
    want_b = {fam(b) for b in bands} if bands else None
    drop_b = {fam(b) for b in exclude_bands or []}
    want_s = {_src_key(x) for x in sources} if sources else None
    drop_s = {_src_key(x) for x in exclude_sources or []}
    keep = []
    for i, r in enumerate(table):
        b, s_ = fam(r["band"]), _src_key(r["source"])
        if want_b is not None and b not in want_b:
            continue
        if b in drop_b or s_ in drop_s:
            continue
        if want_s is not None and s_ not in want_s:
            continue
        t = r["t"]
        if t is not None and t == t and ((t_min_s is not None and t < t_min_s) or (t_max_s is not None and t > t_max_s)):
            continue
        keep.append(i)
    out = table[keep]
    out.meta = dict(table.meta)
    sel = {k: v for k, v in {"bands": bands, "exclude_bands": exclude_bands, "sources": sources,
                             "exclude_sources": exclude_sources, "t_min_s": t_min_s, "t_max_s": t_max_s}.items() if v}
    if sel:
        out.meta["selection"] = {**sel, "rows_kept": len(out), "rows_before": len(table)}
    return out
