"""Index the headers of your FITS images, then find frames by position, time, filter or object. Read-only: only
headers are read, never pixel data. The index is a JSON file in the workspace (fits-index.json); indexing again
skips files whose size and modification time have not changed.

Position: the celestial WCS of each image HDU (centre and footprint corners); without a WCS, RA / DEC (degrees or
sexagesimal, also OBJCTRA / OBJCTDEC) as the pointing only. Time: MJD-OBS, else DATE-OBS (UTC assumed).
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

from .workspace import workspace_dir

SUFFIXES = (".fits", ".fit", ".fts", ".fits.gz", ".fit.gz", ".fits.fz")
KEYS = {"object": ("OBJECT",), "date_obs": ("DATE-OBS", "DATE_OBS"), "exptime": ("EXPTIME", "EXPOSURE"),
        "filter": ("FILTER", "FILTER1", "FILTNAME", "BAND"), "telescope": ("TELESCOP",), "instrument": ("INSTRUME",),
        "imagetyp": ("IMAGETYP", "OBSTYPE"), "airmass": ("AIRMASS",)}


def _is_fits(p: Path) -> bool:
    n = p.name.lower()
    return p.is_file() and any(n.endswith(s) for s in SUFFIXES)


def _first(h, names):
    for k in names:
        if k in h and h[k] not in (None, ""):
            v = h[k]
            return v.strip() if isinstance(v, str) else v
    return None


def _radec(h):
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    for ka, kd in (("RA", "DEC"), ("OBJCTRA", "OBJCTDEC"), ("RA_OBJ", "DEC_OBJ")):
        if ka in h and kd in h:
            a, d = h[ka], h[kd]
            try:
                if isinstance(a, str) and (":" in a or " " in a.strip()):
                    c = SkyCoord(a, d, unit=(u.hourangle, u.deg))
                else:
                    c = SkyCoord(float(a), float(d), unit=u.deg)
                return float(c.ra.deg), float(c.dec.deg)
            except Exception:  # noqa: BLE001 - unreadable keyword: try the next pair
                continue
    return None


def _hdu_entry(h) -> dict | None:
    from astropy.time import Time
    from astropy.wcs import WCS, FITSFixedWarning
    if int(h.get("NAXIS", 0) or h.get("ZNAXIS", 0) or 0) < 2:
        return None
    e = {k: _first(h, names) for k, names in KEYS.items()}
    mjd = h.get("MJD-OBS")
    if mjd is None and e["date_obs"]:
        try:
            mjd = Time(str(e["date_obs"]), scale="utc").mjd
        except Exception:  # noqa: BLE001
            mjd = None
    e["mjd"] = float(mjd) if mjd is not None else None
    e["naxis"] = [int(h.get("NAXIS1", h.get("ZNAXIS1", 0)) or 0), int(h.get("NAXIS2", h.get("ZNAXIS2", 0)) or 0)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        try:
            w = WCS(h).celestial
            if w.has_celestial and w.pixel_n_dim == 2 and all(e["naxis"]):
                nx, ny = e["naxis"]
                c = w.pixel_to_world((nx - 1) / 2, (ny - 1) / 2)
                e["ra"], e["dec"] = float(c.ra.deg), float(c.dec.deg)
                e["footprint"] = [[float(a), float(b)] for a, b in w.calc_footprint(axes=(nx, ny))]
                e["position_from"] = "WCS"
        except Exception:  # noqa: BLE001 - no usable WCS
            pass
    if "ra" not in e:
        rd = _radec(h)
        if rd:
            e["ra"], e["dec"] = rd
            e["position_from"] = "RA/DEC keywords (pointing only)"
    for k, v in list(e.items()):
        if isinstance(v, (bool, int, float, str, list)) or v is None:
            continue
        e[k] = str(v)
    return e


def index_fits(folder: str, recursive: bool = True, index_path: str | None = None) -> dict:
    """Read the headers of every FITS file under `folder` and update the index. Returns counts and the index path."""
    from astropy.io import fits
    root = Path(folder).expanduser()
    if not root.is_dir():
        raise NotADirectoryError(str(root))
    ip = Path(index_path) if index_path else workspace_dir() / "fits-index.json"
    idx = json.loads(ip.read_text()) if ip.exists() else {"files": {}}
    files = [p for p in (root.rglob("*") if recursive else root.iterdir()) if _is_fits(p)]
    new = same = bad = 0
    for p in files:
        key = str(p.resolve())
        st = p.stat()
        old = idx["files"].get(key)
        if old and old.get("size") == st.st_size and old.get("mtime") == st.st_mtime:
            same += 1
            continue
        try:
            hdus = []
            with fits.open(p, lazy_load_hdus=True, memmap=True) as hl:
                for i, hdu in enumerate(hl):
                    e = _hdu_entry(hdu.header)
                    if e:
                        hdus.append({"hdu": i, **e})
            idx["files"][key] = {"size": st.st_size, "mtime": st.st_mtime, "hdus": hdus}
            new += 1
        except Exception as ex:  # noqa: BLE001 - keep going; report the file
            idx["files"][key] = {"size": st.st_size, "mtime": st.st_mtime, "error": str(ex)[:200], "hdus": []}
            bad += 1
    ip.parent.mkdir(parents=True, exist_ok=True)
    ip.write_text(json.dumps(idx, indent=1))
    return {"index": str(ip), "files_found": len(files), "indexed": new, "unchanged": same, "unreadable": bad,
            "files_in_index": len(idx["files"])}


def _sep_deg(a1, d1, a2, d2) -> float:
    r = math.radians
    s = math.sin(r(d1)) * math.sin(r(d2)) + math.cos(r(d1)) * math.cos(r(d2)) * math.cos(r(a1 - a2))
    return math.degrees(math.acos(max(-1.0, min(1.0, s))))


def _inside(ra, dec, corners) -> bool:
    """Point in the footprint polygon, in the gnomonic projection centred on the point."""
    r = math.radians
    xy = []
    for a, d in corners:
        cosc = math.sin(r(dec)) * math.sin(r(d)) + math.cos(r(dec)) * math.cos(r(d)) * math.cos(r(a - ra))
        if cosc <= 0:
            return False
        xy.append((math.cos(r(d)) * math.sin(r(a - ra)) / cosc,
                   (math.cos(r(dec)) * math.sin(r(d)) - math.sin(r(dec)) * math.cos(r(d)) * math.cos(r(a - ra))) / cosc))
    inside = False
    for (x1, y1), (x2, y2) in zip(xy, xy[1:] + xy[:1]):
        if (y1 > 0) != (y2 > 0) and 0 < x1 + (0 - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def find_fits(ra: float | None = None, dec: float | None = None, radius_deg: float = 0.25, filter: str | None = None,
              mjd_from: float | None = None, mjd_to: float | None = None, object: str | None = None,
              index_path: str | None = None, limit: int = 200) -> dict:
    """Frames in the index matching all the given conditions. With ra/dec: frames whose footprint contains the
    position, or (no WCS) whose pointing is within radius_deg. Sorted by time."""
    ip = Path(index_path) if index_path else workspace_dir() / "fits-index.json"
    if not ip.exists():
        return {"matches": [], "note": "no index yet: run index_fits on a folder first"}
    idx = json.loads(ip.read_text())
    out = []
    for path, f in idx["files"].items():
        for h in f.get("hdus", []):
            if filter and str(h.get("filter") or "").lower() != filter.lower():
                continue
            if object and object.lower() not in str(h.get("object") or "").lower():
                continue
            m = h.get("mjd")
            if (mjd_from is not None or mjd_to is not None) and m is None:
                continue
            if (mjd_from is not None and m < mjd_from) or (mjd_to is not None and m > mjd_to):
                continue
            hit = {"path": path, **{k: v for k, v in h.items() if k != "footprint"}}
            if ra is not None and dec is not None:
                if "ra" not in h:
                    continue
                sep = _sep_deg(ra, dec, h["ra"], h["dec"])
                contains = _inside(ra, dec, h["footprint"]) if h.get("footprint") else None
                if not (contains or (contains is None and sep <= radius_deg)):
                    continue
                hit.update(separation_from_centre_arcmin=round(sep * 60, 3), contains_position=contains)
            out.append(hit)
    out.sort(key=lambda x: (x.get("mjd") is None, x.get("mjd") or 0))
    return {"matches": out[:limit], "n_matches": len(out), "index": str(ip)}
