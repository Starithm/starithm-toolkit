"""Survey photometry of supernovae and tidal disruption events, fetched from your own machine.

Two public sources, each turned into the toolkit's photometry rows (see photometry.py) with its provenance:

- **ZTF via ALeRCE** (Förster et al. 2021, AJ 161, 242): the alert light curve of a ZTF object (PSF photometry on
  difference images: detections with ``magpsf``/``sigmapsf``, non-detections as ``diffmaglim`` 5-sigma limits) and,
  for objects from about 2023 on, ZTF forced photometry from the alert packets. No account. ALeRCE states no rate
  limit; requests here are paced at least 3 s apart.
- **ATLAS forced photometry** (Tonry et al. 2018, PASP 130, 064505; Smith et al. 2020, PASP 132, 085002; Shingles
  et al. 2021, TNS AstroNote 2021-7): forced PSF photometry on ATLAS difference images at a position, from the
  volunteer-run queue at https://fallingstar-data.com/forcedphot/. Needs **your own** account: the token (or user
  name and password) is read from a local config file, never passed through the assistant. Jobs queue for minutes.

Times: both services give the MJD at the **start** of a 30 s exposure (ATLAS output description; ZTF alert schema
``jd``). Rows here carry the mid-exposure MJD (start + 15 s) and say so in ``meta["time"]``.

Detections and limits:
- ATLAS: flux in µJy is the measured quantity. A point with uJy/duJy >= ``snr_detect`` (default 3) is a detection,
  m = 23.9 − 2.5 log10(uJy), dm = 1.0857 duJy/uJy; otherwise an upper limit at ``limit_sigma`` (3 or 5) times duJy,
  m_lim = 23.9 − 2.5 log10(limit_sigma · duJy). Rows with tphot error code ``err`` != 0 or duJy <= 0 are dropped
  (counted in meta).
- ZTF forced photometry (ALeRCE): ``mag``/``e_mag`` of the difference flux (``isdiffpos`` −1 = negative flux). S/N is
  1.0857/e_mag; below ``snr_detect``, or a negative flux, the row becomes a limit at limit_sigma × σ_flux.
- ZTF alerts: detections flagged ``dubious`` by ALeRCE are dropped (counted).

Politeness: one request at a time per host, at least ``MIN_GAP_S`` apart; a 429 waits for Retry-After (capped); a 403
or a challenge page stops all further requests to that host for the session (``BlockedHost``), with no retry.
"""
from __future__ import annotations

import configparser
import json
import math
import os
import stat
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from astropy.table import Table

from .photometry import _row, _table

USER_AGENT = "starithm-toolkit (+https://github.com/Starithm/starithm-toolkit)"
MIN_GAP_S = 3.0
MAX_RETRY_AFTER_S = 600
HALF_EXPOSURE_D = 15.0 / 86400.0          # ZTF and ATLAS exposures are 30 s; services give the start time
ALERCE = "https://api.alerce.online"
ATLAS = "https://fallingstar-data.com/forcedphot"
ZTF_BAND = {1: "ZTF g", 2: "ZTF r", 3: "ZTF i"}
CONFIG_PATH = Path(os.environ.get("STARITHM_TOOLKIT_CONFIG", Path.home() / ".config" / "starithm-toolkit" / "credentials.ini"))

ALERCE_CREDIT = "ZTF via ALeRCE (Förster et al. 2021, AJ 161, 242); ZTF: Bellm et al. 2019, PASP 131, 018002"
ATLAS_CREDIT = ("ATLAS forced photometry (Tonry et al. 2018, PASP 130, 064505; Smith et al. 2020, PASP 132, 085002; "
                "Shingles et al. 2021, TNS AstroNote 2021-7)")


class BlockedHost(RuntimeError):
    """The service refused us (403 or a challenge page). Nothing more is sent to it in this session."""


class Http:
    """Paced HTTP for the survey services: one host at a time, MIN_GAP_S apart, Retry-After on 429, stop on 403.
    ``opener`` is injectable so tests never touch the network."""

    def __init__(self, opener: Callable[[urllib.request.Request, float], tuple[int, dict, bytes]] | None = None,
                 min_gap_s: float = MIN_GAP_S, sleep: Callable[[float], None] = time.sleep):
        self.opener = opener or _urlopen
        self.min_gap_s = min_gap_s
        self.sleep = sleep
        self.last: dict[str, float] = {}
        self.blocked: set[str] = set()
        self.requests = 0

    def request(self, method: str, url: str, headers: dict | None = None, data: dict | None = None, timeout: float = 60,
                max_429: int = 5) -> tuple[int, bytes]:
        host = urllib.parse.urlsplit(url).netloc
        if host in self.blocked:
            raise BlockedHost(f"{host} refused an earlier request in this session; not asking again")
        body = urllib.parse.urlencode(data).encode() if data is not None else None
        h = {"User-Agent": USER_AGENT, "Accept": "application/json", **(headers or {})}
        for _ in range(max_429 + 1):
            wait = self.last.get(host, -1e9) + self.min_gap_s - time.monotonic()
            if wait > 0:
                self.sleep(wait)
            req = urllib.request.Request(url, data=body, headers=h, method=method)
            status, resp_headers, payload = self.opener(req, timeout)
            self.last[host] = time.monotonic()
            self.requests += 1
            if status == 429:
                ra = resp_headers.get("Retry-After") or resp_headers.get("retry-after") or "30"
                try:
                    secs = float(ra)
                except ValueError:
                    secs = 30.0
                self.sleep(min(MAX_RETRY_AFTER_S, max(secs, self.min_gap_s)))
                continue
            if status == 403 or _looks_like_challenge(payload):
                self.blocked.add(host)
                raise BlockedHost(f"{host} answered {status} (refused or challenge page); stopped, not retrying")
            return status, payload
        raise RuntimeError(f"{host}: still throttled (429) after {max_429} waits")


def _urlopen(req: urllib.request.Request, timeout: float) -> tuple[int, dict, bytes]:
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers or {}), e.read() or b""


def _looks_like_challenge(payload: bytes) -> bool:
    head = payload[:2000].lower()
    return b"captcha" in head or b"cf-challenge" in head or b"just a moment..." in head


def _mid(mjd_start: float) -> float:
    return float(mjd_start) + HALF_EXPOSURE_D


def _ok(x: Any) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _limit_from_mag(mag: float, e_mag: float, sigma: float) -> float:
    """Limit at `sigma` × σ_flux for a point given as (mag, e_mag) of |flux|: σ_flux = |f| · e_mag / 1.0857."""
    return mag - 2.5 * math.log10(sigma * e_mag / 1.0857)


# ---------------------------------------------------------------- ZTF via ALeRCE

def parse_alerce_lightcurve(lc: dict, oid: str = "") -> Table:
    """ALeRCE /ztf/v1/objects/<oid>/lightcurve JSON → photometry rows (detections + 5σ non-detection limits)."""
    rows, dubious = [], 0
    src = f"ALeRCE ZTF alerts {oid}".strip()
    for d in lc.get("detections") or []:
        if d.get("dubious"):
            dubious += 1
            continue
        if not (_ok(d.get("mjd")) and _ok(d.get("magpsf"))):
            continue
        rows.append(_row(mjd=_mid(d["mjd"]), band=ZTF_BAND.get(d.get("fid"), f"ZTF fid{d.get('fid')}"), mag=d["magpsf"],
                         mag_err=d.get("sigmapsf"), system="AB", telescope="P48 / ZTF", source=src))
    for n in lc.get("non_detections") or []:
        if not (_ok(n.get("mjd")) and _ok(n.get("diffmaglim"))):
            continue
        rows.append(_row(mjd=_mid(n["mjd"]), band=ZTF_BAND.get(n.get("fid"), f"ZTF fid{n.get('fid')}"), mag=n["diffmaglim"],
                         limit=True, system="AB", telescope="P48 / ZTF", source=src))
    t = _table(rows)
    t.meta.update({"service": "ALeRCE ZTF API", "object": oid, "kind": "alert photometry (difference-image PSF)",
                   "limits": "ZTF non-detections: diffmaglim (5-sigma)", "dropped_dubious": dubious,
                   "time": "mjd = mid-exposure (ALeRCE mjd is the exposure start; +15 s)", "credit": ALERCE_CREDIT,
                   "url": f"https://alerce.online/object/{oid}" if oid else None})
    return t


def parse_alerce_forced(rows_in: list[dict], oid: str = "", snr_detect: float = 3.0, limit_sigma: float = 3.0) -> Table:
    """ALeRCE /v2/lightcurve/forced-photometry/<oid> JSON → rows: detections at S/N >= snr_detect, else limits."""
    rows, dropped = [], 0
    src = f"ALeRCE ZTF forced photometry {oid}".strip()
    for r in rows_in or []:
        ef = r.get("extra_fields") or {}
        if not (_ok(r.get("mjd")) and _ok(r.get("mag")) and _ok(r.get("e_mag")) and float(r["e_mag"]) > 0) \
                or str(ef.get("procstatus", "0")) not in ("0", ""):
            dropped += 1
            continue
        band = ZTF_BAND.get(r.get("fid"), f"ZTF fid{r.get('fid')}")
        mag, e = float(r["mag"]), float(r["e_mag"])
        snr = 1.0857 / e
        common = dict(mjd=_mid(r["mjd"]), band=band, system="AB", telescope="P48 / ZTF", source=src)
        if snr >= snr_detect and r.get("isdiffpos", 1) != -1:
            rows.append(_row(mag=mag, mag_err=e, **common))
        else:
            rows.append(_row(mag=_limit_from_mag(mag, e, limit_sigma), limit=True, **common))
    t = _table(rows)
    t.meta.update({"service": "ALeRCE ZTF API (forced photometry)", "object": oid, "kind": "ZTF forced PSF photometry on difference images",
                   "detection": f"S/N >= {snr_detect} and positive flux", "limits": f"{limit_sigma:g}-sigma from the flux error",
                   "dropped": dropped, "time": "mjd = mid-exposure (exposure start + 15 s)", "credit": ALERCE_CREDIT})
    return t


def ztf_photometry(oid: str, forced: bool = True, http: Http | None = None) -> Table:
    """ZTF light curve of one object from ALeRCE: alert detections and limits, plus forced photometry when ALeRCE has
    it (objects from about 2023). Two or three requests, paced. Give the ZTF name (e.g. from TNS: 'ZTF19aapreis')."""
    from astropy.table import vstack
    if not oid or not oid.startswith("ZTF"):
        raise ValueError("give a ZTF object name such as 'ZTF19aapreis' (TNS lists it for most northern transients)")
    http = http or Http()
    st, body = http.request("GET", f"{ALERCE}/ztf/v1/objects/{urllib.parse.quote(oid)}/lightcurve")
    if st == 404:
        raise LookupError(f"ALeRCE has no ZTF object {oid}")
    if st != 200:
        raise RuntimeError(f"ALeRCE lightcurve http_{st}")
    t = parse_alerce_lightcurve(json.loads(body), oid)
    meta = dict(t.meta)
    if forced:
        st, body = http.request("GET", f"{ALERCE}/v2/lightcurve/forced-photometry/{urllib.parse.quote(oid)}?survey_id=ztf")
        if st == 200:
            f = parse_alerce_forced(json.loads(body), oid)
            meta["forced_photometry"] = {k: f.meta[k] for k in ("detection", "limits", "dropped")} | {"rows": len(f)}
            if len(f):
                t = vstack([t, f], metadata_conflicts="silent")
        else:
            meta["forced_photometry"] = {"rows": 0, "note": f"http_{st}"}
    t.meta = meta
    t.meta["requests"] = http.requests
    return t


# ---------------------------------------------------------------- ATLAS forced photometry

def parse_atlas(text: str, job: str | None = None, snr_detect: float = 3.0, limit_sigma: float = 3.0) -> Table:
    """An ATLAS forced-photometry result file (space-separated, header line '###MJD m dm uJy duJy F err ...') →
    photometry rows. Detection when uJy/duJy >= snr_detect, else a limit_sigma upper limit; err != 0 rows dropped."""
    if limit_sigma not in (3.0, 5.0, 3, 5):
        raise ValueError("limit_sigma is 3 or 5")
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    head = next((i for i, l in enumerate(lines) if l.startswith("###") or l.split()[0] == "MJD"), None)
    if head is None:
        raise ValueError("no ATLAS header line (###MJD m dm uJy duJy F err ...) in the text")
    cols = lines[head].lstrip("#").split()
    need = ["MJD", "uJy", "duJy", "F"]
    miss = [c for c in need if c not in cols]
    if miss:
        raise ValueError(f"ATLAS file lacks columns {miss}")
    ix = {c: cols.index(c) for c in cols}
    src = f"ATLAS forced photometry{f' (job {job})' if job else ''}"
    rows, dropped, detections, limits = [], 0, 0, 0
    for l in lines[head + 1:]:
        v = l.split()
        if len(v) < len(cols):
            dropped += 1
            continue
        try:
            mjd, f, e = float(v[ix["MJD"]]), float(v[ix["uJy"]]), float(v[ix["duJy"]])
            err = int(float(v[ix["err"]])) if "err" in ix else 0
        except ValueError:
            dropped += 1
            continue
        if err != 0 or not (e > 0) or not all(map(math.isfinite, (mjd, f, e))):
            dropped += 1
            continue
        band = f"ATLAS {v[ix['F']]}"
        common = dict(mjd=_mid(mjd), band=band, system="AB", telescope="ATLAS", source=src, flux_unit="uJy")
        if f / e >= snr_detect:
            rows.append(_row(mag=23.9 - 2.5 * math.log10(f), mag_err=1.0857 * e / f, flux=f, flux_err=e, **common))
            detections += 1
        else:
            rows.append(_row(mag=23.9 - 2.5 * math.log10(limit_sigma * e), limit=True, flux=f, flux_err=e, **common))
            limits += 1
    t = _table(rows)
    t.meta.update({"service": "ATLAS forced photometry server (fallingstar-data.com)", "job": job,
                   "kind": "forced PSF photometry on difference images", "detection": f"uJy/duJy >= {snr_detect:g}",
                   "limits": f"{limit_sigma:g}-sigma: 23.9 - 2.5 log10({limit_sigma:g} duJy)", "detections": detections,
                   "upper_limits": limits, "dropped": dropped, "dropped_rule": "tphot err != 0, duJy <= 0, unreadable",
                   "time": "mjd = mid-exposure (ATLAS MJD is the exposure start; +15 s)", "credit": ATLAS_CREDIT})
    return t


def atlas_credentials(path: Path | str | None = None) -> dict:
    """Read [atlas] token = ... (or username / password) from the local config file. The values never leave this
    function except in the Authorization header to the ATLAS server; they are not logged or returned to the assistant."""
    p = Path(path) if path else CONFIG_PATH
    if not p.exists():
        raise FileNotFoundError(
            f"no ATLAS credentials: create {p} with\n[atlas]\ntoken = <your token from https://fallingstar-data.com/forcedphot/apiguide/>\n"
            "(or username = ... and password = ...), then chmod 600 it. Accounts: https://fallingstar-data.com/forcedphot/register/")
    mode = p.stat().st_mode
    if mode & (stat.S_IRGRP | stat.S_IROTH):
        raise PermissionError(f"{p} is readable by other users; run: chmod 600 {p}")
    cp = configparser.ConfigParser()
    cp.read(p)
    if "atlas" not in cp:
        raise KeyError(f"{p} has no [atlas] section")
    s = cp["atlas"]
    if s.get("token"):
        return {"token": s["token"].strip()}
    if s.get("username") and s.get("password"):
        return {"username": s["username"], "password": s["password"]}
    raise KeyError(f"[atlas] in {p} needs token, or username and password")


class AtlasClient:
    """The ATLAS forced-photometry queue on your own account: submit → poll → read result → delete the task."""

    def __init__(self, http: Http | None = None, config_path: Path | str | None = None, creds: dict | None = None):
        self.http = http or Http(min_gap_s=MIN_GAP_S)
        self._creds = creds if creds is not None else atlas_credentials(config_path)
        self._token: str | None = self._creds.get("token")

    def _auth(self) -> dict:
        if not self._token:
            st, body = self.http.request("POST", f"{ATLAS}/api-token-auth/",
                                         data={"username": self._creds["username"], "password": self._creds["password"]})
            if st != 200:
                raise PermissionError(f"ATLAS login failed (http_{st}); check the user name and password in the config file")
            self._token = json.loads(body)["token"]
        return {"Authorization": f"Token {self._token}"}

    def submit(self, ra_deg: float, dec_deg: float, mjd_min: float, mjd_max: float | None = None, comment: str | None = None) -> str:
        """Queue one position; returns the task URL (its last path part is the job id)."""
        data = {"ra": f"{ra_deg:.6f}", "dec": f"{dec_deg:.6f}", "mjd_min": f"{mjd_min:.4f}", "send_email": "False"}
        if mjd_max is not None:
            data["mjd_max"] = f"{mjd_max:.4f}"
        if comment:
            data["comment"] = comment[:100]
        st, body = self.http.request("POST", f"{ATLAS}/queue/", headers=self._auth(), data=data)
        if st != 201:
            raise RuntimeError(f"ATLAS queue http_{st}: {body[:160].decode(errors='replace')}")
        return json.loads(body)["url"]

    def poll(self, task_url: str) -> dict:
        st, body = self.http.request("GET", task_url, headers=self._auth())
        if st != 200:
            raise RuntimeError(f"ATLAS task http_{st}")
        return json.loads(body)

    def result(self, task: dict) -> str:
        st, body = self.http.request("GET", task["result_url"], headers=self._auth(), timeout=120)
        if st != 200:
            raise RuntimeError(f"ATLAS result http_{st}")
        return body.decode()

    def delete(self, task_url: str) -> None:
        try:
            self.http.request("DELETE", task_url, headers=self._auth())
        except BlockedHost:
            raise
        except Exception:  # noqa: BLE001 - deleting is a courtesy; the server expires tasks anyway
            pass

    def fetch(self, ra_deg: float, dec_deg: float, mjd_min: float, mjd_max: float | None = None, task_url: str | None = None,
              max_wait_s: float = 600, poll_every_s: float = 20, snr_detect: float = 3.0, limit_sigma: float = 3.0) -> dict:
        """Submit (or resume `task_url`) and wait up to max_wait_s. Returns {"status": "done", "table": Table} or
        {"status": "queued", "task_url": ...} to call again later with task_url."""
        url = task_url or self.submit(ra_deg, dec_deg, mjd_min, mjd_max, comment="starithm-toolkit")
        job = url.rstrip("/").rsplit("/", 1)[-1]
        start = time.monotonic()
        while True:
            task = self.poll(url)
            if task.get("finishtimestamp"):
                if task.get("error_msg"):
                    self.delete(url)
                    raise RuntimeError(f"ATLAS job {job} failed: {str(task['error_msg'])[:200]}")
                text = self.result(task)
                self.delete(url)
                t = parse_atlas(text, job=job, snr_detect=snr_detect, limit_sigma=limit_sigma)
                t.meta.update({"ra_deg": ra_deg, "dec_deg": dec_deg, "mjd_min": mjd_min, "mjd_max": mjd_max})
                return {"status": "done", "job": job, "table": t}
            if time.monotonic() - start + poll_every_s > max_wait_s:
                return {"status": "queued", "job": job, "task_url": url,
                        "note": "Still queued or running on the ATLAS server; call again with task_url to collect it."}
            self.http.sleep(poll_every_s)
