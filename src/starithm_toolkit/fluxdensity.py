"""Flux densities: every point of a light curve as F_ν in mJy at one frequency, so optical, X-ray and radio sit on one
axis (the way afterglow papers plot them), and the X-ray conversion that needs.

- Magnitudes: AB, F_ν = 3631 Jy · 10^(−0.4 m) (Vega converted first, Blanton & Roweis 2007), at the band's pivot
  frequency (convert.band_frequency).
- Flux densities in mJy / µJy / Jy: as they are, at the band's frequency ("6 GHz", "5 keV").
- Integrated X-ray fluxes ("0.3-10 keV", erg cm⁻² s⁻¹): converted to a flux density at one energy for a power-law
  spectrum of photon index Γ (convert.xray_flux_density). Γ is an assumption: give where it came from.
"""
from __future__ import annotations

import math

from astropy.table import Table

from .convert import band_frequency, flux_to_mjy, vega_to_ab, xray_band_kev, xray_flux_density

ERG_UNITS = ("erg/cm2/s", "erg/cm^2/s", "erg cm^-2 s^-1", "erg cm-2 s-1", "erg/s/cm2", "erg/s/cm^2")


def _is_erg(unit: str | None) -> bool:
    u = (unit or "").strip().lower().replace("²", "2").replace("⁻", "-")
    return any(u == e for e in ERG_UNITS)


def xray_to_flux_density(table: Table, photon_index: float, at_kev: float = 1.0, photon_index_source: str = "") -> Table:
    """A copy of the table with every integrated X-ray flux ("0.3-10 keV", erg cm⁻² s⁻¹) turned into a flux density in
    mJy at `at_kev` (band becomes e.g. "1 keV"). Other rows are unchanged. The conversion and Γ go in table.meta."""
    t = table.copy()
    n = 0
    for row in t:
        rng = xray_band_kev(str(row["band"] or ""))
        if not rng or not _is_erg(row["flux_unit"]) or row["flux"] != row["flux"]:
            continue
        f = row["flux"]
        row["flux"] = xray_flux_density(f, rng[0], rng[1], photon_index, at_kev)
        if row["flux_err"] == row["flux_err"]:
            row["flux_err"] = row["flux_err"] * row["flux"] / f if f else float("nan")
        row["flux_unit"] = "mJy"
        row["band"] = f"{at_kev:g} keV"
        n += 1
    t.meta["xray_conversion"] = {"rows": n, "photon_index": photon_index, "at_kev": at_kev,
                                 "photon_index_from": photon_index_source or "not stated",
                                 "rule": "power law N(E) ∝ E^-Γ over the band; F_ν(E0) = F · E0^-(Γ-1) / ∫E^-(Γ-1)dE · h"}
    return t


def points_mjy(table: Table) -> tuple[list[dict], set]:
    """Each row with a time after T0 and a known frequency as {t, nu, f, f_err, limit, band, source} (f in mJy), and the
    bands left out (no frequency, or an integrated X-ray flux not yet converted)."""
    out, skipped = [], set()
    for r in table:
        t = r["t"]
        if t is None or t != t or not t > 0:
            continue
        band = str(r["band"] or "")
        nu = band_frequency(band)
        if not nu:
            skipped.add(band)
            continue
        m = r["mag"]
        if m is not None and m == m:
            if r["system"] == "Vega":
                try:
                    m = vega_to_ab(m, band)
                except ValueError:
                    skipped.add(band)
                    continue
            f = 10 ** (-0.4 * (m - 16.4))  # mJy (AB: 1 mJy = 16.40 mag)
            e = r["mag_err"]
            fe = f * 0.4 * math.log(10) * e if (e is not None and e == e and e > 0) else float("nan")
        else:
            f = flux_to_mjy(r["flux"], r["flux_unit"])
            if f is None or not f > 0:
                skipped.add(band)
                continue
            fe = flux_to_mjy(r["flux_err"], r["flux_unit"]) if r["flux_err"] == r["flux_err"] else None
            fe = fe if fe and fe > 0 else float("nan")
        out.append({"t": float(t), "nu": nu, "f": f, "f_err": fe, "limit": bool(r["limit"]), "band": band, "source": r["source"]})
    return out, skipped


def bin_log_time(points: list[tuple], dex: float) -> list[tuple]:
    """Points (t, nu, f, sigma_log10, band, source) of one band merged into bins `dex` wide in log10 t: the weighted mean
    of log10 f at the weighted mean log10 t, σ = 1/√Σw. Keeps a dense X-ray light curve from outweighing a few
    optical points in a joint fit (as Roychowdhury et al. 2026 binned Swift-XRT in 0.1 dex)."""
    if not points:
        return []
    out, cur, edge = [], [], None
    for p in sorted(points, key=lambda x: x[0]):
        lt = math.log10(p[0])
        if edge is None or lt >= edge + dex:
            if cur:
                out.append(_merge(cur))
            cur, edge = [], lt
        cur.append(p)
    if cur:
        out.append(_merge(cur))
    return out


def _merge(pts: list[tuple]) -> tuple:
    if len(pts) == 1:
        return pts[0]
    w = [1 / p[3] ** 2 for p in pts]
    sw = sum(w)
    lt = sum(wi * math.log10(p[0]) for wi, p in zip(w, pts)) / sw
    lf = sum(wi * math.log10(p[2]) for wi, p in zip(w, pts)) / sw
    srcs = sorted({str(p[5]) for p in pts if p[5]})
    return (10 ** lt, pts[0][1], 10 ** lf, 1 / math.sqrt(sw), pts[0][4], "; ".join(srcs) + f" ({len(pts)} points binned)")
