"""Magnitudes, flux densities and magnitude systems.

AB:  m_AB = -2.5 log10(f_nu / 3631 Jy)  (Oke & Gunn 1983).
Vega → AB offsets (m_AB − m_Vega) for Johnson–Cousins and 2MASS bands: Blanton & Roweis 2007, AJ 133, 734, Table 1.
"""
from __future__ import annotations

import math

AB_ZERO_JY = 3631.0

# m_AB − m_Vega (Blanton & Roweis 2007, Table 1).
AB_MINUS_VEGA = {"U": 0.79, "B": -0.09, "V": 0.02, "R": 0.21, "I": 0.45, "J": 0.91, "H": 1.39, "K": 1.85, "Ks": 1.85}


def band_key(band: str) -> str:
    """The filter family a band name belongs to: "SDSS r", "ZTF r", "r'", "sdss-r" → "r"; "R", "Rc" → "R" (Johnson–
    Cousins R stays apart from SDSS r); "Ks" → "Ks". Unknown names come back unchanged."""
    b = (band or "").strip()
    core = b
    for suffix in ("-band", " band"):
        if core.lower().endswith(suffix):
            core = core[: -len(suffix)]
    low = core.lower()
    for pre in ("pan-starrs", "panstarrs", "sdss", "ztf", "ps1", "sloan", "decam", "lsst", "goto", "atlas"):
        if low.startswith(pre):
            core = core[len(pre):].strip(" _-")
            break
    core = core.rstrip("'′").strip()
    if core in ("Rc", "Ic"):
        return core[0]
    if core in ("U", "B", "V", "R", "I", "J", "H", "K", "Ks"):
        return core
    if core.lower() in ("u", "g", "r", "i", "z", "y"):
        return core.lower()
    return b


def mag_to_mjy(mag: float, mag_err: float | None = None) -> tuple[float, float | None]:
    """AB magnitude → flux density in mJy (and its 1-sigma error)."""
    f = AB_ZERO_JY * 1e3 * 10 ** (-0.4 * mag)
    return f, (None if mag_err is None or not math.isfinite(mag_err) else f * 0.4 * math.log(10) * mag_err)


def mjy_to_mag(mjy: float, mjy_err: float | None = None) -> tuple[float, float | None]:
    """Flux density in mJy → AB magnitude (and its 1-sigma error)."""
    if mjy <= 0:
        raise ValueError("flux density must be positive")
    m = -2.5 * math.log10(mjy / (AB_ZERO_JY * 1e3))
    return m, (None if mjy_err is None or not math.isfinite(mjy_err) else 2.5 / math.log(10) * mjy_err / mjy)


def vega_to_ab(mag: float, band: str) -> float:
    k = band_key(band)
    if k not in AB_MINUS_VEGA:
        raise ValueError(f"no Vega→AB offset for band {band!r} (known: {', '.join(AB_MINUS_VEGA)})")
    return mag + AB_MINUS_VEGA[k]


def ab_to_vega(mag: float, band: str) -> float:
    return mag - (vega_to_ab(0.0, band))
