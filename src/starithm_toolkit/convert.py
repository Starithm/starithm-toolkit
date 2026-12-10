"""Magnitudes, flux densities and magnitude systems.

AB:  m_AB = -2.5 log10(f_nu / 3631 Jy)  (Oke & Gunn 1983).
Vega → AB offsets (m_AB − m_Vega) for Johnson–Cousins and 2MASS bands: Blanton & Roweis 2007, AJ 133, 734, Table 1.
"""
from __future__ import annotations

import math
import re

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


# Approximate pivot wavelengths in Å, for turning a band into one frequency (afterglow models, rest-frame
# luminosities). SDSS, Bessell, Pan-STARRS y: SVO Filter Profile Service; 2MASS: Cohen et al. 2003; Swift/UVOT:
# Poole et al. 2008. Good to ~1-2 %, which is far below an afterglow model's uncertainty.
PIVOT_A = {"u": 3557, "g": 4702, "r": 6175, "i": 7491, "z": 8946, "y": 9633,
           "U": 3605, "B": 4413, "V": 5512, "R": 6586, "I": 8060,
           "J": 12350, "H": 16620, "Ks": 21590, "K": 21900}
UVOT_A = {"uvw2": 1928, "uvm2": 2246, "uvw1": 2600, "u": 3465, "b": 4392, "v": 5468, "white": 3471}
C_A_PER_S = 2.99792458e18
KEV_HZ = 2.417989242e17          # 1 keV / h, in Hz
H_KEV_S = 4.135667696e-18         # h in keV s (keV per Hz)


def band_frequency(band: str) -> float | None:
    """The frequency in Hz of an optical / NIR / UVOT band, or of a radio band written like "6 GHz" / "1.4GHz";
    None when unknown (X-ray bands carry integrated fluxes, not flux densities)."""
    b = (band or "").strip()
    low = b.lower().replace(" ", "")
    # A single X-ray energy ("5 keV", "1keV"): ν = E / h. A band ("0.3-10 keV") has no one frequency: see
    # xray_flux_density to turn its integrated flux into a flux density at one energy.
    m = re.fullmatch(r"(\d+(?:\.\d+)?)kev", low)
    if m:
        return float(m.group(1)) * KEV_HZ
    for unit, scale in (("ghz", 1e9), ("mhz", 1e6)):
        if low.endswith(unit):
            try:
                return float(low[: -len(unit)]) * scale
            except ValueError:
                return None
    uv = low.replace("uvot", "").strip("/_-")
    for alias, key in (("w2", "uvw2"), ("m2", "uvm2"), ("w1", "uvw1")):
        if uv == alias:
            uv = key
    if low.startswith("uvot") or uv in ("uvw2", "uvm2", "uvw1", "white"):
        return C_A_PER_S / UVOT_A[uv] if uv in UVOT_A else None
    k = band_key(b)
    return C_A_PER_S / PIVOT_A[k] if k in PIVOT_A else None


def sncosmo_band(band: str) -> str:
    """The sncosmo bandpass name for a band: "ZTF r" → "ztfr", "LSST g" → "lsstg", "r" → "sdssr", "B" → "bessellb",
    "J" → "2massj". A name sncosmo already knows ("sdssr", "desg") is returned as it is."""
    if not isinstance(band, str):
        return band  # an sncosmo Bandpass object
    b = band.strip()
    low = b.lower()
    k = band_key(b)
    for pre, name in (("ztf", "ztf"), ("lsst", "lsst")):
        if low.startswith(pre) and k in ("g", "r", "i", "u", "z", "y"):
            return name + k
    if k in ("u", "g", "r", "i", "z"):
        return "sdss" + k
    if k in ("U", "B", "V", "R", "I"):
        return "bessell" + k.lower()
    if k in ("J", "H", "Ks", "K"):
        return {"J": "2massj", "H": "2massh", "Ks": "2massks", "K": "2massks"}[k]
    return b


def flux_to_mjy(value: float, unit: str) -> float | None:
    """A flux density in mJy, from mJy / µJy (uJy) / Jy; None for any other unit (an integrated X-ray flux is not a
    flux density)."""
    u = (unit or "").strip().replace("μ", "u").replace("µ", "u").lower()
    scale = {"mjy": 1.0, "ujy": 1e-3, "jy": 1e3}.get(u)
    return None if scale is None or value is None or value != value else value * scale


def xray_flux_density(flux: float, e_lo_kev: float, e_hi_kev: float, photon_index: float, at_kev: float) -> float:
    """An integrated X-ray energy flux (erg cm⁻² s⁻¹ over e_lo–e_hi keV) as a flux density in mJy at one energy, for a
    power-law spectrum with photon index Γ: N(E) ∝ E^−Γ, so F_E ∝ E^−β with β = Γ − 1, and
    F_E(E0) = F · E0^−β / ∫ E^−β dE  (erg cm⁻² s⁻¹ keV⁻¹);  F_ν = F_E · h  (h in keV s), 1 mJy = 10⁻²⁶ erg cm⁻² s⁻¹ Hz⁻¹.
    The photon index is an assumption the result depends on: state where it came from (e.g. the XRT spectrum)."""
    if not (flux == flux) or flux is None:
        return float("nan")
    if not (0 < e_lo_kev < e_hi_kev) or not at_kev > 0:
        raise ValueError("need 0 < e_lo_kev < e_hi_kev and at_kev > 0")
    beta = photon_index - 1.0
    if abs(1.0 - beta) < 1e-9:
        integral = math.log(e_hi_kev / e_lo_kev)
    else:
        integral = (e_hi_kev ** (1.0 - beta) - e_lo_kev ** (1.0 - beta)) / (1.0 - beta)
    f_e = flux * at_kev ** (-beta) / integral
    return f_e * H_KEV_S / 1e-26


def xray_band_kev(band: str) -> tuple[float, float] | None:
    """The energy range of an X-ray band written like "0.3-10 keV" / "0.3–10keV", else None."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)\s*kev\s*", (band or "").lower())
    return (float(m.group(1)), float(m.group(2))) if m else None
