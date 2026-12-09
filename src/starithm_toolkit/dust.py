"""Milky Way dust extinction per band.

A_band = R_band × E(B−V)_SFD, with R_band the Schlafly & Finkbeiner (2011, ApJ 737, 103) Table 6 coefficients for
R_V = 3.1, as IRSA's DUST service lists them (the same values the Starithm MCP's get_extinction_distance uses).
E(B−V) is given by the caller, or looked up once from IRSA DUST (one request, from the user's own machine).
"""
from __future__ import annotations

import re
import urllib.request

from .convert import band_key

# A / E(B−V)_SFD for the S&F 2011 recalibration (IRSA extinction table).
SF11 = {"U": 4.107, "B": 3.641, "V": 2.682, "R": 2.119, "I": 1.516,
        "u": 4.239, "g": 3.303, "r": 2.285, "i": 1.698, "z": 1.263,
        "J": 0.723, "H": 0.460, "Ks": 0.310, "K": 0.310}

USER_AGENT = "starithm-toolkit (+https://github.com/Starithm/starithm-toolkit)"


def a_band(band: str, ebv_sfd: float) -> float:
    """Extinction in magnitudes for a band, from E(B−V)_SFD."""
    k = band_key(band)
    if k not in SF11:
        raise ValueError(f"no extinction coefficient for band {band!r} (known: {', '.join(SF11)})")
    return SF11[k] * ebv_sfd


def irsa_ebv(ra_deg: float, dec_deg: float, timeout: float = 30) -> dict:
    """E(B−V) at a position from IRSA DUST: {'sfd': ..., 'sf11': ...}. One request; please don't loop over thousands."""
    url = f"https://irsa.ipac.caltech.edu/cgi-bin/DUST/nph-dust?locstr={ra_deg:.5f}+{dec_deg:.5f}+equ+j2000&regSize=2.0"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        xml = r.read().decode()
    def val(tag: str) -> float:
        m = re.search(rf"<{tag}>\s*([0-9.]+)\s*\(mag\)", xml)
        if not m:
            raise RuntimeError("IRSA DUST: no E(B-V) in the answer")
        return float(m.group(1))
    return {"sfd": val("refPixelValueSFD"), "sf11": val("refPixelValueSandF"), "source": "IRSA DUST (Schlafly & Finkbeiner 2011; Schlegel et al. 1998)"}


def correct(table, ebv_sfd: float):
    """A copy of a photometry table (photometry.load_photometry) with magnitudes corrected for Milky Way extinction:
    mag − A_band. Rows whose band has no coefficient are left as they are and listed in table.meta['not_corrected']."""
    t = table.copy()
    skipped = set()
    for row in t:
        m = row["mag"]
        if m is None or m != m:
            continue
        try:
            row["mag"] = m - a_band(row["band"], ebv_sfd)
        except ValueError:
            skipped.add(row["band"])
    t.meta["extinction"] = {"ebv_sfd": ebv_sfd, "rule": "A_band = R_band(S&F 2011, R_V=3.1) × E(B−V)_SFD"}
    if skipped:
        t.meta["not_corrected"] = sorted(skipped)
    return t
