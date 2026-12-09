"""Host-galaxy offsets and chance coincidence.

Offset R0: the angle between transient and host centre (its 1σ error from both positions); position angle east of
north, host → transient. Physical offset R0 × (kpc per arcsec) at the host's redshift (Planck18 angular-diameter
distance). Host-normalised offset R0 / r_e when the half-light radius r_e is given.

Chance coincidence (Bloom et al. 2002; Berger 2010, ApJ 722, 1946, eq. 1): P_cc = 1 − exp(−π r_i² σ(≤m)), with the
galaxy surface density brighter than the host's r-band magnitude m
    σ(≤m) = 1 / (0.33 ln 10) × 10^(0.33 (m − 24) − 2.44)  arcsec^−2
and the effective radius r_i = √(R0² + 4 r_e²) when r_e is known (2 r_e for a transient on its host's light), else R0;
never smaller than 3σ of the transient's position.
"""
from __future__ import annotations

import math

from .restframe import distance


def galaxy_density(m: float) -> float:
    """Galaxies per arcsec² brighter than r-band magnitude m (Berger 2010 eq. 1)."""
    return 1 / (0.33 * math.log(10)) * 10 ** (0.33 * (m - 24) - 2.44)


def host_offset(ra: float, dec: float, host_ra: float, host_dec: float, pos_err_arcsec: float | None = None,
                host_err_arcsec: float | None = None, z: float | None = None, r_e_arcsec: float | None = None,
                host_mag: float | None = None) -> dict:
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    t = SkyCoord(ra * u.deg, dec * u.deg)
    h = SkyCoord(host_ra * u.deg, host_dec * u.deg)
    r0 = float(t.separation(h).arcsec)
    out = {"offset_arcsec": round(r0, 4), "position_angle_deg": round(float(h.position_angle(t).deg), 2)}
    errs = [e for e in (pos_err_arcsec, host_err_arcsec) if e]
    if errs:
        out["offset_err_arcsec"] = round(math.sqrt(sum(e * e for e in errs)), 4)
    if z:
        d = distance(z)
        out["kpc_per_arcsec"] = round(d["kpc_per_arcsec"], 4)
        out["offset_kpc"] = round(r0 * d["kpc_per_arcsec"], 3)
        if errs:
            out["offset_err_kpc"] = round(out["offset_err_arcsec"] * d["kpc_per_arcsec"], 3)
        out["cosmology"] = d["cosmology"]
    if r_e_arcsec:
        out["offset_host_normalised"] = round(r0 / r_e_arcsec, 3)
    if host_mag is not None:
        ri = math.sqrt(r0 ** 2 + 4 * r_e_arcsec ** 2) if r_e_arcsec else r0
        rule = "√(R0² + 4 r_e²)" if r_e_arcsec else "R0"
        if pos_err_arcsec and 3 * pos_err_arcsec > ri:
            ri, rule = 3 * pos_err_arcsec, "3σ of the transient position"
        sigma = galaxy_density(host_mag)
        out["chance_coincidence"] = {"P_cc": round(1 - math.exp(-math.pi * ri ** 2 * sigma), 5), "r_i_arcsec": round(ri, 4),
                                     "r_i_rule": rule, "galaxies_per_arcsec2": sigma, "host_mag_r": host_mag,
                                     "method": "Berger 2010 eq. 1 (Bloom et al. 2002)"}
    return out
