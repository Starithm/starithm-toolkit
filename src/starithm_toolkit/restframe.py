"""Rest frame: distances, absolute magnitudes, luminosities and k-corrections.

Cosmology: Planck 2018 (astropy.cosmology.Planck18: flat ΛCDM, H0 = 67.66 km/s/Mpc, Ωm = 0.30966), the same as the
Starithm MCP.

Power law (afterglows, F_ν ∝ t^−α ν^−β). An observed AB magnitude m at frequency ν gives the absolute magnitude at the
same frequency in the rest frame
    M = m − DM(z) − K,   K = −2.5 (1 − β) log10(1 + z)
(Hogg et al. 2002, arXiv:astro-ph/0210394, eq. 13 for a power-law spectrum), the rest-frame time t / (1 + z) and the
spectral luminosity L_ν at ν_rest = (1 + z) ν:  L_ν = 4π d_L² F_ν / (1 + z).

Template (supernovae, kilonovae): K_QR = m_Q − M_R − DM from a spectral template with sncosmo (Barbary et al.):
K = [template redshifted to z, observed band Q] − [template at rest, band R], Hogg et al. 2002 eq. 8. Optional
dependency (pip install 'starithm-toolkit[sn]'); sncosmo downloads a built-in template once from its data server.
"""
from __future__ import annotations

import math

import astropy.units as u
from astropy.cosmology import Planck18

from .convert import band_frequency, flux_to_mjy, mag_to_mjy, sncosmo_band

MPC_CM = 3.0856775814913673e24
COSMOLOGY = "Planck18 (astropy): flat ΛCDM, H0 = 67.66 km/s/Mpc, Ωm = 0.30966"


def distance(z: float) -> dict:
    """Luminosity and angular-diameter distances, distance modulus and the physical scale at redshift z."""
    if not z > 0:
        raise ValueError("z must be > 0")
    dl = float(Planck18.luminosity_distance(z).to(u.Mpc).value)
    da = float(Planck18.angular_diameter_distance(z).to(u.Mpc).value)
    return {"z": z, "d_L_Mpc": dl, "d_L_cm": dl * MPC_CM, "distance_modulus": float(Planck18.distmod(z).value),
            "d_A_Mpc": da, "kpc_per_arcsec": da * 1e3 * math.pi / (180 * 3600), "cosmology": COSMOLOGY}


def k_powerlaw(z: float, beta: float) -> float:
    """K for F_ν ∝ ν^−β: M = m − DM − K."""
    return -2.5 * (1 - beta) * math.log10(1 + z)


def rest_frame(table, z: float, beta: float):
    """A copy of a photometry table with rest-frame columns: t_rest (s), abs_mag (AB, at the observed band's
    frequency in the rest frame), nu_rest_Hz and L_nu_rest (erg/s/Hz) where the band's frequency is known. Limits stay
    limits. Magnitudes should be AB and corrected for Milky Way extinction first (correct_extinction)."""
    d = distance(z)
    k = k_powerlaw(z, beta)
    t = table.copy()
    t_rest, absm, nu_r, lnu = [], [], [], []
    for row in t:
        tt = row["t"]
        t_rest.append(tt / (1 + z) if tt is not None and tt == tt else None)
        m = row["mag"]
        ok = m is not None and m == m and row["system"] != "Vega"
        absm.append(m - d["distance_modulus"] - k if ok else None)
        nu = band_frequency(row["band"])
        f = mag_to_mjy(m)[0] if ok else flux_to_mjy(row["flux"], row["flux_unit"])
        nu_r.append(nu * (1 + z) if nu else None)
        lnu.append(4 * math.pi * d["d_L_cm"] ** 2 * f * 1e-26 / (1 + z) if (nu and f) else None)
    t["t_rest"], t["abs_mag"], t["nu_rest_Hz"], t["L_nu_rest"] = t_rest, absm, nu_r, lnu
    for c in ("t_rest", "abs_mag", "nu_rest_Hz", "L_nu_rest"):
        t[c] = t[c].astype(object)
    vega = sorted({row["band"] for row in t if row["system"] == "Vega"})
    t.meta["rest_frame"] = {**d, "beta": beta, "K": k, "rule": "M = m − DM − K, K = −2.5 (1 − β) log10(1 + z); t_rest = t / (1 + z); L_ν = 4π d_L² F_ν / (1 + z)",
                            **({"skipped_vega_bands": vega} if vega else {}),
                            **({} if "extinction" in table.meta else {"note": "magnitudes were not corrected for Milky Way extinction in this table (see correct_extinction)"})}
    return t


def k_correction_template(source: str, z: float, band_obs: str, band_rest: str | None = None, phase_days: float = 0.0,
                          version: str | None = None) -> dict:
    """K_QR from a spectral template at rest-frame phase `phase_days` (days from the template's reference, e.g. peak
    for SALT / Hsiao). source: an sncosmo source name ("hsiao", "salt2", "nugent-sn2p", "nugent-sn1bc", ...) or an
    sncosmo Source object. Bands: Starithm-style ("ZTF r", "r", "B") or sncosmo names."""
    try:
        import sncosmo
    except ImportError as e:  # pragma: no cover - depends on the extra
        raise ImportError("template k-corrections need sncosmo: pip install 'starithm-toolkit[sn]'") from e
    bo, br = sncosmo_band(band_obs), sncosmo_band(band_rest or band_obs)
    src = source if not isinstance(source, str) else sncosmo.get_source(source, version=version)
    obs = sncosmo.Model(source=src)
    obs.set(z=z, t0=0.0)
    rest = sncosmo.Model(source=src)
    rest.set(z=0.0, t0=0.0)
    m_obs = float(obs.bandmag(bo, "ab", phase_days * (1 + z)))
    m_rest = float(rest.bandmag(br, "ab", phase_days))
    if not (math.isfinite(m_obs) and math.isfinite(m_rest)):
        raise ValueError("the template has no flux in one of the bands at this phase and redshift")
    name = getattr(src, "name", None) or str(source)
    return {"K": m_obs - m_rest, "source": name, "z": z, "band_obs": bo, "band_rest": br, "phase_days_rest": phase_days,
            "rule": "M_R = m_Q − DM − K_QR (Hogg et al. 2002 eq. 8); K from the template redshifted with sncosmo",
            "distance_modulus": distance(z)["distance_modulus"], "cosmology": COSMOLOGY}
