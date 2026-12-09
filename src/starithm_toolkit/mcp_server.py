"""Local MCP server: the toolkit's functions as tools for an AI assistant. Runs on the user's machine; no sign-in, no
calls to Starithm. Data reaches it through the assistant: rows from the Starithm MCP (get_event_values,
get_light_curve), a file path, or rows the user gives.

Run:  starithm-toolkit-mcp            (stdio; add it to your MCP client's config)
"""
from __future__ import annotations

import json
import os
import tempfile
from typing import Any

from mcp.server.mcpserver import MCPServer

from . import __version__
from .convert import ab_to_vega, mag_to_mjy, mjy_to_mag, vega_to_ab
from .dust import a_band, correct, irsa_ebv
from .fit import fit_decay
from .photometry import load_photometry, to_rows
from .plot import plot_light_curve

mcp = MCPServer(name="starithm-toolkit", version=__version__, website_url="https://github.com/Starithm/starithm-toolkit", instructions=(
    "Local analysis tools for transient light curves. Pass photometry as `data`: a file path (CSV / ECSV / JSON), "
    "the JSON a Starithm MCP tool returned (get_event_values or get_light_curve), or a list of rows. Every point keeps "
    "its source (e.g. the GCN Circular), so results can be cited. Nothing is sent to Starithm."))


def _load(data: Any):
    return load_photometry(data)


@mcp.tool(name="load_photometry")
def load_photometry_tool(data: Any) -> dict:
    """Read photometry into one table (time after T0, band, magnitude or flux, error, limit, system, telescope, source)
    and return its rows. Use it to check what the other tools will see."""
    t = _load(data)
    return {"n_rows": len(t), "rows": to_rows(t)[:500]}


@mcp.tool()
def convert(value: float, frm: str, to: str, band: str | None = None, error: float | None = None) -> dict:
    """Convert one value. frm/to: "AB" (magnitude), "mJy" (flux density), "Vega" (magnitude; needs band).
    AB ↔ mJy: m = −2.5 log10(f / 3631 Jy). Vega ↔ AB: Blanton & Roweis 2007 offsets."""
    if (frm, to) == ("AB", "mJy"):
        f, e = mag_to_mjy(value, error); return {"mJy": f, "error": e}
    if (frm, to) == ("mJy", "AB"):
        m, e = mjy_to_mag(value, error); return {"AB": m, "error": e}
    if (frm, to) == ("Vega", "AB"):
        return {"AB": vega_to_ab(value, band or "")}
    if (frm, to) == ("AB", "Vega"):
        return {"Vega": ab_to_vega(value, band or "")}
    raise ValueError("supported: AB↔mJy, Vega↔AB (with band)")


@mcp.tool()
def correct_extinction(data: Any, ebv_sfd: float | None = None, ra_deg: float | None = None, dec_deg: float | None = None) -> dict:
    """Correct magnitudes for Milky Way dust: m − A_band, A_band = R_band × E(B−V)_SFD (Schlafly & Finkbeiner 2011,
    R_V = 3.1). Give ebv_sfd (e.g. from the Starithm MCP's get_extinction_distance, `e_bv_sfd`), or ra_deg / dec_deg to
    look it up once from IRSA DUST."""
    lookup = None
    if ebv_sfd is None:
        if ra_deg is None or dec_deg is None:
            raise ValueError("give ebv_sfd, or ra_deg and dec_deg")
        lookup = irsa_ebv(ra_deg, dec_deg); ebv_sfd = lookup["sfd"]
    t = correct(_load(data), ebv_sfd)
    return {"ebv_sfd": ebv_sfd, **({"ebv_lookup": lookup} if lookup else {}), "rule": t.meta["extinction"]["rule"],
            "not_corrected_bands": t.meta.get("not_corrected", []), "rows": to_rows(t)[:500]}


@mcp.tool(name="fit_decay")
def fit_decay_tool(data: Any, model: str = "auto", band: str | None = None, t_min_s: float | None = None, t_max_s: float | None = None) -> dict:
    """Fit F ∝ t^−α (or a broken power law) with emcee: medians and 16th/84th percentiles, χ², points used (with
    their sources) and limits the fit conflicts with. model: "auto", "power_law", "broken_power_law". Times are seconds
    after T0; use t_min_s / t_max_s to fit the same window as a circular's own decay index."""
    r = fit_decay(_load(data), model=model, band=band, t_min=t_min_s, t_max=t_max_s)
    r.pop("_predict", None)
    return r


@mcp.tool(name="plot_light_curve")
def plot_light_curve_tool(data: Any, path: str | None = None, fit: bool = True, title: str | None = None) -> dict:
    """Plot magnitude against time after T0 (log), limits as open triangles, with the fit if `fit`. Writes a PNG or PDF
    (default: a temporary PNG) and returns its path."""
    t = _load(data)
    f = fit_decay(t) if fit else None
    out = path or os.path.join(tempfile.gettempdir(), "starithm-light-curve.png")
    plot_light_curve(t, out, fit=f, title=title)
    return {"path": out, **({"fit": {k: v for k, v in f.items() if k != "_predict"}} if f else {})}


@mcp.tool()
def about() -> dict:
    """What this toolkit is and how to use it with the Starithm MCP."""
    return {"name": "starithm-toolkit", "version": __version__,
            "with_starithm_mcp": "Get rows with the Starithm MCP (get_event_values, get_light_curve), pass them here as `data`.",
            "source": "https://github.com/Starithm/starithm-toolkit", "licence": "BSD-3-Clause"}


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
