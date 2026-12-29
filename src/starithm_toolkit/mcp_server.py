"""Local MCP server: the toolkit's functions as tools for an AI assistant. Runs on the user's machine; no sign-in, no
calls to Starithm. Data reaches it through the assistant: rows from the Starithm MCP (get_event_values,
get_light_curve), a file path, a table saved in the workspace, or rows the user gives.

Run:  starithm-toolkit-mcp            (stdio; add it to your MCP client's config)
"""
from __future__ import annotations

import datetime as dt
import functools
import re
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from . import __version__
from .convert import ab_to_vega, mag_to_mjy, mjy_to_mag, vega_to_ab
from .dust import correct, irsa_ebv
from .fit import fit_decay
from .host import host_offset as _host_offset
from .photometry import load_photometry, select_rows, to_rows
from .plot import draft_caption, plot_flux_density, plot_light_curve, plot_sed
from .fluxdensity import xray_to_flux_density
from .style import list_styles, resolve as resolve_style
from .restframe import distance, k_correction_template, rest_frame as _rest_frame
from .workspace import list_workspace, save_table, workspace_dir

mcp = MCPServer(name="starithm-toolkit", version=__version__, website_url="https://github.com/Starithm/starithm-toolkit", instructions=(
    "Local analysis tools for transient light curves. Pass photometry as `data`: a file path (CSV / ECSV / JSON), the "
    "name of a table saved in the workspace, the JSON a Starithm MCP tool returned (get_event_values or "
    "get_light_curve), a list of rows, or a list of such sources to combine (the user's own file with the circulars' "
    "values: their points are drawn as 'this work'). Every point keeps its source (e.g. the GCN Circular), so results can be "
    "cited. get_light_curve's optical points carry only an MJD: pass t0_mjd (the event's T0) so the fits can use them. "
    "Before finalising a study, call review_study so the researcher checks every value next to the paper (keep a "
    "values.json while you work; see review_study). Typical order: load_photometry → correct_extinction → fit_decay or fit_afterglow → plot_light_curve; for "
    "multi-wavelength afterglows, plot_light_curve(y=\"flux_density\") and plot_sed show radio to X-ray together "
    "(X-ray fluxes need a photon index); "
    "save_table keeps a table for later. Nothing is sent to Starithm."))


def _tool(*args, **kwargs):
    """Register a tool whose failures reach the assistant with their message. The SDK shows any exception other than
    ToolError only as "Error executing tool <name>", so a message like "an afterglow fit needs z" was never seen."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*a, **k):
            try:
                return fn(*a, **k)
            except ToolError:
                raise
            except Exception as e:  # noqa: BLE001 - local tool: the user's own error, shown to their assistant
                raise ToolError(f"{type(e).__name__}: {e}") from e
        return mcp.tool(*args, **kwargs)(wrapper)
    return deco


def _load(data: Any, t0_mjd: float | None = None):
    return load_photometry(data, t0_mjd=t0_mjd)


def _strip(r: dict) -> dict:
    r.pop("_predict", None)
    for k in ("_model", "_band", "_predict_band"):
        r.pop(k, None)
    return r


def _select(t, select: dict | None):
    """select: {"bands": [...], "exclude_bands": [...], "sources": [...], "exclude_sources": [...], "t_min_s", "t_max_s"}."""
    if not select:
        return t
    allowed = {"bands", "exclude_bands", "sources", "exclude_sources", "t_min_s", "t_max_s"}
    bad = set(select) - allowed
    if bad:
        raise ValueError(f"unknown select keys: {', '.join(sorted(bad))} (use {', '.join(sorted(allowed))})")
    return select_rows(t, **select)


def _prep(data: Any, t0_mjd: float | None, ebv_sfd: float | None, photon_index: float | None, at_kev: float,
          photon_index_source: str, select: dict | None = None):
    t = _select(_load(data, t0_mjd), select)
    if ebv_sfd is not None:
        t = correct(t, ebv_sfd)
    if photon_index is not None:
        t = xray_to_flux_density(t, photon_index, at_kev, photon_index_source)
    return t


def _plot_path(title: str | None, default: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", title or default).strip("-") or default
    d = workspace_dir() / "plots"; d.mkdir(exist_ok=True)
    return str(d / f"{stem}-{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}.png")


@_tool(name="load_photometry")
def load_photometry_tool(data: Any, t0_mjd: float | None = None) -> dict:
    """Read photometry into one table (time after T0, band, magnitude or flux, error, limit, system, telescope, source)
    and return its rows. Use it to check what the other tools will see. If rows have no time after T0, ask the user
    for the event's T0 (or take it from the Starithm MCP's event) and pass it as t0_mjd."""
    t = _load(data, t0_mjd)
    out = {"n_rows": len(t), "rows": to_rows(t)[:500]}
    no_t = sum(1 for r in t if r["t"] is None or r["t"] != r["t"])
    no_err = sum(1 for r in t if not r["limit"] and r["mag"] == r["mag"] and r["mag_err"] != r["mag_err"])
    if no_t:
        out["rows_without_time"] = no_t
    if no_err:
        out["detections_without_error"] = no_err
    if t.meta.get("ignored_columns"):
        out["ignored_columns"] = t.meta["ignored_columns"]
    return out


@_tool()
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


@_tool()
def correct_extinction(data: Any, ebv_sfd: float | None = None, ra_deg: float | None = None, dec_deg: float | None = None,
                       t0_mjd: float | None = None) -> dict:
    """Correct magnitudes for Milky Way dust: m − A_band, A_band = R_band × E(B−V)_SFD (Schlafly & Finkbeiner 2011,
    R_V = 3.1). Give ebv_sfd (e.g. from the Starithm MCP's get_extinction_distance, `e_bv_sfd`), or ra_deg / dec_deg to
    look it up once from IRSA DUST (one request from this machine)."""
    lookup = None
    if ebv_sfd is None:
        if ra_deg is None or dec_deg is None:
            raise ValueError("give ebv_sfd, or ra_deg and dec_deg")
        lookup = irsa_ebv(ra_deg, dec_deg); ebv_sfd = lookup["sfd"]
    t = correct(_load(data, t0_mjd), ebv_sfd)
    return {"ebv_sfd": ebv_sfd, **({"ebv_lookup": lookup} if lookup else {}), "rule": t.meta["extinction"]["rule"],
            "not_corrected_bands": t.meta.get("not_corrected", []), "rows": to_rows(t)[:500]}


@_tool(name="fit_decay")
def fit_decay_tool(data: Any, model: str = "auto", band: str | None = None, t_min_s: float | None = None, t_max_s: float | None = None,
                   t0_mjd: float | None = None, select: dict | None = None) -> dict:
    """Fit F ∝ t^−α (or a broken power law) with emcee: medians and 16th/84th percentiles, χ², points used (with
    their sources) and limits the fit conflicts with. model: "auto", "power_law", "broken_power_law". Times are seconds
    after T0; use t_min_s / t_max_s to fit the same window as a circular's own decay index."""
    t = _select(_load(data, t0_mjd), select)
    out = _strip(fit_decay(t, model=model, band=band, t_min=t_min_s, t_max=t_max_s))
    if "selection" in t.meta:
        out["selection"] = t.meta["selection"]
    return out


@_tool()
def fit_afterglow(data: Any, z: float, jet: str = "tophat", fixed: dict | None = None, posterior: bool = False,
                  t0_mjd: float | None = None, ebv_sfd: float | None = None, photon_index: float | None = None,
                  at_kev: float = 1.0, photon_index_source: str = "", bin_dex: float | None = None,
                  t_min_s: float | None = None, t_max_s: float | None = None, host_extinction: bool = False,
                  select: dict | None = None) -> dict:
    """Fit a physical forward-shock afterglow model (afterglowpy, Ryan et al. 2020): E0, θ_c, n0, p, ε_e, ε_B, θ_obs.
    Needs the redshift z: if unknown, ask the user (or use the Starithm MCP's event values); do not guess one.
    Pass ebv_sfd to correct Milky Way extinction first. jet: "tophat" (fast) or "gaussian" (≈15× slower; best fit
    only). fixed: parameters held fixed, default {"theta_obs": 0, "log10_eps_e": -1}; pass {} to free all.
    posterior=True runs emcee (top-hat ≈ 1–2 min) for intervals. Optical-only data leave E0, n0, ε_e, ε_B degenerate:
    say so when reporting. Fitting X-ray and radio together with optical is what separates them: radio flux densities
    ("6 GHz", mJy) are used as they are; an integrated X-ray flux ("0.3-10 keV", erg/cm2/s, e.g. get_light_curve's
    Swift-XRT series) needs photon_index (Γ of the X-ray spectrum: give where it came from in photon_index_source,
    ask the user if unknown) to become a flux density at at_kev. bin_dex=0.1 merges a dense band (XRT) in log time so
    it does not outweigh the rest. t_min_s / t_max_s fit one window: leave out early X-ray flares and the steep decay
    (often before ~10^3.5 s), which are not forward-shock emission. host_extinction=True fits host-galaxy dust (SMC,
    A_B in the host frame) as well: use it when optical sits below what X-ray implies. Needs: pip install 'starithm-toolkit[afterglow]'."""
    from .afterglow import fit_afterglow as _fit
    t = _prep(data, t0_mjd, ebv_sfd, photon_index, at_kev, photon_index_source, select)
    if jet == "gaussian" and posterior:
        raise ValueError("posterior sampling is only offered for the top-hat jet (the Gaussian jet is ≈15× slower)")
    out = _strip(_fit(t, z, jet=jet, fixed=fixed, posterior=posterior, bin_dex=bin_dex, t_min_s=t_min_s, t_max_s=t_max_s,
                    host_extinction=host_extinction))
    if "xray_conversion" in t.meta:
        out["xray_conversion"] = t.meta["xray_conversion"]
    if "selection" in t.meta:
        out["selection"] = t.meta["selection"]
    return out


@_tool()
def rest_frame(data: Any, z: float, beta: float, t0_mjd: float | None = None, ebv_sfd: float | None = None) -> dict:
    """Rest-frame view of a light curve for a power-law spectrum F_ν ∝ ν^−β (afterglows): absolute AB magnitudes
    (M = m − DM − K, K = −2.5 (1 − β) log10(1 + z)), rest-frame times and L_ν. Needs z and the spectral index β:
    ask the user for β or take it from a circular (optical afterglows are often β ≈ 0.5–1); never assume one silently.
    Planck18 cosmology. Pass ebv_sfd to correct Milky Way extinction first."""
    t = _load(data, t0_mjd)
    if ebv_sfd is not None:
        t = correct(t, ebv_sfd)
    r = _rest_frame(t, z, beta)
    return {"rest_frame": r.meta["rest_frame"], "rows": to_rows(r)[:500]}


@_tool()
def k_correction(source: str, z: float, band_obs: str, band_rest: str | None = None, phase_days: float = 0.0) -> dict:
    """Template k-correction K_QR (M_R = m_Q − DM − K) for supernovae and other spectral templates, with sncosmo:
    source e.g. "hsiao" (SN Ia), "salt2", "nugent-sn2p", "nugent-sn1bc"; phase in rest-frame days from the template's
    reference (peak for Ia templates). The first use of a template downloads it once from sncosmo's data server and
    caches it; tell the user. Needs: pip install 'starithm-toolkit[sn]'."""
    return k_correction_template(source, z, band_obs, band_rest, phase_days)


@_tool(name="distance")
def distance_tool(z: float) -> dict:
    """Luminosity and angular-diameter distance, distance modulus and kpc per arcsec at redshift z (Planck18)."""
    return distance(z)


@_tool()
def host_offset(ra_deg: float, dec_deg: float, host_ra_deg: float, host_dec_deg: float, pos_err_arcsec: float | None = None,
                host_err_arcsec: float | None = None, z: float | None = None, r_e_arcsec: float | None = None,
                host_mag_r: float | None = None) -> dict:
    """Offset of a transient from a candidate host: arcsec and position angle; kpc with the host's z; host-normalised
    with the half-light radius r_e; and the chance-coincidence probability P_cc (Berger 2010) with the host's r-band
    magnitude. Ask the user for the host's position, z, r_e and magnitude when they are not in the conversation."""
    return _host_offset(ra_deg, dec_deg, host_ra_deg, host_dec_deg, pos_err_arcsec, host_err_arcsec, z, r_e_arcsec, host_mag_r)


@_tool(name="plot_light_curve")
def plot_light_curve_tool(data: Any, path: str | None = None, fit: str = "decay", title: str | None = None,
                          t0_mjd: float | None = None, z: float | None = None, y: str = "magnitude",
                          ebv_sfd: float | None = None, photon_index: float | None = None, at_kev: float = 1.0,
                          photon_index_source: str = "", scale: Any = "auto", posterior: bool = False,
                          fixed: dict | None = None, bin_dex: float | None = None, t_min_s: float | None = None,
                          t_max_s: float | None = None, host_extinction: bool = False, style: Any = None,
                          markers: str = "band", residuals: bool = False, uncertainty: bool = True, labels: str = "legend",
                          select: dict | None = None, html: bool = False) -> dict:
    """Plot a light curve with a fit. y = "magnitude" (default: magnitude against log time) or "flux_density" (mJy
    against days, both log, every band radio to X-ray, the way afterglow papers show them; bands spread apart by
    scale="auto" with the factors in the legend, None, or {band: factor}). fit = "decay" (power law; magnitude only),
    "afterglow" (afterglowpy; needs z; with y="flux_density" the model is drawn at every band's frequency, so bands
    it was not fitted to show a prediction) or "none". X-ray as flux density needs photon_index (see fit_afterglow).
    posterior / fixed / bin_dex / t_min_s / t_max_s / host_extinction go to the afterglow fit (all data are still plotted).
    style: a journal's figure format, "mnras", "aanda", "aas" or "nature", or a dict such as {"preset": "mnras",
    "column": "double"} or {"width_pt": <the paper's \\the\\columnwidth>, "font_size": 8} (plot_styles lists them). Ask
    the user which journal when they want a figure for a paper; save as .pdf for vector output.
    data may be a LIST of sources to plot together, e.g. ["my_photometry.csv", <get_event_values answer>,
    <get_light_curve answer>]; {"data": ..., "label": "LT/IO:O", "own": true} names a source and marks it as the user's
    own. The user's own points are drawn filled ("this work") and Circular values open. markers="source": one shape
    per telescope / Circular, labelled in the legend. residuals=True: an observed − model panel. uncertainty: shade the
    fit's 16–84 % band (with posterior=True). labels="edge": band names at the right end of each curve (flux density).
    The answer includes a draft caption to edit.
    select: which data to use, e.g. {"bands": ["r", "i"], "exclude_sources": ["GCN 45835"]} ("r" takes r, r', SDSS r;
    a source is "GCN 45835" or "45835", or a file / label; also t_min_s / t_max_s): when the user asks to use only some
    filters or Circulars, pass it here rather than re-sending the rows. html=True also writes an interactive HTML file
    next to the figure (filters, Circulars and "this work" switched on and off with checkboxes; needs the
    [interactive] extra); a path ending in .html writes only that. Writes a PNG or PDF (default: the workspace's plots/ folder)
    and returns its path."""
    t = _prep(data, t0_mjd, ebv_sfd, photon_index, at_kev, photon_index_source, select)
    f = None
    if fit == "decay":
        if y == "flux_density":
            raise ValueError('fit="decay" is drawn on magnitudes; use fit="afterglow" or "none" with y="flux_density"')
        f = fit_decay(t)
    elif fit == "afterglow":
        if z is None:
            raise ValueError("an afterglow fit needs z: ask the user or take it from the event's values")
        from .afterglow import fit_afterglow as _fit
        f = _fit(t, z, fixed=fixed, posterior=posterior, bin_dex=bin_dex, t_min_s=t_min_s, t_max_s=t_max_s,
                 host_extinction=host_extinction)
    path = path or _plot_path(title, "light-curve")
    html_path = None
    if path.lower().endswith(".html") or html:
        from .interactive import plot_interactive
        html_path = plot_interactive(t, path if path.lower().endswith(".html") else re.sub(r"\.(png|pdf|svg)$", "", path) + ".html",
                                     fit=f, y=y, title=title)
    if path.lower().endswith(".html"):
        pass
    elif y == "flux_density":
        plot_flux_density(t, path, fit=f, title=title, scale=scale, style=style, markers=markers, residuals=residuals,
                          uncertainty=uncertainty, labels=labels)
    elif y == "magnitude":
        plot_light_curve(t, path, fit=f, title=title, style=style, markers=markers, residuals=residuals, uncertainty=uncertainty)
    else:
        raise ValueError('y is "magnitude" or "flux_density"')
    return {"path": path, **({"html": html_path} if html_path else {}), "format": resolve_style(style).describe(),
            "caption_draft": draft_caption(t, f, y), **({"selection": t.meta["selection"]} if "selection" in t.meta else {}),
            **({"fit": _strip(dict(f))} if f else {}),
            **({"xray_conversion": t.meta["xray_conversion"]} if "xray_conversion" in t.meta else {})}


@_tool(name="plot_sed")
def plot_sed_tool(data: Any, times_days: list[float], z: float | None = None, path: str | None = None,
                  title: str | None = None, t0_mjd: float | None = None, ebv_sfd: float | None = None,
                  photon_index: float | None = None, at_kev: float = 1.0, photon_index_source: str = "",
                  window_dex: float = 0.15, posterior: bool = False, fixed: dict | None = None,
                  bin_dex: float | None = None, t_min_s: float | None = None, t_max_s: float | None = None,
                  host_extinction: bool = False, style: Any = None) -> dict:
    """Spectra (flux density against frequency, both log) at the given times after T0 in days: the afterglowpy
    model from radio to X-ray (fitted to the data when z is given) and the data within ±window_dex in log time of each
    epoch. Shows where the synchrotron breaks sit and which bands constrain them. style: as for plot_light_curve.
    Writes a PNG or PDF."""
    t = _prep(data, t0_mjd, ebv_sfd, photon_index, at_kev, photon_index_source)
    f = None
    if z is not None:
        from .afterglow import fit_afterglow as _fit
        f = _fit(t, z, fixed=fixed, posterior=posterior, bin_dex=bin_dex, t_min_s=t_min_s, t_max_s=t_max_s,
                 host_extinction=host_extinction)
    path = path or _plot_path(title, "spectrum")
    plot_sed(t, path, times_days, fit=f, window_dex=window_dex, title=title, style=style)
    return {"path": path, "format": resolve_style(style).describe(), **({"fit": _strip(dict(f))} if f else {})}


@_tool(name="plot_styles")
def plot_styles_tool() -> dict:
    """Journal figure formats the plot tools accept as style=: each preset's single- and double-column width (in, mm,
    TeX pt), font, dpi, palette, ticks and where its numbers come from. For an exact fit, pass the paper's own
    \\the\\columnwidth as width_pt."""
    return {"presets": list_styles(),
            "settings": ["preset", "column", "width_pt", "width_in", "width_mm", "aspect", "font_family", "font_size",
                         "usetex", "palette", "dpi", "ticks"]}


@_tool(name="xray_to_flux_density")
def xray_to_flux_density_tool(data: Any, photon_index: float, at_kev: float = 1.0, photon_index_source: str = "",
                              t0_mjd: float | None = None) -> dict:
    """Turn integrated X-ray fluxes ("0.3-10 keV", erg/cm2/s, e.g. Swift-XRT) into flux densities in mJy at at_kev, for
    a power-law spectrum of photon index Γ (N(E) ∝ E^-Γ). Γ is an assumption the result depends on: take it from the
    X-ray spectrum (a circular or the XRT team's fit) and pass where it came from. Returns the rows."""
    t = xray_to_flux_density(_load(data, t0_mjd), photon_index, at_kev, photon_index_source)
    return {"rows": to_rows(t), "xray_conversion": t.meta["xray_conversion"]}


@_tool(name="save_table")
def save_table_tool(data: Any, name: str, note: str = "", overwrite: bool = False, t0_mjd: float | None = None,
                    ebv_sfd: float | None = None) -> dict:
    """Save photometry to the local workspace as <name>.ecsv (with a note and its sources) so it can be used later by
    name. Pass ebv_sfd to save it extinction-corrected."""
    t = _load(data, t0_mjd)
    if ebv_sfd is not None:
        t = correct(t, ebv_sfd)
    return {"path": str(save_table(t, name, note=note, overwrite=overwrite)), "rows": len(t)}


@_tool(name="list_workspace")
def list_workspace_tool() -> dict:
    """What is in the local workspace ($STARITHM_WORKSPACE or ~/starithm-workspace): saved tables, plots, the FITS index."""
    return list_workspace()


@_tool(name="index_fits")
def index_fits_tool(folder: str, recursive: bool = True) -> dict:
    """Index the headers of the user's FITS images in a folder (read-only; headers only, never pixels): object,
    time, filter, exposure, telescope, WCS centre and footprint. Run again to pick up new or changed files."""
    from .fits_index import index_fits
    return index_fits(folder, recursive=recursive)


@_tool(name="find_fits")
def find_fits_tool(ra_deg: float | None = None, dec_deg: float | None = None, radius_deg: float = 0.25, filter: str | None = None,
                   mjd_from: float | None = None, mjd_to: float | None = None, object: str | None = None) -> dict:
    """Find indexed frames covering a position (WCS footprint, or pointing within radius_deg without a WCS), in a
    time range (MJD), filter or object name. Sorted by time."""
    from .fits_index import find_fits
    return find_fits(ra_deg, dec_deg, radius_deg, filter, mjd_from, mjd_to, object)


@_tool()
def review_study(paper_path: str, values_path: str, port: int | None = None, open_browser: bool = True) -> dict:
    """Show the researcher every value a study used, next to the paper, so they can check them before trusting it.
    Call this BEFORE finalising any study or paper you wrote. While doing the study, keep a values.json beside the
    paper: one entry per value the paper uses (measurements, limits, redshifts, model numbers, assumptions), each with
    a stable id, value, unit, band, time, event, kind, source ({"type": "starithm", "circular": 31070, "quote": "..."};
    or "paper" with arxiv + quote, "model", "file", "other") and used_in ([{"where": "Table 1", "page": 4}]). Format:
    the starithm-toolkit README, or values.schema.json in the package.

    Starts a local page (127.0.0.1 only; reused if already running for these files): the PDF on the left, a card per
    value on the right with its source quote and link; the researcher approves, marks wrong (with the right value) or
    unsure. Verdicts are saved to review.json next to values.json: read them with review_status, fix the data, rerun,
    rebuild the paper and values.json, and ask the researcher to look again (changed values show as changed)."""
    from .review import load_values, review_status as _status, start_review
    srv, reused = start_review(paper_path, values_path, port, open_browser=open_browser)
    st = _status(values_path)
    return {"url": srv.url, "reused_running_server": reused, "values": st["total"], "already_reviewed": st["checked"],
            "summary": st["summary"], "review_file": st["review_path"],
            "tell_the_user": f"Open {srv.url} to check the {st['total']} values next to the paper. Approve (1), "
                             "wrong (2, with the right value) or unsure (3); j/k move between values.",
            "warnings": load_values(values_path)["warnings"][:20]}


@_tool()
def review_status(values_path: str) -> dict:
    """The researcher's verdicts on a study's values (from review.json next to values.json): how many are approved,
    wrong, unsure, unchecked, or changed since they were checked, and the list of wrong / unsure values with the right
    value and note the researcher gave. Fix those, rerun the analysis, rebuild the paper and values.json, then call
    review_study again. Do not call a study final while values are wrong, unsure or unchecked."""
    from .review import review_status as _status
    return _status(values_path)


def _survey_answer(t, save_as: str | None, note: str, max_rows: int = 500) -> dict:
    meta = {k: v for k, v in t.meta.items() if isinstance(v, (str, int, float, bool, dict, type(None)))}
    out = {"n_rows": len(t), "detections": sum(1 for r in t if not r["limit"]), "upper_limits": sum(1 for r in t if r["limit"]),
           "bands": sorted({str(r["band"]) for r in t}), "provenance": meta, "rows": to_rows(t)[:max_rows]}
    if len(t) > max_rows:
        out["rows_note"] = f"first {max_rows} rows shown; save_as keeps all {len(t)}"
    if save_as:
        out["saved"] = str(save_table(t, save_as, note=note, overwrite=True))
    return out


@_tool(name="ztf_photometry")
def ztf_photometry_tool(ztf_name: str, forced: bool = True, save_as: str | None = None) -> dict:
    """ZTF light curve of one supernova / TDE / transient from the ALeRCE broker, fetched from this machine (no
    account): alert detections (PSF on difference images), 5-sigma non-detection limits, and ZTF forced photometry
    when ALeRCE has it (about 2023 on). Give the ZTF name (TNS and the Starithm MCP list it, e.g. 'ZTF19aapreis').
    MJDs are mid-exposure. Each row's source names ALeRCE and the object; cite ALeRCE (Förster et al. 2021) and ZTF.
    save_as keeps the table in the workspace."""
    from .survey_photometry import ztf_photometry
    t = ztf_photometry(ztf_name, forced=forced)
    return _survey_answer(t, save_as, f"ZTF via ALeRCE, {ztf_name}, fetched {dt.date.today().isoformat()}")


@_tool(name="atlas_forced_photometry")
def atlas_forced_photometry_tool(ra_deg: float | None = None, dec_deg: float | None = None, mjd_min: float | None = None,
                                 mjd_max: float | None = None, task_url: str | None = None, max_wait_s: float = 300,
                                 snr_detect: float = 3.0, limit_sigma: float = 3.0, save_as: str | None = None) -> dict:
    """ATLAS forced photometry at a position (whole sky, 2015 on), on the user's OWN ATLAS account. The token is read
    from ~/.config/starithm-toolkit/credentials.ini ([atlas] token = ...); never ask the user to paste it in chat. Jobs
    queue on a volunteer-run server: if it is not done within max_wait_s you get task_url; call again with it to
    collect (do not resubmit). Detection at uJy/duJy >= snr_detect, else a 3- or 5-sigma upper limit; MJDs are
    mid-exposure; every row names the job id. Keep mjd_min/mjd_max to the transient (e.g. 30 d before discovery to a
    year after): long windows load the server."""
    from .survey_photometry import AtlasClient
    if task_url is None and (ra_deg is None or dec_deg is None or mjd_min is None):
        raise ValueError("give ra_deg, dec_deg and mjd_min (or task_url from an earlier call)")
    r = AtlasClient().fetch(ra_deg or 0.0, dec_deg or 0.0, mjd_min or 0.0, mjd_max, task_url=task_url, max_wait_s=max_wait_s,
                            snr_detect=snr_detect, limit_sigma=limit_sigma)
    if r["status"] != "done":
        return r
    return {"status": "done", "job": r["job"], **_survey_answer(r["table"], save_as, f"ATLAS forced photometry job {r['job']}")}


@_tool()
def about() -> dict:
    """What this toolkit is and how to use it with the Starithm MCP."""
    return {"name": "starithm-toolkit", "version": __version__,
            "with_starithm_mcp": "Get rows with the Starithm MCP (get_event_values, get_light_curve), pass them here as `data`.",
            "workspace": str(workspace_dir(create=False)),
            "source": "https://github.com/Starithm/starithm-toolkit", "licence": "BSD-3-Clause"}


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
