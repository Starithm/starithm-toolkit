"""Publication-style light-curve plot: magnitude against time after T0 (log), one colour per band, limits as open
triangles, the fit (from fit.fit_decay) as lines. Saved to a file; nothing is shown on screen."""
from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .convert import band_key  # noqa: E402

DAY = 86400.0
KEY_ORDER = ["uvw2", "uvm2", "uvw1", "U", "u", "B", "g", "V", "R", "r", "I", "i", "z", "y", "J", "H", "Ks", "K"]
MARKERS = ["o", "s", "D", "^", "P", "X"]


def plot_light_curve(table, path: str, fit: dict | None = None, title: str | None = None) -> str:
    """Write the plot to `path` (.png or .pdf) and return the path."""
    rows = [r for r in table if r["t"] is not None and r["t"] > 0 and r["mag"] is not None and r["mag"] == r["mag"]]
    if not rows:
        raise ValueError("nothing to plot: no magnitudes with a time after T0")
    def label(r):
        return f"{r['band']}{' (Vega)' if r['system'] == 'Vega' else ''}"
    bands = sorted({label(r) for r in rows})
    # One colour per filter family (r, r', SDSS-r share one), a different marker for each label in it.
    fam = {b: band_key(b.replace(" (Vega)", "")) for b in bands}
    families = sorted(set(fam.values()), key=lambda k: (KEY_ORDER.index(k) if k in KEY_ORDER else len(KEY_ORDER), k))
    many = len(families) > 10
    colours = plt.get_cmap("tab20" if many else "tab10")
    colour = {k: colours(i % (20 if many else 10)) for i, k in enumerate(families)}
    bands.sort(key=lambda b: (families.index(fam[b]), b))  # legend in wavelength order, families together
    marker = {}
    for k in families:
        for j, b in enumerate(x for x in bands if fam[x] == k):
            marker[b] = MARKERS[j % len(MARKERS)]
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    afterglow = bool(fit and fit.get("fit") and "best_fit" in fit["fit"])
    tt = np.logspace(math.log10(min(r["t"] for r in rows)), math.log10(max(r["t"] for r in rows)), 200)
    drawn = set()
    for b in bands:
        c = colour[fam[b]]
        det = [r for r in rows if label(r) == b and not r["limit"]]
        lim = [r for r in rows if label(r) == b and r["limit"]]
        if det:
            ax.errorbar([r["t"] / DAY for r in det], [r["mag"] for r in det],
                        yerr=[0 if (r["mag_err"] is None or r["mag_err"] != r["mag_err"]) else r["mag_err"] for r in det],
                        fmt=marker[b], ms=4, color=c, label=b, capsize=2, lw=1)
        if lim:
            ax.plot([r["t"] / DAY for r in lim], [r["mag"] for r in lim], "v", mfc="none", color=c, ms=6,
                    label=None if det else f"{b} (limit)")
        if fit and fit.get("fit") and b in fit["fit"]["bands"] and fit.get("_predict"):
            key = fam[b] if afterglow else b  # an afterglow model depends only on frequency: one line per family
            if key in drawn:
                continue
            drawn.add(key)
            ax.plot(tt / DAY, [fit["_predict"](b, x) for x in tt], "-", color=c, lw=1, alpha=0.8)
    ax.set_xscale("log")
    ax.invert_yaxis()
    ax.set_xlabel("Time since T0 (days)")
    systems = {r["system"] for r in rows}
    ylab = "AB magnitude" if systems == {"AB"} else "Magnitude (AB; Vega where marked)" if "Vega" in systems else "Magnitude"
    if "extinction" in getattr(table, "meta", {}):
        ylab += ", Galactic extinction corrected"
    ax.set_ylabel(ylab)
    if fit and fit.get("fit"):
        f = fit["fit"]
        if "best_fit" in f:  # afterglow model (afterglow.fit_afterglow)
            # Say which numbers these are: with a posterior, its medians (what a paper quotes); else the best fit.
            post = f.get("posterior") or {}
            b = {k: (post[k]["median"] if k in post else f["best_fit"][k]) for k in ("log10_E0", "log10_n0", "p", "theta_c")}
            lead = "posterior median" if post else "best fit"
            txt = (f"{f['model'].split(',')[0]} ({lead}): log E0 = {b['log10_E0']:.2f}, log n0 = {b['log10_n0']:.2f}, "
                   f"p = {b['p']:.2f}, θc = {b['theta_c']:.3f}")
        elif "alpha" in f:
            txt = f"α = {f['alpha']['median']:.2f} +{f['alpha']['plus']:.2f}/−{f['alpha']['minus']:.2f}"
        else:
            txt = f"α₁ = {f['alpha_1']['median']:.2f}, α₂ = {f['alpha_2']['median']:.2f}, t_b = {f['t_break_s']['median'] / DAY:.2f} d"
        ax.text(0.02, 0.03, txt, transform=ax.transAxes, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    from pathlib import Path
    Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(path).expanduser())
    plt.close(fig)
    return path


# ── Flux density (mJy) against time, and spectra: the way afterglow papers plot all bands together ──

def _regime(nu: float) -> str:
    return "radio" if nu < 1e12 else "xray" if nu > 3e16 else "uvoir"


def _band_label(band: str, nu: float) -> str:
    return band if any(u in band.lower() for u in ("ghz", "mhz", "kev")) else band


def auto_scale(bands_nu: dict) -> dict:
    """Factors that spread bands of one regime apart, as papers do ("6 GHz × 4", "i / 4"): within radio, UV/optical/IR
    and X-ray separately, bands in order of frequency get 2^(c − i), c = (n − 1) // 2; a regime with one band gets 1."""
    out = {}
    for reg in ("radio", "uvoir", "xray"):
        bs = sorted((b for b, nu in bands_nu.items() if _regime(nu) == reg), key=lambda b: bands_nu[b])
        c = (len(bs) - 1) // 2
        for i, b in enumerate(bs):
            out[b] = 2.0 ** (c - i) if len(bs) > 1 else 1.0
    return out


def _factor_text(k: float) -> str:
    if abs(k - 1) < 1e-9:
        return ""
    return f" × {k:g}" if k > 1 else f" / {1 / k:g}"


def plot_flux_density(table, path: str, fit: dict | None = None, title: str | None = None, scale="auto") -> str:
    """Flux density (mJy) against time since T0 (days), both log: every band with a known frequency, radio to X-ray,
    limits as open triangles, and an afterglow fit's model at each band's frequency (a fit to some bands is drawn as a
    prediction for the others). scale: "auto" (spread bands apart, factors in the legend), None, or {band: factor}.
    Integrated X-ray fluxes need converting first (fluxdensity.xray_to_flux_density)."""
    from .fluxdensity import points_mjy
    pts, skipped = points_mjy(table)
    if not pts:
        raise ValueError("nothing to plot: no point with a time after T0 and a known frequency"
                         + (f" (bands without one: {', '.join(sorted(skipped))})" if skipped else ""))
    # One colour per filter family ("i", "i'", "SDSS i" together); radio and X-ray bands stay as written.
    def fam(p):
        return p["band"] if _regime(p["nu"]) != "uvoir" else band_key(p["band"])
    for p in pts:
        p["band"] = fam(p)
    nu_of = {}
    for p in pts:
        nu_of.setdefault(p["band"], p["nu"])
    bands = sorted(nu_of, key=lambda b: nu_of[b])
    k = auto_scale(nu_of) if scale == "auto" else ({} if scale is None else dict(scale))
    colours = plt.get_cmap("tab20" if len(bands) > 10 else "tab10")
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=150)
    model = fit.get("_model") if fit and fit.get("fit") else None
    t_all = [p["t"] for p in pts]
    tt = np.logspace(math.log10(min(t_all)) - 0.15, math.log10(max(t_all)) + 0.15, 200)
    for i, b in enumerate(bands):
        c, f = colours(i % (20 if len(bands) > 10 else 10)), k.get(b, 1.0)
        det = [p for p in pts if p["band"] == b and not p["limit"]]
        lim = [p for p in pts if p["band"] == b and p["limit"]]
        lab = f"{_band_label(b, nu_of[b])}{_factor_text(f)}"
        if det:
            ax.errorbar([p["t"] / DAY for p in det], [p["f"] * f for p in det],
                        yerr=[0 if p["f_err"] != p["f_err"] else p["f_err"] * f for p in det],
                        fmt=MARKERS[i % len(MARKERS)], ms=4, color=c, capsize=2, lw=1, label=lab)
        if lim:
            ax.plot([p["t"] / DAY for p in lim], [p["f"] * f for p in lim], "v", mfc="none", color=c, ms=6,
                    label=None if det else f"{lab} (limit)")
        if model is not None:
            ax.plot(tt / DAY, np.asarray(model(tt, np.full_like(tt, nu_of[b]))) * f, "-", color=c, lw=1, alpha=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Time since T0 (days)")
    ax.set_ylabel("Flux density (mJy)" + (", Galactic extinction corrected" if "extinction" in getattr(table, "meta", {}) else ""))
    if fit and fit.get("fit") and "best_fit" in fit["fit"]:
        fb = fit["fit"]
        lead = "posterior median" if fb.get("posterior") else "best fit"
        vals = {kk: (fb["posterior"][kk]["median"] if fb.get("posterior") and kk in fb["posterior"] else fb["best_fit"][kk])
                for kk in ("log10_E0", "log10_n0", "p", "theta_c")}
        ax.text(0.02, 0.03, f"{fb['model'].split(',')[0]} ({lead}): log E0 = {vals['log10_E0']:.2f}, log n0 = {vals['log10_n0']:.2f}, "
                f"p = {vals['p']:.2f}, θc = {vals['theta_c']:.3f}", transform=ax.transAxes, fontsize=7)
    xc = getattr(table, "meta", {}).get("xray_conversion")
    if xc and xc.get("rows"):
        ax.text(0.98, 0.97, f"X-ray: Γ = {xc['photon_index']:g} assumed", transform=ax.transAxes, fontsize=7, ha="right", va="top")
    if title:
        ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="lower left", bbox_to_anchor=(0, 0.06))
    fig.tight_layout()
    from pathlib import Path
    Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(path).expanduser())
    plt.close(fig)
    return path


def plot_sed(table, path: str, times_days: list[float], fit: dict | None = None, window_dex: float = 0.15,
             title: str | None = None) -> str:
    """Spectra: flux density (mJy) against frequency (Hz), both log, at each of `times_days` — the afterglow fit's model
    from radio to X-ray, and the data taken within ±window_dex in log10 t of each time (not shifted in time)."""
    from .fluxdensity import points_mjy
    if not times_days:
        raise ValueError("give at least one time (days after T0)")
    pts, _ = points_mjy(table)
    model = fit.get("_model") if fit and fit.get("fit") else None
    if not pts and model is None:
        raise ValueError("nothing to plot: no data with a known frequency and no model")
    colours = plt.get_cmap("viridis")
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    nus = np.logspace(8.5, 19.5, 300)
    shown = 0
    for i, td in enumerate(sorted(times_days)):
        c = colours(i / max(1, len(times_days) - 1) * 0.9)
        ts = td * DAY
        if model is not None:
            ax.plot(nus, np.asarray(model(np.full_like(nus, ts), nus)), "-", color=c, lw=1.2, label=f"{td:g} d")
        near = [p for p in pts if abs(math.log10(p["t"] / ts)) <= window_dex]
        det = [p for p in near if not p["limit"]]
        lim = [p for p in near if p["limit"]]
        if det:
            ax.errorbar([p["nu"] for p in det], [p["f"] for p in det],
                        yerr=[0 if p["f_err"] != p["f_err"] else p["f_err"] for p in det],
                        fmt="o", ms=4, color=c, capsize=2, lw=1, label=None if model is not None else f"{td:g} d")
        if lim:
            ax.plot([p["nu"] for p in lim], [p["f"] for p in lim], "v", mfc="none", color=c, ms=6)
        shown += len(near)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Flux density (mJy)")
    fb = (fit or {}).get("fit") or {}
    dust = (f"host A_B = {fb['host_A_B']:.2f} (SMC)" if "host_A_B" in fb else "no host extinction") + ", no IGM absorption"
    ax.text(0.02, 0.03, f"data within ±{window_dex:g} dex of each time ({shown} points); model: {dust}",
            transform=ax.transAxes, fontsize=7)
    if title:
        ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    from pathlib import Path
    Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(path).expanduser())
    plt.close(fig)
    return path
