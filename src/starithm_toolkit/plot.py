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
            b = f["best_fit"]
            txt = (f"{f['model'].split(',')[0]}: log E0 = {b['log10_E0']:.2f}, log n0 = {b['log10_n0']:.2f}, "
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
