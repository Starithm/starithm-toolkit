"""Publication-style light-curve plot: magnitude against time after T0 (log), one colour per band, limits as open
triangles, the fit (from fit.fit_decay) as lines. Saved to a file; nothing is shown on screen."""
from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DAY = 86400.0


def plot_light_curve(table, path: str, fit: dict | None = None, title: str | None = None) -> str:
    """Write the plot to `path` (.png or .pdf) and return the path."""
    rows = [r for r in table if r["t"] is not None and r["t"] > 0 and r["mag"] is not None and r["mag"] == r["mag"]]
    if not rows:
        raise ValueError("nothing to plot: no magnitudes with a time after T0")
    bands = sorted({f"{r['band']}{' (Vega)' if r['system'] == 'Vega' else ''}" for r in rows})
    colours = plt.get_cmap("tab10" if len(bands) <= 10 else "tab20")
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    for i, b in enumerate(bands):
        c = colours(i % (10 if len(bands) <= 10 else 20))
        det = [r for r in rows if f"{r['band']}{' (Vega)' if r['system'] == 'Vega' else ''}" == b and not r["limit"]]
        lim = [r for r in rows if f"{r['band']}{' (Vega)' if r['system'] == 'Vega' else ''}" == b and r["limit"]]
        if det:
            ax.errorbar([r["t"] / DAY for r in det], [r["mag"] for r in det],
                        yerr=[0 if (r["mag_err"] is None or r["mag_err"] != r["mag_err"]) else r["mag_err"] for r in det],
                        fmt="o", ms=4, color=c, label=b, capsize=2, lw=1)
        if lim:
            ax.plot([r["t"] / DAY for r in lim], [r["mag"] for r in lim], "v", mfc="none", color=c, ms=6,
                    label=None if det else f"{b} (limit)")
        if fit and fit.get("fit") and b in fit["fit"]["bands"] and fit.get("_predict"):
            tt = np.logspace(math.log10(min(r["t"] for r in rows)), math.log10(max(r["t"] for r in rows)), 200)
            ax.plot(tt / DAY, [fit["_predict"](b, x) for x in tt], "-", color=c, lw=1, alpha=0.8)
    ax.set_xscale("log")
    ax.invert_yaxis()
    ax.set_xlabel("Time since T0 (days)")
    ax.set_ylabel("Magnitude")
    if fit and fit.get("fit"):
        f = fit["fit"]
        txt = (f"α = {f['alpha']['median']:.2f} +{f['alpha']['plus']:.2f}/−{f['alpha']['minus']:.2f}" if "alpha" in f else
               f"α₁ = {f['alpha_1']['median']:.2f}, α₂ = {f['alpha_2']['median']:.2f}, t_b = {f['t_break_s']['median'] / DAY:.2f} d")
        ax.text(0.02, 0.03, txt, transform=ax.transAxes, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
