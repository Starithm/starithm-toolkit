"""Publication-style light-curve plot: magnitude against time after T0 (log), one colour per band, limits as open
triangles, the fit (from fit.fit_decay) as lines. Saved to a file; nothing is shown on screen."""
from __future__ import annotations

import functools
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .convert import band_key  # noqa: E402
from .style import Style, resolve  # noqa: E402


def _styled(fn):
    """Draw under a journal style (style.py): style=None keeps the screen default; "mnras", "aanda", "aas", "nature" or
    a dict set size, fonts, ticks, colours and dpi. The resolved style is passed on as _st."""
    @functools.wraps(fn)
    def wrapper(*a, style=None, **k):
        st = resolve(style)
        with plt.rc_context(st.rc()):
            return fn(*a, _st=st, **k)
    return wrapper


def _fs(st: Style, kind: str, default: float) -> float:
    """Font size for in-plot text / legends / titles: the old fixed sizes on screen, the style's sizes in a journal style."""
    if st.name == "default":
        return default
    return {"text": st.font_size - 1, "legend": st.font_size - 1, "title": st.font_size}[kind]


def _ms(st: Style, default: float) -> float:
    return default if st.name == "default" else plt.rcParams["lines.markersize"]


def _save(fig, path: str, st: Style) -> None:
    from pathlib import Path
    from . import __version__
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    # Credit in the file's metadata only, never on the figure (it goes into the user's paper).
    meta = {"Software": f"starithm-toolkit {__version__} (doi:10.5281/zenodo.25035040)"} if p.suffix.lower() in (".png", ".pdf") else None
    if p.suffix.lower() == ".pdf":
        meta = {"Creator": meta["Software"]}
    fig.savefig(p, dpi=st.dpi if p.suffix.lower() not in (".pdf", ".svg", ".eps") else None, metadata=meta)
    plt.close(fig)

DAY = 86400.0
KEY_ORDER = ["uvw2", "uvm2", "uvw1", "U", "u", "B", "g", "V", "R", "r", "I", "i", "z", "y", "J", "H", "Ks", "K"]
MARKERS = ["o", "s", "D", "^", "P", "X"]
SOURCE_MARKERS = ["o", "s", "D", "^", "v", "<", ">", "p", "h", "P", "X", "*", "d", "8", "H"]


def _source_label(source: str, telescope: str | None) -> str:
    """"ZTF (GCN 45843)" for a legend: the telescope, short, and where the value came from."""
    tel = (telescope or "").split(" / ")[0].strip()
    tel = tel if len(tel) <= 18 else tel[:16] + "…"
    src = str(source or "").strip()
    if tel and src and tel.lower() not in src.lower():
        return f"{tel} ({src})"
    return src or tel or "unknown"


def _setup(st: Style, residuals: bool, aspect: float | None, legend_rows: int = 0):
    """A figure with one axis, or a main axis over a residuals panel (height 3:1, shared time axis). Constrained layout
    keeps the width exact (a journal column); a legend below the plot (legend_rows lines in two columns) adds height."""
    w, h = st.figsize(aspect)
    h += legend_rows * (st.font_size + 2) / 72.0
    if not residuals:
        fig, ax = plt.subplots(figsize=(w, h), dpi=150, layout="constrained")
        return fig, ax, None
    fig, (ax, rx) = plt.subplots(2, 1, figsize=(w, h * 1.25), dpi=150, sharex=True, layout="constrained",
                                 gridspec_kw={"height_ratios": [3, 1]})
    fig.get_layout_engine().set(hspace=0.0, h_pad=0.02)
    return fig, ax, rx


def _point_style(own: bool, mixed: bool, colour, st: Style) -> dict:
    """The user's own points filled with a dark edge, the literature's open, when a figure holds both."""
    if not mixed:
        return {"color": colour}
    if own:
        return {"color": colour, "mec": "black", "mew": 0.6}
    return {"color": colour, "mfc": "white", "mew": 0.9}


def _legend_blocks(ax, st: Style, extra: list, loc=None, bottom_ax=None, many: bool = False, **kw):
    """The band legend plus proxy entries (sources, this work / literature). With many entries (one per Circular) the
    legend goes below the figure in two columns, so it never covers data at column width."""
    from matplotlib.lines import Line2D
    handles, labels = ax.get_legend_handles_labels()  # limits-only bands keep their own "(limit)" entries
    for spec in extra:
        handles.append(Line2D([], [], ls="none", **spec["style"])); labels.append(spec["label"])
    if not handles:
        return
    kw.pop("ncol", None)
    if many:
        ax.figure.legend(handles, labels, fontsize=_fs(st, "legend", 7) - 0.5, frameon=False, loc="outside lower center",
                         ncol=2, columnspacing=1.0, handletextpad=0.3, labelspacing=0.25)
    else:
        ax.legend(handles, labels, fontsize=_fs(st, "legend", 7), frameon=False, loc=loc, **kw)


@_styled
def plot_light_curve(table, path: str, fit: dict | None = None, title: str | None = None, markers: str = "band",
                     residuals: bool = False, uncertainty: bool = True, _st: Style = None) -> str:
    """Magnitude against time after T0 (log). Write to `path` (.png or .pdf) and return the path. style=: style.py.
    markers: "band" (a shape per band label) or "source" (a shape per telescope / Circular, colours per band).
    The user's own points (photometry.is_own) are filled and the literature's open when both are present.
    residuals: an observed − model panel. uncertainty: shade the fit's 16–84 % band when the fit has a posterior."""
    from .photometry import is_own
    rows = [r for r in table if r["t"] is not None and r["t"] > 0 and r["mag"] is not None and r["mag"] == r["mag"]]
    if not rows:
        raise ValueError("nothing to plot: no magnitudes with a time after T0")
    def label(r):
        return f"{r['band']}{' (Vega)' if r['system'] == 'Vega' else ''}"
    bands = sorted({label(r) for r in rows})
    # One colour per filter family (r, r', SDSS-r share one), a different marker for each label in it.
    fam = {b: band_key(b.replace(" (Vega)", "")) for b in bands}
    families = sorted(set(fam.values()), key=lambda k: (KEY_ORDER.index(k) if k in KEY_ORDER else len(KEY_ORDER), k))
    cl = _st.colours(len(families))
    colour = {k: cl[i] for i, k in enumerate(families)}
    bands.sort(key=lambda b: (families.index(fam[b]), b))  # legend in wavelength order, families together
    marker = {}
    for k in families:
        for j, b in enumerate(x for x in bands if fam[x] == k):
            marker[b] = MARKERS[j % len(MARKERS)]
    own = {id(r): is_own(r, table) for r in rows}
    mixed = len(set(own.values())) > 1
    srcs = sorted({_source_label(r["source"], r["telescope"]) for r in rows if not r["limit"]})
    smark = {s_: SOURCE_MARKERS[i % len(SOURCE_MARKERS)] for i, s_ in enumerate(srcs)}
    n_extra = (len(srcs) if markers == "source" else 0) + (2 if mixed else 0)
    fig, ax, rx = _setup(_st, residuals, 4.4 / 6.4 if _st.name == "default" else None,
                         legend_rows=(n_extra + len(bands) + 1) // 2 if n_extra >= 4 else 0)
    afterglow = bool(fit and fit.get("fit") and "best_fit" in fit["fit"])
    tt = np.logspace(math.log10(min(r["t"] for r in rows)), math.log10(max(r["t"] for r in rows)), 120)
    drawn = set()
    ms = _ms(_st, 4)
    for b in bands:
        c = colour[fam[b]]
        det = [r for r in rows if label(r) == b and not r["limit"]]
        lim = [r for r in rows if label(r) == b and r["limit"]]
        first = True
        groups = {}
        for r in det:
            key = (smark[_source_label(r["source"], r["telescope"])] if markers == "source" else marker[b], own[id(r)])
            groups.setdefault(key, []).append(r)
        for (mk, mine), rs in groups.items():
            ax.errorbar([r["t"] / DAY for r in rs], [r["mag"] for r in rs],
                        yerr=[0 if (r["mag_err"] is None or r["mag_err"] != r["mag_err"]) else r["mag_err"] for r in rs],
                        fmt=mk, ms=ms * (1.15 if mine and mixed else 1), lw=1,
                        capsize=2 if _st.name == "default" else None, **_point_style(mine, mixed, c, _st))
            first = False
        if lim:
            ax.plot([r["t"] / DAY for r in lim], [r["mag"] for r in lim], "v", mfc="none", color=c, ms=_ms(_st, 6) * (1 if _st.name == "default" else 1.4),
                    label=None if det else f"{b} (limit)")
        if fit and fit.get("fit") and b in fit["fit"]["bands"] and fit.get("_predict"):
            key = fam[b] if afterglow else b  # an afterglow model depends only on frequency: one line per family
            if key in drawn:
                continue
            drawn.add(key)
            ax.plot(tt / DAY, [fit["_predict"](b, x) for x in tt], "-", color=c, lw=1, alpha=0.8)
            if uncertainty and fit.get("_predict_band"):
                lo_hi = np.array([fit["_predict_band"](b, x) for x in tt])
                ax.fill_between(tt / DAY, lo_hi[:, 0], lo_hi[:, 1], color=c, alpha=0.18, lw=0)
            elif uncertainty and afterglow and fit.get("_band"):
                from .convert import band_frequency, mjy_to_mag
                nu = band_frequency(b.replace(" (Vega)", ""))
                if nu:
                    lo, hi = fit["_band"](tt, np.full_like(tt, nu))
                    ax.fill_between(tt / DAY, [mjy_to_mag(x)[0] if x > 0 else np.nan for x in hi],
                                    [mjy_to_mag(x)[0] if x > 0 else np.nan for x in lo], color=c, alpha=0.18, lw=0)
            if rx is not None:
                o = [r for r in det if label(r) == b or (afterglow and fam[label(r)] == fam[b])]
                for r in o:
                    pred = fit["_predict"](label(r).replace(" (Vega)", "") if afterglow else b, r["t"])
                    if pred == pred:
                        mine = own[id(r)]
                        mk = smark[_source_label(r["source"], r["telescope"])] if markers == "source" else marker[label(r)]
                        rx.errorbar([r["t"] / DAY], [r["mag"] - pred],
                                    yerr=[0 if (r["mag_err"] is None or r["mag_err"] != r["mag_err"]) else r["mag_err"]],
                                    fmt=mk, ms=ms * 0.85, lw=0.8, capsize=0, **_point_style(mine, mixed, c, _st))
    ax.set_xscale("log")
    ax.invert_yaxis()
    systems = {r["system"] for r in rows}
    ylab = "AB magnitude" if systems == {"AB"} else "Magnitude (AB; Vega where marked)" if "Vega" in systems else "Magnitude"
    if "extinction" in getattr(table, "meta", {}):
        ylab += ", Galactic extinction corrected"
    ax.set_ylabel(ylab)
    if rx is not None:
        rx.axhline(0, color="0.3", lw=0.7, ls="--")
        rx.invert_yaxis()
        rx.set_ylabel("O − C (mag)")
        rx.set_xlabel("Time since T0 (days)")
    else:
        ax.set_xlabel("Time since T0 (days)")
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
        if _st.name == "default":  # in a journal style the fit's numbers belong in the caption
            ax.text(0.02, 0.03, txt, transform=ax.transAxes, fontsize=_fs(_st, "text", 8))
    if title:
        ax.set_title(title, fontsize=_fs(_st, "title", 10))
    # Bands as plain filled swatches (a band's first points may be open literature ones), then sources / this work.
    bandkeys = [{"label": b, "style": {"marker": (marker[b] if markers != "source" else "o"), "color": colour[fam[b]], "ms": ms}}
                for b in bands if any(label(r) == b and not r["limit"] for r in rows)]
    extra = []
    if markers == "source":
        extra += [{"label": s_, "style": {"marker": smark[s_], "color": "0.35", "mfc": "0.35", "ms": ms}} for s_ in srcs]
    if mixed:
        extra += [{"label": "this work", "style": {"marker": "o", "color": "0.2", "mec": "black", "ms": ms}},
                  {"label": "literature (open)", "style": {"marker": "o", "color": "0.2", "mfc": "white", "ms": ms}}]
    _legend_blocks(ax, _st, bandkeys + extra, loc="best" if _st.name != "default" else None, bottom_ax=rx,
                   many=len(extra) >= 4)
    _save(fig, path, _st)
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


@_styled
def plot_flux_density(table, path: str, fit: dict | None = None, title: str | None = None, scale="auto",
                      markers: str = "band", residuals: bool = False, uncertainty: bool = True, labels: str = "legend",
                      _st: Style = None) -> str:
    """Flux density (mJy) against time since T0 (days), both log: every band with a known frequency, radio to X-ray,
    limits as open triangles, and an afterglow fit's model at each band's frequency (a fit to some bands is drawn as a
    prediction for the others). scale: "auto" (spread bands apart, factors shown), None, or {band: factor}.
    markers: "band" or "source" (a shape per telescope / Circular). The user's own points are filled and the
    literature's open when both are present. residuals: an observed − model panel in mag. uncertainty: shade the
    posterior's 16–84 % band. labels: "legend" or "edge" (band names at the right end of each model curve).
    Integrated X-ray fluxes need converting first (fluxdensity.xray_to_flux_density)."""
    from .fluxdensity import points_mjy
    from .photometry import is_own
    pts, skipped = points_mjy(table)
    if not pts:
        raise ValueError("nothing to plot: no point with a time after T0 and a known frequency"
                         + (f" (bands without one: {', '.join(sorted(skipped))})" if skipped else ""))
    # One colour per filter family ("i", "i'", "SDSS i" together); radio and X-ray bands stay as written.
    def fam(p):
        return p["band"] if _regime(p["nu"]) != "uvoir" else band_key(p["band"])
    for p in pts:
        p["band"] = fam(p)
    rows_by_src = {str(r["source"] or ""): r for r in table}
    for p in pts:
        r = rows_by_src.get(str(p["source"] or ""))
        p["own"] = is_own(r, table) if r is not None else False
        p["slabel"] = _source_label(p["source"], r["telescope"] if r is not None else None)
    mixed = len({p["own"] for p in pts}) > 1
    nu_of = {}
    for p in pts:
        nu_of.setdefault(p["band"], p["nu"])
    bands = sorted(nu_of, key=lambda b: nu_of[b])
    k = auto_scale(nu_of) if scale == "auto" else ({} if scale is None else dict(scale))
    cl = _st.colours(len(bands))
    srcs = sorted({p["slabel"] for p in pts if not p["limit"]})
    smark = {s_: SOURCE_MARKERS[i % len(SOURCE_MARKERS)] for i, s_ in enumerate(srcs)}
    n_extra = (len(srcs) if markers == "source" else 0) + (2 if mixed else 0)
    fig, ax, rx = _setup(_st, residuals, 5.2 / 6.4 if _st.name == "default" else 0.85,
                         legend_rows=(n_extra + (len(bands) if labels == "legend" else 0) + 1) // 2 if n_extra >= 4 else 0)
    model = fit.get("_model") if fit and fit.get("fit") else None
    mband = fit.get("_band") if (fit and uncertainty) else None
    t_all = [p["t"] for p in pts]
    tt = np.logspace(math.log10(min(t_all)) - 0.15, math.log10(max(t_all)) + 0.15, 160)
    ms = _ms(_st, 4)
    edge, bandkeys = [], []
    for i, b in enumerate(bands):
        c, f = cl[i], k.get(b, 1.0)
        det = [p for p in pts if p["band"] == b and not p["limit"]]
        lim = [p for p in pts if p["band"] == b and p["limit"]]
        lab = f"{_band_label(b, nu_of[b])}{_factor_text(f)}"
        if det and labels == "legend":
            bandkeys.append({"label": lab, "style": {"marker": "o" if markers == "source" else MARKERS[i % len(MARKERS)], "color": c, "ms": ms}})
        dense = len(det) > 50
        groups = {}
        for p in det:
            groups.setdefault((smark[p["slabel"]] if markers == "source" else MARKERS[i % len(MARKERS)], p["own"]), []).append(p)
        first = True
        for (mk, mine), ps in groups.items():
            ax.errorbar([p["t"] / DAY for p in ps], [p["f"] * f for p in ps],
                        yerr=[0 if p["f_err"] != p["f_err"] else p["f_err"] * f for p in ps],
                        fmt=mk, ms=ms * (0.6 if dense else 1) * (1.15 if mine and mixed else 1), lw=0.6 if dense else 1,
                        capsize=2 if _st.name == "default" else None,
                        **_point_style(mine, mixed, c, _st))
            first = False
        if lim:
            ax.plot([p["t"] / DAY for p in lim], [p["f"] * f for p in lim], "v", mfc="none", color=c, ms=_ms(_st, 6) * (1 if _st.name == "default" else 1.4),
                    label=None if (det or labels != "legend") else f"{lab} (limit)")
        if model is not None:
            mf = np.asarray(model(tt, np.full_like(tt, nu_of[b]))) * f
            ax.plot(tt / DAY, mf, "-", color=c, lw=1, alpha=0.85)
            if mband is not None:
                lo, hi = mband(tt, np.full_like(tt, nu_of[b]))
                ax.fill_between(tt / DAY, np.asarray(lo) * f, np.asarray(hi) * f, color=c, alpha=0.18, lw=0)
            edge.append((b, lab, c, tt[-1] / DAY, mf[-1]))
            if rx is not None and det:
                fm = np.asarray(model(np.array([p["t"] for p in det]), np.array([p["nu"] for p in det])))
                for p, m_ in zip(det, fm):
                    if m_ > 0:
                        e = 0 if p["f_err"] != p["f_err"] else 2.5 / math.log(10) * p["f_err"] / p["f"]
                        mk = smark[p["slabel"]] if markers == "source" else MARKERS[i % len(MARKERS)]
                        rx.errorbar([p["t"] / DAY], [-2.5 * math.log10(p["f"] / m_)], yerr=[e], fmt=mk,
                                    ms=ms * (0.5 if dense else 0.85), lw=0.6, capsize=0, **_point_style(p["own"], mixed, c, _st))
        elif labels == "edge" and det:
            last = max(det, key=lambda p: p["t"])
            edge.append((b, lab, c, last["t"] / DAY, last["f"] * f))
    ax.set_xscale("log"); ax.set_yscale("log")
    ylab = "Flux density (mJy)" + (", Galactic extinction corrected" if "extinction" in getattr(table, "meta", {}) else "")
    ax.set_ylabel(ylab)
    if rx is not None:
        rx.axhline(0, color="0.3", lw=0.7, ls="--")
        rx.invert_yaxis()
        rx.set_ylabel("O − C (mag)")
        rx.set_xlabel("Time since T0 (days)")
    else:
        ax.set_xlabel("Time since T0 (days)")
    if labels == "edge":
        for _, lab, c, x, y in edge:
            if y > 0:
                ax.annotate(lab, (x, y), xytext=(3, 0), textcoords="offset points", color=c, va="center",
                            fontsize=_fs(_st, "legend", 7), annotation_clip=False)
        ax.set_xlim(right=ax.get_xlim()[1] * 1.6)
    if fit and fit.get("fit") and "best_fit" in fit["fit"]:
        fb = fit["fit"]
        lead = "posterior median" if fb.get("posterior") else "best fit"
        vals = {kk: (fb["posterior"][kk]["median"] if fb.get("posterior") and kk in fb["posterior"] else fb["best_fit"][kk])
                for kk in ("log10_E0", "log10_n0", "p", "theta_c")}
        if _st.name == "default":  # in a journal style the fit's numbers belong in the caption
            ax.text(0.02, 0.03, f"{fb['model'].split(',')[0]} ({lead}): log E0 = {vals['log10_E0']:.2f}, log n0 = {vals['log10_n0']:.2f}, "
                    f"p = {vals['p']:.2f}, θc = {vals['theta_c']:.3f}", transform=ax.transAxes, fontsize=_fs(_st, "text", 7))
    xc = getattr(table, "meta", {}).get("xray_conversion")
    if xc and xc.get("rows"):
        ax.text(0.98, 0.97, f"X-ray: Γ = {xc['photon_index']:g} assumed", transform=ax.transAxes, fontsize=_fs(_st, "text", 7), ha="right", va="top")
    if title:
        ax.set_title(title, fontsize=_fs(_st, "title", 10))
    extra = []
    if markers == "source":
        extra += [{"label": s_, "style": {"marker": smark[s_], "color": "0.35", "mfc": "0.35", "ms": ms}} for s_ in srcs]
    if mixed:
        extra += [{"label": "this work", "style": {"marker": "o", "color": "0.2", "mec": "black", "ms": ms}},
                  {"label": "literature (open)", "style": {"marker": "o", "color": "0.2", "mfc": "white", "ms": ms}}]
    if bandkeys or extra:
        _legend_blocks(ax, _st, bandkeys + extra, loc="lower left" if _st.name == "default" else "best", bottom_ax=rx,
                       many=len(extra) >= 4, handlelength=1.2, labelspacing=0.3)
    _save(fig, path, _st)
    return path


def draft_caption(table, fit: dict | None = None, kind: str = "magnitude") -> str:
    """A first draft of a figure caption from what the figure holds: the data's sources, corrections and the model.
    To edit, not to paste: check every claim against the paper."""
    from .photometry import is_own
    rows = [r for r in table if r["t"] is not None and r["t"] == r["t"]]
    circ = sorted({str(r["source"]) for r in rows if str(r["source"] or "").startswith(("GCN", "ATel"))},
                  key=lambda x: (x.split()[0], int(x.split()[-1]) if x.split()[-1].isdigit() else 0))
    own = sorted({str(r["source"]) for r in rows if is_own(r, table)})
    meta = getattr(table, "meta", {}) or {}
    bands = sorted({str(r["band"]) for r in rows})
    parts = [("Flux density" if kind == "flux_density" else "Light curve") + f" in {', '.join(bands[:8])}{'…' if len(bands) > 8 else ''}"]
    if own:
        parts.append(f"from this work ({', '.join(own)}; filled symbols)")
    if circ:
        parts.append(f"{'and ' if own else 'from '}GCN Circulars {', '.join(c.replace('GCN ', '') for c in circ[:12])}{'…' if len(circ) > 12 else ''}"
                     + (" (open symbols)" if own else ""))
    txt = " ".join(parts) + "."
    if "extinction" in meta:
        txt += f" Corrected for Galactic extinction, E(B−V)_SFD = {meta['extinction'].get('ebv_sfd')} (Schlafly & Finkbeiner 2011)."
    xc = meta.get("xray_conversion")
    if xc and xc.get("rows"):
        txt += f" X-ray fluxes converted to {xc['at_kev']:g} keV for a photon index Γ = {xc['photon_index']:g} ({xc.get('photon_index_from', 'source not stated')})."
    f = (fit or {}).get("fit") or {}
    if "best_fit" in f:
        post = f.get("posterior")
        txt += (f" Curves: {f['model'].split(',')[0]} forward-shock model (afterglowpy; Ryan et al. 2020), "
                + ("best fit, with the posterior's 16–84 % band shaded." if post else "best fit."))
        if f.get("host_A_B") is not None:
            txt += f" Host extinction (SMC, Pei 1992) A_B = {f['host_A_B']:.2f}."
    elif "alpha" in f or "alpha_1" in f:
        txt += " Curves: power-law decay fit with a shared index per band (emcee posterior median, 16–84 % band shaded)."
    sel = meta.get("selection")
    if sel:
        parts_ = []
        if sel.get("bands"): parts_.append("bands " + ", ".join(sel["bands"]) + " only")
        if sel.get("exclude_bands"): parts_.append("without " + ", ".join(sel["exclude_bands"]))
        if sel.get("sources"): parts_.append("from " + ", ".join(sel["sources"]) + " only")
        if sel.get("exclude_sources"): parts_.append("excluding " + ", ".join(sel["exclude_sources"]))
        if sel.get("t_min_s") or sel.get("t_max_s"): parts_.append(f"T0 + {sel.get('t_min_s') or 0:g}–{sel.get('t_max_s') or '∞'} s")
        txt += " Data selected: " + "; ".join(parts_) + "."
    txt += " Times are from T0."
    return txt


@_styled
def plot_sed(table, path: str, times_days: list[float], fit: dict | None = None, window_dex: float = 0.15,
             title: str | None = None, _st: Style = None) -> str:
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
    fig, ax = plt.subplots(figsize=_st.figsize(4.6 / 6.4 if _st.name == "default" else None), dpi=150)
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
                        fmt="o", ms=_ms(_st, 4), color=c, capsize=2 if _st.name == "default" else None, lw=1, label=None if model is not None else f"{td:g} d")
        if lim:
            ax.plot([p["nu"] for p in lim], [p["f"] for p in lim], "v", mfc="none", color=c, ms=_ms(_st, 6) * (1 if _st.name == "default" else 1.4))
        shown += len(near)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Flux density (mJy)")
    fb = (fit or {}).get("fit") or {}
    dust = (f"host A_B = {fb['host_A_B']:.2f} (SMC)" if "host_A_B" in fb else "no host extinction") + ", no IGM absorption"
    ax.text(0.02, 0.03, f"data within ±{window_dex:g} dex of each time ({shown} points); model: {dust}",
            transform=ax.transAxes, fontsize=_fs(_st, "text", 7))
    if title:
        ax.set_title(title, fontsize=_fs(_st, "title", 10))
    ax.legend(fontsize=_fs(_st, "legend", 7), frameon=False)
    fig.tight_layout()
    _save(fig, path, _st)
    return path
