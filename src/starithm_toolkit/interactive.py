"""Interactive light curves: a self-contained HTML file (Plotly, MIT licence; works offline) where each filter, each
source (a GCN Circular, your own file) and "this work" can be switched on and off, with the afterglow or decay model
following its filter. Hover shows the value, its error, the time and where it came from.

Optional dependency: pip install 'starithm-toolkit[interactive]'.
"""
from __future__ import annotations

import html
import json
import math

from .convert import band_frequency, band_key
from .plot import KEY_ORDER, _factor_text, _regime, _source_label, auto_scale

DAY = 86400.0
# Okabe & Ito (2008), yellow last; tab10 after eight.
COLOURS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#000000", "#F0E442",
           "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]
SYMBOLS = ["circle", "square", "diamond", "triangle-up", "x", "cross", "pentagon", "hexagon", "star", "triangle-left",
           "triangle-right", "hourglass", "bowtie", "star-diamond", "circle-x"]


def _plotly():
    try:
        import plotly.graph_objects as go
    except ImportError as e:  # pragma: no cover - depends on the extra
        raise ImportError("interactive figures need plotly: pip install 'starithm-toolkit[interactive]'") from e
    return go


def plot_interactive(table, path: str, fit: dict | None = None, y: str = "magnitude", title: str | None = None) -> str:
    """Write an interactive HTML light curve to `path` and return it. y: "magnitude" (AB / Vega as stored, reversed
    axis) or "flux_density" (mJy, both axes log; every band with a known frequency, radio to X-ray)."""
    go = _plotly()
    from .photometry import is_own
    pts = []
    if y == "flux_density":
        from .fluxdensity import points_mjy
        rows_by_src = {str(r["source"] or ""): r for r in table}
        raw, _ = points_mjy(table)
        for p in raw:
            r = rows_by_src.get(str(p["source"] or ""))
            fam = p["band"] if _regime(p["nu"]) != "uvoir" else band_key(p["band"])
            pts.append({"t": p["t"], "v": p["f"], "e": None if p["f_err"] != p["f_err"] else p["f_err"], "limit": p["limit"],
                        "fam": fam, "band": p["band"], "nu": p["nu"], "src": _source_label(p["source"], r["telescope"] if r is not None else None),
                        "own": is_own(r, table) if r is not None else False})
    elif y == "magnitude":
        for r in table:
            if r["t"] is None or not r["t"] == r["t"] or r["t"] <= 0 or r["mag"] is None or r["mag"] != r["mag"]:
                continue
            e = r["mag_err"]
            pts.append({"t": float(r["t"]), "v": float(r["mag"]), "e": None if (e is None or e != e) else float(e), "limit": bool(r["limit"]),
                        "fam": band_key(str(r["band"])), "band": f"{r['band']}{' (Vega)' if r['system'] == 'Vega' else ''}",
                        "nu": None, "src": _source_label(r["source"], r["telescope"]), "own": is_own(r, table)})
    else:
        raise ValueError('y is "magnitude" or "flux_density"')
    if not pts:
        raise ValueError("nothing to plot: no point with a time after T0" + (" and a known frequency" if y == "flux_density" else ""))

    fams = sorted({p["fam"] for p in pts}, key=lambda k: (KEY_ORDER.index(k) if k in KEY_ORDER else len(KEY_ORDER), k))
    if y == "flux_density":
        nu_of = {}
        for p in pts:
            nu_of.setdefault(p["fam"], p["nu"])
        fams.sort(key=lambda k: nu_of[k])
    colour = {f: COLOURS[i % len(COLOURS)] for i, f in enumerate(fams)}
    # Flux density: bands spread apart as in the static plot ("r / 2"), the factor in the filter's name.
    k = auto_scale(nu_of) if y == "flux_density" else {}
    if k:
        for p in pts:
            p["v"] *= k.get(p["fam"], 1.0)
            if p["e"] is not None:
                p["e"] *= k.get(p["fam"], 1.0)
    flabel = {f: f"{f}{_factor_text(k.get(f, 1.0))}" for f in fams}
    srcs = sorted({p["src"] for p in pts})
    symbol = {s: SYMBOLS[i % len(SYMBOLS)] for i, s in enumerate(srcs)}
    mixed = len({p["own"] for p in pts}) > 1

    fig = go.Figure()
    meta = []   # per trace: filter, source, own (for the checkboxes)
    for f in fams:
        for s in srcs:
            for lim in (False, True):
                g = [p for p in pts if p["fam"] == f and p["src"] == s and p["limit"] == lim]
                if not g:
                    continue
                own = g[0]["own"]
                fill = colour[f] if (own or not mixed) else "white"
                fig.add_trace(go.Scatter(
                    x=[p["t"] / DAY for p in g], y=[p["v"] for p in g], mode="markers",
                    name=f"{flabel[f]} · {s}{' (limit)' if lim else ''}", legendgroup=f, legendgrouptitle_text=flabel[f],
                    marker=dict(symbol="triangle-down-open" if lim else symbol[s], size=9 if own and mixed else 8,
                                color=fill if not lim else colour[f], line=dict(color="black" if own and mixed else colour[f], width=1.2)),
                    error_y=None if lim else dict(type="data", array=[p["e"] or 0 for p in g], visible=True, color=colour[f], thickness=1),
                    customdata=[[p["band"], s, p["e"] if p["e"] is not None else float("nan")] for p in g],
                    hovertemplate=("%{customdata[0]}: " + ("> " if lim else "") + "%{y:.3g}" + ("" if lim else " ± %{customdata[2]:.2g}")
                                   + "<br>T0 + %{x:.3f} d<br>%{customdata[1]}<extra></extra>")))
                meta.append({"fam": f, "src": s, "own": own, "model": False})
    # Model curves, one per filter, following that filter's checkbox.
    if fit and fit.get("fit"):
        ts = [p["t"] for p in pts]
        tt = [10 ** (math.log10(min(ts)) - 0.15 + i * (math.log10(max(ts)) - math.log10(min(ts)) + 0.3) / 199) for i in range(200)]
        for f in fams:
            band = next(p["band"] for p in pts if p["fam"] == f)
            yy = None
            if y == "flux_density" and fit.get("_model"):
                import numpy as np
                yy = list(np.asarray(fit["_model"](np.array(tt), np.full(len(tt), nu_of[f]))) * k.get(f, 1.0))
            elif y == "magnitude" and fit.get("_predict"):
                b0 = band.replace(" (Vega)", "")
                afterglow = "best_fit" in fit["fit"]
                # An afterglow model needs the band's frequency (SVOM VT_R has none); a decay fit needs the band fitted.
                usable = band_frequency(b0) is not None if afterglow else b0 in fit["fit"].get("bands", [])
                if usable:
                    try:
                        yy = [fit["_predict"](b0, t) for t in tt]
                    except Exception:  # noqa: BLE001 - one band's curve must not stop the figure
                        yy = None
            if yy is None:
                continue
            fig.add_trace(go.Scatter(x=[t / DAY for t in tt], y=yy, mode="lines", name=f"{flabel[f]} model", legendgroup=f,
                                     line=dict(color=colour[f], width=1.5), hoverinfo="skip"))
            meta.append({"fam": f, "src": None, "own": None, "model": True})

    ylab = "Flux density (mJy)" if y == "flux_density" else "Magnitude"
    if "extinction" in (getattr(table, "meta", {}) or {}):
        ylab += ", Galactic extinction corrected"
    fig.update_layout(template="simple_white", title=title, height=620, hovermode="closest",
                      legend=dict(groupclick="toggleitem", font=dict(size=11)), margin=dict(l=70, r=20, t=50 if title else 20, b=60),
                      xaxis=dict(type="log", title="Time since T0 (days)", ticks="inside", mirror=True, showline=True),
                      yaxis=dict(type="log" if y == "flux_density" else "linear", title=ylab, ticks="inside", mirror=True, showline=True,
                                 autorange="reversed" if y == "magnitude" else True))

    # Checkbox panel: a trace shows when its filter AND its source (or "this work") are on; models follow the filter.
    def boxes(kind, items, label):
        cells = "".join(f'<label><input type="checkbox" data-{kind}="{html.escape(i)}" checked> {html.escape(label(i))}</label>' for i in items)
        return f'<div class="grp"><b>{"Filters" if kind == "fam" else "Sources"}</b> <a href="#" data-all="{kind}">all</a> · <a href="#" data-none="{kind}">none</a><div class="items">{cells}</div></div>'
    panel = boxes("fam", fams, lambda f: flabel[f]) + boxes("src", srcs, lambda s: s)
    if mixed:
        panel += '<div class="grp"><b>Data</b><div class="items"><label><input type="checkbox" data-own="1" checked> this work</label><label><input type="checkbox" data-own="0" checked> literature</label></div></div>'
    caption = ""
    try:
        from .plot import draft_caption
        caption = draft_caption(table, fit, y)
    except Exception:  # noqa: BLE001 - the caption is a convenience
        pass
    sel = (getattr(table, "meta", {}) or {}).get("selection")
    note = f"Selection: {json.dumps(sel)}" if sel else ""
    plot_div = fig.to_html(full_html=False, include_plotlyjs=True, div_id="lc", config={"displaylogo": False, "toImageButtonOptions": {"format": "svg"}})
    from . import __version__
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="generator" content="starithm-toolkit {__version__} (doi:10.5281/zenodo.25035040)">
<title>{html.escape(title or "Light curve")}</title>
<style>body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;margin:16px;color:#111;background:#fff}}
.panel{{display:flex;flex-wrap:wrap;gap:16px;margin:8px 0 4px}} .grp{{border:1px solid #ddd;border-radius:6px;padding:6px 10px;max-width:100%}}
.grp b{{font-size:13px}} .grp a{{font-size:12px;color:#0072B2}} .items{{display:flex;flex-wrap:wrap;gap:4px 14px;margin-top:4px;font-size:13px}}
.cap{{font-size:12px;color:#444;max-width:110ch;margin-top:6px}}</style></head><body>
<div class="panel">{panel}</div>{plot_div}
<p class="cap">{html.escape(caption)}{(" " + html.escape(note)) if note else ""} Click a legend entry to hide one series; double-click to show only it.</p>
<script>
const META = {json.dumps(meta)};
function apply() {{
  const on = (k, v) => {{ const el = document.querySelector('input[data-' + k + '="' + CSS.escape(String(v)) + '"]'); return !el || el.checked; }};
  const vis = META.map(m => m.model ? on('fam', m.fam) : (on('fam', m.fam) && on('src', m.src) && on('own', m.own ? 1 : 0)));
  Plotly.restyle('lc', {{visible: vis.map(v => v ? true : false)}});
}}
document.querySelectorAll('.panel input').forEach(el => el.addEventListener('change', apply));
document.querySelectorAll('.panel a').forEach(a => a.addEventListener('click', e => {{
  e.preventDefault(); const k = a.dataset.all || a.dataset.none;
  document.querySelectorAll('input[data-' + k + ']').forEach(el => el.checked = !!a.dataset.all); apply(); }}));
</script></body></html>"""
    from pathlib import Path
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(page, encoding="utf-8")
    return str(p)
