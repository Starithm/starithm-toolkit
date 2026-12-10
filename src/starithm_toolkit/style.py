"""Figure styles for journals: size, fonts, ticks and colours, so a toolkit figure drops into a paper as it is.

style= takes a preset name ("mnras", "aanda", "aas", "nature", "default") or a dict of settings, or a preset plus
overrides: {"preset": "mnras", "column": "double", "font_size": 9}. Settings:
    column       "single" (default) or "double": the preset's column or full text width
    width_pt     exact width in TeX points; take it from your paper: \\the\\columnwidth (overrides column)
    width_in / width_mm   the same in inches / mm
    aspect       height / width (default 0.75; 1.0 for a square panel)
    font_family  "serif" (Times-like, the astronomy journals) or "sans-serif" (Nature)
    font_size    in points, at the printed size (default 8; journals ask for 7–9 pt)
    usetex       True to typeset text with LaTeX (needs a LaTeX installation)
    palette      "colorblind" (Okabe & Ito 2008; default for presets) or "tab10"
    dpi          for PNG / raster output (default 300 for presets); PDF stays vector
    ticks        "astro" (inward, on all four sides, with minor ticks; default for presets) or "matplotlib"

Widths: MNRAS from mnras.cls (\\textwidth 508 pt, \\columnsep 20 pt, so a column is 244 pt). A&A, AAS and Nature from
their authors' guidance as noted below; journals change these, so for an exact fit pass your own \\the\\columnwidth.
"""
from __future__ import annotations

from dataclasses import dataclass, field

PT_PER_IN = 72.27  # TeX points
MM_PER_IN = 25.4

PRESETS: dict[str, dict] = {
    "default": {"width_in": 6.4, "aspect": 0.69, "font_family": None, "font_size": 10, "palette": "tab10", "dpi": 150,
                "ticks": "matplotlib", "source": "matplotlib defaults (screen)"},
    "mnras": {"single_pt": 244.0, "double_pt": 508.0, "font_family": "serif", "font_size": 8, "palette": "colorblind",
              "dpi": 300, "ticks": "astro", "source": "mnras.cls: \\textwidth 508pt, \\columnsep 20pt"},
    "aanda": {"single_mm": 88.0, "double_mm": 170.0, "font_family": "serif", "font_size": 8, "palette": "colorblind",
              "dpi": 300, "ticks": "astro", "source": "A&A: 8.8 cm column, 17 cm page (check \\the\\columnwidth)"},
    "aas": {"single_mm": 88.0, "double_mm": 185.0, "font_family": "serif", "font_size": 8, "palette": "colorblind",
            "dpi": 300, "ticks": "astro", "source": "ApJ / AJ printed widths 88 mm and 185 mm (S. Willner, CfA guide; check \\the\\columnwidth)"},
    "nature": {"single_mm": 89.0, "double_mm": 183.0, "font_family": "sans-serif", "font_size": 7, "palette": "colorblind",
               "dpi": 300, "ticks": "astro", "source": "Nature figure guide: 89 mm single, 183 mm double column"},
}

# Okabe & Ito (2008) colour-blind-safe palette; yellow last, it is faint on white.
OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#000000", "#F0E442"]


@dataclass
class Style:
    name: str
    width_in: float
    aspect: float = 0.75
    font_family: str | None = None
    font_size: float = 8
    usetex: bool = False
    palette: str = "colorblind"
    dpi: int = 300
    ticks: str = "astro"
    source: str = ""
    notes: list = field(default_factory=list)

    def figsize(self, aspect: float | None = None) -> tuple[float, float]:
        return (self.width_in, self.width_in * (aspect if aspect is not None else self.aspect))

    def colours(self, n: int) -> list:
        import matplotlib.pyplot as plt
        if self.palette == "colorblind" and n <= len(OKABE_ITO):
            return OKABE_ITO[:n]
        if self.palette == "colorblind":
            self.notes.append(f"{n} bands is more than the 8 colour-blind-safe colours: tab20 used")
        cmap = plt.get_cmap("tab20" if n > 10 else "tab10")
        return [cmap(i % (20 if n > 10 else 10)) for i in range(n)]

    def rc(self) -> dict:
        rc = {"font.size": self.font_size, "axes.labelsize": self.font_size, "axes.titlesize": self.font_size,
              "legend.fontsize": self.font_size - 1, "xtick.labelsize": self.font_size - 1,
              "ytick.labelsize": self.font_size - 1, "savefig.dpi": self.dpi, "pdf.fonttype": 42, "ps.fonttype": 42}
        if self.font_family == "serif":
            rc.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
                       "mathtext.fontset": "stix"})
        elif self.font_family == "sans-serif":
            rc.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
                       "mathtext.fontset": "dejavusans"})
        if self.usetex:
            rc["text.usetex"] = True
        if self.ticks == "astro":
            rc.update({"xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                       "xtick.minor.visible": True, "ytick.minor.visible": True, "xtick.major.size": 4,
                       "ytick.major.size": 4, "xtick.minor.size": 2, "ytick.minor.size": 2, "axes.linewidth": 0.6,
                       "lines.linewidth": 1.0, "lines.markersize": 3.5, "errorbar.capsize": 1.5})
        return rc

    def describe(self) -> dict:
        return {"style": self.name, "width_in": round(self.width_in, 3), "width_mm": round(self.width_in * MM_PER_IN, 1),
                "width_pt": round(self.width_in * PT_PER_IN, 1), "font": f"{self.font_family or 'default'} {self.font_size} pt",
                "dpi": self.dpi, "palette": self.palette, "ticks": self.ticks, "source": self.source,
                **({"notes": self.notes} if self.notes else {})}


def resolve(style=None) -> Style:
    """A Style from None (screen default), a preset name, or a dict ({"preset": ..., overrides...} or settings)."""
    if style is None or style == "":
        style = "default"
    if isinstance(style, str):
        style = {"preset": style}
    if not isinstance(style, dict):
        raise ValueError("style is a preset name (mnras, aanda, aas, nature, default) or a dict of settings")
    name = str(style.get("preset", "custom" if "preset" not in style else style["preset"])).lower()
    if name not in PRESETS and name != "custom":
        raise ValueError(f"unknown style {name!r}: presets are {', '.join(PRESETS)}")
    base = dict(PRESETS.get(name, PRESETS["mnras"] if name == "custom" else {}))
    col = style.get("column", "single")
    if col not in ("single", "double"):
        raise ValueError('column is "single" or "double"')
    if "width_pt" in style:
        w = float(style["width_pt"]) / PT_PER_IN
    elif "width_in" in style:
        w = float(style["width_in"])
    elif "width_mm" in style:
        w = float(style["width_mm"]) / MM_PER_IN
    elif f"{col}_pt" in base:
        w = base[f"{col}_pt"] / PT_PER_IN
    elif f"{col}_mm" in base:
        w = base[f"{col}_mm"] / MM_PER_IN
    else:
        w = base.get("width_in", 6.4)
    unknown = set(style) - {"preset", "column", "width_pt", "width_in", "width_mm", "aspect", "font_family", "font_size",
                            "usetex", "palette", "dpi", "ticks"}
    if unknown:
        raise ValueError(f"unknown style settings: {', '.join(sorted(unknown))}")
    pick = lambda k, d: style.get(k, base.get(k, d))  # noqa: E731
    return Style(name=name if name != "custom" else "custom", width_in=w, aspect=float(pick("aspect", 0.75)),
                 font_family=pick("font_family", None), font_size=float(pick("font_size", 8)), usetex=bool(pick("usetex", False)),
                 palette=pick("palette", "colorblind"), dpi=int(pick("dpi", 300)), ticks=pick("ticks", "astro"),
                 source=base.get("source", "your settings") + (f"; {col} column" if name not in ("default", "custom") else ""))


def list_styles() -> dict:
    out = {}
    for k, v in PRESETS.items():
        s = resolve(k)
        d = {"single": s.describe()}
        if k != "default":
            d["double"] = resolve({"preset": k, "column": "double"}).describe()
        out[k] = d
    return out
