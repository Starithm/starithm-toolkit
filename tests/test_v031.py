"""v0.3.1: several sources in one table, this work vs literature, uncertainty bands, residuals, captions."""
import json

import pytest

from starithm_toolkit.photometry import is_own, load_photometry

VALUES = {"values": [{"quantity": "magnitude", "kind": "detection", "value": 18.5 + 0.4 * i, "error": 0.05, "band": "r",
                      "time_since_trigger_s": 3000 * 2 ** i, "unit": "AB mag", "telescope": "VLT",
                      "source": {"circular": f"GCN-4582{i}"}} for i in range(6)]}


def _own_csv(tmp_path):
    f = tmp_path / "mine.csv"
    f.write_text("t,band,mag,mag_err\n5000,r,18.8,0.03\n20000,r,19.7,0.04\n80000,r,20.6,0.05\n")
    return str(f)


def test_sources_combine_and_own_data_is_marked(tmp_path):
    t = load_photometry([{"data": _own_csv(tmp_path), "label": "LT/IO:O", "own": True}, VALUES])
    assert len(t) == 9 and t.meta["own_sources"] == ["LT/IO:O"]
    assert sum(is_own(r, t) for r in t) == 3
    # Without flags: a file is the user's, a Circular is not.
    t2 = load_photometry([_own_csv(tmp_path), VALUES])
    assert {r["source"] for r in t2 if is_own(r, t2)} == {"mine.csv"}
    # A plain list of rows still loads as rows, not as sources.
    assert len(load_photometry([{"t": 100, "band": "r", "mag": 18.0}])) == 1


def test_decay_fit_band_and_magnitude_plot_with_residuals_and_sources(tmp_path):
    from starithm_toolkit.fit import fit_decay
    from starithm_toolkit.plot import draft_caption, plot_light_curve
    t = load_photometry([{"data": _own_csv(tmp_path), "own": True}, VALUES])
    f = fit_decay(t, nsteps=600)
    lo, hi = f["_predict_band"]("r", 10000)
    assert lo < f["_predict"]("r", 10000) < hi
    out = plot_light_curve(t, str(tmp_path / "lc.png"), fit=f, markers="source", residuals=True, style="mnras")
    assert (tmp_path / "lc.png").stat().st_size > 2000
    cap = draft_caption(t, f)
    assert "this work" in cap and "GCN Circulars 45820" in cap and "filled" in cap


afterglowpy = pytest.importorskip("afterglowpy")


def test_afterglow_band_flux_density_plot_with_edge_labels(tmp_path):
    from PIL import Image
    from starithm_toolkit.afterglow import fit_afterglow
    from starithm_toolkit.plot import draft_caption, plot_flux_density
    t = load_photometry([{"data": _own_csv(tmp_path), "own": True}, VALUES])
    f = fit_afterglow(t, 1.0, posterior=True, nsteps=150, starts=2)
    import numpy as np
    lo, hi = f["_band"](np.array([1e4]), np.array([4.8e14]))
    assert lo[0] <= hi[0]
    plot_flux_density(t, str(tmp_path / "fd.png"), fit=f, markers="source", residuals=True, labels="edge", style="mnras")
    w, _ = Image.open(tmp_path / "fd.png").size
    assert abs(w - 244 / 72.27 * 300) <= 1      # the legend below does not change the column width
    assert "16–84 % band" in draft_caption(t, f, "flux_density")


def test_select_rows_by_band_family_source_and_time(tmp_path):
    from starithm_toolkit.photometry import select_rows
    t = load_photometry([{"data": _own_csv(tmp_path), "own": True}, VALUES])
    r_only = select_rows(t, bands=["r"])
    assert len(r_only) == 9                                     # all r: own + Circulars
    no_c = select_rows(t, exclude_sources=["45821", "GCN 45822"])
    assert len(no_c) == 7 and no_c.meta["selection"]["rows_before"] == 9
    late = select_rows(t, t_min_s=20000)
    assert all(r["t"] >= 20000 for r in late)


plotly = pytest.importorskip("plotly")


def test_interactive_html_has_checkboxes_per_filter_source_and_this_work(tmp_path):
    from starithm_toolkit.fit import fit_decay
    from starithm_toolkit.interactive import plot_interactive
    t = load_photometry([{"data": _own_csv(tmp_path), "own": True}, VALUES])
    f = fit_decay(t, nsteps=300)
    out = plot_interactive(t, str(tmp_path / "lc.html"), fit=f, y="magnitude", title="test")
    page = (tmp_path / "lc.html").read_text()
    assert 'data-fam="r"' in page and 'data-src="VLT (GCN 45820)"' in page and 'data-own="1"' in page
    assert "Plotly.restyle" in page and "starithm-toolkit" in page
    assert len(page) > 1_000_000   # Plotly is embedded: works offline
