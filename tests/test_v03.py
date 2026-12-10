"""v0.3.0: flux densities, X-ray conversion, joint fits, flux-density plots and spectra."""
import math

import numpy as np
import pytest
from astropy.table import Table

from starithm_toolkit.convert import KEV_HZ, band_frequency, xray_band_kev, xray_flux_density
from starithm_toolkit.fluxdensity import bin_log_time, points_mjy, xray_to_flux_density
from starithm_toolkit.photometry import COLUMNS, from_starithm_values, load_photometry

NAN = float("nan")


def _tab(rows):
    full = [{c: r.get(c, NAN if c in ("mag", "mag_err", "flux", "flux_err") else None) for c in COLUMNS} for r in rows]
    for r in full:
        r["limit"] = bool(r["limit"])
    return load_photometry(full)


def test_kev_band_frequency_and_ranges():
    assert band_frequency("5 keV") == pytest.approx(5 * KEV_HZ)
    assert band_frequency("1keV") == pytest.approx(KEV_HZ)
    assert band_frequency("0.3-10 keV") is None  # a range has no single frequency
    assert xray_band_kev("0.3–10 keV") == (0.3, 10.0)


def test_xray_flux_density_matches_the_power_law_integral():
    # Γ = 2 (β = 1): F_E(E0) = F / (E0 ln(E2/E1)); F_ν = F_E · h.
    f = 1e-11
    expect = f / (1.0 * math.log(10 / 0.3)) * 4.135667696e-18 / 1e-26
    assert xray_flux_density(f, 0.3, 10, 2.0, 1.0) == pytest.approx(expect, rel=1e-9)
    # Γ = 1.5 (β = 0.5): ∫E^-0.5 = 2(√E2 − √E1).
    expect = f * 5 ** -0.5 / (2 * (10 ** 0.5 - 0.3 ** 0.5)) * 4.135667696e-18 / 1e-26
    assert xray_flux_density(f, 0.3, 10, 1.5, 5.0) == pytest.approx(expect, rel=1e-9)


def test_table_conversion_keeps_other_rows_and_records_gamma():
    t = _tab([{"t": 1e4, "band": "0.3-10 keV", "flux": 1e-11, "flux_err": 1e-12, "flux_unit": "erg/cm2/s", "source": "XRT"},
              {"t": 1e4, "band": "r", "mag": 18.0, "mag_err": 0.05, "system": "AB", "source": "GCN 1"}])
    c = xray_to_flux_density(t, 2.0, 1.0, "GCN 2")
    assert c[0]["band"] == "1 keV" and c[0]["flux_unit"] == "mJy"
    assert c[0]["flux_err"] == pytest.approx(0.1 * c[0]["flux"])
    assert c[1]["mag"] == 18.0
    assert c.meta["xray_conversion"]["photon_index_from"] == "GCN 2"
    pts, skipped = points_mjy(c)
    assert {p["band"] for p in pts} == {"1 keV", "r"} and not skipped


def test_starithm_rows_use_the_normalised_flux():
    rows = from_starithm_values([{"quantity": "flux", "kind": "detection", "value": 1.63, "error": 0.32,
                                  "unit": "1e-12 erg cm^-2 s^-1", "band": "0.3-10 keV", "time_since_trigger_s": 4e4,
                                  "normalised": {"value": 1.63e-12, "unit": "erg/cm2/s"}, "source": {"circular": "GCN-43671"}}])
    assert rows[0]["flux"] == pytest.approx(1.63e-12) and rows[0]["flux_err"] == pytest.approx(0.32e-12)
    assert rows[0]["flux_unit"] == "erg/cm2/s"


def test_binning_merges_in_log_time():
    pts = [(1000 * 10 ** (i * 0.01), KEV_HZ, 1e-3, 0.05, "1 keV", "XRT") for i in range(30)]  # 0.3 dex
    b = bin_log_time(pts, 0.1)
    assert len(b) == 3
    assert b[0][3] == pytest.approx(0.05 / math.sqrt(10))


afterglowpy = pytest.importorskip("afterglowpy")


def _synthetic(true, z, with_host=0.0):
    from starithm_toolkit.afterglow import host_factor, model_flux_mjy
    rows = []
    rng = np.random.default_rng(3)
    for band, nu in (("r", band_frequency("r")), ("J", band_frequency("J")), ("1 keV", KEV_HZ), ("6 GHz", 6e9)):
        ts = np.logspace(4, 6, 8)
        f = model_flux_mjy(true, z, ts, np.full_like(ts, nu)) * host_factor(np.full_like(ts, nu), z, with_host)
        for tt, ff in zip(ts, f):
            ff *= 10 ** (0.01 * rng.standard_normal())
            if band in ("r", "J"):
                rows.append({"t": tt, "band": band, "mag": 16.4 - 2.5 * math.log10(ff), "mag_err": 0.03, "system": "AB", "source": "sim"})
            else:
                rows.append({"t": tt, "band": band, "flux": ff, "flux_err": 0.05 * ff, "flux_unit": "mJy", "source": "sim"})
    return _tab(rows)


TRUE = {"log10_E0": 53.0, "theta_c": 0.1, "log10_n0": 0.0, "p": 2.3, "log10_eps_e": -1.0, "log10_eps_B": -2.0, "theta_obs": 0.0}


def test_joint_optical_xray_radio_fit_recovers_parameters():
    from starithm_toolkit.afterglow import fit_afterglow
    f = fit_afterglow(_synthetic(TRUE, 1.0), 1.0, fixed={"theta_obs": 0.0, "log10_eps_e": -1.0}, starts=8)
    b = f["fit"]["best_fit"]
    assert abs(b["p"] - 2.3) < 0.05
    assert set(f["fit"]["bands"]) == {"r", "J", "1 keV", "6 GHz"}
    assert abs(b["log10_E0"] - 53.0) < 0.5 and abs(b["log10_eps_B"] + 2.0) < 0.7


def test_host_extinction_is_recovered():
    from starithm_toolkit.afterglow import fit_afterglow
    f = fit_afterglow(_synthetic(TRUE, 1.0, with_host=0.4), 1.0, host_extinction=True, starts=8,
                      fixed={k: v for k, v in TRUE.items() if k not in ("log10_E0", "p")})
    assert abs(f["fit"]["host_A_B"] - 0.4) < 0.1 and abs(f["fit"]["best_fit"]["p"] - 2.3) < 0.05


def test_window_and_binning_are_reported():
    from starithm_toolkit.afterglow import fit_afterglow
    f = fit_afterglow(_synthetic(TRUE, 1.0), 1.0, bin_dex=0.5, bin_min_points=5, t_min_s=2e4, starts=3)
    assert f["fit"]["window_s"] == [2e4, None]
    assert all(t >= 2e4 for t in (p["t_s"] for p in f["points_used"]))
    assert set(f["fit"]["binned"]["bands"]) == {"r", "J", "1 keV", "6 GHz"}
    assert all(v["bins"] < v["points"] for v in f["fit"]["binned"]["bands"].values())


def test_flux_density_plot_and_spectra_write_files(tmp_path):
    from starithm_toolkit.afterglow import fit_afterglow
    from starithm_toolkit.plot import auto_scale, plot_flux_density, plot_sed
    t = _synthetic(TRUE, 1.0)
    f = fit_afterglow(t, 1.0, starts=2)
    a = plot_flux_density(t, str(tmp_path / "new" / "fd.png"), fit=f, title="sim")
    b = plot_sed(t, str(tmp_path / "sed.pdf"), [0.2, 1.0], fit=f)
    assert (tmp_path / "new" / "fd.png").stat().st_size > 1000 and (tmp_path / "sed.pdf").stat().st_size > 1000
    k = auto_scale({"6 GHz": 6e9, "10 GHz": 1e10, "22 GHz": 2.2e10, "97 GHz": 9.7e10, "J": 2.4e14, "z": 3.3e14, "i": 4e14, "1 keV": KEV_HZ})
    assert [k[x] for x in ("6 GHz", "10 GHz", "22 GHz", "97 GHz")] == [2.0, 1.0, 0.5, 0.25]
    assert k["1 keV"] == 1.0 and k["J"] == 2.0 and k["i"] == 0.5


def test_journal_styles_set_size_fonts_and_metadata(tmp_path):
    from PIL import Image
    from starithm_toolkit.plot import plot_light_curve
    from starithm_toolkit.style import resolve
    assert resolve("mnras").width_in == pytest.approx(244 / 72.27)          # mnras.cls column
    assert resolve({"preset": "mnras", "column": "double"}).width_in == pytest.approx(508 / 72.27)
    assert resolve({"preset": "aanda", "width_pt": 255.0}).width_in == pytest.approx(255 / 72.27)
    with pytest.raises(ValueError):
        resolve("science-advances")
    with pytest.raises(ValueError):
        resolve({"preset": "mnras", "colour": "red"})
    t = _tab([{"t": 1e4 * 2 ** i, "band": "r", "mag": 18 + 0.5 * i, "mag_err": 0.05, "system": "AB", "source": "GCN 1"} for i in range(5)])
    png = plot_light_curve(t, str(tmp_path / "a.png"), style="mnras")
    w, h = Image.open(png).size
    assert abs(w - 244 / 72.27 * 300) <= 1                                   # 300 dpi at the column width
    assert "starithm-toolkit" in Image.open(png).info.get("Software", "")    # credit in metadata, not on the figure
    pdf = plot_light_curve(t, str(tmp_path / "a.pdf"), style={"preset": "nature", "column": "double"})
    assert (tmp_path / "a.pdf").read_bytes()[:4] == b"%PDF"
    default = plot_light_curve(t, str(tmp_path / "d.png"))
    assert Image.open(default).size == (960, 660)                           # screen default unchanged


def test_mcp_lists_styles():
    from starithm_toolkit.mcp_server import plot_styles_tool
    s = plot_styles_tool()
    assert {"mnras", "aanda", "aas", "nature", "default"} <= set(s["presets"])
    assert s["presets"]["mnras"]["single"]["width_pt"] == 244.0
