"""Tests for the 0.2 tools: each checked against a number computed independently of the code under test."""
import math

import numpy as np
import pytest
from astropy.cosmology import Planck18

from starithm_toolkit import distance, host_offset, k_powerlaw, load_photometry, list_workspace, rest_frame, save_table
from starithm_toolkit.convert import band_frequency, sncosmo_band


def test_band_frequency_and_names():
    assert band_frequency("r") == pytest.approx(2.99792458e18 / 6175)
    assert band_frequency("6 GHz") == pytest.approx(6e9)
    assert band_frequency("UVOT w2") == pytest.approx(2.99792458e18 / 1928)
    assert band_frequency("0.3-10 keV") is None
    assert [sncosmo_band(b) for b in ("ZTF r", "r", "B", "J", "sdssi")] == ["ztfr", "sdssr", "bessellb", "2massj", "sdssi"]


def test_distance_matches_astropy_routes():
    d = distance(0.5)
    assert d["distance_modulus"] == pytest.approx(float(Planck18.distmod(0.5).value))
    assert d["kpc_per_arcsec"] == pytest.approx(float(Planck18.kpc_proper_per_arcmin(0.5).value) / 60, rel=1e-6)


def test_rest_frame_power_law():
    assert k_powerlaw(1.0, 1.0) == 0.0
    assert k_powerlaw(1.0, 0.0) == pytest.approx(-2.5 * math.log10(2))
    t = load_photometry([{"t": 86400, "band": "r", "mag": 20.0, "mag_err": 0.05, "system": "AB", "source": "GCN 1"}])
    r = rest_frame(t, z=1.0, beta=0.7)
    row = r[0]
    dm = float(Planck18.distmod(1.0).value)
    assert row["abs_mag"] == pytest.approx(20.0 - dm + 2.5 * 0.3 * math.log10(2))
    assert row["t_rest"] == pytest.approx(43200)
    # L_nu = 4π d_L² F_ν / (1+z), F_ν(20 AB) = 3631 Jy × 10^-8
    dl = Planck18.luminosity_distance(1.0).to("cm").value
    assert row["L_nu_rest"] == pytest.approx(4 * math.pi * dl ** 2 * 3631e-23 * 1e-8 / 2, rel=1e-6)
    assert row["source"] == "GCN 1"


def test_template_k_correction_equals_power_law():
    sncosmo = pytest.importorskip("sncosmo")
    from starithm_toolkit import k_correction_template
    wave = np.linspace(1000, 30000, 600)
    phase = np.linspace(-10, 60, 15)
    beta = 0.6
    flux = np.tile(wave ** (beta - 2), (len(phase), 1))  # f_ν ∝ ν^−β  ⇔  f_λ ∝ λ^(β−2)
    src = sncosmo.TimeSeriesSource(phase, wave, flux, name="powerlaw-test")
    sncosmo.register(sncosmo.Bandpass([5500, 5600, 6800, 6900], [0, 1, 1, 0], name="test-r"), force=True)
    for z in (0.1, 0.5, 1.0):
        k = k_correction_template(src, z, "test-r", phase_days=5)
        assert k["K"] == pytest.approx(k_powerlaw(z, beta), abs=2e-3)


def test_afterglow_fit_recovers_its_own_model():
    pytest.importorskip("afterglowpy")
    from starithm_toolkit.afterglow import fit_afterglow, model_flux_mjy
    truth = {"log10_E0": 52.7, "theta_c": 0.08, "log10_n0": 0.0, "p": 2.4, "log10_eps_e": -1.0, "log10_eps_B": -2.0, "theta_obs": 0.0}
    times = np.geomspace(2e3, 2e6, 10)
    rows = []
    for band in ("r", "J", "6 GHz"):
        f = model_flux_mjy(truth, 1.0, times, band_frequency(band))
        for i, (tt, ff) in enumerate(zip(times, f)):
            if band.endswith("GHz"):
                rows.append({"t": tt, "band": band, "flux": ff, "flux_err": 0.05 * ff, "flux_unit": "mJy", "source": f"radio {i}"})
            else:
                rows.append({"t": tt, "band": band, "mag": 16.4 - 2.5 * math.log10(ff), "mag_err": 0.05, "system": "AB", "source": f"opt {i}"})
    r = fit_afterglow(load_photometry(rows), z=1.0)
    fit = r["fit"]
    assert fit["reduced_chi2"] < 0.5
    assert fit["best_fit"]["p"] == pytest.approx(2.4, abs=0.1)
    assert r["_predict"]("r", 86400) == pytest.approx(16.4 - 2.5 * math.log10(model_flux_mjy(truth, 1.0, [86400], [band_frequency("r")])[0]), abs=0.05)
    assert r["points_used"][0]["source"]
    short = fit_afterglow(load_photometry(rows), z=1.0, posterior=True, nsteps=40, starts=1)
    assert set(short["fit"]["posterior"]) == set(fit["free"])


def test_workspace_save_list_and_load_by_name(tmp_path, monkeypatch):
    monkeypatch.setenv("STARITHM_WORKSPACE", str(tmp_path))
    t = load_photometry([{"t": 3600, "band": "r", "mag": 19.1, "mag_err": 0.1, "system": "AB", "source": "GCN 45825", "quote": "r = 19.1"},
                         {"t": 7200, "band": "r", "mag": 21.0, "limit": True, "system": "AB", "source": "GCN 45826"}])
    p = save_table(t, "GRB test", note="two points")
    assert p.name == "GRB-test.ecsv"
    with pytest.raises(FileExistsError):
        save_table(t, "GRB test")
    listed = list_workspace()["tables"][0]
    assert listed["name"] == "GRB-test" and listed["rows"] == 2 and listed["n_sources"] == 2
    back = load_photometry("GRB-test")
    assert [r["source"] for r in back] == ["GCN 45825", "GCN 45826"]
    assert bool(back[1]["limit"]) and back[0]["t"] == 3600 and back.meta["note"] == "two points"


def test_t0_mjd_fills_times_for_light_curve_bands():
    lc = {"light_curves": [{"source": "ZTF", "bands": [{"band": "r", "points": [[60000.5, 19.0, 0.05]], "limits": [[60001.0, 21.0]]}]}]}
    t = load_photometry(lc, t0_mjd=60000.0)
    assert [round(r["t"]) for r in t] == [43200, 86400]


def _write_fits(path, ra, dec, mjd, flt, wcs=True):
    from astropy.io import fits
    h = fits.Header()
    h["OBJECT"], h["MJD-OBS"], h["FILTER"], h["EXPTIME"], h["TELESCOP"] = "field", mjd, flt, 60.0, "TestScope"
    if wcs:
        h.update({"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": ra, "CRVAL2": dec, "CRPIX1": 50.5, "CRPIX2": 50.5,
                  "CDELT1": -1 / 3600, "CDELT2": 1 / 3600})  # 100 × 100 px at 1"/px
    else:
        h["RA"], h["DEC"] = "10:00:00", "+02:00:00"
    fits.PrimaryHDU(np.zeros((100, 100), dtype=np.float32), header=h).writeto(path)


def test_fits_index_and_find(tmp_path):
    from starithm_toolkit.fits_index import find_fits, index_fits
    d = tmp_path / "frames"; d.mkdir()
    _write_fits(d / "a.fits", 150.0, 2.0, 60000.1, "r")
    _write_fits(d / "b.fits", 151.0, 2.0, 60001.1, "g")
    _write_fits(d / "c.fits", 0, 0, 60002.1, "r", wcs=False)  # pointing RA 10h = 150°, Dec +2°
    (d / "notes.txt").write_text("not fits")
    ip = str(tmp_path / "idx.json")
    r = index_fits(str(d), index_path=ip)
    assert (r["files_found"], r["indexed"]) == (3, 3)
    assert index_fits(str(d), index_path=ip)["unchanged"] == 3
    hits = find_fits(150.0 + 10 / 3600, 2.0, index_path=ip)["matches"]  # 10" east of a's centre: inside a (100"), near c's pointing
    assert [h["path"].split("/")[-1] for h in hits] == ["a.fits", "c.fits"]
    assert hits[0]["contains_position"] is True and hits[1]["position_from"].startswith("RA/DEC")
    assert find_fits(150.0 + 120 / 3600, 2.0, radius_deg=0.01, index_path=ip)["n_matches"] == 0  # outside a; > 0.01° from c
    assert [h["filter"] for h in find_fits(filter="g", index_path=ip)["matches"]] == ["g"]
    assert find_fits(mjd_from=60000.5, mjd_to=60001.5, index_path=ip)["n_matches"] == 1


def test_host_offset_and_chance_coincidence():
    r = host_offset(150.0, 2.0 + 1 / 3600, 150.0, 2.0, pos_err_arcsec=0.1, host_err_arcsec=0.1, z=0.5, r_e_arcsec=0.5, host_mag=22.0)
    assert r["offset_arcsec"] == pytest.approx(1.0, abs=1e-4)
    assert r["position_angle_deg"] == pytest.approx(0.0, abs=0.01)
    assert r["offset_kpc"] == pytest.approx(float(Planck18.kpc_proper_per_arcmin(0.5).value) / 60, rel=1e-3)
    assert r["offset_host_normalised"] == pytest.approx(2.0, abs=1e-3)
    # σ(≤22) = 1/(0.33 ln10) 10^(0.33·(−2) − 2.44) = 1.0454e-3 /arcsec²; r_i = √(1 + 4·0.25) = √2
    assert r["chance_coincidence"]["P_cc"] == pytest.approx(1 - math.exp(-math.pi * 2 * 1.04537e-3), rel=1e-3)
    east = host_offset(150.0 + 1 / 3600, 2.0, 150.0, 2.0)
    assert east["position_angle_deg"] == pytest.approx(90.0, abs=0.01)


def test_tool_errors_reach_the_assistant_with_their_message():
    # The MCP SDK hides any exception but ToolError behind "Error executing tool <name>" (seen in a blind test run).
    import asyncio
    from mcp.server.mcpserver.exceptions import ToolError
    from starithm_toolkit.mcp_server import mcp
    rows = [{"t": 1e3, "band": "r", "mag": 18.0, "mag_err": 0.05, "system": "AB", "source": "x"}]
    with pytest.raises(ToolError, match="give ebv_sfd, or ra_deg and dec_deg"):
        asyncio.run(mcp.call_tool("correct_extinction", {"data": rows}))


def test_plot_into_a_folder_that_does_not_exist_yet(tmp_path):
    from starithm_toolkit import plot_light_curve
    t = load_photometry([{"t": tt, "band": "r", "mag": 18 + i, "mag_err": 0.05, "system": "AB", "source": "x"} for i, tt in enumerate([1e3, 1e4, 1e5])])
    p = tmp_path / "new" / "deeper" / "lc.pdf"
    plot_light_curve(t, str(p))
    assert p.exists() and p.stat().st_size > 1000


def test_common_column_names_and_ignored_columns():
    # A blind run passed t_s / err: both were silently dropped before.
    t = load_photometry([{"t_s": 1332.3, "band": "r", "mag": 17.16, "err": 0.032, "system": "AB", "telescope": "ZTF/P48",
                          "circular": "GCN 45843", "seeing": 1.2}])
    r = t[0]
    assert (r["t"], r["mag_err"], r["source"]) == (1332.3, 0.032, "GCN 45843")
    assert t.meta["ignored_columns"] == ["seeing"]
