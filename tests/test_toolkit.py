import asyncio
import math
from pathlib import Path

import numpy as np
import pytest

from starithm_toolkit import a_band, band_key, correct, fit_decay, load_photometry, mag_to_mjy, mjy_to_mag, plot_light_curve, vega_to_ab

DAY = 86400.0
TIMES = [600, 1800, 3600, 7200, 14400, 28800, 57600, 86400, 172800, 345600, 604800, 1209600]
NOISE = [0.02, -0.03, 0.01, 0.04, -0.02, 0.0, -0.01, 0.03, -0.04, 0.02, 0.01, -0.02]


def mag(t, a1, m1d, tb=None, a2=None):
    if tb is None:
        return m1d + 2.5 * a1 * math.log10(t / DAY)
    mb = m1d + 2.5 * a1 * math.log10(tb / DAY)
    return m1d + 2.5 * a1 * math.log10(t / DAY) if t < tb else mb + 2.5 * a2 * math.log10(t / tb)


def rows(curve, band="r"):
    return [{"t": t, "band": band, "mag": curve(t) + NOISE[i], "mag_err": 0.05, "system": "AB", "source": f"test {i}"} for i, t in enumerate(TIMES)]


def test_conversions():
    f, _ = mag_to_mjy(0.0)
    assert f == pytest.approx(3631e3)
    m, e = mjy_to_mag(1.0, 0.1)
    assert m == pytest.approx(16.4, abs=0.01)
    assert e == pytest.approx(0.1086, abs=1e-3)
    assert vega_to_ab(10.0, "J") == pytest.approx(10.91)
    assert [band_key(b) for b in ("SDSS r", "ZTF g", "r'", "Rc", "R", "Ks", "VT_R")] == ["r", "g", "r", "R", "R", "Ks", "VT_R"]


def test_extinction_matches_irsa():
    # IRSA's own table at GRB 261007A (E(B-V)_SFD 0.0206): A_r(SDSS) 0.047, A_U 0.085, A_Ks 0.006.
    assert round(a_band("r", 0.0206), 3) == 0.047
    assert round(a_band("U", 0.0206), 3) == 0.085
    assert round(a_band("Ks", 0.0206), 3) == 0.006
    t = correct(load_photometry([{"t": 100, "band": "r", "mag": 20.0}, {"t": 200, "band": "clear", "mag": 19.0}]), 0.0206)
    assert t[0]["mag"] == pytest.approx(20.0 - 0.0471, abs=1e-3)
    assert t.meta["not_corrected"] == ["clear"]


def test_starithm_mcp_rows_keep_their_source():
    values = {"values": [
        {"quantity": "magnitude", "kind": "detection", "value": 15.1, "error": None, "unit": "mag", "band": "clear (roughly R)",
         "time_since_trigger_s": 245.3, "telescope": "KAIT", "instrument": None, "quote": "decayed from 15.1 mag",
         "source": {"circular": "GCN-45825", "url": "https://gcn.nasa.gov/circulars/45825"}},
        {"quantity": "magnitude", "kind": "upper_limit", "value": 21.4, "unit": "mag", "band": "C", "time_since_trigger_s": 840,
         "telescope": "MASTER-OAFA", "source": {"circular": "GCN-45835"}},
        {"quantity": "duration", "kind": "detection", "value": 22.8, "unit": "s"},
    ]}
    t = load_photometry(values)
    assert len(t) == 2
    assert t[0]["source"] == "GCN 45825" and t[0]["quote"] == "decayed from 15.1 mag"
    assert t[1]["limit"] is True


def test_power_law_recovered_with_posteriors():
    t = load_photometry(rows(lambda x: mag(x, 1.2, 20.0)))
    f = fit_decay(t, model="power_law", nsteps=1500)
    a = f["fit"]["alpha"]
    assert a["median"] == pytest.approx(1.2, abs=0.03)
    assert 0 < a["minus"] < 0.05 and 0 < a["plus"] < 0.05
    assert f["fit"]["mag_at_1_day"]["r"] == pytest.approx(20.0, abs=0.05)
    assert f["points_used"][0]["source"] == "test 0"


def test_auto_finds_a_break_and_none_on_a_straight_decay():
    broken = fit_decay(load_photometry(rows(lambda x: mag(x, 0.8, 20.0, 86400, 2.0))), model="auto", nsteps=1500)
    assert broken["fit"]["model"] == "broken power law"
    assert broken["fit"]["alpha_1"]["median"] == pytest.approx(0.8, abs=0.12)
    assert broken["fit"]["alpha_2"]["median"] == pytest.approx(2.0, abs=0.2)
    straight = fit_decay(load_photometry(rows(lambda x: mag(x, 1.0, 19.0))), model="auto", nsteps=1000)
    assert straight["fit"]["model"] == "power law"


def test_limit_conflict_and_too_few_points():
    data = rows(lambda x: mag(x, 1.0, 20.0)) + [{"t": 7200, "band": "r", "mag": 21.5, "limit": True, "source": "lim"}]
    f = fit_decay(load_photometry(data), model="power_law", nsteps=800)
    assert [c["limit"] for c in f["limits_in_conflict"]] == [21.5]
    assert fit_decay(load_photometry(rows(lambda x: 18.0)[:2]))["fit"] is None


def test_plot_writes_a_file(tmp_path: Path):
    t = load_photometry(rows(lambda x: mag(x, 1.2, 20.0)))
    out = plot_light_curve(t, str(tmp_path / "lc.png"), fit=fit_decay(t, model="power_law", nsteps=500))
    assert Path(out).stat().st_size > 5000


def test_mcp_server_lists_its_tools():
    from starithm_toolkit.mcp_server import mcp
    names = sorted(t.name for t in asyncio.run(mcp.list_tools()))
    assert names == ["about", "atlas_forced_photometry", "convert", "correct_extinction", "distance", "find_fits", "fit_afterglow", "fit_decay", "host_offset",
                     "index_fits", "k_correction", "list_workspace", "load_photometry", "plot_light_curve", "plot_sed", "plot_styles", "rest_frame", "review_status", "review_study",
                     "save_table", "xray_to_flux_density", "ztf_photometry"]
