"""Survey photometry (ALeRCE ZTF, ATLAS forced photometry): parsers on saved fixtures, the paced HTTP client and the
ATLAS queue flow with a fake server. No network."""
import json
import math
import os
from pathlib import Path

import pytest

from starithm_toolkit import survey_photometry as sp
from starithm_toolkit.photometry import is_own, load_photometry, to_rows

FIX = Path(__file__).parent / "fixtures"
HALF = 15 / 86400


def test_alerce_lightcurve_parser():
    lc = json.loads((FIX / "alerce_ZTF19aapreis_lightcurve.json").read_text())
    t = sp.parse_alerce_lightcurve(lc, "ZTF19aapreis")
    det = [r for r in t if not r["limit"]]
    lim = [r for r in t if r["limit"]]
    assert len(det) == 54 and len(lim) == 30          # the dubious copy is dropped
    assert t.meta["dropped_dubious"] == 1
    assert {r["band"] for r in det} == {"ZTF g", "ZTF r"}
    first = lc["detections"][0]
    row = next(r for r in det if abs(r["mjd"] - (first["mjd"] + HALF)) < 1e-9)
    assert row["mag"] == pytest.approx(first["magpsf"]) and row["mag_err"] == pytest.approx(first["sigmapsf"])
    assert row["system"] == "AB" and "ALeRCE" in row["source"] and "ZTF19aapreis" in row["source"]
    assert "mid-exposure" in t.meta["time"] and "Förster" in t.meta["credit"]


def test_alerce_forced_parser_limits():
    rows = json.loads((FIX / "alerce_ZTF25abkwytp_forced_photometry.json").read_text())
    t = sp.parse_alerce_forced(rows, "ZTF25abkwytp")
    assert len(t) == len(rows)
    for src, out in zip(rows, t):
        snr = 1.0857 / src["e_mag"]
        if snr >= 3 and src["isdiffpos"] != -1:
            assert not out["limit"] and out["mag"] == pytest.approx(src["mag"])
        else:
            assert out["limit"]
            assert out["mag"] == pytest.approx(src["mag"] - 2.5 * math.log10(3 * src["e_mag"] / 1.0857))
    assert any(r["limit"] for r in t) and any(not r["limit"] for r in t)


def test_atlas_parser_detections_limits_drops():
    t = sp.parse_atlas((FIX / "atlas_forced_sample.txt").read_text(), job="123456")
    assert t.meta["detections"] == 3 and t.meta["upper_limits"] == 2 and t.meta["dropped"] == 2
    rows = to_rows(t)
    d0 = rows[0]
    assert d0["band"] == "ATLAS o" and d0["mjd"] == pytest.approx(59650.234560 + HALF)
    assert d0["mag"] == pytest.approx(23.9 - 2.5 * math.log10(3630))
    assert d0["mag_err"] == pytest.approx(1.0857 * 33 / 3630)
    assert d0["flux"] == 3630 and d0["flux_unit"] == "uJy" and "job 123456" in d0["source"]
    low = next(r for r in rows if r["flux"] == 125)
    assert low["limit"] and low["mag"] == pytest.approx(23.9 - 2.5 * math.log10(3 * 67))
    neg = next(r for r in rows if r["flux"] == -60)
    assert neg["limit"] and neg["mag"] == pytest.approx(23.9 - 2.5 * math.log10(3 * 45))
    t5 = sp.parse_atlas((FIX / "atlas_forced_sample.txt").read_text(), limit_sigma=5)
    assert next(r for r in to_rows(t5) if r["flux"] == 125)["mag"] == pytest.approx(23.9 - 2.5 * math.log10(5 * 67))
    with pytest.raises(ValueError):
        sp.parse_atlas("no header here")


def test_survey_rows_load_as_literature_not_own():
    t = sp.parse_atlas((FIX / "atlas_forced_sample.txt").read_text(), job="1")
    t2 = load_photometry(to_rows(t), t0_mjd=59649.0)
    assert len(t2) == len(t)
    assert all(not is_own(r) for r in t2)
    assert t2[0]["t"] == pytest.approx((59650.234560 + HALF - 59649.0) * 86400)


class FakeOpener:
    """Scripted (status, headers, body) answers; records each request."""
    def __init__(self, answers):
        self.answers = list(answers)
        self.seen = []

    def __call__(self, req, timeout):
        self.seen.append((req.get_method(), req.full_url, dict(req.header_items())))
        return self.answers.pop(0)


def test_http_paces_and_honours_retry_after():
    slept = []
    op = FakeOpener([(429, {"Retry-After": "7"}, b""), (200, {}, b"{}"), (200, {}, b"{}")])
    h = sp.Http(opener=op, sleep=slept.append)
    assert h.request("GET", "https://api.example.org/a")[0] == 200
    assert h.request("GET", "https://api.example.org/b")[0] == 200
    assert 7 in slept                                   # waited as told
    assert any(0 < s <= sp.MIN_GAP_S for s in slept)    # then kept the gap before the next request
    assert all("starithm-toolkit" in hd.get("User-agent", "") for _, _, hd in op.seen)


def test_http_stops_at_403_and_never_retries():
    op = FakeOpener([(403, {}, b"Forbidden")])
    h = sp.Http(opener=op, sleep=lambda s: None)
    with pytest.raises(sp.BlockedHost):
        h.request("GET", "https://blocked.example.org/x")
    with pytest.raises(sp.BlockedHost):
        h.request("GET", "https://blocked.example.org/y")
    assert len(op.seen) == 1


def test_http_stops_at_challenge_page():
    op = FakeOpener([(200, {}, b"<html><title>Just a moment...</title> captcha</html>")])
    h = sp.Http(opener=op, sleep=lambda s: None)
    with pytest.raises(sp.BlockedHost):
        h.request("GET", "https://cf.example.org/")


def test_ztf_photometry_with_fake_alerce():
    lc = (FIX / "alerce_ZTF19aapreis_lightcurve.json").read_bytes()
    op = FakeOpener([(200, {}, lc), (200, {}, b"[]")])
    t = sp.ztf_photometry("ZTF19aapreis", http=sp.Http(opener=op, sleep=lambda s: None))
    assert len(t) == 84 and t.meta["forced_photometry"]["rows"] == 0 and t.meta["requests"] == 2
    assert op.seen[0][1].endswith("/ztf/v1/objects/ZTF19aapreis/lightcurve")
    assert "/v2/lightcurve/forced-photometry/ZTF19aapreis" in op.seen[1][1]
    with pytest.raises(ValueError):
        sp.ztf_photometry("SN 2019dsg", http=sp.Http(opener=FakeOpener([]), sleep=lambda s: None))


def test_atlas_credentials_file(tmp_path):
    p = tmp_path / "credentials.ini"
    with pytest.raises(FileNotFoundError):
        sp.atlas_credentials(p)
    p.write_text("[atlas]\ntoken = abc123\n")
    os.chmod(p, 0o644)
    with pytest.raises(PermissionError):
        sp.atlas_credentials(p)
    os.chmod(p, 0o600)
    assert sp.atlas_credentials(p) == {"token": "abc123"}


def test_atlas_queue_flow_with_fake_server():
    text = (FIX / "atlas_forced_sample.txt").read_bytes()
    task = "https://fallingstar-data.com/forcedphot/queue/987654/"
    op = FakeOpener([
        (201, {}, json.dumps({"url": task}).encode()),                                     # submit
        (200, {}, json.dumps({"finishtimestamp": None}).encode()),                         # still queued
        (200, {}, json.dumps({"finishtimestamp": "2026-12-29T18:00:00Z", "error_msg": None,
                              "result_url": "https://fallingstar-data.com/forcedphot/static/results/job987654.txt"}).encode()),
        (200, {}, text),                                                                   # result file
        (204, {}, b""),                                                                    # delete
    ])
    c = sp.AtlasClient(http=sp.Http(opener=op, sleep=lambda s: None), creds={"token": "secret-token"})
    r = c.fetch(166.73208, 34.27488, 59640.0, 59700.0, poll_every_s=0, max_wait_s=60)
    assert r["status"] == "done" and r["job"] == "987654"
    assert r["table"].meta["detections"] == 3 and r["table"].meta["job"] == "987654"
    methods = [m for m, _, _ in op.seen]
    assert methods == ["POST", "GET", "GET", "GET", "DELETE"]
    assert all(hd.get("Authorization") == "Token secret-token" for _, _, hd in op.seen)
    assert "secret-token" not in json.dumps(to_rows(r["table"])) and "secret-token" not in json.dumps(
        {k: str(v) for k, v in r["table"].meta.items()})


def test_atlas_returns_task_url_when_not_done():
    task = "https://fallingstar-data.com/forcedphot/queue/42/"
    op = FakeOpener([(201, {}, json.dumps({"url": task}).encode()),
                     (200, {}, json.dumps({"finishtimestamp": None}).encode())])
    c = sp.AtlasClient(http=sp.Http(opener=op, sleep=lambda s: None), creds={"token": "t"})
    r = c.fetch(10.0, -20.0, 59000.0, max_wait_s=0, poll_every_s=1)
    assert r == {"status": "queued", "job": "42", "task_url": task, "note": r["note"]}
