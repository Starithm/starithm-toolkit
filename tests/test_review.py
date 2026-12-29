"""Study review screen: values.json checks, review.json, the local server and its safety, the MCP tools."""
import http.client
import json

import pytest

from starithm_toolkit.review import (ValuesError, load_values, review_status, save_verdict, start_review, stop_all,
                                     validate)
from starithm_toolkit.review.server import ReviewServer

VALUES = {"study": {"title": "Test study"}, "values": [
    {"id": "a", "label": "R limit", "value": 26.2, "unit": "Vega mag", "band": "R", "time": "2.92 d",
     "event": "GRB 211106A", "kind": "upper_limit",
     "source": {"type": "starithm", "circular": "GCN-31070", "quote": "R > 26.2 (Vega)"},
     "used_in": [{"where": "Table 1", "page": 1}, "Section 3"]},
    {"id": "b", "label": "host z", "value": 0.64, "source": {"type": "paper", "arxiv": "arXiv:2309.03000", "quote": "z = 0.64"},
     "used_in": ["Table 1"]},
    {"id": "c", "label": "H0", "value": 67.7, "kind": "assumption", "source": {"type": "model", "name": "Planck18"}},
]}


def _files(tmp_path, values=VALUES):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%fake\n")
    vals = tmp_path / "values.json"
    vals.write_text(json.dumps(values))
    (tmp_path / "secret.txt").write_text("do not serve")
    return pdf, vals


@pytest.fixture
def server(tmp_path):
    pdf, vals = _files(tmp_path)
    srv = ReviewServer(pdf, vals, port=0)
    yield srv, vals
    srv.stop()


def _req(srv, method, path, body=None, headers=None, host=None):
    c = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
    h = {"Host": host or f"127.0.0.1:{srv.port}", **(headers or {})}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        h.setdefault("Content-Type", "application/json")
    c.request(method, path, body=data, headers=h)
    r = c.getresponse()
    raw = r.read()
    c.close()
    return r.status, raw, r.getheader("Content-Type") or ""


# ---- values.json ----
def test_validate_normalises_sources_links_and_used_in():
    out = validate(VALUES)
    a, b, c = out["values"]
    assert a["source"]["circular"] == 31070 and a["links"]["circular_url"] == "https://gcn.nasa.gov/circulars/31070"
    assert b["source"]["arxiv"] == "2309.03000" and b["links"]["arxiv_url"] == "https://arxiv.org/abs/2309.03000"
    assert a["used_in"] == [{"where": "Table 1", "page": 1}, {"where": "Section 3"}]
    assert c["used_in"] == [] and any("used_in" in w for w in out["warnings"])
    assert validate(VALUES["values"])["values"][0]["id"] == "a"  # a bare list is accepted


@pytest.mark.parametrize("bad, msg", [
    ({"value": 1, "source": {"type": "model"}}, "'id' is required"),
    ({"id": "x", "source": {"type": "model"}}, "'value' is required"),
    ({"id": "x", "value": 1}, "'source' is required"),
    ({"id": "x", "value": 1, "source": {"type": "gcn"}}, "source.type must be one of"),
    ({"id": "x", "value": 1, "source": {"type": "starithm", "quote": "q"}}, "needs source.circular"),
    ({"id": "x", "value": 1, "source": {"type": "paper"}}, "needs source.arxiv"),
    ({"id": "x", "value": 1, "source": {"type": "paper", "arxiv": "nope"}}, "not an arXiv id"),
    ({"id": "x", "value": 1, "kind": "limit", "source": {"type": "model"}}, "'kind' must be one of"),
    ({"id": "x", "value": [1], "source": {"type": "model"}}, "must be a number or a string"),
    ({"id": "x", "value": 1, "source": {"type": "model"}, "used_in": [{"where": "T1", "page": 0}]}, "page number"),
])
def test_validate_errors_are_clear(bad, msg):
    with pytest.raises(ValuesError) as e:
        validate({"values": [bad]})
    assert msg in str(e.value)


def test_duplicate_ids_and_bad_json(tmp_path):
    with pytest.raises(ValuesError, match="used twice"):
        validate({"values": [VALUES["values"][2], VALUES["values"][2]]})
    p = tmp_path / "v.json"
    p.write_text("{oops")
    with pytest.raises(ValuesError, match="not valid JSON"):
        load_values(p)


# ---- review.json and review_status ----
def test_save_verdicts_and_status(tmp_path):
    _, vals = _files(tmp_path)
    assert review_status(vals)["summary"] == "0 of 3 checked, 0 wrong, 0 unsure"
    save_verdict(vals, "a", "approved")
    save_verdict(vals, "b", "wrong", correct_value="0.097", note="circular says 0.097")
    save_verdict(vals, "c", "unsure")
    st = review_status(vals)
    assert (st["approved"], st["wrong"], st["unsure"], st["unchecked"], st["done"]) == (1, 1, 1, 0, True)
    flagged = {f["id"]: f for f in st["wrong_or_unsure"]}
    assert flagged["b"]["correct_value"] == "0.097" and flagged["b"]["note"] == "circular says 0.097"
    assert flagged["b"]["source"] == {"type": "paper", "arxiv": "2309.03000"}
    assert json.loads((tmp_path / "review.json").read_text())["verdicts"]["a"]["value_seen"] == 26.2
    # The assistant fixes value a and reruns: the old verdict is stale, the value counts as unchecked.
    doc = json.loads(vals.read_text())
    doc["values"][0]["value"] = 26.7
    vals.write_text(json.dumps(doc))
    st = review_status(vals)
    assert st["stale"][0]["id"] == "a" and st["done"] is False and "1 changed since checked" in st["summary"]
    save_verdict(vals, "c", None)  # cleared
    assert review_status(vals)["unchecked"] == 1
    with pytest.raises(KeyError):
        save_verdict(vals, "nope", "approved")
    with pytest.raises(ValueError):
        save_verdict(vals, "a", "maybe")
    assert not list(tmp_path.glob(".review-*"))  # no temp files left by the atomic writes


# ---- the server ----
def test_server_binds_localhost_only(server):
    srv, _ = server
    assert srv.httpd.server_address[0] == "127.0.0.1" and srv.url.startswith("http://127.0.0.1:")


def test_server_serves_page_pdf_and_values(server):
    srv, _ = server
    s, body, ct = _req(srv, "GET", "/")
    assert s == 200 and b"Study review" in body and ct.startswith("text/html")
    s, body, ct = _req(srv, "GET", "/paper.pdf")
    assert s == 200 and body.startswith(b"%PDF") and ct == "application/pdf"
    s, body, ct = _req(srv, "GET", "/static/vendor/pdfjs/pdf.min.mjs")
    assert s == 200 and ct.startswith("text/javascript")
    s, body, _ = _req(srv, "GET", "/api/values")
    j = json.loads(body)
    assert s == 200 and len(j["values"]) == 3 and j["study"]["title"] == "Test study"


def test_server_saves_verdicts(server):
    srv, vals = server
    s, body, _ = _req(srv, "POST", "/api/verdict", {"id": "b", "verdict": "wrong", "correct_value": "0.097", "note": "n"})
    j = json.loads(body)
    assert s == 200 and j["entry"]["correct_value"] == "0.097" and j["status"]["wrong"] == 1
    s, body, _ = _req(srv, "GET", "/api/review")
    assert json.loads(body)["verdicts"]["b"]["verdict"] == "wrong"
    assert review_status(vals)["wrong_or_unsure"][0]["id"] == "b"
    s, body, _ = _req(srv, "POST", "/api/verdict", {"id": "zzz", "verdict": "approved"})
    assert s == 404
    s, body, _ = _req(srv, "POST", "/api/verdict", {"id": "a", "verdict": "great"})
    assert s == 400


@pytest.mark.parametrize("path", ["/../secret.txt", "/static/../../secret.txt", "/static/%2e%2e/secret.txt",
                                  "/values.json", "/review.json", "/secret.txt", "/static/../server.py",
                                  "//etc/passwd", "/static//etc/passwd", "/paper.pdf/../secret.txt"])
def test_server_refuses_other_files(server, path):
    srv, _ = server
    s, body, _ = _req(srv, "GET", path)
    assert s == 404 and b"do not serve" not in body and b"import" not in body


def test_server_refuses_foreign_host_and_origin(server):
    srv, _ = server
    assert _req(srv, "GET", "/api/values", host="evil.example:80")[0] == 403
    s, _, _ = _req(srv, "POST", "/api/verdict", {"id": "a", "verdict": "approved"},
                   headers={"Origin": "https://evil.example"})
    assert s == 403
    s, _, _ = _req(srv, "POST", "/api/verdict", {"id": "a", "verdict": "approved"}, headers={"Content-Type": "text/plain"})
    assert s == 415


def test_server_reports_broken_values(tmp_path):
    pdf, vals = _files(tmp_path)
    with pytest.raises(ValuesError):
        ReviewServer(pdf, tmp_path / "secret.txt", port=0)
    srv = ReviewServer(pdf, vals, port=0)
    try:
        vals.write_text(json.dumps({"values": [{"id": "x"}]}))
        s, body, _ = _req(srv, "GET", "/api/values")
        assert s == 422 and "'value' is required" in json.loads(body)["errors"][0]
    finally:
        srv.stop()


def test_start_review_reuses_running_server(tmp_path):
    pdf, vals = _files(tmp_path)
    try:
        s1, reused1 = start_review(pdf, vals, open_browser=False)
        s2, reused2 = start_review(str(pdf), str(vals), open_browser=False)
        assert s1 is s2 and not reused1 and reused2
    finally:
        stop_all()


# ---- MCP tools ----
def test_mcp_review_tools(tmp_path):
    from starithm_toolkit import mcp_server
    pdf, vals = _files(tmp_path)
    try:
        out = mcp_server.review_study(str(pdf), str(vals), open_browser=False)
        assert out["url"].startswith("http://127.0.0.1:") and out["values"] == 3 and out["already_reviewed"] == 0
        save_verdict(vals, "c", "unsure", note="which H0?")
        st = mcp_server.review_status(str(vals))
        assert st["unsure"] == 1 and st["wrong_or_unsure"][0]["note"] == "which H0?"
    finally:
        stop_all()
