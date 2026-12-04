"""The /causal page, the API, access control, and strict JSON."""
import json

import pytest

import simulate_ops as SO
from app import create_app
from app.auth import create_user
from app.db import connect
from app.services import causal as svc

PW = "x" * 12


@pytest.fixture(scope="module")
def lab_path(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("cweb") / "lab.db")
    SO.build(path, plants=120, months=48, seed=5, force=True, admin_password="admin-pass-123")
    c = connect(path)
    create_user(c, "boss", "password123", role="admin")
    est = c.execute("SELECT est_id FROM Establishment ORDER BY est_id LIMIT 1").fetchone()[0]
    create_user(c, "plantco", "password123", role="company", est_id=est)
    c.commit()
    c.close()
    return path


def client(path, user=None):
    app = create_app({"DATABASE": path, "TESTING": True, "CSRF_ENABLED": False})
    c = app.test_client()
    if user:
        assert c.post("/login", data={"username": user, "password": "password123"}).status_code == 302
    return c


@pytest.fixture(scope="module")
def study(lab_path):
    conn = connect(lab_path)
    try:
        return svc.causal_study(conn, B=30)
    finally:
        conn.close()


def test_study_is_strict_json_and_complete(study):
    json.dumps(study, allow_nan=False)
    assert study["available"] and study["adopters"] > 10 and study["non_adopters"] > 10
    methods = {(e["method"], e["covariates"]) for e in study["estimates"]}
    for m in ("naive", "regression", "imputation", "matching", "ipw", "aipw"):
        assert any(k[0] == m for k in methods)
    assert {"did", "did_adj", "twfe"} <= {e["method"] for e in study["estimates"]}
    for e in study["estimates"]:
        assert e["lo_pct"] <= e["effect_pct"] <= e["hi_pct"] or e["method"] in ("matching", "ipw")     # point near its own interval
        assert e["assumption"]
    assert study["dag"]["hidden_adjustment_sets"] == [] and study["dag"]["adjustment_sets"]
    assert study["dag"]["svg"].startswith("<svg") and "scope2_share" in study["dag"]["mediators"]
    assert study["e_value"]["point"] >= 1.0
    assert study["hte"]["importance"] and abs(sum(study["hte"]["importance"].values()) - 1.0) < 0.05
    assert len(study["balance"]["names"]) == len(study["balance"]["before"]) == len(study["balance"]["after_ipw"])


def test_study_is_cached_and_bootstrap_count_is_clamped(lab_path):
    conn = connect(lab_path)
    try:
        a = svc.causal_study(conn, B=20)
        assert svc.causal_study(conn, B=20) is a
        assert a["bootstrap_draws"] == 20
        assert svc.causal_study(conn, B=1)["bootstrap_draws"] == 20
    finally:
        conn.close()


def test_the_main_estimate_is_a_reduction_and_naive_overstates_it(study):
    d = next(e for e in study["estimates"] if e["method"] == "did")
    n = next(e for e in study["estimates"] if e["method"] == "naive")
    assert -35 < d["effect_pct"] < -8 and n["effect_pct"] < d["effect_pct"]


def test_page_renders_for_admin_with_every_section(lab_path):
    r = client(lab_path, "boss").get("/causal")
    html = r.get_data(as_text=True)
    assert r.status_code == 200
    for s in ("What does the causal story allow", "Estimates, and what each one assumes", "Do the comparison groups look alike",
              "Difference-in-differences", "How wrong could it be", "Who benefits most", "<svg"):
        assert s in html
    assert "NaN" not in html and "undefined" not in html and 'href="/causal"' in html


def test_access_control(lab_path):
    assert client(lab_path).get("/causal").status_code in (302, 401)
    assert client(lab_path, "plantco").get("/causal").status_code == 403
    assert client(lab_path).get("/api/v1/causal").status_code == 401
    assert client(lab_path, "plantco").get("/api/v1/causal").status_code == 403
    assert 'href="/causal"' not in client(lab_path, "plantco").get("/").get_data(as_text=True)


def test_api_returns_the_study_and_validates_boot(lab_path):
    c = client(lab_path, "boss")
    r = c.get("/api/v1/causal?boot=25")
    assert r.status_code == 200 and r.get_json()["bootstrap_draws"] == 25
    json.loads(r.get_data(as_text=True), parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s)))
    for bad in ("abc", "5", "9999", "-3"):
        assert c.get(f"/api/v1/causal?boot={bad}").status_code == 400
        assert c.get(f"/causal?boot={bad}").status_code == 400


def test_page_explains_when_there_is_nothing_to_analyse(tmp_path):
    import seed
    path = str(tmp_path / "bare.db")
    seed.build(path, demo=True, admin_user="admin", admin_password="admin-pass-123")
    c = create_app({"DATABASE": path, "TESTING": True, "CSRF_ENABLED": False}).test_client()
    c.post("/login", data={"username": "admin", "password": "admin-pass-123"})
    r = c.get("/causal")
    assert r.status_code == 200 and "plant-month" in r.get_data(as_text=True)
    assert c.get("/api/v1/causal").get_json()["available"] is False
