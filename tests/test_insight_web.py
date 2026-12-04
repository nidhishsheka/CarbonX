"""The Carbon Intelligence page and API: correct answers on a simulated lab with known planted drift, and correct scoping."""
import json
from app import dialect
import re
import sqlite3

import pytest

import simulate_ops as SO
from app import create_app
from app.auth import create_user
from app.db import connect
from app.intelligence import evaluation as EV
from app.services import insight as I
from tests.conftest import login

PW = "x" * 12


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("insight") / "lab.db")
    SO.build(path, plants=40, months=48, seed=12, degraded=6, degradation_range=(0.18, 0.30), admin_password=PW)
    return path


@pytest.fixture(scope="module")
def ids(lab):
    conn = connect(lab)
    drifting = sorted(int(e) for e in EV.degradation_truth(conn).est_id)
    healthy = [r[0] for r in conn.execute("SELECT DISTINCT est_id FROM Ops_Period ORDER BY est_id") if r[0] not in drifting]
    from app.services.establishments import create_establishment
    empty = create_establishment(conn, "Newly Registered Works", "steel", "Udupi")
    conn.commit()
    return {"drifting": drifting, "healthy": healthy, "empty": empty}


@pytest.fixture(scope="module")
def app(lab):
    return create_app({"DATABASE": lab, "TESTING": True, "CSRF_ENABLED": False})


@pytest.fixture(scope="module")
def admin(app):
    c = app.test_client()
    assert login(c, "admin", PW).status_code == 302
    return c


def strict_json(resp):
    def boom(x):
        raise AssertionError(f"non-finite number in JSON: {x}")
    return json.loads(resp.get_data(as_text=True), parse_constant=boom)


def test_a_drifting_plant_is_reported_as_above_expected(admin, ids):
    r = admin.get(f"/api/v1/insight?est_id={ids['drifting'][0]}")
    assert r.status_code == 200
    body = strict_json(r)
    assert body["available"] and body["headline"]["status"] == "above" and body["headline"]["excess_pct"] > 8
    assert "higher than expected" in body["headline"]["text"]


def test_healthy_plants_are_not_accused(admin, ids):
    statuses = [strict_json(admin.get(f"/api/v1/insight?est_id={e}"))["headline"]["status"] for e in ids["healthy"][:8]]
    assert statuses.count("above") == 0


def test_the_change_parts_sum_to_the_difference_and_include_an_unexplained_line(admin, ids):
    body = strict_json(admin.get(f"/api/v1/insight?est_id={ids['drifting'][0]}"))
    ch = body["change"]
    assert ch["sum_kg"] == pytest.approx(ch["delta_kg"], rel=1e-3)
    assert "unexplained" in [p["key"] for p in ch["parts"]]
    assert ch["basis"] in ("same month last year", "previous month", "previous recorded month")


def test_payload_has_every_section_and_is_strict_json(admin, ids):
    body = strict_json(admin.get(f"/api/v1/insight?est_id={ids['healthy'][0]}&target_pct=8"))
    assert {"headline", "series", "change", "importance", "response", "options", "reliability", "caveats"} <= set(body)
    assert len(body["response"]) == 4 and body["options"]["target_pct"] == -8.0
    assert body["reliability"]["label"] in ("High", "Medium", "Low")
    assert all(p["expected_t"] > 0 and p["actual_t"] > 0 for p in body["series"])


def test_page_renders_the_headline_and_all_sections(admin, ids):
    r = admin.get(f"/insight?est_id={ids['drifting'][0]}")
    html = r.get_data(as_text=True)
    assert r.status_code == 200
    for needle in ("higher than expected", "Why did emissions change?", "What drives the benchmark?", "How emissions respond", "What could bring emissions down", "How far to trust this", "Not explained by operating conditions"):
        assert needle in html, needle
    assert "seriesChart" in html and not re.search(r"\bNaN\b|\bInfinity\b", html)              # no NaN leaked into the embedded JSON


def test_an_establishment_without_data_gets_a_clear_message_not_an_error(admin, ids):
    r = admin.get(f"/api/v1/insight?est_id={ids['empty']}")
    assert r.status_code == 200 and strict_json(r)["available"] is False
    assert "No operational data" in strict_json(r)["message"]
    assert "No operational data" in admin.get(f"/insight?est_id={ids['empty']}").get_data(as_text=True)


@pytest.mark.parametrize("qs", ["target_pct=abc", "target_pct=0", "target_pct=95", "compare=weekly"])
def test_bad_options_are_rejected(admin, ids, qs):
    assert admin.get(f"/api/v1/insight?est_id={ids['healthy'][0]}&{qs}").status_code == 400
    assert admin.get(f"/insight?est_id={ids['healthy'][0]}&{qs}").status_code == 400


def test_companies_see_only_their_own_plant(app, lab, ids):
    own, other = ids["healthy"][0], ids["healthy"][1]
    conn = dialect.connect(lab)
    create_user(conn, "owner_x", "password123", role="company", est_id=own)
    conn.commit()
    conn.close()
    c = app.test_client()
    assert login(c, "owner_x").status_code == 302
    assert c.get("/api/v1/insight").status_code == 200
    assert c.get(f"/api/v1/insight?est_id={own}").status_code == 200
    assert c.get(f"/api/v1/insight?est_id={other}").status_code == 403
    assert c.get(f"/insight?est_id={other}").status_code == 403


def test_anonymous_visitors_are_turned_away(app, ids):
    c = app.test_client()
    assert c.get(f"/api/v1/insight?est_id={ids['healthy'][0]}").status_code == 401
    assert c.get("/insight").status_code == 302


def test_new_data_invalidates_the_cached_answer(lab, ids):
    conn = connect(lab)
    est = ids["healthy"][2]
    before = I.plant_insight(conn, est)["headline"]["excess_pct"]
    conn.execute("UPDATE Ops_Period SET electricity_kwh = electricity_kwh * 1.6, fuel_gj = fuel_gj * 1.6 "
                 "WHERE est_id = ? AND period IN (SELECT period FROM Ops_Period WHERE est_id = ? ORDER BY period DESC LIMIT 3)", (est, est))
    conn.commit()
    after = I.plant_insight(conn, est)["headline"]["excess_pct"]
    assert after > before + 20
    conn.close()


def test_no_model_that_judges_a_plant_was_trained_on_that_plant(lab, ids, monkeypatch):
    """The central honesty guarantee, tested structurally: a plant's own drift must never teach its benchmark that drift is normal.
    (The one permitted exception is the global held-out importance fit, which says nothing about any single plant's verdict.)"""
    est = ids["drifting"][1]
    seen = []
    real = I._fit

    def spy(name, df, fast=True):
        seen.append((name, est in set(df.est_id), int(df.t.max())))
        return real(name, df, fast)
    monkeypatch.setattr(I, "_fit", spy)
    I._CACHE.clear()
    conn = connect(lab)
    I.plant_insight(conn, est)
    conn.close()
    contaminated = [s for s in seen if s[1]]
    assert len(seen) >= 3 and len(contaminated) == 1
    assert contaminated[0][2] <= 0.7 * 47 + 1                      # that single exception is the early-months importance fit
