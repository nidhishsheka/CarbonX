import json
import os
import re
import sys

import pytest

from app import create_app
from app.db import connect
from app.services import ops
from app.services.calculator import CalcError, calculate
from app.services.establishments import create_establishment
from app.twin.accounting import Activity, Drivers, Effects, Plant, emissions, expected_emissions
from tests.conftest import login

PROFILE = dict(capacity_t=1000, commissioned_year=2012, automation_level=0.4, mgmt_score=0.6, fuel_type="coal", grid_factor=0.8)
PERIOD = dict(period="2026-03", production_t=800, operating_hours=600, electricity_kwh=400000, renewable_share=0.2, fuel_gj=12000,
              raw_material_t=1200, waste_t=40, avg_temp_c=31)
ACTIVITY = dict(mode="activity", sector="steel", fuel_type="coal", grid_factor=0.8, production_t=1000, electricity_kwh=450000,
                renewable_share=0.25, fuel_gj=16000, raw_material_t=1600, waste_t=50)
DRIVERS = dict(mode="drivers", sector="steel", fuel_type="coal", grid_factor=0.8, capacity_t=1000, age_years=0, mgmt_score=1.0,
               automation=0.0, production_t=1000, operating_hours=720, temp_c=20)


# ------------------------------------------------------------------ calculator service
def test_activity_mode_reproduces_the_hand_computed_breakdown():
    r = calculate(ACTIVITY)
    e = r["emissions"]
    assert e["electricity_kg"] == pytest.approx(270_000) and e["fuel_kg"] == pytest.approx(1_513_600)
    assert e["regulated"] == pytest.approx(2_083_600) and e["total"] == pytest.approx(2_298_100)
    assert sum(r["shares"].values()) == pytest.approx(1.0)
    assert r["regulated_per_tonne_kg"] == pytest.approx(2083.6)
    json.dumps(r)


def test_drivers_mode_is_the_forward_model():
    r = calculate(DRIVERS)
    plant = Plant(sector="steel", fuel_type="coal", grid_factor=0.8, capacity_t=1000, age_years=0, mgmt_score=1.0, automation=0.0)
    expected = expected_emissions(Drivers(1000, 720, 20), plant).as_dict()
    assert r["emissions"] == pytest.approx(expected)
    assert r["activity"]["electricity_kwh"] == pytest.approx(396_000 + 11_250)
    assert "baseline" not in r and "reduction_kg" not in r                     # no levers -> no scenario block


def test_scenario_levers_report_the_saving_against_business_as_usual():
    fx = dict(renewable_share=0.4, eff_elec=0.1, eff_fuel=0.05, process_opt=0.2)
    r = calculate({**DRIVERS, "effects": fx})
    base = calculate(DRIVERS)["emissions"]["total"]
    assert r["baseline"]["total"] == pytest.approx(base)
    assert r["reduction_kg"] == pytest.approx(base - r["emissions"]["total"]) and r["reduction_kg"] > 0
    assert r["reduction_pct"] == pytest.approx(r["reduction_kg"] / base)
    each = {k: calculate({**DRIVERS, "effects": {k: v}})["reduction_kg"] for k, v in fx.items()}
    assert all(x > 0 for x in each.values())
    # renewable share and electricity efficiency act on the SAME electricity, so together they save less than the sum
    assert max(each.values()) < r["reduction_kg"] < sum(each.values()) - 1.0
    # the exact arithmetic, source by source
    b, s_ = r["baseline"], r["emissions"]
    assert s_["electricity_kg"] == pytest.approx(b["electricity_kg"] * (1 - 0.1) * (1 - 0.4))       # efficiency first, then the renewable share
    assert s_["fuel_kg"] == pytest.approx(b["fuel_kg"] * 0.95)
    assert s_["process_kg"] == pytest.approx(b["process_kg"] * 0.8)
    assert (s_["material_kg"], s_["waste_kg"]) == (b["material_kg"], b["waste_kg"])


@pytest.mark.parametrize("payload,message", [
    ({}, "mode must be"), ({**ACTIVITY, "mode": "magic"}, "mode must be"),
    ({**ACTIVITY, "sector": "pottery"}, "sector must be one of"), ({**ACTIVITY, "fuel_type": "uranium"}, "fuel_type"),
    ({k: v for k, v in ACTIVITY.items() if k != "electricity_kwh"}, "electricity_kwh is required"),
    ({**ACTIVITY, "electricity_kwh": "abc"}, "electricity_kwh must be a number"), ({**ACTIVITY, "electricity_kwh": -5}, "electricity_kwh"),
    ({**ACTIVITY, "renewable_share": 1.4}, "renewable_share"), ({**ACTIVITY, "fuel_gj": float("nan")}, "fuel_gj"),
    ({**DRIVERS, "operating_hours": 900}, "operating_hours"), ({**DRIVERS, "effects": {"eff_elec": 0.99}}, "eff_elec"),
    ({**DRIVERS, "effects": "lots"}, "effects must be an object"), ({**DRIVERS, "capacity_t": 0}, "capacity_t"),
    ({k: v for k, v in DRIVERS.items() if k != "production_t"}, "production_t is required")])
def test_calculator_rejects_bad_input_with_a_clear_message(payload, message):
    with pytest.raises(CalcError, match=message):
        calculate(payload)


def test_zero_production_has_no_intensity_not_a_division_error():
    r = calculate({**ACTIVITY, "production_t": 0, "raw_material_t": 0, "waste_t": 0})
    assert r["regulated_per_tonne_kg"] is None


# ------------------------------------------------------------------ API
@pytest.fixture
def admin(app):
    c = app.test_client()
    assert login(c, "admin", "admin-pass-123").status_code == 302
    return c


@pytest.fixture
def owner(app, db_path, make_user):
    conn = connect(db_path)
    est = create_establishment(conn, "Owner Steel", "Steel", "Udupi", 5_000_000, 2022)
    other = create_establishment(conn, "Other Steel", "Steel", "Pune", 5_000_000, 2022)
    ops.save_profile(conn, other, PROFILE)
    ops.save_period(conn, other, PERIOD)
    conn.commit(); conn.close()
    make_user("owner", est_id=est)
    c = app.test_client()
    login(c, "owner")
    return c, est, other


def post(client, url, body):
    return client.post(url, data=json.dumps(body), content_type="application/json")


def test_calculate_endpoint_requires_login_and_validates_the_body(app, admin):
    assert post(app.test_client(), "/api/v1/calculate-emission", ACTIVITY).status_code == 401
    assert admin.post("/api/v1/calculate-emission", data="not json", content_type="application/json").status_code == 400
    assert post(admin, "/api/v1/calculate-emission", [1, 2]).status_code == 400
    bad = post(admin, "/api/v1/calculate-emission", {**ACTIVITY, "renewable_share": 3})
    assert bad.status_code == 400 and "renewable_share" in bad.get_json()["error"]
    ok = post(admin, "/api/v1/calculate-emission", ACTIVITY)
    assert ok.status_code == 200 and ok.get_json()["emissions"]["total"] == pytest.approx(2_298_100)


def test_calculate_endpoint_enforces_csrf_when_enabled(db_path, make_user):
    app = create_app({"DATABASE": db_path, "TESTING": True, "CSRF_ENABLED": True})
    make_user("alice")
    c = app.test_client()
    tok = lambda html: re.search(r'(?:name="csrf_token" value|name="csrf-token" content)="([^"]+)"', html).group(1)
    c.post("/login", data={"username": "alice", "password": "password123", "csrf_token": tok(c.get("/login").get_data(as_text=True))})
    token = tok(c.get("/calculator").get_data(as_text=True))                    # the meta tag the page's JavaScript reads
    assert post(c, "/api/v1/calculate-emission", ACTIVITY).status_code == 400    # no header -> rejected
    r = c.post("/api/v1/calculate-emission", data=json.dumps(ACTIVITY), content_type="application/json", headers={"X-CSRF-Token": token})
    assert r.status_code == 200


def test_operations_api_scoping(owner, admin):
    c, est, other = owner
    assert c.get("/api/v1/operations").status_code == 200                       # a company defaults to its own establishment
    assert c.get(f"/api/v1/operations?est_id={est}").status_code == 200
    r = c.get(f"/api/v1/operations?est_id={other}")
    assert r.status_code == 403 and "own establishment" in r.get_json()["error"]
    assert post(c, f"/api/v1/operations?est_id={other}", PERIOD).status_code == 403
    assert post(c, "/api/v1/plant-profile", {**PROFILE, "est_id": other}).status_code == 403
    assert admin.get("/api/v1/operations").status_code == 400                   # an admin must say which one
    got = admin.get(f"/api/v1/operations?est_id={other}").get_json()
    assert got["profile"]["fuel_type"] == "coal" and len(got["periods"]) == 1


def test_unlinked_company_cannot_use_the_operations_api(app, make_user):
    make_user("loner")
    c = app.test_client(); login(c, "loner")
    assert c.get("/api/v1/operations").status_code == 403


def test_profile_then_period_flow_returns_computed_emissions(owner):
    c, est, _ = owner
    assert post(c, "/api/v1/operations", PERIOD).status_code == 409             # no profile yet
    p = post(c, "/api/v1/plant-profile", PROFILE)
    assert p.status_code == 201 and p.get_json()["fuel_type"] == "coal"
    r = post(c, "/api/v1/operations", PERIOD)
    assert r.status_code == 201
    row = r.get_json()
    expected = emissions(Activity(800, 400000, 0.2, 12000, 1200, 40),
                         Plant(sector="steel", fuel_type="coal", grid_factor=0.8, capacity_t=1000, age_years=14.2, mgmt_score=0.6, automation=0.4))
    assert row["emissions"]["total"] == pytest.approx(expected.total) and row["utilization"] == pytest.approx(0.8)
    dup = post(c, "/api/v1/operations", PERIOD)
    assert dup.status_code == 400 and "already recorded" in dup.get_json()["error"]
    bad = post(c, "/api/v1/operations", {**PERIOD, "period": "2026-04", "production_t": -1})
    assert bad.status_code == 400
    assert len(c.get("/api/v1/operations").get_json()["periods"]) == 1


# ------------------------------------------------------------------ pages
def test_pages_require_login(app):
    c = app.test_client()
    assert c.get("/calculator").status_code == 302 and c.get("/operations").status_code == 302


def test_calculator_page_renders_both_modes_and_the_csrf_meta_tag(admin):
    html = admin.get("/calculator").get_data(as_text=True)
    assert "From activity data" in html and "From operating conditions" in html and 'name="csrf-token"' in html
    assert "/api/v1/calculate-emission" in html and "Scenario levers" in html


def test_company_walks_through_profile_and_first_month(owner):
    c, est, _ = owner
    page = c.get("/operations").get_data(as_text=True)
    assert "Owner Steel" in page and "Save profile" in page and "Record a month" not in page
    c.post("/operations/profile", data={**PROFILE, "est_id": est})
    page = c.get("/operations").get_data(as_text=True)
    assert "Update profile" in page and "Record a month" in page and "No months recorded yet" in page

    r = c.post("/operations/period", data={**PERIOD, "est_id": est}, follow_redirects=True)
    html = r.get_data(as_text=True)
    assert "2026-03 recorded" in html and "800 t" in html and "opsChart" in html
    dup = c.post("/operations/period", data={**PERIOD, "est_id": est}, follow_redirects=True).get_data(as_text=True)
    assert "already recorded" in dup
    bad = c.post("/operations/period", data={**PERIOD, "period": "2026-13", "est_id": est}, follow_redirects=True).get_data(as_text=True)
    assert "period must look like" in bad


def test_company_cannot_see_or_write_another_establishments_operations(owner):
    c, est, other = owner
    assert c.get(f"/operations?est_id={other}").status_code == 403
    assert c.post("/operations/period", data={**PERIOD, "est_id": other}).status_code == 403
    assert c.post("/operations/profile", data={**PROFILE, "est_id": other}).status_code == 403


def test_period_needs_a_profile_first(owner):
    c, est, _ = owner
    html = c.post("/operations/period", data={**PERIOD, "est_id": est}, follow_redirects=True).get_data(as_text=True)
    assert "Save the plant profile first" in html


def test_admin_can_browse_any_establishment(admin, owner):
    _, _, other = owner
    html = admin.get(f"/operations?est_id={other}").get_data(as_text=True)
    assert "Other Steel" in html and "Owner Steel" in html and "2026-03" in html        # the picker lists both
    assert 'selected' in html


def test_operations_page_on_a_simulated_plant(tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
    import simulate_ops
    path = str(tmp_path / "lab.db")
    summary = simulate_ops.build(path, plants=12, months=36, seed=2, admin_password="a-long-admin-pass")
    app = create_app({"DATABASE": path, "TESTING": True, "CSRF_ENABLED": False})
    c = app.test_client()
    conn = connect(path)
    from app.auth import hash_password
    conn.execute("UPDATE App_User SET password_hash=? WHERE username='admin'", (hash_password("a-long-admin-pass"),)); conn.commit()
    login(c, "admin", "a-long-admin-pass")
    html = c.get(f"/operations?est_id={summary['est_ids'][0]}").get_data(as_text=True)
    assert "Sim Plant 001" in html and html.count("<tr>") >= 36 and "opsChart" in html
    data = c.get(f"/api/v1/operations?est_id={summary['est_ids'][0]}").get_json()
    assert len(data["periods"]) == 36 and all(p["emissions"]["total"] > 0 for p in data["periods"])
