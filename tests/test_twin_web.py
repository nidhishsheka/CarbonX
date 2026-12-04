"""Digital twin page and API: correct answers, validation, scoping, CSRF, strict JSON."""
import json
from app import dialect
import re
import sqlite3

import pytest

import simulate_ops as SO
from app import create_app
from app.auth import create_user
from app.db import connect
from app.optim import catalogue as C
from app.optim import solvers as V
from app.services import twin as T
from app.services.establishments import create_establishment
from tests.conftest import login

PW = "x" * 12


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("twinweb") / "lab.db")
    SO.build(path, plants=30, months=48, seed=12, admin_password=PW)
    return path


@pytest.fixture(scope="module")
def ids(lab):
    conn = connect(lab)
    plants = [r[0] for r in conn.execute("SELECT DISTINCT est_id FROM Ops_Period ORDER BY est_id")]
    empty = create_establishment(conn, "Brand New Works", "steel", "Udupi")
    conn.commit()
    return {"plants": plants, "empty": empty}


@pytest.fixture(scope="module")
def app(lab):
    return create_app({"DATABASE": lab, "TESTING": True, "CSRF_ENABLED": False})


@pytest.fixture(scope="module")
def admin(app):
    c = app.test_client()
    assert login(c, "admin", PW).status_code == 302
    return c


def strict(resp):
    def boom(x):
        raise AssertionError(f"non-finite JSON number {x}")
    return json.loads(resp.get_data(as_text=True), parse_constant=boom)


def post(c, url, body):
    return c.post(url, data=json.dumps(body), content_type="application/json")


# ------------------------------------------------------------------------------------------------------------ page
def test_page_renders_both_tools(admin, ids):
    r = admin.get(f"/twin?est_id={ids['plants'][0]}")
    html = r.get_data(as_text=True)
    assert r.status_code == 200
    for needle in ("Digital Twin", "What if", "What should we buy?", "calibrated to", "Cost assumptions", "Pareto"):
        assert needle in html, needle
    assert not re.search(r"\bNaN\b|\bInfinity\b", html)


def test_page_explains_when_there_is_no_data(admin, ids):
    html = admin.get(f"/twin?est_id={ids['empty']}").get_data(as_text=True)
    assert "Create the plant profile first" in html or "Only 0 recorded" in html or "profile" in html


def test_nav_links_to_the_twin(admin, ids):
    assert 'href="/twin"' in admin.get(f"/twin?est_id={ids['plants'][0]}").get_data(as_text=True)


# ------------------------------------------------------------------------------------------------------- baseline API
def test_baseline_reports_calibration_and_lever_ranges(admin, ids):
    b = strict(admin.get(f"/api/v1/twin/baseline?est_id={ids['plants'][0]}"))
    assert b["available"] and b["quality"]["calibrated"] and b["quality"]["monthly_rms_error_pct"] < 10
    assert b["levers"]["eff_elec"] == {"min": 0.0, "max": 0.5, "unit": "fraction", "label": "Electricity efficiency saving"}
    assert len(b["baseline"]["monthly"]) == 12 and b["recorded_regulated_kg"] > 0


def test_baseline_for_a_plant_without_data_is_a_clear_409(admin, ids):
    r = admin.get(f"/api/v1/twin/baseline?est_id={ids['empty']}")
    assert r.status_code == 409 and strict(r)["available"] is False


# ----------------------------------------------------------------------------------------------------- scenarios API
def test_scenarios_give_the_twins_answers(admin, ids):
    est = ids["plants"][0]
    r = post(admin, f"/api/v1/twin/scenarios?est_id={est}", {"scenarios": [{"label": "none"}, {"label": "full PPA", "renewable_share_set": 1.0}, {"label": "gas", "fuel_type": "natural_gas"}]})
    body = strict(r)
    assert r.status_code == 200
    none, ppa, gas = body["scenarios"]
    assert abs(none["delta_regulated_pct"]) < 1e-9
    assert ppa["totals"]["electricity_kg"] == pytest.approx(0, abs=1e-3) and ppa["delta_regulated_pct"] < 0
    assert gas["totals"]["fuel_kg"] < body["baseline"]["totals"]["fuel_kg"] or body["plant"]["fuel_type"] == "natural_gas"
    assert ppa["projected_actual_regulated_kg"] == pytest.approx(body["recorded_regulated_kg"] * (1 + ppa["delta_regulated_pct"] / 100), rel=1e-3)


@pytest.mark.parametrize("payload,fragment", [
    ({"scenarios": []}, "at least one"), ({}, "scenarios"), ({"scenarios": "x"}, "scenarios"),
    ({"scenarios": [{"renewable_share_set": 1.5}]}, "between"), ({"scenarios": [{"fuel_type": "peat"}]}, "fuel_type"),
    ({"scenarios": [{"bogus": 1}]}, "unknown"), ({"scenarios": [5]}, "object"), ({"scenarios": [{"eff_elec": "lots"}]}, "number"),
    ({"scenarios": [{"label": "x"}] * 9}, "at most"),
])
def test_bad_scenarios_get_a_400_with_the_reason(admin, ids, payload, fragment):
    r = post(admin, f"/api/v1/twin/scenarios?est_id={ids['plants'][0]}", payload)
    assert r.status_code == 400 and fragment in strict(r)["error"]


def test_scenarios_reject_non_json(admin, ids):
    r = admin.post(f"/api/v1/twin/scenarios?est_id={ids['plants'][0]}", data="not json", content_type="text/plain")
    assert r.status_code == 400


def test_scenarios_for_a_plant_without_data_is_409(admin, ids):
    assert post(admin, f"/api/v1/twin/scenarios?est_id={ids['empty']}", {"scenarios": [{}]}).status_code == 409


# ----------------------------------------------------------------------------------------------------- optimize API
def test_optimize_returns_every_method_and_they_are_graded_against_the_exact_answer(admin, ids):
    est = ids["plants"][2]
    r = post(admin, f"/api/v1/optimize?est_id={est}", {"budget_inr": 15e6, "years": 4, "method": "genetic"})
    body = strict(r)
    assert r.status_code == 200
    assert set(body["methods"]) == {"enumerate", "milp", "genetic", "pso"} and body["chosen"]["method"] == "Genetic algorithm"
    best = body["methods"]["enumerate"]["emissions_kg"]
    for m in body["methods"].values():
        assert m["cost_inr"] <= 15e6 + 1 and m["emissions_kg"] >= best - 1e-3 and m["excess_vs_exact_pct"] >= -1e-9
    assert body["methods"]["enumerate"]["excess_vs_exact_pct"] == 0
    assert body["methods"]["milp"]["interaction_gap_kg"] >= -1e-3 and body["lp_bound_additive_saving_kg"] >= body["methods"]["milp"]["additive_saving_kg"] - 1
    assert body["assumptions"]["note"].startswith("Costs are ILLUSTRATIVE")
    assert len(body["roadmap"]["path"]) == 4 and body["roadmap"]["years"] == 4                 # the requested horizon reaches the roadmap


def test_the_api_plan_equals_the_exact_solver_run_directly(admin, lab, ids):
    est = ids["plants"][2]
    body = strict(post(admin, f"/api/v1/optimize?est_id={est}", {"budget_inr": 12e6, "method": "enumerate"}))
    conn = connect(lab)
    ms, k, _ = T.build_twin(conn, est)
    p = C.Problem(ms, k)
    best = V.enumerate_all(p, 12e6)["best"]
    assert body["chosen"]["levels"] == list(best[0]) and body["chosen"]["emissions_kg"] == pytest.approx(best[1], rel=1e-3)


def test_the_roadmap_in_the_response_respects_the_budget(admin, ids):
    body = strict(post(admin, f"/api/v1/optimize?est_id={ids['plants'][2]}", {"budget_inr": 9e6, "years": 5}))
    rm = body["roadmap"]
    assert len(rm["path"]) == 5 and all(y["cash_spent_inr"] <= 9e6 + 1 for y in rm["path"])
    assert all(b["emissions_kg"] <= a["emissions_kg"] + 1 for a, b in zip(rm["path"], rm["path"][1:]))


def test_a_zero_budget_still_answers(admin, ids):
    body = strict(post(admin, f"/api/v1/optimize?est_id={ids['plants'][2]}", {"budget_inr": 0}))
    assert body["chosen"]["cost_inr"] <= 1e-6


def test_cost_multipliers_change_the_answer(admin, ids):
    est = ids["plants"][2]
    cheap = strict(post(admin, f"/api/v1/optimize?est_id={est}", {"budget_inr": 8e6, "cost_multipliers": {"elec_eff": 0.1, "automation": 0.1, "fuel_eff": 0.1}}))
    dear = strict(post(admin, f"/api/v1/optimize?est_id={est}", {"budget_inr": 8e6, "cost_multipliers": {"elec_eff": 10, "automation": 10, "fuel_eff": 10}}))
    assert cheap["chosen"]["saving_pct"] > dear["chosen"]["saving_pct"]


@pytest.mark.parametrize("payload,fragment", [
    ({}, "budget_inr"), ({"budget_inr": -5}, "budget"), ({"budget_inr": "lots"}, "budget"), ({"budget_inr": 1e6, "method": "magic"}, "method"),
    ({"budget_inr": 1e6, "years": 0}, "years"), ({"budget_inr": 1e6, "years": 99}, "years"), ({"budget_inr": 1e6, "years": 2.5}, "years"),
    ({"budget_inr": 1e6, "cost_multipliers": {"nonsense": 2}}, "unknown intervention"), ({"budget_inr": 1e6, "cost_multipliers": {"elec_eff": 100}}, "between"),
    ({"budget_inr": 1e6, "cost_multipliers": [1]}, "object"), ({"budget_inr": 1e6, "seed": -1}, "seed"), ({"budget_inr": 1e6, "seed": True}, "seed"),
])
def test_bad_optimisation_requests_are_rejected(admin, ids, payload, fragment):
    r = post(admin, f"/api/v1/optimize?est_id={ids['plants'][0]}", payload)
    assert r.status_code == 400 and fragment in strict(r)["error"]


def test_optimize_is_409_without_data_and_rejects_non_objects(admin, ids):
    assert post(admin, f"/api/v1/optimize?est_id={ids['empty']}", {"budget_inr": 1e6}).status_code == 409
    assert admin.post(f"/api/v1/optimize?est_id={ids['plants'][0]}", data="[1]", content_type="application/json").status_code == 400


# -------------------------------------------------------------------------------------------- scoping, anonymity, CSRF
def test_companies_only_reach_their_own_plant(app, lab, ids):
    own, other = ids["plants"][0], ids["plants"][1]
    conn = dialect.connect(lab)
    create_user(conn, "twin_owner", "password123", role="company", est_id=own)
    conn.commit()
    conn.close()
    c = app.test_client()
    assert login(c, "twin_owner").status_code == 302
    assert c.get("/api/v1/twin/baseline").status_code == 200
    assert c.get(f"/api/v1/twin/baseline?est_id={other}").status_code == 403
    assert post(c, f"/api/v1/twin/scenarios?est_id={other}", {"scenarios": [{}]}).status_code == 403
    assert post(c, f"/api/v1/optimize?est_id={other}", {"budget_inr": 1e6}).status_code == 403
    assert post(c, "/api/v1/optimize", {"budget_inr": 1e6}).status_code == 200
    assert c.get(f"/twin?est_id={other}").status_code == 403


def test_anonymous_visitors_are_turned_away(app, ids):
    c = app.test_client()
    est = ids["plants"][0]
    assert c.get(f"/api/v1/twin/baseline?est_id={est}").status_code == 401
    assert post(c, f"/api/v1/twin/scenarios?est_id={est}", {"scenarios": [{}]}).status_code == 401
    assert post(c, f"/api/v1/optimize?est_id={est}", {"budget_inr": 1e6}).status_code == 401
    assert c.get("/twin").status_code == 302


def test_posts_need_the_csrf_header_when_csrf_is_on(lab, ids):
    app = create_app({"DATABASE": lab, "TESTING": True, "CSRF_ENABLED": True})
    c = app.test_client()
    page = c.get("/login").get_data(as_text=True)
    token = re.search(r'name="csrf_token" value="([^"]+)"', page).group(1)
    assert c.post("/login", data={"username": "admin", "password": PW, "csrf_token": token}).status_code == 302
    token = re.search(r'name="csrf-token" content="([^"]+)"', c.get(f"/twin?est_id={ids['plants'][0]}").get_data(as_text=True)).group(1)   # what the page's script reads
    url = f"/api/v1/twin/scenarios?est_id={ids['plants'][0]}"
    assert post(c, url, {"scenarios": [{}]}).status_code == 400                                   # no token
    assert c.post(url, data=json.dumps({"scenarios": [{}]}), content_type="application/json", headers={"X-CSRF-Token": "wrong"}).status_code == 400
    r = c.post(url, data=json.dumps({"scenarios": [{}]}), content_type="application/json", headers={"X-CSRF-Token": token})
    assert r.status_code == 200


def test_excess_over_the_exact_optimum_is_measured_the_right_way_round():
    from app.services.optimize import excess_pct
    assert excess_pct(110.0, 100.0) == pytest.approx(10.0) and excess_pct(100.0, 100.0) == 0.0 and excess_pct(95.0, 100.0) == pytest.approx(-5.0)
