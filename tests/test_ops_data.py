import sqlite3
from app import dialect

import pytest

from app.db import connect
from app.services import ops
from app.services.establishments import create_establishment
from app.services.integrity import check_invariants
from app.services.ops import OpsError

GOOD = dict(period="2026-03", production_t=800, operating_hours=600, electricity_kwh=400000, renewable_share=0.2,
            fuel_gj=12000, raw_material_t=1200, waste_t=40, avg_temp_c=31, planned_production_t=820, maintenance_flag="0")
PROFILE = dict(capacity_t=1000, commissioned_year=2012, automation_level=0.4, mgmt_score=0.6, fuel_type="coal", grid_factor=0.8)


@pytest.fixture
def conn(db_path):
    c = connect(db_path)
    yield c
    c.close()


@pytest.fixture
def plant_est(conn):
    est = create_establishment(conn, "Ops Test Steel", "Steel", "Udupi", 5_000_000, 2022)
    ops.save_profile(conn, est, PROFILE)
    conn.commit()
    return est


# ------------------------------------------------------------------ establishment service (refactor safety)
def test_create_establishment_makes_every_row_a_new_establishment_needs(conn):
    est = create_establishment(conn, "Acme Cement", "Cement", "Pune", 7000, 2023)
    conn.commit()
    assert tuple(conn.execute("SELECT baseline_emission_kg, baseline_year FROM Baseline_Emission WHERE est_id=?", (est,)).fetchone()) == (7000, 2023)
    assert tuple(conn.execute("SELECT credit, status FROM Carbon_Credit WHERE est_id=?", (est,)).fetchone()) == (0, "Neutral")
    assert tuple(conn.execute("SELECT available_credit, reserved_credit, generated_credit FROM Credit_Wallet WHERE est_id=?", (est,)).fetchone()) == (0, 0, 0)
    assert check_invariants(conn) == []


# ------------------------------------------------------------------ schema constraints are the last line of defence
@pytest.mark.parametrize("override", [
    dict(period="2026-13"), dict(period="2026-00"), dict(period="26-03"), dict(period="March"),
    dict(production_t=-1), dict(operating_hours=745), dict(electricity_kwh=-5), dict(renewable_share=1.01),
    dict(renewable_share=-0.1), dict(fuel_gj=-1), dict(maintenance_flag=2), dict(avg_temp_c=99)])
def test_database_rejects_impossible_rows_even_if_the_service_is_bypassed(conn, plant_est, override):
    row = {**dict(production_t=1, operating_hours=1, electricity_kwh=1, renewable_share=0, fuel_gj=1, maintenance_flag=0, period="2026-01"), **override}
    with pytest.raises(dialect.IntegrityError):
        conn.execute("INSERT INTO Ops_Period (est_id, period, production_t, operating_hours, electricity_kwh, renewable_share, fuel_gj, maintenance_flag, avg_temp_c) "
                     "VALUES (?,?,?,?,?,?,?,?,?)",
                     (plant_est, row["period"], row["production_t"], row["operating_hours"], row["electricity_kwh"], row["renewable_share"],
                      row["fuel_gj"], row["maintenance_flag"], row.get("avg_temp_c")))


def test_profile_constraints(conn):
    est = create_establishment(conn, "X", "Steel", "Y")
    for bad in (dict(capacity_t=0), dict(fuel_type="uranium"), dict(mgmt_score=2), dict(commissioned_year=1800)):
        cols = {"est_id": est, "capacity_t": 1, "commissioned_year": 2000, "fuel_type": "coal", "mgmt_score": 0.5, **bad}
        with pytest.raises(dialect.IntegrityError):
            conn.execute("INSERT INTO Plant_Profile (est_id, capacity_t, commissioned_year, fuel_type, mgmt_score) VALUES (?,?,?,?,?)",
                         (cols["est_id"], cols["capacity_t"], cols["commissioned_year"], cols["fuel_type"], cols["mgmt_score"]))
        conn.rollback()                                    # PostgreSQL aborts the transaction after an error


def test_one_row_per_establishment_and_month(conn, plant_est):
    ops.save_period(conn, plant_est, GOOD)
    with pytest.raises(OpsError, match="already recorded"):
        ops.save_period(conn, plant_est, GOOD)


# ------------------------------------------------------------------ service validation
def test_good_row_round_trips(conn, plant_est):
    ops.save_period(conn, plant_est, GOOD)
    conn.commit()
    r = conn.execute("SELECT * FROM Ops_Period WHERE est_id=?", (plant_est,)).fetchone()
    assert (r["production_t"], r["renewable_share"], r["avg_temp_c"], r["maintenance_flag"]) == (800, 0.2, 31, 0)


def test_optional_fields_default_sensibly(conn, plant_est):
    ops.save_period(conn, plant_est, dict(period="2026-04", production_t=1, operating_hours=1, electricity_kwh=1, fuel_gj=1))
    r = conn.execute("SELECT * FROM Ops_Period WHERE period='2026-04'").fetchone()
    assert (r["renewable_share"], r["raw_material_t"], r["waste_t"], r["avg_temp_c"], r["maintenance_flag"]) == (0, 0, 0, None, 0)


@pytest.mark.parametrize("override,message", [
    (dict(period="2026-13"), "period"), (dict(period=""), "period"), (dict(production_t="abc"), "production_t must be a number"),
    (dict(production_t=-3), "at least"), (dict(production_t="nan"), "production_t"), (dict(production_t="inf"), "production_t"),
    (dict(operating_hours=800), "between"), (dict(renewable_share=1.5), "between"), (dict(electricity_kwh=None), "required"),
    (dict(fuel_gj=""), "required")])
def test_service_gives_actionable_validation_messages(conn, plant_est, override, message):
    with pytest.raises(OpsError, match=message):
        ops.save_period(conn, plant_est, {**GOOD, **override})
    assert conn.execute("SELECT COUNT(*) FROM Ops_Period").fetchone()[0] == 0


def test_profile_upsert_replaces(conn, plant_est):
    ops.save_profile(conn, plant_est, {**PROFILE, "capacity_t": 1500, "fuel_type": "biomass"})
    conn.commit()
    p = ops.get_profile(conn, plant_est)
    assert (p["capacity_t"], p["fuel_type"], p["est_type"]) == (1500, "biomass", "Steel")
    assert conn.execute("SELECT COUNT(*) FROM Plant_Profile WHERE est_id=?", (plant_est,)).fetchone()[0] == 1


def test_profile_validation(conn, plant_est):
    for bad in (dict(fuel_type="uranium"), dict(capacity_t=0), dict(commissioned_year=1500), dict(mgmt_score=3)):
        with pytest.raises(OpsError):
            ops.save_profile(conn, plant_est, {**PROFILE, **bad})


# ------------------------------------------------------------------ bridge to the accounting engine
def test_plant_ages_with_time():
    assert ops.age_at(2012, "2026-01") == pytest.approx(14.0) and ops.age_at(2012, "2026-07") == pytest.approx(14.5)
    assert ops.age_at(2030, "2026-01") == 0.0                                   # never negative


def test_periods_with_emissions_uses_the_engine_and_the_profile(conn, plant_est):
    from app.twin.accounting import Activity, Plant, emissions
    ops.save_period(conn, plant_est, GOOD)
    conn.commit()
    row = ops.periods_with_emissions(conn, plant_est)[0]
    expected = emissions(Activity(800, 400000, 0.2, 12000, 1200, 40),
                         Plant(sector="steel", fuel_type="coal", grid_factor=0.8, capacity_t=1000, age_years=14.2, mgmt_score=0.6, automation=0.4)).as_dict()
    assert row["emissions"] == pytest.approx(expected)
    assert row["utilization"] == pytest.approx(0.8)
    assert row["emissions"]["fuel_kg"] == pytest.approx(12000 * 94.6)


def test_no_profile_means_no_emissions_not_a_guess(conn):
    est = create_establishment(conn, "Bare", "Steel", "Y")
    ops.save_period(conn, est, GOOD)
    assert ops.periods_with_emissions(conn, est) == []


def test_unknown_sector_falls_back_to_generic(conn):
    est = create_establishment(conn, "Chips", "Electronics", "Y")
    ops.save_profile(conn, est, PROFILE)
    ops.save_period(conn, est, GOOD)
    assert ops.periods_with_emissions(conn, est)[0]["emissions"]["process_kg"] == pytest.approx(800 * 100)    # generic process rate


def test_company_registration_still_works_after_the_refactor(app, make_user):
    from tests.conftest import login
    make_user("startup")
    c = app.test_client(); login(c, "startup")
    r = c.post("/add_establishment", data={"entity_name": "Refactored Co", "entity_type": "Steel", "location": "Udupi"})
    assert r.status_code == 302
