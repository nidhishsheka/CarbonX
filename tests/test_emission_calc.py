"""Emission_Calc: lineage records for both accounting pipelines, drift detection, verification state, reconciliation."""
import pytest

from app import dialect
from app.db import connect, ensure_calc_schema
from app.services import emission_calc as EC
from app.services import ops
from app.services.establishments import create_establishment
from app.twin.accounting import Activity, emissions

GOOD = dict(period="2026-03", production_t=800, operating_hours=600, electricity_kwh=400000, renewable_share=0.2,
            fuel_gj=12000, raw_material_t=1200, waste_t=40, avg_temp_c=31, planned_production_t=820, maintenance_flag="0")
PROFILE = dict(capacity_t=1000, commissioned_year=2012, automation_level=0.4, mgmt_score=0.6, fuel_type="coal", grid_factor=0.8)


@pytest.fixture
def conn(db_path):
    c = connect(db_path)
    yield c
    c.rollback()
    c.close()


@pytest.fixture
def plant(conn):
    est = create_establishment(conn, "Calc Test Steel", "Steel", "Udupi", 5_000_000, 2022)
    ops.save_profile(conn, est, PROFILE)
    conn.commit()
    return est


def one(conn, sql, *a):
    return conn.execute(sql, a).fetchone()[0]


# ------------------------------------------------------------------------------------------------ legacy side
def test_every_seeded_legacy_emission_has_a_record_and_the_totals_agree(conn):
    n = one(conn, "SELECT COUNT(*) FROM Emission_Record")
    assert n > 0 and one(conn, "SELECT COUNT(*) FROM Emission_Calc WHERE origin = 'legacy'") == n
    assert one(conn, "SELECT ROUND(SUM(kg_co2e), 4) FROM Emission_Calc WHERE origin = 'legacy'") == pytest.approx(one(conn, "SELECT SUM(emission_kg) FROM Emission_Record"), rel=1e-9)
    assert EC.verify(conn)["ok"]


def test_legacy_scope_factor_and_methodology_are_recorded(conn):
    elec = conn.execute("SELECT * FROM Emission_Calc WHERE origin = 'legacy' AND item = 'Electricity' LIMIT 1").fetchone()
    coal = conn.execute("SELECT * FROM Emission_Calc WHERE origin = 'legacy' AND item = 'Coal' LIMIT 1").fetchone()
    assert elec["scope"] == 2 and coal["scope"] == 1
    assert elec["factor_value"] == pytest.approx(0.82) and elec["unit"] == "kWh" and elec["methodology"] == EC.LEGACY_METHOD
    assert elec["factor_ref"] == "Emission_Factor#%d" % elec["factor_id"]
    d = EC.lineage(conn, elec["calc_id"])
    assert d["factor_meta"]["source_ref"] == EC.SOURCE_REF and d["factor_meta"]["version"].startswith("legacy-")
    assert elec["kg_co2e"] == pytest.approx(elec["quantity"] * elec["factor_value"])
    assert len(elec["input_hash"]) == 64 and elec["verification_status"] == "unverified"


def test_a_new_activity_gets_its_record_via_the_web_route(app, make_user, login_as, db_path):
    est = one(connect(db_path), "SELECT MIN(est_id) FROM Establishment")
    make_user("co", role="company", est_id=est)
    cl = login_as("co")
    before = one(connect(db_path), "SELECT COUNT(*) FROM Emission_Calc")
    r = cl.post("/add_activity", data={"est_id": est, "source_id": 3, "quantity": "1000", "period": "2026-05"})
    assert r.status_code == 302
    c = connect(db_path)
    assert one(c, "SELECT COUNT(*) FROM Emission_Calc") == before + 1
    assert one(c, "SELECT kg_co2e FROM Emission_Calc WHERE period = '2026-05' AND est_id = ?", est) == pytest.approx(820.0)
    assert EC.verify(c)["ok"]
    c.close()


def test_a_record_whose_factor_matches_nothing_is_flagged(conn):
    conn.execute("UPDATE Emission_Record SET emission_kg = emission_kg * 1.37 WHERE record_id = (SELECT MIN(record_id) FROM Emission_Record)")
    v = EC.verify(conn)
    assert not v["ok"] and v["unidentified_factor"] == 1 and v["stale"] == 1
    EC.sync(conn)
    assert "unidentified" in one(conn, "SELECT factor_ref FROM Emission_Calc WHERE factor_id IS NULL AND origin = 'legacy'")


# ------------------------------------------------------------------------------------------------ twin side
def test_twin_months_produce_five_items_that_sum_to_the_accounting_engine(conn, plant):
    ops.save_period(conn, plant, GOOD)
    conn.commit()
    rows = conn.execute("SELECT * FROM Emission_Calc WHERE origin = 'twin' AND est_id = ? ORDER BY item", (plant,)).fetchall()
    assert [r["item"] for r in rows] == ["electricity", "fuel", "materials", "process", "waste"]
    assert {r["item"]: r["scope"] for r in rows} == {"electricity": 2, "fuel": 1, "process": 1, "materials": 3, "waste": 3}
    month = ops.periods_with_emissions(conn, plant)[0]["emissions"]
    assert sum(r["kg_co2e"] for r in rows) == pytest.approx(month["total"], rel=1e-9)
    assert sum(r["kg_co2e"] for r in rows if r["scope"] in (1, 2)) == pytest.approx(month["regulated"], rel=1e-9)
    for r in rows:
        assert r["kg_co2e"] == pytest.approx(r["quantity"] * r["factor_value"], rel=1e-9)
        assert r["methodology"] == EC.TWIN_METHOD and r["provenance"] == "reported"
    fuel = next(r for r in rows if r["item"] == "fuel")
    assert fuel["factor_ref"] == "twin/specs.py:FUEL_FACTORS[coal]" and fuel["factor_id"] is None


def test_changing_an_input_makes_the_record_stale_and_resets_verification(conn, plant):
    ops.save_period(conn, plant, GOOD)
    conn.commit()
    cid = one(conn, "SELECT calc_id FROM Emission_Calc WHERE est_id = ? AND item = 'fuel'", plant)
    EC.set_status(conn, cid, "verified")
    conn.commit()
    assert EC.verify(conn)["ok"]
    conn.execute("UPDATE Ops_Period SET fuel_gj = fuel_gj + 100 WHERE est_id = ?", (plant,))
    v = EC.verify(conn, plant)
    assert not v["ok"] and v["stale"] == 1                                       # only the fuel line depends on fuel_gj
    assert one(conn, "SELECT verification_status FROM Emission_Calc WHERE calc_id = ?", cid) == "verified"       # verify() is read-only
    assert EC.sync(conn, plant) == {"created": 0, "updated": 1, "orphans": 0}
    assert one(conn, "SELECT verification_status FROM Emission_Calc WHERE calc_id = ?", cid) == "unverified"     # an approval is for a number
    assert EC.verify(conn, plant)["ok"]


def test_an_unchanged_recalculation_keeps_its_approval(conn, plant):
    ops.save_period(conn, plant, GOOD)
    cid = one(conn, "SELECT calc_id FROM Emission_Calc WHERE est_id = ? AND item = 'waste'", plant)
    EC.set_status(conn, cid, "verified")
    assert EC.sync(conn) == {"created": 0, "updated": 0, "orphans": 0}
    assert one(conn, "SELECT verification_status FROM Emission_Calc WHERE calc_id = ?", cid) == "verified"


def test_changing_the_plant_profile_is_detected(conn, plant):
    ops.save_period(conn, plant, GOOD)
    conn.commit()
    ops.save_profile(conn, plant, {**PROFILE, "grid_factor": 0.5})
    v = EC.verify(conn, plant)
    assert v["stale"] == 1                                                          # electricity only: the grid factor is in its hash
    EC.sync(conn, plant)
    assert one(conn, "SELECT factor_value FROM Emission_Calc WHERE est_id = ? AND item = 'electricity'", plant) == 0.5


def test_missing_and_orphan_records_are_detected(conn, plant):
    ops.save_period(conn, plant, GOOD)
    conn.execute("DELETE FROM Emission_Calc WHERE est_id = ? AND item = 'process'", (plant,))
    conn.execute("INSERT INTO Emission_Calc (est_id, period, origin, ref_id, item, scope, quantity, unit, factor_value, factor_ref, methodology, "
                 "kg_co2e, input_hash) VALUES (?, '2026-01', 'twin', 999999, 'fuel', 1, 1, 'GJ', 1, 'x', 'm', 1, 'h')", (plant,))
    v = EC.verify(conn)
    assert v["missing"] == 1 and v["orphans"] == 1 and not v["ok"]
    r = EC.sync(conn)
    assert r["created"] == 1 and r["orphans"] == 1                                  # orphans are reported, never deleted
    assert one(conn, "SELECT COUNT(*) FROM Emission_Calc WHERE ref_id = 999999") == 1


def test_simulated_plants_are_labelled_simulated(db_path):
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
    import simulate_ops
    simulate_ops.build(db_path, plants=3, months=30, seed=3, force=True, admin_password="admin-pass-123")
    c = connect(db_path)
    assert one(c, "SELECT COUNT(*) FROM Emission_Calc WHERE origin = 'twin'") == 3 * 30 * 5
    assert one(c, "SELECT COUNT(DISTINCT provenance) FROM Emission_Calc WHERE origin = 'twin'") == 1
    assert one(c, "SELECT MIN(provenance) FROM Emission_Calc WHERE origin = 'twin'") == "simulated"
    assert EC.verify(c)["ok"]
    c.close()


# ------------------------------------------------------------------------------------------------ state, constraints, reconcile
def test_status_changes_are_validated(conn):
    cid = one(conn, "SELECT MIN(calc_id) FROM Emission_Calc")
    with pytest.raises(ValueError):
        EC.set_status(conn, cid, "approved")
    with pytest.raises(ValueError):
        EC.set_status(conn, -5, "verified")
    EC.set_status(conn, cid, "rejected")
    assert one(conn, "SELECT verification_status FROM Emission_Calc WHERE calc_id = ?", cid) == "rejected"
    assert EC.lineage(conn, -1) is None


def test_the_database_rejects_impossible_calc_rows(conn, plant):
    base = "INSERT INTO Emission_Calc (est_id, period, origin, ref_id, item, scope, quantity, unit, factor_value, factor_ref, methodology, kg_co2e, input_hash%s) VALUES (?, 'p', %s, 1, 'i', %s, 1, 'u', 1, 'r', 'm', %s, 'h'%s)"
    for origin, scope, kg, extra, ev in [("'bogus'", 1, 1, "", ""), ("'twin'", 4, 1, "", ""), ("'twin'", 1, -1, "", ""),
                                         ("'twin'", 1, 1, ", verification_status", ", 'maybe'"), ("'twin'", 1, 1, ", provenance", ", 'guessed'")]:
        with pytest.raises(dialect.IntegrityError):
            conn.execute(base % (extra, origin, scope, kg, ev), (plant,))
        conn.rollback()
    conn.execute(base % ("", "'twin'", 1, 1, ""), (plant,))
    with pytest.raises(dialect.IntegrityError):                                      # (origin, ref_id, item) is unique
        conn.execute(base % ("", "'twin'", 1, 1, ""), (plant,))


def test_reconcile_lines_up_both_pipelines_for_the_same_year(conn, plant):
    ops.save_period(conn, plant, GOOD)
    twin_regulated = ops.periods_with_emissions(conn, plant)[0]["emissions"]["regulated"]
    conn.execute("INSERT INTO Activity_Data (est_id, source_id, quantity, period) VALUES (?, 3, ?, '2026')", (plant, twin_regulated / 0.82))
    EC.sync(conn, plant)
    rows = [r for r in EC.reconcile(conn) if r["est_id"] == plant]
    assert len(rows) == 1 and rows[0]["year"] == "2026"
    assert rows[0]["twin_kg"] == pytest.approx(twin_regulated, rel=1e-6) and rows[0]["legacy_kg"] == pytest.approx(twin_regulated, rel=1e-6)
    assert rows[0]["agrees"] and rows[0]["relative"] < 1e-6
    conn.execute("INSERT INTO Activity_Data (est_id, source_id, quantity, period) VALUES (?, 1, 1000, '2026')", (plant,))      # + 2420 kg coal
    EC.sync(conn, plant)
    r2 = [r for r in EC.reconcile(conn, tolerance=0.0) if r["est_id"] == plant][0]
    assert not r2["agrees"] and r2["difference_kg"] == pytest.approx(2420.0, rel=1e-6)
    assert [r for r in EC.reconcile(conn, tolerance=0.5) if r["est_id"] == plant][0]["agrees"] or r2["relative"] > 0.5


def test_backfill_is_idempotent_and_metadata_is_not_overwritten(conn):
    conn.execute("UPDATE Factor_Meta SET source_ref = 'edited by a person' WHERE factor_id = (SELECT MIN(factor_id) FROM Factor_Meta)")
    ensure_calc_schema(conn)
    ensure_calc_schema(conn)
    assert one(conn, "SELECT COUNT(*) FROM Factor_Meta WHERE source_ref = 'edited by a person'") == 1
    assert EC.sync(conn) == {"created": 0, "updated": 0, "orphans": 0}
    assert one(conn, "SELECT COUNT(*) FROM Source_Scope") == one(conn, "SELECT COUNT(*) FROM Emission_Source")


# ------------------------------------------------------------------------------------------------ API and page
def test_accounting_api_permissions_and_content(app, make_user, login_as, db_path):
    c = connect(db_path)
    ests = [r[0] for r in c.execute("SELECT est_id FROM Emission_Calc GROUP BY est_id ORDER BY est_id LIMIT 2")]
    c.close()
    make_user("acme", role="company", est_id=ests[0])
    anon = app.test_client()
    assert anon.get("/api/v1/accounting/calcs").status_code == 401
    co = login_as("acme")
    mine = co.get("/api/v1/accounting/calcs").get_json()["calcs"]
    assert mine and {r["est_id"] for r in mine} == {ests[0]}
    assert co.get("/api/v1/accounting/calcs?est_id=%d" % ests[1]).status_code == 403
    other = connect(db_path)
    other_id = other.execute("SELECT calc_id FROM Emission_Calc WHERE est_id = ? LIMIT 1", (ests[1],)).fetchone()[0]
    other.close()
    assert co.get("/api/v1/accounting/calcs/%d" % other_id).status_code == 404            # another company's record is not confirmed to exist
    assert co.get("/api/v1/accounting/calcs/%d" % mine[0]["calc_id"]).get_json()["est_id"] == ests[0]
    assert co.get("/api/v1/accounting/calcs?limit=0").status_code == 400 and co.get("/api/v1/accounting/calcs?limit=x").status_code == 400
    for path in ("/api/v1/accounting/verify", "/api/v1/accounting/reconcile"):
        assert co.get(path).status_code == 403
    assert co.post("/api/v1/accounting/calcs/%d/review" % mine[0]["calc_id"], json={"decision": "verified"}).status_code == 403
    assert co.get("/accounting").status_code == 200                                              # a company sees its own records page
    ad = login_as("admin", "admin-pass-123")
    assert ad.get("/api/v1/accounting/verify").get_json()["ok"] is True
    assert ad.get("/api/v1/accounting/reconcile?tolerance=2").status_code == 400
    assert ad.get("/api/v1/accounting/reconcile?tolerance=abc").status_code == 400
    assert "rows" in ad.get("/api/v1/accounting/reconcile").get_json()
    cid = mine[0]["calc_id"]
    assert ad.post("/api/v1/accounting/calcs/%d/review" % cid, json={"decision": "verified"}).status_code == 400            # no evidence yet
    assert co.post("/api/v1/accounting/calcs/%d/evidence" % cid, json={"description": "invoice", "sha256": "12" * 32}).status_code == 201
    assert co.post("/api/v1/accounting/calcs/%d/evidence" % cid, json={"description": "invoice", "sha256": "nope"}).status_code == 400
    assert co.post("/api/v1/accounting/calcs/%d/evidence" % other_id, json={"description": "x", "sha256": "12" * 32}).status_code == 404
    assert ad.post("/api/v1/accounting/calcs/%d/review" % cid, json={"decision": "verified"}).get_json()["status"] == "verified"
    listed = co.get("/api/v1/accounting/calcs/%d/evidence" % cid).get_json()
    assert listed["effectively_verified"] and len(listed["evidence"]) == 1 and listed["reviews"][0]["reviewer"] == "admin"
    assert co.get("/api/v1/accounting/calcs/%d/evidence" % other_id).status_code == 404
    assert ad.get("/api/v1/accounting/calcs/%d" % cid).get_json()["verification_status"] == "verified"
    assert ad.post("/api/v1/accounting/calcs/%d/review" % cid, json={"decision": "nope"}).status_code == 400
    assert ad.post("/api/v1/accounting/calcs/999999999/review", json={"decision": "rejected", "note": "n"}).status_code == 404
    assert "anomalies" in ad.get("/api/v1/accounting/anomalies").get_json() and co.get("/api/v1/accounting/anomalies").status_code == 403
    page = ad.get("/accounting")
    assert page.status_code == 200 and b"Review queue" in page.data and b"match their sources" in page.data


def test_provenance_is_declared_not_guessed_and_a_change_makes_records_stale(conn, plant):
    ops.save_period(conn, plant, GOOD)
    assert one(conn, "SELECT MIN(provenance) FROM Emission_Calc WHERE est_id = ?", plant) == "reported"
    EC.mark_provenance(conn, [plant], "metered")
    assert EC.verify(conn, plant)["stale"] == 5                                      # provenance is part of what an approval covers
    EC.sync(conn, plant)
    assert one(conn, "SELECT COUNT(DISTINCT provenance) FROM Emission_Calc WHERE est_id = ?", plant) == 1
    assert one(conn, "SELECT MAX(provenance) FROM Emission_Calc WHERE est_id = ?", plant) == "metered"
    with pytest.raises(dialect.IntegrityError):
        conn.execute("INSERT INTO Est_Provenance (est_id, provenance) VALUES (?, 'rumoured')", (conn.execute("SELECT MIN(est_id) FROM Establishment WHERE est_id <> ?", (plant,)).fetchone()[0],))
