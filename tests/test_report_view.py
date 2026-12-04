"""Regression tests for the report-view fan-out bug: a sector listed twice in Reduction_Policy, or an
establishment with two Baseline_Emission rows, used to make every activity count twice."""
import sqlite3
from app import dialect

import pytest

from app import create_app
from app.db import connect

OLD_VIEW = (
    "CREATE VIEW Carbon_Report_View AS SELECT e.est_id,e.est_name,e.est_type AS sector,"
    "COALESCE(b.baseline_emission_kg,0) AS baseline_emission_kg,COALESCE(rp.reduction_percent,0) AS reduction_percent,"
    "COUNT(ad.activity_id) AS activity_count,ROUND(COALESCE(SUM(er.emission_kg),0),2) AS actual_emission,"
    "ROUND(COALESCE(b.baseline_emission_kg,0)*(1-COALESCE(rp.reduction_percent,0)/100.0),2) AS allowed_limit,"
    "0 AS carbon_credit FROM Establishment e LEFT JOIN Baseline_Emission b ON e.est_id=b.est_id "
    "LEFT JOIN Reduction_Policy rp ON e.est_type=rp.sector LEFT JOIN Activity_Data ad ON e.est_id=ad.est_id "
    "LEFT JOIN Emission_Record er ON ad.activity_id=er.activity_id "
    "GROUP BY e.est_id,e.est_name,e.est_type,b.baseline_emission_kg,rp.reduction_percent")


@pytest.fixture
def conn(db_path):
    c = connect(db_path)
    yield c
    c.close()


def truth(conn, est_id):
    n = conn.execute("SELECT COUNT(*) FROM Activity_Data WHERE est_id=?", (est_id,)).fetchone()[0]
    kg = conn.execute(
        "SELECT COALESCE(SUM(er.emission_kg),0) FROM Emission_Record er JOIN Activity_Data a USING(activity_id) "
        "WHERE a.est_id=?", (est_id,)).fetchone()[0]
    return n, round(kg, 2)


def test_demo_data_really_contains_the_duplicates_that_caused_the_bug(conn):
    dup_sectors = conn.execute("SELECT COUNT(*) FROM (SELECT sector FROM Reduction_Policy GROUP BY sector HAVING COUNT(*)>1)").fetchone()[0]
    dup_baselines = conn.execute("SELECT COUNT(*) FROM (SELECT est_id FROM Baseline_Emission GROUP BY est_id HAVING COUNT(*)>1)").fetchone()[0]
    assert dup_sectors >= 1 and dup_baselines >= 1       # if the seed is ever cleaned, this test can go


def test_one_report_row_per_establishment(conn):
    n_est = conn.execute("SELECT COUNT(*) FROM Establishment").fetchone()[0]
    assert conn.execute("SELECT COUNT(*) FROM Carbon_Report_View").fetchone()[0] == n_est


def test_report_counts_and_totals_match_the_underlying_records(conn):
    for row in conn.execute("SELECT est_id, activity_count, actual_emission FROM Carbon_Report_View").fetchall():
        assert (row["activity_count"], row["actual_emission"]) == truth(conn, row["est_id"]), row["est_id"]


def test_textile_establishment_no_longer_doubled(conn):
    row = conn.execute("SELECT activity_count, actual_emission, carbon_credit FROM Carbon_Report_View "
                       "WHERE est_name = 'ravindr'").fetchone()
    assert (row["activity_count"], row["actual_emission"]) == (1, 41.0)       # used to be 2 and 82.0
    assert row["carbon_credit"] == 8.6


def test_latest_policy_and_baseline_win(conn):
    est = conn.execute("SELECT est_id, est_type FROM Establishment WHERE est_name='ABC Steel Plant'").fetchone()
    base = conn.execute("SELECT baseline_emission_kg FROM Carbon_Report_View WHERE est_id=?", (est["est_id"],)).fetchone()[0]
    conn.execute("INSERT INTO Reduction_Policy (sector, reduction_percent, effective_year) VALUES (?, 50, 2099)", (est["est_type"],))
    conn.execute("INSERT INTO Reduction_Policy (sector, reduction_percent, effective_year) VALUES (?, 99, 1990)", (est["est_type"],))
    conn.commit()
    row = conn.execute("SELECT reduction_percent, allowed_limit, baseline_emission_kg FROM Carbon_Report_View WHERE est_id=?",
                       (est["est_id"],)).fetchone()
    assert row["reduction_percent"] == 50 and row["allowed_limit"] == round(base * 0.5, 2)

    conn.execute("INSERT INTO Baseline_Emission (est_id, baseline_year, baseline_emission_kg) VALUES (?, 2099, 123.0)", (est["est_id"],))
    conn.commit()
    assert conn.execute("SELECT baseline_emission_kg FROM Carbon_Report_View WHERE est_id=?", (est["est_id"],)).fetchone()[0] == 123.0
    assert conn.execute("SELECT COUNT(*) FROM Carbon_Report_View WHERE est_id=?", (est["est_id"],)).fetchone()[0] == 1


def test_new_activity_in_a_duplicated_sector_updates_credit_correctly(conn):
    est = conn.execute("SELECT est_id FROM Establishment WHERE est_type='Textile' AND est_name != 'ravindr' LIMIT 1").fetchone()[0]
    for qty in (100, 250):
        conn.execute("INSERT INTO Activity_Data (est_id, source_id, quantity, period) VALUES (?, 3, ?, '2025')", (est, qty))
        conn.commit()
        stored, status = conn.execute("SELECT credit, status FROM Carbon_Credit WHERE est_id=?", (est,)).fetchone()
        view = conn.execute("SELECT carbon_credit FROM Carbon_Report_View WHERE est_id=?", (est,)).fetchone()[0]
        assert stored == view
        assert status == ("Surplus" if view > 0 else "Deficit" if view < 0 else "Neutral")
    n, _ = truth(conn, est)
    assert n == 2


def test_stale_credit_heals_on_next_activity(conn):
    est = conn.execute("SELECT est_id FROM Establishment WHERE est_name='ravindr'").fetchone()[0]
    conn.execute("UPDATE Carbon_Credit SET credit = -999 WHERE est_id=?", (est,))
    conn.execute("INSERT INTO Activity_Data (est_id, source_id, quantity, period) VALUES (?, 3, 10, '2026')", (est,))
    conn.commit()
    stored = conn.execute("SELECT credit FROM Carbon_Credit WHERE est_id=?", (est,)).fetchone()[0]
    assert stored == conn.execute("SELECT carbon_credit FROM Carbon_Report_View WHERE est_id=?", (est,)).fetchone()[0] != -999


def test_existing_database_with_the_old_broken_view_is_repaired_on_startup(db_path):
    raw = dialect.connect(db_path)
    raw.executescript("DROP VIEW Carbon_Report_View; DROP VIEW Current_Reduction_Policy; DROP VIEW Current_Baseline;")
    raw.executescript(OLD_VIEW + ";")
    if raw.dialect == "postgres":
        raw.execute("DELETE FROM Schema_Meta")                # a database from before this fix has no fingerprint, so startup migrates it
    raw.commit()
    assert raw.execute("SELECT activity_count FROM Carbon_Report_View WHERE est_name='ravindr'").fetchone()[0] == 2   # bug present
    raw.close()

    create_app({"DATABASE": db_path, "TESTING": True})                                                              # startup migration
    raw = dialect.connect(db_path)
    assert raw.execute("SELECT activity_count FROM Carbon_Report_View WHERE est_name='ravindr'").fetchone()[0] == 1
    raw.close()
