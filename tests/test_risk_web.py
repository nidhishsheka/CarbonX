import pytest

from app.db import connect
from tests.conftest import login


@pytest.fixture
def admin(app):
    c = app.test_client()
    login(c, "admin", "admin-pass-123")
    return c


@pytest.fixture
def company(app, make_user, db_path):
    """A company linked to a establishment that is NOT Blue Electronics."""
    conn = connect(db_path)
    mine = conn.execute("SELECT est_id FROM Establishment WHERE est_name = 'Metro Transport Depot'").fetchone()[0]
    conn.close()
    make_user("metro", est_id=mine)
    c = app.test_client()
    login(c, "metro")
    return c


def test_risk_page_requires_login(app):
    assert app.test_client().get("/risk").status_code == 302


def test_admin_sees_every_establishment_and_the_alerts(admin):
    html = admin.get("/risk").get_data(as_text=True)
    assert "Highest risk scores" in html and "Blue Electronics" in html and "Metro Transport Depot" in html
    assert "price outlier" in html and "riskChart" in html


def test_company_sees_only_its_own_score_and_alerts(company):
    html = company.get("/risk").get_data(as_text=True)
    assert "Metro Transport Depot" in html
    assert "Blue Electronics" not in html and "Highest risk scores" not in html
    assert "ABC Steel Plant" not in html


def test_company_does_not_see_alerts_about_others(company):
    html = company.get("/risk").get_data(as_text=True)
    assert "price outlier" not in html and "No alerts" in html                 # the outlier trade involves other parties


def test_unlinked_company_gets_a_helpful_empty_state(app, make_user):
    make_user("loner")
    c = app.test_client(); login(c, "loner")
    assert "linked to an establishment" in c.get("/risk").get_data(as_text=True)


def test_api_risk_is_scoped(admin, company):
    all_rows = admin.get("/api/v1/risk").get_json()
    assert len(all_rows) == 28 and all_rows[0]["score"] >= all_rows[-1]["score"]
    assert {"score", "band", "components", "est_name"} <= set(all_rows[0])
    mine = company.get("/api/v1/risk").get_json()
    assert [r["est_name"] for r in mine] == ["Metro Transport Depot"]


def test_api_alerts_is_admin_only(app, admin, company):
    assert app.test_client().get("/api/v1/alerts").status_code == 401
    r = company.get("/api/v1/alerts")
    assert r.status_code == 403 and r.get_json()["error"].startswith("administrator")
    a = admin.get("/api/v1/alerts").get_json()
    assert a and {"kind", "severity", "message", "evidence", "est_ids"} <= set(a[0])


def test_chartjs_is_served_locally_and_pinned(admin):
    r = admin.get("/static/vendor/chart.umd.js")
    assert r.status_code == 200 and b"Chart.js v4.4.1" in r.data[:200]
    assert "/static/vendor/chart.umd.js" in admin.get("/market").get_data(as_text=True)


def test_outlook_embeds_a_forecast_chart_when_history_exists(admin, db_path):
    conn = connect(db_path)
    est = conn.execute("SELECT est_id FROM Establishment e WHERE NOT EXISTS (SELECT 1 FROM Activity_Data a WHERE a.est_id=e.est_id) LIMIT 1").fetchone()[0]
    factor = conn.execute("SELECT factor_value FROM Emission_Factor WHERE source_id=3").fetchone()[0]
    for i, per in enumerate(["2025-01", "2025-02", "2025-03", "2025-04", "2025-05", "2025-06"]):
        conn.execute("INSERT INTO Activity_Data (est_id, source_id, quantity, period) VALUES (?,?,?,?)", (est, 3, (100 + 10 * i) / factor, per))
    conn.commit(); conn.close()
    html = admin.get("/outlook").get_data(as_text=True)
    assert "emissionChart" in html and "2025-06" in html and "2025-07" in html     # history and the first forecast period
