"""The annual neutrality cycle: deficit and surplus, surrender, closing a year, carry-forward."""
import datetime
import sqlite3

import pytest

from app.db import connect
import seed
from app.platform import events
from app.services import compliance as K
from app.services import credits as C
from app.services import emission_calc as EC
from app.services.establishments import create_establishment
from tests.walletfx import set_balance

D = datetime.date
INSIDE, AFTER = D(2026, 6, 1), D(2027, 2, 15)        # during 2026, and after 2026's deadline (30 Jan 2027)


@pytest.fixture
def db_path(tmp_path):
    path = str(tmp_path / "compliance.db")
    seed.build(path, demo=False, admin_user="admin", admin_password="admin-pass-123")
    return path


@pytest.fixture
def conn(db_path):
    c = connect(db_path)
    yield c
    c.rollback()
    c.close()


def mk(conn, name, kwh, baseline_kg=10_000, year="2026"):
    est = create_establishment(conn, name, "Steel", "Udupi", baseline_kg, 2022)
    if kwh:
        conn.execute("INSERT INTO Activity_Data (est_id, source_id, quantity, period) VALUES (?, 3, ?, ?)", (est, kwh, year))
        EC.sync(conn, est)
    conn.commit()
    return est


def deficit_est(conn, name="Deficit Works"):
    """Emits well above its allowance: a deficit of a known size."""
    est = mk(conn, name, 100_000)
    p = K.position(conn, est, 2026, INSIDE)
    assert p["obligation_t"] > 0
    return est, p


def test_deficit_becomes_a_whole_credit_obligation_rounded_up(conn):
    est = mk(conn, "Fraction Works", 100_000, baseline_kg=10_500)
    p = K.position(conn, est, 2026, INSIDE)
    gap_t = (p["emissions_kg"] - p["allowance_kg"]) / 1000.0
    assert p["obligation_t"] == int(gap_t) + (0 if gap_t == int(gap_t) else 1)
    assert gap_t != int(gap_t)                                          # a fractional tonne is owed in full: rounding up, never down
    assert p["surplus_t"] == 0 and p["remaining_t"] == p["obligation_t"] and p["status"] == "open"
    assert p["to_buy_t"] == p["obligation_t"]                        # holds nothing yet


def test_surplus_is_whole_credits_rounded_down_and_needs_nothing_surrendered(conn):
    est = mk(conn, "Clean Works", 100, baseline_kg=50_000)
    p = K.position(conn, est, 2026, INSIDE)
    gap_t = (p["allowance_kg"] - p["emissions_kg"]) / 1000.0
    assert p["surplus_t"] == int(gap_t) > 0 and p["obligation_t"] == 0 and p["status"] == "neutral"
    with pytest.raises(K.ComplianceError, match="nothing left"):
        K.surrender(conn, est, 2026, 1, "alice", INSIDE)


def test_rejected_figures_do_not_count_and_a_year_is_never_counted_twice(conn):
    est, p0 = deficit_est(conn)
    cid = conn.execute("SELECT calc_id FROM Emission_Calc WHERE est_id = ?", (est,)).fetchone()[0]
    EC.attach_evidence(conn, cid, "invoice", "cd" * 32, "clerk")
    EC.review(conn, cid, "vera", "rejected", "meter misread")
    conn.commit()
    p = K.position(conn, est, 2026, INSIDE)
    assert p["emissions_kg"] == 0 and p["obligation_t"] == 0
    assert K.source_rows(conn, est, 2026)[0] == "legacy"


def test_surrender_retires_credits_links_them_and_cannot_exceed_what_is_owed(conn):
    est, p = deficit_est(conn)
    owed = p["obligation_t"]
    set_balance(conn, est, owed + 5)
    with pytest.raises(K.ComplianceError, match="requested"):
        K.surrender(conn, est, 2026, owed + 1, "alice", INSIDE)
    with pytest.raises(K.ComplianceError, match="at least 1"):
        K.surrender(conn, est, 2026, 0, "alice", INSIDE)
    with pytest.raises(K.ComplianceError, match="whole number"):
        K.surrender(conn, est, 2026, "1.5", "alice", INSIDE)
    with pytest.raises(K.ComplianceError, match="begun"):
        K.surrender(conn, est, 2027, 1, "alice", INSIDE)
    rid = K.surrender(conn, est, 2026, 3, "alice", INSIDE)
    row = conn.execute("SELECT * FROM Compliance_Surrender WHERE retirement_id = ?", (rid,)).fetchone()
    assert row["quantity"] == 3 and row["year"] == 2026 and row["est_id"] == est
    assert C.balance(conn, est)["held"] == owed + 2 and C.balance(conn, est)["retired"] >= 3
    p = K.position(conn, est, 2026, INSIDE)
    assert p["surrendered_t"] == 3 and p["remaining_t"] == owed - 3 and p["to_buy_t"] == 0
    K.surrender(conn, est, 2026, owed - 3, "alice", INSIDE)
    p = K.position(conn, est, 2026, INSIDE)
    assert p["remaining_t"] == 0 and p["status"] == "neutral" and C.verify(conn)["ok"]


def test_surrender_without_enough_credits_is_refused_and_changes_nothing(conn):
    est, p = deficit_est(conn)
    set_balance(conn, est, 2)
    with pytest.raises(K.ComplianceError, match="insufficient credits"):
        K.surrender(conn, est, 2026, 5, "alice", INSIDE)
    assert conn.execute("SELECT COUNT(*) FROM Compliance_Surrender").fetchone()[0] == 0 and C.balance(conn, est)["held"] == 2


def test_credits_reserved_behind_a_listing_cannot_be_surrendered(conn):
    est, p = deficit_est(conn)
    set_balance(conn, est, 10)
    conn.execute("UPDATE Credit_Wallet SET reserved_credit = 9 WHERE est_id = ?", (est,))
    conn.commit()
    with pytest.raises(K.ComplianceError, match="insufficient"):
        K.surrender(conn, est, 2026, 5, "alice", INSIDE)


def test_the_deadline_and_the_status_around_it(conn):
    est, p = deficit_est(conn)
    assert K.deadline(2026) == D(2027, 1, 30)
    assert K.position(conn, est, 2026, INSIDE)["status"] == "open"
    assert K.position(conn, est, 2026, D(2027, 1, 30))["status"] == "open"             # the deadline day itself is still in time
    assert K.position(conn, est, 2026, D(2027, 1, 31))["status"] == "overdue"
    assert K.position(conn, est, 2026, D(2027, 1, 20))["days_left"] == 10


def test_closing_needs_the_deadline_to_pass_and_records_each_outcome_immutably(conn):
    ok_est = mk(conn, "Clean Works", 100, baseline_kg=50_000)
    bad_est, p = deficit_est(conn)
    quiet = mk(conn, "Quiet Works", 0)
    covered, pc = deficit_est(conn, "Covered Works")
    set_balance(conn, covered, pc["obligation_t"] + 4)
    K.surrender(conn, covered, 2026, pc["obligation_t"], "alice", INSIDE)
    with pytest.raises(K.ComplianceError, match="after 2027-01-30"):
        K.close_year(conn, 2026, "admin", D(2027, 1, 30))
    r = K.close_year(conn, 2026, "admin", AFTER)
    assert r["compliant"] == 2 and r["non_compliant"] == 1 and r["no_report"] == 1 and r["closed"] == 4
    st = {s["est_id"]: K.statements(conn, s["est_id"])[0] for s in conn.execute("SELECT est_id FROM Compliance_Statement").fetchall()}
    assert st[ok_est]["status"] == st[covered]["status"] == "compliant"
    assert st[bad_est]["status"] == "non_compliant" and st[bad_est]["unmet_t"] == p["obligation_t"]
    assert st[quiet]["status"] == "no_report"                                          # no figures does not escape the obligation
    assert st[covered]["carried_forward_t"] == 4                                       # what was not needed carries forward
    again = K.close_year(conn, 2026, "admin", AFTER)
    assert again["closed"] == 0 and again["already"] == 4
    with pytest.raises(sqlite3.Error if conn.dialect == "sqlite" else Exception):
        conn.execute("UPDATE Compliance_Statement SET status = 'compliant' WHERE est_id = ?", (bad_est,))
    conn.rollback()
    with pytest.raises(Exception):
        conn.execute("DELETE FROM Compliance_Surrender")
    conn.rollback()
    kinds = [(e["status"]) for e in map(lambda r: __import__("json").loads(r[0]), conn.execute("SELECT payload FROM Event_Outbox WHERE type = 'compliance.closed'").fetchall())]
    assert sorted(kinds) == ["compliant", "compliant", "no_report", "non_compliant"]


def test_a_closed_year_refuses_further_surrender_and_notes_later_changes(conn):
    est, p = deficit_est(conn)
    set_balance(conn, est, p["obligation_t"])
    K.close_year(conn, 2026, "admin", AFTER)
    with pytest.raises(K.ComplianceError, match="closed"):
        K.surrender(conn, est, 2026, 1, "alice", AFTER)
    conn.execute("INSERT INTO Activity_Data (est_id, source_id, quantity, period) VALUES (?, 3, 5000, '2026')", (est,))
    EC.sync(conn, est)
    conn.commit()
    assert K.position(conn, est, 2026, AFTER)["changed_since_close"] is True


def test_carried_forward_credits_count_towards_the_next_year(conn):
    est, p = deficit_est(conn)
    set_balance(conn, est, p["obligation_t"] + 7)
    K.surrender(conn, est, 2026, p["obligation_t"], "alice", INSIDE)
    K.close_year(conn, 2026, "admin", AFTER)
    conn.execute("INSERT INTO Activity_Data (est_id, source_id, quantity, period) VALUES (?, 3, 100000, '2027')", (est,))
    EC.sync(conn, est)
    conn.commit()
    nxt = K.position(conn, est, 2027, AFTER)
    assert nxt["free_t"] == 7 and nxt["status"] in ("open", "overdue")
    K.surrender(conn, est, 2027, min(7, nxt["remaining_t"]), "alice", AFTER)
    assert K.position(conn, est, 2027, AFTER)["surrendered_t"] == min(7, nxt["remaining_t"])


def test_issuance_surplus_belongs_to_one_vintage_year(conn):
    est = mk(conn, "Clean Works", 100, baseline_kg=50_000)
    for (cid,) in conn.execute("SELECT calc_id FROM Emission_Calc WHERE est_id = ?", (est,)).fetchall():
        EC.attach_evidence(conn, cid, "invoice", "ab" * 32, "clerk")
        EC.review(conn, cid, "vera", "verified")
    conn.commit()
    e26, e27 = C.eligibility(conn, est, 2026), C.eligibility(conn, est, 2027)
    assert e26["headroom_t"] > 0 and e27["headroom_t"] == 0 or e27["records"] == 0
    assert any("no emission records" in b for b in e27["blockers"])


def test_overview_lists_every_establishment_worst_first(conn):
    clean = mk(conn, "Clean Works", 100, baseline_kg=50_000)
    bad, _ = deficit_est(conn)
    rows = K.overview(conn, 2026, AFTER)
    assert [r["est_id"] for r in rows][0] == bad and rows[-1]["est_id"] == clean


# ------------------------------------------------------------------------------------------------ pages
def test_compliance_pages_for_company_and_admin(app, db_path, make_user, login_as):
    import re
    c = connect(db_path)
    est, p = deficit_est(c)
    set_balance(c, est, p["obligation_t"])
    c.close()
    make_user("dw", est_id=est)
    co = login_as("dw")
    html = co.get("/compliance?year=2026").get_data(as_text=True)
    assert "Carbon neutrality, 2026" in html and "Cover the deficit" in html and "Surrender credits" in html
    tok = re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)
    r = co.post("/compliance/surrender", data={"year": 2026, "quantity": 2, "csrf_token": tok}, follow_redirects=True)
    assert "Surrendered 2 credits" in r.get_data(as_text=True)
    assert co.post("/compliance/close", data={"year": 2026, "csrf_token": tok}).status_code in (302, 403)
    c = connect(db_path)
    assert c.execute("SELECT COUNT(*) FROM Compliance_Statement").fetchone()[0] == 0             # a company cannot close a year
    c.close()
    ad = login_as("admin", "admin-pass-123")
    t = ad.get("/compliance?year=2026").get_data(as_text=True)
    assert "All establishments" in t and "Deficit Works" in t and "can be closed after" in t
    assert ad.post("/compliance/surrender", data={"year": 2026, "quantity": 1, "csrf_token": tok}).status_code == 403


def test_admin_closes_a_past_year_from_the_page_and_the_company_sees_the_statement(app, db_path, make_user, login_as):
    import re
    c = connect(db_path)
    est = mk(c, "Old Works", 100_000, year="2024")
    c.close()
    make_user("ow", est_id=est)
    ad = login_as("admin", "admin-pass-123")
    html = ad.get("/compliance?year=2024").get_data(as_text=True)
    assert "Close 2024" in html and "disabled" not in html.split("Close 2024</button>")[0].split("<button")[-1]
    tok = re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)
    r = ad.post("/compliance/close", data={"year": 2024, "csrf_token": tok}, follow_redirects=True)
    assert "2024 closed" in r.get_data(as_text=True)
    co = login_as("ow")
    t = co.get("/compliance?year=2024").get_data(as_text=True)
    assert "2024 is closed" in t and "Not compliant" in t
    assert "Closed years" in t


# ------------------------------------------------------------------------------------------------ cover my shortfall
from app.services import auction as A
from app.services import trading as TR


def seller(conn, name, units, price, listed=True):
    est = mk(conn, name, 0)
    set_balance(conn, est, units)
    if listed:
        TR.create_listing(conn, est, units, price)
    return est


def test_cover_plan_takes_the_cheapest_offers_first_and_never_the_buyers_own(conn):
    est, p = deficit_est(conn)
    owed = p["obligation_t"]
    seller(conn, "Dear Seller", 500, 300.0)
    seller(conn, "Cheap Seller", 10, 100.0)
    own = mk(conn, "Own", 0)
    plan = K.cover_plan(conn, est, 2026, INSIDE)
    assert plan["to_buy_t"] == owed and plan["steps"][0]["price"] == 100.0 and plan["steps"][0]["quantity"] == 10
    assert plan["steps"][1]["price"] == 300.0 and plan["steps"][1]["quantity"] == owed - 10
    assert plan["covered_t"] == owed and plan["uncovered_t"] == 0
    assert plan["total_cost"] == 10 * 100.0 + (owed - 10) * 300.0
    set_balance(conn, est, 3)                                                           # a company's own listing is excluded
    TR.create_listing(conn, est, 3, 1.0)
    set_balance(conn, est, 6)
    A.create_auction(conn, est, 2, 500.0, 100.0, 24)                                    # ... and so is its own auction
    assert all(s["seller"] != "Deficit Works" for s in K.cover_plan(conn, est, 2026, INSIDE)["steps"])


def test_cover_plan_includes_a_running_auction_at_its_current_price_and_reports_a_gap(conn):
    est, p = deficit_est(conn)
    s = mk(conn, "Auction Seller", 0)
    set_balance(conn, s, 4)
    A.create_auction(conn, s, 4, 500.0, 200.0, 24)
    plan = K.cover_plan(conn, est, 2026, INSIDE)
    assert [x["kind"] for x in plan["steps"]] == ["auction"] and plan["covered_t"] == 4
    assert plan["uncovered_t"] == p["obligation_t"] - 4 and plan["steps"][0]["price"] <= 500.0


def test_cover_buys_then_surrenders_and_the_company_ends_neutral(conn):
    est, p = deficit_est(conn)
    owed = p["obligation_t"]
    set_balance(conn, est, 2)                                                           # already holds two
    sell = seller(conn, "Seller", owed + 10, 250.0)
    r = K.cover(conn, est, 2026, "alice", INSIDE)
    assert r["bought_t"] == owed - 2 and r["spent"] == (owed - 2) * 250.0 and r["surrendered_t"] == owed and r["remaining_t"] == 0 and r["error"] is None
    after = K.position(conn, est, 2026, INSIDE)
    assert after["status"] == "neutral" and after["free_t"] == 0 and C.verify(conn)["ok"]
    assert C.balance(conn, sell)["held"] == 12 and conn.execute("SELECT COUNT(*) FROM Credit_Transaction WHERE buyer_est_id = ?", (est,)).fetchone()[0] == 1


def test_cover_with_too_little_on_the_market_surrenders_what_it_can(conn):
    est, p = deficit_est(conn)
    seller(conn, "Small Seller", 5, 100.0)
    r = K.cover(conn, est, 2026, "alice", INSIDE)
    assert r["bought_t"] == 5 and r["surrendered_t"] == 5 and r["remaining_t"] == p["obligation_t"] - 5 and r["uncovered_t"] == p["obligation_t"] - 5


def test_a_failed_purchase_keeps_the_earlier_ones_and_says_so(conn, monkeypatch):
    est, p = deficit_est(conn)
    seller(conn, "First", 3, 100.0)
    seller(conn, "Second", 200, 200.0)
    real, calls = TR.buy_from_listing, []

    def flaky(c, lid, buyer, qty):
        calls.append(lid)
        if len(calls) == 2:
            raise TR.TradeError("This listing is no longer active")
        return real(c, lid, buyer, qty)
    monkeypatch.setattr(K.T, "buy_from_listing", flaky)
    r = K.cover(conn, est, 2026, "alice", INSIDE)
    assert r["bought_t"] == 3 and r["surrendered_t"] == 3 and "no longer active" in r["error"] and r["remaining_t"] == p["obligation_t"] - 3
    assert C.verify(conn)["ok"]


def test_cover_with_nothing_owed_is_refused(conn):
    est = mk(conn, "Clean Works", 100, baseline_kg=50_000)
    with pytest.raises(K.ComplianceError, match="nothing is owed"):
        K.cover(conn, est, 2026, "alice", INSIDE)


# ------------------------------------------------------------------------------------------------ annual figures, not cumulative
def test_two_years_are_not_added_together(conn):
    est = mk(conn, "Steady Works", 100, baseline_kg=50_000)                              # 2026: well inside the allowance
    conn.execute("INSERT INTO Activity_Data (est_id, source_id, quantity, period) VALUES (?, 3, 100, '2025')", (est,))
    EC.sync(conn, est)
    conn.commit()
    av = K.annual_view(conn, est, INSIDE)
    assert av["year"] == 2026 and av["actual_kg"] < av["allowed_kg"] and av["net_credits_t"] > 0
    assert K.focus_year(conn, est, D(2025, 6, 1)) == 2025


def test_risk_and_agent_use_the_annual_position(conn):
    from app.agent import tools
    from app.services.risk import risk_overview
    est = mk(conn, "Steady Works", 100, baseline_kg=50_000)                              # 2026: tiny
    conn.execute("INSERT INTO Activity_Data (est_id, source_id, quantity, period) VALUES (?, 3, 100000, '2025')", (est,))   # 2025: far over
    EC.sync(conn, est)
    conn.commit()
    cumulative = conn.execute("SELECT actual_emission, allowed_limit FROM Carbon_Report_View WHERE est_id = ?", (est,)).fetchone()
    assert cumulative["actual_emission"] > cumulative["allowed_limit"]                   # the old all-years figure would call this company over its limit
    row = [r for r in risk_overview(conn) if r["est_id"] == est][0]
    pos = [c for c in row["components"] if c["name"] == "Limit position"][0]
    assert pos["points"] < 25 and "of the allowed limit used" in pos["detail"] and int(pos["detail"].split("%")[0]) < 100
    pr = {"est_id": est, "role": "admin"}
    st = tools.t_get_emission_status(conn, pr, {"est_id": est}) if True else None
    assert st["year"] == 2026 and st["over_limit"] is False and st["credits_still_owed"] == 0


# ------------------------------------------------------------------------------------------------ reminders
from app.platform import monitor as M


def sent(conn):
    import json
    return [json.loads(r[0]) for r in conn.execute("SELECT payload FROM Event_Outbox WHERE type = 'compliance.reminder' ORDER BY event_id").fetchall()]


def at(y, m, d):
    return datetime.datetime(y, m, d, 9, 0, tzinfo=datetime.timezone.utc).timestamp()      # epoch seconds, as the event bus expects


def test_reminders_start_sixty_days_out_and_each_milestone_is_sent_once(conn):
    est, p = deficit_est(conn)
    M.scan(conn, now=at(2026, 8, 1), rows=[])                                           # the first scan only records a baseline
    M.scan(conn, now=at(2026, 9, 1), rows=[])
    assert sent(conn) == []                                                              # far from the deadline
    M.scan(conn, now=at(2026, 12, 5), rows=[])                                           # 56 days left: the 60-day milestone
    M.scan(conn, now=at(2026, 12, 6), rows=[])
    assert [e["milestone"] for e in sent(conn)] == [60]
    M.scan(conn, now=at(2027, 1, 20), rows=[])                                           # 10 days left: the 14-day milestone
    M.scan(conn, now=at(2027, 1, 29), rows=[])                                           # 1 day left
    assert [e["milestone"] for e in sent(conn)] == [60, 14, 1]
    first = sent(conn)[0]
    assert first["est_id"] == est and first["year"] == 2026 and first["owed_t"] == p["obligation_t"] and first["held_t"] == 0


def test_a_missed_deadline_sends_one_overdue_notice_and_a_covered_company_gets_none(conn):
    est, p = deficit_est(conn)
    ok = mk(conn, "Covered", 100_000)
    set_balance(conn, ok, p["obligation_t"] + 2)
    K.surrender(conn, ok, 2026, K.position(conn, ok, 2026, INSIDE)["obligation_t"], "alice", INSIDE)
    set_balance(conn, ok, 0)
    M.scan(conn, now=at(2026, 8, 1), rows=[])                                            # baseline
    M.scan(conn, now=at(2027, 2, 2), rows=[])
    M.scan(conn, now=at(2027, 2, 3), rows=[])
    evs = sent(conn)
    assert [e["milestone"] for e in evs] == ["overdue"] and evs[0]["est_id"] == est and evs[0]["days_left"] < 0
    M.scan(conn, now=at(2027, 3, 1), rows=[])
    assert len(sent(conn)) == 1


def test_a_closed_year_stops_reminders(conn):
    est, p = deficit_est(conn)
    K.close_year(conn, 2026, "admin", AFTER)
    M.scan(conn, now=at(2026, 8, 1), rows=[])
    M.scan(conn, now=at(2027, 2, 16), rows=[])
    assert sent(conn) == []


def test_reminder_text_names_the_shortfall_and_reaches_the_company_and_admins(conn, db_path):
    from app.auth import create_user
    from app.platform import notify
    est, p = deficit_est(conn)
    create_user(conn, "dw", "password123", role="company", est_id=est)
    conn.commit()
    M.scan(conn, now=at(2026, 8, 1), rows=[])
    M.scan(conn, now=at(2027, 2, 2), rows=[])
    ev = conn.execute("SELECT * FROM Event_Outbox WHERE type = 'compliance.reminder'").fetchone()
    msgs = notify.compose(conn, {"type": ev["type"], "payload": __import__("json").loads(ev["payload"])})
    titles = " ".join(m[1] for m in msgs)
    assert "still owed for 2026" in titles and "overdue" in titles
    assert len({m[0] for m in msgs}) >= 2                                               # the company user and an administrator
    assert "needs to buy" in msgs[0][2]


def test_cover_my_shortfall_from_the_page(app, db_path, make_user, login_as):
    import re
    c = connect(db_path)
    est, p = deficit_est(c)
    seller(c, "Page Seller", p["obligation_t"] + 5, 200.0)
    c.close()
    make_user("dw", est_id=est)
    co = login_as("dw")
    html = co.get("/compliance?year=2026").get_data(as_text=True)
    assert "Cheapest way to cover it" in html and "Page Seller" in html and "credits and surrender them" in html
    tok = re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)
    r = co.post("/compliance/cover", data={"year": 2026, "csrf_token": tok}, follow_redirects=True)
    t = r.get_data(as_text=True)
    assert "Bought %d credits" % p["obligation_t"] in t and "Carbon neutral" in t
    assert "Cheapest way to cover it" not in t
    ad = login_as("admin", "admin-pass-123")
    assert ad.post("/compliance/cover", data={"year": 2026, "csrf_token": tok}).status_code == 403


def test_cover_with_enough_credits_already_surrenders_only_what_is_owed(conn):
    est, p = deficit_est(conn)
    set_balance(conn, est, p["obligation_t"] + 6)
    r = K.cover(conn, est, 2026, "alice", INSIDE)
    assert r["bought_t"] == 0 and r["surrendered_t"] == p["obligation_t"] and r["remaining_t"] == 0
    assert C.balance(conn, est)["held"] == 6                                            # the extra six carry forward


def test_the_first_scan_sends_no_reminders_the_next_one_does(conn):
    est, p = deficit_est(conn)
    M.scan(conn, now=at(2027, 2, 2), rows=[])
    assert sent(conn) == []
    M.scan(conn, now=at(2027, 2, 3), rows=[])
    assert [e["milestone"] for e in sent(conn)] == ["overdue"]


def test_a_clock_outside_real_dates_does_not_break_the_monitor_helpers(conn):
    est, _ = deficit_est(conn)
    assert K.reminders_due(conn, D(1970, 1, 2)) == [] and 2000 <= K.focus_year(conn, est, D(1970, 1, 2)) <= 2200


# ------------------------------------------------------------------ penalties
def _closed_short(conn, name="Short Works"):
    est, p = deficit_est(conn, name)
    set_balance(conn, est, 0)
    K.close_year(conn, 2026, "admin", AFTER)
    pen = K.penalties(conn, est)
    assert len(pen) == 1
    return est, p, pen[0]


def test_a_non_compliant_close_creates_a_penalty_priced_off_the_market(conn):
    est, p, pen = _closed_short(conn)
    rate, _ = K.penalty_rate(conn)
    assert pen["shortfall_t"] == p["obligation_t"] and pen["status"] == "open"
    assert pen["rate"] == rate and pen["fee"] == round(p["obligation_t"] * rate, 2)
    assert K.close_year(conn, 2026, "admin", AFTER)["already"] >= 1 and len(K.penalties(conn, est)) == 1     # closing twice never doubles it


def test_penalty_rate_is_a_multiple_of_recent_trade_prices(conn):
    rate, src = K.penalty_rate(conn)
    rows = conn.execute("SELECT price_per_credit p, credit_amount q FROM Credit_Transaction WHERE status='Completed' ORDER BY transaction_id DESC LIMIT 50").fetchall()
    if rows:
        vwap = sum(r["p"] * r["q"] for r in rows) / sum(r["q"] for r in rows)
        assert rate == round(vwap * K.PENALTY_MULTIPLE, 2) and src == "recent trades"
    else:
        assert rate == round(K.PENALTY_FALLBACK_PRICE * K.PENALTY_MULTIPLE, 2)


def test_compliant_and_no_report_years_carry_no_penalty(conn):
    ok, p = deficit_est(conn, "Good Works")
    set_balance(conn, ok, p["obligation_t"])
    K.surrender(conn, ok, 2026, p["obligation_t"], "u", INSIDE)
    mk(conn, "Silent Works", 0)
    K.close_year(conn, 2026, "admin", AFTER)
    assert K.penalties(conn, ok) == []
    assert all(x["est_name"] != "Silent Works" for x in K.penalties(conn))


def test_an_open_penalty_suspends_selling_but_not_buying(conn):
    from app.services import auction as A, trading as T
    est, p, pen = _closed_short(conn)
    set_balance(conn, est, 5)
    assert T.sale_ban(conn, est) == 2026
    with pytest.raises(T.TradeError) as e:
        T.create_listing(conn, est, 1, 100)
    assert e.value.status == 403 and "suspended" in str(e.value)
    with pytest.raises(T.TradeError):
        A.create_auction(conn, est, 1, 100, 50, 2)
    assert T.place_bid(conn, est, 1, 10)                                    # buying stays open


def test_making_good_needs_the_full_amount_then_retires_it(conn):
    est, p, pen = _closed_short(conn)
    set_balance(conn, est, pen["shortfall_t"] - 1)
    with pytest.raises(K.ComplianceError, match="buy 1 more"):
        K.make_good(conn, pen["penalty_id"], est, "u")
    set_balance(conn, est, pen["shortfall_t"] + 3)
    rid = K.make_good(conn, pen["penalty_id"], est, "u")
    assert C.balance(conn, est)["held"] == 3 and rid
    after = K.penalties(conn, est)[0]
    assert after["made_good"] and after["status"] == "open"                # the fee is still open
    from app.services import trading as T
    assert T.sale_ban(conn, est) == 2026                                    # credits alone do not lift the suspension
    with pytest.raises(K.ComplianceError, match="already"):
        K.make_good(conn, pen["penalty_id"], est, "u")


def test_nobody_else_can_make_good_for_a_penalty(conn):
    est, p, pen = _closed_short(conn)
    other = mk(conn, "Other Works", 0)
    set_balance(conn, other, 500)
    with pytest.raises(K.ComplianceError, match="not found"):
        K.make_good(conn, pen["penalty_id"], other, "u")


def test_selling_reopens_only_when_credits_and_fee_are_both_cleared(conn):
    from app.services import trading as T
    est, p, pen = _closed_short(conn)
    set_balance(conn, est, pen["shortfall_t"] + 2)
    K.record_fee(conn, pen["penalty_id"], "admin", "paid by bank transfer ref 42")
    assert T.sale_ban(conn, est) == 2026                                    # fee alone is not enough
    with pytest.raises(K.ComplianceError, match="already"):
        K.record_fee(conn, pen["penalty_id"], "admin")
    K.make_good(conn, pen["penalty_id"], est, "u")
    assert T.sale_ban(conn, est) is None and K.penalties(conn, est)[0]["status"] == "settled"
    assert T.create_listing(conn, est, 1, 100)["id"]


def test_penalties_cannot_be_deleted(conn):
    est, p, pen = _closed_short(conn)
    with pytest.raises(Exception, match="never deleted"):
        conn.execute("DELETE FROM Compliance_Penalty WHERE penalty_id = ?", (pen["penalty_id"],))
        conn.commit()
    conn.rollback()


def test_penalty_pages_company_makes_good_admin_records_fee(app, db_path, make_user, login_as):
    import re
    c = connect(db_path)
    est, p, pen = _closed_short(c, "Page Works")
    set_balance(c, est, pen["shortfall_t"])
    c.close()
    make_user("pw", est_id=est)
    co = login_as("pw")
    html = co.get("/compliance?year=2026").get_data(as_text=True)
    assert "Selling is suspended" in html and "Surrender %d credits" % pen["shortfall_t"] in html
    tok = re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)
    t = co.post("/compliance/makegood", data={"year": 2026, "penalty_id": pen["penalty_id"], "csrf_token": tok}, follow_redirects=True).get_data(as_text=True)
    assert "missing credits were surrendered" in t and "Waiting for the administrator" in t
    assert co.post("/compliance/fee", data={"penalty_id": pen["penalty_id"], "csrf_token": tok}).status_code in (302, 403)
    ad = login_as("admin", "admin-pass-123")
    ah = ad.get("/compliance?year=2026").get_data(as_text=True)
    assert "Page Works" in ah and "Record fee cleared" in ah
    atok = re.search(r'name="csrf_token" value="([^"]+)"', ah).group(1)
    t = ad.post("/compliance/fee", data={"year": 2026, "penalty_id": pen["penalty_id"], "note": "ref 7", "csrf_token": atok}, follow_redirects=True).get_data(as_text=True)
    assert "Fee recorded as cleared" in t
    t = co.get("/compliance?year=2026").get_data(as_text=True)
    assert "Selling is suspended" not in t


# ------------------------------------------------------------------ JSON API
def test_compliance_api_company_flow(app, db_path, make_user, login_as):
    c = connect(db_path)
    est = mk(c, "Api Works", 100_000, year="2024")
    p = K.position(c, est, 2024, D(2024, 6, 1))
    seller(c, "Api Seller", p["obligation_t"] + 2, 150.0)
    c.close()
    make_user("apico", est_id=est)
    co = login_as("apico")
    r = co.get("/api/v1/compliance?year=2024").get_json()
    assert r["est_id"] == est and r["obligation_t"] == p["obligation_t"] and r["to_buy_t"] == p["obligation_t"]
    plan = co.get("/api/v1/compliance/plan?year=2024").get_json()
    assert plan["to_buy_t"] == p["obligation_t"] and plan["steps"][0]["seller"] == "Api Seller" and plan["uncovered_t"] == 0
    assert co.post("/api/v1/compliance/surrender", json={"year": 2024, "quantity": 1}).status_code == 400          # holds nothing yet
    cv = co.post("/api/v1/compliance/cover", json={"year": 2024})
    assert cv.status_code == 200 and cv.get_json()["position"]["status"] == "neutral" and cv.get_json()["bought_t"] == p["obligation_t"]
    assert co.get("/api/v1/compliance?year=2024&est_id=%d" % (est + 99)).status_code == 403                          # only its own
    assert co.post("/api/v1/compliance/close", json={"year": 2024}).status_code == 403
    assert co.get("/api/v1/compliance?year=1999").status_code == 400


def test_compliance_api_admin_closes_and_clears_fee(app, db_path, make_user, login_as):
    c = connect(db_path)
    est = mk(c, "Late Works", 100_000, year="2024")
    set_balance(c, est, 0)
    c.close()
    make_user("lateco", est_id=est)
    ad, co = login_as("admin", "admin-pass-123"), login_as("lateco")
    assert ad.get("/api/v1/compliance?year=2024").get_json()["establishments"]
    closed = ad.post("/api/v1/compliance/close", json={"year": 2024}).get_json()
    assert closed["non_compliant"] >= 1
    pens = co.get("/api/v1/compliance/penalties").get_json()["penalties"]
    assert len(pens) == 1 and pens[0]["status"] == "open" and pens[0]["year"] == 2024
    pid = pens[0]["penalty_id"]
    assert co.post("/api/v1/compliance/penalties/%d/fee" % pid, json={}).status_code == 403
    assert ad.post("/api/v1/compliance/penalties/%d/fee" % pid, json={"note": "ok"}).status_code == 200
    assert co.post("/api/v1/compliance/penalties/%d/make-good" % pid).status_code == 400                         # no credits to surrender
    assert co.post("/api/v1/compliance/penalties/%d/make-good" % (pid + 50)).status_code == 404
    assert ad.post("/api/v1/compliance/penalties/%d/make-good" % pid).status_code == 403


def test_compliance_api_needs_a_login_and_accepts_api_keys(app, db_path, make_user):
    from app.platform import apikeys
    assert app.test_client().get("/api/v1/compliance").status_code == 401
    c = connect(db_path)
    est = mk(c, "Key Works", 0)
    uid = make_user("keyco", est_id=est)
    user = c.execute("SELECT * FROM App_User WHERE user_id = ?", (uid,)).fetchone()
    key = apikeys.create(c, user, "ci", ["read"])["key"]
    c.close()
    cl = app.test_client()
    assert cl.get("/api/v1/compliance?year=2026", headers={"X-API-Key": key}).status_code == 200
    assert cl.post("/api/v1/compliance/cover", json={"year": 2026}, headers={"X-API-Key": key}).status_code == 403   # read-only key


# ------------------------------------------------------------------ the old cumulative views now read one year at a time
def _two_years(conn, name):
    est = mk(conn, name, 100_000, year="2025")                                     # a heavy 2025 ...
    conn.execute("INSERT INTO Activity_Data (est_id, source_id, quantity, period) VALUES (?, 3, ?, ?)", (est, 1_000, "2026"))   # ... and a light 2026
    EC.sync(conn, est)
    conn.commit()
    return est


def test_report_page_judges_the_latest_year_not_all_years_added_together(app, db_path, make_user, login_as):
    c = connect(db_path)
    est = _two_years(c, "Two Year Works")
    p25, p26 = K.position(c, est, 2025, INSIDE), K.position(c, est, 2026, INSIDE)
    c.close()
    assert p25["obligation_t"] > 0 and p26["obligation_t"] == 0
    make_user("tyco", est_id=est)
    html = login_as("tyco").get("/report").get_data(as_text=True)
    row = html[html.index("Two Year Works"):]
    row = row[:row.index("</tr>")]
    assert "2026" in row and "Surplus" in row and "Deficit" not in row


def test_outlook_and_risk_use_the_annual_allowance(conn):
    from app.ml.outlook import emission_outlook
    from app.services import risk
    est = _two_years(conn, "Outlook Works")
    r = [x for x in emission_outlook(conn) if x["est_id"] == est][0]
    av = K.annual_view(conn, est)
    assert r["actual_emission_kg"] == av["actual_kg"] and r["allowed_limit_kg"] == av["allowed_kg"]
    cumulative = conn.execute("SELECT actual_emission FROM Carbon_Report_View WHERE est_id = ?", (est,)).fetchone()[0]
    assert r["actual_emission_kg"] < cumulative                                    # 2026 alone, not 2025 + 2026
    assert any(x["est_id"] == est for x in risk.risk_overview(conn))


def test_audit_manifest_names_the_year_its_emission_figures_describe(conn):
    from app.platform import audit
    est = _two_years(conn, "Audit Works")
    m = audit.build_manifest(conn, est, "2026-01-01", "2026-12-31", [])
    assert m["emissions"]["year"] == K.annual_view(conn, est)["year"] and m["emissions"]["actual_emission_kg"] == K.annual_view(conn, est)["actual_kg"]


# ------------------------------------------------------------------ methodology page and factor import
def test_methodology_page_is_public_and_says_it_is_not_certified(app, db_path):
    r = app.test_client().get("/methodology")
    t = r.get_data(as_text=True)
    assert r.status_code == 200 and "It is not certified" in t and "illustrative defaults" in t and "rounded <em>up</em>" in t
    assert "30 days after 31 December" in t and "1.5 ×" in t


def test_factor_import_replaces_the_active_factor_keeps_the_old_one_and_records_the_source(conn):
    from app.services import factors
    old = conn.execute("SELECT f.factor_id, f.factor_value FROM Emission_Factor f JOIN Emission_Source s USING (source_id) WHERE LOWER(s.source_name) = 'electricity' AND f.is_active = 1").fetchone()
    rows = factors.parse_csv("source_name,factor_value,effective_year,version,source_ref,geography\nElectricity,0.716,2025,v20.0,CEA CO2 Baseline Database for the Indian Power Sector,India\n")
    out = factors.import_rows(conn, rows, "admin")
    assert out[0]["replaced"] == [old["factor_id"]]
    act = [f for f in factors.active_factors(conn) if f["source_name"].lower() == "electricity"]
    assert len(act) == 1 and act[0]["factor_value"] == 0.716 and act[0]["illustrative"] is False and act[0]["geography"] == "India"
    still = conn.execute("SELECT is_active FROM Emission_Factor WHERE factor_id = ?", (old["factor_id"],)).fetchone()
    assert still["is_active"] == 0


@pytest.mark.parametrize("csv_text,msg", [
    ("source_name,factor_value\nElectricity,1\n", "first row must be exactly"),
    ("source_name,factor_value,effective_year,version,source_ref,geography\nUnobtainium,1,2025,v1,Some publication,India\n", "unknown emission source"),
    ("source_name,factor_value,effective_year,version,source_ref,geography\nElectricity,-1,2025,v1,Some publication,India\n", "above 0"),
    ("source_name,factor_value,effective_year,version,source_ref,geography\nElectricity,0.7,2025,v1,x,India\n", "source_ref"),
    ("source_name,factor_value,effective_year,version,source_ref,geography\nElectricity,0.7,1800,v1,Some publication,India\n", "between 1990"),
])
def test_factor_import_rejects_bad_files_and_changes_nothing(conn, csv_text, msg):
    from app.services import factors
    before = conn.execute("SELECT COUNT(*) FROM Emission_Factor").fetchone()[0]
    with pytest.raises(factors.FactorError, match=msg):
        factors.import_rows(conn, factors.parse_csv(csv_text), "admin")
    assert conn.execute("SELECT COUNT(*) FROM Emission_Factor").fetchone()[0] == before


def test_a_bad_row_after_a_good_one_rolls_the_whole_import_back(conn):
    from app.services import factors
    before = conn.execute("SELECT COUNT(*) FROM Emission_Factor").fetchone()[0]
    csv_text = ("source_name,factor_value,effective_year,version,source_ref,geography\n"
                "Electricity,0.7,2025,v1,Some publication,India\nElectricity,0.8,2025,v1,Some publication,India\n")
    with pytest.raises(factors.FactorError, match="appears twice"):
        factors.import_rows(conn, factors.parse_csv(csv_text), "admin")
    assert conn.execute("SELECT COUNT(*) FROM Emission_Factor").fetchone()[0] == before


def test_new_activity_uses_the_imported_factor(conn):
    from app.services import factors
    factors.import_rows(conn, factors.parse_csv("source_name,factor_value,effective_year,version,source_ref,geography\nElectricity,2.0,2025,v1,Some publication,India\n"), "admin")
    est = mk(conn, "Imported Works", 1_000, baseline_kg=1_000_000)
    kg = conn.execute("SELECT SUM(kg_co2e) FROM Emission_Calc WHERE est_id = ? AND origin = 'legacy'", (est,)).fetchone()[0]
    assert kg == pytest.approx(2_000.0)
