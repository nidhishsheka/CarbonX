"""Answer templates, limits and validation boundaries (found by mutation testing)."""
import pytest

from app.agent import agent as A
from app.agent import planner as P
from app.agent import tools as T
from tests.agent_fixtures import adb, conn, est_named, me, other, admin   # noqa: F401, E501


def ok(tool, data):
    return {"ok": True, "status": "ok", "tool": tool, "data": data}


def say(tool, data):
    return P.FORMAT[tool](data)


EMI = {"name": "Acme", "activities_recorded": 3, "actual_emission_kg": 1500.5, "allowed_limit_kg": 1000.0, "limit_used_fraction": 1.512, "over_limit": True, "carbon_credit": -0.5}


def test_emission_templates():
    assert "151.2% of the limit" in say("get_emission_status", EMI) and "is over its limit" in say("get_emission_status", EMI)
    s = say("get_emission_status", dict(EMI, over_limit=False, limit_used_fraction=None))
    assert "within its limit" in s and "%" not in s
    z = say("get_emission_status", dict(EMI, activities_recorded=0))
    assert "no recorded activities" in z and "1,000.00 kg" in z and "emitted" not in z


def test_risk_template_components_and_missing_data():
    comps = [{"name": "a", "points": 5, "max": 10}, {"name": "b", "points": 0, "max": 10}, {"name": "c", "points": 9, "max": 20}, {"name": "d", "points": 7, "max": 10}]
    s = say("get_risk_score", {"name": "Acme", "score": 40, "band": "high", "alerts": 2, "components": comps, "has_data": False})
    assert "c 9/20; d 7/10" in s and "a 5" not in s and "missing data" in s and "2 alert(s)" in s
    s = say("get_risk_score", {"name": "Acme", "score": 0, "band": "low", "alerts": 0, "components": [{"name": "b", "points": 0, "max": 10}], "has_data": True})
    assert s.endswith("0 alert(s).") and "Largest" not in s and "missing" not in s


def test_portfolio_template_with_and_without_var():
    d = {"position": 10, "avg_cost": 5, "mark_price": 6, "realized": 1, "unrealized": 2, "total_pnl": 3, "note": "NOTE."}
    assert "value-at-risk" not in say("get_portfolio", d) and say("get_portfolio", d).endswith("NOTE.")
    assert "value-at-risk is 7.00 and expected shortfall 9.00" in say("get_portfolio", dict(d, risk_1d_95={"var": 7, "es": 9}))


def test_trades_listings_auctions_templates():
    assert say("my_trades", {"trades": []}) == "No completed trades for this establishment."
    t = {"id": 4, "side": "buy", "credits": 2, "price": 3, "date": "2026-01-02", "counterparty": "X"}
    assert say("my_trades", {"trades": [t, dict(t, id=5)]}) == "Recent trades: #4 buy 2.00 at 3.00 on 2026-01-02 with X; #5 buy 2.00 at 3.00 on 2026-01-02 with X."
    assert say("open_listings", {"listings": []}) == "There are no active sell listings."
    assert say("open_listings", {"listings": [{"id": 1, "seller": "S", "credits": 2, "price": 3}]}) == "Cheapest listings: #1 S 2.00 credits at 3.00."
    assert say("active_auctions", {"auctions": []}) == "No Dutch auctions are running."
    a = {"id": 1, "seller": "S", "credits_left": 2, "price_now": 3, "reserve": 1, "minutes_left": 12.5}
    assert say("active_auctions", {"auctions": [a, dict(a, id=2)]}) == "Running auctions: #1 S 2.00 credits, now 3.00 (reserve 1.00, 12.5 min left); #2 S 2.00 credits, now 3.00 (reserve 1.00, 12.5 min left)."


def test_market_template_both_forecast_claims():
    d = {"forecast_method": "ridge", "last_price": 10, "last_date": "2026-01-01", "vwap_last_20_trades": 9, "expected_price_next_day": 11, "range_low": 8, "range_high": 12,
         "daily_volatility": 0.034, "regime": "calm"}
    assert "beat a random walk in testing" in say("market_snapshot", d) and "3.4%" in say("market_snapshot", d)
    assert "did not beat" in say("market_snapshot", dict(d, forecast_method="random_walk"))


def test_anomaly_ledger_estab_platform_templates():
    t = {"trade_id": 9, "date": "d", "seller": "S", "buyer": "B", "credits": 2, "price": 3, "score": 0.5, "why": "w"}
    assert say("top_anomalies", {"trades": [t, dict(t, trade_id=10)]}) == "Most unusual trades (leads to investigate, not proof): #9 on d seller S to buyer B, 2.00 at 3.00, score 0.50 (w); #10 on d seller S to buyer B, 2.00 at 3.00, score 0.50 (w)."
    assert say("ledger_status", {"ok": True, "unledgered": 0, "blocks": 12, "problems": []}) == "The ledger verifies: 12 blocks, none unledgered."
    bad = say("ledger_status", {"ok": False, "unledgered": 0, "blocks": 12, "problems": ["p1", "p2"]})
    assert bad == "The ledger FAILED verification (2 problem(s)): p1; p2"
    assert "FAILED" in say("ledger_status", {"ok": True, "unledgered": 2, "blocks": 12, "problems": ["x"]})
    assert "FAILED" in say("ledger_status", {"ok": False, "unledgered": 2, "blocks": 12, "problems": ["x"]})
    es = [{"est_id": i, "name": f"N{i}", "sector": "s"} for i in range(40)]
    s = say("list_establishments", {"establishments": es})
    assert s.count("(s)") == 30 and s.startswith("Establishments: 0 N0 (s); 1 N1 (s)")
    assert say("platform_risk", {"highest_risk": [{"name": "A", "est_id": 1, "score": 80, "band": "high", "alerts": 2}, {"name": "B", "est_id": 2, "score": 70, "band": "high", "alerts": 1}]}) == "Highest carbon risk: A (id 1) 80 high, 2 alert(s); B (id 2) 70 high, 1 alert(s)."


def test_knowledge_template_keeps_three_sentences():
    d = {"found": True, "results": [{"title": "T", "text": "One. Two. Three. Four."}]}
    assert say("search_knowledge", d) == "From the documentation (T): One. Two. Three."
    assert "doesn't cover" in say("search_knowledge", {"found": False, "results": []})


def test_planner_limits_and_query_truncation():
    q = "what is a dutch auction " + "x" * 400
    c = P.plan(q, {"role": "company", "est_id": 1}, [])
    assert c[0][0] == "search_knowledge" and len(c[0][1]["query"]) == 300
    many = "how many credits do I have, my emissions, my risk score, my portfolio, my trades, market price, listings, auctions, how does a dutch auction work"
    assert len(P.plan(many, {"role": "company", "est_id": 1}, [])) <= P.MAX_CALLS
    assert P.MAX_CALLS == 3


# ------------------------------------------------------------------------------------------------ limits written out
def test_limits_are_the_documented_numbers():
    assert (A.MAX_QUESTION, A.MAX_STEPS, A.MAX_CALLS_TOTAL, A.HOURLY_LIMIT, T.MAX_RESULT_CHARS) == (500, 6, 8, 30, 6000)


def test_no_rate_limit_without_a_user_id(conn):
    assert A._rate_limited(conn, {"user_id": None, "role": "admin"}) is False


def test_refusals_count_as_grounded(conn, me):
    for q in ("", "x" * 600):
        r = A.run(conn, me, q)
        assert r["grounded"] is True and r["ungrounded"] == [] and r["sources"] == []


def test_ungrounded_warning_lists_at_most_five():
    r = A._finish(None.__class__ and _NullConn(), {}, "q", "Values 11 12 13 14 15 16 17 18.", [], [], "offline")
    assert r["answer"].count("1") >= 5 and "11, 12, 13, 14, 15." in r["answer"] and "16" not in r["answer"].split("Warning")[1]


class _NullConn:
    pass


def test_only_first_doc_hit_is_cited():
    res = [{"status": "ok", "tool": "search_knowledge", "data": {"results": [{"source": "a.md", "title": "A"}, {"source": "b.md", "title": "B"}]}},
           {"status": "ok", "tool": "get_wallet", "data": {}}, {"status": "ok", "tool": "get_wallet", "data": {}}, {"status": "denied", "tool": "get_risk_score"}]
    assert A._sources(res) == [{"kind": "doc", "name": "a.md - A"}, {"kind": "tool", "name": "get_wallet"}]


# ------------------------------------------------------------------------------------------------ validation boundaries
def tool_with(**p):
    return T.Tool("t", "d", "public", {k: v for k, v in p.items()}, lambda *a: {})


def test_string_length_and_numeric_bounds_are_inclusive():
    t = tool_with(s={"type": "string", "max_len": 5}, n={"type": "number", "minimum": 1.0, "maximum": 3.0}, i={"type": "integer", "minimum": 1, "maximum": 3})
    assert T.validate(t, {"s": "abcde", "n": 1.0, "i": 3}) == {"s": "abcde", "n": 1.0, "i": 3}
    for bad in ({"s": "abcdef"}, {"n": 0.99}, {"n": 3.01}, {"i": 0}, {"i": 4}):
        with pytest.raises(T.ToolError):
            T.validate(t, bad)
    assert T.validate(t, {"n": 3.0, "i": 1}) == {"n": 3.0, "i": 1}
    d = tool_with(s={"type": "string"})
    assert T.validate(d, {"s": "x" * 300}) and pytest.raises(T.ToolError, T.validate, d, {"s": "x" * 301})


def test_result_size_cap_is_enforced(conn, admin, monkeypatch):
    monkeypatch.setattr(T, "MAX_RESULT_CHARS", 50)
    r = T.execute(conn, admin, "list_establishments", {})
    assert r["status"] == "error" and "too large" in r["error"]


def test_over_limit_flag_uses_strict_comparison(conn, admin):
    rows = conn.execute("SELECT est_id, actual_emission, allowed_limit FROM Carbon_Report_View").fetchall()
    for r in rows[:25]:
        d = T.execute(conn, admin, "get_emission_status", {"est_id": r["est_id"]})["data"]
        assert d["over_limit"] == bool(r["allowed_limit"] and r["actual_emission"] > r["allowed_limit"])


# ------------------------------------------------------------------------------------------------ planner execution-advice arguments
def args_for(q):
    return dict(P.plan(q, {"role": "company", "est_id": 1}, []))["recommend_execution"]


def test_execution_advice_arguments_are_extracted():
    a = args_for("Should I sell 200 credits within 20 days?")
    assert a["side"] == "sell" and a["quantity"] == 200 and a["days_to_deadline"] == 20 and "risk_aversion" not in a
    assert args_for("Should I buy 200 credits within 20 days?")["side"] == "buy"
    assert args_for("should I buy or sell 200 credits")["side"] == "buy"                         # ambiguous -> buy, never silently sell
    assert "days_to_deadline" not in args_for("Should I buy 200 credits?")


def test_missing_quantity_asks_instead_of_guessing():
    out = P.plan("Should I buy now or wait?", {"role": "company", "est_id": 1}, [])
    assert [n for n, _ in out] == ["search_knowledge", "_need"]
