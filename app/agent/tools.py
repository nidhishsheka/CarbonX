"""The agent's tools. This module is the whole of what the agent can do, and the only place permissions are decided.

Each tool declares who may call it:
  own     a company is pinned to ITS establishment (an est_id argument naming another one is a denial, not a quiet substitution);
          an admin must say which establishment
  public  any signed-in user (market-wide data the platform already shows everyone)
  admin   admins only
Arguments are validated against a small schema (unknown keys rejected, types and ranges enforced) before anything runs. Results are plain
data: text that came from the database is sanitised and length-capped, so a hostile establishment name stays a name.
Nothing here writes to the platform's business tables.
"""
import json
import math
import re
from dataclasses import dataclass, field
from typing import Callable

from ..services import auction as auction_svc
from ..services import ledger, market_ai
from ..services.anomaly import all_alerts
from ..services.jsonutil import clean
from ..services.risk import risk_overview
from ..market import anomaly as AN
from ..market import price as P
from ..market import recommend as RC
from . import rag

MAX_RESULT_CHARS = 6000


class ToolError(Exception):
    """A problem with the call itself (bad arguments, missing data). Reported back to the model/user."""


class Denied(ToolError):
    """The signed-in user may not do this."""


def sanitize(text, limit=80):
    s = re.sub(r"[\x00-\x1f\x7f<>`{}\[\]]", " ", str(text))
    return " ".join(s.split())[:limit]


@dataclass
class Tool:
    name: str
    description: str
    scope: str                                     # own | public | admin
    params: dict = field(default_factory=dict)     # name -> {type, required?, min?, max?, enum?, default?, description}
    fn: Callable = None

    def schema(self):
        props, req = {}, []
        for k, p in self.params.items():
            d = {"type": p["type"], "description": p.get("description", "")}
            for key in ("enum", "minimum", "maximum"):
                if key in p:
                    d[key] = p[key]
            props[k] = d
            if p.get("required"):
                req.append(k)
        return {"name": self.name, "description": self.description,
                "input_schema": {"type": "object", "properties": props, "required": req, "additionalProperties": False}}


def validate(tool, args):
    if not isinstance(args, dict):
        raise ToolError("arguments must be an object")
    extra = set(args) - set(tool.params)
    if extra:
        raise ToolError(f"unknown argument(s): {', '.join(sorted(extra))}")
    out = {}
    for name, p in tool.params.items():
        if name not in args or args[name] is None:
            if p.get("required"):
                raise ToolError(f"missing required argument '{name}'")
            if "default" in p:
                out[name] = p["default"]
            continue
        v = args[name]
        t = p["type"]
        if t == "integer":
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or int(v) != v:
                raise ToolError(f"'{name}' must be an integer")
            v = int(v)
        elif t == "number":
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ToolError(f"'{name}' must be a finite number")
            v = float(v)
        elif t == "string":
            if not isinstance(v, str):
                raise ToolError(f"'{name}' must be a string")
            v = v.strip()
            if len(v) > p.get("max_len", 300):
                raise ToolError(f"'{name}' is too long")
        if "enum" in p and v not in p["enum"]:
            raise ToolError(f"'{name}' must be one of {p['enum']}")
        if "minimum" in p and v < p["minimum"]:
            raise ToolError(f"'{name}' must be at least {p['minimum']}")
        if "maximum" in p and v > p["maximum"]:
            raise ToolError(f"'{name}' must be at most {p['maximum']}")
        out[name] = v
    return out


def resolve_est(principal, args):
    """The establishment this call is about. Companies cannot name anyone but themselves."""
    mine = principal.get("est_id")
    asked = args.get("est_id")
    if principal.get("role") == "admin":
        if asked is None:
            raise ToolError("est_id is required for administrators")
        return int(asked)
    if mine is None:
        raise Denied("your account is not linked to an establishment")
    if asked is not None and int(asked) != int(mine):
        raise Denied("you can only ask about your own establishment")
    return int(mine)


def _tape(conn):
    tape = market_ai.load_tape(conn)
    daily = market_ai.daily_from_tape(tape)
    return tape, daily


def _need_market(daily):
    if not market_ai._ok(daily):
        raise ToolError(f"not enough trading history for market models (need {market_ai.MIN_DAYS} days)")


# ------------------------------------------------------------------------------------------------ tool bodies
def t_get_wallet(conn, pr, a):
    e = resolve_est(pr, a)
    r = conn.execute("SELECT w.available_credit av, w.reserved_credit rs, e.est_name n FROM Credit_Wallet w JOIN Establishment e USING (est_id) WHERE est_id = ?", (e,)).fetchone()
    if not r:
        raise ToolError("no wallet for that establishment")
    return {"est_id": e, "name": sanitize(r["n"]), "available_credits": round(r["av"], 4), "reserved_credits": round(r["rs"], 4),
            "tradable_credits": round(max(0.0, r["av"] - r["rs"]), 4)}


def t_get_emission_status(conn, pr, a):
    e = resolve_est(pr, a)
    r = conn.execute("SELECT * FROM Carbon_Report_View WHERE est_id = ?", (e,)).fetchone()
    if not r:
        raise ToolError("establishment not found")
    from ..services import compliance
    av = compliance.annual_view(conn, e)
    p = av["position"]
    allowed, actual = (av["allowed_kg"], av["actual_kg"]) if av["records"] else (r["allowed_limit"], r["actual_emission"])
    return {"est_id": e, "name": sanitize(r["est_name"]), "sector": sanitize(r["sector"]), "activities_recorded": r["activity_count"], "year": av["year"],
            "actual_emission_kg": round(actual, 2), "allowed_limit_kg": round(allowed, 2),
            "limit_used_fraction": round(actual / allowed, 4) if allowed else None, "carbon_credit": float(av["net_credits_t"]),
            "over_limit": bool(allowed and actual > allowed), "credits_owed": p["obligation_t"], "credits_surrendered": p["surrendered_t"],
            "credits_still_owed": p["remaining_t"], "credits_held": p["free_t"], "compliance_status": p["status"], "deadline": p["deadline"]}


def t_get_risk_score(conn, pr, a):
    e = resolve_est(pr, a)
    rows = [r for r in risk_overview(conn) if r["est_id"] == e]
    if not rows:
        raise ToolError("establishment not found")
    r = rows[0]
    return {"est_id": e, "name": sanitize(r["est_name"]), "score": r["score"], "band": r["band"], "alerts": r["n_alerts"], "has_data": r["has_data"],
            "components": [{"name": c["name"], "points": c["points"], "max": c["max"], "detail": sanitize(c["detail"], 160)} for c in r["components"]]}


def t_get_portfolio(conn, pr, a):
    e = resolve_est(pr, a)
    tape, daily = _tape(conn)
    _need_market(daily)
    p = market_ai.portfolio(conn, e, tape, daily)
    if not p.get("available"):
        raise ToolError("no trades recorded for this establishment")
    return {k: p[k] for k in ("events", "opening_qty", "mark_price", "position", "avg_cost", "realized", "unrealized", "total_pnl") if k in p} | (
        {"risk_1d_95": p["risk"]} if "risk" in p else {}) | {"note": p["note"]}


def t_my_trades(conn, pr, a):
    e = resolve_est(pr, a)
    rows = conn.execute(
        """SELECT t.transaction_id id, t.credit_amount q, t.price_per_credit p, t.created_at at, t.buyer_est_id b, t.seller_est_id s,
                  bu.est_name bn, se.est_name sn
           FROM Credit_Transaction t JOIN Establishment bu ON bu.est_id = t.buyer_est_id JOIN Establishment se ON se.est_id = t.seller_est_id
           WHERE t.status = 'Completed' AND (t.buyer_est_id = ? OR t.seller_est_id = ?) ORDER BY t.created_at DESC, t.transaction_id DESC LIMIT ?""",
        (e, e, a["limit"])).fetchall()
    return {"est_id": e, "trades": [{"id": r["id"], "side": "buy" if r["b"] == e else "sell", "credits": round(r["q"], 4), "price": round(r["p"], 4),
                                     "date": str(r["at"])[:10], "counterparty": sanitize(r["sn"] if r["b"] == e else r["bn"])} for r in rows]}


def t_recommend_execution(conn, pr, a):
    resolve_est(pr, a)                                # the advice is generic, but only members with an establishment may ask
    _, daily = _tape(conn)
    _need_market(daily)
    r = RC.recommend(daily, a["quantity"], a["days_to_deadline"], a["side"], a["risk_aversion"], 0)
    if not r.get("available"):
        raise ToolError(r.get("message", "recommendation unavailable"))
    return {"side": a["side"], "quantity": a["quantity"], "days_to_deadline": a["days_to_deadline"], "action": r["action"],
            "current_price": round(r["current_price"], 4),
            "table": {k: {"expected_cost_per_credit": round(v["expected"] / a["quantity"], 4), "bad_case_per_credit": round(v["cvar95"] / a["quantity"], 4)} for k, v in r["table"].items()},
            "caveat": sanitize(r.get("caveat", ""), 300), "executed": False}


def t_market_snapshot(conn, pr, a):
    tape, daily = _tape(conn)
    _need_market(daily)
    f = P.forecast(daily)
    reg = market_ai.regimes(daily)
    last20 = tape.tail(20)
    return {"trades": int(len(tape)), "days": int(len(daily)), "last_date": str(daily.date.iloc[-1]), "last_price": round(float(f["current_price"]), 4),
            "vwap_last_20_trades": round(float((last20.qty * last20.price).sum() / last20.qty.sum()), 4),
            "forecast_method": f["method"], "expected_price_next_day": round(float(f["expected_price"]), 4),
            "range_low": round(float(f["interval_low"]), 4), "range_high": round(float(f["interval_high"]), 4),
            "daily_volatility": round(float(reg["daily_vol"]), 4), "regime": "turbulent" if reg["current"] else "calm",
            "note": "The forecast only claims drift if it beat a random walk out of sample; the regime label is a rough guide."}


def t_open_listings(conn, pr, a):
    rows = conn.execute(
        """SELECT l.listing_id id, e.est_name n, l.remaining_credit q, l.price_per_credit p FROM Credit_Listing l JOIN Establishment e ON e.est_id = l.seller_est_id
           WHERE l.status = 'Active' AND l.remaining_credit > 0 ORDER BY l.price_per_credit, l.listing_id LIMIT ?""", (a["limit"],)).fetchall()
    return {"listings": [{"id": r["id"], "seller": sanitize(r["n"]), "credits": round(r["q"], 4), "price": round(r["p"], 4)} for r in rows]}


def t_active_auctions(conn, pr, a):
    xs = auction_svc.active_auctions(conn)[: a["limit"]]
    return {"auctions": [{"id": x["auction_id"], "seller": sanitize(x["est_name"]), "credits_left": round(x["remaining_credit"], 4),
                          "price_now": round(x["price_now"], 4), "reserve": round(x["reserve_price"], 4), "minutes_left": x["minutes_left"]} for x in xs]}


def t_search_knowledge(conn, pr, a):
    hits = rag.index().search(a["query"], k=a["k"])
    return {"results": [{"source": h["source"], "title": sanitize(h["title"], 120), "text": h["text"], "score": h["score"]} for h in hits],
            "found": bool(hits)}


def t_top_anomalies(conn, pr, a):
    tape, _ = _tape(conn)
    if len(tape) < 200:
        raise ToolError("need at least 200 trades for screening")
    sc = AN.score_trades(tape, seed=0).reset_index(drop=True)
    t = tape.sort_values(["day", "trade_id"]).reset_index(drop=True)
    order = sc.ensemble.to_numpy().argsort()[::-1][: a["limit"]]
    return {"trades": [{"trade_id": int(t.trade_id[i]), "date": str(t.date[i]), "seller": int(t.seller[i]), "buyer": int(t.buyer[i]), "credits": round(float(t.qty[i]), 3),
                        "price": round(float(t.price[i]), 3), "score": round(float(sc.ensemble[i]), 3), "why": sanitize(sc.why[i] or "unusual overall", 160)} for i in order],
            "note": "An anomaly is an investigation signal, not proof of wrongdoing."}


def t_ledger_status(conn, pr, a):
    v = ledger.verify_chain(conn)
    return {"ok": bool(v["ok"]), "blocks": v["blocks"], "unledgered": v["unledgered"], "problems": [sanitize(p, 160) for p in v["problems"][:5]], "head": v["head"]}


def t_list_establishments(conn, pr, a):
    rows = conn.execute("SELECT est_id, est_name, sector FROM Carbon_Report_View ORDER BY est_name LIMIT ?", (a["limit"],)).fetchall()
    return {"establishments": [{"est_id": r["est_id"], "name": sanitize(r["est_name"]), "sector": sanitize(r["sector"])} for r in rows]}


def t_platform_risk(conn, pr, a):
    rows = risk_overview(conn)[: a["limit"]]
    return {"highest_risk": [{"est_id": r["est_id"], "name": sanitize(r["est_name"]), "score": r["score"], "band": r["band"], "alerts": r["n_alerts"]} for r in rows]}


_EST = {"est_id": {"type": "integer", "description": "Establishment id (administrators only; companies are pinned to their own)"}}
_LIM = lambda hi, d: {"limit": {"type": "integer", "minimum": 1, "maximum": hi, "default": d, "description": "Maximum rows"}}

TOOLS = {t.name: t for t in [
    Tool("get_wallet", "Credit wallet balances (available, reserved, tradable) of an establishment.", "own", dict(_EST), t_get_wallet),
    Tool("get_emission_status", "Actual emissions versus allowed limit and carbon credit for an establishment.", "own", dict(_EST), t_get_emission_status),
    Tool("get_risk_score", "Carbon risk score (0-100), band and its component breakdown for an establishment.", "own", dict(_EST), t_get_risk_score),
    Tool("get_portfolio", "FIFO position, average cost, realised/unrealised P&L and value-at-risk for an establishment.", "own", dict(_EST), t_get_portfolio),
    Tool("my_trades", "Recent completed trades of an establishment.", "own", {**_EST, **_LIM(20, 10)}, t_my_trades),
    Tool("recommend_execution", "Advice on buying/selling a quantity now, in instalments, or waiting until a deadline. Advice only; nothing is executed.", "own",
         {**_EST, "side": {"type": "string", "enum": ["buy", "sell"], "default": "buy"}, "quantity": {"type": "number", "required": True, "minimum": 0.01, "maximum": 1e9},
          "days_to_deadline": {"type": "integer", "minimum": 1, "maximum": 365, "default": 30}, "risk_aversion": {"type": "number", "minimum": 0, "maximum": 2, "default": 0.25}},
         t_recommend_execution),
    Tool("market_snapshot", "Latest carbon-credit price, volume-weighted price, next-day forecast range, volatility and regime.", "public", {}, t_market_snapshot),
    Tool("open_listings", "Cheapest active sell listings.", "public", _LIM(10, 5), t_open_listings),
    Tool("active_auctions", "Running Dutch auctions with their current clock price.", "public", _LIM(10, 5), t_active_auctions),
    Tool("search_knowledge", "Search the platform documentation (how scores, models, trading and auctions work and their limits).", "public",
         {"query": {"type": "string", "required": True, "max_len": 300}, "k": {"type": "integer", "minimum": 1, "maximum": 5, "default": 3}}, t_search_knowledge),
    Tool("top_anomalies", "Trades the market screen ranks as most unusual (investigation leads, not proof).", "admin", _LIM(15, 8), t_top_anomalies),
    Tool("ledger_status", "Verify the tamper-evident trade ledger.", "admin", {}, t_ledger_status),
    Tool("list_establishments", "Establishments (id, name, sector).", "admin", _LIM(100, 50), t_list_establishments),
    Tool("platform_risk", "Establishments with the highest carbon risk scores.", "admin", _LIM(10, 5), t_platform_risk),
]}


def allowed(principal, tool):
    if principal.get("role") not in ("admin", "company"):
        return False
    if tool.scope == "admin":
        return principal.get("role") == "admin"
    if tool.scope == "own":
        return principal.get("role") == "admin" or principal.get("est_id") is not None
    return principal.get("role") in ("admin", "company")


def visible_tools(principal):
    """What the model is shown: tools the user could never call are not even described to it."""
    return [t for t in TOOLS.values() if allowed(principal, t)]


def audit(conn, principal, kind, tool=None, args=None, status="ok", detail=None):
    conn.execute("INSERT INTO Agent_Audit (user_id, username, role, est_id, kind, tool, args_json, status, detail) VALUES (?,?,?,?,?,?,?,?,?)",
                 (principal.get("user_id"), principal.get("username"), principal.get("role"), principal.get("est_id"), kind, tool,
                  json.dumps(args, default=str, sort_keys=True)[:1000] if args is not None else None, status, (detail or "")[:300]))


def execute(conn, principal, name, args):
    """Run one tool call for this user. Never raises: returns {'ok': bool, 'status': ok|denied|error, 'data'|'error': ...}. Every call is audited."""
    tool = TOOLS.get(name)
    if tool is None:
        audit(conn, principal, "tool", str(name)[:60], args if isinstance(args, dict) else None, "error", "unknown tool")
        return {"ok": False, "status": "error", "error": f"unknown tool '{sanitize(name, 40)}'"}
    try:
        if not allowed(principal, tool):
            raise Denied(f"'{name}' is not available to your account")
        clean_args = validate(tool, args or {})
        data = clean(tool.fn(conn, principal, clean_args))
        text = json.dumps(data, allow_nan=False)
        if len(text) > MAX_RESULT_CHARS:
            raise ToolError("result too large; ask for fewer rows")
        audit(conn, principal, "tool", name, clean_args, "ok")
        return {"ok": True, "status": "ok", "tool": name, "data": data}
    except Denied as e:
        audit(conn, principal, "tool", name, args if isinstance(args, dict) else None, "denied", str(e))
        return {"ok": False, "status": "denied", "tool": name, "error": str(e)}
    except ToolError as e:
        audit(conn, principal, "tool", name, args if isinstance(args, dict) else None, "error", str(e))
        return {"ok": False, "status": "error", "tool": name, "error": str(e)}
    except Exception as e:                                       # a bug in a tool must not take the agent down or leak internals
        audit(conn, principal, "tool", name, args if isinstance(args, dict) else None, "error", f"internal: {type(e).__name__}")
        return {"ok": False, "status": "error", "tool": name, "error": "internal error while running this tool"}
