"""Offline planner: turns a question into tool calls and the results into an answer, with no language model.

It is deliberately plain: ordered keyword/regex rules. That makes it predictable, testable and free to run, and it is the fallback whenever
no model API key is configured. It never decides what the user is ALLOWED to do: it plans the call and the tool layer allows or denies it,
so asking about someone else's wallet produces an explicit denial rather than a silently different answer.
"""
import re

from . import tools as T

MAX_CALLS = 3
NUM = r"(\d+(?:[.,]\d+)?)"


def _has(q, *pats):
    return any(re.search(p, q) for p in pats)


def _est_ref(q, names):
    """An establishment the question points at: 'est 12', 'id 12', or a known name. Returns (est_id or None, matched_text)."""
    m = re.search(r"\b(?:est(?:ablishment)?|id|#)\s*#?(\d+)\b", q)
    if m:
        return int(m.group(1)), m.group(0)
    for est_id, name in sorted(names, key=lambda x: -len(x[1])):
        if name and name.lower() in q:
            return est_id, name
    return None, None


def _numbers(q):
    qty = re.search(NUM + r"\s*(?:credits?|tonnes?|units?)", q)
    days = re.search(NUM + r"\s*days?", q)
    risk = re.search(r"risk[- ]aversion\s*(?:of|=|is)?\s*" + NUM, q)
    return (float(qty.group(1).replace(",", "")) if qty else None, int(float(days.group(1))) if days else None,
            float(risk.group(1)) if risk else None)


def plan(question, principal, names=()):
    """-> list of (tool_name, args). Empty means 'nothing matched'; the caller falls back to documentation search."""
    q = " ".join(question.lower().split())
    est, _ = _est_ref(q, names)
    base = {"est_id": est} if est is not None else {}
    strong = _has(q, r"\bcalculat", r"\bexplain\b", r"\bwhy\b", r"\bhow (?:is|are|does|do|can)\b", r"\bworks?\b")
    weak = _has(q, r"\bwhat (?:is|are|does)\b", r"\bmeans?\b")
    cue = est is not None or _has(q, r"\b(?:my|our|me|mine|i)\b", r"\bcurrent(?:ly)?\b", r"\blatest\b", r"\bnow\b", r"\btoday\b", r"\bcheapest\b",
                                  r"\bhighest\b", r"\btop\b", r"\bany\b", r"\bshow\b", r"\blist\b", r"\bright now\b")
    howto = strong or (weak and not cue)          # a question ABOUT a concept goes to the documentation
    live_ok = not howto or (strong and cue and _has(q, r"\b(?:my|our)\b"))
    calls = []

    def add(name, args=None):
        if len(calls) < MAX_CALLS and name not in [c[0] for c in calls]:
            calls.append((name, args if args is not None else dict(base)))

    if _has(q, r"\bsuspicious\b", r"\banomal", r"\bwash trad", r"\bfraud", r"\bmanipulat") and live_ok:
        add("top_anomalies", {})
    if _has(q, r"\bledger\b", r"\btamper", r"\bhash chain", r"\bverify\b") and live_ok:
        add("ledger_status", {})
    if _has(q, r"\brisk(?:iest| score| band|y)\b", r"\bhighest[- ]risk\b", r"\bhighest risk\b") and _has(q, r"\bhighest\b", r"\briskiest\b", r"\bwhich (?:plants?|establishments?|companies)\b", r"\btop\b") and live_ok:
        add("platform_risk", {})
    elif _has(q, r"\brisk score\b", r"\brisk band\b", r"\bhow risky\b", r"\bmy risk\b") and live_ok:
        add("get_risk_score")
    if _has(q, r"\bwallet\b", r"\bbalance\b", r"\bhow many credits\b", r"\bcredits? (?:do )?i (?:have|hold|own)\b", r"\bholdings?\b", r"\btradable\b") and live_ok:
        add("get_wallet")
    if _has(q, r"\bemissions?\b", r"\ballowed limit\b", r"\bover (?:my |the )?limit\b", r"\blimit used\b", r"\bcompliance\b") and live_ok:
        add("get_emission_status")
    if _has(q, r"\bportfolio\b", r"\bp&l\b", r"\bpnl\b", r"\bprofit", r"\bloss(?:es)?\b", r"\bvalue[- ]at[- ]risk\b", r"\bvar\b", r"\bunrealised\b|\bunrealized\b", r"\bposition\b") and live_ok:
        add("get_portfolio")
    if _has(q, r"\b(?:my|our|recent|latest) trades\b", r"\btrade history\b", r"\bwhat did i (?:buy|sell)\b", r"\bpast trades\b"):
        add("my_trades", {**base, "limit": 10})
    if _has(q, r"\bshould i (?:buy|sell)\b", r"\bbuy now\b", r"\bwait\b.*\b(?:buy|sell)\b", r"\b(?:buy|sell)\b.*\bwait\b", r"\brecommend", r"\bwhen (?:should|to) (?:i )?(?:buy|sell)\b", r"\binstal+ments?\b"):
        qty, days, risk = _numbers(q)
        if qty is not None:
            args = {**base, "side": "sell" if re.search(r"\bsell\b", q) and not re.search(r"\bbuy\b", q) else "buy", "quantity": qty}
            if days is not None:
                args["days_to_deadline"] = days
            if risk is not None:
                args["risk_aversion"] = risk
            add("recommend_execution", args)
        else:
            return [("search_knowledge", {"query": "execution advice buy now instalments wait"}),
                    ("_need", {"what": "the amount of credits and the number of days until your deadline (for example, 'a hundred credits within thirty days')"})]
    if _has(q, r"\bprice\b", r"\bforecast\b", r"\bvolatil", r"\bmarket\b(?! intelligence)", r"\bregime\b", r"\bwhat(?:'s| is) (?:the )?(?:going )?rate\b") and live_ok:
        add("market_snapshot", {})
    if _has(q, r"\blistings?\b", r"\bfor sale\b", r"\bcheapest\b") and live_ok:
        add("open_listings", {})
    if _has(q, r"\bauctions?\b") and live_ok:
        add("active_auctions", {})
    if _has(q, r"\blist (?:all )?(?:the )?(?:establishments|plants|companies)\b", r"\bwho (?:are|is) (?:on|in) the platform\b"):
        add("list_establishments", {})
    if not calls:
        calls.append(("search_knowledge", {"query": question[:300]}))
    elif howto and len(calls) < MAX_CALLS:
        calls.append(("search_knowledge", {"query": question[:300]}))
    return calls


# ------------------------------------------------------------------------------------------------ composing answers
def money(x):
    return f"{x:,.2f}"


def _f_wallet(d):
    return (f"{d['name']} holds {money(d['available_credits'])} credits, of which {money(d['reserved_credits'])} are reserved in open listings or auctions, "
            f"leaving {money(d['tradable_credits'])} tradable.")


def _f_emission(d):
    if d["activities_recorded"] == 0:
        return f"{d['name']} has no recorded activities yet; its allowed limit is {money(d['allowed_limit_kg'])} kg CO2."
    used = f" ({d['limit_used_fraction'] * 100:.1f}% of the limit)" if d["limit_used_fraction"] is not None else ""
    status = "over" if d["over_limit"] else "within"
    return (f"In {d.get('year', 'the period')}, {d['name']} has emitted {money(d['actual_emission_kg'])} kg CO2 against an allowed limit of {money(d['allowed_limit_kg'])} kg{used}, "
            f"so it is {status} its limit; carbon credit {money(d['carbon_credit'])}.")


def _f_risk(d):
    top = sorted(d["components"], key=lambda c: -c["points"])[:2]
    parts = "; ".join(f"{c['name']} {c['points']:g}/{c['max']}" for c in top if c["points"] > 0)
    return (f"{d['name']} has a carbon risk score of {d['score']} ({d['band']}), with {d['alerts']} alert(s)" + (f". Largest components: {parts}." if parts else ".")
            + (" It has no recorded emissions, so the score reflects missing data." if not d["has_data"] else ""))


def _f_portfolio(d):
    s = (f"Position {money(d['position'])} credits at an average cost of {money(d['avg_cost'])} (FIFO); marked at {money(d['mark_price'])}. "
         f"Realised P&L {money(d['realized'])}, unrealised {money(d['unrealized'])}, total {money(d['total_pnl'])}.")
    if "risk_1d_95" in d:
        r = d["risk_1d_95"]
        s += f" One-day 95% value-at-risk is {money(r['var'])} and expected shortfall {money(r['es'])}."
    return s + " " + d["note"]


def _f_trades(d):
    if not d["trades"]:
        return "No completed trades for this establishment."
    return "Recent trades: " + "; ".join(f"#{t['id']} {t['side']} {money(t['credits'])} at {money(t['price'])} on {t['date']} with {t['counterparty']}" for t in d["trades"]) + "."


def _f_reco(d):
    t = d["table"]
    verb = d["action"].replace("_", " ")
    rows = "; ".join(f"{k.replace('_', ' ')}: expected {money(v['expected_cost_per_credit'])} per credit, bad case {money(v['bad_case_per_credit'])}" for k, v in t.items())
    return (f"For {money(d['quantity'])} credits to {d['side']} within {d['days_to_deadline']} days, the model's choice is: {verb} (current price {money(d['current_price'])}). "
            f"{rows}. {d['caveat']} This is advice only; nothing was executed.")


def _f_market(d):
    drift = "the forecast beat a random walk in testing" if d["forecast_method"] == "ridge" else "the forecast did not beat a random walk, so no drift is claimed"
    return (f"Latest price {money(d['last_price'])} on {d['last_date']}; volume-weighted over the last 20 trades {money(d['vwap_last_20_trades'])}. "
            f"Next-day expected {money(d['expected_price_next_day'])} (range {money(d['range_low'])} to {money(d['range_high'])}); {drift}. "
            f"Daily volatility {d['daily_volatility'] * 100:.1f}%, regime {d['regime']}.")


def _f_listings(d):
    if not d["listings"]:
        return "There are no active sell listings."
    return "Cheapest listings: " + "; ".join(f"#{x['id']} {x['seller']} {money(x['credits'])} credits at {money(x['price'])}" for x in d["listings"]) + "."


def _f_auctions(d):
    if not d["auctions"]:
        return "No Dutch auctions are running."
    return "Running auctions: " + "; ".join(f"#{x['id']} {x['seller']} {money(x['credits_left'])} credits, now {money(x['price_now'])} (reserve {money(x['reserve'])}, {x['minutes_left']:g} min left)" for x in d["auctions"]) + "."


def _f_anoms(d):
    return ("Most unusual trades (leads to investigate, not proof): "
            + "; ".join(f"#{t['trade_id']} on {t['date']} seller {t['seller']} to buyer {t['buyer']}, {money(t['credits'])} at {money(t['price'])}, score {t['score']:.2f} ({t['why']})" for t in d["trades"]) + ".")


def _f_ledger(d):
    return (f"The ledger verifies: {d['blocks']} blocks, none unledgered." if d["ok"] and not d["unledgered"] else
            f"The ledger FAILED verification ({len(d['problems'])} problem(s)): " + "; ".join(d["problems"]))


def _f_estabs(d):
    return "Establishments: " + "; ".join(f"{e['est_id']} {e['name']} ({e['sector']})" for e in d["establishments"][:30]) + "."


def _f_platform_risk(d):
    return "Highest carbon risk: " + "; ".join(f"{r['name']} (id {r['est_id']}) {r['score']} {r['band']}, {r['alerts']} alert(s)" for r in d["highest_risk"]) + "."


def _f_knowledge(d):
    if not d["found"]:
        return "The platform documentation doesn't cover that, and none of my tools can answer it."
    top = d["results"][0]
    text = top["text"]
    cut = re.split(r"(?<=[.!?])\s+", text)
    return f"From the documentation ({top['title']}): " + " ".join(cut[:3])


FORMAT = {"get_wallet": _f_wallet, "get_emission_status": _f_emission, "get_risk_score": _f_risk, "get_portfolio": _f_portfolio, "my_trades": _f_trades,
          "recommend_execution": _f_reco, "market_snapshot": _f_market, "open_listings": _f_listings, "active_auctions": _f_auctions,
          "top_anomalies": _f_anoms, "ledger_status": _f_ledger, "list_establishments": _f_estabs, "platform_risk": _f_platform_risk,
          "search_knowledge": _f_knowledge}


def compose(results):
    """results: list of tool-execute dicts (plus {'need': ...} placeholders) -> answer text."""
    parts = []
    for r in results:
        if r.get("need"):
            parts.append(f"I need a bit more to answer that: {r['need']}.")
        elif r["status"] == "denied":
            parts.append(f"I can't do that: {r['error']}.")
        elif r["status"] == "error":
            parts.append(f"I couldn't get that: {r['error']}.")
        elif r["tool"] == "search_knowledge":
            parts.append(_f_knowledge(r["data"]))
        else:
            parts.append(FORMAT[r["tool"]](r["data"]))
    return " ".join(parts) if parts else "I'm not sure how to answer that."
