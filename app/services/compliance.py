"""The annual neutrality cycle.

Every establishment has an annual allowance (its baseline reduced by the sector's reduction policy). For each calendar year:

    emissions  = scope 1 and 2 figures recorded for the year (rejected figures excluded)
    gap        = emissions - allowance
    deficit    -> an obligation of ceil(gap / 1000) whole credits, which must be SURRENDERED (retired) by the deadline,
                  using credits the company holds (bought on the market, or kept from earlier years)
    surplus    -> floor(-gap / 1000) credits it may have ISSUED (credits.py), sell, or keep: held credits never expire, so
                  whatever is not needed carries forward into the next year on its own

Closing a year (an administrator, after the deadline) writes one immutable statement per establishment: compliant, non-compliant
(obligation not covered), or no report (no figures at all, which does not escape the obligation). Units are whole tonnes of CO2e.
A year closed non-compliant carries a PENALTY: the missing credits must still be surrendered (make good) and a fee, set at a multiple of the
recent market price, must be cleared by an administrator. While either is open the establishment cannot offer credits for sale (it can still
buy, which is how it makes good). The fee is recorded here; collecting the money happens outside the platform.
"""
import datetime
import math
import os

from . import auction as A
from . import credits as C
from . import emission_calc as EC
from . import trading as T
from ..platform import events

GRACE_DAYS = 30                       # after 31 December, companies may still surrender for the year just ended
KG_PER_T = 1000.0
PENALTY_MULTIPLE = float(os.environ.get("CARBONX_PENALTY_MULTIPLE", "1.5"))     # fee per missing credit = multiple x recent market price
PENALTY_FALLBACK_PRICE = 1000.0                                                  # used only while nothing has traded yet


class ComplianceError(ValueError):
    pass


def deadline(year):
    return datetime.date(int(year), 12, 31) + datetime.timedelta(days=GRACE_DAYS)


def _today(today):
    if today is None:
        return datetime.datetime.now(datetime.timezone.utc).date()
    return today.date() if isinstance(today, datetime.datetime) else today


def _year(year):
    try:
        y = int(year)
    except (TypeError, ValueError):
        raise ComplianceError("year must be a number")
    if y < 2000 or y > 2200:
        raise ComplianceError("year must be between 2000 and 2200")
    return y


def source_rows(conn, est_id, year):
    """The figures that count for a year. A company may feed one year from either pipeline; legacy activity records are used when any
    exist, otherwise the operating-month records, so a year is never counted twice."""
    rows = conn.execute("SELECT calc_id, origin, kg_co2e, state FROM (" + EC._STATE_SQL + ") q "
                        "WHERE est_id = ? AND scope IN (1, 2) AND SUBSTR(period, 1, 4) = ? ORDER BY calc_id",
                        (est_id, str(_year(year)))).fetchall()
    origin = "legacy" if any(r["origin"] == "legacy" for r in rows) else "twin"
    return origin, [r for r in rows if r["origin"] == origin and r["state"] != "rejected"]


def allowance(conn, est_id):
    r = conn.execute("SELECT allowed_limit, baseline_emission_kg FROM Carbon_Report_View WHERE est_id = ?", (est_id,)).fetchone()
    if r is None:
        return 0.0, False
    return float(r["allowed_limit"] or 0.0), float(r["baseline_emission_kg"] or 0.0) > 0


def position(conn, est_id, year, today=None):
    """Where one establishment stands for one year. Read-only."""
    year, today = _year(year), _today(today)
    C._exists(conn, est_id)
    origin, rows = source_rows(conn, est_id, year)
    emissions = sum(float(r["kg_co2e"]) for r in rows)
    verified = sum(float(r["kg_co2e"]) for r in rows if r["state"] == "verified")
    allow, allow_set = allowance(conn, est_id)
    gap = emissions - allow
    obligation = int(math.ceil(gap / KG_PER_T - 1e-9)) if gap > 0 else 0
    surplus = int(math.floor(-gap / KG_PER_T + 1e-9)) if gap < 0 else 0
    surrendered = int(conn.execute("SELECT COALESCE(SUM(quantity), 0) FROM Compliance_Surrender WHERE est_id = ? AND year = ?", (est_id, year)).fetchone()[0])
    remaining = max(0, obligation - surrendered)
    free, held = C.free_units(conn, est_id), C.balance(conn, est_id)["held"]
    issued = int(conn.execute("SELECT COALESCE(SUM(quantity), 0) FROM Credit_Batch WHERE est_id = ? AND source = 'verified' AND vintage = ?", (est_id, year)).fetchone()[0])
    pending = int(conn.execute("SELECT COALESCE(SUM(quantity), 0) FROM Credit_Request WHERE est_id = ? AND status = 'pending' AND vintage = ?", (est_id, year)).fetchone()[0])
    st = conn.execute("SELECT * FROM Compliance_Statement WHERE est_id = ? AND year = ?", (est_id, year)).fetchone()
    due = deadline(year)
    if st is not None:
        status = st["status"]
    elif not rows and not allow_set:
        status = "no_baseline"
    elif not rows:
        status = "no_report" if today > due else "no_data"
    elif not allow_set:
        status = "no_baseline"
    elif remaining == 0:
        status = "neutral"
    else:
        status = "overdue" if today > due else "open"
    return {"est_id": est_id, "year": year, "origin": origin, "records": len(rows), "emissions_kg": emissions, "verified_kg": verified,
            "unverified_kg": max(0.0, emissions - verified), "verified_share": (verified / emissions) if emissions else 1.0,
            "allowance_kg": allow, "allowance_set": allow_set, "gap_kg": gap, "obligation_t": obligation, "surplus_t": surplus,
            "surrendered_t": surrendered, "remaining_t": remaining, "held_t": held, "free_t": free, "to_buy_t": max(0, remaining - free),
            "issued_t": issued, "pending_t": pending, "unissued_surplus_t": max(0, surplus - issued - pending),
            "deadline": due.isoformat(), "deadline_label": f"{due.day} {due:%b %Y}", "days_left": (due - today).days, "year_ended": today > datetime.date(year, 12, 31),
            "status": status, "closed": st is not None, "statement": dict(st) if st else None,
            "changed_since_close": bool(st is not None and abs(emissions - float(st["emissions_kg"])) > 1.0)}


def surrender(conn, est_id, year, quantity, actor, today=None):
    """Retire credits against a year's remaining obligation. Returns the retirement id. Commits."""
    year, today = _year(year), _today(today)
    try:
        quantity = int(quantity)
    except (TypeError, ValueError):
        raise ComplianceError("quantity must be a whole number of credits")
    if quantity <= 0:
        raise ComplianceError("quantity must be at least 1")
    if year > today.year:
        raise ComplianceError("a year can only be settled once it has begun")
    with C._Tx(conn):
        pos = position(conn, est_id, year, today)
        if pos["closed"]:
            raise ComplianceError(f"{year} is closed: its statement can no longer change")
        if not pos["allowance_set"]:
            raise ComplianceError("this establishment has no baseline, so no obligation can be calculated")
        if pos["remaining_t"] <= 0:
            raise ComplianceError(f"nothing left to surrender for {year}")
        if quantity > pos["remaining_t"]:
            raise ComplianceError(f"only {pos['remaining_t']} credits are still owed for {year}; {quantity} requested")
        name = conn.execute("SELECT est_name FROM Establishment WHERE est_id = ?", (est_id,)).fetchone()[0]
        try:
            rid = C.retire(conn, est_id, quantity, name, f"Compliance {year}: annual carbon-neutrality obligation", actor, nested=True)
        except C.CreditError as e:
            raise ComplianceError(str(e))
        conn.execute("INSERT INTO Compliance_Surrender (est_id, year, quantity, retirement_id, surrendered_by) VALUES (?,?,?,?,?)",
                     (est_id, year, quantity, rid, actor))
        return rid


def close_year(conn, year, actor, today=None):
    """Write the immutable statement of every establishment that was registered by then. Idempotent: existing statements are kept.
    Only after the deadline. Returns {'closed': n, 'compliant': n, 'non_compliant': n, 'no_report': n, 'no_baseline': n, 'already': n}."""
    year, today = _year(year), _today(today)
    if today <= deadline(year):
        raise ComplianceError(f"{year} can be closed after {deadline(year).isoformat()}")
    out = {"closed": 0, "compliant": 0, "non_compliant": 0, "no_report": 0, "no_baseline": 0, "already": 0}
    with C._Tx(conn):
        ids = [r[0] for r in conn.execute(
            "SELECT e.est_id FROM Establishment e LEFT JOIN Current_Baseline b ON b.est_id = e.est_id "
            "WHERE b.baseline_year IS NULL OR b.baseline_year <= ? ORDER BY e.est_id", (year,)).fetchall()]
        for eid in ids:
            p = position(conn, eid, year, today)
            if p["closed"]:
                out["already"] += 1
                continue
            if not p["allowance_set"]:
                status = "no_baseline"
            elif not p["records"]:
                status = "no_report"
            else:
                status = "compliant" if p["remaining_t"] == 0 else "non_compliant"
            conn.execute("INSERT INTO Compliance_Statement (est_id, year, emissions_kg, allowance_kg, obligation_t, surrendered_t, unmet_t, surplus_t, "
                         "carried_forward_t, verified_share, status, closed_by) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                         (eid, year, p["emissions_kg"], p["allowance_kg"], p["obligation_t"], p["surrendered_t"], p["remaining_t"], p["surplus_t"],
                          p["held_t"], p["verified_share"], status, actor))
            if status == "non_compliant":
                rate, _src = penalty_rate(conn)
                conn.execute("INSERT INTO Compliance_Penalty (est_id, year, shortfall_t, rate, fee) VALUES (?,?,?,?,?)",
                             (eid, year, p["remaining_t"], rate, round(p["remaining_t"] * rate, 2)))
                events.emit(conn, "compliance.penalty", {"est_id": eid, "year": year, "shortfall_t": p["remaining_t"], "fee": round(p["remaining_t"] * rate, 2)}, est_id=eid)
            events.emit(conn, "compliance.closed", {"est_id": eid, "year": year, "status": status, "unmet_t": p["remaining_t"], "carried_forward_t": p["held_t"]}, est_id=eid)
            out["closed"] += 1
            out[status] += 1
        return out


def penalty_rate(conn):
    """Fee per missing credit: PENALTY_MULTIPLE x the volume-weighted price of the last 50 completed trades (or of a fallback until something trades)."""
    rows = conn.execute("SELECT price_per_credit AS p, credit_amount AS q FROM Credit_Transaction WHERE status = 'Completed' ORDER BY transaction_id DESC LIMIT 50").fetchall()
    vol = sum(float(r["q"]) for r in rows)
    if vol > 0:
        return round(sum(float(r["p"]) * float(r["q"]) for r in rows) / vol * PENALTY_MULTIPLE, 2), "recent trades"
    return round(PENALTY_FALLBACK_PRICE * PENALTY_MULTIPLE, 2), "default price (nothing has traded yet)"


def _penalty_view(r):
    d = dict(r)
    d["made_good"] = d["makegood_at"] is not None
    d["fee_paid"] = d["fee_paid_at"] is not None
    d["status"] = "settled" if d["made_good"] and d["fee_paid"] else "open"
    return d


def penalties(conn, est_id=None, open_only=False):
    sql = "SELECT p.*, e.est_name FROM Compliance_Penalty p JOIN Establishment e ON e.est_id = p.est_id"
    args = ()
    if est_id is not None:
        sql, args = sql + " WHERE p.est_id = ?", (est_id,)
    out = [_penalty_view(r) for r in conn.execute(sql + " ORDER BY p.year DESC, p.penalty_id DESC", args).fetchall()]
    return [p for p in out if p["status"] == "open"] if open_only else out


def _penalty_row(conn, penalty_id):
    r = conn.execute("SELECT * FROM Compliance_Penalty WHERE penalty_id = ?", (penalty_id,)).fetchone()
    if r is None:
        raise ComplianceError("penalty not found")
    return r


def _maybe_settled(conn, penalty_id):
    p = _penalty_view(_penalty_row(conn, penalty_id))
    if p["status"] == "settled":
        events.emit(conn, "compliance.penalty_settled", {"est_id": p["est_id"], "year": p["year"]}, est_id=p["est_id"])


def make_good(conn, penalty_id, est_id, actor):
    """Surrender the credits a closed year was short by, in one retirement. Needs the full amount in free credits. Commits."""
    with C._Tx(conn):
        r = _penalty_row(conn, penalty_id)
        if r["est_id"] != est_id:
            raise ComplianceError("penalty not found")
        if r["makegood_at"] is not None:
            raise ComplianceError("these credits were already surrendered")
        name = conn.execute("SELECT est_name FROM Establishment WHERE est_id = ?", (est_id,)).fetchone()[0]
        free = C.free_units(conn, est_id)
        if free < r["shortfall_t"]:
            raise ComplianceError(f"{r['shortfall_t']} credits are needed and {free} are free; buy {r['shortfall_t'] - free} more first")
        try:
            rid = C.retire(conn, est_id, r["shortfall_t"], name, f"Penalty {r['year']}: make good the unmet carbon-neutrality obligation", actor, nested=True)
        except C.CreditError as e:
            raise ComplianceError(str(e))
        conn.execute("UPDATE Compliance_Penalty SET makegood_retirement_id = ?, makegood_at = CURRENT_TIMESTAMP WHERE penalty_id = ?", (rid, penalty_id))
        _maybe_settled(conn, penalty_id)
        return rid


def record_fee(conn, penalty_id, actor, note=""):
    """An administrator records that the fee was collected (or waived, in the note). Commits."""
    note = " ".join(str(note or "").split())[:200]
    with C._Tx(conn):
        r = _penalty_row(conn, penalty_id)
        if r["fee_paid_at"] is not None:
            raise ComplianceError("the fee is already recorded as cleared")
        conn.execute("UPDATE Compliance_Penalty SET fee_paid_at = CURRENT_TIMESTAMP, fee_paid_by = ?, fee_note = ? WHERE penalty_id = ?", (actor, note, penalty_id))
        _maybe_settled(conn, penalty_id)


def overview(conn, year, today=None):
    """One row per establishment, for the administrator's table, worst first."""
    rows = []
    for e in conn.execute("SELECT est_id, est_name FROM Establishment ORDER BY est_name").fetchall():
        p = position(conn, e["est_id"], year, today)
        rows.append(dict(p, est_name=e["est_name"]))
    order = {"overdue": 0, "non_compliant": 1, "no_report": 2, "open": 3, "no_baseline": 4, "no_data": 5, "neutral": 6, "compliant": 7}
    rows.sort(key=lambda r: (order.get(r["status"], 9), -r["remaining_t"], r["est_name"]))
    return rows


def statements(conn, est_id):
    return [dict(r) for r in conn.execute("SELECT * FROM Compliance_Statement WHERE est_id = ? ORDER BY year DESC", (est_id,)).fetchall()]


def years(conn, est_id=None, today=None):
    """Years worth showing: from the first year with figures to the current year, newest first."""
    first = conn.execute("SELECT MIN(SUBSTR(period, 1, 4)) FROM Emission_Calc" + (" WHERE est_id = ?" if est_id else ""), (est_id,) if est_id else ()).fetchone()[0]
    now = _today(today).year
    lo = int(first) if first and str(first).isdigit() else now
    return list(range(now, min(lo, now) - 1, -1))


def focus_year(conn, est_id, today=None):
    """The year that describes an establishment's standing now: the latest year (not in the future) that has figures, else this year."""
    now = max(2000, min(2200, _today(today).year))                  # a clock far outside real dates must not raise
    last = conn.execute("SELECT MAX(SUBSTR(period, 1, 4)) FROM Emission_Calc WHERE est_id = ? AND SUBSTR(period, 1, 4) <= ?", (est_id, str(now))).fetchone()[0]
    return int(last) if last and str(last).isdigit() else now


def annual_view(conn, est_id, today=None):
    """Emissions and allowance for the focus year in the units older code used (kg), plus the credit position. Replaces the cumulative figure."""
    year = focus_year(conn, est_id, today)
    p = position(conn, est_id, year, today)
    return {"year": year, "actual_kg": p["emissions_kg"], "allowed_kg": p["allowance_kg"], "records": p["records"], "position": p,
            "net_credits_t": p["surplus_t"] - p["obligation_t"]}


def cover_plan(conn, est_id, year, today=None, now=None):
    """The cheapest way to buy what a company is short of for a year, from open listings and running auctions (never its own).
    Greedy by unit price, which is optimal here because every credit is identical and offers can be part-filled."""
    pos = position(conn, est_id, year, today)
    need = pos["to_buy_t"]
    offers = []
    for r in conn.execute("SELECT l.listing_id, l.seller_est_id, l.remaining_credit, l.price_per_credit, e.est_name FROM Credit_Listing l "
                          "JOIN Establishment e ON e.est_id = l.seller_est_id WHERE l.status = 'Active' AND l.remaining_credit >= 1 AND l.seller_est_id <> ?", (est_id,)).fetchall():
        offers.append({"kind": "listing", "id": r["listing_id"], "seller": r["est_name"], "available": int(math.floor(r["remaining_credit"] + 1e-9)),
                       "price": float(r["price_per_credit"])})
    for a in A.active_auctions(conn, now):
        if a["seller_est_id"] != est_id and a["remaining_credit"] >= 1:
            offers.append({"kind": "auction", "id": a["auction_id"], "seller": a["est_name"], "available": int(math.floor(a["remaining_credit"] + 1e-9)),
                           "price": float(a["price_now"])})
    offers.sort(key=lambda o: (o["price"], o["kind"], o["id"]))
    steps, left = [], need
    for o in offers:
        if left <= 0:
            break
        q = min(left, o["available"])
        steps.append(dict(o, quantity=q, cost=round(q * o["price"], 2)))
        left -= q
    return {"year": int(year), "owed_t": pos["remaining_t"], "held_t": pos["free_t"], "to_buy_t": need, "steps": steps,
            "covered_t": need - left, "uncovered_t": left, "total_cost": round(sum(s["cost"] for s in steps), 2),
            "avg_price": round(sum(s["cost"] for s in steps) / (need - left), 2) if need - left else None}


def cover(conn, est_id, year, actor, today=None, now=None):
    """Buy the planned credits, then surrender as much as is owed. Each purchase is its own atomic trade, so if one fails the earlier
    ones stand; the result says exactly what was bought and surrendered."""
    year = _year(year)
    plan = cover_plan(conn, est_id, year, today, now)
    if plan["to_buy_t"] <= 0 and plan["owed_t"] <= 0:
        raise ComplianceError(f"nothing is owed for {year}")
    bought, spent, error = 0, 0.0, None
    for s in plan["steps"]:
        try:
            if s["kind"] == "listing":
                T.buy_from_listing(conn, s["id"], est_id, s["quantity"])
            else:
                A.buy_auction(conn, s["id"], est_id, s["quantity"], now)
        except (T.TradeError, ValueError) as e:
            conn.rollback()
            error = f"{s['kind']} {s['id']}: {e}"
            break
        bought += s["quantity"]
        spent += s["cost"]
    free = C.free_units(conn, est_id)
    pos = position(conn, est_id, year, today)
    surrendered = min(pos["remaining_t"], free)
    if surrendered > 0:
        surrender(conn, est_id, year, surrendered, actor, today)
    left = position(conn, est_id, year, today)["remaining_t"]
    return {"bought_t": bought, "spent": round(spent, 2), "surrendered_t": surrendered, "remaining_t": left, "error": error,
            "uncovered_t": plan["uncovered_t"]}


REMINDER_DAYS = (60, 30, 14, 7, 1)


def reminders_due(conn, today=None):
    """Companies that still owe credits for a year whose deadline is near or passed, with the most urgent milestone reached
    (60/30/14/7/1 days left, or 'overdue'). The caller remembers which milestones were sent."""
    today = _today(today)
    out = []
    for year in (today.year - 1, today.year):
        if not 2000 <= year <= 2200:
            continue
        left = (deadline(year) - today).days
        if left > REMINDER_DAYS[0]:
            continue
        milestone = "overdue" if left < 0 else min(d for d in REMINDER_DAYS if left <= d)
        for e in conn.execute("SELECT est_id FROM Establishment ORDER BY est_id").fetchall():
            p = position(conn, e["est_id"], year, today)
            if p["status"] in ("open", "overdue") and p["remaining_t"] > 0:
                out.append({"est_id": e["est_id"], "year": year, "milestone": milestone, "owed_t": p["remaining_t"], "held_t": p["free_t"], "days_left": left})
    return out
