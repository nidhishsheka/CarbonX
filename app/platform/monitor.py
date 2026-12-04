"""Turns slow-moving state into events: risk band changes, new limit breaches, a ledger that stops verifying.

`scan(conn)` compares the current state with the last state it saw (Monitor_State) and emits an event only on a CHANGE.
The first scan only records a baseline, so enabling the monitor on an existing database does not announce every
establishment's current state as news. Emission happens in the same transaction as the state update, so a crash between
the two can neither lose nor repeat an event.
"""
import datetime
import json

from ..services import ledger
from ..services.risk import risk_overview
from ..services import compliance as K
from . import events

WORST_FIRST = ("Critical", "High", "Medium", "Low")


def _get(conn, key):
    r = conn.execute("SELECT value FROM Monitor_State WHERE key = ?", (key,)).fetchone()
    return None if r is None else r[0]


def _set(conn, key, value):
    conn.execute("INSERT INTO Monitor_State (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value))


def scan(conn, now=None, rows=None):
    """Returns {"baseline": bool, "emitted": n}. `rows` lets tests inject a risk overview."""
    rows = risk_overview(conn) if rows is None else rows
    baseline = _get(conn, "baselined") is None
    emitted = 0
    conn.begin_write("monitor")
    try:
        for r in rows:
            eid = r["est_id"]
            prev_band = _get(conn, f"band:{eid}")
            if not baseline and prev_band is not None and prev_band != r["band"]:
                events.emit(conn, "risk.band_changed", {"est_id": eid, "from_band": prev_band, "to_band": r["band"], "score": r["score"]}, est_id=eid, now=now)
                emitted += 1
            _set(conn, f"band:{eid}", r["band"])
        today = None if now is None else datetime.datetime.fromtimestamp(now, datetime.timezone.utc).date()   # `now` is epoch seconds, like the event bus
        for (eid,) in conn.execute("SELECT est_id FROM Establishment ORDER BY est_id").fetchall():
            av = K.annual_view(conn, eid, today)                                  # the focus year, not all years added together
            is_over = bool(av["allowed_kg"] and av["actual_kg"] > av["allowed_kg"])
            was = _get(conn, f"over:{eid}")
            if is_over and was == "0" and not baseline:
                events.emit(conn, "emission.over_limit", {"est_id": eid, "actual_kg": round(av["actual_kg"], 2), "allowed_kg": round(av["allowed_kg"], 2)}, est_id=eid, now=now)
                emitted += 1
            _set(conn, f"over:{eid}", "1" if is_over else "0")
        for d in ([] if baseline else K.reminders_due(conn, today)):              # deadline reminders, each milestone once (from the second scan on)
            ladder = list(K.REMINDER_DAYS) if d["milestone"] == "overdue" else [m for m in K.REMINDER_DAYS if m >= d["milestone"]]
            keys = [f"remind:{d['est_id']}:{d['year']}:{m}" for m in ladder] + ([f"remind:{d['est_id']}:{d['year']}:overdue"] if d["milestone"] == "overdue" else [])
            if _get(conn, keys[-1] if d["milestone"] == "overdue" else f"remind:{d['est_id']}:{d['year']}:{d['milestone']}") is None:
                events.emit(conn, "compliance.reminder", d, est_id=d["est_id"], now=now)
                emitted += 1
                for k in keys:
                    _set(conn, k, "1")
        v = ledger.verify_chain(conn)
        ok = "1" if v["ok"] else "0"
        if not baseline and _get(conn, "ledger_ok") == "1" and ok == "0":
            events.emit(conn, "ledger.verification_failed", {"problems": [str(p)[:200] for p in v.get("problems", [])][:5]}, now=now)
            emitted += 1
        _set(conn, "ledger_ok", ok)
        _set(conn, "baselined", "1")
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    return {"baseline": baseline, "emitted": emitted}
