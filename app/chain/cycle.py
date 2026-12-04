"""One anchoring cycle for the worker: anchor if due, announce new confirmations, verify against the chain, raise the alarm on change.

Events are emitted in the same transaction as the bookkeeping that prevents repeats (Monitor_State), so a crash can neither
lose nor duplicate an announcement. A tamper alarm is raised when the verdict CHANGES to tampered (or the window moves),
not on every cycle, so one incident is one alert.
"""
import json

from ..platform import events
from ..platform.monitor import _get, _set
from . import anchoring
from .backend import ChainError


def run(conn, backend, now, cfg=None, verify=True, force=False, source=None):
    cfg = cfg or anchoring.DEFAULTS
    source = source or anchoring.LEDGER
    out = {}
    try:
        out["adopted"] = anchoring.sync(conn, backend, now)
    except ChainError as e:
        return {"anchor": {"action": "unreachable", "reason": str(e)[:120]}, "error": str(e)[:120]}
    out["anchor"] = anchoring.anchor_now(conn, backend, now, cfg, force=force, source=source)
    try:
        chain_id, contract, _ = anchoring._key(backend)
    except ChainError as e:
        return {**out, "error": str(e)[:120]}
    if conn.in_transaction:
        conn.commit()
    conn.begin_write("anchor")
    try:
        announced = 0
        for r in conn.execute("SELECT * FROM Chain_Anchor WHERE chain_id=? AND contract=? AND status='confirmed' ORDER BY head_block", (chain_id, contract)).fetchall():
            if _get(conn, f"anchored:{r['anchor_id']}") is None:
                events.emit(conn, source.anchored_event, {"anchor_id": r["anchor_id"], "head_block": r["head_block"], "record_count": r["record_count"], "root": r["root"], "chain_id": chain_id}, now=now)
                _set(conn, f"anchored:{r['anchor_id']}", "1")
                announced += 1
        out["announced"] = announced
        if verify:
            v = anchoring.verify(conn, backend, source=source)
            out["verdict"] = v["verdict"]
            key = f"anchor_alarm:{chain_id}:{contract}"
            window = json.dumps(v["tamper_window"]) if v["verdict"] == "tampered" else None
            if window is not None and _get(conn, key) != window:
                first = next(a for a in v["anchors"] if not a["ok"])
                events.emit(conn, source.mismatch_event, {"window_from": v["tamper_window"][0], "window_to": v["tamper_window"][1], "problems": [p[:200] for p in first["problems"]][:5]}, now=now)
                out["alarm"] = True
            _set(conn, key, window if window is not None else "")
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    return out
