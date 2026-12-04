"""Anchoring the credit-lifecycle history (issue, transfer, retire) on its own contract, the same way the trade ledger is anchored."""
import json

import pytest
from tests.chain_helpers import open_db

from app.chain import anchoring as AN
from app.chain import cycle as CY
from app.chain.backend import SimBackend
from app.chain.sources import CREDITS, LEDGER
from app.platform import events as E
from app.platform.runtime import Worker
from app.services import credits as C
from app.services import ledger

CFG = AN.settings({"ANCHOR_CONFIRMATIONS": 1, "ANCHOR_MIN_BLOCKS": 5})
T0 = 1_000_000.0


@pytest.fixture
def conn(db_path):
    c = open_db(db_path)
    est = [r[0] for r in c.execute("SELECT est_id FROM Credit_Wallet ORDER BY est_id LIMIT 2")]
    for _ in range(4):
        C.issue_unverified(c, est[0], 3, 2026, "simulated", "test")
        C.transfer(c, est[0], est[1], 1, "test", "t") if hasattr(C, "transfer") else None
    c.commit()
    assert c.execute("SELECT COUNT(*) FROM Credit_Event").fetchone()[0] >= 8
    yield c
    c.close()


def chain():
    return SimBackend(contract="0xCREDITCONTRACT")


def of_type(conn, t):
    return [e for e in E.recent(conn, 200) if e["type"] == t]


def rewrite_event(conn, event_id, actor="mallory"):
    """Change one event and recompute every later hash, so the registry's own verification still passes."""
    for t in ("credit_event_no_update", "credit_event_no_delete"):
        conn.execute(f"DROP TRIGGER IF EXISTS {t}")
    prev = conn.execute("SELECT hash FROM Credit_Event WHERE event_id = ?", (event_id - 1,)).fetchone()
    prev = prev[0] if prev else C.GENESIS
    for e in conn.execute("SELECT * FROM Credit_Event WHERE event_id >= ? ORDER BY event_id", (event_id,)).fetchall():
        who = actor if e["event_id"] == event_id else e["actor"]
        payload = ledger.canonical({"type": e["event_type"], "batch": e["batch_id"], "from": e["from_est"], "to": e["to_est"], "start": e["serial_start"],
                                    "end": e["serial_end"], "qty": e["quantity"], "actor": who, "ref": e["ref"], "ts": e["created_at"]})
        h = C._event_hash(prev, payload)
        conn.execute("UPDATE Credit_Event SET actor = ?, prev_hash = ?, hash = ? WHERE event_id = ?", (who, prev, h, e["event_id"]))
        prev = h
    conn.commit()


def test_credit_events_are_anchored_and_announced_once(conn):
    ch = chain()
    r = CY.run(conn, ch, T0, CFG, source=CREDITS)
    n = conn.execute("SELECT COUNT(*) FROM Credit_Event").fetchone()[0]
    assert r["anchor"]["action"] == "anchored" and r["announced"] == 1 and r["verdict"] == "ok"
    (ev,) = of_type(conn, "credits.anchored")
    assert ev["payload"]["head_block"] == n and ev["payload"]["record_count"] == n
    assert of_type(conn, "ledger.anchored") == []                                   # the trade ledger has its own events
    assert CY.run(conn, ch, T0 + 1, CFG, source=CREDITS)["announced"] == 0


def test_the_root_commits_to_the_events(conn):
    snap = CREDITS.snapshot(conn)
    ch = chain()
    CY.run(conn, ch, T0, CFG, source=CREDITS)
    assert ch.latest().root == snap["root"] and ch.latest().head_hash == snap["head_hash"]
    assert CREDITS.snapshot(conn)["root"] != LEDGER.snapshot(conn)["root"] if LEDGER.snapshot(conn) else True


def test_a_rewritten_credit_history_is_caught_even_though_the_registry_still_verifies(conn):
    ch = chain()
    CY.run(conn, ch, T0, CFG, source=CREDITS)
    rewrite_event(conn, 3)
    assert C.verify(conn)["ok"]                                                    # the hash chain was rebuilt, so on its own it looks fine
    r = CY.run(conn, ch, T0 + 10, CFG, source=CREDITS)
    assert r["verdict"] == "tampered" and r["alarm"] is True
    (ev,) = of_type(conn, "credits.anchor_mismatch")
    assert ev["payload"]["window_from"] == 0 and "no longer hashes" in ev["payload"]["problems"][0]
    assert "credit commitments" in ev["payload"]["problems"][0]
    assert CY.run(conn, ch, T0 + 20, CFG, source=CREDITS).get("alarm") is None      # one incident, one alarm


def test_a_broken_credit_registry_is_not_anchored(conn):
    for t in ("credit_event_no_update", "credit_event_no_delete"):
        conn.execute(f"DROP TRIGGER IF EXISTS {t}")
    conn.execute("UPDATE Credit_Event SET quantity = quantity + 1 WHERE event_id = 2")
    conn.commit()
    r = AN.anchor_now(conn, chain(), T0, CFG, source=CREDITS)
    assert r["action"] == "refused" and "credit commitments does not verify" in r["reason"]


def test_new_events_extend_the_anchor_and_the_two_chains_do_not_mix(conn):
    ch, lg = chain(), SimBackend()
    CY.run(conn, ch, T0, CFG, source=CREDITS)
    est = conn.execute("SELECT est_id FROM Credit_Wallet ORDER BY est_id LIMIT 1").fetchone()[0]
    for _ in range(6):
        C.issue_unverified(conn, est, 1, 2026, "simulated", "test")
    conn.commit()
    r = CY.run(conn, ch, T0 + 5, CFG, source=CREDITS)
    assert r["anchor"]["action"] == "anchored" and ch.count() == 2 and AN.verify(conn, ch, source=CREDITS)["verdict"] == "ok"
    assert lg.count() == 0 and AN.status(conn, ch, source=CREDITS)["unanchored_blocks"] == 0


def test_a_proof_for_one_credit_event_checks_against_the_chain(conn):
    ch = chain()
    CY.run(conn, ch, T0, CFG, source=CREDITS)
    p = AN.proof_for(conn, ch, 4, source=CREDITS)
    assert p["valid"] is True and AN.check_proof_on_chain(ch, p)
    p["record"] = p["record"].replace("|", "!", 1)
    assert AN.check_proof_on_chain(ch, p) is False


def test_the_worker_anchors_credits_only_when_a_credit_chain_is_configured(db_path, conn):
    w = Worker(db_path, {}, monitor_every=10**9, anchor_every=0)
    assert "anchoring_credits" not in w.tick()
    w = Worker(db_path, {}, monitor_every=10**9, anchor_every=0, credit_chain=chain())
    out = w.tick()
    assert out["anchoring_credits"]["anchor"]["action"] in ("anchored", "skip")


def test_credit_backend_is_a_separate_contract_in_the_config():
    assert AN.backend_from_config({}, {}, which="credits") is None
    sentinel = object()
    assert AN.backend_from_config({"CHAIN_CREDIT_BACKEND": sentinel}, {}, which="credits") is sentinel
    assert AN.backend_from_config({"CHAIN_CREDIT_BACKEND": sentinel}, {}) is None                      # does not leak into the ledger chain


# ------------------------------------------------------------------ web
def test_credit_anchor_api_and_page(db_path, conn, make_user):
    from app import create_app
    ch = chain()
    app = create_app({"DATABASE": db_path, "TESTING": True, "CSRF_ENABLED": False, "CHAIN_CREDIT_BACKEND": ch, "CLOCK": lambda: T0, "ANCHOR_CONFIRMATIONS": 1})
    make_user("adm2", role="admin")
    c = app.test_client()
    assert c.post("/login", data={"username": "adm2", "password": "password123"}).status_code == 302
    assert c.get("/api/v1/anchors/status").status_code == 404                                    # no ledger chain configured
    assert c.get("/api/v1/anchors/status?registry=credits").get_json()["unanchored_blocks"] > 0
    r = c.post("/api/v1/anchors/run", json={"registry": "credits", "force": True}).get_json()
    assert r["anchor"]["action"] == "anchored"
    assert c.get("/api/v1/anchors/verify?registry=credits").get_json()["verdict"] == "ok"
    p = c.get("/api/v1/anchors/proof?registry=credits&block_id=2").get_json()
    assert p["valid"] is True
    assert c.post("/api/v1/anchors/check?registry=credits", json=p).get_json()["valid"] is True
    page = c.get("/anchors").get_data(as_text=True)
    assert "Credit commitments" in page and "1 confirmed" in page
