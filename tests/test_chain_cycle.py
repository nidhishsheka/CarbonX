"""The worker-side cycle (announcements, tamper alarms), the Worker integration and the operator CLI."""
import json

import pytest
from tests.chain_helpers import grow, open_db, rewrite_history

from app.chain import anchoring as AN
from app.chain import cli
from app.chain import cycle as CY
from app.chain.backend import SimBackend
from app.platform import events as E
from app.platform import notify as N
from app.platform.runtime import Worker

CFG = AN.settings({"ANCHOR_CONFIRMATIONS": 1, "ANCHOR_MIN_BLOCKS": 5})
T0 = 1_000_000.0


@pytest.fixture
def conn(db_path):
    c = open_db(db_path)
    grow(c, 14)
    yield c
    c.close()


def of_type(conn, t):
    return [e for e in E.recent(conn, 200) if e["type"] == t]


# ------------------------------------------------------------------------------------------------ announcements and alarms
def test_a_confirmed_anchor_is_announced_exactly_once(conn):
    chain = SimBackend()
    r = CY.run(conn, chain, T0, CFG)
    assert r["anchor"]["action"] == "anchored" and r["announced"] == 1 and r["verdict"] == "ok" and r["adopted"] == 0
    (ev,) = of_type(conn, "ledger.anchored")
    assert ev["payload"]["head_block"] == 24 and ev["payload"]["record_count"] == 24 and ev["payload"]["chain_id"] == 31337 and ev["payload"]["anchor_id"] == 1
    assert CY.run(conn, chain, T0 + 1, CFG)["announced"] == 0 and len(of_type(conn, "ledger.anchored")) == 1


def test_an_anchor_that_confirms_later_is_announced_when_it_confirms(conn):
    chain = SimBackend(automine=False)
    cfg = AN.settings({"ANCHOR_CONFIRMATIONS": 1, "ANCHOR_MIN_BLOCKS": 5})
    assert CY.run(conn, chain, T0, cfg)["announced"] == 0 and of_type(conn, "ledger.anchored") == []
    chain.mine()
    assert CY.run(conn, chain, T0 + 1, cfg)["announced"] == 1


def test_tampering_raises_one_alarm_per_incident(conn):
    chain = SimBackend()
    CY.run(conn, chain, T0, CFG)
    assert of_type(conn, "ledger.anchor_mismatch") == []
    rewrite_history(conn, 15)
    r = CY.run(conn, chain, T0 + 10, CFG)
    assert r["verdict"] == "tampered" and r["alarm"] is True and r["anchor"]["action"] == "skip"           # nothing new to anchor, but the alarm still rings
    (ev,) = of_type(conn, "ledger.anchor_mismatch")
    assert (ev["payload"]["window_from"], ev["payload"]["window_to"]) == (0, 24) and "no longer hashes" in ev["payload"]["problems"][0]
    r = CY.run(conn, chain, T0 + 20, CFG)
    assert r["verdict"] == "tampered" and "alarm" not in r and len(of_type(conn, "ledger.anchor_mismatch")) == 1        # same incident: no repeat


def test_a_new_incident_with_a_different_window_alarms_again(conn):
    chain = SimBackend()
    CY.run(conn, chain, T0, CFG)
    grow(conn, 6)
    CY.run(conn, chain, T0 + 1, CFG)                                                                  # second anchor at 30
    rewrite_history(conn, 28)                                                                         # window [24, 30]
    assert CY.run(conn, chain, T0 + 2, CFG)["alarm"] is True
    rewrite_history(conn, 3)                                                                          # now the window widens to [0, 24]
    assert CY.run(conn, chain, T0 + 3, CFG)["alarm"] is True and len(of_type(conn, "ledger.anchor_mismatch")) == 2


def test_verify_can_be_skipped(conn):
    r = CY.run(conn, SimBackend(), T0, CFG, verify=False)
    assert "verdict" not in r and r["announced"] == 1


def test_an_unreachable_chain_is_reported_not_raised(conn):
    chain = SimBackend()
    chain.unreachable = True
    r = CY.run(conn, chain, T0, CFG)
    assert r["anchor"]["action"] == "unreachable" and "error" in r


def test_cycle_adopts_what_the_chain_already_holds(conn):
    chain = SimBackend()
    CY.run(conn, chain, T0, CFG)
    conn.execute("DELETE FROM Chain_Anchor")
    conn.commit()
    r = CY.run(conn, chain, T0 + 1, CFG)
    assert r["adopted"] == 1 and r["verdict"] == "ok" and r["announced"] == 1


def test_notifications_go_to_administrators_only(conn):
    ev_a = {"event_id": 1, "type": "ledger.anchored", "payload": {"anchor_id": 1, "head_block": 24, "record_count": 24, "root": "ab" * 32, "chain_id": 5}}
    ev_m = {"event_id": 2, "type": "ledger.anchor_mismatch", "payload": {"window_from": 12, "window_to": 24, "problems": ["x"]}}
    admins = {r[0] for r in conn.execute("SELECT user_id FROM App_User WHERE role = 'admin'")}
    for ev, needle in ((ev_a, "pinned on chain 5"), (ev_m, "blocks 13 to 24")):
        out = N.compose(conn, ev)
        assert out and {u for u, _, _ in out} == admins and needle in out[0][2]


def test_the_new_event_types_validate_their_payload(conn):
    with pytest.raises(E.EventError):
        E.emit(conn, "ledger.anchored", {"head_block": 1})
    with pytest.raises(E.EventError):
        E.emit(conn, "ledger.anchor_mismatch", {"window_from": 0})


# ------------------------------------------------------------------------------------------------ Worker
def test_worker_anchors_when_a_chain_is_configured(db_path):
    c = open_db(db_path)
    grow(c, 14)
    c.close()
    w = Worker(db_path, {"CHAIN_BACKEND": SimBackend(), "ANCHOR_CONFIRMATIONS": 1, "ANCHOR_MIN_BLOCKS": 5}, anchor_every=60, clock=lambda: T0)
    out = w.tick()
    assert out["anchoring"]["anchor"]["action"] == "anchored" and out["anchoring"]["verdict"] == "ok"


def test_worker_without_a_chain_does_nothing_about_anchoring(db_path, monkeypatch):
    for k in ("CARBONX_CHAIN_RPC", "CARBONX_CHAIN_CONTRACT"):
        monkeypatch.delenv(k, raising=False)
    out = Worker(db_path, {}, clock=lambda: T0).tick()
    assert "anchoring" not in out and "anchoring_error" not in out and "delivery" in out


def test_worker_throttles_the_anchoring_cycle(db_path):
    c = open_db(db_path)
    grow(c, 14)
    c.close()
    now = {"t": T0}
    w = Worker(db_path, {"CHAIN_BACKEND": SimBackend(), "ANCHOR_CONFIRMATIONS": 1, "ANCHOR_MIN_BLOCKS": 5}, anchor_every=60, clock=lambda: now["t"])
    assert "anchoring" in w.tick()
    now["t"] += 59
    assert "anchoring" not in w.tick()
    now["t"] += 1
    assert "anchoring" in w.tick()


def test_a_broken_chain_does_not_stop_the_other_jobs(db_path):
    class Broken:
        def info(self):
            raise RuntimeError("boom")
    out = Worker(db_path, {"CHAIN_BACKEND": Broken()}, clock=lambda: T0).tick()
    assert out["anchoring_error"].startswith("RuntimeError") and "delivery" in out and "monitor" in out


def test_worker_reports_an_unreachable_node(db_path):
    chain = SimBackend()
    chain.unreachable = True
    out = Worker(db_path, {"CHAIN_BACKEND": chain}, clock=lambda: T0).tick()
    assert out["anchoring"]["anchor"]["action"] == "unreachable" and "delivery" in out


def test_worker_cli_accepts_the_anchor_interval(db_path, capsys):
    from app.platform import worker
    assert worker.main(["--db", db_path, "--once", "--anchor-every", "5"]) == 0
    assert "delivery" in json.loads(capsys.readouterr().out)


# ------------------------------------------------------------------------------------------------ operator CLI
def run_cli(capsys, *argv):
    rc = cli.main(list(argv))
    out = capsys.readouterr()
    return rc, out.out, out.err


def test_cli_demo_shows_the_attack_being_caught(db_path, capsys):
    c = open_db(db_path)
    grow(c, 14)
    c.close()
    rc, out, _ = run_cli(capsys, "demo", "--db", db_path)
    assert rc == 0 and "ok=True" in out and "TAMPERED" in out and "Localised: the change is in blocks" in out and "invisible" in out


def test_cli_demo_refuses_tiny_ledgers(tmp_path, capsys):
    import seed
    p = str(tmp_path / "e.db")
    seed.build(p, demo=False, admin_user="admin", admin_password="admin-pass-123")
    rc, out, _ = run_cli(capsys, "demo", "--db", p)
    assert rc == 1 and "needs at least 6" in out


def test_cli_demo_leaves_the_real_database_untouched(db_path, capsys):
    c = open_db(db_path)
    head = c.execute("SELECT hash FROM Trade_Block ORDER BY block_id DESC LIMIT 1").fetchone()[0]
    c.close()
    run_cli(capsys, "demo", "--db", db_path)
    c = open_db(db_path)
    assert c.execute("SELECT hash FROM Trade_Block ORDER BY block_id DESC LIMIT 1").fetchone()[0] == head and c.execute("SELECT COUNT(*) FROM Chain_Anchor").fetchone()[0] == 0


def test_cli_status_anchor_with_the_simulated_chain(db_path, capsys):
    c = open_db(db_path)
    grow(c, 14)
    c.close()
    rc, out, _ = run_cli(capsys, "status", "--db", db_path, "--sim")
    st = json.loads(out)
    assert rc == 0 and st["ledger_head"] == 24 and st["anchors"] == 0 and st["kind"] == "sim"
    rc, out, _ = run_cli(capsys, "anchor", "--db", db_path, "--sim", "--force")
    assert rc == 0 and json.loads(out)["anchor"]["action"] == "anchored"


def test_cli_verify_flags_an_anchor_the_chain_does_not_have(db_path, capsys, monkeypatch):
    monkeypatch.setenv("CARBONX_ANCHOR_CONFIRMATIONS", "1")
    """Each --sim invocation is a fresh empty chain, so the row written by `anchor` has nothing behind it: exactly the 'vanished anchor' case."""
    c = open_db(db_path)
    grow(c, 14)
    c.close()
    run_cli(capsys, "anchor", "--db", db_path, "--sim", "--force")
    rc, out, _ = run_cli(capsys, "verify", "--db", db_path, "--sim")
    assert rc == 2 and json.loads(out)["verdict"] == "tampered"


def test_cli_error_paths(tmp_path, capsys, monkeypatch):
    for k in ("CARBONX_CHAIN_RPC", "CARBONX_CHAIN_CONTRACT"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(SystemExit) as e:
        cli.main(["status", "--db", str(tmp_path / "nope.db"), "--sim"])
    assert "database not found" in str(e.value)
    with pytest.raises(SystemExit) as e:
        cli.main(["demo", "--db", str(tmp_path / "nope.db")])
    assert "database not found" in str(e.value)
    with pytest.raises(SystemExit) as e:
        cli.main(["deploy"])
    assert "--rpc" in str(e.value)
    with pytest.raises(SystemExit) as e:
        cli.main(["check-proof", str(tmp_path / "missing.json")])
    assert "no chain configured" in str(e.value)
    bad = tmp_path / "p.json"
    bad.write_text("{not json")
    with pytest.raises(SystemExit) as e:
        cli.main(["check-proof", str(bad), "--sim"])
    assert "cannot read proof file" in str(e.value)


def test_cli_check_proof_with_the_simulated_chain(tmp_path, capsys):
    from app.chain import ledgertree
    chain = SimBackend()
    # a proof is only as good as the chain behind it: an empty simulated chain holds nothing
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"record": "1|a|b", "path": [], "root": "00" * 32, "head_block": 1, "head_hash": "00" * 32}))
    assert ledgertree.check_proof("1|a|b", [], "00" * 32) is False
    rc = cli.main(["check-proof", str(p), "--sim"])
    assert rc == 1 and "INVALID" in capsys.readouterr().out and chain.count() == 0


def test_cycle_does_not_force_by_default(conn):
    cfg = AN.settings({"ANCHOR_CONFIRMATIONS": 1, "ANCHOR_MIN_BLOCKS": 50})
    chain = SimBackend()
    assert CY.run(conn, chain, T0, cfg)["anchor"]["action"] == "skip" and chain.count() == 0
    assert CY.run(conn, chain, T0, cfg, force=True)["anchor"]["action"] == "anchored"


def test_cycle_survives_a_node_that_answers_reads_but_not_info(conn):
    class HalfDead(SimBackend):
        def info(self):
            from app.chain.backend import ChainError
            raise ChainError("info failed")
    r = CY.run(conn, HalfDead(), T0, CFG)
    assert r["anchor"]["action"] == "unreachable" and "info failed" in r["error"]


def test_the_alarm_carries_at_most_five_problems_of_at_most_200_characters(conn, monkeypatch):
    chain = SimBackend()
    CY.run(conn, chain, T0, CFG)
    long = [("x" * 500) + str(i) for i in range(9)]
    real = AN.verify
    monkeypatch.setattr(CY.anchoring, "verify", lambda *a, **k: {"verdict": "tampered", "tamper_window": [3, 9], "anchors": [{"ok": False, "problems": long, "head_block": 9, "anchor_id": 1}]})
    CY.run(conn, chain, T0 + 1, CFG)
    (ev,) = [e for e in E.recent(conn, 50) if e["type"] == "ledger.anchor_mismatch"]
    assert len(ev["payload"]["problems"]) == 5 and all(len(p) == 200 for p in ev["payload"]["problems"])
    assert real is not None
