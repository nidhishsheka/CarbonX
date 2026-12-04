"""Webhook delivery, the monitor and the worker."""
import json

import pytest

from app import create_app
from app.db import connect
from app.platform import events as E
from app.platform import monitor as M
from app.platform import notify as N
from app.platform import runtime as RT
from app.platform import worker as W

NOW = 1_800_000_000.0
PUBLIC = lambda host, port, type=None: [(2, 1, 6, "", ("93.184.216.34", port))]       # noqa: E731


@pytest.fixture
def conn(db_path):
    create_app({"DATABASE": db_path, "TESTING": True})
    c = connect(db_path)
    yield c
    c.close()


class Receiver:
    """A fake endpoint that records requests and answers with scripted statuses per URL."""
    def __init__(self, statuses=None):
        self.calls, self.statuses = [], statuses or {}

    def __call__(self, url, headers, body, **kw):
        self.calls.append((url, headers, body))
        s = self.statuses.get(url, 200)
        if isinstance(s, Exception):
            raise s
        return s


def hook(conn, est, url="https://hooks.example.com/a", events="*"):
    return N.create_webhook(conn, est, url, events, resolver=PUBLIC)


def trade_event(conn, a=1, b=2, **kw):
    p = {"transaction_id": 5, "seller_est_id": a, "buyer_est_id": b, "credits": 3.0, "price": 9.5}
    p.update(kw)
    eid = E.emit(conn, "trade.executed", p, now=NOW)
    conn.commit()
    return E._event(conn.execute("SELECT * FROM Event_Outbox WHERE event_id = ?", (eid,)).fetchone())


# ------------------------------------------------------------------------------------------------ signatures
def test_signature_roundtrip_and_every_way_to_break_it():
    body = b'{"a":1}'
    sig = N.sign("whsec_x", 1_000, body)
    assert sig.startswith("v1=") and len(sig) == 3 + 64
    assert N.verify_signature("whsec_x", "1000", body, sig, now=1_000)
    assert not N.verify_signature("whsec_y", "1000", body, sig, now=1_000)                    # wrong secret
    assert not N.verify_signature("whsec_x", "1000", body + b" ", sig, now=1_000)             # altered body
    assert not N.verify_signature("whsec_x", "1001", body, sig, now=1_001)                    # altered timestamp
    assert not N.verify_signature("whsec_x", "1000", body, sig[:-1] + "0", now=1_000)
    assert not N.verify_signature("whsec_x", "1000", body, "v1=" + "0" * 64, now=1_000)
    assert not N.verify_signature("whsec_x", "abc", body, sig, now=1_000)
    assert not N.verify_signature("whsec_x", None, body, sig, now=1_000)
    assert not N.verify_signature("whsec_x", "1000", "text", sig, now=1_000)
    assert not N.verify_signature("whsec_x", "1000", body, None, now=1_000)


def test_replay_window_is_exact():
    sig = N.sign("s", 1_000, b"x")
    assert N.verify_signature("s", 1_000, b"x", sig, now=1_000 + 300) and N.verify_signature("s", 1_000, b"x", sig, now=1_000 - 300)
    assert not N.verify_signature("s", 1_000, b"x", sig, now=1_000 + 301) and not N.verify_signature("s", 1_000, b"x", sig, now=1_000 - 301)
    assert N.verify_signature("s", 1_000, b"x", sig, now=1_500, tolerance=500) and not N.verify_signature("s", 1_000, b"x", sig, now=1_501, tolerance=500)


def test_signature_matches_an_independent_computation():
    import hashlib, hmac
    assert N.sign("k", 42, b"body") == "v1=" + hmac.new(b"k", b"42.body", hashlib.sha256).hexdigest()


# ------------------------------------------------------------------------------------------------ management
def test_create_webhook_returns_the_secret_once_and_lists_without_it(conn):
    made = hook(conn, 1, events=["trade.executed", "trade.executed"])
    assert made["secret"].startswith("whsec_") and len(made["secret"]) > 40 and made["events"] == ["trade.executed"]
    listed = N.list_webhooks(conn, 1)
    assert len(listed) == 1 and made["secret"] not in json.dumps(listed) and "secret" not in listed[0]
    assert N.list_webhooks(conn, 2) == []


@pytest.mark.parametrize("events", [["nope"], [], 5, ["trade.executed", "x"], {"a": 1}])
def test_bad_event_lists_are_rejected(conn, events):
    with pytest.raises(N.WebhookError):
        N.create_webhook(conn, 1, "https://hooks.example.com/a", events, resolver=PUBLIC)


def test_event_list_shortcuts(conn):
    assert hook(conn, 1, events="*")["events"] == ["*"] and hook(conn, 1, events=None)["events"] == ["*"] and hook(conn, 1, events="trade.executed,risk.band_changed")["events"] == ["trade.executed", "risk.band_changed"]


def test_private_url_cannot_be_registered(conn):
    with pytest.raises(N.WebhookError):
        N.create_webhook(conn, 1, "https://hooks.example.com/a", "*", resolver=lambda *a, **k: [(2, 1, 6, "", ("10.0.0.1", 443))])
    assert N.list_webhooks(conn, 1) == []


def test_webhook_count_limit_and_delete_is_tenant_scoped(conn):
    ids = [hook(conn, 1, f"https://h{i}.example.com/")["sub_id"] for i in range(N.MAX_WEBHOOKS_PER_EST)]
    with pytest.raises(N.WebhookError, match="at most"):
        hook(conn, 1, "https://more.example.com/")
    assert hook(conn, 2)
    with pytest.raises(N.WebhookError):
        N.delete_webhook(conn, 2, ids[0])                           # another establishment's webhook
    N.delete_webhook(conn, 1, ids[0])
    assert hook(conn, 1, "https://more.example.com/")
    with pytest.raises(N.WebhookError):
        N.delete_webhook(conn, 1, ids[0])


# ------------------------------------------------------------------------------------------------ delivery
def test_delivery_headers_body_and_signature(conn):
    made = hook(conn, 1)
    rx = Receiver()
    ev = trade_event(conn)
    N.make_webhook_handler(rx, now=lambda: NOW)(conn, ev)
    (url, h, body), = rx.calls
    assert url == "https://hooks.example.com/a" and h["X-CarbonX-Event"] == "trade.executed" and h["X-CarbonX-Delivery"] == ev["uid"] and h["Content-Type"] == "application/json"
    assert N.verify_signature(made["secret"], h["X-CarbonX-Timestamp"], body, h["X-CarbonX-Signature"], now=NOW)
    doc = json.loads(body)
    assert doc["uid"] == ev["uid"] and doc["type"] == "trade.executed" and doc["payload"]["transaction_id"] == 5 and set(doc) == {"uid", "type", "created_at", "payload"}


def test_each_endpoint_signs_with_its_own_secret(conn):
    a, b = hook(conn, 1, "https://a.example.com/"), hook(conn, 2, "https://b.example.com/")
    rx = Receiver()
    N.make_webhook_handler(rx, now=lambda: NOW)(conn, trade_event(conn))
    by = {u: (h, body) for u, h, body in rx.calls}
    assert N.verify_signature(a["secret"], by["https://a.example.com/"][0]["X-CarbonX-Timestamp"], by["https://a.example.com/"][1], by["https://a.example.com/"][0]["X-CarbonX-Signature"], now=NOW)
    assert not N.verify_signature(a["secret"], by["https://b.example.com/"][0]["X-CarbonX-Timestamp"], by["https://b.example.com/"][1], by["https://b.example.com/"][0]["X-CarbonX-Signature"], now=NOW)


def test_tenant_isolation_a_hook_only_sees_its_own_events(conn):
    hook(conn, 3, "https://third.example.com/")
    rx = Receiver()
    N.make_webhook_handler(rx)(conn, trade_event(conn, 1, 2))
    assert rx.calls == []
    hook(conn, 1, "https://first.example.com/")
    N.make_webhook_handler(rx)(conn, trade_event(conn, 1, 2))
    assert [c[0] for c in rx.calls] == ["https://first.example.com/"]


def test_event_type_filter_and_inactive_hooks(conn):
    hook(conn, 1, "https://only-risk.example.com/", events=["risk.band_changed"])
    h2 = hook(conn, 1, "https://off.example.com/")
    conn.execute("UPDATE Webhook_Sub SET active = 0 WHERE sub_id = ?", (h2["sub_id"],))
    conn.commit()
    hook(conn, 1, "https://all.example.com/")
    rx = Receiver()
    N.make_webhook_handler(rx)(conn, trade_event(conn))
    assert [c[0] for c in rx.calls] == ["https://all.example.com/"]


def test_events_without_parties_are_not_sent_anywhere(conn):
    hook(conn, 1)
    rx = Receiver()
    eid = E.emit(conn, "ledger.verification_failed", {"problems": []}, now=NOW)
    conn.commit()
    N.make_webhook_handler(rx)(conn, E._event(conn.execute("SELECT * FROM Event_Outbox WHERE event_id = ?", (eid,)).fetchone()))
    assert rx.calls == []


@pytest.mark.parametrize("status", [301, 302, 400, 404, 429, 500, 503, 199, 100])
def test_non_2xx_is_a_failure(conn, status):
    hook(conn, 1)
    rx = Receiver({"https://hooks.example.com/a": status})
    with pytest.raises(N.WebhookError, match="sub"):
        N.make_webhook_handler(rx)(conn, trade_event(conn))
    assert N.list_webhooks(conn, 1)[0]["failures"] == 1


@pytest.mark.parametrize("status", [200, 201, 202, 204, 299])
def test_any_2xx_succeeds_and_resets_failures(conn, status):
    hook(conn, 1)
    conn.execute("UPDATE Webhook_Sub SET failures = 7")
    conn.commit()
    N.make_webhook_handler(Receiver({"https://hooks.example.com/a": status}))(conn, trade_event(conn))
    assert N.list_webhooks(conn, 1)[0]["failures"] == 0


def test_a_raising_sender_is_a_failure_not_a_crash(conn):
    hook(conn, 1)
    with pytest.raises(N.WebhookError):
        N.make_webhook_handler(Receiver({"https://hooks.example.com/a": OSError("refused")}))(conn, trade_event(conn))


def test_retry_only_reaches_endpoints_that_have_not_succeeded(conn):
    hook(conn, 1, "https://good.example.com/")
    hook(conn, 2, "https://flaky.example.com/")
    rx = Receiver({"https://flaky.example.com/": 500})
    handler = N.make_webhook_handler(rx)
    ev = trade_event(conn)
    with pytest.raises(N.WebhookError):
        handler(conn, ev)
    rx.statuses.clear()
    rx.calls.clear()
    handler(conn, ev)
    assert [c[0] for c in rx.calls] == ["https://flaky.example.com/"]                     # the good endpoint is not sent the event twice
    rx.calls.clear()
    handler(conn, ev)
    assert rx.calls == []


def test_endpoint_is_disabled_after_repeated_failures(conn):
    sub = hook(conn, 1)
    handler = N.make_webhook_handler(Receiver({"https://hooks.example.com/a": 500}))
    for i in range(N.AUTO_DISABLE_AFTER):
        with pytest.raises(N.WebhookError):
            handler(conn, trade_event(conn, transaction_id=100 + i))
        active = N.list_webhooks(conn, 1)[0]["active"]
        assert active == (i + 1 < N.AUTO_DISABLE_AFTER)


def test_full_path_through_the_dispatcher_retry_then_dead_letter(conn):
    hook(conn, 1)
    rx = Receiver({"https://hooks.example.com/a": 500})
    d = E.Dispatcher()
    d.subscribe("webhooks", N.make_webhook_handler(rx), transactional=False, max_attempts=2, from_start=True)
    trade_event(conn)
    t = NOW
    d.run_once(conn, now=t)
    d.run_once(conn, now=t + 100)
    assert E.status(conn)["dead_letters"] == 1 and len(rx.calls) == 2 and d.lag(conn, "webhooks") == 0


# ------------------------------------------------------------------------------------------------ monitor
def rows(**bands):
    return [{"est_id": int(k[1:]), "band": v, "score": {"Low": 10, "Medium": 40, "High": 70, "Critical": 90}[v]} for k, v in bands.items()]


def events_of(conn, type_):
    return [e for e in E.recent(conn, 100) if e["type"] == type_]


@pytest.fixture(autouse=True)
def _no_deadline_reminders():
    """These tests count the monitor's change events exactly; deadline reminders have their own tests (test_compliance.py).
    Its own MonkeyPatch, so a test calling the `monkeypatch` fixture's undo() does not bring the reminders back."""
    mp = pytest.MonkeyPatch()
    mp.setattr(M.K, "reminders_due", lambda conn, today=None: [])
    yield
    mp.undo()


def test_first_scan_only_records_a_baseline(conn):
    r = M.scan(conn, now=NOW, rows=rows(e1="High", e2="Low"))
    assert r == {"baseline": True, "emitted": 0} and events_of(conn, "risk.band_changed") == []
    assert M.scan(conn, now=NOW, rows=rows(e1="High", e2="Low")) == {"baseline": False, "emitted": 0}


def test_band_changes_are_announced_once(conn):
    M.scan(conn, now=NOW, rows=rows(e1="Low", e2="Low"))
    assert M.scan(conn, now=NOW, rows=rows(e1="High", e2="Low"))["emitted"] == 1
    assert M.scan(conn, now=NOW, rows=rows(e1="High", e2="Low"))["emitted"] == 0
    (ev,) = events_of(conn, "risk.band_changed")
    assert ev["payload"] == {"est_id": 1, "from_band": "Low", "to_band": "High", "score": 70} and ev["parties"] == [1]
    assert M.scan(conn, now=NOW, rows=rows(e1="Medium", e2="Critical"))["emitted"] == 2


def test_new_establishment_after_baseline_is_not_a_change(conn):
    M.scan(conn, now=NOW, rows=rows(e1="Low"))
    assert M.scan(conn, now=NOW, rows=rows(e1="Low", e9="Critical"))["emitted"] == 0


def test_over_limit_fires_on_the_transition_only(conn, monkeypatch):
    est = conn.execute("SELECT est_id FROM Carbon_Report_View LIMIT 1").fetchone()[0]
    conn.execute("DELETE FROM Monitor_State"); conn.commit()
    M.scan(conn, now=NOW, rows=[])                                                   # baseline
    conn.execute("UPDATE Monitor_State SET value = '0' WHERE key = ?", (f"over:{est}",)); conn.commit()
    # this establishment is now over its annual allowance for the year in focus
    monkeypatch.setattr(M.K, "annual_view", lambda c, e, today=None: {"actual_kg": 150.0 if e == est else 0.0, "allowed_kg": 100.0 if e == est else 0.0})
    assert M.scan(conn, now=NOW, rows=[])["emitted"] == 1
    assert M.scan(conn, now=NOW, rows=[])["emitted"] == 0                             # still over: no repeat
    (ev,) = events_of(conn, "emission.over_limit")
    assert ev["payload"] == {"est_id": est, "actual_kg": 150.0, "allowed_kg": 100.0}


def test_ledger_failure_is_announced_once(conn, monkeypatch):
    M.scan(conn, now=NOW, rows=[])
    monkeypatch.setattr(M.ledger, "verify_chain", lambda c: {"ok": False, "problems": ["block 4 hash mismatch"] * 9})
    assert M.scan(conn, now=NOW, rows=[])["emitted"] == 1
    assert M.scan(conn, now=NOW, rows=[])["emitted"] == 0
    (ev,) = events_of(conn, "ledger.verification_failed")
    assert len(ev["payload"]["problems"]) == 5                                        # capped
    monkeypatch.undo()
    assert M.scan(conn, now=NOW, rows=[])["emitted"] == 0


def test_scan_is_atomic_when_something_fails(conn, monkeypatch):
    M.scan(conn, now=NOW, rows=rows(e1="Low"))
    monkeypatch.setattr(M.ledger, "verify_chain", lambda c: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        M.scan(conn, now=NOW, rows=rows(e1="High"))
    assert events_of(conn, "risk.band_changed") == []
    monkeypatch.undo()
    assert M.scan(conn, now=NOW, rows=rows(e1="High"))["emitted"] == 1                # the change was not lost


# ------------------------------------------------------------------------------------------------ worker
class Clock:
    def __init__(self, t=NOW):
        self.t = t

    def __call__(self):
        return self.t


def test_worker_tick_delivers_and_runs_monitor_on_schedule(db_path, conn, monkeypatch):
    seen = []
    monkeypatch.setattr(RT.monitor, "scan", lambda c, now=None: seen.append(now) or {"baseline": False, "emitted": 0})
    clock = Clock()
    w = RT.Worker(db_path, monitor_every=300, clock=clock)
    w.tick(); assert len(seen) == 1
    clock.t += 100; w.tick(); assert len(seen) == 1
    clock.t += 200; w.tick(); assert len(seen) == 2


def test_worker_isolates_failures_between_jobs(db_path, conn, monkeypatch):
    got = []
    d = E.Dispatcher()
    d.subscribe("x", lambda c, ev: got.append(ev["event_id"]), from_start=True)
    monkeypatch.setattr(RT.auction, "expire_due", lambda c: (_ for _ in ()).throw(RuntimeError("a")))
    monkeypatch.setattr(RT.monitor, "scan", lambda c, now=None: (_ for _ in ()).throw(RuntimeError("m")))
    trade_event(conn)
    out = RT.Worker(db_path, dispatcher=d, clock=Clock()).tick()
    assert out["expired_auctions_error"] == "RuntimeError" and "monitor_error" in out and out["delivery"]["x"]["delivered"] == 1 and len(got) == 1


def test_worker_housekeeping_runs_hourly(db_path, conn, monkeypatch):
    monkeypatch.setattr(RT.monitor, "scan", lambda c, now=None: {})
    clock = Clock()
    w = RT.Worker(db_path, clock=clock)
    assert "purged_buckets" in w.tick()
    clock.t += 3599
    assert "purged_buckets" not in w.tick()
    clock.t += 2
    assert "purged_buckets" in w.tick()


def test_worker_run_loop_stops(db_path, monkeypatch):
    n = {"t": 0}
    monkeypatch.setattr(RT.Worker, "tick", lambda self: n.__setitem__("t", n["t"] + 1))
    monkeypatch.setattr(RT.time, "sleep", lambda s: None)
    RT.Worker(db_path).run(0, stop=lambda: n["t"] >= 3)
    assert n["t"] == 3


def test_dispatcher_composition(monkeypatch):
    assert sorted(RT.build_dispatcher({}, include_external=False).subs) == ["notifications"]
    monkeypatch.delenv("KAFKA_BOOTSTRAP", raising=False)
    assert sorted(RT.build_dispatcher({}, kafka_producer=None).subs) == ["notifications", "webhooks"]
    assert sorted(RT.build_dispatcher({}, kafka_producer=object()).subs) == ["kafka", "notifications", "webhooks"]
    assert RT.build_dispatcher({}, kafka_producer=object()).subs["kafka"].transactional is False and RT.build_dispatcher({}).subs["webhooks"].transactional is False
    assert RT.build_dispatcher({}).subs["notifications"].transactional is True


def test_worker_cli_once(db_path, capsys):
    assert W.main(["--db", db_path, "--once"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "delivery" in out and "notifications" in out["delivery"]
    with pytest.raises(SystemExit):
        W.main(["--db", db_path + ".missing", "--once"])
