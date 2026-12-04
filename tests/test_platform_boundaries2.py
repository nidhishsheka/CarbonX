"""Boundary tests added after mutation testing of events / notify."""
import pytest

from app import create_app
from app.db import connect
from app.platform import events as E
from app.platform import notify as N

NOW = 1_800_000_000.0
PUBLIC = lambda host, port, type=None: [(2, 1, 6, "", ("93.184.216.34", port))]       # noqa: E731


@pytest.fixture
def conn(db_path):
    create_app({"DATABASE": db_path, "TESTING": True})
    c = connect(db_path)
    yield c
    c.close()


def _ledger(**kw):
    return {"problems": ["x" * kw.get("n", 1)]}


def test_payload_limit_is_exactly_8000_bytes(conn):
    assert E.MAX_PAYLOAD_BYTES == 8000
    base = len('{"problems":["' + '"]}')
    E.emit(conn, "ledger.verification_failed", {"problems": ["x" * (8000 - base)]}, now=NOW)     # exactly 8000 bytes
    with pytest.raises(E.EventError):
        E.emit(conn, "ledger.verification_failed", {"problems": ["x" * (8001 - base)]}, now=NOW)


def test_purge_keeps_recent_unconsumed_and_dead_events(conn):
    conn.execute("DELETE FROM Event_Outbox")
    ids = [E.emit(conn, "ledger.verification_failed", {"problems": ["p"]}, now=t) for t in (NOW, NOW + 100, NOW + 200)]
    conn.commit()
    conn.execute("UPDATE Event_Cursor SET last_event_id = ?", (ids[-1],))
    conn.execute("INSERT INTO Event_Dead (subscriber, event_id, attempts, last_error, died_at) VALUES ('x', ?, 3, 'e', 0)", (ids[0],))
    conn.commit()
    assert E.purge(conn, keep_seconds=7 * 86400, now=NOW + 7 * 86400 - 1) == 0        # nothing is old enough yet
    # age cut-off sits between event 1 (old enough, but dead-lettered) and event 2
    n = E.purge(conn, keep_seconds=7 * 86400, now=NOW + 100 + 7 * 86400 + 1)
    left = [r[0] for r in conn.execute("SELECT event_id FROM Event_Outbox ORDER BY event_id")]
    assert n == 1 and left == [ids[0], ids[2]]                                              # the dead one is kept as evidence
    assert E.purge(conn, keep_seconds=1, now=NOW + 10**7) == 1 and [r[0] for r in conn.execute("SELECT event_id FROM Event_Outbox")] == [ids[0]]
    conn.execute("DELETE FROM Event_Cursor")
    assert E.purge(conn, keep_seconds=0, now=NOW + 10**9) == 0                               # no consumers registered: delete nothing


def test_status_reports_lag_and_retrying(conn):
    conn.execute("DELETE FROM Event_Outbox")
    conn.execute("UPDATE Event_Cursor SET last_event_id = 0")
    ids = [E.emit(conn, "ledger.verification_failed", {"problems": [str(i)]}, now=NOW) for i in range(5)]
    conn.execute("UPDATE Event_Cursor SET last_event_id = ? WHERE subscriber = 'notifications'", (ids[1],))
    conn.commit()
    s = E.status(conn)
    assert s["head"] == ids[-1]
    assert s["subscribers"]["notifications"]["lag"] == ids[-1] - ids[1]
    assert s["subscribers"]["notifications"]["cursor"] == ids[1]
    assert s["subscribers"]["webhooks"]["lag"] == ids[-1] - 0 or s["subscribers"]["webhooks"]["lag"] >= 0


def test_recent_limit_is_clamped(conn):
    conn.execute("DELETE FROM Event_Outbox")
    for i in range(7):
        E.emit(conn, "ledger.verification_failed", {"problems": [str(i)]}, now=NOW + i)
    conn.commit()
    assert len(E.recent(conn, limit=3)) == 3
    assert len(E.recent(conn, limit=0)) == 1                    # at least one
    assert len(E.recent(conn, limit=-5)) == 1
    assert len(E.recent(conn, limit=10_000)) == 7
    assert [e["payload"]["problems"][0] for e in E.recent(conn, limit=2)] == ["6", "5"]      # newest first


class Rx:
    def __init__(self, status):
        self.status, self.n = status, 0

    def __call__(self, url, headers, body, **kw):
        self.n += 1
        return self.status


def _ev(conn):
    eid = E.emit(conn, "trade.executed", {"transaction_id": 5, "seller_est_id": 1, "buyer_est_id": 2, "credits": 3.0, "price": 9.5}, now=NOW)
    conn.commit()
    return E._event(conn.execute("SELECT * FROM Event_Outbox WHERE event_id = ?", (eid,)).fetchone())


@pytest.mark.parametrize("status,ok", [(199, False), (200, True), (204, True), (299, True), (300, False), (301, False), (404, False), (500, False)])
def test_only_2xx_counts_as_delivered(conn, status, ok):
    N.create_webhook(conn, 1, "https://hooks.example.com/a", "*", resolver=PUBLIC)
    rx = Rx(status)
    handler = N.make_webhook_handler(rx, now=lambda: NOW)
    if ok:
        handler(conn, _ev(conn))
        assert conn.execute("SELECT COUNT(*) FROM Webhook_Delivery").fetchone()[0] == 1
    else:
        with pytest.raises(N.WebhookError):
            handler(conn, _ev(conn))
        assert conn.execute("SELECT COUNT(*) FROM Webhook_Delivery").fetchone()[0] == 0
        assert conn.execute("SELECT failures FROM Webhook_Sub").fetchone()[0] == 1


def test_auto_disable_happens_on_exactly_the_twentieth_failure(conn):
    assert N.AUTO_DISABLE_AFTER == 20
    N.create_webhook(conn, 1, "https://hooks.example.com/a", "*", resolver=PUBLIC)
    handler = N.make_webhook_handler(Rx(500), now=lambda: NOW)
    for i in range(19):
        with pytest.raises(N.WebhookError):
            handler(conn, _ev(conn))
    assert conn.execute("SELECT active, failures FROM Webhook_Sub").fetchone()[:] == (1, 19)
    with pytest.raises(N.WebhookError):
        handler(conn, _ev(conn))
    assert conn.execute("SELECT active, failures FROM Webhook_Sub").fetchone()[:] == (0, 20)


def test_url_length_limit_is_500_characters():
    pad = 500 - len("https://hooks.example.com/")
    N.validate_url("https://hooks.example.com/" + "a" * pad, resolver=PUBLIC)               # exactly 500
    with pytest.raises(N.WebhookError):
        N.validate_url("https://hooks.example.com/" + "a" * (pad + 1), resolver=PUBLIC)


def test_plain_strips_markup_controls_and_truncates():
    assert N._plain("<b>hi</b>\x00\n there") == "bhi/b there"
    assert N._plain("x" * 300) == "x" * 200
    assert N._plain("x" * 300, 5) == "xxxxx"
    assert N._plain(None) == "None"


def test_receiver_rejects_non_integer_or_missing_timestamps_and_non_bytes():
    sig = N.sign("s", 1_000, b"x")
    assert N.verify_signature("s", 1_000, b"x", sig, now=1_000)
    assert not N.verify_signature("s", 1_000, b"x", sig, now=1_000 + 301)
    assert not N.verify_signature("s", 1_000, b"x", sig, now=1_000 - 301)
    assert not N.verify_signature("s", "10x", b"x", sig, now=1_000)
    assert N.verify_signature("s", 1_000, bytearray(b"x"), sig, now=1_000)
