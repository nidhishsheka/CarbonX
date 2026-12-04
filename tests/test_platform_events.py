"""Event bus, consumers, notifications, webhooks, monitor."""
import json
from app import dialect
import sqlite3

import pytest

from app import create_app
from app.db import connect
from app.platform import events as E
from app.platform import monitor as M
from app.platform import notify as N
from app.platform.runtime import Worker, build_dispatcher
from app.services import trading

NOW = 1_800_000_000.0


@pytest.fixture
def conn(db_path):
    create_app({"DATABASE": db_path, "TESTING": True})          # startup repairs/ensures schema like production
    c = connect(db_path)
    yield c
    c.close()


def trade_payload(**kw):
    p = {"transaction_id": 1, "seller_est_id": 1, "buyer_est_id": 2, "credits": 5.0, "price": 40.0}
    p.update(kw)
    return p


def emit(conn, n=1, **kw):
    ids = []
    for i in range(n):
        ids.append(E.emit(conn, "trade.executed", trade_payload(transaction_id=100 + i, **kw), now=NOW + i))
    conn.commit()
    return ids


# ------------------------------------------------------------------------------------------------ emit
def test_emit_validates_type_payload_and_size(conn):
    with pytest.raises(E.EventError, match="unknown"):
        E.emit(conn, "nope", {})
    with pytest.raises(E.EventError, match="object"):
        E.emit(conn, "trade.executed", [1])
    with pytest.raises(E.EventError, match="missing"):
        E.emit(conn, "trade.executed", {"transaction_id": 1})
    with pytest.raises(E.EventError, match="plain JSON"):
        E.emit(conn, "trade.executed", trade_payload(credits=float("nan")))
    with pytest.raises(E.EventError, match="plain JSON"):
        E.emit(conn, "trade.executed", trade_payload(credits=object()))
    with pytest.raises(E.EventError, match="too large"):
        E.emit(conn, "trade.executed", trade_payload(blob="x" * E.MAX_PAYLOAD_BYTES))
    assert conn.execute("SELECT COUNT(*) FROM Event_Outbox").fetchone()[0] == 0


def test_emit_records_parties_and_unique_uid(conn):
    a = E.emit(conn, "trade.executed", trade_payload(), now=NOW)
    b = E.emit(conn, "risk.band_changed", {"est_id": 7, "from_band": "Low", "to_band": "High", "score": 70}, est_id=7, now=NOW)
    c_ = E.emit(conn, "ledger.verification_failed", {"problems": ["x"]}, now=NOW)
    conn.commit()
    parties = lambda i: sorted(r[0] for r in conn.execute("SELECT est_id FROM Event_Party WHERE event_id = ?", (i,)))   # noqa: E731
    assert parties(a) == [1, 2] and parties(b) == [7] and parties(c_) == []
    assert len({r[0] for r in conn.execute("SELECT uid FROM Event_Outbox")}) == 3


def test_parties_ignores_bools_and_non_ints():
    assert E.parties({"est_id": True, "x_est_id": "3", "seller_est_id": 4, "other": 9}, None) == [4]
    assert E.parties({}, 5) == [5] and E.parties({"est_id": 5}, 5) == [5] and E.parties({}, True) == []


def test_emit_does_not_commit(conn):
    E.emit(conn, "trade.executed", trade_payload())
    conn.rollback()
    assert conn.execute("SELECT COUNT(*) FROM Event_Outbox").fetchone()[0] == 0


def test_real_trades_emit_exactly_one_event_each_in_the_same_transaction(conn, two_sellers):
    from app.services import auction as A
    seller, buyer = two_sellers
    n0 = conn.execute("SELECT COUNT(*) FROM Event_Outbox").fetchone()[0]
    lid = trading.create_listing(conn, seller, 2.0, 10.0)["id"]
    got = trading.buy_from_listing(conn, lid, buyer, 1.0)
    evs = E.recent(conn, 10)
    trade_events = [e for e in evs if e["type"] == "trade.executed"]
    assert len(trade_events) == 1 and conn.execute("SELECT COUNT(*) FROM Event_Outbox").fetchone()[0] == n0 + 1
    p = trade_events[0]["payload"]
    assert p["transaction_id"] == got["transaction_id"] and p["seller_est_id"] == seller and p["buyer_est_id"] == buyer and p["credits"] == 1.0 and p["price"] == 10.0
    assert trade_events[0]["parties"] == sorted([seller, buyer])


def test_failed_trades_emit_nothing(conn, two_sellers):
    seller, buyer = two_sellers
    n0 = conn.execute("SELECT COUNT(*) FROM Event_Outbox").fetchone()[0]
    with pytest.raises(trading.TradeError):
        trading.direct_trade(conn, seller, buyer, 10 ** 9, 5.0)               # more than the seller holds: rolls back
    assert conn.execute("SELECT COUNT(*) FROM Event_Outbox").fetchone()[0] == n0
    assert conn.execute("SELECT COUNT(*) FROM Event_Party").fetchone()[0] == conn.execute("SELECT COUNT(*) FROM Event_Party WHERE event_id IN (SELECT event_id FROM Event_Outbox)").fetchone()[0]


def test_event_and_trade_share_one_fate(conn, two_sellers, monkeypatch):
    """If the event cannot be written, the trade must not happen (and vice versa)."""
    seller, buyer = two_sellers
    before = conn.execute("SELECT COUNT(*) FROM Credit_Transaction").fetchone()[0]

    def boom(*a, **k):
        raise E.EventError("outbox unavailable")
    monkeypatch.setattr(trading.events, "emit", boom)
    with pytest.raises(E.EventError):
        trading.direct_trade(conn, seller, buyer, 1.0, 5.0)
    assert conn.execute("SELECT COUNT(*) FROM Credit_Transaction").fetchone()[0] == before
    assert conn.execute("SELECT COUNT(*) FROM Trade_Block").fetchone()[0] == conn.execute("SELECT COUNT(*) FROM Credit_Transaction").fetchone()[0]


def test_auctions_emit_a_creation_event_and_trade_events_on_purchase(conn, two_sellers):
    from app.services import auction as A
    seller, buyer = two_sellers
    made = A.create_auction(conn, seller, 2.0, 20.0, 10.0, 1.0)
    created = [e for e in E.recent(conn, 10) if e["type"] == "auction.created"]
    assert len(created) == 1 and created[0]["payload"] == {"auction_id": made["id"], "seller_est_id": seller, "credits": 2.0, "start_price": 20.0, "reserve_price": 10.0}
    A.buy_auction(conn, made["id"], buyer, 1.0)
    assert len([e for e in E.recent(conn, 10) if e["type"] == "trade.executed"]) == 1


# ------------------------------------------------------------------------------------------------ dispatcher
def collect(into):
    def h(conn, ev):
        into.append(ev["event_id"])
    return h


def test_delivery_in_order_with_a_cursor(conn):
    d, got = E.Dispatcher(), []
    d.subscribe("s", collect(got), from_start=True)
    ids = emit(conn, 5)
    out = d.run_once(conn, now=NOW)["s"]
    assert got == ids and out["delivered"] == 5 and d.lag(conn, "s") == 0
    assert d.run_once(conn, now=NOW)["s"]["delivered"] == 0 and got == ids               # nothing is delivered twice


def test_new_subscriber_starts_at_now_unless_asked(conn):
    emit(conn, 3)
    d, late, early = E.Dispatcher(), [], []
    d.subscribe("late", collect(late))
    d.subscribe("early", collect(early), from_start=True)
    d.run_once(conn, now=NOW)
    new = emit(conn, 2)
    d.run_once(conn, now=NOW)
    assert late == new and len(early) == 5


def test_batch_limits_one_pass(conn):
    d, got = E.Dispatcher(), []
    d.subscribe("s", collect(got), batch=2, from_start=True)
    emit(conn, 5)
    assert d.run_once(conn, now=NOW)["s"]["delivered"] == 2 and d.lag(conn, "s") == 3
    d.run_once(conn, now=NOW); d.run_once(conn, now=NOW)
    assert len(got) == 5


def test_failures_back_off_then_succeed_and_order_is_kept(conn):
    d, got, fail = E.Dispatcher(), [], {"left": 2}

    def flaky(c, ev):
        if ev["event_id"] == first and fail["left"] > 0:
            fail["left"] -= 1
            raise RuntimeError("down")
        got.append(ev["event_id"])
    first, second = emit(conn, 2)
    d.subscribe("s", flaky, from_start=True)
    r = d.run_once(conn, now=NOW)["s"]
    assert r["failed"] == 1 and got == [] and conn.execute("SELECT attempts FROM Event_Retry").fetchone()[0] == 1       # the second event waits behind the first
    assert d.run_once(conn, now=NOW + 1)["s"]["waiting"] and got == []                                                      # still inside the back-off
    assert d.run_once(conn, now=NOW + E.backoff(1))["s"]["failed"] == 1
    assert conn.execute("SELECT attempts FROM Event_Retry").fetchone()[0] == 2
    assert d.run_once(conn, now=NOW + E.backoff(1) + E.backoff(2))["s"]["delivered"] == 2
    assert got == [first, second] and conn.execute("SELECT COUNT(*) FROM Event_Retry").fetchone()[0] == 0


def test_backoff_schedule():
    assert [E.backoff(n) for n in (1, 2, 3, 4, 10, 30)] == [5, 10, 20, 40, 2560, 3600] and E.backoff(0) == 5


def test_poison_event_is_dead_lettered_and_does_not_block_later_ones(conn):
    d, got = E.Dispatcher(), []

    def h(c, ev):
        if ev["event_id"] == bad:
            raise ValueError("poison")
        got.append(ev["event_id"])
    bad, good = emit(conn, 2)
    d.subscribe("s", h, max_attempts=3, from_start=True)
    t = NOW
    for _ in range(3):
        d.run_once(conn, now=t)
        t += 10_000
    d.run_once(conn, now=t)
    assert got == [good]
    dead = conn.execute("SELECT * FROM Event_Dead").fetchall()
    assert len(dead) == 1 and dead[0]["event_id"] == bad and dead[0]["attempts"] == 3 and "poison" in dead[0]["last_error"]
    assert d.lag(conn, "s") == 0 and conn.execute("SELECT COUNT(*) FROM Event_Retry").fetchone()[0] == 0


def test_dead_letter_when_max_attempts_is_one(conn):
    d = E.Dispatcher()
    d.subscribe("s", lambda c, e: 1 / 0, max_attempts=1, from_start=True)
    emit(conn, 1)
    r = d.run_once(conn, now=NOW)["s"]
    assert r["dead"] == 1 and E.status(conn)["dead_letters"] == 1


def test_retry_after_a_death_does_not_run_later_events_out_of_order(conn):
    """Regression guard: after one event dies, a later failing event must wait, not let events behind it jump the queue."""
    d, got = E.Dispatcher(), []

    def h(c, ev):
        if ev["event_id"] in (a, b):
            raise ValueError("x")
        got.append(ev["event_id"])
    a, b, c_ = emit(conn, 3)
    d.subscribe("s", h, max_attempts=1, from_start=True)
    d.run_once(conn, now=NOW)                                  # a dies, b dies (max 1), c delivered
    assert got == [c_] and E.status(conn)["dead_letters"] == 2
    d2 = E.Dispatcher()
    got2 = []

    def h2(c, ev):
        if ev["event_id"] == a:
            raise ValueError("x")
        if ev["event_id"] == b:
            raise ValueError("y")
        got2.append(ev["event_id"])
    d2.subscribe("s2", h2, max_attempts=2, from_start=True)
    d2.run_once(conn, now=NOW)                                  # a fails once -> waits; b and c must NOT run
    assert got2 == []
    d2.run_once(conn, now=NOW + 100)                            # a dies on its second failure; then b fails once and must stop the pass
    assert got2 == []
    assert conn.execute("SELECT event_id FROM Event_Retry WHERE subscriber = 's2'").fetchone()[0] == b


def test_transactional_handler_effects_roll_back_with_the_failure(conn):
    def h(c, ev):
        c.execute("INSERT INTO Monitor_State (key, value) VALUES (?, 'x')", (f"seen{ev['event_id']}",))
        raise RuntimeError("after writing")
    d = E.Dispatcher()
    d.subscribe("s", h, transactional=True, from_start=True)
    emit(conn, 1)
    d.run_once(conn, now=NOW)
    assert conn.execute("SELECT COUNT(*) FROM Monitor_State WHERE key LIKE 'seen%'").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM Event_Retry").fetchone()[0] == 1


def test_transactional_handler_effects_and_cursor_commit_together(conn):
    def h(c, ev):
        c.execute("INSERT INTO Monitor_State (key, value) VALUES (?, 'x')", (f"seen{ev['event_id']}",))
    d = E.Dispatcher()
    d.subscribe("s", h, transactional=True, from_start=True)
    emit(conn, 2)
    d.run_once(conn, now=NOW)
    assert conn.execute("SELECT COUNT(*) FROM Monitor_State WHERE key LIKE 'seen%'").fetchone()[0] == 2 and d.lag(conn, "s") == 0


def test_non_transactional_handler_runs_outside_a_transaction(conn):
    seen = []

    def h(c, ev):
        seen.append(c.in_transaction)
    d = E.Dispatcher()
    d.subscribe("s", h, transactional=False, from_start=True)
    emit(conn, 1)
    d.run_once(conn, now=NOW)
    assert seen == [False]
    d2 = E.Dispatcher()
    d2.subscribe("t", lambda c, ev: seen.append(c.in_transaction), transactional=True, from_start=True)
    d2.run_once(conn, now=NOW)
    assert seen == [False, True]


def test_non_transactional_failure_is_at_least_once(conn):
    calls = []

    def h(c, ev):
        calls.append(ev["uid"])
        if len(calls) == 1:
            raise OSError("network")
    d = E.Dispatcher()
    d.subscribe("s", h, transactional=False, from_start=True)
    emit(conn, 1)
    d.run_once(conn, now=NOW)
    d.run_once(conn, now=NOW + 100)
    assert len(calls) == 2 and calls[0] == calls[1]            # same uid both times: receivers de-duplicate on it


def test_retry_dead_redelivers_and_clears(conn):
    state = {"broken": True}
    got = []

    def h(c, ev):
        if state["broken"]:
            raise RuntimeError("x")
        got.append(ev["event_id"])
    d = E.Dispatcher()
    d.subscribe("s", h, max_attempts=1, from_start=True)
    (eid,) = emit(conn, 1)
    d.run_once(conn, now=NOW)
    assert d.retry_dead(conn, "s", eid) is False and E.status(conn)["dead_letters"] == 1
    state["broken"] = False
    assert d.retry_dead(conn, "s", eid) is True and got == [eid] and E.status(conn)["dead_letters"] == 0
    assert d.retry_dead(conn, "s", eid) is False and d.retry_dead(conn, "s", 999) is False


def test_duplicate_subscriber_and_bad_parameters(conn):
    d = E.Dispatcher()
    d.subscribe("s", lambda c, e: None)
    for kw in ({}, ):
        with pytest.raises(ValueError):
            d.subscribe("s", lambda c, e: None)
    with pytest.raises(ValueError):
        d.subscribe("x", lambda c, e: None, max_attempts=0)
    with pytest.raises(ValueError):
        d.subscribe("y", lambda c, e: None, batch=0)


def test_two_subscribers_have_independent_cursors(conn):
    d, a, b = E.Dispatcher(), [], []
    d.subscribe("a", collect(a), from_start=True)
    d.subscribe("b", lambda c, ev: (_ for _ in ()).throw(RuntimeError("x")), from_start=True)
    emit(conn, 2)
    d.run_once(conn, now=NOW)
    assert len(a) == 2 and d.lag(conn, "a") == 0 and d.lag(conn, "b") == 2


def test_lock_contention_is_not_a_delivery_failure(db_path, conn):
    d, got = E.Dispatcher(), []
    d.subscribe("s", collect(got), from_start=True)
    emit(conn, 1)
    holder = connect(db_path)
    holder.begin_write("events")
    short = dialect.connect(db_path, timeout=0.05)
    try:
        r = d.run_once(short, now=NOW)["s"]
        assert r["waiting"] and r["failed"] == 0 and got == []
    finally:
        holder.rollback(); holder.close(); short.close()
    assert d.run_once(conn, now=NOW)["s"]["delivered"] == 1


def test_purge_keeps_unconsumed_retrying_and_dead_events(conn):
    d = E.Dispatcher()
    d.subscribe("s", collect([]), from_start=True)
    ids = emit(conn, 4)
    d.run_once(conn, now=NOW)
    conn.execute("INSERT INTO Event_Dead (subscriber, event_id, attempts, last_error, died_at) VALUES ('s', ?, 3, 'x', ?)", (ids[0], NOW))
    conn.execute("INSERT INTO Event_Retry (subscriber, event_id, attempts, next_attempt) VALUES ('s', ?, 1, ?)", (ids[2], NOW))
    conn.execute("UPDATE Event_Cursor SET last_event_id = 10000 WHERE subscriber != 's'")          # the built-in consumers are caught up
    conn.commit()
    assert E.purge(conn, keep_seconds=0, now=NOW + 10_000) == 1                    # ids[1] only: 0 is dead-lettered, >=2 is retrying or beyond
    left = [r[0] for r in conn.execute("SELECT event_id FROM Event_Outbox ORDER BY event_id")]
    assert left == [ids[0], ids[2], ids[3]]
    conn.execute("UPDATE Event_Cursor SET last_event_id = 0 WHERE subscriber = 'notifications'")      # a lagging consumer pins everything it has not read
    conn.commit()
    assert E.purge(conn, keep_seconds=0, now=NOW + 10_000) == 0
    assert E.purge(conn, keep_seconds=10 ** 9, now=NOW) == 0                      # young events survive


def test_status_and_recent_scoping(conn):
    d = E.Dispatcher()
    d.subscribe("s", collect([]), from_start=True)
    emit(conn, 2)
    E.emit(conn, "trade.executed", trade_payload(seller_est_id=8, buyer_est_id=9), now=NOW)
    conn.commit()
    st = E.status(conn)
    assert st["head"] == 3 and st["dead_letters"] == 0
    assert [e["parties"] for e in E.recent(conn, 10, est_id=9)] == [[8, 9]]
    assert len(E.recent(conn, 10, est_id=1)) == 2 and len(E.recent(conn, 10)) == 3 and E.recent(conn, 10, est_id=77) == []
    assert len(E.recent(conn, 1)) == 1 and E.recent(conn, 1)[0]["event_id"] == 3 and len(E.recent(conn, 0)) == 1


# ------------------------------------------------------------------------------------------------ Kafka adapter
class Producer:
    def __init__(self, fail=0):
        self.sent, self.fail = [], fail

    def send(self, topic, key=None, value=None, headers=None):
        if self.fail:
            self.fail -= 1
            raise RuntimeError("broker down")
        self.sent.append((topic, key, json.loads(value), dict(headers)))

        class F:
            def get(self_, timeout=None):
                return None
        return F()


def test_kafka_forwarder_topic_key_headers_and_body(conn):
    p = Producer()
    d = E.Dispatcher()
    d.subscribe("kafka", E.KafkaForwarder(p, "cx"), transactional=False, from_start=True)
    (eid,) = emit(conn, 1)
    d.run_once(conn, now=NOW)
    topic, key, body, headers = p.sent[0]
    uid = conn.execute("SELECT uid FROM Event_Outbox").fetchone()[0]
    assert topic == "cx.trade.executed" and key is None and body["uid"] == uid and body["payload"]["transaction_id"] == 100 and headers["event-uid"] == uid.encode()


def test_kafka_forwarder_keys_by_establishment_and_retries_broker_failures(conn):
    p = Producer(fail=1)
    d = E.Dispatcher()
    d.subscribe("kafka", E.KafkaForwarder(p), transactional=False, from_start=True)
    E.emit(conn, "risk.band_changed", {"est_id": 7, "from_band": "Low", "to_band": "High", "score": 70}, est_id=7, now=NOW)
    conn.commit()
    d.run_once(conn, now=NOW)
    assert p.sent == [] and conn.execute("SELECT COUNT(*) FROM Event_Retry").fetchone()[0] == 1
    d.run_once(conn, now=NOW + 100)
    assert p.sent[0][0] == "carbonx.risk.band_changed" and p.sent[0][1] == b"7"


def test_kafka_producer_from_env_never_raises():
    assert E.kafka_producer_from_env({}) is None and E.kafka_producer_from_env({"KAFKA_BOOTSTRAP": "  "}) is None
    E.kafka_producer_from_env({"KAFKA_BOOTSTRAP": "localhost:1"})                              # package absent or unreachable: must simply not raise


# ------------------------------------------------------------------------------------------------ notifications
@pytest.fixture
def people(conn):
    from app.auth import create_user
    ests = [r[0] for r in conn.execute("SELECT est_id FROM Establishment ORDER BY est_id LIMIT 3")]
    u = {"s": create_user(conn, "sellerco", "password123", "company", ests[0]), "b": create_user(conn, "buyerco", "password123", "company", ests[1]),
         "o": create_user(conn, "otherco", "password123", "company", ests[2]), "a": create_user(conn, "adminone", "password123", "admin")}
    conn.commit()
    return u, ests


def run_notifier(conn):
    d = E.Dispatcher()
    d.subscribe("notifications", N.notifier, from_start=True)
    d.run_once(conn, now=NOW)


def test_trade_notifies_exactly_the_two_parties(conn, people):
    u, ests = people
    E.emit(conn, "trade.executed", trade_payload(seller_est_id=ests[0], buyer_est_id=ests[1], credits=12.5, price=33.3, transaction_id=77), now=NOW)
    conn.commit()
    run_notifier(conn)
    got = {r["user_id"]: r for r in conn.execute("SELECT * FROM Notification")}
    assert set(got) == {u["s"], u["b"]}
    assert "sold 12.50 credits at 33.30" in got[u["s"]]["body"] and "trade #77" in got[u["s"]]["body"] and got[u["s"]]["title"] == "Credits sold"
    assert "bought 12.50 credits" in got[u["b"]]["body"] and got[u["b"]]["title"] == "Credits bought"


def test_band_change_goes_to_admins_only_when_worrying(conn, people):
    u, ests = people
    E.emit(conn, "risk.band_changed", {"est_id": ests[2], "from_band": "Low", "to_band": "Medium", "score": 40}, est_id=ests[2], now=NOW)
    E.emit(conn, "risk.band_changed", {"est_id": ests[2], "from_band": "Medium", "to_band": "Critical", "score": 90}, est_id=ests[2], now=NOW)
    conn.commit()
    run_notifier(conn)
    rows = conn.execute("SELECT user_id, event_id FROM Notification ORDER BY event_id, user_id").fetchall()
    admins = sorted(r[0] for r in conn.execute("SELECT user_id FROM App_User WHERE role = 'admin'"))
    assert sorted((r[0], r[1]) for r in rows) == sorted([(u["o"], 1), (u["o"], 2)] + [(a, 2) for a in admins])


def test_ledger_failure_goes_to_admins_only(conn, people):
    u, _ = people
    E.emit(conn, "ledger.verification_failed", {"problems": ["block 3 hash"]}, now=NOW)
    conn.commit()
    run_notifier(conn)
    admins = sorted(r[0] for r in conn.execute("SELECT user_id FROM App_User WHERE role = 'admin'"))
    assert u["a"] in admins and len(admins) >= 2
    assert sorted(r[0] for r in conn.execute("SELECT user_id FROM Notification")) == admins


def test_over_limit_goes_to_the_company(conn, people):
    u, ests = people
    E.emit(conn, "emission.over_limit", {"est_id": ests[0], "actual_kg": 12345.6, "allowed_kg": 10000.0}, est_id=ests[0], now=NOW)
    conn.commit()
    run_notifier(conn)
    r = conn.execute("SELECT * FROM Notification").fetchall()
    assert [x["user_id"] for x in r] == [u["s"]] and "12,346 kg" in r[0]["body"] and "10,000 kg" in r[0]["body"]


def test_auction_created_is_public_and_notifies_nobody(conn, people):
    E.emit(conn, "auction.created", {"auction_id": 1, "seller_est_id": 1, "credits": 5, "start_price": 9, "reserve_price": 5}, now=NOW)
    conn.commit()
    run_notifier(conn)
    assert conn.execute("SELECT COUNT(*) FROM Notification").fetchone()[0] == 0


def test_notifications_are_idempotent_per_user_and_event(conn, people):
    (eid,) = emit(conn, 1, seller_est_id=people[1][0], buyer_est_id=people[1][1])
    ev = E._event(conn.execute("SELECT * FROM Event_Outbox WHERE event_id = ?", (eid,)).fetchone())
    conn.begin_write("events")
    N.notifier(conn, ev)
    N.notifier(conn, ev)
    conn.commit()
    assert conn.execute("SELECT COUNT(*) FROM Notification").fetchone()[0] == 2


def test_muted_kinds_are_skipped_and_prefs_roundtrip(conn, people):
    u, ests = people
    N.set_pref(conn, u["s"], "trade.executed", False)
    emit(conn, 1, seller_est_id=ests[0], buyer_est_id=ests[1])
    run_notifier(conn)
    assert [r[0] for r in conn.execute("SELECT user_id FROM Notification")] == [u["b"]]
    assert N.prefs(conn, u["s"])["trade.executed"] is False and N.prefs(conn, u["b"])["trade.executed"] is True
    N.set_pref(conn, u["s"], "trade.executed", True)
    assert N.prefs(conn, u["s"])["trade.executed"] is True
    with pytest.raises(N.WebhookError):
        N.set_pref(conn, u["s"], "bogus", True)


def test_mark_read_only_touches_own_rows(conn, people):
    u, ests = people
    emit(conn, 2, seller_est_id=ests[0], buyer_est_id=ests[1])
    run_notifier(conn)
    mine = N.list_for(conn, u["s"])
    assert len(mine) == 2 and N.unread_count(conn, u["s"]) == 2
    assert N.mark_read(conn, u["b"], mine[0]["notification_id"]) == 0                 # someone else's notification
    assert N.mark_read(conn, u["s"], mine[0]["notification_id"]) == 1 and N.unread_count(conn, u["s"]) == 1
    assert len(N.list_for(conn, u["s"], unread_only=True)) == 1
    assert N.mark_read(conn, u["s"]) == 1 and N.unread_count(conn, u["s"]) == 0 and N.unread_count(conn, u["b"]) == 2


def test_hostile_names_are_stripped_from_notification_text(conn, people):
    u, ests = people
    conn.execute("UPDATE Establishment SET est_name = ? WHERE est_id = ?", ("<script>alert(1)</script>Evil\x00", ests[1]))
    conn.commit()
    emit(conn, 1, seller_est_id=ests[0], buyer_est_id=ests[1])
    run_notifier(conn)
    body = conn.execute("SELECT body FROM Notification WHERE user_id = ?", (u["s"],)).fetchone()[0]
    assert "<" not in body and ">" not in body and "\x00" not in body


# ------------------------------------------------------------------------------------------------ SSRF guard
def fake_resolver(*ips):
    import socket
    return lambda host, port, type=None: [(socket.AF_INET, 1, 6, "", (ip, port)) for ip in ips]


@pytest.mark.parametrize("ip", ["127.0.0.1", "10.0.0.5", "172.16.3.4", "192.168.1.1", "169.254.169.254", "0.0.0.0", "100.64.0.1", "::1", "fe80::1", "fc00::1",
                                "::ffff:127.0.0.1", "::ffff:10.0.0.1", "224.0.0.1", "240.0.0.1", "198.18.0.1"])
def test_private_and_reserved_addresses_are_blocked(ip):
    with pytest.raises(N.WebhookError, match="private"):
        N.validate_url("https://hook.example.com/x", resolver=fake_resolver(ip))


def test_every_resolved_address_must_be_public():
    with pytest.raises(N.WebhookError):
        N.validate_url("https://h.example.com/", resolver=fake_resolver("93.184.216.34", "10.0.0.1"))
    assert N.validate_url("https://h.example.com/p?q=1", resolver=fake_resolver("93.184.216.34"))[:4] == ("https", "h.example.com", 443, "/p?q=1")


@pytest.mark.parametrize("url", ["http://h.example.com/", "ftp://h.example.com/", "file:///etc/passwd", "gopher://h/", "//h.example.com/", "https://", "https:///x",
                                 "https://user:pw@h.example.com/", "https://u@h.example.com/", "https://h.example.com:99999/", "https://h.example.com:abc/",
                                 "https://h.example.com/ x", "https://h.example.com/\\x", "", None, 5, "https://h.example.com/" + "a" * 500, "javascript:alert(1)"])
def test_bad_urls_are_rejected(url):
    with pytest.raises(N.WebhookError):
        N.validate_url(url, resolver=fake_resolver("93.184.216.34"))


def test_literal_ip_urls_are_checked_too():
    with pytest.raises(N.WebhookError):
        N.validate_url("https://127.0.0.1/", resolver=fake_resolver("127.0.0.1"))
    with pytest.raises(N.WebhookError):
        N.validate_url("https://[::1]/")
    with pytest.raises(N.WebhookError):
        N.validate_url("https://169.254.169.254/latest/meta-data/")


def test_http_only_when_explicitly_allowed_and_unresolvable_hosts_fail():
    assert N.validate_url("http://h.example.com/", allow_http=True, resolver=fake_resolver("93.184.216.34"))[0] == "http"
    def boom(*a, **k):
        raise OSError("nxdomain")
    with pytest.raises(N.WebhookError, match="resolve"):
        N.validate_url("https://nope.invalid/", resolver=boom)
    with pytest.raises(N.WebhookError, match="resolve"):
        N.validate_url("https://nope.invalid/", resolver=lambda *a, **k: [])


def test_default_post_refuses_internal_targets_before_connecting(monkeypatch):
    import socket
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: pytest.fail("must not connect"))
    with pytest.raises(N.WebhookError):
        N.default_post("https://metadata.internal/", {}, b"{}", resolver=fake_resolver("169.254.169.254"))


def test_default_post_connects_to_the_vetted_ip_not_the_name(monkeypatch):
    import socket
    seen = {}

    def conn_to(addr, timeout=None):
        seen["addr"] = addr
        raise ConnectionRefusedError("stop here")
    monkeypatch.setattr(socket, "create_connection", conn_to)
    with pytest.raises(OSError):
        N.default_post("http://hooks.example.com:8080/in", {}, b"{}", allow_http=True, resolver=fake_resolver("93.184.216.34"))
    assert seen["addr"] == ("93.184.216.34", 8080)


def test_default_post_against_a_local_server_reports_status_and_does_not_follow_redirects():
    """The one real network test: a throwaway HTTP server on loopback, reached via an explicit test-only resolver."""
    import http.server
    import threading

    hits = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            hits.append((self.path, self.headers.get("X-CarbonX-Event"), self.rfile.read(int(self.headers["Content-Length"]))))
            if self.path == "/redir":
                self.send_response(302); self.send_header("Location", "http://127.0.0.1:1/"); self.end_headers()
            else:
                self.send_response(204); self.end_headers()

        def log_message(self, *a):
            pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        import socket
        public_looking = fake_resolver("93.184.216.34")
        # the guard would (rightly) refuse loopback, so redirect the pinned connection to the local server for this test only
        real = socket.create_connection
        socket.create_connection = lambda addr, timeout=None: real(("127.0.0.1", addr[1]), timeout)
        try:
            assert N.default_post(f"http://hooks.example.com:{port}/in", {"X-CarbonX-Event": "t", "Content-Type": "application/json"}, b'{"a":1}', allow_http=True, resolver=public_looking) == 204
            assert N.default_post(f"http://hooks.example.com:{port}/redir", {}, b"{}", allow_http=True, resolver=public_looking) == 302
        finally:
            socket.create_connection = real
    finally:
        srv.shutdown()
    assert hits[0] == ("/in", "t", b'{"a":1}') and len(hits) == 2
