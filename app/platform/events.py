"""Event bus: transactional outbox + independent consumers.

Producer side:  `emit(conn, type, payload, est_id)` inserts a row in Event_Outbox INSIDE the caller's transaction. A trade
and its event commit or roll back together, so an event can never describe a trade that did not happen, and a committed
trade can never lose its event.

Consumer side:  a `Dispatcher` holds named subscribers. Each has its own cursor (like a Kafka consumer group) and is driven
by `run_once(conn)`:
  * events are delivered in id order, one at a time;
  * a handler that raises is retried with exponential back-off; after `max_attempts` the event goes to Event_Dead and the
    cursor moves on (so one poisoned event cannot block a consumer forever);
  * while an event waits for its retry, later events for that subscriber wait too (ordering is kept; the cost is
    head-of-line blocking for at most the back-off schedule);
  * `transactional=True` handlers (database effects, e.g. notifications) run inside the same transaction that advances the
    cursor: the effect and the cursor commit together, so delivery is effectively-once;
  * `transactional=False` handlers (HTTP, Kafka) run first, outside any transaction, then the cursor is advanced:
    delivery is AT-LEAST-ONCE and every event carries a unique `uid` for the receiver to de-duplicate on.
"""
import json
import math
from .. import dialect
import time
import uuid

EVENT_TYPES = {
    "trade.executed": ("transaction_id", "seller_est_id", "buyer_est_id", "credits", "price"),
    "auction.created": ("auction_id", "seller_est_id", "credits", "start_price", "reserve_price"),
    "risk.band_changed": ("est_id", "from_band", "to_band", "score"),
    "emission.over_limit": ("est_id", "actual_kg", "allowed_kg"),
    "compliance.reminder": ("est_id", "year", "owed_t", "held_t", "days_left", "milestone"),
    "compliance.penalty": ("est_id", "year", "shortfall_t", "fee"),
    "compliance.penalty_settled": ("est_id", "year"),
    "compliance.closed": ("est_id", "year", "status", "unmet_t", "carried_forward_t"),
    "ledger.verification_failed": ("problems",),
    "ledger.anchored": ("anchor_id", "head_block", "record_count", "root", "chain_id"),
    "ledger.anchor_mismatch": ("window_from", "window_to", "problems"),
    "credits.anchored": ("anchor_id", "head_block", "record_count", "root", "chain_id"),
    "credits.anchor_mismatch": ("window_from", "window_to", "problems"),
}
MAX_PAYLOAD_BYTES = 8000
BACKOFF_BASE, BACKOFF_CAP = 5, 3600


class EventError(ValueError):
    pass


def emit(conn, type_, payload, est_id=None, now=None):
    """Write an event in the caller's transaction (does NOT commit). Returns the event id."""
    if type_ not in EVENT_TYPES:
        raise EventError(f"unknown event type '{str(type_)[:40]}'")
    if not isinstance(payload, dict):
        raise EventError("payload must be an object")
    missing = [k for k in EVENT_TYPES[type_] if k not in payload]
    if missing:
        raise EventError(f"payload for {type_} is missing {', '.join(missing)}")
    try:
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as e:
        raise EventError(f"payload is not plain JSON: {e}")
    if len(text.encode("utf-8")) > MAX_PAYLOAD_BYTES:
        raise EventError("payload too large")
    now = time.time() if now is None else now
    event_id = conn.execute("INSERT INTO Event_Outbox (uid, type, est_id, payload, created_at) VALUES (?,?,?,?,?)",
                            (uuid.uuid4().hex, type_, est_id, text, now)).lastrowid
    for e in parties(payload, est_id):
        conn.execute("INSERT OR IGNORE INTO Event_Party (event_id, est_id) VALUES (?, ?)", (event_id, e))
    return event_id


def parties(payload, est_id=None):
    """Every establishment an event concerns: the subject plus any `est_id` / `*_est_id` integer in the payload."""
    out = {est_id} if isinstance(est_id, int) and not isinstance(est_id, bool) else set()
    for k, v in payload.items():
        if (k == "est_id" or k.endswith("_est_id")) and isinstance(v, int) and not isinstance(v, bool):
            out.add(v)
    return sorted(out)


def _event(row):
    payload = json.loads(row["payload"])
    return {"event_id": row["event_id"], "uid": row["uid"], "type": row["type"], "est_id": row["est_id"],
            "parties": parties(payload, row["est_id"]), "payload": payload, "created_at": row["created_at"]}


def backoff(attempts):
    return min(BACKOFF_CAP, BACKOFF_BASE * 2 ** max(0, attempts - 1))


class Subscriber:
    def __init__(self, name, handler, transactional, max_attempts, batch, from_start):
        self.name, self.handler, self.transactional = name, handler, transactional
        self.max_attempts, self.batch, self.from_start = max_attempts, batch, from_start


class Dispatcher:
    def __init__(self):
        self.subs = {}

    def subscribe(self, name, handler, transactional=True, max_attempts=5, batch=100, from_start=False):
        if name in self.subs:
            raise ValueError(f"subscriber '{name}' already registered")
        if max_attempts < 1 or batch < 1:
            raise ValueError("max_attempts and batch must be at least 1")
        self.subs[name] = Subscriber(name, handler, transactional, max_attempts, batch, from_start)

    # ------------------------------------------------------------------ cursors
    def _cursor(self, conn, sub):
        row = conn.execute("SELECT last_event_id FROM Event_Cursor WHERE subscriber = ?", (sub.name,)).fetchone()
        if row is None:                                  # first sight: start at the beginning or at "now" (like Kafka earliest/latest)
            start = 0 if sub.from_start else conn.execute("SELECT COALESCE(MAX(event_id), 0) FROM Event_Outbox").fetchone()[0]
            conn.execute("INSERT OR IGNORE INTO Event_Cursor (subscriber, last_event_id) VALUES (?, ?)", (sub.name, start))
            conn.commit()
            return start
        return row[0]

    def lag(self, conn, name):
        sub = self.subs[name]
        head = conn.execute("SELECT COALESCE(MAX(event_id), 0) FROM Event_Outbox").fetchone()[0]
        return head - self._cursor(conn, sub)

    # ------------------------------------------------------------------ delivery
    def run_once(self, conn, now=None):
        """One pass over every subscriber. Returns {name: {"delivered": n, "failed": n, "dead": n, "waiting": bool}}."""
        now = time.time() if now is None else now
        return {name: self._run_sub(conn, sub, now) for name, sub in self.subs.items()}

    def _run_sub(self, conn, sub, now):
        stats = {"delivered": 0, "failed": 0, "dead": 0, "waiting": False}
        if conn.in_transaction:
            conn.commit()
        try:
            cursor = self._cursor(conn, sub)
            rows = conn.execute("SELECT * FROM Event_Outbox WHERE event_id > ? ORDER BY event_id LIMIT ?", (cursor, sub.batch)).fetchall()
        except dialect.OperationalError as e:
            if not dialect.is_busy(e):
                raise
            conn.rollback()
            stats["waiting"] = True
            return stats
        for row in rows:
            ev = _event(row)
            retry = conn.execute("SELECT attempts, next_attempt FROM Event_Retry WHERE subscriber = ? AND event_id = ?", (sub.name, ev["event_id"])).fetchone()
            if retry is not None and retry["next_attempt"] > now:
                stats["waiting"] = True
                break
            attempts = (retry["attempts"] if retry else 0) + 1
            try:
                if sub.transactional:
                    conn.begin_write("events")
                    sub.handler(conn, ev)
                else:
                    sub.handler(conn, ev)
                    conn.begin_write("events")
                conn.execute("UPDATE Event_Cursor SET last_event_id = ? WHERE subscriber = ?", (ev["event_id"], sub.name))
                conn.execute("DELETE FROM Event_Retry WHERE subscriber = ? AND event_id = ?", (sub.name, ev["event_id"]))
                conn.commit()
                stats["delivered"] += 1
            except dialect.OperationalError as e:
                conn.rollback()
                if dialect.is_busy(e):                    # could not get the write lock: not the handler's fault, try next round
                    stats["waiting"] = True
                    break
                if not self._failed(conn, sub, ev, attempts, e, now, stats):
                    break
            except Exception as e:                        # noqa: BLE001 - any handler failure is a delivery failure
                if conn.in_transaction:
                    conn.rollback()
                if not self._failed(conn, sub, ev, attempts, e, now, stats):
                    break
        return stats

    def _failed(self, conn, sub, ev, attempts, err, now, stats):
        """Record a failed delivery. Returns True if the event was dead-lettered (the cursor moved on), False if it will be retried."""
        msg = f"{type(err).__name__}: {str(err)[:200]}"
        died = False
        conn.begin_write("events")
        if attempts >= sub.max_attempts:
            conn.execute("INSERT INTO Event_Dead (subscriber, event_id, attempts, last_error, died_at) VALUES (?,?,?,?,?) "
                         "ON CONFLICT (subscriber, event_id) DO UPDATE SET attempts = excluded.attempts, last_error = excluded.last_error, died_at = excluded.died_at",
                         (sub.name, ev["event_id"], attempts, msg, now))
            conn.execute("UPDATE Event_Cursor SET last_event_id = ? WHERE subscriber = ?", (ev["event_id"], sub.name))
            conn.execute("DELETE FROM Event_Retry WHERE subscriber = ? AND event_id = ?", (sub.name, ev["event_id"]))
            stats["dead"] += 1
            died = True
        else:
            conn.execute("INSERT INTO Event_Retry (subscriber, event_id, attempts, next_attempt, last_error) VALUES (?,?,?,?,?) "
                         "ON CONFLICT (subscriber, event_id) DO UPDATE SET attempts = excluded.attempts, next_attempt = excluded.next_attempt, last_error = excluded.last_error",
                         (sub.name, ev["event_id"], attempts, now + backoff(attempts), msg))
        conn.commit()
        stats["failed"] += 1
        return died

    def retry_dead(self, conn, name, event_id, now=None):
        """Re-deliver one dead-lettered event right now. On success the dead-letter row is removed. Returns True/False."""
        sub = self.subs[name]
        row = conn.execute("SELECT * FROM Event_Outbox WHERE event_id = ?", (event_id,)).fetchone()
        dead = conn.execute("SELECT 1 FROM Event_Dead WHERE subscriber = ? AND event_id = ?", (name, event_id)).fetchone()
        if row is None or dead is None:
            return False
        try:
            if conn.in_transaction:
                conn.commit()
            if sub.transactional:
                conn.begin_write("events")
            sub.handler(conn, _event(row))
            if not conn.in_transaction:
                conn.begin_write("events")
            conn.execute("DELETE FROM Event_Dead WHERE subscriber = ? AND event_id = ?", (name, event_id))
            conn.commit()
            return True
        except Exception:                                  # noqa: BLE001
            if conn.in_transaction:
                conn.rollback()
            return False


# ---------------------------------------------------------------------------------------------- maintenance and views
def purge(conn, keep_seconds=7 * 86400, now=None):
    """Delete old events that every consumer has passed and none is still retrying. Returns the number removed."""
    now = time.time() if now is None else now
    cur = conn.execute("SELECT MIN(last_event_id) FROM Event_Cursor").fetchone()[0]
    if cur is None:
        return 0
    retry = conn.execute("SELECT MIN(event_id) FROM Event_Retry").fetchone()[0]
    safe = min(cur, (retry - 1) if retry is not None else cur)
    n = conn.execute("DELETE FROM Event_Outbox WHERE event_id <= ? AND created_at < ? AND event_id NOT IN (SELECT event_id FROM Event_Dead)",
                     (safe, now - keep_seconds)).rowcount
    conn.commit()
    return n


def recent(conn, limit=50, est_id=None):
    sql, args = "SELECT * FROM Event_Outbox", []
    if est_id is not None:
        sql, args = sql + " WHERE event_id IN (SELECT event_id FROM Event_Party WHERE est_id = ?)", [est_id]
    sql += " ORDER BY event_id DESC LIMIT ?"
    return [_event(r) for r in conn.execute(sql, args + [max(1, min(int(limit), 500))])]


def status(conn, dispatcher=None):
    out = {"head": conn.execute("SELECT COALESCE(MAX(event_id), 0) FROM Event_Outbox").fetchone()[0],
           "subscribers": {}, "dead_letters": conn.execute("SELECT COUNT(*) FROM Event_Dead").fetchone()[0]}
    for r in conn.execute("SELECT subscriber, last_event_id FROM Event_Cursor"):
        retries = conn.execute("SELECT COUNT(*) FROM Event_Retry WHERE subscriber = ?", (r["subscriber"],)).fetchone()[0]
        out["subscribers"][r["subscriber"]] = {"cursor": r["last_event_id"], "lag": out["head"] - r["last_event_id"], "retrying": retries}
    return out


# ---------------------------------------------------------------------------------------------- Kafka adapter
class KafkaForwarder:
    """A subscriber that publishes each event to Kafka topic `<prefix>.<type>`, keyed by establishment.

    `producer` is anything with kafka-python's `send(topic, key=, value=, headers=)` returning a future with `.get(timeout)`.
    Not transactional (network I/O): at-least-once; consumers de-duplicate on the `event-uid` header / `uid` field.
    NOT run against a real broker in development (none was available); tested with fake producers, including failing ones.
    """
    def __init__(self, producer, topic_prefix="carbonx", timeout=10):
        self.producer, self.prefix, self.timeout = producer, topic_prefix, timeout

    def __call__(self, conn, ev):
        body = json.dumps({"uid": ev["uid"], "type": ev["type"], "est_id": ev["est_id"], "created_at": ev["created_at"], "payload": ev["payload"]},
                          sort_keys=True, separators=(",", ":")).encode("utf-8")
        key = None if ev["est_id"] is None else str(ev["est_id"]).encode("ascii")
        fut = self.producer.send(f"{self.prefix}.{ev['type']}", key=key, value=body, headers=[("event-uid", ev["uid"].encode("ascii"))])
        if hasattr(fut, "get"):
            fut.get(timeout=self.timeout)                  # raises on broker error/timeout -> the dispatcher retries


def kafka_producer_from_env(env=None):
    """A kafka-python producer if KAFKA_BOOTSTRAP is set and the package is installed, else None. Never raises."""
    import os
    env = os.environ if env is None else env
    servers = env.get("KAFKA_BOOTSTRAP", "").strip()
    if not servers:
        return None
    try:
        from kafka import KafkaProducer                    # optional dependency: pip install kafka-python
        return KafkaProducer(bootstrap_servers=servers.split(","), acks="all", retries=3, linger_ms=5)
    except Exception:                                      # noqa: BLE001
        return None
