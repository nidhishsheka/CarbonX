"""Token-bucket rate limiting, stored in the database.

A bucket holds up to `capacity` tokens and refills at `refill_per_sec`. Each request takes one. A burst up to
`capacity` is allowed; the long-run rate is `refill_per_sec`. The take is one BEGIN IMMEDIATE transaction, so two
workers cannot both spend the last token. `now` is injectable for tests.

Limits of this design (stated, not hidden): every limited request writes to SQLite, which serialises writers. That is
fine for this platform's scale; at higher volume the same `take()` contract is meant to be replaced by Redis or a
PostgreSQL row lock (Phase 11).
"""
import math
from .. import dialect
import time
from collections import namedtuple

Decision = namedtuple("Decision", "allowed limit remaining retry_after reset")


def take(conn, bucket, capacity, refill_per_sec, cost=1.0, now=None):
    if not (capacity >= 1 and refill_per_sec > 0 and cost > 0):
        raise ValueError("capacity >= 1, refill > 0 and cost > 0 are required")
    now = time.time() if now is None else now
    if conn.in_transaction:
        conn.commit()
    try:
        conn.begin_write("ratelimit:" + bucket)
    except dialect.OperationalError:
        return Decision(False, int(capacity), 0, 1, 1)        # cannot get the lock in time: fail closed, ask to retry
    try:
        row = conn.execute("SELECT tokens, updated FROM Rate_Bucket WHERE bucket = ?", (bucket,)).fetchone()
        tokens = capacity if row is None else min(capacity, row["tokens"] + max(0.0, now - row["updated"]) * refill_per_sec)
        allowed = tokens >= cost
        if allowed:
            tokens -= cost
        conn.execute("INSERT INTO Rate_Bucket (bucket, tokens, updated) VALUES (?, ?, ?) "
                     "ON CONFLICT(bucket) DO UPDATE SET tokens = excluded.tokens, updated = excluded.updated", (bucket, tokens, now))
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    retry = 0 if allowed else math.ceil((cost - tokens) / refill_per_sec)
    reset = math.ceil((capacity - tokens) / refill_per_sec)
    return Decision(allowed, int(capacity), int(tokens), retry, reset)


def purge(conn, older_than_seconds=86400, now=None):
    """Drop buckets that have been idle long enough to be full again anyway."""
    now = time.time() if now is None else now
    n = conn.execute("DELETE FROM Rate_Bucket WHERE updated < ?", (now - older_than_seconds,)).rowcount
    conn.commit()
    return n


def peek(conn, bucket, capacity, refill_per_sec, now=None):
    """Tokens currently available, without spending any."""
    now = time.time() if now is None else now
    row = conn.execute("SELECT tokens, updated FROM Rate_Bucket WHERE bucket = ?", (bucket,)).fetchone()
    return capacity if row is None else min(capacity, row["tokens"] + max(0.0, now - row["updated"]) * refill_per_sec)
