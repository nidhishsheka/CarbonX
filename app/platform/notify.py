"""Notifications (in-app) and signed webhooks, both driven by the event bus.

In-app: a transactional subscriber turns events into Notification rows for the right users (the establishment's own
users; administrators for platform-level events). UNIQUE(user_id, event_id) makes it idempotent.

Webhooks (outbound HTTP), the places where this goes wrong in practice and what is done about it:
  * SSRF: a customer-supplied URL must never reach internal services. Only https (http only if explicitly allowed for
    development), no credentials in the URL, and EVERY address the host resolves to must be a public one. The check runs
    when the webhook is registered and again at send time, and the connection is made to the address that was checked
    (pinned), so DNS cannot change its answer between the check and the connect. Redirects are never followed.
  * Authenticity: each delivery is signed `v1=HMAC_SHA256(secret, "<timestamp>.<body>")`; receivers can verify with
    `verify_signature`, which also rejects stale timestamps (replay window) and compares in constant time.
  * Duplicates: delivery is at-least-once; every request carries a unique id (`X-CarbonX-Delivery`) and Webhook_Delivery
    remembers which endpoints already received an event, so a retry only goes to the ones that failed.
  * Tenancy: a subscription only ever receives events that concern its own establishment.
Not run against the public internet in development (the sandbox has no outbound access): the HTTP path is covered by tests
with an injected sender and by unit tests of the address checks; the pinned-TLS connection class is exercised only
against a local TLS server in tests.
"""
import hashlib
import hmac
import http.client
import ipaddress
import json
import secrets
import socket
import ssl
import time
from urllib.parse import urlsplit

from .events import EVENT_TYPES

MAX_WEBHOOKS_PER_EST = 5
AUTO_DISABLE_AFTER = 20
SIGNATURE_TOLERANCE = 300
KINDS = tuple(EVENT_TYPES)


class WebhookError(ValueError):
    pass


def _plain(text, limit=200):
    return "".join(c for c in str(text) if c.isprintable() and c not in "<>")[:limit]


# ---------------------------------------------------------------------------------------------- in-app notifications
def _users_of(conn, est_ids):
    ids = [e for e in est_ids if e is not None]
    if not ids:
        return []
    q = ",".join("?" * len(ids))
    return [r[0] for r in conn.execute(f"SELECT user_id FROM App_User WHERE est_id IN ({q}) AND role = 'company'", ids)]


def _admins(conn):
    return [r[0] for r in conn.execute("SELECT user_id FROM App_User WHERE role = 'admin'")]


def _name(conn, est_id):
    r = conn.execute("SELECT est_name FROM Establishment WHERE est_id = ?", (est_id,)).fetchone()
    return _plain(r[0], 80) if r else f"establishment {est_id}"


def compose(conn, ev):
    """-> list of (user_id, title, body) for one event."""
    p, t = ev["payload"], ev["type"]
    out = []
    if t == "trade.executed":
        q, price = f"{p['credits']:,.2f}", f"{p['price']:,.2f}"
        for uid in _users_of(conn, [p["seller_est_id"]]):
            out.append((uid, "Credits sold", f"You sold {q} credits at {price} to {_name(conn, p['buyer_est_id'])} (trade #{p['transaction_id']})."))
        for uid in _users_of(conn, [p["buyer_est_id"]]):
            out.append((uid, "Credits bought", f"You bought {q} credits at {price} from {_name(conn, p['seller_est_id'])} (trade #{p['transaction_id']})."))
    elif t == "risk.band_changed":
        title = f"Carbon risk moved to {_plain(p['to_band'], 20)}"
        body = f"{_name(conn, p['est_id'])}: risk band changed from {_plain(p['from_band'], 20)} to {_plain(p['to_band'], 20)} (score {p['score']})."
        users = _users_of(conn, [p["est_id"]])
        if p["to_band"] in ("High", "Critical"):
            users += _admins(conn)
        out += [(u, title, body) for u in dict.fromkeys(users)]
    elif t == "emission.over_limit":
        body = f"{_name(conn, p['est_id'])} has emitted {p['actual_kg']:,.0f} kg CO2 against an allowed limit of {p['allowed_kg']:,.0f} kg."
        out += [(u, "Emission limit exceeded", body) for u in _users_of(conn, [p["est_id"]])]
    elif t == "compliance.reminder":
        yr, owed, held, left = p["year"], p["owed_t"], p["held_t"], p["days_left"]
        buy = max(0, owed - held)
        when = f"{left} day{'' if left == 1 else 's'} left" if left >= 0 else f"{-left} day{'' if left == -1 else 's'} overdue"
        title = f"{owed} credits still owed for {yr} ({when})"
        body = (f"{_name(conn, p['est_id'])} must surrender {owed} credits to be carbon neutral for {yr}. It holds {held}"
                + (f", so it needs to buy {buy} more. Open Carbon neutrality to cover the shortfall." if buy else ". Open Carbon neutrality to surrender them."))
        users = _users_of(conn, [p["est_id"]])
        if p["milestone"] == "overdue":
            users += _admins(conn)
        out += [(u, title, body) for u in dict.fromkeys(users)]
    elif t == "compliance.closed":
        yr, unmet, carry = p["year"], p["unmet_t"], p["carried_forward_t"]
        if p["status"] == "compliant":
            title, body = f"{yr} closed: carbon neutral", f"{_name(conn, p['est_id'])} met its {yr} obligation. {carry} credits carry forward into {int(yr) + 1}."
        elif p["status"] == "no_report":
            title, body = f"{yr} closed: no emissions reported", f"{_name(conn, p['est_id'])} reported no emission figures for {yr}, which counts as not compliant."
        else:
            title, body = f"{yr} closed: not carbon neutral", f"{_name(conn, p['est_id'])} ended {yr} with {unmet} credits of its obligation unmet."
        users = _users_of(conn, [p["est_id"]])
        if p["status"] != "compliant":
            users += _admins(conn)
        out += [(u, title, body) for u in dict.fromkeys(users)]
    elif t == "compliance.penalty":
        yr = p["year"]
        title = f"{yr} penalty: {p['shortfall_t']} credits to make good"
        body = (f"{_name(conn, p['est_id'])} ended {yr} {p['shortfall_t']} credits short. To settle it, surrender {p['shortfall_t']} credits and pay the fee of {p['fee']:,.2f}. "
                "Selling is suspended until both are done; buying stays open.")
        users = _users_of(conn, [p["est_id"]]) + _admins(conn)
        out += [(u, title, body) for u in dict.fromkeys(users)]
    elif t == "compliance.penalty_settled":
        title, body = f"{p['year']} penalty settled", f"{_name(conn, p['est_id'])} has settled its {p['year']} penalty. Selling is open again."
        out += [(u, title, body) for u in dict.fromkeys(_users_of(conn, [p["est_id"]]) + _admins(conn))]
    elif t == "ledger.verification_failed":
        n = len(p["problems"]) if isinstance(p["problems"], list) else 1
        out += [(u, "Ledger verification failed", f"The trade ledger no longer verifies ({n} problem(s)). Investigate before further trading.") for u in _admins(conn)]
    elif t == "ledger.anchored":
        out += [(u, "Ledger anchored on chain", f"Ledger blocks 1-{p['head_block']} ({p['record_count']} records) are now pinned on chain {p['chain_id']} (root {_plain(p['root'], 12)}...).") for u in _admins(conn)]
    elif t == "ledger.anchor_mismatch":
        w0, w1 = p["window_from"], p["window_to"]
        out += [(u, "Ledger differs from its on-chain anchor",
                 f"The database no longer matches what was anchored on chain: blocks {w0 + 1} to {w1} were changed after they were pinned. Treat the ledger as compromised until explained.") for u in _admins(conn)]
    elif t == "credits.anchored":
        out += [(u, "Credit commitments anchored on chain", f"Credit events 1-{p['head_block']} ({p['record_count']} records: every issue, transfer and retirement) are now pinned on chain {p['chain_id']} (root {_plain(p['root'], 12)}...).") for u in _admins(conn)]
    elif t == "credits.anchor_mismatch":
        w0, w1 = p["window_from"], p["window_to"]
        out += [(u, "Credit records differ from their on-chain anchor",
                 f"The credit-lifecycle history no longer matches what was anchored on chain: events {w0 + 1} to {w1} were changed after they were pinned. Treat the credit registry as compromised until explained.") for u in _admins(conn)]
    return out


def notifier(conn, ev):
    """Event-bus handler (transactional). Respects each user's muted kinds."""
    for uid, title, body in compose(conn, ev):
        pref = conn.execute("SELECT enabled FROM Notification_Pref WHERE user_id = ? AND kind = ?", (uid, ev["type"])).fetchone()
        if pref is not None and not pref["enabled"]:
            continue
        conn.execute("INSERT OR IGNORE INTO Notification (user_id, event_id, kind, title, body) VALUES (?,?,?,?,?)", (uid, ev["event_id"], ev["type"], title, body))


def list_for(conn, user_id, unread_only=False, limit=50):
    sql = "SELECT notification_id, event_id, kind, title, body, created_at, read_at FROM Notification WHERE user_id = ?"
    if unread_only:
        sql += " AND read_at IS NULL"
    sql += " ORDER BY notification_id DESC LIMIT ?"
    return [dict(r) for r in conn.execute(sql, (user_id, max(1, min(int(limit), 200))))]


def unread_count(conn, user_id):
    return conn.execute("SELECT COUNT(*) FROM Notification WHERE user_id = ? AND read_at IS NULL", (user_id,)).fetchone()[0]


def mark_read(conn, user_id, notification_id=None):
    """Mark one (or all, if no id) of the USER'S OWN notifications as read. Returns how many changed."""
    sql, args = "UPDATE Notification SET read_at = CURRENT_TIMESTAMP WHERE user_id = ? AND read_at IS NULL", [user_id]
    if notification_id is not None:
        sql, args = sql + " AND notification_id = ?", args + [notification_id]
    n = conn.execute(sql, args).rowcount
    conn.commit()
    return n


def set_pref(conn, user_id, kind, enabled):
    if kind not in KINDS:
        raise WebhookError(f"unknown notification kind '{_plain(kind, 30)}'")
    conn.execute("INSERT INTO Notification_Pref (user_id, kind, enabled) VALUES (?,?,?) ON CONFLICT(user_id, kind) DO UPDATE SET enabled = excluded.enabled",
                 (user_id, kind, 1 if enabled else 0))
    conn.commit()


def prefs(conn, user_id):
    muted = {r[0] for r in conn.execute("SELECT kind FROM Notification_Pref WHERE user_id = ? AND enabled = 0", (user_id,))}
    return {k: k not in muted for k in KINDS}


# ---------------------------------------------------------------------------------------------- SSRF guard
def _ip_ok(ip):
    ip = ipaddress.ip_address(ip)
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    return ip.is_global and not ip.is_multicast


def validate_url(url, allow_http=False, resolver=None):
    """-> (scheme, host, port, path_with_query, [safe ip strings]); raises WebhookError."""
    if not isinstance(url, str) or not url or len(url) > 500 or any(c in url for c in " \t\r\n\\"):
        raise WebhookError("url must be a single link of at most 500 characters")
    parts = urlsplit(url)
    if parts.scheme not in ("https", "http") or (parts.scheme == "http" and not allow_http):
        raise WebhookError("url must use https")
    if parts.username or parts.password:
        raise WebhookError("url must not contain credentials")
    host = parts.hostname
    if not host:
        raise WebhookError("url has no host")
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        raise WebhookError("url has an invalid port")
    resolver = resolver or socket.getaddrinfo
    try:
        infos = resolver(host, port, type=socket.SOCK_STREAM)
    except OSError:
        raise WebhookError("the host name does not resolve")
    ips = sorted({i[4][0] for i in infos})
    if not ips:
        raise WebhookError("the host name does not resolve")
    for ip in ips:
        if not _ip_ok(ip.split("%")[0]):
            raise WebhookError("url points at a private or reserved address")
    path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    return parts.scheme, host, port, path, ips


# ---------------------------------------------------------------------------------------------- signing
def sign(secret, timestamp, body):
    mac = hmac.new(secret.encode("utf-8"), f"{int(timestamp)}.".encode("ascii") + body, hashlib.sha256).hexdigest()
    return f"v1={mac}"


def verify_signature(secret, timestamp, body, header, now=None, tolerance=SIGNATURE_TOLERANCE):
    """For webhook RECEIVERS. True only if the signature matches and the timestamp is within `tolerance` seconds."""
    now = time.time() if now is None else now
    try:
        ts = int(timestamp)
    except (TypeError, ValueError):
        return False
    if abs(now - ts) > tolerance or not isinstance(header, str) or not isinstance(body, (bytes, bytearray)):
        return False
    return hmac.compare_digest(sign(secret, ts, bytes(body)), header)


# ---------------------------------------------------------------------------------------------- sending
class _PinnedHTTPS(http.client.HTTPSConnection):
    """HTTPS to a specific, already-vetted IP while verifying the certificate for (and sending SNI for) the real host name."""
    def __init__(self, host, ip, port, timeout, context):
        super().__init__(host, port, timeout=timeout, context=context)
        self._ip = ip

    def connect(self):
        sock = socket.create_connection((self._ip, self.port), self.timeout)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


class _PinnedHTTP(http.client.HTTPConnection):
    def __init__(self, host, ip, port, timeout):
        super().__init__(host, port, timeout=timeout)
        self._ip = ip

    def connect(self):
        self.sock = socket.create_connection((self._ip, self.port), self.timeout)


def default_post(url, headers, body, timeout=8, allow_http=False, resolver=None, context=None):
    """POST `body`; returns the HTTP status. Raises WebhookError on a blocked URL, OSError on network trouble. No redirects."""
    scheme, host, port, path, ips = validate_url(url, allow_http, resolver)
    if scheme == "https":
        conn = _PinnedHTTPS(host, ips[0], port, timeout, context or ssl.create_default_context())
    else:
        conn = _PinnedHTTP(host, ips[0], port, timeout)
    try:
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        resp.read(1024)
        return resp.status
    finally:
        conn.close()


def _body(ev):
    return json.dumps({"uid": ev["uid"], "type": ev["type"], "created_at": ev["created_at"], "payload": ev["payload"]},
                      sort_keys=True, separators=(",", ":")).encode("utf-8")


def make_webhook_handler(post=default_post, now=time.time, allow_http=False):
    """Event-bus handler (non-transactional). Raises if any endpoint failed so the bus retries; endpoints that already
    succeeded are remembered in Webhook_Delivery and skipped on the retry."""
    def handler(conn, ev):
        if not ev["parties"]:
            return
        q = ",".join("?" * len(ev["parties"]))
        subs = conn.execute(f"SELECT * FROM Webhook_Sub WHERE active = 1 AND est_id IN ({q}) ORDER BY sub_id", ev["parties"]).fetchall()
        body, failed = _body(ev), []
        for s in subs:
            wanted = [e for e in s["events"].split(",") if e]
            if "*" not in wanted and ev["type"] not in wanted:
                continue
            if conn.execute("SELECT 1 FROM Webhook_Delivery WHERE sub_id = ? AND event_id = ?", (s["sub_id"], ev["event_id"])).fetchone():
                continue
            ts = int(now())
            headers = {"Content-Type": "application/json", "User-Agent": "CarbonX-Webhook/1", "X-CarbonX-Event": ev["type"],
                       "X-CarbonX-Delivery": ev["uid"], "X-CarbonX-Timestamp": str(ts), "X-CarbonX-Signature": sign(s["secret"], ts, body)}
            try:
                status = post(s["url"], headers, body) if post is not default_post else post(s["url"], headers, body, allow_http=allow_http)
                if not 200 <= int(status) < 300:
                    raise WebhookError(f"endpoint answered HTTP {int(status)}")
            except Exception as e:                      # noqa: BLE001
                failed.append(f"sub {s['sub_id']}: {type(e).__name__}")
                conn.execute("UPDATE Webhook_Sub SET failures = failures + 1, active = CASE WHEN failures + 1 >= ? THEN 0 ELSE active END WHERE sub_id = ?",
                             (AUTO_DISABLE_AFTER, s["sub_id"]))
            else:
                conn.execute("INSERT OR IGNORE INTO Webhook_Delivery (sub_id, event_id) VALUES (?, ?)", (s["sub_id"], ev["event_id"]))
                conn.execute("UPDATE Webhook_Sub SET failures = 0 WHERE sub_id = ?", (s["sub_id"],))
            conn.commit()
        if failed:
            raise WebhookError("; ".join(failed))
    return handler


# ---------------------------------------------------------------------------------------------- subscription management
def create_webhook(conn, est_id, url, events, created_by=None, allow_http=False, resolver=None):
    """Returns {"sub_id", "url", "events", "secret"} - the secret is shown once. Commits."""
    validate_url(url, allow_http, resolver)
    if events in (None, "", "*"):
        events = ["*"]
    if isinstance(events, str):
        events = [e for e in events.split(",") if e]
    if not isinstance(events, list) or not events or any(e != "*" and e not in KINDS for e in events):
        raise WebhookError("events must be '*' or a list of: " + ", ".join(KINDS))
    n = conn.execute("SELECT COUNT(*) FROM Webhook_Sub WHERE est_id = ? AND active = 1", (est_id,)).fetchone()[0]
    if n >= MAX_WEBHOOKS_PER_EST:
        raise WebhookError(f"at most {MAX_WEBHOOKS_PER_EST} active webhooks per establishment")
    secret = "whsec_" + secrets.token_urlsafe(32)
    ev = ",".join(dict.fromkeys(events))
    sub_id = conn.execute("INSERT INTO Webhook_Sub (est_id, url, secret, events, created_by) VALUES (?,?,?,?,?)", (est_id, url, secret, ev, created_by)).lastrowid
    conn.commit()
    return {"sub_id": sub_id, "url": url, "events": ev.split(","), "secret": secret}


def list_webhooks(conn, est_id):
    return [{"sub_id": r["sub_id"], "url": r["url"], "events": r["events"].split(","), "active": bool(r["active"]), "failures": r["failures"], "created_at": r["created_at"]}
            for r in conn.execute("SELECT * FROM Webhook_Sub WHERE est_id = ? ORDER BY sub_id", (est_id,))]


def delete_webhook(conn, est_id, sub_id):
    n = conn.execute("DELETE FROM Webhook_Sub WHERE sub_id = ? AND est_id = ?", (sub_id, est_id)).rowcount
    conn.commit()
    if n != 1:
        raise WebhookError("webhook not found")
