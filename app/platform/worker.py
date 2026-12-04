"""Background worker:  python -m app.platform.worker --db cc.db [--interval 2] [--monitor-every 300] [--once]

Runs the jobs the web processes should not: webhook and Kafka delivery, ledger anchoring (when a chain is configured), the monitor that turns risk/limit/ledger changes
into events, auction expiry and housekeeping. Safe to run alongside the web app (all coordination is through the database);
run ONE worker per database unless you accept duplicate monitor scans.
"""
import argparse
import json
import os
import signal
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from app import dialect                               # noqa: E402
from app.config import Config                      # noqa: E402
from app.db import connect, ensure_platform_schema  # noqa: E402
from app.platform.runtime import Worker            # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", default=Config.DATABASE)
    ap.add_argument("--interval", type=float, default=2.0, help="seconds between ticks")
    ap.add_argument("--monitor-every", type=float, default=300.0, help="seconds between monitor scans")
    ap.add_argument("--anchor-every", type=float, default=60.0, help="seconds between ledger-anchoring cycles (needs CARBONX_CHAIN_RPC and CARBONX_CHAIN_CONTRACT)")
    ap.add_argument("--once", action="store_true", help="run one tick, print the result, exit")
    ap.add_argument("--allow-http-webhooks", action="store_true", help="development only: permit http:// webhook URLs")
    a = ap.parse_args(argv)
    if not dialect.is_url(a.db) and not os.path.exists(a.db):
        ap.error(f"database not found: {a.db}")
    conn = connect(a.db)
    try:
        ensure_platform_schema(conn)
    finally:
        conn.close()
    w = Worker(a.db, {"WEBHOOK_ALLOW_HTTP": a.allow_http_webhooks}, monitor_every=a.monitor_every, anchor_every=a.anchor_every)
    if a.once:
        print(json.dumps(w.tick(), indent=2, default=str))
        return 0
    stop = {"now": False}
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.update(now=True))
    print(f"worker running on {a.db} (Ctrl-C to stop)", flush=True)
    w.run(a.interval, stop=lambda: stop["now"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
