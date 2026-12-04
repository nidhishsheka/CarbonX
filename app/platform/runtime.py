"""Wiring: which consumers exist, and the periodic jobs a worker process runs."""
import time

from ..db import connect
from ..chain import anchoring, cycle
from ..chain.backend import ChainError
from ..services import auction
from . import events, monitor, notify, ratelimit


def build_dispatcher(config=None, include_external=True, post=None, kafka_producer=None):
    """Notifications are transactional and cheap, so they may also run inside web requests (include_external=False);
    webhooks and Kafka do network I/O and belong in the worker."""
    config = config or {}
    d = events.Dispatcher()
    d.subscribe("notifications", notify.notifier, transactional=True)
    if include_external:
        d.subscribe("webhooks", notify.make_webhook_handler(post=post or notify.default_post, allow_http=config.get("WEBHOOK_ALLOW_HTTP", False)), transactional=False)
        producer = kafka_producer if kafka_producer is not None else events.kafka_producer_from_env()
        if producer is not None:
            d.subscribe("kafka", events.KafkaForwarder(producer, config.get("KAFKA_TOPIC_PREFIX", "carbonx")), transactional=False, from_start=False)
    return d


class Worker:
    """One tick = expire auctions, (every `monitor_every` s) scan for state changes, deliver events, housekeeping."""
    def __init__(self, path, config=None, monitor_every=300, dispatcher=None, clock=time.time, anchor_every=60, chain=None, credit_chain=None):
        self.path, self.config, self.monitor_every, self.clock = path, config or {}, monitor_every, clock
        self.anchor_every, self._last_anchor, self._chain = anchor_every, None, chain
        self._credit_chain = credit_chain
        self.dispatcher = dispatcher or build_dispatcher(self.config)
        self._last_monitor = None
        self._last_housekeeping = None

    def tick(self):
        now = self.clock()
        conn = connect(self.path)
        out = {}
        try:
            try:
                out["expired_auctions"] = auction.expire_due(conn)
            except Exception as e:                                         # noqa: BLE001 - one failing job must not stop the others
                out["expired_auctions_error"] = f"{type(e).__name__}"
            if self._last_monitor is None or now - self._last_monitor >= self.monitor_every:
                try:
                    out["monitor"] = monitor.scan(conn, now=now)
                    self._last_monitor = now
                except Exception as e:                                     # noqa: BLE001
                    out["monitor_error"] = f"{type(e).__name__}: {str(e)[:100]}"
                    self._last_monitor = now
            if self._last_anchor is None or now - self._last_anchor >= self.anchor_every:
                self._last_anchor = now
                out.update(self._anchor(conn, now))
                out.update(self._anchor_credits(conn, now))
            out["delivery"] = self.dispatcher.run_once(conn, now=now)
            if self._last_housekeeping is None or now - self._last_housekeeping >= 3600:
                out["purged_buckets"] = ratelimit.purge(conn, now=now)
                out["purged_events"] = events.purge(conn, now=now)
                self._last_housekeeping = now
        finally:
            conn.close()
        return out

    def _anchor(self, conn, now):
        """Ledger anchoring is optional: no chain configured -> no work. A broken chain must never stop the other jobs."""
        try:
            if self._chain is None:
                self._chain = anchoring.backend_from_config(self.config)
            if self._chain is None:
                return {}
            return {"anchoring": cycle.run(conn, self._chain, now, anchoring.settings(self.config))}
        except ChainError as e:
            return {"anchoring_error": str(e)[:120]}
        except Exception as e:                                             # noqa: BLE001
            return {"anchoring_error": f"{type(e).__name__}: {str(e)[:100]}"}

    def _anchor_credits(self, conn, now):
        """The credit-lifecycle history (issue, transfer, retire) is anchored on its own contract, when one is configured."""
        try:
            if self._credit_chain is None:
                self._credit_chain = anchoring.backend_from_config(self.config, which="credits")
            if self._credit_chain is None:
                return {}
            return {"anchoring_credits": cycle.run(conn, self._credit_chain, now, anchoring.settings(self.config), source=anchoring.CREDITS)}
        except ChainError as e:
            return {"anchoring_credits_error": str(e)[:120]}
        except Exception as e:                                             # noqa: BLE001
            return {"anchoring_credits_error": f"{type(e).__name__}: {str(e)[:100]}"}

    def run(self, interval=2.0, stop=lambda: False):
        while not stop():
            self.tick()
            time.sleep(interval)
