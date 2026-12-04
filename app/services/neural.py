"""Neural forecasting lab service: runs the chronological backtest in a background thread, caches the result beside the database.

A lab run takes seconds to minutes, so a web request never waits for it: POST starts a job, the page polls its status, and the
finished result is cached as JSON keyed by a fingerprint of the data and the configuration. Changed data => the cache no longer
matches and the page says so, rather than showing numbers for data that is gone.
"""
import hashlib
import json
import os
import tempfile
import threading
import time

from .. import dialect
from ..db import connect
from ..intelligence import dataset as D
from ..neural import backtest as BT
from ..neural import windows as WN
from .jsonutil import clean

PRESETS = {
    "quick": {"hidden": 8, "epochs": 12, "n_seeds": 1, "n_folds": 3, "scaling": False},
    "full": {"hidden": 16, "epochs": 40, "n_seeds": 2, "n_folds": 3, "scaling": True},
}
_LOCK = threading.Lock()
_JOB = {"state": "idle", "message": "", "started": None, "finished": None, "preset": None, "error": None}


def cache_path(db_path):
    """Beside a SQLite file; for a PostgreSQL URL (nothing to sit beside) a per-database file in the cache directory.
    It is only a cache: losing it costs one re-run of the lab."""
    if dialect.is_url(db_path):
        base = os.environ.get("CARBONX_CACHE_DIR") or tempfile.gettempdir()
        return os.path.join(base, "carbonx-neural-" + hashlib.sha256(dialect.redact(db_path).encode()).hexdigest()[:16] + ".json")
    return str(db_path) + ".neural.json"


def fingerprint(conn):
    row = conn.execute("SELECT COUNT(*), COALESCE(SUM(production_t + electricity_kwh + fuel_gj), 0) FROM Ops_Period").fetchone()
    return f"{int(row[0])}:{round(float(row[1]), 3)}"


def status():
    with _LOCK:
        return dict(_JOB)


def load_cached(db_path, conn=None):
    """-> (result or None, stale flag)."""
    try:
        with open(cache_path(db_path)) as f:
            res = json.load(f)
    except (OSError, ValueError):
        return None, False
    stale = False
    if conn is not None:
        stale = res.get("fingerprint") != fingerprint(conn)
    return res, stale


def run_lab(conn, preset="quick", progress=None):
    """Synchronous: returns the cleaned result dict (also used by tests and the CLI)."""
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {sorted(PRESETS)}")
    cfg = PRESETS[preset]
    panel = D.build_panel(conn)
    if panel.empty:
        raise ValueError("There are no plant-month records to forecast.")
    W = WN.make_windows(panel)
    res = BT.run_backtest(W, hidden=cfg["hidden"], epochs=cfg["epochs"], n_seeds=cfg["n_seeds"], n_folds=cfg["n_folds"], progress=progress)
    if cfg["scaling"]:
        res["scaling"] = BT.scaling_study(W)
    res.update(preset=preset, fingerprint=fingerprint(conn), plants=int(len(set(W.est_id.tolist()))), windows=int(len(W)),
               window_months=WN.WINDOW, step_features=WN.STEP_FEATURES, known_features=WN.KNOWN_FEATURES, available=True)
    return clean(res, nd=5)


def _job(db_path, preset):
    def progress(msg, secs):
        with _LOCK:
            _JOB["message"] = f"{msg} ({secs:.0f}s)"
    try:
        conn = connect(db_path)
        try:
            res = run_lab(conn, preset, progress)
        finally:
            conn.close()
        tmp = cache_path(db_path) + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f, allow_nan=False)
        os.replace(tmp, cache_path(db_path))
        with _LOCK:
            _JOB.update(state="done", finished=time.time(), message="finished", error=None)
    except Exception as e:                                   # report, never crash the worker thread silently
        with _LOCK:
            _JOB.update(state="error", finished=time.time(), error=str(e), message="failed")


def start(db_path, preset="quick"):
    """Start a background run unless one is already running. -> (started, status)."""
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {sorted(PRESETS)}")
    with _LOCK:
        if _JOB["state"] == "running":
            return False, dict(_JOB)
        _JOB.update(state="running", message="starting", started=time.time(), finished=None, preset=preset, error=None)
    t = threading.Thread(target=_job, args=(db_path, preset), daemon=True)
    t.start()
    return True, status()
