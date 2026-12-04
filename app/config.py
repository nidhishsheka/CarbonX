import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class Config:
    # A SQLite file path, or a PostgreSQL URL (postgresql://user:password@host:5432/dbname).
    # CARBONX_DB wins; DATABASE_URL is what Render, Heroku, Railway, Fly and Neon set for you.
    DATABASE = os.environ.get("CARBONX_DB") or os.environ.get("DATABASE_URL") or os.path.join(BASE_DIR, "cc.db")
    # In production set SECRET_KEY; the app refuses to start with the dev key unless debug/testing.
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-change-me")
    CSRF_ENABLED = True
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = os.environ.get("CARBONX_HTTPS", "0") == "1"
    BEHIND_PROXY = os.environ.get("CARBONX_BEHIND_PROXY", "0") == "1"   # trust ONE proxy's X-Forwarded-* headers
    DEMO_MODE = os.environ.get("CARBONX_DEMO", "0") == "1"
    INLINE_EVENTS = os.environ.get("CARBONX_INLINE_EVENTS", "1") == "1"    # deliver in-app notifications inside web requests; set 0 when a worker runs
    WEBHOOK_ALLOW_HTTP = os.environ.get("CARBONX_WEBHOOK_ALLOW_HTTP", "0") == "1"   # development only
    CHAIN_RPC_URL = os.environ.get("CARBONX_CHAIN_RPC")             # ledger anchoring is off unless both are set (see README)
    CHAIN_CONTRACT = os.environ.get("CARBONX_CHAIN_CONTRACT")
    MAX_CONTENT_LENGTH = 1_000_000
    EVIDENCE_DIR = os.environ.get("CARBONX_EVIDENCE_DIR")           # where uploaded evidence documents are kept; default: beside the database file
