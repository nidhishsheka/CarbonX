from flask import Flask, g, jsonify, request
from werkzeug.middleware.proxy_fix import ProxyFix

from .auth import init_auth
from .config import Config
from .db import get_db, init_db
from .platform.gateway import init_gateway
from .web import register_blueprints


def create_app(config=None, service="all"):
    app = Flask(__name__)  # templates/ and static/ live inside app/
    app.config.from_object(Config)
    if config:
        app.config.update(config)

    if app.config["SECRET_KEY"] == "dev-change-me" and not (app.debug or app.testing) \
            and not app.config.get("ALLOW_DEV_KEY"):
        raise RuntimeError("Set the SECRET_KEY environment variable before running in production.")

    have = set(app.jinja_loader.list_templates())
    missing = [t for t in ("base.html", "login.html", "signup.html", "dashboard.html") if t not in have]
    if missing:
        raise RuntimeError("This CarbonX folder is incomplete: missing app/templates/" + ", ".join(missing) + ". Extract the zip into a fresh, empty folder "
                           "(do not copy it over an older copy) and run again from the folder that contains wsgi.py.")

    if app.config.get("BEHIND_PROXY"):
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

    @app.before_request
    def _document_upload_limit():
        """Only the evidence-document route may carry more than the default 1 MB; this runs before the CSRF check reads the form."""
        from flask import request
        from .services.evidence_store import MAX_BYTES
        if request.method == "POST" and request.path.startswith("/accounting/") and request.path.endswith("/evidence-file"):
            request.max_content_length = MAX_BYTES + 200_000

    init_db(app)
    init_auth(app)
    if service not in ("all", "api"):
        raise ValueError("service must be 'all' or 'api'")
    init_gateway(app)
    register_blueprints(app, service)
    app.config.setdefault("SERVICE", service)

    @app.after_request
    def deliver_events(resp):
        """Single-process deployments: let a successful write deliver in-app notifications straight away. Only the cheap,
        transactional consumers run here; webhooks and Kafka belong to the worker (python -m app.platform.worker)."""
        if request.method == "POST" and resp.status_code < 400 and app.config.get("INLINE_EVENTS", True):
            try:
                from .platform.runtime import build_dispatcher
                conn = get_db()
                try:
                    build_dispatcher(app.config, include_external=False).run_once(conn)
                finally:
                    conn.close()
            except Exception:                  # noqa: BLE001 - never turn a successful request into an error
                app.logger.exception("inline event delivery failed")
        return resp

    @app.get("/healthz")
    def healthz():
        """Liveness/readiness for the host: public, no data, just 'can we reach the database'."""
        try:
            conn = get_db()
            try:
                conn.execute("SELECT 1").fetchone()
            finally:
                conn.close()
        except Exception:                      # noqa: BLE001
            return jsonify(status="unavailable"), 503
        return jsonify(status="ok")

    @app.after_request
    def security_headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        resp.headers.setdefault("Permissions-Policy", "geolocation=(), microphone=(), camera=()")
        if app.config.get("SESSION_COOKIE_SECURE"):
            resp.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
        if request.endpoint != "static" and g.get("user") is not None:
            resp.headers["Cache-Control"] = "no-store"        # signed-in pages must not linger in caches/back button
        return resp

    return app
