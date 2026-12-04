"""Authentication, role checks and CSRF protection."""
import functools
import hmac
import secrets

from flask import abort, g, jsonify, redirect, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

from .db import get_db

SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


# ---------- passwords / users ----------
def hash_password(password):
    # PBKDF2-SHA256 + per-user salt. Explicit on purpose: Werkzeug's default (scrypt) is missing
    # from Python builds linked against LibreSSL, e.g. the macOS system Python 3.9.
    return generate_password_hash(password, method="pbkdf2:sha256")


def verify_password(user_row, password):
    return user_row is not None and check_password_hash(user_row["password_hash"], password)


def get_user_by_name(conn, username):
    return conn.execute("SELECT * FROM App_User WHERE username = ?", (username,)).fetchone()


def create_user(conn, username, password, role="company", est_id=None):
    cur = conn.execute(
        "INSERT INTO App_User (username, password_hash, role, est_id) VALUES (?,?,?,?)",
        (username, hash_password(password), role, est_id),
    )
    return cur.lastrowid


def validate_credentials(username, password):
    if not (3 <= len(username) <= 32) or not username.replace("_", "").replace(".", "").isalnum():
        return "Username must be 3-32 characters: letters, numbers, '.' or '_'."
    if len(password) < 8:
        return "Password must be at least 8 characters."
    return None


# ---------- request-scoped user ----------
def load_current_user():
    g.user = None
    if request.endpoint == "static":
        return                     # no database hit per CSS/JS file
    uid = session.get("user_id")
    if uid is None:
        return
    conn = get_db()
    try:
        g.user = conn.execute("SELECT * FROM App_User WHERE user_id = ?", (uid,)).fetchone()
    finally:
        conn.close()
    if g.user is None:
        session.clear()  # user was deleted


def login_user(user_row):
    session.clear()  # prevents session fixation
    session["user_id"] = user_row["user_id"]
    session.permanent = False


def logout_user():
    session.clear()


def safe_next_url(target):
    """Only allow same-site relative redirects (no open redirect)."""
    if target and target.startswith("/") and not target.startswith("//") and "\\" not in target:
        return target
    return "/"


# ---------- decorators ----------
def login_required(view):
    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        if g.user is None:
            return redirect(url_for("auth.login", next=request.full_path.rstrip("?")))
        return view(*args, **kwargs)
    return wrapped


def api_login_required(view):
    """Like login_required, but answers with JSON 401 instead of redirecting to the login page."""
    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        if g.user is None:
            return jsonify(error="authentication required"), 401
        return view(*args, **kwargs)
    return wrapped


def api_admin_required(view):
    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        if g.user is None:
            return jsonify(error="authentication required"), 401
        if g.user["role"] != "admin":
            return jsonify(error="administrator access required"), 403
        auth = g.get("auth")
        if auth is not None and "admin" not in auth["scopes"]:
            return jsonify(error="this key does not have the 'admin' scope"), 403
        return view(*args, **kwargs)
    return wrapped


def api_session_required(view):
    """Signed-in browser session only. API keys and tokens are refused, so a stolen key cannot mint more keys or webhooks."""
    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        if g.user is None:
            return jsonify(error="authentication required"), 401
        if g.get("auth") is not None:
            return jsonify(error="this action needs a signed-in session, not an API key"), 403
        return view(*args, **kwargs)
    return wrapped


def role_required(*roles):
    def deco(view):
        @functools.wraps(view)
        @login_required
        def wrapped(*args, **kwargs):
            if g.user["role"] not in roles:
                abort(403)
            return view(*args, **kwargs)
        return wrapped
    return deco


admin_required = role_required("admin")


def acting_est_id(form_value):
    """Which establishment this request may act for.
    Companies are pinned to their own; admins may choose (form_value)."""
    if g.user["role"] == "admin":
        return int(form_value)
    if g.user["est_id"] is None:
        abort(403, "Your account is not linked to an establishment yet.")
    return g.user["est_id"]


# ---------- CSRF ----------
def csrf_token():
    if "_csrf" not in session:
        session["_csrf"] = secrets.token_urlsafe(32)
    return session["_csrf"]


def has_api_credentials():
    """An explicit credential header. A browser never attaches one on its own, so such a request is not a CSRF risk;
    the gateway then authenticates ONLY from that credential and ignores any session cookie."""
    return request.path.startswith("/api/") and (request.headers.get("Authorization", "").startswith("Bearer ") or bool(request.headers.get("X-API-Key")))


def check_csrf(app):
    if not app.config.get("CSRF_ENABLED", True) or request.method in SAFE_METHODS or has_api_credentials() or request.path == "/api/v1/audit/verify":
        return
    sent = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token", "")
    expected = session.get("_csrf", "")
    if not expected or not hmac.compare_digest(sent, expected):
        abort(400, "Invalid or missing CSRF token.")


def init_auth(app):
    app.before_request(load_current_user)
    app.before_request(lambda: check_csrf(app))
    app.jinja_env.globals["csrf_token"] = csrf_token

    @app.context_processor
    def inject_user():
        user = g.get("user")
        unread = 0
        if user is not None and not request.path.startswith("/static"):
            conn = get_db()
            try:
                unread = conn.execute("SELECT COUNT(*) FROM Notification WHERE user_id = ? AND read_at IS NULL", (user["user_id"],)).fetchone()[0]
            except Exception:                      # noqa: BLE001 - nav badge must never break a page
                unread = 0
            finally:
                conn.close()
        return {"current_user": user, "unread_notifications": unread}
