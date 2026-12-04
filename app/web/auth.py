from .. import dialect

from flask import Blueprint, abort, current_app, redirect, render_template, request

from ..auth import (admin_required, create_user, get_user_by_name, login_user,
                    logout_user, safe_next_url, validate_credentials, verify_password)
from .. import throttle
from ..db import get_db

bp = Blueprint("auth", __name__)


@bp.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        ip = request.remote_addr or "unknown"
        conn = get_db()
        try:
            if throttle.login_locked(conn, current_app.config, username, ip):
                resp = current_app.make_response((render_template(
                    "login.html", error="Too many failed attempts. Please wait a few minutes and try again."), 429))
                resp.headers["Retry-After"] = str(60 * throttle.DEFAULTS["LOGIN_WINDOW_MINUTES"])
                return resp
            user = get_user_by_name(conn, username)
            ok = verify_password(user, password)
            if ok:
                throttle.clear_failures(conn, username, ip)
            else:
                throttle.record(conn, "login_fail", ip, username)    # unknown users are counted too
        finally:
            conn.close()
        if ok:
            login_user(user)
            return redirect(safe_next_url(request.args.get("next")))
        error = "Invalid username or password."  # same message for both cases
    return render_template("login.html", error=error), (401 if error else 200)


@bp.route("/signup", methods=["GET", "POST"])
def signup():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        error = validate_credentials(username, password)
        if error is None and password != request.form.get("confirm", ""):
            error = "Passwords do not match."
        if error is None:
            conn = get_db()
            ip = request.remote_addr or "unknown"
            if throttle.signup_locked(conn, current_app.config, ip):
                conn.close()
                return render_template("signup.html", error="Too many sign-ups from this address. Please try again later."), 429
            throttle.record(conn, "signup", ip)
            try:
                # Self-signup is ALWAYS a company user with no establishment.
                # Admins are created by the seed script / promoted by an admin.
                user_id = create_user(conn, username, password, role="company")
                conn.commit()
            except dialect.IntegrityError:
                error = "That username is taken."
            finally:
                conn.close()
            if error is None:
                login_user({"user_id": user_id})
                return redirect("/")
    return render_template("signup.html", error=error), (400 if error else 200)


@bp.route("/logout", methods=["POST"])
def logout():
    logout_user()
    return redirect("/login")


@bp.route("/admin/users", methods=["GET", "POST"])
@admin_required
def admin_users():
    conn = get_db()
    try:
        if request.method == "POST":
            user_id = int(request.form["user_id"])
            role = request.form["role"]
            est_raw = request.form.get("est_id") or None
            if role not in ("admin", "company"):
                abort(400)
            conn.execute("UPDATE App_User SET role = ?, est_id = ? WHERE user_id = ?",
                         (role, int(est_raw) if est_raw else None, user_id))
            conn.commit()
            return redirect("/admin/users")

        users = conn.execute("""
            SELECT u.user_id, u.username, u.role, u.est_id, e.est_name, u.created_at
            FROM App_User u LEFT JOIN Establishment e ON u.est_id = e.est_id
            ORDER BY u.created_at DESC
        """).fetchall()
        establishments = conn.execute(
            "SELECT est_id, est_name FROM Establishment ORDER BY est_name").fetchall()
        return render_template("admin_users.html", users=users, establishments=establishments)
    finally:
        conn.close()
