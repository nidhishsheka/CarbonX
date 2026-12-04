"""The signed-in user's own page: who they are, which company they act for, and where their credits and records stand."""
from flask import Blueprint, flash, g, redirect, render_template, request, url_for

from ..auth import hash_password, login_required, verify_password
from ..db import get_db
from ..services import credits as C
from ..services import compliance as K
from ..services import emission_calc as EC
import datetime

bp = Blueprint("account", __name__)


def summary(conn, user):
    """Everything the page shows, as plain data. A company user without an establishment, and an admin, get a smaller page."""
    uid, est = user["user_id"], user["est_id"]
    out = {"username": user["username"], "role": user["role"], "since": (user["created_at"] or "")[:10], "company": None}
    out["api_keys"] = conn.execute("SELECT COUNT(*) FROM Api_Key WHERE user_id = ? AND revoked_at IS NULL", (uid,)).fetchone()[0]
    out["unread"] = conn.execute("SELECT COUNT(*) FROM Notification WHERE user_id = ? AND read_at IS NULL", (uid,)).fetchone()[0]
    if est is None:
        return out
    row = conn.execute("SELECT est_name, est_type, location FROM Establishment WHERE est_id = ?", (est,)).fetchone()
    if row is None:
        return out
    base = conn.execute("SELECT baseline_year, baseline_emission_kg FROM Baseline_Emission WHERE est_id = ? ORDER BY baseline_year DESC LIMIT 1", (est,)).fetchone()
    plant = conn.execute("SELECT capacity_t, commissioned_year, fuel_type FROM Plant_Profile WHERE est_id = ?", (est,)).fetchone()
    colleagues = [r[0] for r in conn.execute("SELECT username FROM App_User WHERE est_id = ? AND user_id <> ? ORDER BY username", (est, uid)).fetchall()]
    bal = C.balance(conn, est)
    pending = conn.execute("SELECT COUNT(*) FROM Credit_Request WHERE est_id = ? AND status = 'pending'", (est,)).fetchone()[0]
    counts = EC.state_counts(conn, est)
    out["company"] = {
        "est_id": est, "name": row["est_name"], "type": row["est_type"], "location": row["location"],
        "baseline_year": base["baseline_year"] if base else None, "baseline_kg": base["baseline_emission_kg"] if base else None,
        "plant": dict(plant) if plant else None, "colleagues": colleagues,
        "held": bal["held"], "retired": bal["retired"], "pending": pending, "sources": bal["held_by_source"],
        "position": K.position(conn, est, datetime.date.today().year), "records": sum(counts.values()), "verified": counts["verified"], "needs_evidence": counts["no_evidence"],
    }
    return out


@bp.route("/account")
@login_required
def account():
    conn = get_db()
    try:
        return render_template("account.html", a=summary(conn, g.user))
    finally:
        conn.close()


@bp.post("/account/password")
@login_required
def change_password():
    current, new, again = (request.form.get(k, "") for k in ("current", "new", "confirm"))
    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM App_User WHERE user_id = ?", (g.user["user_id"],)).fetchone()
        if not verify_password(row, current):
            flash("The current password is not right.", "error")
        elif len(new) < 8:
            flash("The new password must be at least 8 characters.", "error")
        elif new != again:
            flash("The two new passwords don't match.", "error")
        elif new == current:
            flash("Choose a password you haven't used here before.", "error")
        else:
            conn.execute("UPDATE App_User SET password_hash = ? WHERE user_id = ?", (hash_password(new), row["user_id"]))
            conn.commit()
            flash("Password changed.", "success")
    finally:
        conn.close()
    return redirect(url_for("account.account"))
