"""Operations pages and helpers: plant profile, monthly operational data, and the emission calculator."""
from flask import Blueprint, abort, flash, g, redirect, render_template, request

from ..auth import login_required
from ..db import get_db
from ..services import ops as ops_svc
from ..services.ops import OpsError
from ..twin import specs as S

bp = Blueprint("ops", __name__)


def resolve_est(user, requested):
    """Which establishment this request is about. Returns (est_id, error) where error is None or (message, status).
    Admins may name any establishment; a company is pinned to its own and may not name another."""
    if user["role"] == "admin":
        if requested in (None, ""):
            return None, None
        try:
            return int(requested), None
        except (TypeError, ValueError):
            return None, ("est_id must be an integer", 400)
    if user["est_id"] is None:
        return None, ("your account is not linked to an establishment", 403)
    if requested not in (None, "") and str(requested) != str(user["est_id"]):
        return None, ("you can only access your own establishment", 403)
    return user["est_id"], None


@bp.route("/calculator")
@login_required
def calculator():
    return render_template("calculator.html", sectors=[s for s in S.SECTORS.values()], fuels=list(S.FUEL_FACTORS))


@bp.route("/operations")
@login_required
def operations():
    est_id, err = resolve_est(g.user, request.args.get("est_id"))
    if err:
        abort(err[1], err[0])
    conn = get_db()
    try:
        choices = []
        if g.user["role"] == "admin":
            choices = conn.execute("""SELECT e.est_id, e.est_name FROM Establishment e
                                      ORDER BY (e.est_id IN (SELECT est_id FROM Plant_Profile)) DESC, e.est_name""").fetchall()
            if est_id is None and choices:
                est_id = choices[0]["est_id"]
        est = conn.execute("SELECT est_id, est_name, est_type FROM Establishment WHERE est_id = ?", (est_id,)).fetchone() if est_id else None
        if est is None:
            return render_template("operations.html", est=None, choices=choices, profile=None, periods=[], chart=[], fuels=list(S.FUEL_FACTORS))
        profile = ops_svc.get_profile(conn, est_id)
        periods = ops_svc.periods_with_emissions(conn, est_id)
    finally:
        conn.close()
    chart = [{"period": p["period"], **{k: round(p["emissions"][k] / 1000, 2) for k in
              ("electricity_kg", "fuel_kg", "process_kg", "material_kg", "waste_kg")}} for p in periods]
    return render_template("operations.html", est=est, choices=choices, profile=profile, periods=periods[::-1], chart=chart,
                           fuels=list(S.FUEL_FACTORS), sector=S.sector_spec(est["est_type"]))


def _redirect(est_id):
    return redirect(f"/operations?est_id={est_id}" if g.user["role"] == "admin" else "/operations")


@bp.route("/operations/profile", methods=["POST"])
@login_required
def save_profile():
    est_id, err = resolve_est(g.user, request.form.get("est_id"))
    if err or est_id is None:
        abort(err[1] if err else 400, err[0] if err else "est_id is required")
    conn = get_db()
    try:
        try:
            ops_svc.save_profile(conn, est_id, request.form)
            conn.commit()
            flash("Plant profile saved.", "success")
        except OpsError as e:
            conn.rollback()
            flash(str(e), "error")
    finally:
        conn.close()
    return _redirect(est_id)


@bp.route("/operations/period", methods=["POST"])
@login_required
def save_period():
    est_id, err = resolve_est(g.user, request.form.get("est_id"))
    if err or est_id is None:
        abort(err[1] if err else 400, err[0] if err else "est_id is required")
    conn = get_db()
    try:
        if ops_svc.get_profile(conn, est_id) is None:
            flash("Save the plant profile first: emissions need the plant's fuel type and grid factor.", "error")
        else:
            try:
                ops_svc.save_period(conn, est_id, request.form)
                conn.commit()
                flash(f"{request.form.get('period', '').strip()} recorded.", "success")
            except OpsError as e:
                conn.rollback()
                flash(str(e), "error")
    finally:
        conn.close()
    return _redirect(est_id)
