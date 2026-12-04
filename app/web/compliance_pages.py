"""The annual neutrality page: where a company stands for a year, surrender credits against a deficit, and (administrator) close the year."""
import datetime

from flask import Blueprint, abort, flash, g, redirect, render_template, request, url_for

from ..auth import admin_required, login_required
from ..db import get_db
from ..services import compliance as K

bp = Blueprint("compliance_pages", __name__)

STATUS_LABEL = {"neutral": "Carbon neutral", "compliant": "Compliant", "open": "Deficit to cover", "overdue": "Overdue", "non_compliant": "Not compliant",
                "no_report": "No figures reported", "no_baseline": "No baseline set", "no_data": "No figures yet"}


def _year():
    y = request.values.get("year", type=int)
    return y if y and 2000 <= y <= 2200 else datetime.date.today().year


@bp.route("/compliance")
@login_required
def page():
    conn = get_db()
    try:
        year, admin = _year(), g.user["role"] == "admin"
        if admin:
            rows = K.overview(conn, year)
            counts = {}
            for r in rows:
                counts[r["status"]] = counts.get(r["status"], 0) + 1
            return render_template("compliance.html", admin=True, year=year, years=K.years(conn), rows=rows, counts=counts, labels=STATUS_LABEL,
                                   can_close=datetime.date.today() > K.deadline(year), deadline=K.deadline(year).isoformat(),
                                   open_n=sum(1 for r in rows if not r["closed"]), penalties=K.penalties(conn, open_only=True))
        est = g.user["est_id"]
        if est is None:
            return render_template("compliance.html", admin=False, year=year, p=None, years=[year], labels=STATUS_LABEL)
        p = K.position(conn, est, year)
        plan = K.cover_plan(conn, est, year) if not p["closed"] and p["to_buy_t"] > 0 else None
        return render_template("compliance.html", admin=False, year=year, years=K.years(conn, est), p=p, labels=STATUS_LABEL,
                               history=K.statements(conn, est), plan=plan, my_penalties=K.penalties(conn, est))
    finally:
        conn.close()


@bp.post("/compliance/surrender")
@login_required
def surrender():
    est = g.user["est_id"]
    if g.user["role"] == "admin" or est is None:
        abort(403)
    year = _year()
    conn = get_db()
    try:
        try:
            K.surrender(conn, est, year, request.form.get("quantity"), g.user["username"])
            flash(f"Surrendered {int(request.form['quantity'])} credits against {year}.", "success")
        except (K.ComplianceError, ValueError) as e:
            conn.rollback()
            flash(str(e), "error")
    finally:
        conn.close()
    return redirect(url_for("compliance_pages.page", year=year))


@bp.post("/compliance/cover")
@login_required
def cover():
    est = g.user["est_id"]
    if g.user["role"] == "admin" or est is None:
        abort(403)
    year = _year()
    conn = get_db()
    try:
        try:
            r = K.cover(conn, est, year, g.user["username"])
            msg = f"Bought {r['bought_t']} credits for {r['spent']:,.2f} and surrendered {r['surrendered_t']} against {year}."
            if r["error"]:
                msg += f" A purchase failed ({r['error']}); the rest stands."
            if r["remaining_t"]:
                msg += f" {r['remaining_t']} credits are still owed."
            flash(msg, "success" if not r["remaining_t"] else "error")
        except (K.ComplianceError, ValueError) as e:
            conn.rollback()
            flash(str(e), "error")
    finally:
        conn.close()
    return redirect(url_for("compliance_pages.page", year=year))


@bp.post("/compliance/close")
@admin_required
def close():
    year = _year()
    conn = get_db()
    try:
        try:
            r = K.close_year(conn, year, g.user["username"])
            flash(f"{year} closed: {r['compliant']} compliant, {r['non_compliant']} not compliant, {r['no_report']} with no figures, {r['already']} already closed.", "success")
        except K.ComplianceError as e:
            conn.rollback()
            flash(str(e), "error")
    finally:
        conn.close()
    return redirect(url_for("compliance_pages.page", year=year))


@bp.post("/compliance/makegood")
@login_required
def makegood():
    est = g.user["est_id"]
    if g.user["role"] == "admin" or est is None:
        abort(403)
    conn = get_db()
    try:
        try:
            K.make_good(conn, request.form.get("penalty_id", type=int) or 0, est, g.user["username"])
            flash("The missing credits were surrendered.", "success")
        except K.ComplianceError as e:
            conn.rollback()
            flash(str(e), "error")
    finally:
        conn.close()
    return redirect(url_for("compliance_pages.page", year=_year()))


@bp.post("/compliance/fee")
@admin_required
def fee():
    conn = get_db()
    try:
        try:
            K.record_fee(conn, request.form.get("penalty_id", type=int) or 0, g.user["username"], request.form.get("note"))
            flash("Fee recorded as cleared.", "success")
        except K.ComplianceError as e:
            conn.rollback()
            flash(str(e), "error")
    finally:
        conn.close()
    return redirect(url_for("compliance_pages.page", year=_year()))
