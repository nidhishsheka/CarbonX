from flask import Blueprint, abort, g, redirect, render_template, request

from ..auth import login_required
from ..db import get_db
from ..services import credits as C
from ..services.establishments import create_establishment

bp = Blueprint("dashboard", __name__)


@bp.route("/")
@login_required
def dashboard():
    conn = get_db()
    try:
        counts = {
            "total_est": conn.execute("SELECT COUNT(*) FROM Establishment").fetchone()[0],
            "total_act": conn.execute("SELECT COUNT(*) FROM Activity_Data").fetchone()[0],
            "total_em": conn.execute("SELECT COUNT(*) FROM Emission_Record").fetchone()[0],
        }
        admin = g.user["role"] == "admin"
        est = g.user["est_id"]
        # How far can the credits be trusted? Whole-platform for an administrator, the company's own otherwise.
        where, args = ("", ()) if admin else (" WHERE h.owner_est_id = ?", (est,))
        by_source = {r[0]: int(r[1]) for r in conn.execute(
            "SELECT b.source, SUM(h.serial_end - h.serial_start + 1) FROM Credit_Holding h JOIN Credit_Batch b ON b.batch_id = h.batch_id "
            "AND h.status = 'active'" + where + " GROUP BY b.source", args).fetchall()}
        attention = []
        if admin:
            n = conn.execute("SELECT COUNT(*) FROM Credit_Request WHERE status = 'pending'").fetchone()[0]
            if n:
                attention.append((f"{n} issuance request{'s' if n != 1 else ''} waiting for a decision", "/credits"))
            n = conn.execute("SELECT COUNT(*) FROM Emission_Calc WHERE verification_status <> 'verified'").fetchone()[0]
            if n:
                attention.append((f"{n} emission figure{'s' if n != 1 else ''} not verified yet", "/accounting"))
        elif est is not None:
            n = conn.execute("SELECT COUNT(*) FROM Credit_Request WHERE est_id = ? AND status = 'pending'", (est,)).fetchone()[0]
            if n:
                attention.append((f"{n} issuance request{'s' if n != 1 else ''} awaiting approval", "/credits"))
        v = C.verify(conn)
        if not v["ok"]:
            attention.append(("The credit records do not add up: see the integrity page", "/integrity"))
        trust = {"by_source": by_source, "total": sum(by_source.values()), "attention": attention, "scope": "platform" if admin else "yours"}
    finally:
        conn.close()
    return render_template("dashboard.html", trust=trust, **counts)


@bp.route("/add_establishment", methods=["GET", "POST"])
@login_required
def add_establishment():
    # Admins can register any establishment; a company user can register ONE (their own).
    if g.user["role"] == "company" and g.user["est_id"] is not None:
        abort(403, "Your account already has an establishment.")
    conn = get_db()
    try:
        sectors = conn.execute("SELECT DISTINCT sector FROM Reduction_Policy").fetchall()

        if request.method == "POST":
            name = request.form["entity_name"]
            est_type = request.form["entity_type"]
            location = request.form["location"]
            baseline = request.form.get("baseline") or 9000
            baseline_year = request.form.get("baseline_year") or 2024

            est_id = create_establishment(conn, name, est_type, location, baseline, baseline_year)
            if g.user["role"] == "company":
                conn.execute("UPDATE App_User SET est_id = ? WHERE user_id = ?", (est_id, g.user["user_id"]))
            conn.commit()
            return redirect("/")

        return render_template("add_entity.html", sectors=sectors)
    finally:
        conn.close()
