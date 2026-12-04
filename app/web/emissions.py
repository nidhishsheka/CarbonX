from flask import Blueprint, g, redirect, render_template, request

from ..auth import acting_est_id, login_required
from ..db import get_db

bp = Blueprint("emissions", __name__)


@bp.route("/add_activity", methods=["GET", "POST"])
@login_required
def add_activity():
    conn = get_db()
    try:
        if request.method == "POST":
            # A DB trigger creates the matching Emission_Record (moves to the
            # emission engine service in step 2/3).
            est_id = acting_est_id(request.form.get("est_id", 0))
            conn.execute(
                "INSERT INTO Activity_Data (est_id, source_id, quantity, period) VALUES (?, ?, ?, ?)",
                (est_id, request.form["source_id"], float(request.form["quantity"]), request.form["period"]),
            )
            from ..services import emission_calc
            emission_calc.sync(conn, est_id)                   # lineage record for the figure the trigger just created
            conn.commit()
            return redirect("/emissions")

        if g.user["role"] == "admin":
            establishments = conn.execute(
                "SELECT est_id, est_name FROM Establishment ORDER BY est_name").fetchall()
        else:  # companies only see/select their own establishment
            establishments = conn.execute(
                "SELECT est_id, est_name FROM Establishment WHERE est_id = ?",
                (g.user["est_id"],)).fetchall()
        sources = conn.execute(
            "SELECT source_id, source_name FROM Emission_Source ORDER BY source_name").fetchall()
        return render_template("add_activity.html", establishments=establishments, sources=sources)
    finally:
        conn.close()


@bp.route("/emissions")
@login_required
def emissions():
    conn = get_db()
    try:
        rows = conn.execute("""
            SELECT e.est_name, s.source_name, s.unit, ad.quantity, ef.factor_value, er.emission_kg
            FROM Emission_Record er
            JOIN Activity_Data ad ON er.activity_id = ad.activity_id
            JOIN Establishment e ON ad.est_id = e.est_id
            JOIN Emission_Source s ON ad.source_id = s.source_id
            JOIN Emission_Factor ef ON s.source_id = ef.source_id
        """).fetchall()
    finally:
        conn.close()

    clean_rows = [{
        "est_name": r["est_name"], "source_name": r["source_name"], "unit": r["unit"],
        "quantity": r["quantity"], "factor_value": r["factor_value"],
        "emission_kg": round(r["emission_kg"], 2),
    } for r in rows]
    return render_template("emissions.html", rows=clean_rows)
