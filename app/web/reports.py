from flask import Blueprint, render_template

from ..auth import login_required
from ..db import get_db
from ..services import compliance

bp = Blueprint("reports", __name__)


@bp.route("/report")
@login_required
def report():
    conn = get_db()
    try:
        rows = conn.execute("SELECT * FROM Carbon_Report_View").fetchall()
        views = {r["est_id"]: compliance.annual_view(conn, r["est_id"]) for r in rows}
    finally:
        conn.close()

    data = []
    for r in rows:
        av = views[r["est_id"]]
        if r["activity_count"] == 0 and not av["records"]:
            credit, actual, allowed, status, year = 0, "No activity", r["allowed_limit"], "No Activity", None
        elif av["records"]:                       # the year in focus: this year's emissions against this year's allowance
            actual, allowed, year = av["actual_kg"], av["allowed_kg"], av["year"]
            credit = (allowed - actual) / 1000.0
            status = "Surplus" if credit > 0 else "Deficit" if credit < 0 else "Neutral"
        else:                                     # activity exists but no dated annual figures: keep the all-time figure and say so
            credit = r["carbon_credit"] if r["carbon_credit"] is not None else 0
            actual, allowed, year = r["actual_emission"], r["allowed_limit"], None
            status = "Surplus" if credit > 0 else "Deficit" if credit < 0 else "Neutral"

        data.append({
            "name": r["est_name"], "sector": r["sector"], "year": year,
            "reduction": r["reduction_percent"] or 0,
            "baseline": r["baseline_emission_kg"], "allowed": allowed,
            "actual": actual, "credit": round(credit, 2), "status": status,
        })
    return render_template("report.html", rows=data)
