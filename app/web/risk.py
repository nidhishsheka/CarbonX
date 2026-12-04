from flask import Blueprint, g, render_template

from ..auth import login_required
from ..db import get_db
from ..services.anomaly import all_alerts
from ..services.risk import risk_overview

bp = Blueprint("risk", __name__)


def scoped_view(conn, user):
    """Admins see everything. A company sees only its own score and only the alerts it is a party to."""
    alerts = all_alerts(conn)
    rows = risk_overview(conn, alerts)
    if user["role"] == "admin":
        return rows, alerts
    est = user["est_id"]
    return ([r for r in rows if r["est_id"] == est],
            [a for a in alerts if est is not None and est in a["est_ids"]])


@bp.route("/risk")
@login_required
def risk():
    conn = get_db()
    try:
        rows, alerts = scoped_view(conn, g.user)
        names = {r["est_id"]: r["est_name"] for r in conn.execute("SELECT est_id, est_name FROM Establishment")}
    finally:
        conn.close()
    shown = [r for r in rows if r["has_data"] or r["n_alerts"]] if g.user["role"] == "admin" else rows
    chart = [{"name": r["est_name"], "score": r["score"], "band": r["band"]} for r in shown[:12]]
    return render_template("risk.html", rows=shown, alerts=alerts, names=names, chart=chart,
                           is_admin=g.user["role"] == "admin")
