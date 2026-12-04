"""The Carbon Intelligence page: expected vs actual, why it changed, what drives it, what could be done, how far to trust it."""
from flask import Blueprint, abort, g, render_template, request

from ..auth import login_required
from ..db import get_db
from ..services import insight as insight_svc
from .ops import resolve_est

bp = Blueprint("insight", __name__)


def parse_options(args):
    """(target_pct, compare, error). The target is a reduction between 1% and 90%."""
    try:
        target = -abs(float(args.get("target_pct", 10)))
    except (TypeError, ValueError):
        return None, None, "target_pct must be a number"
    if not 1 <= abs(target) <= 90:
        return None, None, "target_pct must be between 1 and 90"
    compare = args.get("compare", "year")
    if compare not in ("year", "month"):
        return None, None, "compare must be 'year' or 'month'"
    return target, compare, None


@bp.route("/insight")
@login_required
def insight():
    est_id, err = resolve_est(g.user, request.args.get("est_id"))
    if err:
        abort(err[1], err[0])
    target, compare, bad = parse_options(request.args)
    if bad:
        abort(400, bad)
    conn = get_db()
    try:
        choices = []
        if g.user["role"] == "admin":
            choices = conn.execute("""SELECT e.est_id, e.est_name FROM Establishment e
                                      ORDER BY (e.est_id IN (SELECT est_id FROM Ops_Period)) DESC, e.est_name""").fetchall()
            if est_id is None and choices:
                est_id = choices[0]["est_id"]
        est = conn.execute("SELECT est_id, est_name, est_type FROM Establishment WHERE est_id = ?", (est_id,)).fetchone() if est_id else None
        result = insight_svc.plant_insight(conn, est_id, target, compare) if est else {"available": False, "message": "Choose an establishment."}
    finally:
        conn.close()
    return render_template("insight.html", est=est, choices=choices, r=result, target=abs(target), compare=compare)
