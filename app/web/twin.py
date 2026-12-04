"""Digital twin page: scenario sliders with live comparison, and budgeted decision support."""
from flask import Blueprint, abort, g, render_template, request

from ..auth import login_required
from ..db import get_db
from ..optim import catalogue as C
from ..services import twin as twin_svc
from ..twin import scenario as SC
from ..twin import specs as S
from .ops import resolve_est

bp = Blueprint("twin", __name__)


@bp.route("/twin")
@login_required
def twin():
    est_id, err = resolve_est(g.user, request.args.get("est_id"))
    if err:
        abort(err[1], err[0])
    conn = get_db()
    try:
        choices = []
        if g.user["role"] == "admin":
            choices = conn.execute("""SELECT e.est_id, e.est_name FROM Establishment e
                                      ORDER BY (e.est_id IN (SELECT est_id FROM Ops_Period)) DESC, e.est_name""").fetchall()
            if est_id is None and choices:
                est_id = choices[0]["est_id"]
        est = conn.execute("SELECT est_id, est_name, est_type FROM Establishment WHERE est_id = ?", (est_id,)).fetchone() if est_id else None
        base, problem = None, None
        if est:
            try:
                base = twin_svc.what_if(conn, est_id, [])
            except twin_svc.TwinUnavailable as e:
                problem = str(e)
    finally:
        conn.close()
    return render_template("twin.html", est=est, choices=choices, base=base, problem=problem, levers=SC.LEVERS,
                           fuels=list(S.FUEL_FACTORS), groups=C.GROUP_LABELS)
