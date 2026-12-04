"""Causal AI page (administrators): did renewable adoption cause the reduction, how sure are we, and for whom is it largest?"""
from flask import Blueprint, abort, render_template, request

from ..auth import admin_required
from ..db import get_db
from ..services import causal as causal_svc

bp = Blueprint("causal", __name__)


def parse_boot(args):
    """(B, error). Bootstrap draws between 20 and 400."""
    try:
        b = int(args.get("boot", causal_svc.DEFAULT_B))
    except (TypeError, ValueError):
        return None, "boot must be a whole number"
    if not 20 <= b <= causal_svc.MAX_B:
        return None, f"boot must be between 20 and {causal_svc.MAX_B}"
    return b, None


@bp.route("/causal")
@admin_required
def causal():
    b, err = parse_boot(request.args)
    if err:
        abort(400, err)
    conn = get_db()
    try:
        r = causal_svc.causal_study(conn, B=b)
    finally:
        conn.close()
    return render_template("causal.html", r=r, boot=b)
