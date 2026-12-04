"""Neural forecasting lab page (administrators): do LSTM / GRU / TFT-lite beat a linear baseline in a chronological backtest?"""
from flask import Blueprint, abort, current_app, jsonify, redirect, render_template, request, url_for

from ..auth import admin_required
from ..db import get_db
from ..services import neural as svc

bp = Blueprint("neural", __name__)


@bp.route("/neural")
@admin_required
def neural():
    conn = get_db()
    try:
        res, stale = svc.load_cached(current_app.config["DATABASE"], conn)
        has_ops = conn.execute("SELECT COUNT(*) FROM Ops_Period").fetchone()[0] > 0
    finally:
        conn.close()
    return render_template("neural.html", r=res, stale=stale, job=svc.status(), has_ops=has_ops, presets=sorted(svc.PRESETS))


@bp.route("/neural/run", methods=["POST"])
@admin_required
def neural_run():
    preset = request.form.get("preset", "quick")
    if preset not in svc.PRESETS:
        abort(400, "unknown preset")
    svc.start(current_app.config["DATABASE"], preset)
    return redirect(url_for("neural.neural"))
