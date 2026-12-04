from flask import Blueprint, current_app, render_template

from ..auth import login_required
from ..db import get_db
from ..ml.forecast import get_price_prediction
from ..ml.outlook import market_outlook
from ..services.pricing import reference_price

bp = Blueprint("outlook", __name__)


@bp.route("/outlook")
@login_required
def outlook():
    conn = get_db()
    try:
        data = market_outlook(conn)
        reference = reference_price(conn)
    finally:
        conn.close()
    prediction = get_price_prediction(current_app.config["DATABASE"])
    chart = [{"name": r["est_name"],
              "history": r["history"],
              "steps": [{"period": s["period"], "kg": round(s["emission_kg"], 1), "low": round(s["low"], 1),
                         "high": round(s["high"], 1)} for s in r["steps"]]}
             for r in data["establishments"] if r["available"]]
    return render_template("outlook.html", outlook=data, prediction=prediction, reference=reference, chart=chart)
