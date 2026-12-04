from flask import Blueprint, render_template

from ..auth import login_required
from ..db import get_db
from ..services import ledger

bp = Blueprint("ledger", __name__)


@bp.route("/ledger")
@login_required
def ledger_page():
    conn = get_db()
    try:
        status = ledger.verify_chain(conn)
        blocks = ledger.recent_blocks(conn, 30)
    finally:
        conn.close()
    return render_template("ledger.html", status=status, blocks=blocks)
