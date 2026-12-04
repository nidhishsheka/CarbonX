"""How every number is produced, in one public page: formulas, constants, and where the emission factors come from."""
from flask import Blueprint, render_template

from ..db import get_db
from ..services import compliance as K
from ..services import emission_calc as EC
from ..services import factors

bp = Blueprint("methodology", __name__)


@bp.get("/methodology")
def methodology():
    conn = get_db()
    try:
        facs = factors.active_factors(conn)
    finally:
        conn.close()
    return render_template("methodology.html", factors=facs, illustrative=sum(1 for f in facs if f["illustrative"]), grace=K.GRACE_DAYS,
                           multiple=K.PENALTY_MULTIPLE, twin_method=EC.TWIN_METHOD, legacy_method=EC.LEGACY_METHOD)
