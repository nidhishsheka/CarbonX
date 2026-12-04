"""Small read-only JSON API (session login required). Versioned so it can grow."""
from flask import Blueprint, g, jsonify, request

from ..auth import api_admin_required, api_login_required
from ..db import get_db
from ..services import insight as insight_svc
from ..services import auction as auction_svc, causal as causal_svc, market_ai as market_ai_svc, neural as neural_svc, ledger, optimize as optimize_svc, twin as twin_svc
from ..services.jsonutil import clean
from ..services import ops as ops_svc
from ..services import compliance as compliance_svc
from ..services.anomaly import all_alerts
from ..services.calculator import CalcError, calculate
from ..services.ops import OpsError
from ..twin.scenario import Scenario, ScenarioError
from ..twin import scenario as scenario_mod
from ..services.pricing import reference_price
from .insight import parse_options
from .ops import resolve_est
from .risk import scoped_view

bp = Blueprint("api", __name__, url_prefix="/api/v1")


@bp.route("/pricing/reference")
@api_login_required
def pricing_reference():
    conn = get_db()
    try:
        return jsonify(reference_price(conn))
    finally:
        conn.close()


@bp.route("/ledger/verify")
@api_login_required
def ledger_verify():
    conn = get_db()
    try:
        return jsonify(ledger.verify_chain(conn))
    finally:
        conn.close()


@bp.route("/ledger/blocks")
@api_login_required
def ledger_blocks():
    try:
        limit = max(1, min(int(request.args.get("limit", 25)), 200))
    except ValueError:
        return jsonify(error="limit must be an integer"), 400
    conn = get_db()
    try:
        return jsonify(ledger.recent_blocks(conn, limit))
    finally:
        conn.close()


@bp.route("/risk")
@api_login_required
def risk():
    """Admins get every establishment; a company gets only its own row."""
    conn = get_db()
    try:
        rows, _ = scoped_view(conn, g.user)
    finally:
        conn.close()
    return jsonify([{k: r[k] for k in ("est_id", "est_name", "sector", "score", "band", "components", "n_alerts", "has_data")}
                    for r in rows])


@bp.route("/alerts")
@api_admin_required
def alerts():
    conn = get_db()
    try:
        return jsonify(all_alerts(conn))
    finally:
        conn.close()


# ---------------------------------------------------------------- emission calculation engine
@bp.route("/calculate-emission", methods=["POST"])
@api_login_required
def calculate_emission():
    """Stateless. mode='activity': emissions from consumption. mode='drivers': expected emissions from operating conditions."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="send a JSON object"), 400
    try:
        return jsonify(calculate(payload))
    except CalcError as e:
        return jsonify(error=str(e)), 400


# ---------------------------------------------------------------- operational data
def _target():
    est_id, err = resolve_est(g.user, request.args.get("est_id") or (request.get_json(silent=True) or {}).get("est_id"))
    if err:
        return None, (jsonify(error=err[0]), err[1])
    if est_id is None:
        return None, (jsonify(error="est_id is required"), 400)
    return est_id, None


@bp.route("/operations")
@api_login_required
def operations_list():
    est_id, bad = _target()
    if bad:
        return bad
    conn = get_db()
    try:
        prof = ops_svc.get_profile(conn, est_id)
        return jsonify(est_id=est_id, profile=dict(prof) if prof else None, periods=ops_svc.periods_with_emissions(conn, est_id))
    finally:
        conn.close()


@bp.route("/operations", methods=["POST"])
@api_login_required
def operations_create():
    est_id, bad = _target()
    if bad:
        return bad
    data = request.get_json(silent=True) or {}
    conn = get_db()
    try:
        if ops_svc.get_profile(conn, est_id) is None:
            return jsonify(error="create the plant profile first (POST /api/v1/plant-profile)"), 409
        try:
            ops_svc.save_period(conn, est_id, data)
            conn.commit()
        except OpsError as e:
            conn.rollback()
            return jsonify(error=str(e)), 400
        row = [p for p in ops_svc.periods_with_emissions(conn, est_id) if p["period"] == str(data["period"]).strip()][0]
        return jsonify(row), 201
    finally:
        conn.close()


@bp.route("/plant-profile", methods=["POST"])
@api_login_required
def plant_profile_save():
    est_id, bad = _target()
    if bad:
        return bad
    conn = get_db()
    try:
        try:
            ops_svc.save_profile(conn, est_id, request.get_json(silent=True) or {})
            conn.commit()
        except OpsError as e:
            conn.rollback()
            return jsonify(error=str(e)), 400
        return jsonify(dict(ops_svc.get_profile(conn, est_id))), 201
    finally:
        conn.close()


@bp.route("/neural")
@api_admin_required
def neural_get():
    """Cached neural-lab result (or null) plus background-job status. Admin only."""
    from flask import current_app
    conn = get_db()
    try:
        res, stale = neural_svc.load_cached(current_app.config["DATABASE"], conn)
    finally:
        conn.close()
    return jsonify(result=res, stale=stale, job=neural_svc.status())


@bp.route("/neural/run", methods=["POST"])
@api_admin_required
def neural_start():
    """Start a background run. Body: {"preset": "quick" | "full"}. 202 if started, 409 if one is already running."""
    from flask import current_app
    preset = (request.get_json(silent=True) or {}).get("preset", "quick")
    if preset not in neural_svc.PRESETS:
        return jsonify(error=f"preset must be one of {sorted(neural_svc.PRESETS)}"), 400
    started, st = neural_svc.start(current_app.config["DATABASE"], preset)
    return jsonify(started=started, job=st), (202 if started else 409)


@bp.route("/causal")
@api_admin_required
def causal_get():
    """Causal study across plants (administrators): estimates under each assumption, checks, and who benefits most. ?boot=20..400"""
    from .causal import parse_boot
    b, err = parse_boot(request.args)
    if err:
        return jsonify(error=err), 400
    conn = get_db()
    try:
        return jsonify(causal_svc.causal_study(conn, B=b))
    finally:
        conn.close()


@bp.route("/insight")
@api_login_required
def insight_get():
    """Expected-vs-actual, change attribution, importance, lever response, options and reliability for one plant."""
    est_id, bad = _target()
    if bad:
        return bad
    target, compare, err = parse_options(request.args)
    if err:
        return jsonify(error=err), 400
    conn = get_db()
    try:
        return jsonify(insight_svc.plant_insight(conn, est_id, target, compare))
    finally:
        conn.close()


# ---------------------------------------------------------------- digital twin and decision support
MAX_SCENARIOS = 8


@bp.route("/twin/baseline")
@api_login_required
def twin_baseline():
    """The calibrated twin for one plant, with the legal range of every scenario lever."""
    est_id, bad = _target()
    if bad:
        return bad
    conn = get_db()
    try:
        try:
            res = twin_svc.what_if(conn, est_id, [])
        except twin_svc.TwinUnavailable as e:
            return jsonify(available=False, message=str(e)), 409
        return jsonify(clean({"available": True, **res, "levers": {k: {"min": v[0], "max": v[1], "unit": v[2], "label": v[3]} for k, v in scenario_mod.LEVERS.items()}}))
    finally:
        conn.close()


@bp.route("/twin/scenarios", methods=["POST"])
@api_login_required
def twin_scenarios():
    """Run up to 8 scenarios against the plant's calibrated twin. Body: {"est_id": 1, "scenarios": [{"label": "PPA", "renewable_share_add": 0.3}]}"""
    est_id, bad = _target()
    if bad:
        return bad
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("scenarios"), list) or not data["scenarios"]:
        return jsonify(error="send {\"scenarios\": [ ... ]} with at least one scenario"), 400
    if len(data["scenarios"]) > MAX_SCENARIOS:
        return jsonify(error=f"at most {MAX_SCENARIOS} scenarios per request"), 400
    try:
        scenarios = [Scenario.from_dict(s) for s in data["scenarios"]]
    except (ScenarioError, TypeError) as e:
        return jsonify(error=str(e)), 400
    conn = get_db()
    try:
        try:
            return jsonify(clean(twin_svc.what_if(conn, est_id, scenarios)))
        except twin_svc.TwinUnavailable as e:
            return jsonify(error=str(e)), 409
    finally:
        conn.close()


@bp.route("/optimize", methods=["POST"])
@api_login_required
def optimize_post():
    """Choose interventions under a budget. Body: {"est_id": 1, "budget_inr": 15000000, "years": 5, "method": "genetic", "cost_multipliers": {"elec_eff": 1.5}}"""
    est_id, bad = _target()
    if bad:
        return bad
    data = request.get_json(silent=True)
    conn = get_db()
    try:
        try:
            return jsonify(clean(optimize_svc.optimise(conn, est_id, data)))
        except optimize_svc.OptimizeError as e:
            return jsonify(error=str(e)), 400
        except twin_svc.TwinUnavailable as e:
            return jsonify(error=str(e)), 409
    finally:
        conn.close()


# ---------------------------------------------------------------- market intelligence and auctions
def _market_params():
    try:
        qty = float(request.args.get("quantity", 100))
        days = int(request.args.get("days", 30))
        risk = float(request.args.get("risk", 0.25))
    except ValueError:
        return None, ("quantity, days and risk must be numbers", 400)
    side = request.args.get("side", "buy")
    if side not in ("buy", "sell") or not (0 < qty < 1e9) or not (1 <= days <= 365) or not (0 <= risk <= 2):
        return None, ("invalid parameters: side buy|sell, 0 < quantity, 1 <= days <= 365, 0 <= risk <= 2", 400)
    return (qty, days, risk, side), None


@bp.route("/market-intel")
@api_login_required
def market_intel_get():
    """Forecast, regime, demand, anomaly leaderboard, execution recommendation and the caller's portfolio."""
    params, err = _market_params()
    if err:
        return jsonify(error=err[0]), err[1]
    est_id, bad = resolve_est(g.user, request.args.get("est_id"))
    if bad:
        return jsonify(error=bad[0]), bad[1]
    conn = get_db()
    try:
        auction_svc.expire_due(conn)
        return jsonify(market_ai_svc.overview(conn, est_id, *params))
    finally:
        conn.close()


@bp.route("/market-intel/lab")
@api_admin_required
def market_lab_get():
    """Every market method graded against a simulated market with planted truth."""
    return jsonify(market_ai_svc.lab())


@bp.route("/auctions")
@api_login_required
def auctions_list():
    conn = get_db()
    try:
        auction_svc.expire_due(conn)
        return jsonify(auctions=auction_svc.active_auctions(conn))
    finally:
        conn.close()


def _auction_call(fn, *args):
    from ..services.trading import TradeError
    conn = get_db()
    try:
        try:
            return jsonify(fn(conn, *args)), 201 if fn is auction_svc.create_auction else 200
        except TradeError as e:
            return jsonify(error=str(e)), e.status
    finally:
        conn.close()


def _num_field(body, name):
    v = body.get(name)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v)


@bp.route("/auctions", methods=["POST"])
@api_login_required
def auction_create():
    """Body: {credit_amount, start_price, reserve_price, duration_hours[, est_id (admin)]}."""
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify(error="send a JSON object"), 400
    est_id, bad = resolve_est(g.user, body.get("est_id"))
    if bad:
        return jsonify(error=bad[0]), bad[1]
    if est_id is None:
        return jsonify(error="est_id is required"), 400
    vals = [_num_field(body, k) for k in ("credit_amount", "start_price", "reserve_price", "duration_hours")]
    if any(v is None for v in vals):
        return jsonify(error="credit_amount, start_price, reserve_price and duration_hours must be numbers"), 400
    return _auction_call(auction_svc.create_auction, est_id, *vals)


@bp.route("/auctions/<int:auction_id>/buy", methods=["POST"])
@api_login_required
def auction_buy(auction_id):
    """Body: {quantity[, est_id (admin)]}. Buys at the clock price at the moment of the call."""
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify(error="send a JSON object"), 400
    est_id, bad = resolve_est(g.user, body.get("est_id"))
    if bad:
        return jsonify(error=bad[0]), bad[1]
    if est_id is None:
        return jsonify(error="est_id is required"), 400
    q = _num_field(body, "quantity")
    if q is None:
        return jsonify(error="quantity must be a number"), 400
    return _auction_call(auction_svc.buy_auction, auction_id, est_id, q)


@bp.route("/auctions/<int:auction_id>/cancel", methods=["POST"])
@api_login_required
def auction_cancel(auction_id):
    return _auction_call(auction_svc.cancel_auction, auction_id, g.user["est_id"], g.user["role"] == "admin")


# ------------------------------------------------------------------------------------------------ agent
@bp.route("/agent/ask", methods=["POST"])
@api_login_required
def agent_ask():
    """Body: {"question": "..."}. Answers using only tools the caller is allowed to use; every call is audited."""
    from flask import current_app
    from .agent import ask as _ask
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not isinstance(body.get("question"), str) or not body["question"].strip():
        return jsonify(error="send {\"question\": \"...\"}"), 400
    if len(body["question"]) > 500:
        return jsonify(error="question must be at most 500 characters"), 400
    conn = get_db()
    try:
        return jsonify(_ask(conn, g.user, body["question"], current_app.config))
    finally:
        conn.close()


@bp.route("/agent/tools")
@api_login_required
def agent_tools():
    from .agent import principal_of
    from ..agent import tools as T
    return jsonify(tools=[{"name": t.name, "scope": t.scope, "description": t.description} for t in T.visible_tools(principal_of(g.user))])


@bp.route("/agent/audit")
@api_admin_required
def agent_audit():
    try:
        limit = max(1, min(500, int(request.args.get("limit", 100))))
    except ValueError:
        return jsonify(error="limit must be an integer"), 400
    conn = get_db()
    try:
        rows = conn.execute("SELECT audit_id, user_id, username, role, est_id, kind, tool, args_json, status, detail, created_at FROM Agent_Audit ORDER BY audit_id DESC LIMIT ?", (limit,)).fetchall()
        return jsonify(audit=[dict(r) for r in rows])
    finally:
        conn.close()


# ---------------------------------------------------------------- annual carbon-neutrality cycle
def _cyear():
    y = request.args.get("year", type=int)
    if y is None:
        y = (request.get_json(silent=True) or {}).get("year")
    try:
        y = int(y)
    except (TypeError, ValueError):
        y = None
    if y is None:
        import datetime
        y = datetime.date.today().year
    return y


def _num(v):
    return v.item() if hasattr(v, "item") else v


@bp.route("/compliance")
@api_login_required
def compliance_get():
    """A company: its position for a year. An administrator: every establishment's position (or one, with est_id)."""
    est_id, bad = resolve_est(g.user, request.args.get("est_id"))
    if bad:
        return jsonify(error=bad[0]), bad[1]
    conn = get_db()
    try:
        year = _cyear()
        try:
            if est_id is None:
                return jsonify(year=year, deadline=compliance_svc.deadline(year).isoformat(), establishments=compliance_svc.overview(conn, year))
            return jsonify(compliance_svc.position(conn, est_id, year))
        except compliance_svc.ComplianceError as e:
            return jsonify(error=str(e)), 400
    finally:
        conn.close()


@bp.route("/compliance/plan")
@api_login_required
def compliance_plan():
    est_id, bad = _target()
    if bad:
        return bad
    conn = get_db()
    try:
        try:
            return jsonify(compliance_svc.cover_plan(conn, est_id, _cyear()))
        except (compliance_svc.ComplianceError, ValueError) as e:
            return jsonify(error=str(e)), 400
    finally:
        conn.close()


@bp.route("/compliance/statements")
@api_login_required
def compliance_statements():
    est_id, bad = _target()
    if bad:
        return bad
    conn = get_db()
    try:
        return jsonify(statements=compliance_svc.statements(conn, est_id))
    finally:
        conn.close()


@bp.route("/compliance/penalties")
@api_login_required
def compliance_penalties():
    est_id, bad = resolve_est(g.user, request.args.get("est_id"))
    if bad:
        return jsonify(error=bad[0]), bad[1]
    conn = get_db()
    try:
        return jsonify(penalties=compliance_svc.penalties(conn, est_id, open_only=request.args.get("open") in ("1", "true")))
    finally:
        conn.close()


def _company_only():
    if g.user["role"] == "admin" or g.user["est_id"] is None:
        return None, (jsonify(error="only a company account can do this"), 403)
    return g.user["est_id"], None


@bp.route("/compliance/surrender", methods=["POST"])
@api_login_required
def compliance_surrender():
    est_id, bad = _company_only()
    if bad:
        return bad
    data = request.get_json(silent=True) or {}
    conn = get_db()
    try:
        try:
            rid = compliance_svc.surrender(conn, est_id, _cyear(), data.get("quantity"), g.user["username"])
        except (compliance_svc.ComplianceError, ValueError) as e:
            conn.rollback()
            return jsonify(error=str(e)), 400
        return jsonify(retirement_id=rid, position=compliance_svc.position(conn, est_id, _cyear())), 201
    finally:
        conn.close()


@bp.route("/compliance/cover", methods=["POST"])
@api_login_required
def compliance_cover():
    est_id, bad = _company_only()
    if bad:
        return bad
    conn = get_db()
    try:
        try:
            r = compliance_svc.cover(conn, est_id, _cyear(), g.user["username"])
        except (compliance_svc.ComplianceError, ValueError) as e:
            conn.rollback()
            return jsonify(error=str(e)), 400
        return jsonify(dict(r, position=compliance_svc.position(conn, est_id, _cyear()))), (200 if not r["remaining_t"] else 207)
    finally:
        conn.close()


@bp.route("/compliance/penalties/<int:penalty_id>/make-good", methods=["POST"])
@api_login_required
def compliance_make_good(penalty_id):
    est_id, bad = _company_only()
    if bad:
        return bad
    conn = get_db()
    try:
        try:
            rid = compliance_svc.make_good(conn, penalty_id, est_id, g.user["username"])
        except compliance_svc.ComplianceError as e:
            conn.rollback()
            return jsonify(error=str(e)), 404 if "not found" in str(e) else 400
        return jsonify(retirement_id=rid), 201
    finally:
        conn.close()


@bp.route("/compliance/close", methods=["POST"])
@api_admin_required
def compliance_close():
    conn = get_db()
    try:
        try:
            return jsonify(compliance_svc.close_year(conn, _cyear(), g.user["username"]))
        except compliance_svc.ComplianceError as e:
            conn.rollback()
            return jsonify(error=str(e)), 400
    finally:
        conn.close()


@bp.route("/compliance/penalties/<int:penalty_id>/fee", methods=["POST"])
@api_admin_required
def compliance_fee(penalty_id):
    conn = get_db()
    try:
        try:
            compliance_svc.record_fee(conn, penalty_id, g.user["username"], (request.get_json(silent=True) or {}).get("note"))
        except compliance_svc.ComplianceError as e:
            conn.rollback()
            return jsonify(error=str(e)), 404 if "not found" in str(e) else 400
        return jsonify(ok=True), 200
    finally:
        conn.close()
