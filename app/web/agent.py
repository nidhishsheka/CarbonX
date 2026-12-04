"""Chat page for the Carbon Intelligence Agent."""
from flask import Blueprint, g, render_template, request

from ..agent import agent as agent_core
from ..agent import llm as llm_mod
from ..agent import tools as T
from ..auth import login_required
from ..db import get_db

bp = Blueprint("agent", __name__)


def principal_of(user):
    return {"user_id": user["user_id"], "username": user["username"], "role": user["role"], "est_id": user["est_id"]}


def engine_for(app_config):
    """The language model engine if configured (tests can inject one through config), else None = built-in rules."""
    return app_config.get("AGENT_LLM") or llm_mod.from_environment()


def ask(conn, user, question, config):
    pr = principal_of(user)
    out = agent_core.run(conn, pr, question, engine_for(config))
    conn.commit()
    return out


@bp.route("/agent", methods=["GET", "POST"])
@login_required
def page():
    from flask import current_app
    result, question = None, ""
    conn = get_db()
    try:
        if request.method == "POST":
            question = request.form.get("question", "")
            result = ask(conn, g.user, question, current_app.config)
        pr = principal_of(g.user)
        tools = [{"name": t.name, "scope": t.scope, "description": t.description} for t in T.visible_tools(pr)]
    finally:
        conn.close()
    return render_template("agent.html", result=result, question=question, tools=tools, live=bool(engine_for(current_app.config)))
