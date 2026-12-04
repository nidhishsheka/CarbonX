"""The design system, shown on one page: tokens, type, the provenance textures and every component. Public and data-free."""
from flask import Blueprint, render_template

bp = Blueprint("design", __name__)


@bp.get("/design")
def design():
    return render_template("design.html")
