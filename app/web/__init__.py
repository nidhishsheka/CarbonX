from .account import bp as account_bp
from .accounting import api as accounting_api_bp, pages as accounting_pages_bp
from .api import bp as api_bp
from .credits import api as credits_api_bp
from .compliance_pages import bp as compliance_pages_bp
from .credit_pages import bp as credit_pages_bp
from .auth import bp as auth_bp
from .dashboard import bp as dashboard_bp
from .design import bp as design_bp
from .methodology import bp as methodology_bp
from .emissions import bp as emissions_bp
from .causal import bp as causal_bp
from .insight import bp as insight_bp
from .agent import bp as agent_bp
from .market_intel import bp as market_intel_bp
from .platform import api as platform_api_bp, pages as platform_pages_bp
from .neural import bp as neural_bp
from .chain import api as chain_api_bp, pages as chain_pages_bp
from .ledger import bp as ledger_bp
from .ops import bp as ops_bp
from .outlook import bp as outlook_bp
from .reports import bp as reports_bp
from .risk import bp as risk_bp
from .trading import bp as trading_bp
from .twin import bp as twin_bp


def register_blueprints(app, service="all"):
    if service == "api":                       # JSON API only: no HTML pages, no session login
        for bp in (api_bp, platform_api_bp, chain_api_bp, accounting_api_bp, credits_api_bp):
            app.register_blueprint(bp)
        return
    for bp in (api_bp, credits_api_bp, accounting_api_bp, accounting_pages_bp, account_bp, compliance_pages_bp, auth_bp, credit_pages_bp, causal_bp, dashboard_bp, design_bp, methodology_bp, emissions_bp, insight_bp, ledger_bp, agent_bp, platform_api_bp, platform_pages_bp, chain_api_bp, chain_pages_bp, market_intel_bp, neural_bp, ops_bp, outlook_bp, reports_bp, risk_bp, trading_bp, twin_bp):
        app.register_blueprint(bp)
