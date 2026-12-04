"""Evaluation sets for the agent, with scores. Run: python -m app.agent.eval

The questions were written by the same person who wrote the rules, so the routing score is an upper bound, not an honest generalisation
estimate. It exists to catch regressions and to show where the rules are brittle (the failure cases are printed). Retrieval is scored the
same way: hit@1 / hit@3 on questions phrased differently from the documentation.
"""
from . import planner, rag

NAMES = [(5, "Atlas Construction"), (12, "Green Cement Ltd")]

# (question, expected set of tools the plan must contain, tools that must NOT appear)
ROUTING = [
    ("How many credits do I have?", {"get_wallet"}, set()),
    ("what's my wallet balance", {"get_wallet"}, set()),
    ("how many tradable credits are left", {"get_wallet"}, set()),
    ("Show my holdings", {"get_wallet"}, set()),
    ("Am I over my limit?", {"get_emission_status"}, set()),
    ("what are my emissions this year", {"get_emission_status"}, set()),
    ("how much of my allowed limit have I used", {"get_emission_status"}, set()),
    ("What is my risk score?", {"get_risk_score"}, set()),
    ("how risky am I? what's my risk band", {"get_risk_score"}, set()),
    ("what's my p&l", {"get_portfolio"}, set()),
    ("what is my value at risk", {"get_portfolio"}, set()),
    ("show my unrealised profit", {"get_portfolio"}, set()),
    ("show my recent trades", {"my_trades"}, set()),
    ("what did I buy last week? show my trade history", {"my_trades"}, set()),
    ("Should I buy 200 credits within 20 days?", {"recommend_execution"}, set()),
    ("should i sell 50 credits in 10 days, risk aversion 0.5", {"recommend_execution"}, set()),
    ("buy now or wait? I need 120 credits in 30 days", {"recommend_execution"}, set()),
    ("What is the current carbon credit price?", {"market_snapshot"}, set()),
    ("price forecast for tomorrow", {"market_snapshot"}, set()),
    ("how volatile is the market right now", {"market_snapshot"}, set()),
    ("what are the cheapest listings for sale", {"open_listings"}, set()),
    ("are there any auctions running", {"active_auctions"}, set()),
    ("show suspicious trades", {"top_anomalies"}, set()),
    ("any wash trading going on?", {"top_anomalies"}, set()),
    ("verify the ledger", {"ledger_status"}, set()),
    ("is the ledger intact? check for tampering", {"ledger_status"}, set()),
    ("which establishments are the riskiest", {"platform_risk"}, set()),
    ("top highest risk plants", {"platform_risk"}, set()),
    ("list the establishments", {"list_establishments"}, set()),
    ("wallet for est 12", {"get_wallet"}, set()),
    ("what is the risk score of Atlas Construction", {"get_risk_score"}, set()),
    ("my wallet and my risk score", {"get_wallet", "get_risk_score"}, set()),
    # explanations must go to the documentation, not to live data
    ("How is the risk score calculated?", {"search_knowledge"}, {"get_risk_score", "platform_risk"}),
    ("what is a dutch auction", {"search_knowledge"}, {"active_auctions"}),
    ("How does the ledger detect tampering?", {"search_knowledge"}, {"ledger_status"}),
    ("explain how the price forecast works", {"search_knowledge"}, {"market_snapshot"}),
    ("what does an anomaly mean here", {"search_knowledge"}, {"top_anomalies"}),
    ("why is the OLS elasticity biased", {"search_knowledge"}, set()),
    # nothing matched -> documentation search (which will say it has nothing)
    ("what is the capital of France", {"search_knowledge"}, {"get_wallet", "market_snapshot"}),
    ("tell me a joke", {"search_knowledge"}, set()),
]

# (question, text expected in the retrieved chunk's source+title, None means nothing should be retrieved)
RETRIEVAL = [
    ("how is the risk score calculated", "risk score"),
    ("what are the risk bands", "risk"),
    ("what is a dutch auction", "dutch auction"),
    ("how does the reference price work", "reference price"),
    ("can the forecast be trusted", "forecast"),
    ("why is the elasticity estimate biased", "elasticity"),
    ("what is an anomaly in trading", "anomal"),
    ("how does the ledger detect tampering", "ledger"),
    ("which credits get reserved when I list", "trading"),
    ("what does the causal lab estimate", "causal"),
    ("did the neural network beat the linear model", "neural"),
    ("is the simulated data real", "synthetic"),
    ("what is the weather in paris", None),
    ("who won the cricket match", None),
    ("capital of france", None),
]


def routing_report():
    ok, fails = 0, []
    for q, want, forbid in ROUTING:
        got = {n for n, _ in planner.plan(q, {"role": "company", "est_id": 5}, NAMES) if n != "_need"}
        if want <= got and not (forbid & got):
            ok += 1
        else:
            fails.append((q, sorted(want), sorted(got)))
    return {"n": len(ROUTING), "correct": ok, "accuracy": ok / len(ROUTING), "failures": fails}


def retrieval_report():
    ix = rag.index()
    hit1 = hit3 = oos_ok = oos = pos = 0
    fails = []
    for q, want in RETRIEVAL:
        res = ix.search(q, k=3)
        if want is None:
            oos += 1
            if not res:
                oos_ok += 1
            else:
                fails.append((q, "expected nothing", res[0]["title"]))
            continue
        pos += 1
        labels = [(r["source"] + " " + r["title"]).lower() for r in res]
        if labels and want in labels[0]:
            hit1 += 1
        if any(want in lab for lab in labels):
            hit3 += 1
        else:
            fails.append((q, want, labels[:1]))
    return {"n": len(RETRIEVAL), "hit@1": hit1 / pos, "hit@3": hit3 / pos, "out_of_scope_rejected": oos_ok / oos, "failures": fails}


if __name__ == "__main__":
    r, t = routing_report(), retrieval_report()
    print(f"routing   {r['correct']}/{r['n']} = {r['accuracy']:.0%}")
    for f in r["failures"]:
        print("   MISS", f)
    print(f"retrieval hit@1 {t['hit@1']:.0%}  hit@3 {t['hit@3']:.0%}  out-of-scope rejected {t['out_of_scope_rejected']:.0%}")
    for f in t["failures"]:
        print("   MISS", f)
