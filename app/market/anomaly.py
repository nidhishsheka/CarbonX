"""Market-manipulation screening: an anomaly is an investigation signal, not proof of fraud.

Per-trade features (all computable from the trade tape alone):
    price_dev      log price vs the median of the PRIOR 25 trades, in robust (MAD) units, floored so quiet markets don't blow up
    size_dev       log quantity vs the prior 25 trades, robust units
    reverse_flow   1 if the opposite-direction trade between the same two parties exists within 2 days and a similar size (round trip)
    pair_density   trades between this unordered pair in the surrounding 30 days
    day_activity   most trades on this day by any party to this trade
    partner_share  larger of the two parties' share of their prior-60-day volume that went to this counterparty

Detectors:
    rules      the transparent thresholds a compliance officer would write (the same ideas as the platform's rule engine)
    iforest    Isolation Forest on the standardised features (unsupervised: needs no labels)
    ensemble   average of the rank scores of the two; every flag lists the features that pushed it up
Graded on the simulator's planted manipulation: ROC AUC, precision/recall at a fixed review budget, recall per manipulation type.
Flags are leads for a human reviewer. Legitimate markets produce round trips, bursts and off-market prints too.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

PRIOR = 25
WINDOW_REVERSE_DAYS = 2
QTY_TOL = 0.2
FEATURES = ["price_dev", "size_dev", "reverse_flow", "pair_density", "day_activity", "partner_share"]
EXPLAIN_TEXT = {
    "price_dev": "price far from recent trades", "size_dev": "unusual size", "reverse_flow": "credits returned to the counterparty within days",
    "pair_density": "the same two parties trading repeatedly", "day_activity": "one party trading very many times in a day",
    "partner_share": "most of a party's volume going to a single counterparty",
}


def _mad(x):
    med = float(np.median(x))
    return med, 1.4826 * float(np.median(np.abs(np.asarray(x) - med)))


def features(trades):
    """trades: DataFrame with trade_id, day (int), seller, buyer, qty, price. Returns a feature DataFrame aligned with trades (by position)."""
    t = trades.sort_values(["day", "trade_id"]).reset_index(drop=True)
    n = len(t)
    lp, lq = np.log(t.price.to_numpy()), np.log(t.qty.to_numpy())
    price_dev, size_dev = np.zeros(n), np.zeros(n)
    for i in range(n):
        lo = max(0, i - PRIOR)
        if i - lo < 8:
            continue
        m, s = _mad(lp[lo:i])
        price_dev[i] = (lp[i] - m) / max(s, 0.01)
        m, s = _mad(lq[lo:i])
        size_dev[i] = (lq[i] - m) / max(s, 0.2)
    day, sell, buy, qty = t.day.to_numpy(), t.seller.to_numpy(), t.buyer.to_numpy(), t.qty.to_numpy()
    by_dir, by_pair, by_party_day = {}, {}, {}
    for i in range(n):
        by_dir.setdefault((sell[i], buy[i]), []).append(i)
        by_pair.setdefault(frozenset((sell[i], buy[i])), []).append(i)
        for a in (sell[i], buy[i]):
            by_party_day[(a, day[i])] = by_party_day.get((a, day[i]), 0) + 1
    reverse = np.zeros(n)
    for i in range(n):
        for j in by_dir.get((buy[i], sell[i]), []):
            if abs(day[j] - day[i]) <= WINDOW_REVERSE_DAYS and abs(qty[j] - qty[i]) <= QTY_TOL * max(qty[j], qty[i]):
                reverse[i] = 1.0
                break
    pair_density = np.array([sum(1 for j in by_pair[frozenset((sell[i], buy[i]))] if abs(day[j] - day[i]) <= 15) for i in range(n)], float)
    activity = np.array([max(by_party_day[(sell[i], day[i])], by_party_day[(buy[i], day[i])]) for i in range(n)], float)
    share = np.zeros(n)
    party_trades = {}
    for i in range(n):
        for a in (sell[i], buy[i]):
            party_trades.setdefault(a, []).append(i)
    for a, idx in party_trades.items():
        idx = np.array(idx)
        for pos, i in enumerate(idx):
            prior = idx[(day[idx] >= day[i] - 60) & (idx <= i)]
            if len(prior) < 3:
                continue
            other = lambda k: buy[k] if sell[k] == a else sell[k]            # noqa: E731
            counter = other(i)
            vol = sum(qty[k] for k in prior)
            with_c = sum(qty[k] for k in prior if other(k) == counter)
            share[i] = max(share[i], with_c / vol if vol > 0 else 0.0)
    out = pd.DataFrame({"trade_id": t.trade_id.to_numpy(), "price_dev": np.abs(price_dev), "size_dev": np.abs(size_dev), "reverse_flow": reverse,
                        "pair_density": pair_density, "day_activity": activity, "partner_share": share})
    return out


def rule_score(f):
    """0..1 score from transparent thresholds (the most suspicious single signal, softened by supporting ones)."""
    s = np.maximum.reduce([
        np.clip((f.price_dev.to_numpy() - 3.0) / 5.0, 0, 1), f.reverse_flow.to_numpy() * 0.9,
        np.clip((f.day_activity.to_numpy() - 6.0) / 8.0, 0, 1), np.clip((f.pair_density.to_numpy() - 3.0) / 4.0, 0, 1) * 0.6])
    return s


def _rank01(x):
    x = np.asarray(x, float)
    return (x.argsort(kind="stable").argsort() + 1) / len(x)


def score_trades(trades, seed=0, contamination=0.05, n_estimators=200):
    """-> DataFrame trade_id, rules, iforest, ensemble (higher = more suspicious), plus the features and a top-feature explanation."""
    f = features(trades)
    X = f[FEATURES].to_numpy(float)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (X - mu) / sd
    iso = IsolationForest(n_estimators=n_estimators, contamination=contamination, random_state=seed).fit(Z)
    iforest = -iso.score_samples(Z)
    rules = rule_score(f)
    ens = 0.5 * _rank01(rules) + 0.5 * _rank01(iforest)
    # explanation: which standardised features are most extreme for this trade (positive direction only)
    top = [", ".join(EXPLAIN_TEXT[FEATURES[j]] for j in np.argsort(-row)[:2] if row[j] > 1.0) for row in Z]
    out = f.copy()
    out["rules"], out["iforest"], out["ensemble"], out["why"] = rules, iforest, ens, top
    return out


# ----------------------------------------------------------------------------------------------------- grading
def auc(score, label):
    """ROC AUC by the rank-sum (Mann-Whitney) identity, with ties handled by average ranks."""
    s, y = np.asarray(score, float), np.asarray(label, int)
    pos, neg = y.sum(), len(y) - y.sum()
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = pd.Series(s).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def precision_recall_at(score, label, k):
    order = np.argsort(-np.asarray(score, float), kind="stable")[:k]
    y = np.asarray(label, int)
    hit = int(y[order].sum())
    return {"k": int(k), "precision": hit / k if k else float("nan"), "recall": hit / max(1, int(y.sum()))}


def grade(trades, scored, budget_frac=0.06):
    """Per detector: AUC, precision and recall at a review budget (fraction of all trades), and recall per planted kind."""
    t = trades.sort_values(["day", "trade_id"]).reset_index(drop=True)
    y = t.label.to_numpy()
    k = max(1, int(round(budget_frac * len(t))))
    out = {}
    for name in ("rules", "iforest", "ensemble"):
        sc = scored[name].to_numpy()
        pr = precision_recall_at(sc, y, k)
        flagged = np.zeros(len(t), bool)
        flagged[np.argsort(-sc, kind="stable")[:k]] = True
        per_kind = {kind: float(flagged[(t.kind == kind).to_numpy()].mean()) for kind in t.kind.dropna().unique()}
        out[name] = {"auc": auc(sc, y), "precision": pr["precision"], "recall": pr["recall"], "recall_by_kind": per_kind, "k": k}
    return out
