"""Market statistics and history (no Flask request objects in here)."""


def update_market_history(conn, day=None):
    """Recompute the Market_History row for `day` ('YYYY-MM-DD', UTC; default today)."""
    market = conn.execute("""
        SELECT
            MAX(DATE(created_at)) AS trade_date,      -- MAX: every row matches `day`, and PostgreSQL wants an aggregate here
            AVG(price_per_credit) AS avg_price,
            SUM(credit_amount) AS credits_traded,
            SUM(total_amount) AS trade_value
        FROM Credit_Transaction
        WHERE status = 'Completed'
          AND DATE(created_at) = COALESCE(?, DATE('now'))
    """, (day,)).fetchone()

    if market["avg_price"] is None:
        return

    active_listings = conn.execute("""
        SELECT COUNT(*) AS count
        FROM Credit_Listing
        WHERE status = 'Active'
    """).fetchone()["count"]

    credits_available = conn.execute("""
        SELECT COALESCE(SUM(remaining_credit), 0) AS credits
        FROM Credit_Listing
        WHERE status = 'Active'
    """).fetchone()["credits"]

    conn.execute("""
        INSERT INTO Market_History
        (trade_date, avg_price, credits_traded, trade_value,
         active_listings, credits_available)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(trade_date)
        DO UPDATE SET
            avg_price = excluded.avg_price,
            credits_traded = excluded.credits_traded,
            trade_value = excluded.trade_value,
            active_listings = excluded.active_listings,
            credits_available = excluded.credits_available
    """, (
        market["trade_date"],
        market["avg_price"],
        market["credits_traded"],
        market["trade_value"],
        active_listings,
        credits_available
    ))


def get_market_trend(conn):
    rows = conn.execute("""
        SELECT trade_date, avg_price, credits_traded, trade_value
        FROM Market_History
        ORDER BY trade_date ASC
    """).fetchall()

    if len(rows) < 2:
        return {
            "direction": "STABLE",
            "price_change": 0,
            "description": "Not enough historical data to determine market direction."
        }

    first_price = rows[0]["avg_price"]
    latest_price = rows[-1]["avg_price"]

    if first_price == 0:
        price_change = 0
    else:
        price_change = ((latest_price - first_price) / first_price) * 100

    if price_change > 5:
        direction = "BULLISH"
        description = "Carbon credit prices are trending upward."
    elif price_change < -5:
        direction = "BEARISH"
        description = "Carbon credit prices are trending downward."
    else:
        direction = "STABLE"
        description = "Carbon credit prices are relatively stable."

    total_volume = sum(row["credits_traded"] for row in rows)

    return {
        "direction": direction,
        "price_change": round(price_change, 2),
        "description": description,
        "total_volume": total_volume
    }


def get_trade_page_data(conn):
    """All aggregates the /trade page shows. Same queries as before the refactor."""
    one = lambda sql: conn.execute(sql).fetchone()[0]

    establishments = conn.execute(
        "SELECT est_id, est_name FROM Establishment ORDER BY est_name"
    ).fetchall()

    wallets = conn.execute("""
        SELECT cw.est_id, e.est_name, cw.available_credit, cw.reserved_credit
        FROM Credit_Wallet cw
        JOIN Establishment e ON cw.est_id = e.est_id
        ORDER BY e.est_name
    """).fetchall()

    transactions = conn.execute("""
        SELECT ct.transaction_id, s.est_name AS seller, b.est_name AS buyer,
               ct.credit_amount, ct.price_per_credit, ct.total_amount,
               ct.status, ct.created_at
        FROM Credit_Transaction ct
        JOIN Establishment s ON ct.seller_est_id = s.est_id
        JOIN Establishment b ON ct.buyer_est_id = b.est_id
        ORDER BY ct.created_at DESC
        LIMIT 3
    """).fetchall()

    listings = conn.execute("""
        SELECT cl.listing_id, cl.seller_est_id, e.est_name, cl.credit_amount,
               cl.remaining_credit, cl.price_per_credit, cl.status, cl.created_at
        FROM Credit_Listing cl
        JOIN Establishment e ON cl.seller_est_id = e.est_id
        WHERE cl.status = 'Active' AND cl.remaining_credit > 0
        ORDER BY cl.created_at DESC
    """).fetchall()

    price_history = conn.execute("""
        SELECT created_at, price_per_credit, credit_amount, total_amount
        FROM Credit_Transaction
        WHERE status = 'Completed'
        ORDER BY created_at ASC
    """).fetchall()

    daily_market = conn.execute("""
        SELECT DATE(created_at) AS trade_date,
               ROUND(AVG(price_per_credit), 2) AS avg_price,
               SUM(credit_amount) AS credits_traded,
               ROUND(SUM(total_amount), 2) AS trade_value
        FROM Credit_Transaction
        WHERE status = 'Completed'
        GROUP BY DATE(created_at)
        ORDER BY trade_date ASC
    """).fetchall()

    bids = conn.execute("""
        SELECT cb.bid_id, cb.buyer_est_id, e.est_name, cb.remaining_credit, cb.max_price, cb.created_at
        FROM Credit_Bid cb JOIN Establishment e ON cb.buyer_est_id = e.est_id
        WHERE cb.status = 'Open' AND cb.remaining_credit > 0
        ORDER BY cb.max_price DESC, cb.bid_id ASC
    """).fetchall()
    best_bid = bids[0]["max_price"] if bids else None
    best_ask = min((l["price_per_credit"] for l in listings), default=None)

    market_dates = [r["trade_date"] for r in daily_market]
    market_prices = [r["avg_price"] for r in daily_market]

    moving_average = []
    for i in range(len(market_prices)):
        window = market_prices[max(0, i - 2): i + 1]
        moving_average.append(round(sum(window) / len(window), 2))

    current_price = market_prices[-1] if market_prices else 0
    previous_price = market_prices[-2] if len(market_prices) > 1 else current_price
    price_change = ((current_price - previous_price) / previous_price * 100) if previous_price else 0

    if price_change > 1:
        market_trend = "UP"
    elif price_change < -1:
        market_trend = "DOWN"
    else:
        market_trend = "STABLE"

    return dict(
        establishments=establishments,
        wallets=wallets,
        listings=listings,
        bids=bids,
        best_bid=best_bid,
        best_ask=best_ask,
        transactions=transactions,
        active_listings=one("SELECT COUNT(*) FROM Credit_Listing WHERE status = 'Active'"),
        credits_available=one("SELECT COALESCE(SUM(remaining_credit), 0) FROM Credit_Listing WHERE status = 'Active'"),
        average_price=one("SELECT COALESCE(AVG(price_per_credit), 0) FROM Credit_Listing WHERE status = 'Active'"),
        highest_price=one("SELECT COALESCE(MAX(price_per_credit), 0) FROM Credit_Listing WHERE status = 'Active'"),
        lowest_price=one("SELECT COALESCE(MIN(price_per_credit), 0) FROM Credit_Listing WHERE status = 'Active'"),
        total_trade_value=one("SELECT COALESCE(SUM(total_amount), 0) FROM Credit_Transaction WHERE status = 'Completed'"),
        price_history=price_history,
        price_dates=[r["created_at"] for r in price_history],
        price_values=[r["price_per_credit"] for r in price_history],
        market_dates=market_dates,
        market_prices=market_prices,
        moving_average=moving_average,
        current_price=current_price,
        price_change=price_change,
        market_trend=market_trend,
    )
