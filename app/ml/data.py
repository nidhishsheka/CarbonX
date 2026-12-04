"""Loaders: turn database rows into DataFrames. The only ML module that touches SQL."""
import pandas as pd

from ..dialect import query_df


def _query(sql, conn):
    return query_df(conn, sql)


def load_market_history(conn):
    return _query(
        """SELECT trade_date, avg_price, credits_traded, active_listings, credits_available
           FROM Market_History ORDER BY trade_date ASC""", conn)


def load_emission_series(conn):
    """Per-establishment emissions by period, plus the allowed limit and total emitted so far."""
    series = _query(
        """SELECT e.est_id, e.est_name, ad.period, SUM(er.emission_kg) AS emission_kg
           FROM Emission_Record er
           JOIN Activity_Data ad ON er.activity_id = ad.activity_id
           JOIN Establishment e ON e.est_id = ad.est_id
           GROUP BY e.est_id, e.est_name, ad.period""", conn)
    limits = _query(
        """SELECT est_id, allowed_limit, actual_emission
           FROM Carbon_Report_View WHERE activity_count > 0""", conn)
    return series, limits
