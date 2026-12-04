"""Test helper: put an establishment's tradable balance at an exact whole number of units through the credit lifecycle
(retire the excess / issue a labelled 'simulated' top-up), so books stay consistent with credits.verify(). Never edits the wallet directly:
the wallet is only a projection of the serial holdings."""
from app.services import credits


def set_balance(conn, est_ids, units):
    """Caller should have cleared reservations first (UPDATE Credit_Wallet SET reserved_credit = 0 after deleting listings/auctions)."""
    if isinstance(est_ids, int):
        est_ids = [est_ids]
    if conn.in_transaction:
        conn.commit()
    for est in est_ids:
        held = credits.balance(conn, est)["held"]
        if held > units:
            credits.retire(conn, est, held - units, "test reset", "fixture sets an exact balance", "test")
        elif held < units:
            credits.issue_unverified(conn, est, units - held, 2026, "simulated", "test")
    conn.commit()
