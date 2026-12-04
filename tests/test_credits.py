"""Credit lifecycle: eligibility, four-eyes issuance, serial numbers, transfer, retirement, and the invariants that hold it together."""
import threading

import pytest

from app import dialect
from app.db import connect
import seed
from app.services import credits as C
from app.services import emission_calc as EC
from app.services.establishments import create_establishment

VINTAGE = 2026


@pytest.fixture
def db_path(tmp_path):
    """A database with no demo establishments: the lifecycle tests assume serials start at 1 and nothing is held yet.
    (Demo balances become labelled 'legacy_opening' batches at startup; that path has its own tests below.)"""
    path = str(tmp_path / "credits.db")
    seed.build(path, demo=False, admin_user="admin", admin_password="admin-pass-123")
    return path


@pytest.fixture
def conn(db_path):
    c = connect(db_path)
    yield c
    c.rollback()
    c.close()


def mk_est(conn, name, kg=5_000_000, activity_kwh=1000, year="2026"):
    est = create_establishment(conn, name, "Steel", "Udupi", kg, 2022)
    if activity_kwh:
        conn.execute("INSERT INTO Activity_Data (est_id, source_id, quantity, period) VALUES (?, 3, ?, ?)", (est, activity_kwh, year))
        EC.sync(conn, est)
        verify_all(conn, est)
    conn.commit()
    return est


def verify_all(conn, est):
    for (cid,) in conn.execute("SELECT calc_id FROM Emission_Calc WHERE est_id = ?", (est,)).fetchall():
        EC.attach_evidence(conn, cid, "meter invoice", "ab" * 32, "plant-clerk")
        EC.review(conn, cid, "verifier-vera", "verified")


@pytest.fixture
def issuer(conn):
    return mk_est(conn, "Issuer Steel")


@pytest.fixture
def other(conn):
    return mk_est(conn, "Other Cement", activity_kwh=0)


def issue(conn, est, qty=100, requester="alice", approver="bob"):
    rid = C.request_issuance(conn, est, VINTAGE, qty, requester)
    return C.decide(conn, rid, approver)


def one(conn, sql, *a):
    return conn.execute(sql, a).fetchone()[0]


def bypass(conn, table):
    """Switch a table's guards off so a test can simulate someone with raw database access."""
    if conn.dialect == "postgres":
        conn.execute_raw('ALTER TABLE %s DISABLE TRIGGER USER' % table.lower())
    else:
        for (n,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger' AND tbl_name = ?", (table,)).fetchall():
            conn.execute("DROP TRIGGER %s" % n)
    conn.commit()


# ------------------------------------------------------------------------------------------------ eligibility
def test_eligibility_reports_surplus_and_blockers(conn, issuer, other):
    e = C.eligibility(conn, issuer, VINTAGE)
    assert e["eligible"] and e["records"] == 1 and e["unverified_records"] == 0 and e["headroom_t"] > 1000
    assert C.eligibility(conn, issuer, 2020)["blockers"][0] == "no emission records for that vintage"
    n = C.eligibility(conn, other, VINTAGE)
    assert not n["eligible"] and "no emission records for that vintage" in n["blockers"]
    cid = one(conn, "SELECT MIN(calc_id) FROM Emission_Calc WHERE est_id = ?", issuer)
    EC.review(conn, cid, "verifier-vera", "rejected", note="meter reading illegible")
    assert "1 emission record(s) of that vintage are not verified" in C.eligibility(conn, issuer, VINTAGE)["blockers"]
    EC.review(conn, cid, "verifier-vera", "verified")
    EC.mark_provenance(conn, [issuer], "simulated")
    EC.sync(conn, issuer)
    assert "the emission data is simulated" in C.eligibility(conn, issuer, VINTAGE)["blockers"]
    with pytest.raises(C.CreditError):
        C.eligibility(conn, 999999, VINTAGE)


def test_a_deficit_establishment_has_no_headroom(conn):
    est = mk_est(conn, "Deficit Works", kg=500, activity_kwh=5000)
    e = C.eligibility(conn, est, VINTAGE)
    assert e["headroom_t"] == 0 and not e["eligible"] and e["blockers"][-1] == "no allowance surplus left to issue against"


# ------------------------------------------------------------------------------------------------ issuance
def test_request_and_approval_issue_a_serial_numbered_batch(conn, issuer):
    rid = C.request_issuance(conn, issuer, VINTAGE, 100, "alice")
    assert one(conn, "SELECT status FROM Credit_Request WHERE request_id = ?", rid) == "pending"
    assert C.balance(conn, issuer)["held"] == 0                                     # nothing exists until it is approved
    b = C.decide(conn, rid, "bob", note="checked the records")
    batch = conn.execute("SELECT * FROM Credit_Batch WHERE batch_id = ?", (b,)).fetchone()
    assert (batch["serial_start"], batch["serial_end"], batch["quantity"], batch["source"], batch["issued_by"]) == (1, 100, 100, "verified", "bob")
    assert batch["methodology"] == C.METHOD and len(batch["evidence"]) == 64 and batch["request_id"] == rid
    assert C.balance(conn, issuer) == {"est_id": issuer, "held": 100, "retired": 0, "held_by_source": {"verified": 100}}
    assert C.holdings(conn, issuer)[0]["serial"] == "CX-2026-000000001-000000100"
    ev = conn.execute("SELECT * FROM Credit_Event").fetchall()
    assert len(ev) == 1 and ev[0]["event_type"] == "issue" and ev[0]["to_est"] == issuer and ev[0]["from_est"] is None
    assert one(conn, "SELECT status FROM Credit_Request WHERE request_id = ?", rid) == "approved"
    assert C.verify(conn)["ok"]
    b2 = issue(conn, issuer, 50)
    assert conn.execute("SELECT serial_start, serial_end FROM Credit_Batch WHERE batch_id = ?", (b2,)).fetchone()[:] == (101, 150)


def test_nobody_approves_their_own_request_in_the_service_or_the_database(conn, issuer):
    rid = C.request_issuance(conn, issuer, VINTAGE, 10, "alice")
    with pytest.raises(C.CreditError, match="person who made it"):
        C.decide(conn, rid, "alice")
    with pytest.raises(dialect.IntegrityError):
        conn.execute("UPDATE Credit_Request SET status = 'approved', decided_by = 'alice' WHERE request_id = ?", (rid,))
    conn.rollback()
    with pytest.raises(dialect.IntegrityError):                                      # a decision needs a decider, a pending request has none
        conn.execute("UPDATE Credit_Request SET status = 'approved' WHERE request_id = ?", (rid,))
    conn.rollback()


def test_decisions_are_final(conn, issuer):
    rid = C.request_issuance(conn, issuer, VINTAGE, 10, "alice")
    assert C.decide(conn, rid, "bob", approve=False, note="evidence incomplete") is None
    assert C.balance(conn, issuer)["held"] == 0 and one(conn, "SELECT COUNT(*) FROM Credit_Batch") == 0
    with pytest.raises(C.CreditError, match="already been decided"):
        C.decide(conn, rid, "carol")
    with pytest.raises(dialect.IntegrityError):
        conn.execute("UPDATE Credit_Request SET status = 'pending', decided_by = NULL WHERE request_id = ?", (rid,))
    conn.rollback()
    with pytest.raises(dialect.IntegrityError):
        conn.execute("DELETE FROM Credit_Request WHERE request_id = ?", (rid,))
    conn.rollback()
    with pytest.raises(C.CreditError, match="no such request"):
        C.decide(conn, 9999, "bob")


@pytest.mark.parametrize("bad", [0, -5, 1.5, "10", None, True, 10_000_001])
def test_quantities_must_be_whole_positive_and_bounded(conn, issuer, bad):
    with pytest.raises(C.CreditError):
        C.request_issuance(conn, issuer, VINTAGE, bad, "alice")


def test_request_validation(conn, issuer, other):
    for args in [(issuer, 1999, 1, "a"), (issuer, 2999, 1, "a"), (issuer, VINTAGE, 1, ""), (issuer, VINTAGE, 1, None), (other, VINTAGE, 1, "a"),
                 (999999, VINTAGE, 1, "a")]:
        with pytest.raises(C.CreditError):
            C.request_issuance(conn, *args)
    assert C.request_issuance(conn, issuer, 2026, 3.0, "a")                       # a whole-number float is accepted
    assert one(conn, "SELECT quantity FROM Credit_Request") == 3


def test_requests_cannot_exceed_the_allowance_surplus_and_pending_counts_against_it(conn, issuer):
    room = C.eligibility(conn, issuer, VINTAGE)["headroom_t"]
    with pytest.raises(C.CreditError, match="only %d t" % room):
        C.request_issuance(conn, issuer, VINTAGE, room + 1, "alice")
    r1 = C.request_issuance(conn, issuer, VINTAGE, room - 10, "alice")
    assert C.eligibility(conn, issuer, VINTAGE)["headroom_t"] == 10
    with pytest.raises(C.CreditError):
        C.request_issuance(conn, issuer, VINTAGE, 11, "alice")
    C.request_issuance(conn, issuer, VINTAGE, 10, "alice")
    assert not C.eligibility(conn, issuer, VINTAGE)["eligible"]
    assert C.decide(conn, r1, "bob")                                                # approving its own pending quantity is not "over"
    assert C.verify(conn)["ok"]


def test_approval_rechecks_the_evidence(conn, issuer):
    rid = C.request_issuance(conn, issuer, VINTAGE, 10, "alice")
    cid = one(conn, "SELECT MIN(calc_id) FROM Emission_Calc WHERE est_id = ?", issuer)
    EC.review(conn, cid, "verifier-vera", "rejected", note="found a metering error")   # a verifier changed their mind in between
    conn.commit()
    with pytest.raises(C.CreditError, match="no longer eligible"):
        C.decide(conn, rid, "bob")
    assert one(conn, "SELECT COUNT(*) FROM Credit_Batch") == 0 and one(conn, "SELECT status FROM Credit_Request WHERE request_id = ?", rid) == "pending"


def test_a_shrunken_surplus_blocks_approval(conn, issuer):
    room = C.eligibility(conn, issuer, VINTAGE)["headroom_t"]
    rid = C.request_issuance(conn, issuer, VINTAGE, room, "alice")
    conn.execute("UPDATE Activity_Data SET quantity = quantity * 100000 WHERE est_id = ?", (issuer,))   # actual emissions explode
    conn.execute("UPDATE Emission_Record SET emission_kg = emission_kg * 100000 WHERE activity_id IN (SELECT activity_id FROM Activity_Data WHERE est_id = ?)", (issuer,))
    EC.sync(conn, issuer)
    verify_all(conn, issuer)                                                         # re-verified, but the surplus is gone
    conn.commit()
    with pytest.raises(C.CreditError, match="surplus"):
        C.decide(conn, rid, "bob")


def test_unverified_sources_are_labelled_and_never_look_verified(conn, issuer, other):
    b = C.issue_unverified(conn, other, 40, 2026, "simulated", "sim")
    C.issue_unverified(conn, other, 5, 2024, "legacy_opening", "migration")
    assert C.balance(conn, other)["held_by_source"] == {"simulated": 40, "legacy_opening": 5}
    assert one(conn, "SELECT methodology FROM Credit_Batch WHERE batch_id = ?", b) == "simulated"
    with pytest.raises(C.CreditError):
        C.issue_unverified(conn, other, 5, 2026, "verified", "x")
    with pytest.raises(dialect.IntegrityError):                                       # the database also refuses 'verified' without a request
        conn.execute("INSERT INTO Credit_Batch (est_id, vintage, quantity, serial_start, serial_end, source, methodology, evidence, issued_by) "
                     "VALUES (?, 2026, 1, 900, 900, 'verified', 'm', 'e', 'x')", (other,))
    conn.rollback()
    assert C.verify(conn)["ok"]


# ------------------------------------------------------------------------------------------------ movement
def test_transfer_splits_ranges_and_conserves_units(conn, issuer, other):
    issue(conn, issuer, 100)
    got = C.transfer(conn, issuer, other, 30, "alice", ref="deal-1")
    assert got == [(1, 30)]
    assert C.balance(conn, issuer)["held"] == 70 and C.balance(conn, other)["held"] == 30
    assert [(h["serial_start"], h["serial_end"]) for h in C.holdings(conn, issuer)] == [(31, 100)]
    assert [(h["serial_start"], h["serial_end"]) for h in C.holdings(conn, other)] == [(1, 30)]
    got2 = C.transfer(conn, issuer, other, 5, "alice")
    assert got2 == [(31, 35)]
    assert [(h["serial_start"], h["serial_end"]) for h in C.holdings(conn, other)] == [(1, 30), (31, 35)]
    ev = conn.execute("SELECT event_type, from_est, to_est, quantity, ref FROM Credit_Event WHERE event_type = 'transfer' ORDER BY event_id").fetchall()
    assert [tuple(e) for e in ev] == [("transfer", issuer, other, 30, "deal-1"), ("transfer", issuer, other, 5, None)]
    assert C.balance(conn, issuer)["held"] + C.balance(conn, other)["held"] == 100
    assert C.verify(conn)["ok"]


def test_a_transfer_spanning_batches_emits_one_event_per_range(conn, issuer, other):
    issue(conn, issuer, 10)
    issue(conn, issuer, 10)
    got = C.transfer(conn, issuer, other, 15, "alice")
    assert got == [(1, 10), (11, 15)]
    assert one(conn, "SELECT COUNT(*) FROM Credit_Event WHERE event_type = 'transfer'") == 2
    assert C.verify(conn)["ok"]


def test_transfer_validation(conn, issuer, other):
    issue(conn, issuer, 10)
    for args, msg in [((issuer, other, 11, "a"), "insufficient"), ((issuer, issuer, 1, "a"), "same establishment"), ((issuer, other, 0, "a"), "between"),
                      ((issuer, other, 1, ""), "acting user"), ((issuer, 999999, 1, "a"), "no such establishment"), ((other, issuer, 1, "a"), "insufficient")]:
        with pytest.raises(C.CreditError, match=msg):
            C.transfer(conn, *args)
    assert C.balance(conn, issuer)["held"] == 10 and one(conn, "SELECT COUNT(*) FROM Credit_Event") == 1            # failures changed nothing


def test_retirement_is_permanent(conn, issuer, other):
    issue(conn, issuer, 100)
    C.transfer(conn, issuer, other, 40, "alice")
    rid = C.retire(conn, other, 25, "Acme Ltd", "FY2026 voluntary offset", "carol")
    assert C.balance(conn, other) == {"est_id": other, "held": 15, "retired": 25, "held_by_source": {"verified": 15}}
    r = conn.execute("SELECT * FROM Credit_Retirement WHERE retirement_id = ?", (rid,)).fetchone()
    assert (r["quantity"], r["beneficiary"], r["retired_by"]) == (25, "Acme Ltd", "carol")
    assert [(h["serial_start"], h["serial_end"]) for h in C.holdings(conn, other)] == [(26, 40)]
    with pytest.raises(C.CreditError, match="insufficient"):
        C.retire(conn, other, 16, "x", "y", "carol")                                  # only 15 left; the 25 retired units cannot be reused
    with pytest.raises(C.CreditError, match="insufficient"):
        C.transfer(conn, other, issuer, 16, "carol")
    C.transfer(conn, other, issuer, 15, "carol")
    assert C.balance(conn, other)["held"] == 0 and C.balance(conn, issuer)["held"] == 75
    ev = conn.execute("SELECT event_type, quantity, to_est FROM Credit_Event WHERE event_type = 'retire'").fetchall()
    assert len(ev) == 1 and ev[0]["quantity"] == 25 and ev[0]["to_est"] is None
    assert C.verify(conn)["ok"]


def test_retirement_validation(conn, issuer):
    issue(conn, issuer, 10)
    for args in [(issuer, 1, "", "reason", "a"), (issuer, 1, "ben", "", "a"), (issuer, 1, "b" * 201, "r", "a"), (issuer, 1, "b", "r" * 501, "a"),
                 (issuer, 0, "b", "r", "a"), (issuer, 1, "b", "r", "")]:
        with pytest.raises(C.CreditError):
            C.retire(conn, *args)
    assert one(conn, "SELECT COUNT(*) FROM Credit_Retirement") == 0


# ------------------------------------------------------------------------------------------------ the database refuses rewrites
def test_history_cannot_be_rewritten_through_sql(conn, issuer, other):
    issue(conn, issuer, 100)
    C.transfer(conn, issuer, other, 10, "a")
    C.retire(conn, other, 4, "b", "r", "a")
    attempts = [
        "UPDATE Credit_Holding SET status = 'active' WHERE status = 'retired'",                 # un-retire
        "UPDATE Credit_Holding SET status = 'active' WHERE status = 'superseded'",
        "UPDATE Credit_Holding SET owner_est_id = %d WHERE status = 'active' AND owner_est_id = %d" % (other, issuer),   # steal
        "UPDATE Credit_Holding SET serial_end = serial_end + 5 WHERE status = 'active'",
        "UPDATE Credit_Holding SET status = 'retired' WHERE status = 'retired'",
        "DELETE FROM Credit_Holding", "DELETE FROM Credit_Event", "UPDATE Credit_Event SET quantity = 1",
        "DELETE FROM Credit_Batch", "UPDATE Credit_Batch SET quantity = 999999", "UPDATE Credit_Batch SET est_id = %d" % other,
        "DELETE FROM Credit_Retirement", "UPDATE Credit_Retirement SET quantity = 1",
    ]
    for sql in attempts:
        with pytest.raises(dialect.IntegrityError):
            conn.execute(sql)
        conn.rollback()
    assert C.verify(conn)["ok"]


def test_a_holding_can_be_retired_once_and_only_from_active(conn, issuer):
    issue(conn, issuer, 10)
    hid = one(conn, "SELECT holding_id FROM Credit_Holding WHERE status = 'active'")
    conn.execute("UPDATE Credit_Holding SET status = 'retired' WHERE holding_id = ?", (hid,))
    conn.commit()
    with pytest.raises(dialect.IntegrityError):
        conn.execute("UPDATE Credit_Holding SET status = 'superseded' WHERE holding_id = ?", (hid,))
    conn.rollback()
    v = C.verify(conn)                                                               # the raw retirement left no record: the books disagree
    assert not v["ok"]


def test_two_active_holdings_cannot_start_at_the_same_serial(conn, issuer):
    issue(conn, issuer, 10)
    with pytest.raises(dialect.IntegrityError):
        conn.execute("INSERT INTO Credit_Holding (batch_id, owner_est_id, serial_start, serial_end) SELECT batch_id, owner_est_id, serial_start, serial_end "
                     "FROM Credit_Holding WHERE status = 'active'")
    conn.rollback()


def test_batches_cannot_reuse_serials(conn, issuer):
    issue(conn, issuer, 10)
    with pytest.raises(dialect.IntegrityError):
        conn.execute("INSERT INTO Credit_Batch (est_id, vintage, quantity, serial_start, serial_end, source, methodology, evidence, issued_by) "
                     "VALUES (?, 2026, 3, 1, 3, 'simulated', 'm', 'e', 'x')", (issuer,))
    conn.rollback()
    with pytest.raises(dialect.IntegrityError):                                       # range length must match the quantity
        conn.execute("INSERT INTO Credit_Batch (est_id, vintage, quantity, serial_start, serial_end, source, methodology, evidence, issued_by) "
                     "VALUES (?, 2026, 3, 50, 99, 'simulated', 'm', 'e', 'x')", (issuer,))
    conn.rollback()


# ------------------------------------------------------------------------------------------------ verify() detects tampering
@pytest.mark.parametrize("table,sql,fragment", [
    ("Credit_Event", "UPDATE Credit_Event SET quantity = quantity WHERE event_id = 1", None),       # control: no change, still ok
    ("Credit_Event", "UPDATE Credit_Event SET actor = 'mallory' WHERE event_id = 2", "contents do not match"),
    ("Credit_Event", "UPDATE Credit_Event SET prev_hash = '%s' WHERE event_id = 2" % ("a" * 64), "chain broken"),
    ("Credit_Holding", "UPDATE Credit_Holding SET serial_end = serial_end - 1 WHERE status = 'active' AND serial_start = 1", "gap or overlap|do not cover"),
    ("Credit_Holding", "UPDATE Credit_Holding SET owner_est_id = (SELECT MIN(est_id) FROM Establishment WHERE est_id <> owner_est_id) WHERE status = 'active'", "events say"),
    ("Credit_Batch", "UPDATE Credit_Batch SET serial_start = 2, serial_end = 101 WHERE batch_id = 1", "overlap|cover|gap"),
])
def test_verify_detects_changes_made_behind_the_applications_back(conn, issuer, table, sql, fragment):
    issue(conn, issuer, 100)
    C.transfer(conn, issuer, mk_est(conn, "Buyer X", activity_kwh=0), 10, "a")
    assert C.verify(conn)["ok"]
    bypass(conn, table)
    conn.execute(sql)
    conn.commit()
    v = C.verify(conn)
    if fragment is None:
        assert v["ok"]
    else:
        import re
        assert not v["ok"] and any(re.search(fragment, p) for p in v["problems"]), v["problems"]


def test_a_forged_batch_without_an_approved_request_is_flagged(conn, issuer):
    issue(conn, issuer, 10)
    bypass(conn, "Credit_Request")
    conn.execute("UPDATE Credit_Request SET quantity = 11")                           # the approval no longer matches what was issued
    conn.commit()
    assert any("approved request" in p for p in C.verify(conn)["problems"])


# ------------------------------------------------------------------------------------------------ concurrency
def test_concurrent_transfers_never_overdraw(db_path, conn, issuer, other):
    issue(conn, issuer, 100)
    conn.commit()
    results, errors = [], []

    def go():
        c = connect(db_path)
        try:
            C.transfer(c, issuer, other, 30, "t")
            results.append("ok")
        except C.CreditError:
            results.append("refused")
        except Exception as e:                                                        # noqa: BLE001
            errors.append(repr(e))
        finally:
            c.close()
    ts = [threading.Thread(target=go) for _ in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert errors == [] and results.count("ok") == 3 and results.count("refused") == 3
    assert C.balance(conn, issuer)["held"] == 10 and C.balance(conn, other)["held"] == 90
    assert C.verify(conn)["ok"]


def test_concurrent_requests_cannot_jointly_exceed_the_surplus(db_path, conn, issuer):
    room = C.eligibility(conn, issuer, VINTAGE)["headroom_t"]
    results = []

    def go():
        c = connect(db_path)
        try:
            C.request_issuance(c, issuer, VINTAGE, room // 2 + 1, "alice")
            results.append("ok")
        except C.CreditError:
            results.append("refused")
        finally:
            c.close()
    ts = [threading.Thread(target=go) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert results.count("ok") == 1


# ------------------------------------------------------------------------------------------------ commitments (credit_audit)
from app.services import credit_audit as CA


def test_empty_state_has_stable_commitments(conn):
    cur = CA.current(conn)
    assert cur["credit_head"] == 0 and cur["credit_root"] == CA.EMPTY and cur["trade_head"] >= 0 and len(cur["combined"]) == 64


def test_credit_roots_are_prefix_stable_and_proofs_verify_offline(conn, issuer, other):
    issue(conn, issuer, 50)
    early = CA.credit_snapshot(conn)
    C.transfer(conn, issuer, other, 10, "a")
    C.retire(conn, other, 4, "b", "r", "a")
    later = CA.credit_snapshot(conn)
    assert later["count"] == 3 and later["root"] != early["root"]
    assert CA.credit_snapshot(conn, early["head_event"])["root"] == early["root"]                  # a prefix root never changes
    p = CA.credit_proof(conn, 2)
    assert p["tree_size"] == 3 and p["root"] == later["root"]
    assert CA.check_proof(p["record"], p["path"], p["root"])
    assert not CA.check_proof(p["record"].replace("transfer", "retire"), p["path"], p["root"])        # an altered record fails
    assert not CA.check_proof(p["record"], p["path"], early["root"])                                  # a different root fails
    assert CA.credit_proof(conn, 99) is None
    older = CA.credit_proof(conn, 1, upto=early["head_event"])
    assert older["root"] == early["root"] and CA.check_proof(older["record"], older["path"], early["root"])


def test_checkpoints_are_idempotent_append_only_and_reverified(conn, issuer, other):
    issue(conn, issuer, 50)
    a = CA.checkpoint(conn, "alice")
    assert a["new"] and CA.checkpoint(conn, "alice")["new"] is False and CA.checkpoint(conn, "bob")["checkpoint_id"] == a["checkpoint_id"]
    C.transfer(conn, issuer, other, 5, "a")
    b = CA.checkpoint(conn, "alice")
    assert b["new"] and b["credit_head"] == 2 and b["combined"] != a["combined"]
    v = CA.verify_checkpoints(conn)
    assert v == {"ok": True, "checkpoints": 2, "problems": []}
    for sql in ("UPDATE Integrity_Checkpoint SET trade_root = 'x'", "DELETE FROM Integrity_Checkpoint"):
        with pytest.raises(dialect.IntegrityError):
            conn.execute(sql)
        conn.rollback()
    with pytest.raises(ValueError):
        CA.checkpoint(conn, "")


def test_a_rewritten_event_log_fails_an_old_checkpoint_even_if_its_own_chain_is_rebuilt(conn, issuer, other):
    issue(conn, issuer, 50)
    C.transfer(conn, issuer, other, 10, "a")
    CA.checkpoint(conn, "alice")
    bypass(conn, "Credit_Event")
    conn.execute("UPDATE Credit_Event SET actor = 'mallory' WHERE event_id = 2")
    conn.commit()
    v = CA.verify_checkpoints(conn)
    assert not v["ok"] and any("credit event log" in p for p in v["problems"])


def test_calc_root_tracks_figures_and_approvals(conn, issuer):
    before = CA.calc_snapshot(conn)
    cid = one(conn, "SELECT MIN(calc_id) FROM Emission_Calc WHERE est_id = ?", issuer)
    EC.review(conn, cid, "verifier-vera", "rejected", note="x")
    after = CA.calc_snapshot(conn)
    assert before["root"] != after["root"] and before["count"] == after["count"]
    EC.review(conn, cid, "verifier-vera", "verified")
    assert CA.calc_snapshot(conn)["root"] == before["root"]


# ------------------------------------------------------------------------------------------------ MRV: evidence and review
def test_a_flag_set_directly_is_not_a_verification(conn):
    reviewed = mk_est(conn, "Reviewed Works")                                          # evidence + independent review
    est = create_establishment(conn, "Flag Only", "Steel", "Udupi", 5_000_000, 2022)
    conn.execute("INSERT INTO Activity_Data (est_id, source_id, quantity, period) VALUES (?, 3, 1000, '2026')", (est,))
    EC.sync(conn, est)
    conn.execute("UPDATE Emission_Calc SET verification_status = 'verified' WHERE est_id = ?", (est,))   # someone with database access flips the flag
    conn.commit()
    e = C.eligibility(conn, est, VINTAGE)
    assert not e["eligible"] and e["unverified_records"] == 1                           # it does not count without a matching review
    with pytest.raises(C.CreditError):
        C.request_issuance(conn, est, VINTAGE, 1, "alice")
    assert C.eligibility(conn, reviewed, VINTAGE)["eligible"]


def test_review_rules(conn):
    est = mk_est(conn, "Review Works", activity_kwh=0)
    conn.execute("INSERT INTO Activity_Data (est_id, source_id, quantity, period) VALUES (?, 3, 100, '2026')", (est,))
    EC.sync(conn, est)
    cid = one(conn, "SELECT calc_id FROM Emission_Calc WHERE est_id = ?", est)
    with pytest.raises(EC.ReviewError, match="without supporting evidence"):
        EC.review(conn, cid, "vera", "verified")
    for bad in ("", "short", "z" * 64, "g" * 64, None):
        with pytest.raises(EC.ReviewError):
            EC.attach_evidence(conn, cid, "invoice", bad, "clerk")
    for bad in ("", None, "x" * 301):
        with pytest.raises(EC.ReviewError):
            EC.attach_evidence(conn, cid, bad, "ab" * 32, "clerk")
    with pytest.raises(EC.ReviewError):
        EC.attach_evidence(conn, cid, "invoice", "ab" * 32, "")
    with pytest.raises(EC.ReviewError, match="no such"):
        EC.attach_evidence(conn, 999999, "invoice", "ab" * 32, "clerk")
    EC.attach_evidence(conn, cid, "invoice", ("AB" * 32), "clerk")                      # upper-case hex is normalised
    assert one(conn, "SELECT sha256 FROM Calc_Evidence") == "ab" * 32
    with pytest.raises(EC.ReviewError, match="supplied the evidence"):
        EC.review(conn, cid, "clerk", "verified")                                        # independence
    with pytest.raises(EC.ReviewError, match="needs a note"):
        EC.review(conn, cid, "vera", "rejected")
    for bad in ("approved", None, ""):
        with pytest.raises(EC.ReviewError):
            EC.review(conn, cid, "vera", bad)
    with pytest.raises(EC.ReviewError):
        EC.review(conn, cid, "", "verified")
    with pytest.raises(EC.ReviewError, match="no such"):
        EC.review(conn, 999999, "vera", "verified")
    EC.review(conn, cid, "vera", "verified", note="invoice matches meter")
    assert EC.effectively_verified(conn, cid)
    r = conn.execute("SELECT * FROM Calc_Review").fetchall()
    assert len(r) == 1 and r[0]["reviewer"] == "vera" and r[0]["input_hash"] == one(conn, "SELECT input_hash FROM Emission_Calc WHERE calc_id = ?", cid)


def test_a_review_goes_stale_when_the_figure_changes(conn):
    est = mk_est(conn, "Stale Works", activity_kwh=0)
    conn.execute("INSERT INTO Activity_Data (est_id, source_id, quantity, period) VALUES (?, 3, 100, '2026')", (est,))
    EC.sync(conn, est)
    cid = one(conn, "SELECT calc_id FROM Emission_Calc WHERE est_id = ?", est)
    EC.attach_evidence(conn, cid, "invoice", "cd" * 32, "clerk")
    EC.review(conn, cid, "vera", "verified")
    assert EC.effectively_verified(conn, cid)
    conn.execute("UPDATE Emission_Record SET emission_kg = emission_kg * 2 WHERE activity_id IN (SELECT activity_id FROM Activity_Data WHERE est_id = ?)", (est,))
    EC.sync(conn, est)
    assert not EC.effectively_verified(conn, cid) and one(conn, "SELECT verification_status FROM Emission_Calc WHERE calc_id = ?", cid) == "unverified"
    conn.execute("UPDATE Emission_Calc SET verification_status = 'verified' WHERE calc_id = ?", (cid,))       # flag forced back: the review is for the old figure
    assert not EC.effectively_verified(conn, cid)


def test_review_and_evidence_logs_are_append_only(conn, issuer):
    for sql in ("UPDATE Calc_Review SET decision = 'rejected', note = 'x'", "DELETE FROM Calc_Review", "UPDATE Calc_Evidence SET description = 'x'", "DELETE FROM Calc_Evidence"):
        with pytest.raises(dialect.IntegrityError):
            conn.execute(sql)
        conn.rollback()
    with pytest.raises(dialect.IntegrityError):
        conn.execute("INSERT INTO Calc_Review (calc_id, decision, reviewer, input_hash) VALUES (1, 'rejected', 'v', 'h')")      # rejection without a note
    conn.rollback()


def test_anomalies_flag_figures_far_above_the_establishments_own_history(conn):
    est = create_establishment(conn, "Spiky Works", "Steel", "Udupi", 5_000_000, 2022)
    for m in range(1, 9):
        conn.execute("INSERT INTO Activity_Data (est_id, source_id, quantity, period) VALUES (?, 3, ?, ?)", (est, 1000 if m != 8 else 9000, "2025-%02d" % m))
    EC.sync(conn, est)
    flagged = EC.anomalies(conn, est)
    assert len(flagged) == 1 and flagged[0]["ratio"] == pytest.approx(9.0)
    assert EC.anomalies(conn, est, min_n=9) == []                                       # too little history to judge
    cid = flagged[0]["calc_id"]
    EC.attach_evidence(conn, cid, "invoice", "ef" * 32, "clerk")
    with pytest.raises(EC.ReviewError, match="explain"):
        EC.review(conn, cid, "vera", "verified")
    EC.review(conn, cid, "vera", "verified", note="plant ran a double shift (production log attached)")
    assert EC.effectively_verified(conn, cid)


# ------------------------------------------------------------------------------------------------ API
def test_credits_api_end_to_end(app, db_path, make_user, login_as, conn, issuer, other):
    make_user("coissuer", role="company", est_id=issuer)
    make_user("coother", role="company", est_id=other)
    from app.auth import create_user
    c2 = connect(db_path)
    create_user(c2, "admin2", "password123", role="admin")
    c2.commit()
    c2.close()
    anon = app.test_client()
    assert anon.get("/api/v1/credits/balance").status_code == 401
    ci, co, a1, a2 = login_as("coissuer"), login_as("coother"), login_as("admin", "admin-pass-123"), login_as("admin2")
    el = ci.get("/api/v1/credits/eligibility?vintage=2026").get_json()
    assert el["eligible"] and el["est_id"] == issuer
    assert ci.get("/api/v1/credits/eligibility").status_code == 400 and ci.get("/api/v1/credits/eligibility?vintage=1").status_code == 400
    assert ci.get("/api/v1/credits/eligibility?vintage=2026&est_id=%d" % other).status_code == 403
    assert co.get("/api/v1/credits/eligibility?vintage=2026").get_json()["eligible"] is False
    r = ci.post("/api/v1/credits/requests", json={"vintage": 2026, "quantity": 40})
    assert r.status_code == 201
    rid = r.get_json()["request_id"]
    assert ci.post("/api/v1/credits/requests", json={"vintage": 2026, "quantity": 0}).status_code == 400
    assert ci.post("/api/v1/credits/requests", json={"vintage": "x", "quantity": 1}).status_code == 400
    assert ci.post("/api/v1/credits/requests", json={"vintage": 2026, "quantity": 1, "est_id": other}).status_code == 403
    assert co.post("/api/v1/credits/requests", json={"vintage": 2026, "quantity": 1}).status_code == 400            # not eligible
    assert len(ci.get("/api/v1/credits/requests").get_json()["requests"]) == 1 and co.get("/api/v1/credits/requests").get_json()["requests"] == []
    assert ci.post("/api/v1/credits/requests/%d/decision" % rid, json={"approve": True}).status_code == 403          # companies cannot decide
    me = [a for a in (a1, a2)]
    assert a1.post("/api/v1/credits/requests", json={"vintage": 2026, "quantity": 2, "est_id": issuer}).status_code == 201
    own = a1.get("/api/v1/credits/requests").get_json()["requests"]
    mine = [x for x in own if x["requested_by"] == "admin"][0]["request_id"]
    assert a1.post("/api/v1/credits/requests/%d/decision" % mine, json={"approve": True}).status_code == 400         # four eyes via the API too
    assert a1.post("/api/v1/credits/requests/%d/decision" % rid, json={"approve": "yes"}).status_code == 400
    ok = a1.post("/api/v1/credits/requests/%d/decision" % rid, json={"approve": True, "note": "ok"})
    assert ok.status_code == 200 and ok.get_json()["batch_id"]
    assert a1.post("/api/v1/credits/requests/%d/decision" % rid, json={"approve": True}).status_code == 400
    assert a2.post("/api/v1/credits/requests/%d/decision" % mine, json={"approve": False, "note": "no"}).get_json()["batch_id"] is None
    assert a1.post("/api/v1/credits/requests/9999/decision", json={"approve": True}).status_code == 404
    assert ci.get("/api/v1/credits/balance").get_json()["held"] == 40 and co.get("/api/v1/credits/balance").get_json()["held"] == 0
    assert ci.get("/api/v1/credits/balance?est_id=%d" % other).status_code == 403
    assert a1.get("/api/v1/credits/balance").status_code == 400 and a1.get("/api/v1/credits/balance?est_id=%d" % issuer).get_json()["held"] == 40
    assert ci.get("/api/v1/credits/holdings").get_json()["holdings"][0]["serial"].startswith("CX-2026-")
    ev = ci.get("/api/v1/credits/events").get_json()["events"]
    assert len(ev) == 1 and co.get("/api/v1/credits/events").get_json()["events"] == []
    assert ci.get("/api/v1/credits/events?limit=0").status_code == 400
    eid = ev[0]["event_id"]
    pr = ci.get("/api/v1/credits/proof?event_id=%d" % eid).get_json()
    assert CA.check_proof(pr["record"], pr["path"], pr["root"])
    assert co.get("/api/v1/credits/proof?event_id=%d" % eid).status_code == 404 and ci.get("/api/v1/credits/proof").status_code == 400
    for path in ("verify", "commitments", "checkpoints"):
        assert ci.get("/api/v1/credits/" + path).status_code == 403
    assert ci.post("/api/v1/credits/checkpoints").status_code == 403
    assert a1.get("/api/v1/credits/verify").get_json()["lifecycle"]["ok"] is True
    cp = a1.post("/api/v1/credits/checkpoints")
    assert cp.status_code == 201 and a1.post("/api/v1/credits/checkpoints").status_code == 200
    listed = a1.get("/api/v1/credits/checkpoints").get_json()
    assert len(listed["checkpoints"]) == 1 and listed["check"]["ok"]
    assert a1.get("/api/v1/credits/commitments").get_json()["combined"] == cp.get_json()["combined"]


# ------------------------------------------------------------------------------------------------ the wallet is a projection
def wal(conn, est):
    r = conn.execute("SELECT available_credit, reserved_credit, generated_credit FROM Credit_Wallet WHERE est_id = ?", (est,)).fetchone()
    return tuple(r)


def test_wallet_follows_every_lifecycle_write(conn, issuer, other):
    assert wal(conn, issuer) == (0, 0, 0)
    issue(conn, issuer, 100)
    assert wal(conn, issuer) == (100, 0, 100)
    C.transfer(conn, issuer, other, 30, "ops")
    assert wal(conn, issuer) == (70, 0, 100) and wal(conn, other) == (30, 0, 0)
    C.retire(conn, other, 10, "Acme", "offset FY26", "ops")
    assert wal(conn, other) == (20, 0, 0)
    assert C.verify(conn)["ok"]


def test_a_raw_wallet_edit_is_detected(conn, issuer):
    issue(conn, issuer, 100)
    conn.execute("UPDATE Credit_Wallet SET available_credit = available_credit + 5 WHERE est_id = ?", (issuer,))
    conn.commit()
    v = C.verify(conn)
    assert not v["ok"] and any("wallet shows" in p for p in v["problems"])
    C.sync_wallet(conn)
    conn.commit()
    assert C.verify(conn)["ok"]


def test_reserved_credits_cannot_be_retired_and_cannot_exceed_holdings(conn, issuer):
    issue(conn, issuer, 100)
    conn.execute("UPDATE Credit_Wallet SET reserved_credit = 80 WHERE est_id = ?", (issuer,))
    conn.commit()
    assert C.free_units(conn, issuer) == 20
    with pytest.raises(C.CreditError, match="insufficient"):
        C.retire(conn, issuer, 21, "Acme", "x", "ops")
    C.retire(conn, issuer, 20, "Acme", "x", "ops")
    conn.execute("UPDATE Credit_Wallet SET reserved_credit = 95 WHERE est_id = ?", (issuer,))
    conn.commit()
    assert any("reserved" in p for p in C.verify(conn)["problems"])


def test_a_trade_moves_serials_in_the_same_transaction(conn, issuer, other):
    from app.services import trading as T
    from app.services.integrity import check_invariants
    issue(conn, issuer, 50)
    lid = T.create_listing(conn, issuer, 20, 90.0)["id"]
    assert wal(conn, issuer) == (50, 20, 50)
    T.buy_from_listing(conn, lid, other, 8)
    assert wal(conn, issuer) == (42, 12, 50) and wal(conn, other) == (8, 0, 0)
    ev = conn.execute("SELECT event_type, quantity, ref, actor FROM Credit_Event WHERE event_type = 'transfer'").fetchall()
    tid = conn.execute("SELECT MAX(transaction_id) FROM Credit_Transaction").fetchone()[0]
    assert [(e["quantity"], e["ref"], e["actor"]) for e in ev] == [(8, "trade:%d" % tid, "market")]
    assert check_invariants(conn) == []
    T.cancel_listing(conn, lid, None, is_admin=True)
    assert wal(conn, issuer) == (42, 0, 50)
    assert C.verify(conn)["ok"]


def test_a_failed_settlement_leaves_serials_and_trade_untouched(conn, issuer, other):
    from app.services import trading as T
    issue(conn, issuer, 10)
    lid = T.create_listing(conn, issuer, 10, 90.0)["id"]
    before = (one(conn, "SELECT COUNT(*) FROM Credit_Event"), one(conn, "SELECT COUNT(*) FROM Credit_Transaction"))
    with pytest.raises(T.TradeError):
        T.buy_from_listing(conn, lid, 999999, 5)                       # unknown buyer
    assert (one(conn, "SELECT COUNT(*) FROM Credit_Event"), one(conn, "SELECT COUNT(*) FROM Credit_Transaction")) == before
    assert wal(conn, issuer) == (10, 10, 10) and C.verify(conn)["ok"]


def test_legacy_wallet_balances_are_adopted_once_and_labelled(tmp_path):
    path = str(tmp_path / "legacy.db")
    seed.build(path, demo=True, admin_user="admin", admin_password="admin-pass-123")
    c = connect(path)
    rows = c.execute("SELECT source, COUNT(*), SUM(quantity) FROM Credit_Batch GROUP BY source").fetchall()
    assert [r[0] for r in rows] == ["legacy_opening"] and rows[0][1] >= 5
    assert not c.execute("SELECT 1 FROM Credit_Batch WHERE source = 'verified'").fetchone()        # nothing pre-existing is passed off as verified
    assert C.verify(c)["ok"]
    c.execute("UPDATE Credit_Wallet SET available_credit = 12.7, reserved_credit = 0 WHERE est_id = (SELECT MAX(est_id) FROM Credit_Wallet)")
    c.commit()
    assert C.adopt_legacy(c) == []                                  # an establishment that already has holdings is never re-adopted
    c.close()


def test_adoption_floors_fractions_and_keeps_open_listings_covered(tmp_path):
    path = str(tmp_path / "frac.db")
    seed.build(path, demo=False, admin_user="admin", admin_password="admin-pass-123")
    c = connect(path)
    a = create_establishment(c, "Frac A", "Steel", "Udupi", 1000, 2022)
    b = create_establishment(c, "Frac B", "Steel", "Udupi", 1000, 2022)
    c.execute("UPDATE Credit_Wallet SET available_credit = 12.7 WHERE est_id = ?", (a,))
    c.execute("UPDATE Credit_Wallet SET available_credit = 5.2, reserved_credit = 4.6 WHERE est_id = ?", (b,))
    c.commit()
    c.begin_write("lifecycle")
    assert C.adopt_legacy(c) == [(a, 12), (b, 5)]
    c.commit()
    assert C.balance(c, a)["held"] == 12 and C.balance(c, b)["held_by_source"] == {"legacy_opening": 5}
    c.close()


def test_retire_api(app, db_path, make_user, login_as, conn, issuer, other):
    issue(conn, issuer, 10)
    make_user("coissuer", role="company", est_id=issuer)
    make_user("coother", role="company", est_id=other)
    ci, co = login_as("coissuer"), login_as("coother")
    assert app.test_client().post("/api/v1/credits/retire", json={}).status_code == 401
    ok = ci.post("/api/v1/credits/retire", json={"quantity": 4, "beneficiary": "Acme Ltd", "reason": "FY26 offset"})
    assert ok.status_code == 201 and ci.get("/api/v1/credits/balance").get_json()["held"] == 6 and ci.get("/api/v1/credits/balance").get_json()["retired"] == 4
    for body in ({"quantity": 0, "beneficiary": "a", "reason": "b"}, {"quantity": 1.5, "beneficiary": "a", "reason": "b"}, {"quantity": 1, "beneficiary": "", "reason": "b"},
                 {"quantity": 7, "beneficiary": "a", "reason": "b"}, {"quantity": "x", "beneficiary": "a", "reason": "b"}):
        assert ci.post("/api/v1/credits/retire", json=body).status_code == 400, body
    assert co.post("/api/v1/credits/retire", json={"quantity": 1, "beneficiary": "a", "reason": "b"}).status_code == 400   # holds nothing
    assert ci.post("/api/v1/credits/retire", json={"quantity": 1, "beneficiary": "a", "reason": "b", "est_id": other}).status_code == 403
    assert C.verify(conn)["ok"]


def test_pre_lifecycle_fractional_orders_are_cancelled_and_their_reservations_released(tmp_path):
    path = str(tmp_path / "orders.db")
    seed.build(path, demo=False, admin_user="admin", admin_password="admin-pass-123")
    c = connect(path)
    a = create_establishment(c, "Order A", "Steel", "Udupi", 1000, 2022)
    c.execute("UPDATE Credit_Wallet SET available_credit = 10, reserved_credit = 2.5 WHERE est_id = ?", (a,))
    c.execute("INSERT INTO Credit_Listing (seller_est_id, credit_amount, remaining_credit, price_per_credit) VALUES (?, 1.5, 1.5, 10)", (a,))
    c.execute("INSERT INTO Credit_Listing (seller_est_id, credit_amount, remaining_credit, price_per_credit) VALUES (?, 1, 1, 10)", (a,))
    c.execute("INSERT INTO Credit_Bid (buyer_est_id, credit_amount, remaining_credit, max_price) VALUES (?, 0.4, 0.4, 5)", (a,))
    c.commit()
    c.begin_write("lifecycle")
    assert C.cancel_fractional_orders(c) == 2
    C.adopt_legacy(c)
    c.commit()
    assert [r[0] for r in c.execute("SELECT status FROM Credit_Listing ORDER BY listing_id")] == ["Cancelled", "Active"]
    assert c.execute("SELECT status FROM Credit_Bid").fetchone()[0] == "Cancelled"
    assert tuple(c.execute("SELECT available_credit, reserved_credit FROM Credit_Wallet WHERE est_id = ?", (a,)).fetchone()) == (10, 1)
    from app.services.integrity import check_invariants
    assert check_invariants(c) == []
    assert C.cancel_fractional_orders(c) == 0
    c.close()


def test_verify_checks_the_generated_column_too(conn, issuer):
    issue(conn, issuer, 10)
    conn.execute("UPDATE Credit_Wallet SET generated_credit = 99 WHERE est_id = ?", (issuer,))
    conn.commit()
    assert any("generated" in p for p in C.verify(conn)["problems"])


def test_adoption_rounds_up_to_keep_a_listing_backed(tmp_path):
    path = str(tmp_path / "cover.db")
    seed.build(path, demo=False, admin_user="admin", admin_password="admin-pass-123")
    c = connect(path)
    a = create_establishment(c, "Cover A", "Steel", "Udupi", 1000, 2022)
    c.execute("UPDATE Credit_Wallet SET available_credit = 5.2, reserved_credit = 5.1 WHERE est_id = ?", (a,))
    c.commit()
    c.begin_write("lifecycle")
    assert C.adopt_legacy(c) == [(a, 6)]                # floor(5.2) = 5 would leave 5.1 reserved against 5 held
    c.commit()
    assert C.verify(c)["ok"]
    c.close()


def test_integrity_flags_a_trade_whose_serials_do_not_match_its_quantity(conn, issuer, other):
    from app.services import trading as T
    from app.services.integrity import check_invariants
    issue(conn, issuer, 10)
    lid = T.create_listing(conn, issuer, 5, 90.0)["id"]
    T.buy_from_listing(conn, lid, other, 3)
    assert check_invariants(conn) == []
    bypass(conn, "Credit_Event")                         # someone with raw access re-points the transfer at a trade that never happened
    conn.execute("UPDATE Credit_Event SET ref = 'trade:999999' WHERE event_type = 'transfer'")
    conn.commit()
    assert any("serials moved" in p for p in check_invariants(conn))


def test_nested_operations_take_the_lifecycle_lock_second_and_never_commit():
    calls = []

    class Fake:
        in_transaction = True
        def also_lock(self, name): calls.append(name)
        def commit(self): calls.append("COMMIT")
        def rollback(self): calls.append("ROLLBACK")

    with C._Tx(Fake(), nested=True):
        pass
    assert calls == ["lifecycle"]                       # joined the caller's transaction; the caller decides commit or rollback
    Fake.in_transaction = False
    with pytest.raises(C.CreditError):
        with C._Tx(Fake(), nested=True):
            pass
