"""The anchoring state machine, on the simulated chain (so reorgs, dropped transactions and outages can be provoked)."""
import pytest
from app import dialect
from tests.chain_helpers import drop_locks, grow, open_db, rewrite_history, tamper

from app.chain import anchoring as AN
from app.chain import cycle as CY
from app.chain import ledgertree as LT
from app.chain.backend import SimBackend
from app.services import ledger

CFG = AN.settings({"ANCHOR_CONFIRMATIONS": 1, "ANCHOR_MIN_BLOCKS": 5})
T0 = 1_000_000.0


@pytest.fixture
def conn(db_path):
    c = open_db(db_path)
    grow(c, 14)                                         # 10 demo blocks + 14 = 24
    yield c
    c.close()


@pytest.fixture
def chain():
    return SimBackend()


def rows(conn):
    return [dict(r) for r in conn.execute("SELECT * FROM Chain_Anchor ORDER BY head_block")]


# ------------------------------------------------------------------------------------------------ settings and gating
def test_settings_defaults_overrides_and_validation():
    d = AN.settings()
    assert (d["min_blocks"], d["min_interval"], d["confirmations"], d["submit_timeout"], d["reorg_window"]) == (25, 3600.0, 2, 1800.0, 64)
    s = AN.settings({"ANCHOR_MIN_BLOCKS": "7", "ANCHOR_MIN_INTERVAL": "30", "ANCHOR_CONFIRMATIONS": 3, "ANCHOR_SUBMIT_TIMEOUT": 10, "ANCHOR_REORG_WINDOW": 5})
    assert (s["min_blocks"], s["min_interval"], s["confirmations"], s["submit_timeout"], s["reorg_window"]) == (7, 30.0, 3, 10.0, 5)
    for bad in ({"ANCHOR_CONFIRMATIONS": 0}, {"ANCHOR_MIN_BLOCKS": 0}, {"ANCHOR_MIN_INTERVAL": -1}):
        with pytest.raises(ValueError):
            AN.settings(bad)
    assert AN.settings({"ANCHOR_MIN_BLOCKS": None})["min_blocks"] == 25


def test_backend_from_config(monkeypatch):
    sim = SimBackend()
    assert AN.backend_from_config({"CHAIN_BACKEND": sim}) is sim
    assert AN.backend_from_config({}, environ={}) is None
    assert AN.backend_from_config({"CHAIN_RPC_URL": "http://x"}, environ={}) is None             # both URL and contract are needed
    assert AN.backend_from_config({"CHAIN_CONTRACT": "0x" + "1" * 40}, environ={}) is None


def test_empty_ledger_is_skipped(tmp_path):
    import seed
    p = str(tmp_path / "e.db")
    seed.build(p, demo=False, admin_user="admin", admin_password="admin-pass-123")
    c = open_db(p)
    assert AN.anchor_now(c, SimBackend(), T0, CFG) == {"action": "skip", "reason": "the ledger is empty"}


def test_first_anchor_needs_min_blocks_unless_forced(conn, chain):
    cfg = AN.settings({"ANCHOR_CONFIRMATIONS": 1, "ANCHOR_MIN_BLOCKS": 50})
    r = AN.anchor_now(conn, chain, T0, cfg)
    assert r["action"] == "skip" and "24 new blocks" in r["reason"] and rows(conn) == []
    r = AN.anchor_now(conn, chain, T0, cfg, force=True)
    assert r["action"] == "anchored" and r["status"] == "confirmed" and r["head_block"] == 24 and r["record_count"] == 24


def test_anchor_row_and_chain_agree_with_the_ledger(conn, chain):
    r = AN.anchor_now(conn, chain, T0, CFG)
    snap = LT.snapshot(conn)
    row = rows(conn)[0]
    assert r["action"] == "anchored" and r["root"] == snap["root"] and r["tx_hash"] == row["tx_hash"]
    assert (row["status"], row["head_block"], row["record_count"], row["root"], row["head_hash"]) == ("confirmed", 24, 24, snap["root"], snap["head_hash"])
    assert (row["chain_id"], row["contract"], row["chain_index"], row["chain_block"], row["confirmed_at"], row["error"]) == (31337, "0xsimulatedcontract", 0, 1, T0, None)
    on = chain.get(0)
    assert (on.root, on.head_hash, on.head_block, on.record_count, on.chain_hash) == (snap["root"], snap["head_hash"], 24, 24, row["chain_hash"])
    assert AN.anchor_now(conn, chain, T0 + 1, CFG)["action"] == "skip"                          # nothing new


def test_throttle_by_blocks_and_by_time(conn, chain):
    AN.anchor_now(conn, chain, T0, CFG)
    grow(conn, 2)
    r = AN.anchor_now(conn, chain, T0 + 10, CFG)
    assert r["action"] == "skip" and "only 2 new blocks" in r["reason"] and len(rows(conn)) == 1
    assert AN.anchor_now(conn, chain, T0 + 3599, CFG)["action"] == "skip"
    r = AN.anchor_now(conn, chain, T0 + 3600, CFG)                                               # one new block is enough once an hour has passed
    assert r["action"] == "anchored" and r["head_block"] == 26 and r["record_count"] == 26
    grow(conn, 5)
    assert AN.anchor_now(conn, chain, T0 + 3601, CFG)["action"] == "anchored"                    # five new blocks are enough at any time
    assert [x["head_block"] for x in rows(conn)] == [24, 26, 31] and chain.count() == 3


def test_block_threshold_boundary(conn, chain):
    AN.anchor_now(conn, chain, T0, CFG)
    grow(conn, 4)
    assert AN.anchor_now(conn, chain, T0 + 1, CFG)["action"] == "skip"
    grow(conn, 1)
    assert AN.anchor_now(conn, chain, T0 + 2, CFG)["action"] == "anchored"


def test_someone_elses_newer_anchor_on_a_shared_contract_is_respected(conn, chain):
    chain.submit("11" * 32, 40, "22" * 32, 40)                                                   # another publisher is ahead of this ledger
    r = AN.anchor_now(conn, chain, T0, CFG, force=True)
    assert r == {"action": "skip", "reason": "nothing new since the last anchor", "head_block": 40} and rows(conn) == []


# ------------------------------------------------------------------------------------------------ in flight and confirmations
def test_waits_for_confirmations_then_confirms(conn, chain):
    cfg = AN.settings({"ANCHOR_CONFIRMATIONS": 3, "ANCHOR_MIN_BLOCKS": 5})
    r = AN.anchor_now(conn, chain, T0, cfg)
    assert r["action"] == "anchored" and r["status"] == "submitted" and rows(conn)[0]["chain_block"] == 1
    chain.mine()
    assert AN.reconcile(conn, chain, T0 + 1, cfg) == {"confirmed": 0, "orphaned": 0, "failed": 0, "waiting": 1}
    chain.mine()                                                                                  # now 3 blocks deep (blocks 1, 2, 3)
    assert AN.reconcile(conn, chain, T0 + 2, cfg) == {"confirmed": 1, "orphaned": 0, "failed": 0, "waiting": 0}
    row = rows(conn)[0]
    assert row["status"] == "confirmed" and row["confirmed_at"] == T0 + 2


def test_only_one_anchor_in_flight(conn, chain):
    cfg = AN.settings({"ANCHOR_CONFIRMATIONS": 5, "ANCHOR_MIN_BLOCKS": 5})
    AN.anchor_now(conn, chain, T0, cfg)
    grow(conn, 6)
    r = AN.anchor_now(conn, chain, T0 + 1, cfg)
    assert r["action"] == "wait" and r["reason"] == "an anchor is already in flight" and len(rows(conn)) == 1 and chain.count() == 1


def test_dropped_transaction_is_orphaned_after_the_timeout_and_then_resubmitted(conn):
    chain = SimBackend(automine=False)
    r = AN.anchor_now(conn, chain, T0, CFG)
    assert r["status"] == "submitted" and chain.count() == 0
    chain.drop_pending()                                                                          # the node forgot it
    assert AN.reconcile(conn, chain, T0 + 1799, CFG)["waiting"] == 1                              # not yet: it might still be mined
    assert AN.reconcile(conn, chain, T0 + 1801, CFG)["orphaned"] == 1
    assert rows(conn)[0]["status"] == "orphaned" and "dropped" in rows(conn)[0]["error"]
    chain.automine = True
    r = AN.anchor_now(conn, chain, T0 + 1802, CFG)
    assert r["action"] == "anchored" and r["status"] == "confirmed" and len(rows(conn)) == 1       # the same row is reused (one row per head)
    assert rows(conn)[0]["error"] is None and chain.count() == 1


def test_slow_mining_is_not_mistaken_for_a_drop(conn):
    chain = SimBackend(automine=False)
    AN.anchor_now(conn, chain, T0, CFG)
    assert AN.reconcile(conn, chain, T0 + 600, CFG)["waiting"] == 1
    chain.mine()
    assert AN.reconcile(conn, chain, T0 + 601, CFG)["confirmed"] == 1


# ------------------------------------------------------------------------------------------------ chain trouble
def test_contract_refusal_is_recorded_and_retried_later(conn, chain):
    chain.pause()
    r = AN.anchor_now(conn, chain, T0, CFG)
    assert r["action"] == "failed" and "IsPaused" in r["reason"]
    assert rows(conn)[0]["status"] == "failed" and "IsPaused" in rows(conn)[0]["error"] and chain.count() == 0
    chain.unpause()
    r = AN.anchor_now(conn, chain, T0 + 60, CFG)
    assert r["action"] == "anchored" and rows(conn)[0]["status"] == "confirmed" and rows(conn)[0]["error"] is None


def test_unreachable_node_never_raises_and_is_retried(conn, chain):
    chain.unreachable = True
    assert AN.anchor_now(conn, chain, T0, CFG)["action"] == "unreachable" and rows(conn) == []
    st = AN.status(conn, chain)
    assert st["reachable"] is False and st["ledger_head"] == 24 and "unreachable" in st["error"]
    chain.unreachable = False
    assert AN.anchor_now(conn, chain, T0 + 1, CFG)["action"] == "anchored"


def test_node_dies_between_the_row_and_the_send(conn, chain):
    real_submit = chain.submit

    def flaky(*a, **k):
        chain.unreachable = True
        return real_submit(*a, **k)
    chain.submit = flaky
    r = AN.anchor_now(conn, chain, T0, CFG)
    assert r["action"] == "unreachable" and rows(conn)[0]["status"] == "orphaned" and "not sent" in rows(conn)[0]["error"]
    chain.submit, chain.unreachable = real_submit, False
    assert AN.anchor_now(conn, chain, T0 + 1, CFG)["action"] == "anchored" and chain.count() == 1


def test_crash_after_the_transaction_but_before_the_database_update_is_adopted(conn, chain):
    snap = LT.snapshot(conn)
    conn.execute("INSERT INTO Chain_Anchor (chain_id, contract, head_block, record_count, root, head_hash, status, created_at) VALUES (31337, '0xsimulatedcontract', 24, 24, ?, ?, 'preparing', ?)",
                 (snap["root"], snap["head_hash"], T0))
    conn.commit()
    chain.submit(snap["root"], 24, snap["head_hash"], 24)                                         # it did reach the chain, we just never heard back
    out = AN.reconcile(conn, chain, T0 + 5, CFG)
    row = rows(conn)[0]
    assert out["confirmed"] == 1 and row["status"] == "confirmed" and row["tx_hash"] is None and row["chain_index"] == 0 and chain.count() == 1


def test_crash_before_the_transaction_is_cleaned_up_after_the_prepare_timeout(conn, chain):
    snap = LT.snapshot(conn)
    conn.execute("INSERT INTO Chain_Anchor (chain_id, contract, head_block, record_count, root, head_hash, status, created_at) VALUES (31337, '0xsimulatedcontract', 24, 24, ?, ?, 'preparing', ?)",
                 (snap["root"], snap["head_hash"], T0))
    conn.commit()
    assert AN.reconcile(conn, chain, T0 + 119, CFG)["waiting"] == 1
    assert AN.reconcile(conn, chain, T0 + 121, CFG)["orphaned"] == 1
    r = AN.anchor_now(conn, chain, T0 + 122, CFG)
    assert r["action"] == "anchored" and len(rows(conn)) == 1 and chain.count() == 1


def test_reorg_of_a_confirmed_anchor_is_detected_and_repaired(conn, chain):
    AN.anchor_now(conn, chain, T0, CFG)
    assert chain.count() == 1
    chain.reorg(1)                                                                                # the block holding it vanishes
    out = AN.reconcile(conn, chain, T0 + 10, CFG)
    row = rows(conn)[0]
    assert out["orphaned"] == 1 and row["status"] == "orphaned" and "reorganisation" in row["error"] and row["confirmed_at"] is None
    assert AN.verify(conn, chain)["verdict"] == "no_anchors"                                       # an orphaned anchor proves nothing
    r = AN.anchor_now(conn, chain, T0 + 11, CFG)
    assert r["action"] == "anchored" and rows(conn)[0]["status"] == "confirmed" and chain.count() == 1


def test_reorg_that_re_mines_the_transaction_in_another_block_updates_the_row(conn, chain):
    AN.anchor_now(conn, chain, T0, CFG)
    chain.reorg(1, keep_txs=True)
    chain.mine(2)                                                                                 # the transaction lands again, two blocks later
    AN.reconcile(conn, chain, T0 + 10, CFG)
    row = rows(conn)[0]
    assert row["status"] == "confirmed" and row["chain_block"] == chain.find_head(24).block_number == 1


def test_reorg_outside_the_window_is_not_rechecked(conn, chain):
    cfg = AN.settings({"ANCHOR_CONFIRMATIONS": 1, "ANCHOR_MIN_BLOCKS": 5, "ANCHOR_REORG_WINDOW": 3})
    AN.anchor_now(conn, chain, T0, cfg)
    chain.reorg(1)
    chain.mine(12)                                                                                # a reorg far deeper than any real one; the chain is long again
    assert AN.reconcile(conn, chain, T0 + 1, cfg)["orphaned"] == 0 and rows(conn)[0]["status"] == "confirmed"     # outside the window: no longer rechecked
    assert AN.verify(conn, chain)["verdict"] == "tampered"                                          # ...but verify() always asks the chain, so it still notices


def test_conflicting_anchor_on_chain_is_flagged_not_adopted(conn, chain):
    snap = LT.snapshot(conn)
    conn.execute("INSERT INTO Chain_Anchor (chain_id, contract, head_block, record_count, root, head_hash, status, tx_hash, created_at, submitted_at) "
                 "VALUES (31337, '0xsimulatedcontract', 24, 24, ?, ?, 'submitted', '0xabc', ?, ?)", (snap["root"], snap["head_hash"], T0, T0))
    conn.commit()
    chain.submit("99" * 32, 24, "88" * 32, 24)                                                     # somebody anchored a DIFFERENT story for head 24
    assert AN.reconcile(conn, chain, T0 + 1, CFG)["failed"] == 1
    assert "different anchor for head 24" in rows(conn)[0]["error"]


def test_a_reverted_transaction_is_marked_failed(conn):
    chain = SimBackend(automine=False)
    AN.anchor_now(conn, chain, T0, CFG)
    chain.pause()                                                                                 # owner pauses while our transaction waits in the mempool
    chain._mempool.reverse()                                                                      # ...and the pause is mined first, so ours reverts on chain
    chain.mine()
    assert chain.count() == 0
    out = AN.reconcile(conn, chain, T0 + 5, CFG)
    assert out["failed"] == 1 and "reverted" in rows(conn)[0]["error"] and "IsPaused" in rows(conn)[0]["error"]


# ------------------------------------------------------------------------------------------------ refusing to anchor bad ledgers
def test_refuses_to_anchor_a_ledger_that_does_not_verify(conn, chain):
    tamper(conn, 9)
    assert ledger.verify_chain(conn)["ok"] is False
    r = AN.anchor_now(conn, chain, T0, CFG)
    assert r["action"] == "refused" and "does not verify" in r["reason"] and r["problems"] and rows(conn) == [] and chain.count() == 0


def test_refuses_to_anchor_over_a_rewritten_history(conn, chain):
    AN.anchor_now(conn, chain, T0, CFG)
    grow(conn, 6)
    rewrite_history(conn, 10)                                                                      # self-consistent rewrite: the chain check passes
    assert ledger.verify_chain(conn)["ok"] is True
    r = AN.anchor_now(conn, chain, T0 + 1, CFG)
    assert r["action"] == "refused" and "no longer matches the latest anchor" in r["reason"] and r["tamper_window"] == [0, 24]
    assert chain.count() == 1


# ------------------------------------------------------------------------------------------------ verification and forensics
def test_verify_without_anchors_and_with_a_good_one(conn, chain):
    assert AN.verify(conn, chain) == {"verdict": "no_anchors", "anchors": [], "tamper_window": None}
    AN.anchor_now(conn, chain, T0, CFG)
    v = AN.verify(conn, chain)
    assert v["verdict"] == "ok" and v["tamper_window"] is None and v["anchors"][0]["ok"] and v["anchors"][0]["head_block"] == 24 and v["anchors"][0]["problems"] == []
    grow(conn, 7)                                                                                   # growth after the anchor is not tampering
    assert AN.verify(conn, chain)["verdict"] == "ok"


def anchors_at(conn, chain, heads):
    """Anchor the ledger as it was at each head, growing it in between."""
    out = []
    for h in heads:
        have = conn.execute("SELECT COALESCE(MAX(block_id),0) FROM Trade_Block").fetchone()[0]
        if h > have:
            grow(conn, h - have)
        snap = LT.snapshot(conn, upto=h)
        conn.execute("INSERT INTO Chain_Anchor (chain_id, contract, head_block, record_count, root, head_hash, status, created_at, tx_hash) VALUES (31337, '0xsimulatedcontract', ?, ?, ?, ?, 'submitted', ?, ?)",
                     (h, snap["record_count"], snap["root"], snap["head_hash"], T0 + h, f"0x{h}"))
        conn.commit()
        chain.submit(snap["root"], h, snap["head_hash"], snap["record_count"])
        out.append(snap)
    AN.reconcile(conn, chain, T0 + 1000, CFG)
    return out


def test_tamper_window_is_bracketed_by_the_last_good_and_first_bad_anchor(conn, chain):
    anchors_at(conn, chain, [12, 24, 36])
    assert AN.verify(conn, chain)["verdict"] == "ok"
    rewrite_history(conn, 30)                                                                       # between anchors 24 and 36
    v = AN.verify(conn, chain)
    assert v["verdict"] == "tampered" and v["tamper_window"] == [24, 36]
    assert [a["ok"] for a in v["anchors"]] == [True, True, False]
    assert "no longer hashes to the anchored root" in v["anchors"][2]["problems"][0]


@pytest.mark.parametrize("block,window", [(3, [0, 12]), (12, [0, 12]), (13, [12, 24]), (24, [12, 24]), (25, [24, 36]), (36, [24, 36])])
def test_tamper_window_for_every_boundary(conn, chain, block, window):
    anchors_at(conn, chain, [12, 24, 36])
    rewrite_history(conn, block)
    v = AN.verify(conn, chain)
    assert v["tamper_window"] == window
    assert [a["ok"] for a in v["anchors"]] == [h <= window[0] for h in (12, 24, 36)]
    firstbad = next(a["head_block"] for a in v["anchors"] if not a["ok"])
    assert firstbad == window[1] and all(not a["ok"] for a in v["anchors"] if a["head_block"] >= window[1])


def test_tampering_after_the_last_anchor_is_not_yet_provable_but_is_caught_by_the_chain_check(conn, chain):
    anchors_at(conn, chain, [12, 24])
    grow(conn, 3)
    tamper(conn, 26)
    assert AN.verify(conn, chain)["verdict"] == "ok"                                                # honest limit: nothing pinned covers block 26 yet
    assert ledger.verify_chain(conn)["ok"] is False


def test_truncated_ledger_is_detected(conn, chain):
    anchors_at(conn, chain, [12, 24])
    drop_locks(conn)
    conn.execute("DELETE FROM Trade_Block WHERE block_id > 20")
    conn.commit()
    v = AN.verify(conn, chain)
    assert v["verdict"] == "tampered" and v["tamper_window"] == [12, 24]
    probs = " | ".join(v["anchors"][1]["problems"])
    assert "head block is missing" in probs and "database has 20 blocks" in probs


def test_verify_detects_an_anchor_that_vanished_from_the_chain(conn, chain):
    anchors_at(conn, chain, [12, 24])
    chain.reorg(1)
    # (the bookkeeping row still says confirmed: a verification that trusted it would report ok)
    v = AN.verify(conn, chain)
    assert v["verdict"] == "tampered" and "no anchor for this head any more" in v["anchors"][-1]["problems"][0]


def test_verify_latest_only(conn, chain):
    anchors_at(conn, chain, [12, 24])
    rewrite_history(conn, 5)
    assert len(AN.verify(conn, chain, latest_only=True)["anchors"]) == 1
    assert AN.verify(conn, chain, latest_only=True)["tamper_window"] == [0, 24]                     # without the earlier anchor the window is wider


def test_bookkeeping_rows_cannot_be_used_to_hide_a_change(conn, chain):
    anchors_at(conn, chain, [24])
    rewrite_history(conn, 10)
    new = LT.snapshot(conn)
    conn.execute("UPDATE Chain_Anchor SET root = ?, head_hash = ? WHERE head_block = 24", (new["root"], new["head_hash"]))        # attacker edits the local row
    conn.commit()
    v = AN.verify(conn, chain)
    assert v["verdict"] == "tampered" and "the chain disagrees with the bookkeeping row" in v["anchors"][0]["problems"]


# ------------------------------------------------------------------------------------------------ proofs
def test_proof_needs_a_confirmed_covering_anchor(conn, chain):
    assert AN.proof_for(conn, chain, 5) is None
    anchors_at(conn, chain, [12])
    assert AN.proof_for(conn, chain, 13) is None and AN.proof_for(conn, chain, 5) is not None


def test_proof_uses_the_earliest_anchor_that_covers_the_block(conn, chain):
    anchors_at(conn, chain, [12, 24])
    assert AN.proof_for(conn, chain, 12)["anchor"]["head_block"] == 12
    p = AN.proof_for(conn, chain, 13)
    assert p["anchor"]["head_block"] == 24 and p["valid"] is True and p["tree_size"] == 24
    assert p["anchor"]["chain_index"] == 1 and p["anchor"]["contract"] == "0xsimulatedcontract" and p["anchor"]["chain_id"] == 31337


def test_proof_check_against_the_chain(conn, chain):
    anchors_at(conn, chain, [24])
    p = AN.proof_for(conn, chain, 7)
    assert AN.check_proof_on_chain(chain, p) is True
    bad = dict(p, record=p["record"].replace("|", "#", 1))
    assert AN.check_proof_on_chain(chain, bad) is False
    assert AN.check_proof_on_chain(chain, dict(p, head_hash="aa" * 32)) is False                    # not what the chain holds for that head
    assert AN.check_proof_on_chain(chain, dict(p, head_block=23)) is False
    assert AN.check_proof_on_chain(chain, {"record": p["record"]}) is False and AN.check_proof_on_chain(chain, None) is False


def test_proof_after_tampering_is_marked_invalid(conn, chain):
    anchors_at(conn, chain, [24])
    rewrite_history(conn, 7)
    assert AN.proof_for(conn, chain, 7)["valid"] is False


# ------------------------------------------------------------------------------------------------ status, listing, isolation
def test_status_and_listing(conn, chain):
    st = AN.status(conn, chain)
    assert st["reachable"] and (st["anchors"], st["confirmed"], st["in_flight"], st["last_anchored_block"], st["unanchored_blocks"], st["ledger_head"]) == (0, 0, 0, 0, 24, 24)
    AN.anchor_now(conn, chain, T0, CFG)
    grow(conn, 3)
    st = AN.status(conn, chain)
    assert (st["anchors"], st["confirmed"], st["last_anchored_block"], st["unanchored_blocks"], st["on_chain_count"], st["kind"], st["problems"]) == (1, 1, 24, 3, 1, "sim", 0)
    assert st["on_chain_hash"] == chain.chain_hash() != "0" * 64
    lst = AN.list_anchors(conn, chain)
    assert len(lst) == 1 and lst[0]["head_block"] == 24 and AN.list_anchors(conn, chain, limit=0) == lst[:1]


def test_two_contracts_keep_separate_books(conn):
    a, b = SimBackend(contract="0xAAA"), SimBackend(contract="0xBBB")
    AN.anchor_now(conn, a, T0, CFG)
    assert rows(conn)[0]["contract"] == "0xaaa" and AN.status(conn, b)["anchors"] == 0 and AN.list_anchors(conn, b) == []
    AN.anchor_now(conn, b, T0, CFG)
    assert len(rows(conn)) == 2 and a.count() == 1 and b.count() == 1
    assert AN.verify(conn, a)["verdict"] == AN.verify(conn, b)["verdict"] == "ok"


# ------------------------------------------------------------------------------------------------ the chain is the source of truth
def test_sync_restores_rows_lost_with_the_database(conn, chain):
    anchors_at(conn, chain, [12, 24])
    conn.execute("DELETE FROM Chain_Anchor")                                                        # a restored backup that predates the anchors
    conn.commit()
    assert AN.verify(conn, chain)["verdict"] == "no_anchors"
    assert AN.sync(conn, chain, T0 + 5) == 2
    got = rows(conn)
    assert [(r["head_block"], r["status"], r["chain_index"], r["tx_hash"], r["error"]) for r in got] == [(12, "confirmed", 0, None, "adopted from the chain"), (24, "confirmed", 1, None, "adopted from the chain")]
    assert AN.verify(conn, chain)["verdict"] == "ok" and AN.sync(conn, chain, T0 + 6) == 0          # idempotent
    rewrite_history(conn, 20)
    assert AN.verify(conn, chain)["tamper_window"] == [12, 24]                                      # adopted anchors catch tampering too


def test_sync_adopts_an_anchor_for_a_row_that_was_marked_failed(conn, chain):
    anchors_at(conn, chain, [24])
    conn.execute("UPDATE Chain_Anchor SET status='failed', error='x', chain_index=NULL, chain_block=NULL")
    conn.commit()
    assert AN.sync(conn, chain, T0 + 5) == 1 and rows(conn)[0]["status"] == "confirmed" and len(rows(conn)) == 1


def test_sync_leaves_in_flight_rows_to_reconcile(conn):
    chain = SimBackend(automine=False)
    AN.anchor_now(conn, chain, T0, CFG)
    chain.mine()
    assert AN.sync(conn, chain, T0 + 1) == 0 and rows(conn)[0]["status"] == "submitted"
    assert AN.reconcile(conn, chain, T0 + 2, CFG)["confirmed"] == 1


def test_a_restored_database_does_not_re_anchor_or_lose_its_history(conn, chain):
    anchors_at(conn, chain, [24])
    conn.execute("DELETE FROM Chain_Anchor")
    conn.commit()
    r = CY.run(conn, chain, T0 + 10, CFG, force=True)
    assert r["adopted"] == 1 and r["anchor"]["action"] == "skip" and chain.count() == 1 and r["verdict"] == "ok"


# ------------------------------------------------------------------------------------------------ two processes
def test_a_racing_process_does_not_clobber_a_row_another_one_just_claimed(conn, chain, monkeypatch):
    snap = LT.snapshot(conn)
    conn.execute("INSERT INTO Chain_Anchor (chain_id, contract, head_block, record_count, root, head_hash, status, tx_hash, created_at, submitted_at) VALUES (31337, '0xsimulatedcontract', 24, 24, ?, ?, 'submitted', '0xfirst', ?, ?)",
                 (snap["root"], snap["head_hash"], T0, T0))
    conn.commit()
    real = AN._rows
    calls = {"n": 0}

    def blind_once(c, chain_id, contract, where="", args=()):             # the second process looked a moment too early and saw no row in flight
        calls["n"] += 1
        return [] if "IN ('preparing','submitted')" in where and calls["n"] <= 2 else real(c, chain_id, contract, where, args)
    monkeypatch.setattr(AN, "_rows", blind_once)
    r = AN.anchor_now(conn, chain, T0 + 1, CFG, force=True)
    assert r == {"action": "wait", "reason": "another process is anchoring this head"}
    assert rows(conn)[0]["tx_hash"] == "0xfirst" and chain.count() == 0


def test_a_locked_database_means_wait_not_crash(db_path, chain):
    import sqlite3
    c1 = open_db(db_path)
    grow(c1, 14)
    other = dialect.connect(db_path, timeout=0.2)
    other.begin_write("anchor")                                             # somebody else is writing
    try:
        r = AN.anchor_now(c1, chain, T0, CFG)
    finally:
        other.rollback()
        other.close()
    assert r["action"] == "wait" and "database busy" in r["reason"]


# ------------------------------------------------------------------------------------------------ added after mutation testing
def test_settings_boundaries():
    assert AN.settings({"ANCHOR_MIN_INTERVAL": 0})["min_interval"] == 0.0
    assert AN.settings({"ANCHOR_CONFIRMATIONS": 1, "ANCHOR_MIN_BLOCKS": 1})["confirmations"] == 1
    assert AN.settings({}, environ={"CARBONX_ANCHOR_MIN_BLOCKS": "9", "CARBONX_ANCHOR_CONFIRMATIONS": ""})["min_blocks"] == 9      # the environment is read, an empty value is ignored
    assert AN.settings({"ANCHOR_MIN_BLOCKS": 3}, environ={"CARBONX_ANCHOR_MIN_BLOCKS": "9"})["min_blocks"] == 3                   # explicit config wins over the environment
    assert AN.settings({}, environ={})["confirmations"] == 2


def test_backend_from_config_reads_the_environment_and_signing_settings():
    pytest.importorskip("web3")
    addr = "0x" + "1" * 40
    pk = "0x4f3edf983ac636a65a842ce7c78d9aa706d3b113bce9c46f30d7d21715b23b1d"
    b = AN.backend_from_config({}, environ={"CARBONX_CHAIN_RPC": "http://127.0.0.1:9", "CARBONX_CHAIN_CONTRACT": addr, "CARBONX_CHAIN_PRIVATE_KEY": pk})
    assert b.kind == "web3" and b.contract.lower() == addr and b.sender == "0x90F8bf6A479f320ead074411a4B0e7944Ea8c9C1" and b._pk == pk
    b = AN.backend_from_config({}, environ={"CARBONX_CHAIN_RPC": "http://127.0.0.1:9", "CARBONX_CHAIN_CONTRACT": addr, "CARBONX_CHAIN_SENDER": "0x" + "2" * 40})
    assert b.sender.lower() == "0x" + "2" * 40 and b._pk is None
    b = AN.backend_from_config({"CHAIN_RPC_URL": "http://127.0.0.1:9", "CHAIN_CONTRACT": addr}, environ={"CARBONX_CHAIN_RPC": "http://other", "CARBONX_CHAIN_CONTRACT": "0x" + "3" * 40})
    assert b.contract.lower() == addr                                                                  # config beats environment
    assert AN.backend_from_config({"CHAIN_RPC_URL": "", "CHAIN_CONTRACT": addr}, environ={}) is None
    assert AN.backend_from_config({"CHAIN_RPC_URL": "http://x", "CHAIN_CONTRACT": ""}, environ={}) is None
    b = AN.backend_from_config({}, environ={"CARBONX_CHAIN_RPC": "http://127.0.0.1:9", "CARBONX_CHAIN_CONTRACT": addr, "CARBONX_CHAIN_PRIVATE_KEY": "", "CARBONX_CHAIN_SENDER": ""})
    assert b.sender is None and b._pk is None                                                          # empty strings mean "not set"


def test_timeouts_are_exclusive_at_the_limit(conn):
    chain = SimBackend(automine=False)
    AN.anchor_now(conn, chain, T0, CFG)
    chain.drop_pending()
    assert AN.reconcile(conn, chain, T0 + 1800, CFG)["waiting"] == 1 and AN.reconcile(conn, chain, T0 + 1800.5, CFG)["orphaned"] == 1


def test_prepare_timeout_is_exclusive_at_the_limit(conn, chain):
    snap = LT.snapshot(conn)
    conn.execute("INSERT INTO Chain_Anchor (chain_id, contract, head_block, record_count, root, head_hash, status, created_at) VALUES (31337, '0xsimulatedcontract', 24, 24, ?, ?, 'preparing', ?)",
                 (snap["root"], snap["head_hash"], T0))
    conn.commit()
    assert AN.reconcile(conn, chain, T0 + 120, CFG)["waiting"] == 1 and AN.reconcile(conn, chain, T0 + 120.5, CFG)["orphaned"] == 1


def test_reorg_that_moves_the_anchor_to_another_block_updates_position_and_hash(conn, chain):
    AN.anchor_now(conn, chain, T0, CFG)
    before = rows(conn)[0]
    chain.reorg(1)
    chain.mine(2)
    snap = LT.snapshot(conn)
    chain.submit(snap["root"], 24, snap["head_hash"], 24)                                            # someone re-sends the same anchor, in block 3
    AN.reconcile(conn, chain, T0 + 5, CFG)
    after = rows(conn)[0]
    assert before["chain_block"] == 1 and after["status"] == "confirmed" and after["chain_block"] == 3 and after["chain_index"] == 0 and after["chain_hash"] == chain.get(0).chain_hash


def test_index_change_alone_is_also_updated(conn, chain):
    anchors_at(conn, chain, [12, 24])
    conn.execute("UPDATE Chain_Anchor SET chain_index = 7 WHERE head_block = 24")
    conn.commit()
    AN.reconcile(conn, chain, T0 + 5, CFG)
    assert [r["chain_index"] for r in rows(conn)] == [0, 1]


def test_a_difference_in_only_the_head_hash_or_only_the_root_is_reported(conn, chain):
    anchors_at(conn, chain, [24])
    conn.execute("UPDATE Chain_Anchor SET head_hash = ?", ("ee" * 32,))
    conn.commit()
    assert "the chain disagrees with the bookkeeping row" in AN.verify(conn, chain)["anchors"][0]["problems"]
    snap = LT.snapshot(conn)
    conn.execute("UPDATE Chain_Anchor SET head_hash = ?, root = ?", (snap["head_hash"], "ee" * 32))
    conn.commit()
    assert "the chain disagrees with the bookkeeping row" in AN.verify(conn, chain)["anchors"][0]["problems"]


def test_refusal_names_the_window_of_the_latest_anchor_only(conn, chain):
    anchors_at(conn, chain, [12, 24])
    grow(conn, 6)
    rewrite_history(conn, 5)
    r = AN.anchor_now(conn, chain, T0 + 5000, CFG)
    assert r["action"] == "refused" and r["tamper_window"] == [0, 24]


def test_status_counts_in_flight_and_problem_rows_separately(conn):
    chain = SimBackend(automine=False)
    AN.anchor_now(conn, chain, T0, CFG)
    st = AN.status(conn, chain)
    assert (st["in_flight"], st["problems"], st["confirmed"], st["anchors"]) == (1, 0, 0, 1)
    conn.execute("UPDATE Chain_Anchor SET status = 'failed'")
    conn.commit()
    st = AN.status(conn, chain)
    assert (st["in_flight"], st["problems"], st["confirmed"], st["anchors"]) == (0, 1, 0, 1)


def test_status_when_only_the_count_call_fails(conn, chain):
    class Flaky(SimBackend):
        def count(self):
            from app.chain.backend import ChainError
            raise ChainError("count failed")
    st = AN.status(conn, Flaky())
    assert st["reachable"] is False and "count failed" in st["error"] and st["ledger_head"] == 24


def test_list_limit_is_clamped(conn, chain):
    anchors_at(conn, chain, [12, 18, 24])
    assert [r["head_block"] for r in AN.list_anchors(conn, chain)] == [24, 18, 12]
    assert len(AN.list_anchors(conn, chain, limit=0)) == 1 and len(AN.list_anchors(conn, chain, limit=-3)) == 1
    assert len(AN.list_anchors(conn, chain, limit=2)) == 2 and len(AN.list_anchors(conn, chain, limit=9999)) == 3


def test_conflict_message_names_the_head_and_a_prefix_of_the_foreign_root(conn, chain):
    snap = LT.snapshot(conn)
    conn.execute("INSERT INTO Chain_Anchor (chain_id, contract, head_block, record_count, root, head_hash, status, tx_hash, created_at, submitted_at) VALUES (31337, '0xsimulatedcontract', 24, 24, ?, ?, 'submitted', '0xabc', ?, ?)",
                 (snap["root"], snap["head_hash"], T0, T0))
    conn.commit()
    chain.submit("99" * 32, 24, "88" * 32, 24)
    AN.reconcile(conn, chain, T0 + 1, CFG)
    assert rows(conn)[0]["error"] == "the chain holds a different anchor for head 24 (root 999999999999...)"
