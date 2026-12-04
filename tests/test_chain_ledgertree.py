"""The Merkle tree over the ledger's own blocks and its inclusion proofs."""
import json

import pytest
from tests.chain_helpers import grow, open_db, tamper

from app.chain import ledgertree as LT
from app.platform import audit


@pytest.fixture
def conn(db_path):
    c = open_db(db_path)
    grow(c, 14)                                  # demo data already has 10 blocks -> 24 in total
    yield c
    c.close()


@pytest.fixture
def empty(tmp_path):
    import seed
    p = str(tmp_path / "empty.db")
    seed.build(p, demo=False, admin_user="admin", admin_password="admin-pass-123")
    c = open_db(p)
    yield c
    c.close()


def test_empty_ledger_has_no_snapshot(empty):
    assert LT.snapshot(empty) is None and LT.proof(empty, 1, 1) is None
    assert LT.prefix_roots(empty, []) == {} and LT.prefix_roots(empty, [3]) == {3: None}


def test_snapshot_fields_and_definition(conn):
    s = LT.snapshot(conn)
    rows = conn.execute("SELECT block_id, hash, payload FROM Trade_Block ORDER BY block_id").fetchall()
    assert s["record_count"] == len(rows) == s["head_block"] == 24 and s["head_hash"] == rows[-1]["hash"]
    leaves = [audit.leaf_hash(f"{r['block_id']}|{r['hash']}|{r['payload']}".encode()) for r in rows]
    assert s["root"] == audit.merkle_root(leaves).hex()


def test_prefix_snapshot_is_stable_when_the_ledger_grows(conn):
    before = LT.snapshot(conn, upto=20)
    grow(conn, 5)
    after = LT.snapshot(conn, upto=20)
    assert before == after and before["head_block"] == 20 and before["record_count"] == 20
    assert LT.snapshot(conn)["head_block"] == 29 and LT.snapshot(conn)["root"] != before["root"]


def test_snapshot_below_the_first_block_is_none(conn):
    assert LT.snapshot(conn, upto=0) is None


def test_prefix_roots_match_individual_snapshots(conn):
    heads = [1, 7, 16, 24, 30]
    got = LT.prefix_roots(conn, heads)
    for h in (1, 7, 16, 24):
        assert got[h] == LT.snapshot(conn, upto=h)["root"]
    assert got[30] == LT.snapshot(conn)["root"]                                  # beyond the head: the whole ledger


@pytest.mark.parametrize("block", [1, 2, 3, 8, 13, 24])
def test_every_block_has_a_valid_proof_and_only_for_itself(conn, block):
    p = LT.proof(conn, block, 24)
    assert p["root"] == LT.snapshot(conn)["root"] and p["tree_size"] == 24 and p["block_id"] == block
    assert LT.check_proof(p["record"], p["path"], p["root"]) is True
    assert LT.check_proof(p["record"].replace("|", "!", 1), p["path"], p["root"]) is False      # any change to the record
    other = LT.proof(conn, block % 24 + 1, 24)
    assert LT.check_proof(other["record"], p["path"], p["root"]) is False                       # another block's record
    assert LT.check_proof(p["record"], p["path"], "0" * 64) is False
    assert LT.check_proof(p["record"].encode(), p["path"], p["root"]) is True                   # bytes are accepted as well


def test_proof_in_an_older_prefix_and_outside_it(conn):
    p = LT.proof(conn, 5, 12)
    assert p["tree_size"] == 12 and p["root"] == LT.snapshot(conn, upto=12)["root"] and p["head_block"] == 12
    assert LT.proof(conn, 13, 12) is None and LT.proof(conn, 999, 24) is None and LT.proof(conn, 0, 24) is None


def test_proof_record_is_the_exact_ledger_record(conn):
    p = LT.proof(conn, 3, 24)
    row = conn.execute("SELECT * FROM Trade_Block WHERE block_id = 3").fetchone()
    assert p["record"] == f"3|{row['hash']}|{row['payload']}" and json.loads(row["payload"])["transaction_id"]


def test_check_proof_rejects_malformed_input_without_raising(conn):
    p = LT.proof(conn, 3, 24)
    for bad in ([["X", p["path"][0][1]]] + p["path"][1:], [["L", "zz"]], [["L"]], None, [[1, 2]], "path"):
        assert LT.check_proof(p["record"], bad, p["root"]) is False


def test_tampering_changes_the_root_and_the_proof_no_longer_matches_the_old_root(conn):
    old = LT.snapshot(conn)
    p_old = LT.proof(conn, 7, 24)
    tamper(conn, 7)
    new = LT.snapshot(conn)
    assert new["root"] != old["root"] and new["head_hash"] == old["head_hash"]               # the head block itself is untouched
    assert LT.check_proof(p_old["record"], p_old["path"], new["root"]) is False               # old evidence does not fit the new database
    assert LT.check_proof(p_old["record"], p_old["path"], old["root"]) is True                # but still fits the root that was anchored
