"""The whole pipeline on a real EVM: database -> Web3Backend -> CarbonXAnchor -> verification, including a real chain reorganisation."""
import pytest
from tests.chain_helpers import grow, open_db, rewrite_history

from app.chain import anchoring as AN
from app.chain import cycle as CY
from app.chain import ledgertree
from app.chain.backend import Web3Backend

CFG = AN.settings({"ANCHOR_CONFIRMATIONS": 1, "ANCHOR_MIN_BLOCKS": 5})
T0 = 1_000_000.0
KEY0 = "0x4f3edf983ac636a65a842ce7c78d9aa706d3b113bce9c46f30d7d21715b23b1d"            # ganache --wallet.deterministic account 0
KEY1 = "0x6cbed15c793ce57650b9877cf6fa156fbef513c4e6134f022a85b1ffdd59b2a1"            # account 1


@pytest.fixture
def conn(db_path):
    c = open_db(db_path)
    grow(c, 14)
    yield c
    c.close()


@pytest.fixture
def chain(evm_url):
    return Web3Backend.deploy(evm_url, private_key=KEY0)


def rpc(chain, method, *params):
    return chain.w3.provider.make_request(method, list(params))


def test_anchor_verify_and_prove_on_a_real_chain(conn, chain, evm_url):
    r = CY.run(conn, chain, T0, CFG)
    assert r["anchor"]["action"] == "anchored" and r["anchor"]["status"] == "confirmed" and r["verdict"] == "ok" and r["announced"] == 1
    snap = ledgertree.snapshot(conn)
    on = chain.get(0)
    assert (on.root, on.head_hash, on.head_block, on.record_count) == (snap["root"], snap["head_hash"], 24, 24) and on.publisher == chain.sender
    row = conn.execute("SELECT * FROM Chain_Anchor").fetchone()
    assert row["chain_id"] == chain.chain_id and row["contract"] == chain.contract.lower() and row["chain_hash"] == chain.chain_hash() and row["tx_hash"].startswith("0x")
    # a stranger with nothing but the contract address can check a proof: no database, no key
    p = AN.proof_for(conn, chain, 9)
    stranger = Web3Backend(evm_url, chain.contract)
    assert p["valid"] is True and AN.check_proof_on_chain(stranger, p) is True
    assert AN.check_proof_on_chain(stranger, dict(p, record=p["record"].replace("|", "!", 1))) is False


def test_rewritten_history_is_caught_by_the_real_contract(conn, chain):
    CY.run(conn, chain, T0, CFG)
    grow(conn, 6)
    CY.run(conn, chain, T0 + 1, CFG)
    assert chain.count() == 2 and AN.verify(conn, chain)["verdict"] == "ok"
    rewrite_history(conn, 27)
    v = AN.verify(conn, chain)
    assert v["verdict"] == "tampered" and v["tamper_window"] == [24, 30]


def test_a_real_reorg_orphans_the_anchor_and_it_is_anchored_again(conn, chain):
    snap = rpc(chain, "evm_snapshot")["result"]
    CY.run(conn, chain, T0, CFG)
    assert chain.count() == 1
    assert rpc(chain, "evm_revert", snap)["result"] is True                                         # the chain forgets the anchor transaction
    assert chain.count() == 0
    out = AN.reconcile(conn, chain, T0 + 5, CFG)
    assert out["orphaned"] == 1 and conn.execute("SELECT status FROM Chain_Anchor").fetchone()[0] == "orphaned"
    r = AN.anchor_now(conn, chain, T0 + 6, CFG)
    assert r["action"] == "anchored" and conn.execute("SELECT status FROM Chain_Anchor").fetchone()[0] == "confirmed" and chain.count() == 1


def test_a_key_that_is_not_a_publisher_cannot_anchor_and_the_refusal_is_recorded(conn, evm_url, chain):
    outsider = Web3Backend(evm_url, chain.contract, private_key=KEY1)
    r = AN.anchor_now(conn, outsider, T0, CFG)
    assert r["action"] == "failed" and "NotPublisher" in r["reason"] and chain.count() == 0
    assert "NotPublisher" in conn.execute("SELECT error FROM Chain_Anchor").fetchone()[0]
    chain.set_publisher(outsider.sender, True)                                                       # the owner authorises the key; the next cycle succeeds
    assert AN.anchor_now(conn, outsider, T0 + 1, CFG)["action"] == "anchored" and chain.get(0).publisher == outsider.sender


def test_a_paused_contract_defers_anchoring_until_unpaused(conn, chain):
    chain.pause()
    assert AN.anchor_now(conn, chain, T0, CFG)["action"] == "failed"
    chain.unpause()
    assert AN.anchor_now(conn, chain, T0 + 1, CFG)["action"] == "anchored"


def test_an_unreachable_real_node_is_handled(conn, chain):
    dead = Web3Backend("http://127.0.0.1:9", chain.contract, private_key=KEY0, timeout=1)
    assert AN.anchor_now(conn, dead, T0, CFG)["action"] == "unreachable" and conn.execute("SELECT COUNT(*) FROM Chain_Anchor").fetchone()[0] == 0
    assert AN.status(conn, dead)["reachable"] is False


def test_sync_and_restore_on_a_real_chain(conn, chain):
    CY.run(conn, chain, T0, CFG)
    conn.execute("DELETE FROM Chain_Anchor")
    conn.commit()
    r = CY.run(conn, chain, T0 + 1, CFG)
    assert r["adopted"] == 1 and r["anchor"]["action"] == "skip" and r["verdict"] == "ok" and chain.count() == 1


def test_cli_end_to_end_on_the_real_chain(conn, db_path, evm_url, capsys, monkeypatch):
    import json
    from app.chain import cli
    monkeypatch.setenv("CARBONX_CHAIN_PRIVATE_KEY", KEY0)
    monkeypatch.setenv("CARBONX_ANCHOR_CONFIRMATIONS", "1")
    assert cli.main(["deploy", "--rpc", evm_url]) == 0
    addr = next(line.split("=")[1] for line in capsys.readouterr().out.splitlines() if line.startswith("export CARBONX_CHAIN_CONTRACT"))
    conn.close()
    common = ["--db", db_path, "--rpc", evm_url, "--contract", addr]
    assert cli.main(["anchor", *common, "--force"]) == 0 and json.loads(capsys.readouterr().out)["anchor"]["status"] == "confirmed"
    assert cli.main(["verify", *common]) == 0 and json.loads(capsys.readouterr().out)["verdict"] == "ok"
    import os
    proof = os.path.join(os.path.dirname(db_path), "proof.json")
    assert cli.main(["proof", *common, "--block", "12", "--out", proof]) == 0 and "valid against the chain: True" in capsys.readouterr().out
    assert cli.main(["check-proof", proof, "--rpc", evm_url, "--contract", addr]) == 0 and "VALID" in capsys.readouterr().out
    c2 = open_db(db_path)
    rewrite_history(c2, 5)
    c2.close()
    assert cli.main(["verify", *common]) == 2 and json.loads(capsys.readouterr().out)["tamper_window"] == [0, 24]
    assert cli.main(["proof", *common, "--block", "99"]) == 1
