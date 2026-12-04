"""CarbonXAnchor itself, executed on a real EVM (ganache) - every branch of the Solidity, plus the build artefact."""
import hashlib
import os

import pytest

from app.chain import backend as B
from app.chain.backend import Revert, Web3Backend

SOL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "contracts", "CarbonXAnchor.sol")
H = lambda c: c * 32                                                                    # noqa: E731  (64 hex chars)


@pytest.fixture
def accts(evm_url):
    from web3 import Web3
    return list(Web3(Web3.HTTPProvider(evm_url)).eth.accounts)


@pytest.fixture
def chain(evm_url, accts):
    return Web3Backend.deploy(evm_url, sender=accts[0])


def refused(fn, name, args=None):
    with pytest.raises(Revert) as e:
        fn()
    assert e.value.name == name
    if args is not None:
        assert e.value.revert_args == tuple(args)


def test_artifact_matches_the_source_and_is_not_stale():
    art = B.load_artifact()
    with open(SOL, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == art["source_sha256"], "contracts/CarbonXAnchor.sol changed: run node contracts/compile.js"
    assert art["bytecode"].startswith("0x") and len(art["bytecode"]) > 1000
    names = {i["name"] for i in art["abi"] if i["type"] == "function"}
    assert {"anchor", "count", "get", "latest", "verify", "indexOfHead", "chainHash", "setPublisher", "pause", "unpause", "transferOwnership", "acceptOwnership"} <= names
    assert not names & {"remove", "delete", "update", "edit", "setAnchor", "selfdestruct"}      # nothing can rewrite an anchor


def test_deployer_is_owner_and_publisher_and_chain_starts_empty(chain, accts):
    assert chain.owner() == accts[0] and chain.is_publisher(accts[0]) and not chain.paused()
    assert chain.count() == 0 and chain.chain_hash() == B.ZERO32
    refused(chain.latest, "NoSuchAnchor", (0,))
    refused(lambda: chain.get(0), "NoSuchAnchor", (0,))
    assert chain.find_head(1) is None and chain.verify(H("0a"), 1, H("0b")) == (False, 0)


def test_anchor_stores_everything_and_the_event_is_emitted(chain, accts):
    tx = chain.submit(H("ab"), 7, H("cd"), 7)
    rc = chain.receipt(tx)
    assert rc.success
    a = chain.get(0)
    assert (a.index, a.root, a.head_hash, a.head_block, a.record_count, a.publisher, a.block_number) == (0, H("ab"), H("cd"), 7, 7, accts[0], rc.block_number)
    assert a.timestamp > 1_600_000_000
    assert chain.latest() == a and chain.find_head(7) == a and chain.count() == 1
    logs = chain.w3.eth.get_logs({"address": chain.contract, "fromBlock": rc.block_number, "toBlock": rc.block_number})
    assert len(logs) == 1                                                             # exactly one Anchored event


def test_every_validation_rule_with_its_error_and_arguments(chain, accts):
    refused(lambda: chain.submit(H("00"), 5, H("cd"), 5), "ZeroValue")
    refused(lambda: chain.submit(H("ab"), 5, H("00"), 5), "ZeroValue")
    refused(lambda: chain.submit(H("ab"), 0, H("cd"), 1), "ZeroValue")
    refused(lambda: chain.submit(H("ab"), 5, H("cd"), 0), "ZeroValue")
    refused(lambda: chain.submit(H("ab"), 5, H("cd"), 6), "CountExceedsHead", (6, 5))
    chain.submit(H("ab"), 10, H("cd"), 8)
    refused(lambda: chain.submit(H("ef"), 10, H("cd"), 9), "NotAdvancing", (10, 10))          # equal head
    refused(lambda: chain.submit(H("ef"), 9, H("cd"), 9), "NotAdvancing", (10, 9))            # lower head
    refused(lambda: chain.submit(H("ef"), 11, H("cd"), 8), "CountNotAdvancing", (8, 8))        # equal count
    refused(lambda: chain.submit(H("ef"), 11, H("cd"), 7), "CountNotAdvancing", (8, 7))        # lower count
    assert chain.count() == 1                                                                  # nothing refused left a trace
    chain.submit(H("ef"), 11, H("cd"), 9)                                                      # and the boundary just above works
    assert chain.count() == 2


def test_count_may_equal_head_but_not_exceed_it(chain):
    chain.submit(H("ab"), 5, H("cd"), 5)                                                       # recordCount == headBlock is fine
    chain.submit(H("ab"), 9, H("cd"), 6)                                                       # gaps in block ids are fine (count < head)


def test_only_publishers_can_anchor_and_only_the_owner_manages_them(chain, accts):
    owner, other, third = accts[0], accts[1], accts[2]
    refused(lambda: chain.submit(H("ab"), 5, H("cd"), 5, sender=other), "NotPublisher")
    refused(lambda: chain.set_publisher(other, True, sender=other), "NotOwner")
    chain.set_publisher(other, True, sender=owner)
    assert chain.is_publisher(other)
    chain.submit(H("ab"), 5, H("cd"), 5, sender=other)
    assert chain.get(0).publisher == other
    refused(lambda: chain.set_publisher(third, True, sender=other), "NotOwner")                # a publisher is not an admin
    chain.set_publisher(other, False, sender=owner)
    refused(lambda: chain.submit(H("ab"), 6, H("cd"), 6, sender=other), "NotPublisher")
    refused(lambda: chain.set_publisher("0x" + "0" * 40, True, sender=owner), "ZeroValue")


def test_pause_blocks_anchoring_and_is_owner_only(chain, accts):
    refused(lambda: chain.pause(sender=accts[1]), "NotOwner")
    chain.pause()
    assert chain.paused()
    refused(lambda: chain.submit(H("ab"), 5, H("cd"), 5), "IsPaused")
    refused(lambda: chain.unpause(sender=accts[1]), "NotOwner")
    chain.unpause()
    assert not chain.paused()
    chain.submit(H("ab"), 5, H("cd"), 5)


def test_two_step_ownership_transfer(chain, accts):
    old, new, stranger = accts[0], accts[1], accts[2]
    refused(lambda: chain.transfer_ownership(new, sender=stranger), "NotOwner")
    refused(lambda: chain.transfer_ownership("0x" + "0" * 40), "ZeroValue")
    chain.transfer_ownership(new)
    assert chain.owner() == old                                                                 # nothing moves until accepted
    refused(lambda: chain.accept_ownership(sender=stranger), "NotPendingOwner")
    chain.accept_ownership(sender=new)
    assert chain.owner() == new
    refused(lambda: chain.pause(sender=old), "NotOwner")                                        # the old owner is out
    refused(lambda: chain.accept_ownership(sender=new), "NotPendingOwner")                      # pending slot was cleared
    chain.pause(sender=new)
    assert chain.is_publisher(old)                                                              # publisher rights are separate and stay


def test_verify_requires_root_and_head_hash_to_both_match(chain):
    chain.submit(H("ab"), 5, H("cd"), 5)
    chain.submit(H("12"), 9, H("34"), 8)
    assert chain.verify(H("ab"), 5, H("cd")) == (True, 0)
    assert chain.verify(H("12"), 9, H("34")) == (True, 1)
    assert chain.verify(H("ab"), 5, H("ce"))[0] is False                                        # wrong head hash
    assert chain.verify(H("ac"), 5, H("cd"))[0] is False                                        # wrong root
    assert chain.verify(H("ab"), 9, H("cd"))[0] is False                                        # right values, wrong head
    assert chain.verify(H("ab"), 6, H("cd")) == (False, 0)                                      # no anchor at that head
    assert chain.find_head(9).index == 1 and chain.find_head(8) is None


def test_chain_hash_is_the_documented_keccak_chain(chain):
    chain.submit(H("ab"), 5, H("cd"), 5)
    chain.submit(H("12"), 9, H("34"), 8)
    c0 = B.keccak(bytes(32) + bytes.fromhex(H("ab")) + bytes.fromhex(H("cd")) + (5).to_bytes(8, "big") + (5).to_bytes(8, "big"))
    c1 = B.keccak(c0 + bytes.fromhex(H("12")) + bytes.fromhex(H("34")) + (9).to_bytes(8, "big") + (8).to_bytes(8, "big"))
    assert chain.get(0).chain_hash == c0.hex() and chain.get(1).chain_hash == c1.hex() == chain.chain_hash()


def test_get_out_of_range(chain):
    chain.submit(H("ab"), 5, H("cd"), 5)
    refused(lambda: chain.get(1), "NoSuchAnchor", (1,))
    assert chain.get(0).index == 0


def test_a_second_contract_is_independent(evm_url, accts):
    a, b = Web3Backend.deploy(evm_url, sender=accts[0]), Web3Backend.deploy(evm_url, sender=accts[0])
    a.submit(H("ab"), 5, H("cd"), 5)
    assert a.count() == 1 and b.count() == 0 and a.contract != b.contract


def test_signing_with_a_private_key_instead_of_an_unlocked_account(evm_url):
    pk = "0x4f3edf983ac636a65a842ce7c78d9aa706d3b113bce9c46f30d7d21715b23b1d"             # ganache --wallet.deterministic account 0
    c = Web3Backend.deploy(evm_url, private_key=pk)
    tx = c.submit(H("ab"), 5, H("cd"), 5)
    assert c.receipt(tx).success and c.get(0).publisher == c.sender == c.owner()


def test_unknown_transaction_has_no_receipt_and_dead_node_is_a_chain_error(evm_url, accts):
    c = Web3Backend.deploy(evm_url, sender=accts[0])
    assert c.receipt("0x" + "ab" * 32) is None
    dead = Web3Backend("http://127.0.0.1:9", c.contract, sender=accts[0], timeout=1)
    with pytest.raises(B.ChainError):
        dead.block_number()
