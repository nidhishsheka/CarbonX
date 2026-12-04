"""The simulated chain's own behaviour: the contract's rules (mirroring tests/test_chain_contract.py, which runs them on a real EVM),
plus the controls only the simulator has (mining, drops, reorgs, outages)."""
import pytest

from app.chain import backend as B
from app.chain.backend import Revert, SimBackend

H = lambda c: c * 32                                                                    # noqa: E731
OWNER, OTHER, THIRD = "0xOWNER", "0xOTHER", "0xTHIRD"


def refused(fn, name, args=None):
    with pytest.raises(Revert) as e:
        fn()
    assert e.value.name == name
    if args is not None:
        assert e.value.revert_args == tuple(args)


@pytest.fixture
def s():
    return SimBackend(owner=OWNER)


def test_every_validation_rule(s):
    refused(lambda: s.submit(H("00"), 5, H("cd"), 5), "ZeroValue")
    refused(lambda: s.submit(H("ab"), 5, H("00"), 5), "ZeroValue")
    refused(lambda: s.submit(H("ab"), 0, H("cd"), 1), "ZeroValue")
    refused(lambda: s.submit(H("ab"), 5, H("cd"), 0), "ZeroValue")
    refused(lambda: s.submit(H("ab"), 5, H("cd"), 6), "CountExceedsHead", (6, 5))
    s.submit(H("ab"), 10, H("cd"), 8)
    refused(lambda: s.submit(H("ef"), 10, H("cd"), 9), "NotAdvancing", (10, 10))
    refused(lambda: s.submit(H("ef"), 9, H("cd"), 9), "NotAdvancing", (10, 9))
    refused(lambda: s.submit(H("ef"), 11, H("cd"), 8), "CountNotAdvancing", (8, 8))
    refused(lambda: s.submit(H("ef"), 11, H("cd"), 7), "CountNotAdvancing", (8, 7))
    assert s.count() == 1
    s.submit(H("ef"), 11, H("cd"), 9)
    assert s.count() == 2 and s.latest().head_block == 11


def test_count_may_equal_head(s):
    s.submit(H("ab"), 5, H("cd"), 5)
    s.submit(H("ab"), 9, H("cd"), 6)


def test_roles_pause_and_ownership(s):
    refused(lambda: s.submit(H("ab"), 5, H("cd"), 5, sender=OTHER), "NotPublisher")
    refused(lambda: s.set_publisher(OTHER, True, sender=OTHER), "NotOwner")
    refused(lambda: s.set_publisher("0x" + "0" * 40, True), "ZeroValue")
    s.set_publisher(OTHER, True)
    s.submit(H("ab"), 5, H("cd"), 5, sender=OTHER)
    assert s.get(0).publisher == OTHER
    s.set_publisher(OTHER, False)
    refused(lambda: s.submit(H("ab"), 6, H("cd"), 6, sender=OTHER), "NotPublisher")
    refused(lambda: s.pause(sender=OTHER), "NotOwner")
    s.pause()
    refused(lambda: s.submit(H("ab"), 6, H("cd"), 6), "IsPaused")
    refused(lambda: s.unpause(sender=OTHER), "NotOwner")
    s.unpause()
    s.submit(H("ab"), 6, H("cd"), 6)
    refused(lambda: s.transfer_ownership(THIRD, sender=OTHER), "NotOwner")
    refused(lambda: s.transfer_ownership("0x" + "0" * 40), "ZeroValue")
    s.transfer_ownership(THIRD)
    assert s.owner == OWNER
    refused(lambda: s.accept_ownership(sender=OTHER), "NotPendingOwner")
    s.accept_ownership(sender=THIRD)
    assert s.owner == THIRD and s.pending_owner is None
    refused(lambda: s.pause(), "NotOwner")
    refused(lambda: s.accept_ownership(sender=THIRD), "NotPendingOwner")


def test_reads_and_verify(s):
    refused(s.latest, "NoSuchAnchor", (0,))
    refused(lambda: s.get(0), "NoSuchAnchor", (0,))
    assert s.chain_hash() == B.ZERO32 and s.find_head(5) is None and s.verify(H("ab"), 5, H("cd")) == (False, 0)
    s.submit(H("ab"), 5, H("cd"), 5)
    s.submit(H("12"), 9, H("34"), 8)
    refused(lambda: s.get(2), "NoSuchAnchor", (2,))
    refused(lambda: s.get(-1), "NoSuchAnchor", (-1,))
    assert s.verify(H("ab"), 5, H("cd")) == (True, 0) and s.verify(H("12"), 9, H("34")) == (True, 1)
    assert s.verify(H("ab"), 5, H("ce")) == (False, 0) and s.verify(H("ac"), 5, H("cd")) == (False, 0) and s.verify(H("ab"), 6, H("cd")) == (False, 0)
    assert s.find_head(9).index == 1 and s.chain_hash() == s.get(1).chain_hash


def test_hex_arguments_are_validated_strictly(s):
    for bad in ("ab" * 31, "ab" * 33, "zz" * 32, "", "0x" + "ab" * 31, None):
        with pytest.raises(ValueError):
            s.submit(bad, 5, H("cd"), 5)
        with pytest.raises(ValueError):
            s.submit(H("ab"), 5, bad, 5)
    s.submit("0x" + "AB" * 32, 5, "0x" + H("cd"), 5)                                      # 0x prefix and upper case are accepted
    assert s.get(0).root == H("ab")
    assert s.verify("0x" + H("ab"), 5, H("CD")) == (True, 0)


def test_chain_hash_is_the_documented_keccak_chain(s):
    s.submit(H("ab"), 5, H("cd"), 5)
    s.submit(H("12"), 9, H("34"), 8)
    c0 = B.keccak(bytes(32) + bytes.fromhex(H("ab")) + bytes.fromhex(H("cd")) + (5).to_bytes(8, "big") + (5).to_bytes(8, "big"))
    c1 = B.keccak(c0 + bytes.fromhex(H("12")) + bytes.fromhex(H("34")) + (9).to_bytes(8, "big") + (8).to_bytes(8, "big"))
    assert (s.get(0).chain_hash, s.get(1).chain_hash, s.chain_hash()) == (c0.hex(), c1.hex(), c1.hex())


def test_mining_controls():
    s = SimBackend(automine=False)
    assert s.block_number() == 0 and s.info() == {"chain_id": 31337, "contract": "0xSIMULATEDCONTRACT", "block_number": 0, "kind": "sim"}
    tx = s.submit(H("ab"), 5, H("cd"), 5)
    assert s.receipt(tx) is None and s.count() == 0 and s.block_number() == 0
    s.mine()
    rc = s.receipt(tx)
    assert rc.success and rc.block_number == 1 and s.count() == 1 and s.block_number() == 1 and s.get(0).block_number == 1
    s.mine(3)
    assert s.block_number() == 4 and s.count() == 1
    assert s.get(0).timestamp == 1_700_000_012 and s.get(0).block_number == 1


def test_two_transactions_in_one_block_and_a_late_revert():
    s = SimBackend(automine=False)
    t1 = s.submit(H("ab"), 5, H("cd"), 5)
    t2 = s.submit(H("ef"), 9, H("cd"), 8)                                                  # both valid when sent
    s.mine()
    assert s.receipt(t1).block_number == s.receipt(t2).block_number == 1 and s.count() == 2
    t3 = s.submit(H("11"), 20, H("22"), 20)
    s.pause()
    s._mempool.reverse()                                                                   # the pause is mined first
    s.mine()
    rc = s.receipt(t3)
    assert rc.success is False and rc.error == "IsPaused" and s.count() == 2


def test_drop_pending_and_reorg_return_the_lost_transactions():
    s = SimBackend(automine=False)
    tx = s.submit(H("ab"), 5, H("cd"), 5)
    assert s.drop_pending() == [tx] and s.drop_pending() == []
    s.mine()
    assert s.count() == 0
    tx = s.submit(H("ab"), 5, H("cd"), 5)
    s.mine()
    t2 = s.submit(H("ef"), 9, H("cd"), 8)
    s.mine()
    assert s.reorg(1) == [t2] and s.count() == 1 and s.block_number() == 2 and s.receipt(t2) is None and s.receipt(tx).success
    assert s.reorg(5) == [tx] and s.count() == 0 and s.block_number() == 0
    assert s.reorg(0) == []


def test_reorg_with_keep_txs_returns_them_to_the_mempool():
    s = SimBackend()
    tx = s.submit(H("ab"), 5, H("cd"), 5)
    s.reorg(1, keep_txs=True)
    assert s.count() == 0 and s.receipt(tx) is None
    s.mine()
    assert s.count() == 1 and s.receipt(tx).success


def test_reorg_also_undoes_administration():
    s = SimBackend(owner=OWNER)
    s.set_publisher(OTHER, True)
    s.pause()
    s.transfer_ownership(THIRD)
    s.reorg(3)
    assert s.publishers == {OWNER} and s.paused is False and s.pending_owner is None and s.owner == OWNER
    s.set_publisher(OTHER, True)
    s.reorg(1)
    assert s.publishers == {OWNER}


def test_outage_raises_chain_error_everywhere(s):
    s.submit(H("ab"), 5, H("cd"), 5)
    s.unreachable = True
    for call in (s.block_number, s.info, s.count, s.latest, s.chain_hash, lambda: s.get(0), lambda: s.find_head(5), lambda: s.verify(H("ab"), 5, H("cd")),
                 lambda: s.receipt("0x1"), lambda: s.submit(H("ef"), 9, H("cd"), 8), s.mine):
        with pytest.raises(B.ChainError):
            call()
    s.unreachable = False
    assert s.count() == 1


def test_zero_address_detection():
    assert B._is_zero_address("0x" + "0" * 40) and B._is_zero_address("") and B._is_zero_address(None) and B._is_zero_address("0X" + "0" * 40)
    assert not B._is_zero_address("0x" + "0" * 39 + "1") and not B._is_zero_address("0xabc")
