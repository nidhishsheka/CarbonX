"""Differential test: the Python mirror and the real contract must agree on every outcome of the same random operation sequences."""
import random

import pytest

from app.chain.backend import Revert, SimBackend, Web3Backend

ZERO_ADDR = "0x" + "0" * 40


def both(evm_url):
    from web3 import Web3
    accts = list(Web3(Web3.HTTPProvider(evm_url)).eth.accounts)
    real = Web3Backend.deploy(evm_url, sender=accts[0])
    sim = SimBackend(owner=accts[0], sender=accts[0])
    return real, sim, accts


def outcome(fn):
    try:
        fn()
        return ("ok",)
    except Revert as e:
        return ("revert", e.name, tuple(int(a) if isinstance(a, int) else a for a in e.revert_args))


def snapshot(b, accts):
    st = {"count": b.count(), "chain": b.chain_hash(), "owner": b.owner() if hasattr(b, "owner") and callable(b.owner) else b.owner,
          "paused": b.paused() if callable(b.paused) else b.paused}
    if st["count"]:
        a = b.latest()
        st["latest"] = (a.index, a.root, a.head_hash, a.chain_hash, a.head_block, a.record_count, a.publisher)
    pubs = b.is_publisher if hasattr(b, "is_publisher") else (lambda x: x in b.publishers)
    st["pubs"] = tuple(bool(pubs(a)) for a in accts[:4])
    return st


def hexv(rng):
    return rng.choice(["00" * 32, "11" * 32, "22" * 32, "ff" * 32, "%064x" % rng.getrandbits(256)])


def random_op(rng, accts):
    who = rng.choice(accts[:4])
    k = rng.random()
    if k < 0.62:
        head = rng.choice([0, 1, 2, 5, 8, 13, 21, 34, 55, 89, rng.randint(1, 100)])
        count = rng.choice([0, 1, head, max(0, head - 1), head + 1, rng.randint(0, 100)])
        return ("submit", (hexv(rng), head, hexv(rng), count), who)
    if k < 0.74:
        return ("set_publisher", (rng.choice(accts[:4] + [ZERO_ADDR]), rng.random() < 0.7), who)
    if k < 0.80:
        return (rng.choice(["pause", "unpause"]), (), who)
    if k < 0.90:
        return ("transfer_ownership", (rng.choice(accts[:4] + [ZERO_ADDR]),), who)
    return ("accept_ownership", (), who)


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_random_sequences_agree_step_by_step(evm_url, seed):
    real, sim, accts = both(evm_url)
    rng = random.Random(seed)
    reverts = oks = 0
    for step in range(120):
        op, args, who = random_op(rng, accts)
        if op == "submit" and rng.random() < 0.5:           # a healthy share of valid anchors so the state actually evolves
            last = sim.latest() if sim.count() else None
            head = (last.head_block if last else 0) + rng.randint(1, 6)
            count = min(head, (last.record_count if last else 0) + rng.randint(1, 3))
            args = ("11" * 32, head, "33" * 32, count)
            who = rng.choice([a for a in accts[:4] if a in sim.publishers] or [accts[0]])
        r = outcome(lambda: getattr(real, op)(*args, sender=who))
        s = outcome(lambda: getattr(sim, op)(*args, sender=who))
        assert r == s, f"step {step}: {op}{args} by {who[-4:]}: real={r} sim={s}"
        reverts += r[0] == "revert"
        oks += r[0] == "ok"
        assert snapshot(real, accts) == snapshot(sim, accts), f"state diverged after step {step}: {op}"
    assert oks > 15 and reverts > 15 and real.count() >= 4                         # the sequence exercised both successes and refusals
    for i in range(real.count()):
        a, b = real.get(i), sim.get(i)
        assert (a.root, a.head_hash, a.chain_hash, a.head_block, a.record_count, a.publisher) == (b.root, b.head_hash, b.chain_hash, b.head_block, b.record_count, b.publisher)
        assert real.verify(a.root, a.head_block, a.head_hash) == sim.verify(a.root, a.head_block, a.head_hash) == (True, i)
        assert (real.find_head(a.head_block).index, sim.find_head(a.head_block).index) == (i, i)
