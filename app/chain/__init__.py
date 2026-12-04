"""Ledger anchoring: pin a commitment to the trade ledger on an EVM chain so that history cannot be rewritten unnoticed.

What goes on chain is tiny: (Merkle root over ledger blocks 1..N, hash of block N, N, count). Everything else stays in
the database. The pieces:

  ledgertree.py  the Merkle tree over the ledger's own blocks, inclusion proofs, and the offline proof check
  backend.py     the chain interface: SimBackend (a pure-Python mirror of the contract, used by tests and demos) and
                 Web3Backend (any EVM JSON-RPC node, optional `web3` dependency)
  anchoring.py   when to anchor, the submit/confirm/reorg state machine, verification and tamper localisation

Design rules (the tests enforce them):
  1. Never anchor a ledger that does not verify - pinning corruption would make it look endorsed.
  2. At most one anchor in flight; the contract only accepts strictly increasing heads, so ordering is by construction.
  3. Crash safety: a row is written BEFORE the transaction is sent, and on restart the chain is asked what really happened.
  4. A confirmed anchor can become 'orphaned' by a reorg; that is detected and the head is anchored again.
  5. Verification compares the database to the chain, never to its own bookkeeping, and when they differ it says which
     range of blocks the change must be in.
"""
