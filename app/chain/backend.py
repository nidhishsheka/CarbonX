"""The chain, behind one small interface.

SimBackend mirrors the Solidity contract rule for rule in plain Python (so the whole anchoring state machine can be
tested, and demonstrated, with no node at all - including reorgs and dropped transactions, which are hard to
provoke on a real node). Web3Backend talks to the real contract over JSON-RPC. tests/test_chain_conformance.py runs
the same operation sequences against both and requires identical results, which is what keeps the mirror honest.
"""
import hashlib
import json
import os
from collections import namedtuple

ZERO32 = "0" * 64
ARTIFACT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "contracts", "build", "CarbonXAnchor.json")

AnchorRecord = namedtuple("AnchorRecord", "index root head_hash chain_hash head_block record_count timestamp block_number publisher")
Receipt = namedtuple("Receipt", "tx_hash block_number success error")


class ChainError(Exception):
    """The chain could not be reached or answered nonsense. Retry later."""


class Revert(ChainError):
    """The contract refused the call. `name` is the custom error, e.g. 'NotAdvancing'; `args` its arguments."""
    def __init__(self, name, args=()):
        super().__init__(f"{name}{tuple(args) if args else ''}")
        self.name, self.revert_args = name, tuple(args)


def keccak(data):
    try:
        from eth_utils import keccak as k
    except ImportError as e:
        raise ChainError("keccak-256 needs the optional 'web3' package: pip install -r requirements-chain.txt") from e
    return k(data)


def _hex32(v):
    v = v.hex() if isinstance(v, (bytes, bytearray)) else str(v)
    v = v[2:] if v.startswith("0x") else v
    if len(v) != 64 or any(c not in "0123456789abcdef" for c in v.lower()):
        raise ValueError("expected 32 bytes as 64 hex characters")
    return v.lower()


def _is_zero_address(a):
    digits = str(a or "")
    digits = digits[2:] if digits.lower().startswith("0x") else digits
    return set(digits) <= {"0"}                      # "" and "0x000...0" are both the zero address


def _raw(signed):
    """eth-account renamed rawTransaction to raw_transaction in 0.13; accept both."""
    return getattr(signed, "raw_transaction", None) or signed.rawTransaction


def load_artifact(path=ARTIFACT):
    with open(path) as f:
        return json.load(f)


# ------------------------------------------------------------------------------------------------ pure-Python mirror
class SimBackend:
    """Behaves like CarbonXAnchor on a chain whose blocks you control. `sender` is msg.sender for every call."""
    kind = "sim"

    def __init__(self, owner="0xOWNER", sender=None, chain_id=31337, contract="0xSIMULATEDCONTRACT", automine=True):
        self.chain_id, self.contract, self.automine = chain_id, contract, automine
        self.owner, self.pending_owner, self.paused, self._owner0 = owner, None, False, owner
        self.publishers = {owner}
        self.sender = sender or owner
        self.height = 0
        self._blocks = []            # [{"number", "txs": [(tx_hash, call, sender)]}]
        self._mempool = []           # [(tx_hash, call, sender)]
        self._nonce = 0
        self._anchors, self._by_head, self._receipts = [], {}, {}
        self.unreachable = False

    # -- chain access -------------------------------------------------------------------------------------------
    def _up(self):
        if self.unreachable:
            raise ChainError("node unreachable")

    def block_number(self):
        self._up()
        return self.height

    def info(self):
        self._up()
        return {"chain_id": self.chain_id, "contract": self.contract, "block_number": self.height, "kind": self.kind}

    # -- the contract -------------------------------------------------------------------------------------------
    def _exec(self, call, sender, state, number, now):
        """Apply one call to `state` or raise Revert. state = (anchors, by_head, owner, pending_owner, paused, publishers)."""
        anchors, by_head, st = state
        op, a = call
        if op == "anchor":
            root, head_block, head_hash, count = a
            if sender not in st["publishers"]:
                raise Revert("NotPublisher")
            if st["paused"]:
                raise Revert("IsPaused")
            if root == ZERO32 or head_hash == ZERO32 or head_block == 0 or count == 0:
                raise Revert("ZeroValue")
            if count > head_block:
                raise Revert("CountExceedsHead", (count, head_block))
            prev = ZERO32
            if anchors:
                last = anchors[-1]
                if head_block <= last.head_block:
                    raise Revert("NotAdvancing", (last.head_block, head_block))
                if count <= last.record_count:
                    raise Revert("CountNotAdvancing", (last.record_count, count))
                prev = last.chain_hash
            chain = keccak(bytes.fromhex(prev) + bytes.fromhex(root) + bytes.fromhex(head_hash)
                           + head_block.to_bytes(8, "big") + count.to_bytes(8, "big")).hex()
            anchors.append(AnchorRecord(len(anchors), root, head_hash, chain, head_block, count, now, number, sender))
            by_head[head_block] = len(anchors) - 1
        elif op == "setPublisher":
            if sender != st["owner"]:
                raise Revert("NotOwner")
            acct, allowed = a
            if _is_zero_address(acct):
                raise Revert("ZeroValue")
            (st["publishers"].add if allowed else st["publishers"].discard)(acct)
        elif op in ("pause", "unpause"):
            if sender != st["owner"]:
                raise Revert("NotOwner")
            st["paused"] = op == "pause"
        elif op == "transferOwnership":
            if sender != st["owner"]:
                raise Revert("NotOwner")
            if _is_zero_address(a[0]):
                raise Revert("ZeroValue")
            st["pending_owner"] = a[0]
        elif op == "acceptOwnership":
            if sender != st["pending_owner"]:
                raise Revert("NotPendingOwner")
            st["owner"], st["pending_owner"] = sender, None
        else:                                                              # pragma: no cover
            raise ValueError(op)

    def _state(self):
        return (list(self._anchors), dict(self._by_head),
                {"owner": self.owner, "pending_owner": self.pending_owner, "paused": self.paused, "publishers": set(self.publishers)})

    def _send(self, call, sender):
        self._up()
        sender = sender or self.sender
        anchors, by_head, st = state = self._state()
        self._exec(call, sender, state, self.height + 1, 0)               # dry run: a real node's gas estimation refuses here
        self._nonce += 1
        tx = "0x" + hashlib.sha256(f"{self.contract}|{self._nonce}|{call}|{sender}".encode()).hexdigest()
        self._mempool.append((tx, call, sender))
        if self.automine:
            self.mine()
        return tx

    # -- mining and failures (test controls) --------------------------------------------------------------------
    def mine(self, blocks=1):
        self._up()
        for _ in range(blocks):
            txs, self._mempool = self._mempool, []
            self.height += 1
            now = 1_700_000_000 + 12 * self.height
            self._blocks.append({"number": self.height, "txs": list(txs)})
            for tx, call, sender in txs:
                state = self._state()
                try:
                    self._exec(call, sender, state, self.height, now)
                except Revert as e:
                    self._receipts[tx] = Receipt(tx, self.height, False, e.name)
                    continue
                self._anchors, self._by_head = state[0], state[1]
                st = state[2]
                self.owner, self.pending_owner, self.paused, self.publishers = st["owner"], st["pending_owner"], st["paused"], st["publishers"]
                self._receipts[tx] = Receipt(tx, self.height, True, None)

    def drop_pending(self):
        """The mempool forgets everything (a node restart, a replaced or expired transaction)."""
        dropped, self._mempool = self._mempool, []
        return [t for t, _, _ in dropped]

    def reorg(self, depth, keep_txs=False):
        """Remove the last `depth` blocks; their transactions are lost (or go back to the mempool with keep_txs)."""
        keep = self._blocks[:max(0, len(self._blocks) - depth)]
        gone = self._blocks[len(keep):]
        self._anchors, self._by_head, self._receipts = [], {}, {}
        self.owner, self.pending_owner, self.paused, self.publishers = self._owner0, None, False, {self._owner0}
        self._blocks, self.height = [], 0
        for blk in keep:
            self._mempool = list(blk["txs"])
            self.mine()
        self._mempool = [t for blk in gone for t in blk["txs"]] if keep_txs else []
        return [t[0] for blk in gone for t in blk["txs"]]

    # -- writes -------------------------------------------------------------------------------------------------
    def submit(self, root, head_block, head_hash, record_count, sender=None):
        return self._send(("anchor", (_hex32(root), int(head_block), _hex32(head_hash), int(record_count))), sender)

    def set_publisher(self, account, allowed, sender=None):
        return self._send(("setPublisher", (account, bool(allowed))), sender)

    def pause(self, sender=None):
        return self._send(("pause", ()), sender)

    def unpause(self, sender=None):
        return self._send(("unpause", ()), sender)

    def transfer_ownership(self, to, sender=None):
        return self._send(("transferOwnership", (to,)), sender)

    def accept_ownership(self, sender=None):
        return self._send(("acceptOwnership", ()), sender)

    # -- reads --------------------------------------------------------------------------------------------------
    def receipt(self, tx_hash):
        self._up()
        return self._receipts.get(tx_hash)

    def count(self):
        self._up()
        return len(self._anchors)

    def get(self, index):
        self._up()
        if not 0 <= index < len(self._anchors):
            raise Revert("NoSuchAnchor", (index,))
        return self._anchors[index]

    def latest(self):
        self._up()
        if not self._anchors:
            raise Revert("NoSuchAnchor", (0,))
        return self._anchors[-1]

    def find_head(self, head_block):
        self._up()
        i = self._by_head.get(int(head_block))
        return None if i is None else self._anchors[i]

    def verify(self, root, head_block, head_hash):
        a = self.find_head(head_block)
        if a is None:
            return (False, 0)
        return (a.root == _hex32(root) and a.head_hash == _hex32(head_hash), a.index)

    def chain_hash(self):
        self._up()
        return self._anchors[-1].chain_hash if self._anchors else ZERO32


# ------------------------------------------------------------------------------------------------ the real contract
class Web3Backend:
    """CarbonXAnchor on any EVM JSON-RPC node. Needs `web3` (requirements-chain.txt).

    Sign with `private_key` (public networks, keys never leave this process) or leave it out and name a `sender`
    that the node has unlocked (local dev nodes such as ganache/anvil/hardhat)."""
    kind = "web3"

    def __init__(self, rpc_url, contract, private_key=None, sender=None, timeout=15, artifact=None, w3=None):
        try:
            from web3 import Web3
        except ImportError as e:
            raise ChainError("the web3 package is not installed: pip install -r requirements-chain.txt") from e
        self._Web3 = Web3
        self.w3 = w3 or Web3(Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": timeout}))
        self.art = artifact or load_artifact()
        self.contract = Web3.to_checksum_address(contract)
        self._c = self.w3.eth.contract(address=self.contract, abi=self.art["abi"])
        self._pk = private_key
        if private_key:
            from eth_account import Account
            self.sender = Account.from_key(private_key).address
        else:
            self.sender = Web3.to_checksum_address(sender) if sender else None
        self._errors = {}
        for item in self.art["abi"]:
            if item.get("type") == "error":
                sig = f"{item['name']}({','.join(i['type'] for i in item['inputs'])})"
                self._errors[keccak(sig.encode())[:4].hex()] = (item["name"], [i["type"] for i in item["inputs"]])
        self._chain_id = None

    @classmethod
    def deploy(cls, rpc_url, private_key=None, sender=None, timeout=15, artifact=None, w3=None):
        """Deploy a fresh CarbonXAnchor and return a backend bound to it (the deployer becomes owner and publisher)."""
        try:
            from web3 import Web3
        except ImportError as e:
            raise ChainError("the web3 package is not installed: pip install -r requirements-chain.txt") from e
        w3 = w3 or Web3(Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": timeout}))
        art = artifact or load_artifact()
        factory = w3.eth.contract(abi=art["abi"], bytecode=art["bytecode"])
        try:
            if private_key:
                from eth_account import Account
                acct = Account.from_key(private_key)
                tx = factory.constructor().build_transaction({"from": acct.address, "nonce": w3.eth.get_transaction_count(acct.address, "pending"), "chainId": w3.eth.chain_id})
                h = w3.eth.send_raw_transaction(_raw(acct.sign_transaction(tx)))
            else:
                h = factory.constructor().transact({"from": Web3.to_checksum_address(sender) if sender else w3.eth.accounts[0]})
            rc = w3.eth.wait_for_transaction_receipt(h, timeout=120)
        except Exception as e:                                             # noqa: BLE001
            raise ChainError(f"deployment failed: {type(e).__name__}: {str(e)[:200]}") from e
        if not rc.status:
            raise ChainError("deployment transaction reverted")
        return cls(rpc_url, rc.contractAddress, private_key=private_key, sender=sender, timeout=timeout, artifact=art, w3=w3)

    # -- plumbing -----------------------------------------------------------------------------------------------
    def _decode(self, exc):
        data = getattr(exc, "data", None)
        if not isinstance(data, str):
            data = next((a for a in getattr(exc, "args", ()) if isinstance(a, str) and a.startswith("0x")), None)
        if not data or len(data) < 10:
            return None
        known = self._errors.get(data[2:10].lower())
        if known is None:
            return Revert("UnknownError", (data[:10],))
        name, types = known
        args = ()
        if types:
            from eth_abi import decode
            try:
                args = tuple(decode(types, bytes.fromhex(data[10:])))
            except Exception:                                              # noqa: BLE001
                args = ()
        return Revert(name, args)

    def _wrap(self, fn):
        try:
            return fn()
        except ChainError:
            raise
        except Exception as e:                                             # noqa: BLE001
            r = self._decode(e)
            if r is not None:
                raise r from None
            raise ChainError(f"{type(e).__name__}: {str(e)[:200]}") from e

    def _send(self, fn, sender=None):
        sender = self._Web3.to_checksum_address(sender) if sender else self.sender
        if sender is None:
            raise ChainError("no sender configured")

        def go():
            fn.call({"from": sender})                                      # dry run: surfaces the contract's own error by name
            if self._pk and sender == self.sender:
                from eth_account import Account
                tx = fn.build_transaction({"from": sender, "nonce": self.w3.eth.get_transaction_count(sender, "pending"), "chainId": self.w3.eth.chain_id})
                return "0x" + self.w3.eth.send_raw_transaction(_raw(Account.from_key(self._pk).sign_transaction(tx))).hex().removeprefix("0x")
            return "0x" + fn.transact({"from": sender}).hex().removeprefix("0x")
        return self._wrap(go)

    @staticmethod
    def _rec(i, t):
        return AnchorRecord(i, t[0].hex(), t[1].hex(), t[2].hex(), int(t[3]), int(t[4]), int(t[5]), int(t[6]), t[7])

    # -- chain access -------------------------------------------------------------------------------------------
    @property
    def chain_id(self):
        if self._chain_id is None:
            self._chain_id = self._wrap(lambda: int(self.w3.eth.chain_id))
        return self._chain_id

    def block_number(self):
        return self._wrap(lambda: int(self.w3.eth.block_number))

    def info(self):
        return {"chain_id": self.chain_id, "contract": self.contract, "block_number": self.block_number(), "kind": self.kind}

    # -- writes -------------------------------------------------------------------------------------------------
    def submit(self, root, head_block, head_hash, record_count, sender=None):
        return self._send(self._c.functions.anchor(bytes.fromhex(_hex32(root)), int(head_block), bytes.fromhex(_hex32(head_hash)), int(record_count)), sender)

    def set_publisher(self, account, allowed, sender=None):
        return self._send(self._c.functions.setPublisher(self._Web3.to_checksum_address(account), bool(allowed)), sender)

    def pause(self, sender=None):
        return self._send(self._c.functions.pause(), sender)

    def unpause(self, sender=None):
        return self._send(self._c.functions.unpause(), sender)

    def transfer_ownership(self, to, sender=None):
        return self._send(self._c.functions.transferOwnership(self._Web3.to_checksum_address(to)), sender)

    def accept_ownership(self, sender=None):
        return self._send(self._c.functions.acceptOwnership(), sender)

    # -- reads --------------------------------------------------------------------------------------------------
    def receipt(self, tx_hash):
        def go():
            try:
                r = self.w3.eth.get_transaction_receipt(tx_hash)
            except Exception as e:                                         # noqa: BLE001
                if type(e).__name__ in ("TransactionNotFound",):
                    return None
                raise
            return Receipt(tx_hash, int(r["blockNumber"]), bool(r["status"]), None if r["status"] else "reverted")
        return self._wrap(go)

    def count(self):
        return self._wrap(lambda: int(self._c.functions.count().call()))

    def get(self, index):
        return self._wrap(lambda: self._rec(int(index), self._c.functions.get(int(index)).call()))

    def latest(self):
        return self._wrap(lambda: self._rec(self.count() - 1, self._c.functions.latest().call()))

    def find_head(self, head_block):
        found, idx = self._wrap(lambda: self._c.functions.indexOfHead(int(head_block)).call())
        return self.get(int(idx)) if found else None

    def verify(self, root, head_block, head_hash):
        r, h, n = bytes.fromhex(_hex32(root)), bytes.fromhex(_hex32(head_hash)), int(head_block)
        ok, idx = self._wrap(lambda: self._c.functions.verify(r, n, h).call())
        return (bool(ok), int(idx))

    def chain_hash(self):
        return self._wrap(lambda: self._c.functions.chainHash().call().hex())

    # -- administration views (used by the conformance tests and the status page) --------------------------------
    def owner(self):
        return self._wrap(lambda: self._c.functions.owner().call())

    def paused(self):
        return self._wrap(lambda: bool(self._c.functions.paused().call()))

    def is_publisher(self, account):
        return self._wrap(lambda: bool(self._c.functions.publishers(self._Web3.to_checksum_address(account)).call()))
