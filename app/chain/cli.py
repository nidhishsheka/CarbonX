"""Operator tool:  python -m app.chain <command>

  deploy      --rpc URL [--sender 0x..]        deploy CarbonXAnchor (key from CARBONX_CHAIN_PRIVATE_KEY, or an unlocked --sender on a dev node)
  status      --db cc.db                      what is anchored, what is pending
  anchor      --db cc.db [--force]            run one anchoring cycle now
  verify      --db cc.db                      compare the database with the chain; names the block range of any change
  proof       --db cc.db --block N [--out f]  inclusion proof for one ledger block (JSON), checked against the chain
  check-proof FILE                            check a proof someone gave you (needs only the chain, not the database)
  demo        --db cc.db                      watch a rewritten history get caught (simulated chain, copy of the database)

The chain comes from CARBONX_CHAIN_RPC and CARBONX_CHAIN_CONTRACT (or --rpc / --contract); use `--sim` for a simulated chain.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from app.chain import anchoring, cycle, demo                               # noqa: E402
from app.chain.backend import ChainError, SimBackend, Web3Backend           # noqa: E402
from app import dialect                                                       # noqa: E402
from app.config import Config                                              # noqa: E402
from app.db import connect, ensure_platform_schema                          # noqa: E402


def _backend(a):
    if getattr(a, "sim", False):
        return SimBackend()
    cfg = {"CHAIN_RPC_URL": a.rpc, "CHAIN_CONTRACT": a.contract}
    b = anchoring.backend_from_config(cfg)
    if b is None:
        raise SystemExit("no chain configured: set CARBONX_CHAIN_RPC and CARBONX_CHAIN_CONTRACT (or --rpc/--contract), or use --sim")
    return b


def _db(a):
    if not dialect.is_url(a.db) and not os.path.exists(a.db):
        raise SystemExit(f"database not found: {a.db}")
    conn = connect(a.db)
    ensure_platform_schema(conn)
    return conn


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m app.chain", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, db=True):
        if db:
            p.add_argument("--db", default=Config.DATABASE)
        p.add_argument("--rpc", default=os.environ.get("CARBONX_CHAIN_RPC"))
        p.add_argument("--contract", default=os.environ.get("CARBONX_CHAIN_CONTRACT"))
        p.add_argument("--sim", action="store_true", help="use a simulated in-memory chain")
        return p

    d = sub.add_parser("deploy")
    d.add_argument("--rpc", default=os.environ.get("CARBONX_CHAIN_RPC"), required=False)
    d.add_argument("--sender", default=os.environ.get("CARBONX_CHAIN_SENDER"))
    common(sub.add_parser("status"))
    p = common(sub.add_parser("anchor"))
    p.add_argument("--force", action="store_true")
    common(sub.add_parser("verify"))
    p = common(sub.add_parser("proof"))
    p.add_argument("--block", type=int, required=True)
    p.add_argument("--out")
    p = common(sub.add_parser("check-proof"), db=False)
    p.add_argument("file")
    sub.add_parser("demo").add_argument("--db", default=Config.DATABASE)
    a = ap.parse_args(argv)

    try:
        if a.cmd == "demo":
            if dialect.is_url(a.db):
                raise SystemExit("the tamper demo works on a COPY of the database file, which a PostgreSQL server cannot hand out. "
                                 "Run it on a SQLite file (python3 data/seed.py --demo --db demo.db), or on a migrated copy.")
            if not os.path.exists(a.db):
                raise SystemExit(f"database not found: {a.db}")
            return 0 if demo.run_demo(a.db) == "tampered" else 1
        if a.cmd == "deploy":
            if not a.rpc:
                raise SystemExit("--rpc (or CARBONX_CHAIN_RPC) is required")
            b = Web3Backend.deploy(a.rpc, private_key=os.environ.get("CARBONX_CHAIN_PRIVATE_KEY") or None, sender=a.sender)
            print(f"deployed CarbonXAnchor at {b.contract} (chain {b.chain_id}); owner {b.owner()}")
            print(f"export CARBONX_CHAIN_RPC={a.rpc}\nexport CARBONX_CHAIN_CONTRACT={b.contract}")
            return 0
        chain = _backend(a)
        if a.cmd == "check-proof":
            try:
                with open(a.file) as f:
                    proof = json.load(f)
            except (OSError, ValueError) as e:
                raise SystemExit(f"cannot read proof file: {e}")
            ok = anchoring.check_proof_on_chain(chain, proof)
            print("VALID: the record is under a root the chain holds for that head" if ok else "INVALID")
            return 0 if ok else 1
        conn = _db(a)
        try:
            if a.cmd == "status":
                print(json.dumps(anchoring.status(conn, chain), indent=2))
            elif a.cmd == "anchor":
                print(json.dumps(cycle.run(conn, chain, time.time(), anchoring.settings(), verify=False, force=a.force), indent=2, default=str))
            elif a.cmd == "verify":
                v = anchoring.verify(conn, chain)
                print(json.dumps(v, indent=2))
                return 0 if v["verdict"] in ("ok", "no_anchors") else 2
            elif a.cmd == "proof":
                p = anchoring.proof_for(conn, chain, a.block)
                if p is None:
                    print(f"block {a.block} is not covered by a confirmed anchor yet", file=sys.stderr)
                    return 1
                text = json.dumps(p, indent=2)
                if a.out:
                    with open(a.out, "w") as f:
                        f.write(text)
                    print(f"wrote {a.out} (valid against the chain: {p['valid']})")
                else:
                    print(text)
                return 0 if p["valid"] else 2
        finally:
            conn.close()
    except ChainError as e:
        print(f"chain error: {e}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
