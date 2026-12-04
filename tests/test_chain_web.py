"""Anchoring endpoints and page, end to end through HTTP (simulated chain)."""
import sqlite3
from app import dialect

import pytest

from app import create_app
from app.chain import anchoring as AN_mod
from app.chain.backend import SimBackend
from app.db import connect
from tests.chain_helpers import grow, rewrite_history
from tests.test_platform_gateway import H, login_client


@pytest.fixture
def env(db_path, make_user, two_sellers):
    chain = SimBackend()
    app = create_app({"DATABASE": db_path, "TESTING": True, "CSRF_ENABLED": False, "INLINE_EVENTS": True, "CHAIN_BACKEND": chain,
                      "ANCHOR_CONFIRMATIONS": 1, "ANCHOR_MIN_BLOCKS": 5})
    a, b = two_sellers
    make_user("alice", est_id=a)
    make_user("bob", est_id=b)
    third = dialect.connect(db_path).execute("SELECT est_id FROM Establishment WHERE est_id NOT IN (?, ?) LIMIT 1", (a, b)).fetchone()[0]
    make_user("carol", est_id=third)
    conn = connect(db_path)
    grow(conn, 6, a, b)                                                    # 10 demo blocks + 6
    conn.close()
    return {"app": app, "chain": chain, "path": db_path, "a": a, "b": b, "c": third}


def admin(env):
    return login_client(env["app"], "admin", "admin-pass-123")


def anchor(env, force=True):
    return admin(env).post("/api/v1/anchors/run", json={"force": force}).get_json()


# ------------------------------------------------------------------------------------------------ not configured / not reachable
def test_everything_says_404_when_no_chain_is_configured(db_path, make_user):
    app = create_app({"DATABASE": db_path, "TESTING": True, "CSRF_ENABLED": False, "CHAIN_RPC_URL": None, "CHAIN_CONTRACT": None})
    c = login_client(app, "admin", "admin-pass-123")
    for path in ("/api/v1/anchors/status", "/api/v1/anchors", "/api/v1/anchors/proof?block_id=1", "/api/v1/anchors/verify"):
        r = c.get(path)
        assert r.status_code == 404 and "not configured" in r.get_json()["error"], path
    assert c.post("/api/v1/anchors/run", json={}).status_code == 404 and c.post("/api/v1/anchors/check", json={}).status_code == 404
    assert "not switched on" in c.get("/anchors").get_data(as_text=True)


def test_unreachable_node_is_a_502_or_a_status_flag_never_a_crash(env):
    anchor(env)
    c = admin(env)
    proof = c.get("/api/v1/anchors/proof?block_id=3").get_json()
    env["chain"].unreachable = True
    assert c.get("/api/v1/anchors/status").get_json()["reachable"] is False
    assert c.get("/api/v1/anchors").status_code == 502 and c.get("/api/v1/anchors/verify").status_code == 502
    assert c.get("/api/v1/anchors/proof?block_id=3").status_code == 502
    assert c.post("/api/v1/anchors/check", json=proof).status_code == 502
    page = c.get("/anchors")
    assert page.status_code == 200 and "cannot be reached" in page.get_data(as_text=True)
    assert c.post("/anchors/run").status_code == 302
    env["chain"].unreachable = False
    assert c.get("/api/v1/anchors/status").get_json()["reachable"] is True


# ------------------------------------------------------------------------------------------------ run, status, list, verify
def test_run_status_list_roundtrip(env):
    c = admin(env)
    st = c.get("/api/v1/anchors/status").get_json()
    assert (st["ledger_head"], st["anchors"], st["unanchored_blocks"], st["kind"]) == (16, 0, 16, "sim")
    out = c.post("/api/v1/anchors/run", json={"force": True}).get_json()
    assert out["anchor"]["action"] == "anchored" and out["anchor"]["head_block"] == 16 and out["anchor"]["status"] == "confirmed" and out["announced"] == 1
    assert c.post("/api/v1/anchors/run", json={"force": True}).get_json()["anchor"]["action"] == "skip"
    lst = c.get("/api/v1/anchors").get_json()["anchors"]
    assert len(lst) == 1 and lst[0]["head_block"] == 16 and lst[0]["status"] == "confirmed" and lst[0]["root"]
    st = c.get("/api/v1/anchors/status").get_json()
    assert (st["confirmed"], st["unanchored_blocks"], st["last_anchored_block"]) == (1, 0, 16)


def test_run_respects_thresholds_unless_forced(env):
    c = admin(env)
    cfg = env["app"].config
    cfg["ANCHOR_MIN_BLOCKS"] = 50
    assert c.post("/api/v1/anchors/run", json={}).get_json()["anchor"]["action"] == "skip"
    assert c.post("/api/v1/anchors/run").get_json()["anchor"]["action"] == "skip"                    # no body at all
    assert c.post("/api/v1/anchors/run", json={"force": True}).get_json()["anchor"]["action"] == "anchored"


def test_run_and_verify_are_administrator_only(env):
    alice = login_client(env["app"], "alice")
    assert alice.post("/api/v1/anchors/run", json={"force": True}).status_code == 403 and alice.get("/api/v1/anchors/verify").status_code == 403
    assert env["chain"].count() == 0
    k = admin(env).post("/api/v1/keys", json={"name": "ro", "scopes": ["read"]}).get_json()["key"]
    assert env["app"].test_client().get("/api/v1/anchors/verify", headers=H(k)).status_code == 403        # key lacks the admin scope
    k2 = admin(env).post("/api/v1/keys", json={"name": "ad", "scopes": ["read", "write", "admin"]}).get_json()["key"]
    assert env["app"].test_client().get("/api/v1/anchors/verify", headers=H(k2)).get_json()["verdict"] == "no_anchors"
    assert env["app"].test_client().post("/api/v1/anchors/run", json={"force": True}, headers=H(k2)).get_json()["anchor"]["action"] == "anchored"


def test_unauthenticated_callers_get_401(env):
    c = env["app"].test_client()
    for path in ("/api/v1/anchors/status", "/api/v1/anchors", "/api/v1/anchors/proof?block_id=1", "/api/v1/anchors/verify"):
        assert c.get(path).status_code == 401, path
    assert c.post("/api/v1/anchors/run", json={}).status_code == 401 and c.post("/api/v1/anchors/check", json={}).status_code == 401
    assert c.get("/anchors").status_code == 302


def test_verify_endpoint_names_the_tampered_range(env):
    anchor(env)
    conn = connect(env["path"])
    grow(conn, 6, env["a"], env["b"])
    anchor(env)                                                                                      # anchors at 16 and 22
    assert admin(env).get("/api/v1/anchors/verify").get_json()["verdict"] == "ok"
    rewrite_history(conn, 19)
    conn.close()
    v = admin(env).get("/api/v1/anchors/verify").get_json()
    assert v["verdict"] == "tampered" and v["tamper_window"] == [16, 22] and [a["ok"] for a in v["anchors"]] == [True, False]
    latest = admin(env).get("/api/v1/anchors/verify?latest=1").get_json()
    assert len(latest["anchors"]) == 1 and latest["tamper_window"] == [0, 22]
    assert len(admin(env).get("/api/v1/anchors/verify?latest=0").get_json()["anchors"]) == 2


# ------------------------------------------------------------------------------------------------ proofs and tenancy
def last_block_of(env, est):
    conn = connect(env["path"])
    r = conn.execute("SELECT MAX(b.block_id) FROM Trade_Block b JOIN Credit_Transaction t ON t.transaction_id = b.transaction_id WHERE t.seller_est_id = ? OR t.buyer_est_id = ?", (est, est)).fetchone()[0]
    conn.close()
    return r


def test_proof_requires_an_anchor_that_covers_the_block(env):
    alice = login_client(env["app"], "alice")
    blk = last_block_of(env, env["a"])
    r = alice.get(f"/api/v1/anchors/proof?block_id={blk}")
    assert r.status_code == 404 and "not covered" in r.get_json()["error"] and r.get_json()["last_anchored_block"] == 0
    anchor(env)
    p = alice.get(f"/api/v1/anchors/proof?block_id={blk}").get_json()
    assert p["valid"] is True and p["block_id"] == blk and p["anchor"]["head_block"] == 16 and p["anchor"]["chain_index"] == 0 and p["path"]


def test_a_company_gets_proofs_only_for_its_own_trades(env):
    anchor(env)
    carol, alice, adm = login_client(env["app"], "carol"), login_client(env["app"], "alice"), admin(env)
    blk = last_block_of(env, env["a"])
    assert carol.get(f"/api/v1/anchors/proof?block_id={blk}").status_code == 404                     # a proof contains the trade: same visibility as the trade
    assert alice.get(f"/api/v1/anchors/proof?block_id={blk}").status_code == 200
    assert login_client(env["app"], "bob").get(f"/api/v1/anchors/proof?block_id={blk}").status_code == 200       # the counterparty may also see it
    assert adm.get(f"/api/v1/anchors/proof?block_id={blk}").status_code == 200
    assert alice.get("/api/v1/anchors/proof?block_id=1").status_code == 404                          # a demo-data block between other parties
    assert adm.get("/api/v1/anchors/proof?block_id=1").status_code == 200


def test_the_404_for_foreign_and_missing_blocks_is_identical(env):
    anchor(env)
    carol = login_client(env["app"], "carol")
    blk = last_block_of(env, env["a"])
    assert carol.get(f"/api/v1/anchors/proof?block_id={blk}").get_json() == carol.get("/api/v1/anchors/proof?block_id=99999").get_json()


@pytest.mark.parametrize("q", ["", "block_id=", "block_id=abc", "block_id=1.5", "block_id=-1"])
def test_bad_block_ids(env, q):
    anchor(env)
    r = admin(env).get(f"/api/v1/anchors/proof?{q}")
    assert r.status_code in (400, 404)


def test_proof_check_endpoint(env):
    anchor(env)
    c = login_client(env["app"], "alice")
    blk = last_block_of(env, env["a"])
    p = c.get(f"/api/v1/anchors/proof?block_id={blk}").get_json()
    assert c.post("/api/v1/anchors/check", json=p).get_json() == {"valid": True}
    assert c.post("/api/v1/anchors/check", json=dict(p, record=p["record"][:-1] + "0")).get_json() == {"valid": False}
    assert c.post("/api/v1/anchors/check", json={"record": 1}).get_json() == {"valid": False}
    assert c.post("/api/v1/anchors/check", data="not json", content_type="application/json").status_code == 400
    assert c.post("/api/v1/anchors/check", json=[1, 2]).status_code == 400


def test_proof_stays_valid_after_the_ledger_grows(env):
    anchor(env)
    alice = login_client(env["app"], "alice")
    blk = last_block_of(env, env["a"])
    before = alice.get(f"/api/v1/anchors/proof?block_id={blk}").get_json()
    conn = connect(env["path"])
    grow(conn, 5, env["a"], env["b"])
    conn.close()
    after = alice.get(f"/api/v1/anchors/proof?block_id={blk}").get_json()
    assert after["root"] == before["root"] and after["path"] == before["path"] and after["valid"] is True      # still pinned by the earliest covering anchor


def test_status_and_list_visible_to_companies_with_a_read_key(env):
    anchor(env)
    k = login_client(env["app"], "alice").post("/api/v1/keys", json={"name": "r", "scopes": ["read"]}).get_json()["key"]
    c = env["app"].test_client()
    assert c.get("/api/v1/anchors/status", headers=H(k)).get_json()["confirmed"] == 1
    assert len(c.get("/api/v1/anchors", headers=H(k)).get_json()["anchors"]) == 1
    assert c.get("/api/v1/anchors?limit=x", headers=H(k)).status_code == 400


# ------------------------------------------------------------------------------------------------ page
def test_page_for_admin_and_company(env):
    anchor(env)
    html = admin(env).get("/anchors").get_data(as_text=True)
    assert "Ledger anchors" in html and "Verify database against chain" in html and "Anchor now" in html and "0xsimulatedcontract" in html and "1 - 16" in html
    co = login_client(env["app"], "alice").get("/anchors").get_data(as_text=True)
    assert "Ledger anchors" in co and "0xsimulatedcontract" in co and "Verify database against chain" not in co and "Anchor now" not in co and "Prove one block" in co


def test_page_buttons_run_and_verify(env):
    c = admin(env)
    r = c.post("/anchors/run", data={"force": "1"}, follow_redirects=True)
    assert "Anchoring: anchored" in r.get_data(as_text=True) and env["chain"].count() == 1
    r = c.post("/anchors/run", follow_redirects=True)
    assert "Anchoring: skip" in r.get_data(as_text=True)
    ok = c.post("/anchors/verify").get_data(as_text=True)
    assert "Verification: ok" in ok and "nothing pinned has been altered" in ok
    conn = connect(env["path"])
    rewrite_history(conn, 7)
    conn.close()
    bad = c.post("/anchors/verify").get_data(as_text=True)
    assert "Verification: tampered" in bad and "ledger blocks 1 to 16" in bad and "no longer hashes to the anchored root" in bad


def test_page_actions_are_refused_to_companies(env):
    alice = login_client(env["app"], "alice")
    assert "Administrator access required" in alice.post("/anchors/run", follow_redirects=True).get_data(as_text=True) and env["chain"].count() == 0
    assert "Administrator access required" in alice.post("/anchors/verify", follow_redirects=True).get_data(as_text=True)


def test_csrf_is_enforced_on_the_page_actions(db_path):
    app = create_app({"DATABASE": db_path, "TESTING": True, "CHAIN_BACKEND": SimBackend(), "CSRF_ENABLED": True})
    c = app.test_client()
    page = c.get("/login").get_data(as_text=True)
    import re
    tok = re.search(r'name="csrf_token" value="([^"]+)"', page).group(1)
    c.post("/login", data={"username": "admin", "password": "admin-pass-123", "csrf_token": tok})
    assert c.post("/anchors/run", data={"force": "1"}).status_code == 400


def test_api_service_exposes_the_endpoints_but_not_the_page(db_path):
    app = create_app({"DATABASE": db_path, "TESTING": True, "CHAIN_BACKEND": SimBackend()}, service="api")
    rules = {r.rule for r in app.url_map.iter_rules()}
    assert "/api/v1/anchors/status" in rules and "/api/v1/anchors/proof" in rules and "/anchors" not in rules and "/anchors/run" not in rules


def test_nav_has_an_anchors_link(env):
    assert 'href="/anchors"' in admin(env).get("/ledger").get_data(as_text=True)


# ------------------------------------------------------------------------------------------------ added after mutation testing
def boom(*a, **k):
    from app.chain.backend import ChainError
    raise ChainError("cannot construct the backend")


def test_a_chain_that_cannot_even_be_constructed_is_a_502_and_a_page_notice(env, monkeypatch):
    monkeypatch.setattr(AN_mod, "backend_from_config", boom)
    c = admin(env)
    for path in ("/api/v1/anchors/status", "/api/v1/anchors", "/api/v1/anchors/proof?block_id=1", "/api/v1/anchors/verify"):
        r = c.get(path)
        assert r.status_code == 502 and "cannot construct the backend" in r.get_json()["error"], path
    assert c.post("/api/v1/anchors/run", json={}).status_code == 502
    assert "cannot construct the backend" in c.get("/anchors").get_data(as_text=True)
    assert "Chain unavailable: cannot construct the backend" in c.post("/anchors/run", follow_redirects=True).get_data(as_text=True)
    assert "Chain unavailable: cannot construct the backend" in c.post("/anchors/verify", follow_redirects=True).get_data(as_text=True)


def test_page_actions_say_so_when_nothing_is_configured(db_path):
    app = create_app({"DATABASE": db_path, "TESTING": True, "CSRF_ENABLED": False, "CHAIN_RPC_URL": None, "CHAIN_CONTRACT": None})
    c = login_client(app, "admin", "admin-pass-123")
    assert "Ledger anchoring is not configured" in c.post("/anchors/run", follow_redirects=True).get_data(as_text=True)
    assert "Ledger anchoring is not configured" in c.post("/anchors/verify", follow_redirects=True).get_data(as_text=True)


def test_page_force_button_differs_from_the_plain_one(env):
    env["app"].config["ANCHOR_MIN_BLOCKS"] = 50
    c = admin(env)
    assert "Anchoring: skip - only 16 new blocks" in c.post("/anchors/run", follow_redirects=True).get_data(as_text=True) and env["chain"].count() == 0
    assert "Anchoring: anchored (blocks 1-16" in c.post("/anchors/run", data={"force": "1"}, follow_redirects=True).get_data(as_text=True) and env["chain"].count() == 1
    assert "Anchoring: anchored" not in c.post("/anchors/run", data={"force": "0"}, follow_redirects=True).get_data(as_text=True)


def test_list_hides_empty_error_fields_and_shows_real_ones(env):
    anchor(env)
    c = admin(env)
    assert "error" not in c.get("/api/v1/anchors").get_json()["anchors"][0]
    conn = connect(env["path"])
    conn.execute("UPDATE Chain_Anchor SET status = 'failed', error = 'the contract refused it: IsPaused'")
    conn.commit()
    conn.close()
    assert c.get("/api/v1/anchors").get_json()["anchors"][0]["error"] == "the contract refused it: IsPaused"


def test_a_company_account_without_an_establishment_sees_no_proofs(env, make_user):
    anchor(env)
    make_user("nobody")
    assert login_client(env["app"], "nobody").get("/api/v1/anchors/proof?block_id=12").status_code == 404


def test_list_limit_parameter(env):
    anchor(env)
    c = admin(env)
    assert len(c.get("/api/v1/anchors?limit=1").get_json()["anchors"]) == 1 and len(c.get("/api/v1/anchors?limit=0").get_json()["anchors"]) == 1
    assert c.get("/api/v1/anchors?limit=2.5").status_code == 400


def test_page_lists_failed_and_orphaned_rows_with_their_reason(env):
    anchor(env)
    conn = connect(env["path"])
    conn.execute("UPDATE Chain_Anchor SET status = 'orphaned', error = 'removed by a chain reorganisation'")
    conn.commit()
    conn.close()
    html = admin(env).get("/anchors").get_data(as_text=True)
    assert "orphaned" in html and "removed by a chain reorganisation" in html and "1 need attention" in html
