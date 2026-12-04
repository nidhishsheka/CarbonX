import hashlib
from app import dialect
import json
import os
import socket
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import bootstrap  # noqa: E402

from app import create_app  # noqa: E402
from app.auth import verify_password  # noqa: E402
from app.db import connect  # noqa: E402
from app.services import ledger  # noqa: E402
from app.services import trading as T  # noqa: E402

PW = "a-long-admin-password"


def count(path, table):
    c = dialect.connect(path)
    try:
        return c.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        c.close()


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# ------------------------------------------------------------------ bootstrap
def test_empty_mode_creates_schema_reference_data_and_an_admin_only(tmp_path):
    db = str(tmp_path / "data" / "nested" / "cc.db")                     # parent directories are created
    assert bootstrap.ensure_database(db, "empty", admin_password=PW) == "empty"
    assert count(db, "Establishment") == 0 and count(db, "Credit_Transaction") == 0
    assert count(db, "Emission_Source") > 0 and count(db, "Reduction_Policy") > 0
    conn = connect(db)
    admin = conn.execute("SELECT * FROM App_User").fetchall()
    assert len(admin) == 1 and admin[0]["role"] == "admin" and verify_password(admin[0], PW)
    assert ledger.verify_chain(conn)["ok"]
    create_app({"DATABASE": db, "TESTING": True})                        # and the app boots on it


def test_demo_and_sim_modes(tmp_path):
    demo = str(tmp_path / "demo.db")
    assert bootstrap.ensure_database(demo, "demo", admin_password=PW) == "demo" and count(demo, "Establishment") == 28
    sim = str(tmp_path / "sim.db")
    assert bootstrap.ensure_database(sim, "sim", admin_password=PW, sim_days=20) == "sim"
    assert count(sim, "Market_History") >= 20 and count(sim, "Trade_Block") == count(sim, "Credit_Transaction")


def test_an_existing_database_is_never_touched(tmp_path):
    db = str(tmp_path / "cc.db")
    bootstrap.ensure_database(db, "demo", admin_password=PW)
    before = sha(db)
    assert bootstrap.ensure_database(db, "sim", admin_password=PW) == "existing"       # even if the mode differs
    assert sha(db) == before


def test_a_zero_byte_placeholder_is_replaced(tmp_path):
    db = tmp_path / "cc.db"
    db.write_bytes(b"")
    assert bootstrap.ensure_database(str(db), "empty", admin_password=PW) == "empty" and count(str(db), "Emission_Source") > 0


def test_bad_configuration_is_rejected_and_creates_nothing(tmp_path):
    db = str(tmp_path / "cc.db")
    with pytest.raises(SystemExit, match="at least 12"):
        bootstrap.ensure_database(db, "empty", admin_password="short")
    with pytest.raises(SystemExit, match="CARBONX_SEED"):
        bootstrap.ensure_database(db, "production", admin_password=PW)
    assert not os.path.exists(db)


def test_generated_admin_password_is_printed_once_and_works(tmp_path, capsys):
    db = str(tmp_path / "cc.db")
    bootstrap.ensure_database(db, "empty")
    out = capsys.readouterr().out
    assert "generated admin password" in out
    pw = out.split("(shown once): ")[1].split()[0]
    conn = connect(db)
    assert verify_password(conn.execute("SELECT * FROM App_User").fetchone(), pw)
    bootstrap.ensure_database(db, "empty")                               # second boot: nothing printed
    assert "password" not in capsys.readouterr().out


def test_supplied_password_is_never_printed(tmp_path, capsys):
    bootstrap.ensure_database(str(tmp_path / "cc.db"), "empty", admin_password=PW)
    assert PW not in capsys.readouterr().out


# ------------------------------------------------------------------ the production start script, for real
def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(url, seconds=60):
    end = time.time() + seconds
    while time.time() < end:
        try:
            return urllib.request.urlopen(url, timeout=2)
        except (urllib.error.URLError, ConnectionError, OSError):
            time.sleep(0.5)
    raise AssertionError(f"{url} never came up")


@pytest.fixture
def server(tmp_path):
    port = free_port()
    env = {**os.environ, "SECRET_KEY": "test-secret-key", "CARBONX_DB": str(tmp_path / "cc.db"), "PORT": str(port),
           "CARBONX_SEED": "demo", "ADMIN_PASSWORD": PW, "CARBONX_HTTPS": "1", "CARBONX_BEHIND_PROXY": "1",
           "CARBONX_DEMO": "1", "WEB_CONCURRENCY": "1"}
    proc = subprocess.Popen(["sh", "scripts/start.sh"], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        wait_for(f"http://127.0.0.1:{port}/healthz")
        yield f"http://127.0.0.1:{port}", env
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


@pytest.mark.sqlite_only
def test_start_script_boots_gunicorn_with_a_seeded_database(server):
    base, env = server
    r = urllib.request.urlopen(base + "/healthz")
    assert r.status == 200 and json.load(r) == {"status": "ok"}
    page = urllib.request.urlopen(base + "/login")
    assert page.status == 200 and b"simulated data" in page.read()                  # demo banner
    h = page.headers
    assert h["X-Frame-Options"] == "DENY" and "Strict-Transport-Security" in h
    assert h["Server"].lower().startswith("gunicorn")
    assert count(env["CARBONX_DB"], "Establishment") == 28


def test_protected_pages_redirect_to_login_over_the_real_server(server):
    base, _ = server

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    opener = urllib.request.build_opener(NoRedirect)
    with pytest.raises(urllib.error.HTTPError) as e:
        opener.open(base + "/trade")
    assert e.value.code == 302 and "/login" in e.value.headers["Location"]


def test_start_script_refuses_to_run_without_a_secret_key(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "SECRET_KEY"}
    env.update(CARBONX_DB=str(tmp_path / "cc.db"), PORT=str(free_port()))
    p = subprocess.run(["sh", "scripts/start.sh"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=30)
    assert p.returncode != 0 and "SECRET_KEY must be set" in p.stderr
    assert not (tmp_path / "cc.db").exists()


# ------------------------------------------------------------------ backup
@pytest.fixture
def live_db(tmp_path):
    db = str(tmp_path / "cc.db")
    bootstrap.ensure_database(db, "demo", admin_password=PW)
    create_app({"DATABASE": db, "TESTING": True})                         # switches it to WAL like a running app
    conn = connect(db)
    from tests.walletfx import set_balance
    conn.execute("UPDATE Credit_Wallet SET reserved_credit = 0"); conn.commit()
    set_balance(conn, [1, 2], 50)
    lid = T.create_listing(conn, 1, 5, 99.0)["id"]
    T.buy_from_listing(conn, lid, 2, 2)
    conn.close()
    return db


def run_backup(*args):
    return subprocess.run([sys.executable, "data/backup.py", *args], cwd=ROOT, capture_output=True, text=True, timeout=60)


@pytest.mark.sqlite_only
def test_backup_is_a_faithful_verified_copy_and_reports_the_ledger_head(live_db, tmp_path):
    out = str(tmp_path / "snap" / "backup.db")
    p = run_backup("--db", live_db, "--out", out)
    assert p.returncode == 0, p.stderr
    src_conn, dst_conn = connect(live_db), connect(out)
    head = ledger.verify_chain(src_conn)["head"]
    assert head in p.stdout and "integrity check : ok" in p.stdout
    for table in ("Credit_Transaction", "Trade_Block", "Credit_Wallet", "Establishment", "App_User"):
        assert count(live_db, table) == count(out, table)
    assert ledger.verify_chain(dst_conn)["head"] == head


@pytest.mark.sqlite_only
def test_backup_never_silently_overwrites(live_db, tmp_path):
    out = str(tmp_path / "b.db")
    assert run_backup("--db", live_db, "--out", out).returncode == 0
    again = run_backup("--db", live_db, "--out", out)
    assert again.returncode != 0 and "already exists" in again.stderr
    assert run_backup("--db", live_db, "--out", out, "--force").returncode == 0


def test_backup_rejects_a_missing_source(tmp_path):
    p = run_backup("--db", str(tmp_path / "nope.db"), "--out", str(tmp_path / "x.db"))
    assert p.returncode != 0 and "does not exist" in p.stderr


@pytest.mark.sqlite_only
def test_backup_of_a_tampered_database_fails_loudly(live_db, tmp_path):
    c = dialect.connect(live_db)
    c.execute("DROP TRIGGER credit_tx_locked_update")
    c.execute("UPDATE Credit_Transaction SET price_per_credit = 1 WHERE transaction_id = (SELECT MAX(transaction_id) FROM Credit_Transaction)")
    c.commit(); c.close()
    p = run_backup("--db", live_db, "--out", str(tmp_path / "t.db"))
    assert p.returncode == 1 and "PROBLEMS" in p.stdout and "price_per_credit" in p.stdout


@pytest.mark.sqlite_only
def test_backup_while_the_database_is_being_written(live_db, tmp_path):
    """The online backup API must give a consistent copy even with a writer holding the database."""
    writer = connect(live_db)
    writer.execute("BEGIN IMMEDIATE")
    writer.execute("UPDATE Credit_Wallet SET available_credit = available_credit WHERE est_id = 1")
    try:
        p = run_backup("--db", live_db, "--out", str(tmp_path / "mid.db"))
    finally:
        writer.rollback(); writer.close()
    assert p.returncode == 0 and "integrity check : ok" in p.stdout
