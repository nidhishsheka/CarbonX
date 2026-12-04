import os
from app import dialect
import re
import sqlite3
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "data"))

import seed  # noqa: E402

# CARBONX_TEST_PG=postgresql://user@host:port/postgres runs the whole suite on PostgreSQL (see tests/pgvirtual.py)
_PG_ADMIN = os.environ.get("CARBONX_TEST_PG")
if _PG_ADMIN:
    from tests import pgvirtual  # noqa: E402
    VIRTUAL = pgvirtual.install(_PG_ADMIN)
else:
    VIRTUAL = None

from app import create_app  # noqa: E402
from app.auth import create_user  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "sqlite_only: the subject is the SQLite file itself (WAL, backup API, file copies); skipped on PostgreSQL")


def pytest_collection_modifyitems(config, items):
    if VIRTUAL is None:
        return
    skip = pytest.mark.skip(reason="SQLite-file behaviour; not applicable on PostgreSQL")
    for item in items:
        if "sqlite_only" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def pg_cleanup(request, tmp_path_factory):
    """PostgreSQL mode: drop the databases a test created. Databases made by module/session fixtures (a path under the shared
    base temp directory but outside this test's own tmp_path) must outlive the test that happened to trigger them."""
    if VIRTUAL is None:
        yield
        return
    base = str(tmp_path_factory.getbasetemp())
    before = set(VIRTUAL.all)
    yield
    keep = set(VIRTUAL.templates.values())

    mine = re.sub(r"\W", "_", request.node.name)[:30]               # pytest names a test's own tmp_path after the test

    def shared(name):                                                  # created by a wider-scoped fixture (mktemp'd by its own name)
        paths = [k for k, v in VIRTUAL.paths.items() if v == name]
        return bool(paths) and all(k.startswith(base) and mine not in k for k in paths)

    for name in [n for n in VIRTUAL.all if n not in before and n not in keep and not shared(n)]:
        try:
            VIRTUAL.drop(name)
        except Exception:                                              # noqa: BLE001
            pass
        VIRTUAL.all.remove(name)
        for k in [k for k, v in VIRTUAL.paths.items() if v == name]:
            del VIRTUAL.paths[k]


@pytest.fixture(scope="session", autouse=True)
def pg_sweep():
    yield
    if VIRTUAL is not None:
        VIRTUAL.sweep()


@pytest.fixture
def db_path(tmp_path):
    path = str(tmp_path / "test.db")
    seed.build(path, demo=True, admin_user="admin", admin_password="admin-pass-123")
    return path


@pytest.fixture
def app(db_path):
    return create_app({"DATABASE": db_path, "TESTING": True, "CSRF_ENABLED": False})


@pytest.fixture
def make_user(db_path):
    def _make(username, role="company", est_id=None, password="password123"):
        conn = dialect.connect(db_path)
        uid = create_user(conn, username, password, role=role, est_id=est_id)
        conn.commit()
        conn.close()
        return uid
    return _make


def login(client, username, password="password123"):
    return client.post("/login", data={"username": username, "password": password})


@pytest.fixture
def login_as(app):
    def _login(username, password="password123"):
        c = app.test_client()
        r = login(c, username, password)
        assert r.status_code == 302, r.get_data(as_text=True)[:200]
        return c
    return _login


@pytest.fixture
def two_sellers(db_path):
    """Two different establishments that each have free (unreserved) credits."""
    conn = dialect.connect(db_path)
    rows = conn.execute(
        "SELECT est_id FROM Credit_Wallet WHERE available_credit - reserved_credit > 1 ORDER BY est_id LIMIT 2"
    ).fetchall()
    conn.close()
    assert len(rows) == 2, "demo data should contain two establishments with spare credits"
    return rows[0][0], rows[1][0]


# ---------------------------------------------------------------------------------------------- a real EVM for the chain tests
def _find_ganache():
    import shutil
    for cand in (os.environ.get("CARBONX_GANACHE"), shutil.which("ganache"), "/home/claude/chain/node_modules/.bin/ganache"):
        if cand and os.path.exists(cand):
            return cand
    return None


@pytest.fixture(scope="session")
def evm_url():
    """A throw-away local Ethereum node (ganache). Tests that need the real contract skip when it is not installed."""
    import socket
    import subprocess
    import time
    pytest.importorskip("web3")
    exe = _find_ganache()
    if exe is None:
        pytest.skip("ganache not available (npm i -g ganache, or set CARBONX_GANACHE)")
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    proc = subprocess.Popen([exe, "--chain.hardfork", "shanghai", "--wallet.deterministic", "--wallet.totalAccounts", "6", "-p", str(port), "-q"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    from web3 import Web3
    url = f"http://127.0.0.1:{port}"
    w3 = Web3(Web3.HTTPProvider(url))
    for _ in range(100):
        try:
            if w3.is_connected():
                break
        except Exception:                                              # noqa: BLE001
            pass
        time.sleep(0.2)
    else:
        proc.kill()
        pytest.skip("ganache did not start")
    yield url
    proc.terminate()
    try:
        proc.wait(5)
    except Exception:                                                  # noqa: BLE001
        proc.kill()
