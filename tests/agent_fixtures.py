import pytest

import simulate_all as SA
from app import create_app
from app.db import connect


@pytest.fixture(scope="module")
def adb(tmp_path_factory):
    p = str(tmp_path_factory.mktemp("agent") / "a.db")
    SA.build(p, plants=30, months=36, days=320, seed=3, force=True, admin_password="admin-pass-123", demo=True)
    create_app({"DATABASE": p, "TESTING": True})
    return p


@pytest.fixture
def conn(adb):
    c = connect(adb)
    yield c
    c.close()


def est_named(c, name):
    return c.execute("SELECT est_id FROM Establishment WHERE est_name = ?", (name,)).fetchone()[0]


@pytest.fixture
def me(conn):
    return {"user_id": 101, "username": "trader5", "role": "company", "est_id": est_named(conn, "Sim Trader 05")}


@pytest.fixture
def other(conn):
    return est_named(conn, "Sim Trader 06")


@pytest.fixture
def admin():
    return {"user_id": 1, "username": "admin", "role": "admin", "est_id": None}
