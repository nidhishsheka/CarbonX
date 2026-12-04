import pytest

from tests.conftest import login

ROUTES = ["/", "/add_establishment", "/add_activity", "/emissions",
          "/report", "/trade", "/market", "/transactions"]


@pytest.mark.parametrize("route", ROUTES)
def test_pages_render_for_admin(app, route):
    c = app.test_client(); login(c, "admin", "admin-pass-123")
    assert c.get(route).status_code == 200


def test_seed_requires_force_to_overwrite(db_path):
    import seed
    with pytest.raises(SystemExit):
        seed.build(db_path)


def test_buy_unknown_listing_is_404(app):
    c = app.test_client(); login(c, "admin", "admin-pass-123")
    assert c.post("/buy-credit", data={"listing_id": 999999, "buyer_est_id": 1, "quantity": 1}).status_code == 404


def test_empty_placeholder_db_can_be_seeded_without_force(tmp_path):
    import seed
    path = tmp_path / "cc.db"
    path.write_bytes(b"")                      # what a failed first start used to leave behind
    seed.build(str(path), demo=True, admin_password="x" * 12)
    assert path.stat().st_size > 0


def test_starting_without_db_gives_clear_error_and_creates_no_file(tmp_path):
    from app import create_app
    path = tmp_path / "missing.db"
    with pytest.raises(RuntimeError, match="seed.py"):
        create_app({"DATABASE": str(path), "TESTING": True})
    assert not path.exists()


@pytest.mark.sqlite_only
def test_failed_seed_leaves_no_half_built_db(tmp_path, monkeypatch):
    import seed
    monkeypatch.setattr(seed, "create_user", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    path = tmp_path / "cc.db"
    with pytest.raises(RuntimeError):
        seed.build(str(path), demo=True, admin_password="x" * 12)
    assert not path.exists() and not (tmp_path / "cc.db.building").exists()
