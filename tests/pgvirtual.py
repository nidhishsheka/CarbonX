"""Run the existing test suite against PostgreSQL without rewriting it.

    CARBONX_TEST_PG=postgresql://postgres@127.0.0.1:5432/postgres  python3 -m pytest tests

The tests were written against SQLite files: `str(tmp_path / "x.db")` is built by seed.build(), opened with
dialect.connect(), handed to create_app(). Instead of porting hundreds of tests, each such *path* is mapped to its own
throw-away PostgreSQL database, and the four entry points that take a path are wrapped:

    dialect.connect(path)   -> connection to that path's database
    seed.build(path, ...)   -> clone of a template database (built once per seed signature) instead of a rebuild
    create_app({"DATABASE": path})  -> the app is configured with the database URL, so the real PostgreSQL startup
                                       path (schema fingerprint, advisory lock) is what runs
    fixture `pg_cleanup`    -> databases created during a test are dropped when it ends (module/session-scoped
                               databases are created before the test starts, so they survive until the session ends)

A small marker file is written at the path so `os.path.exists(path)` checks in the CLI and worker still behave.
Tests whose subject is the SQLite FILE itself (WAL, online backup, file copies) are marked `sqlite_only` and skipped.
"""
import itertools
import os
from urllib.parse import urlsplit, urlunsplit

import psycopg


class Virtual:
    def __init__(self, admin_url):
        self.admin_url = admin_url
        self.paths = {}                 # abspath -> database name
        self.templates = {}             # signature -> database name
        self.seq = itertools.count(1)
        self.all = []                   # every database ever created (for the final sweep)

    # -- plumbing ----------------------------------------------------------------------------------------------
    def url(self, dbname):
        p = urlsplit(self.admin_url)
        return urlunsplit((p.scheme, p.netloc, "/" + dbname, p.query, ""))

    def _admin(self):
        return psycopg.connect(self.admin_url, autocommit=True)

    def _name(self):
        return "cx_%d_%d" % (os.getpid(), next(self.seq))

    def create_empty(self):
        name = self._name()
        with self._admin() as c:
            c.execute('CREATE DATABASE "%s"' % name)
        self.all.append(name)
        return name

    def clone(self, template):
        name = self._name()
        with self._admin() as c:
            c.execute('CREATE DATABASE "%s" TEMPLATE "%s"' % (name, template))
        self.all.append(name)
        return name

    def copy(self, src, dst):
        """shutil.copy of a virtual database path: a clone of its PostgreSQL database."""
        from app.dialect import pg
        sname = self.paths[self.key(src)]
        pg.forget(self.url(sname))
        with self._admin() as c:                                         # a template must have no other sessions
            c.execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s AND pid <> pg_backend_pid()", (sname,))
        self.bind(dst, self.clone(sname))

    def drop(self, name):
        from app.dialect import pg
        pg.forget(self.url(name))
        with self._admin() as c:
            c.execute('DROP DATABASE IF EXISTS "%s" WITH (FORCE)' % name)

    # -- path mapping ------------------------------------------------------------------------------------------
    @staticmethod
    def key(path):
        return os.path.abspath(str(path))

    def mark(self, path):
        os.makedirs(os.path.dirname(self.key(path)), exist_ok=True)
        with open(self.key(path), "w") as f:
            f.write("virtual postgres database\n")

    def bind(self, path, name):
        old = self.paths.get(self.key(path))
        self.paths[self.key(path)] = name
        self.mark(path)
        if old and old != name:
            self.drop(old)

    def url_for_path(self, path, create=True):
        k = self.key(path)
        if k not in self.paths:
            if not create:
                return None
            self.bind(path, self.create_empty())
        return self.url(self.paths[k])

    def sweep(self):
        for name in self.all:
            try:
                self.drop(name)
            except Exception:                                            # noqa: BLE001
                pass


def install(admin_url):
    """Patch the entry points. Called once, from conftest, before any test module imports them by name."""
    import app as app_pkg
    from app import dialect
    import seed

    v = Virtual(admin_url)
    real_connect = dialect.connect
    real_build = seed.build
    real_create_app = app_pkg.create_app

    def connect(target, timeout=10):
        if dialect.is_url(target):
            return real_connect(target, timeout)
        return real_connect(v.url_for_path(target), timeout)

    def build(db_path, demo=False, force=False, admin_user=None, admin_password=None):
        if dialect.is_url(db_path):
            return real_build(db_path, demo, force, admin_user, admin_password)
        user = admin_user or os.environ.get("ADMIN_USERNAME", "admin")
        exists = v.key(db_path) in v.paths
        if exists and not force:
            # "already has data" semantics come from the real builder; an empty database builds normally
            return real_build(v.url_for_path(db_path), demo, force, admin_user, admin_password)
        if admin_password is None:                                       # a generated password cannot come from a shared template
            name = v.create_empty()
            v.bind(db_path, name)
            return real_build(v.url(name), demo, True, admin_user, None)
        sig = (bool(demo), user, admin_password)
        if sig not in v.templates:
            tname = v.create_empty()
            real_build(v.url(tname), demo, True, user, admin_password)
            from app.dialect import pg
            pg.forget(v.url(tname))                                      # a template must have no open sessions
            v.templates[sig] = tname
        v.bind(db_path, v.clone(v.templates[sig]))
        return user, None

    def create_app(config=None, service="all"):
        config = dict(config or {})
        path = config.get("DATABASE")
        if path and not dialect.is_url(path) and os.path.exists(v.key(path)) and v.key(path) in v.paths:
            config["DATABASE"] = v.url_for_path(path)
        return real_create_app(config, service)

    import shutil
    real_copy, real_copyfile, real_copy2 = shutil.copy, shutil.copyfile, shutil.copy2

    def wrap(real):
        def copy(src, dst, *a, **k):
            if v.key(src) in v.paths:
                v.copy(src, dst)
                return str(dst)
            return real(src, dst, *a, **k)
        return copy

    shutil.copy, shutil.copyfile, shutil.copy2 = wrap(real_copy), wrap(real_copyfile), wrap(real_copy2)

    from app.services import neural
    real_cache_path = neural.cache_path
    neural.cache_path = lambda db: real_cache_path(v.url_for_path(db, create=False) or db)     # a path-keyed cache must follow its path to the URL
    dialect.connect = connect
    seed.build = build
    app_pkg.create_app = create_app
    return v
