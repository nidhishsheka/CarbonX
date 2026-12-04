# Deploying CarbonX on PostgreSQL

CarbonX runs on SQLite (one file, one instance) or PostgreSQL (a server, any number of web/API/worker processes). The choice is
one setting: if `CARBONX_DB` (or `DATABASE_URL`) is a `postgresql://` URL the app uses PostgreSQL, otherwise it opens that file.
`CARBONX_DB` wins when both are set. Nothing else changes: same code, same schema, same ledger.

I built and tested this on PostgreSQL 16 locally. **I could not deploy to your accounts**, so every cloud step below is written from the
providers' documentation, not from a run. Prices, free-tier limits and menu names change: check the provider's current page.

---------------------------------------------------------------------------------------------------------------------

## 0. Quick local trial with Docker (5 minutes, nothing to sign up for)

```bash
cp .env.example .env            # edit the three secrets; ADMIN_PASSWORD needs 12+ characters
docker compose up --build       # db -> migrate (schema + admin) -> web :8000, api :8001, worker
```
Open http://localhost:8000, log in as `admin`. Put `CARBONX_SEED=sim` in `.env` first for a populated simulated market.
Delete the volume to start over: `docker compose down -v`.
(I did not run Docker in my environment; the compose file was parsed and its commands checked against the code. If a service fails,
`docker compose logs <service>` tells you which.)

## 1. The connection URL

```
postgresql://USER:PASSWORD@HOST:5432/DBNAME?sslmode=require
```
* `postgres://` also works. Managed databases need `sslmode=require` (most hand you a URL that already has it).
* URL-encode special characters in the password (`@` → `%40`, `/` → `%2F`).
* **Direct vs pooled.** Neon, Supabase and others give two hosts: a *direct* one and a *pooled* (PgBouncer) one. CarbonX works on the
  pooled one (no server-side prepared statements, transaction-scoped locks only). The one exception is the schema migration, which holds a
  session-level advisory lock, so **use the direct URL for the first boot** (the one that creates the schema) and for upgrades that change the
  schema. Normal boots find the schema current and take no such lock.
* The first boot creates everything: tables, views, the append-only ledger triggers, the admin user. The database must exist and be empty.

## 2. Render + a managed database (recommended)

1. Create the database. Any of: Render PostgreSQL (dashboard → New → PostgreSQL), Neon, Supabase. Copy its connection URL.
   *Free tiers have limits (Render's free database has been time-limited; Neon and Supabase pause idle projects): check current terms before
   relying on one for data you care about.*
2. Push this folder to GitHub.
3. Render → New → **Web Service** → the repo. Runtime Python 3.12, build `pip install -r requirements-prod.txt`, start `sh scripts/start.sh`,
   health check `/healthz`. (Or use Blueprint with the "PostgreSQL variant" block at the bottom of `render.yaml`, which also creates the database
   and wires `DATABASE_URL` for you.)
4. Environment variables (see the table below): `SECRET_KEY` (generate), `ADMIN_PASSWORD`, `CARBONX_HTTPS=1`, `CARBONX_BEHIND_PROXY=1`,
   `CARBONX_SEED=empty`, and **`CARBONX_DB` = your connection URL** (use the direct URL for this first deploy).
5. Deploy. The log shows `[bootstrap] created postgresql://…@host/db (empty); admin user: admin`. Open the URL and log in.
6. Optionally switch `CARBONX_DB` to the pooled URL afterwards and redeploy.

`scripts/start.sh` runs `bootstrap.py` on every start. It does nothing when the schema exists and **never touches existing data**.

## 3. Moving an existing `cc.db` into PostgreSQL

```bash
pip install -r requirements.txt
python3 data/migrate_to_postgres.py --from cc.db --to "postgresql://USER:PASS@HOST:5432/DBNAME?sslmode=require"
```
The source is opened read-only. The tool refuses a target that already has CarbonX tables (`--force` drops them). It copies every table with
its ids, then **proves the copy**: row counts per table, every block of the trade ledger re-hashed, and the ledger **head hash** and the RFC 6962
**Merkle root** compared with the source. Those two are computed over canonical text, not storage, so an honest copy reproduces them exactly
and a copy that lost, reordered or altered a trade cannot. Exit code ≠ 0 means something differed: do not point the app at it.
If you anchor the ledger on-chain (Phase 10), the anchors keep verifying after migration, because the root has not changed.

PostgreSQL is stricter than SQLite about types. If a row is rejected the tool says which table: fix that value in the source and re-run.
Stop the app writing to `cc.db` while you migrate; there is no live replication.

## 4. Backups

```bash
python3 data/backup.py --db "postgresql://USER:PASS@HOST:5432/DBNAME" --out backups/cx.dump
```
Uses `pg_dump --format=custom` (install `postgresql-client`, same major version as the server or newer), then verifies the live ledger and
prints its head hash. **Save that hash somewhere other than the database.** Restore into an empty database:
```bash
pg_restore --no-owner --dbname "postgresql://…/NEWDB" backups/cx.dump
```
The append-only ledger triggers come back with the restore (tested). Managed providers also take their own snapshots: use both.

## 5. Environment variables

| Variable | Meaning |
|---|---|
| `CARBONX_DB` / `DATABASE_URL` | SQLite path or `postgresql://` URL. `CARBONX_DB` wins. In Docker the image presets `CARBONX_DB` to a SQLite path, so set `CARBONX_DB`, not `DATABASE_URL`. |
| `SECRET_KEY` | Required in production. |
| `ADMIN_PASSWORD`, `ADMIN_USERNAME` | Created on first boot (12+ chars). |
| `CARBONX_SEED` | First boot only: `empty`, `demo`, `sim`. |
| `CARBONX_HTTPS=1`, `CARBONX_BEHIND_PROXY=1` | Secure cookies/HSTS; trust one proxy's forwarded headers. |
| `WEB_CONCURRENCY` | Gunicorn workers: default 1 for SQLite, 2 for PostgreSQL. |
| `GUNICORN_THREADS` | Threads per worker (default 4). |
| `CARBONX_PG_POOL` | Max connections **per process** (default 10). |
| `CARBONX_PG_LOCK_TIMEOUT` | Seconds a writer waits for a named write lock before "database busy" (default 10). |
| `CARBONX_PG_CONNECT_TIMEOUT` | Seconds to connect (default 10). |
| `CARBONX_PG_APP_NAME` | `application_name` shown in `pg_stat_activity` (default `carbonx`). |
| `CARBONX_CACHE_DIR` | Where neural-model caches go when the database is a URL (default: the system temp dir; it is a cache, losing it only costs a retrain). |
| `CARBONX_INLINE_EVENTS=0` | Let the worker, not web requests, deliver notifications (use with the worker process). |

**Sizing connections.** Peak connections ≈ processes × `CARBONX_PG_POOL`, and a request normally uses one. A small managed database often allows
20–100. With 2 gunicorn workers + API + worker, `CARBONX_PG_POOL=5` is plenty. If you see `too many connections`, lower the pool or the workers.

## 6. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `has no CarbonX schema` at start | Empty database and `scripts/start.sh` not used. Run `CARBONX_DB=<url> python3 scripts/bootstrap.py`. |
| `already has data (use --force…)` | The target is not empty. `--force` **drops every table**: only if you mean it. |
| `SSL` / `no pg_hba.conf entry` | Add `?sslmode=require` to the URL. |
| `password authentication failed` | Special characters in the password need URL-encoding. |
| First boot hangs on the migration lock | Pooled URL used for the schema step: switch to the direct URL. |
| `database busy` on trades | A writer held the named lock longer than `CARBONX_PG_LOCK_TIMEOUT`: look for a stuck session in `pg_stat_activity`. |
| `too many connections` | See "Sizing connections". |
| `ledger chain does not verify` after a migration | The copy differs from the source. Do not use it; re-run, or send me the message. |

## 7. What is different from SQLite (read this before trusting a number)

These are real behaviour differences I found or reasoned about. The test-suite passes on both engines, but passing tests do not prove that
these never matter in your data.
* **Row order.** A `SELECT` without `ORDER BY` returns rows in different orders. One test relied on SQLite's order and I had to add a `WHERE`.
  Anything user-visible should have an `ORDER BY`; I found no other case, but I cannot prove there is none.
* **`MAX(a, b)` / `MIN(a, b)` become `GREATEST` / `LEAST`**, which **ignore NULLs** (SQLite returns NULL if any argument is NULL).
* **`ROUND(x, n)`** goes through `NUMERIC`, so halves round away from zero and results can differ from SQLite's binary-float rounding in the last place.
* **Writer serialisation.** SQLite serialises *all* writers. On PostgreSQL only code under a named lock (`events`, `monitor`, `ledger`, `anchor`,
  `ratelimit:*`) is serialised. A read-modify-write elsewhere that SQLite made safe by accident could race. The trading engine, the ledger and anchoring
  are under locks and tested; I did not audit every other write path for this.
* **Aggregates with bare columns.** SQLite tolerates `SELECT name, MAX(x)`; PostgreSQL rejects it. One such query was fixed.
* **Text ordering and NULL ordering** (collation, `NULLS FIRST/LAST`) differ. Case-insensitive columns use `citext`.
* **A failed statement aborts the transaction** on PostgreSQL; callers must roll back. The tests exercise this, but new code must keep to it.
* **Dates.** `datetime('now')` and friends are translated to UTC text, matching what the app stores.
* **`python3 -m app.chain demo`** needs a SQLite file (it refuses a URL).
* **Not measured:** latency to a remote database. Each statement is a network round trip; a page that issues 30 queries pays 30 trips. Put the
  app and database in the same region.


## Evidence documents and the credit-commitment anchor (Phase 16)
- `CARBONX_EVIDENCE_DIR` is where uploaded evidence files are kept (default: an `evidence` folder next to the SQLite file; `/var/data/evidence` in the Docker image). Put it on the same persistent volume as the database and back both up together. The database holds each file's SHA-256, so a lost or altered file is detected, not served.
- `CARBONX_CHAIN_CREDIT_CONTRACT` is optional: a second deployment of the anchor contract that pins the credit-lifecycle history. The worker anchors it when set.
- `CARBONX_PENALTY_MULTIPLE` (default 1.5) sets the penalty fee per missing credit as a multiple of the recent market price.
- The Docker image was not built in the environment this was written in (no registry access). The start script, requirements and environment were run directly on Python 3.12 as an unprivileged user; build the image once on your machine and open `/healthz` before relying on it.
