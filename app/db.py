import os

from flask import current_app

from . import dialect
from .dialect import pgschema


def connect(target):
    """Open the configured database: a SQLite path, or a PostgreSQL URL (postgresql://user:pw@host/db).
    Both return the same interface (see app/dialect/__init__.py)."""
    return dialect.connect(target, timeout=10)         # waits up to 10 s for another writer instead of failing


def get_db():
    """Open a connection to the configured database. Caller must close it."""
    return connect(current_app.config["DATABASE"])


def ensure_wallet_system(conn):
    
    columns = [row["name"] for row in conn.execute("PRAGMA table_info(Credit_Wallet)").fetchall()]

    if "generated_credit" not in columns:
        conn.execute("""
            ALTER TABLE Credit_Wallet
            ADD COLUMN generated_credit REAL NOT NULL DEFAULT 0
        """)

    # prathi est.g onji credit row n wallet riw thikkund
    conn.execute("""
        INSERT OR IGNORE INTO Carbon_Credit (est_id, credit, status)
        SELECT est_id, 0, 'Neutral'
        FROM Establishment
    """)
    conn.execute("""
        INSERT OR IGNORE INTO Credit_Wallet (est_id, available_credit, reserved_credit, generated_credit)
        SELECT est_id, 0, 0, 0
        FROM Establishment
    """)

    # Since Phase 12 the wallet is a PROJECTION of the serial-numbered holdings (services/credits.py): available_credit is the number
    # of units held and generated_credit the units issued to the establishment. It is no longer recomputed from the ledger, and no
    # trigger mints it from the allowance surplus any more (the old trigger is dropped here on upgrade).
    if conn.dialect == "postgres":
        pgschema.install_triggers(conn, "wallet")          # drops the retired surplus trigger
        conn.commit()
        return

    conn.execute("DROP TRIGGER IF EXISTS log_credit_change")
    conn.execute("DROP TRIGGER IF EXISTS sync_wallet_from_credit")
    conn.commit()


AUTH_SCHEMA = """
CREATE TABLE IF NOT EXISTS App_User (
    user_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    role          TEXT NOT NULL DEFAULT 'company' CHECK (role IN ('admin', 'company')),
    est_id        INTEGER REFERENCES Establishment(est_id),
    created_at    TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
)
"""


LOGIN_SCHEMA = """
CREATE TABLE IF NOT EXISTS Login_Attempt (
    attempt_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    kind         TEXT NOT NULL CHECK (kind IN ('login_fail', 'signup')),
    username     TEXT NOT NULL DEFAULT '' COLLATE NOCASE,
    ip           TEXT NOT NULL,
    attempted_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_attempt_ip ON Login_Attempt (kind, ip, attempted_at);
CREATE INDEX IF NOT EXISTS idx_attempt_user ON Login_Attempt (kind, username, attempted_at);
"""


def ensure_auth_tables(conn):
    """Idempotent, so existing databases upgrade in place."""
    conn.execute(AUTH_SCHEMA)
    conn.executescript(LOGIN_SCHEMA)
    conn.commit()


TRADING_SCHEMA = """
CREATE TABLE IF NOT EXISTS Credit_Bid (
    bid_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    buyer_est_id     INTEGER NOT NULL REFERENCES Establishment(est_id),
    credit_amount    REAL NOT NULL CHECK (credit_amount > 0),
    remaining_credit REAL NOT NULL CHECK (remaining_credit >= 0 AND remaining_credit <= credit_amount),
    max_price        REAL NOT NULL CHECK (max_price >= 0),
    status           TEXT NOT NULL DEFAULT 'Open' CHECK (status IN ('Open', 'Filled', 'Cancelled')),
    created_at       TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_bid_book ON Credit_Bid (status, max_price DESC, bid_id);
CREATE INDEX IF NOT EXISTS idx_listing_book ON Credit_Listing (status, price_per_credit, listing_id);
CREATE TABLE IF NOT EXISTS Credit_Auction (
    auction_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    seller_est_id    INTEGER NOT NULL REFERENCES Establishment(est_id),
    credit_amount    REAL NOT NULL CHECK (credit_amount > 0),
    remaining_credit REAL NOT NULL CHECK (remaining_credit >= 0 AND remaining_credit <= credit_amount),
    start_price      REAL NOT NULL CHECK (start_price > 0),
    reserve_price    REAL NOT NULL CHECK (reserve_price >= 0 AND reserve_price <= start_price),
    start_time       TEXT NOT NULL,
    duration_hours   REAL NOT NULL CHECK (duration_hours > 0),
    status           TEXT NOT NULL DEFAULT 'Active' CHECK (status IN ('Active', 'Sold', 'Expired', 'Cancelled')),
    created_at       TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_auction_status ON Credit_Auction (status, auction_id);
CREATE TABLE IF NOT EXISTS Agent_Audit (
    audit_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER,
    username   TEXT,
    role       TEXT,
    est_id     INTEGER,
    kind       TEXT NOT NULL CHECK (kind IN ('question', 'tool')),
    tool       TEXT,
    args_json  TEXT,
    status     TEXT NOT NULL CHECK (status IN ('ok', 'denied', 'error', 'asked')),
    detail     TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_agent_audit_user ON Agent_Audit (user_id, kind, created_at);
"""


PLATFORM_SCHEMA = """
-- Phase 9. API keys: only a SHA-256 of the key is stored; the key itself is shown once at creation.
CREATE TABLE IF NOT EXISTS Api_Key (
    key_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id      INTEGER NOT NULL REFERENCES App_User(user_id) ON DELETE CASCADE,
    name         TEXT NOT NULL,
    prefix       TEXT NOT NULL UNIQUE,
    secret_hash  TEXT NOT NULL CHECK (length(secret_hash) = 64),
    scopes       TEXT NOT NULL,
    rate_per_min INTEGER NOT NULL DEFAULT 60 CHECK (rate_per_min BETWEEN 1 AND 100000),
    expires_at   REAL,
    revoked_at   TEXT,
    last_used_at TEXT,
    created_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_api_key_user ON Api_Key (user_id);

-- Token buckets for rate limiting (kept in the database so limits hold across worker processes).
CREATE TABLE IF NOT EXISTS Rate_Bucket (
    bucket  TEXT PRIMARY KEY,
    tokens  REAL NOT NULL,
    updated REAL NOT NULL
);

-- Transactional outbox: an event is written in the same transaction as the change that caused it.
CREATE TABLE IF NOT EXISTS Event_Outbox (
    event_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    uid        TEXT NOT NULL UNIQUE,
    type       TEXT NOT NULL,
    est_id     INTEGER,
    payload    TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_outbox_est ON Event_Outbox (est_id, event_id);
CREATE TABLE IF NOT EXISTS Event_Party (            -- which establishments an event concerns (tenant scoping of event reads and webhooks)
    event_id INTEGER NOT NULL REFERENCES Event_Outbox(event_id) ON DELETE CASCADE,
    est_id   INTEGER NOT NULL,
    PRIMARY KEY (event_id, est_id)
);
CREATE INDEX IF NOT EXISTS idx_event_party_est ON Event_Party (est_id, event_id);
CREATE TABLE IF NOT EXISTS Event_Cursor (
    subscriber    TEXT PRIMARY KEY,
    last_event_id INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS Event_Retry (
    subscriber   TEXT NOT NULL,
    event_id     INTEGER NOT NULL,
    attempts     INTEGER NOT NULL,
    next_attempt REAL NOT NULL,
    last_error   TEXT,
    PRIMARY KEY (subscriber, event_id)
);
CREATE TABLE IF NOT EXISTS Event_Dead (
    subscriber TEXT NOT NULL,
    event_id   INTEGER NOT NULL,
    attempts   INTEGER NOT NULL,
    last_error TEXT,
    died_at    REAL NOT NULL,
    PRIMARY KEY (subscriber, event_id)
);

CREATE TABLE IF NOT EXISTS Notification (
    notification_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL REFERENCES App_User(user_id) ON DELETE CASCADE,
    event_id   INTEGER NOT NULL,
    kind       TEXT NOT NULL,
    title      TEXT NOT NULL,
    body       TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    read_at    TEXT,
    UNIQUE (user_id, event_id)
);
CREATE INDEX IF NOT EXISTS idx_notification_user ON Notification (user_id, read_at, notification_id);
CREATE TABLE IF NOT EXISTS Notification_Pref (
    user_id INTEGER NOT NULL REFERENCES App_User(user_id) ON DELETE CASCADE,
    kind    TEXT NOT NULL,
    enabled INTEGER NOT NULL CHECK (enabled IN (0, 1)),
    PRIMARY KEY (user_id, kind)
);

CREATE TABLE IF NOT EXISTS Webhook_Sub (
    sub_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    est_id     INTEGER NOT NULL REFERENCES Establishment(est_id),
    url        TEXT NOT NULL,
    secret     TEXT NOT NULL,
    events     TEXT NOT NULL DEFAULT '*',
    active     INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
    failures   INTEGER NOT NULL DEFAULT 0,
    created_by INTEGER REFERENCES App_User(user_id),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_webhook_est ON Webhook_Sub (est_id, active);
CREATE TABLE IF NOT EXISTS Webhook_Delivery (       -- one row per successful delivery, so a retried event is not re-sent to endpoints that already got it
    sub_id   INTEGER NOT NULL REFERENCES Webhook_Sub(sub_id) ON DELETE CASCADE,
    event_id INTEGER NOT NULL,
    PRIMARY KEY (sub_id, event_id)
);

CREATE TABLE IF NOT EXISTS Monitor_State (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS Audit_Report (
    report_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    est_id       INTEGER NOT NULL REFERENCES Establishment(est_id),
    user_id      INTEGER,
    period_start TEXT NOT NULL,
    period_end   TEXT NOT NULL,
    merkle_root  TEXT NOT NULL,
    record_count INTEGER NOT NULL,
    manifest     TEXT NOT NULL,
    created_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


ANCHOR_SCHEMA = """
-- Checkpoints of the trade ledger pinned on an EVM chain (see app/chain/). One row per (chain, contract, head block).
CREATE TABLE IF NOT EXISTS Chain_Anchor (
    anchor_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    chain_id     INTEGER NOT NULL,
    contract     TEXT NOT NULL,
    head_block   INTEGER NOT NULL CHECK (head_block >= 1),
    record_count INTEGER NOT NULL CHECK (record_count >= 1),
    root         TEXT NOT NULL CHECK (length(root) = 64),
    head_hash    TEXT NOT NULL CHECK (length(head_hash) = 64),
    status       TEXT NOT NULL CHECK (status IN ('preparing', 'submitted', 'confirmed', 'orphaned', 'failed')),
    tx_hash      TEXT,
    chain_index  INTEGER,
    chain_block  INTEGER,
    chain_hash   TEXT,
    error        TEXT,
    created_at   REAL NOT NULL,
    submitted_at REAL,
    confirmed_at REAL,
    UNIQUE (chain_id, contract, head_block)
);
CREATE INDEX IF NOT EXISTS idx_chain_anchor_status ON Chain_Anchor(status);
"""


def ensure_platform_schema(conn):
    conn.executescript(PLATFORM_SCHEMA)
    conn.executescript(ANCHOR_SCHEMA)
    # The built-in consumers start at "now" the first time the schema appears, and from then on never miss an event
    # (even if no worker is running yet when the first one is emitted).
    for name in ("notifications", "webhooks"):
        conn.execute("INSERT OR IGNORE INTO Event_Cursor (subscriber, last_event_id) SELECT ?, COALESCE(MAX(event_id), 0) FROM Event_Outbox", (name,))
    conn.commit()


REPORT_LOGIC_SQL = """
-- The original joins fanned out: a sector listed twice in Reduction_Policy (or an establishment
-- with two Baseline_Emission rows) made every activity count twice. These views pick exactly one
-- row per sector / per establishment (the latest year, then the highest id).
DROP VIEW IF EXISTS Carbon_Report_View;
DROP VIEW IF EXISTS Current_Reduction_Policy;
DROP VIEW IF EXISTS Current_Baseline;

CREATE VIEW Current_Reduction_Policy AS
SELECT p.sector, p.reduction_percent
FROM Reduction_Policy p
WHERE p.policy_id = (SELECT q.policy_id FROM Reduction_Policy q
                     WHERE q.sector = p.sector
                     ORDER BY q.effective_year DESC, q.policy_id DESC LIMIT 1);

CREATE VIEW Current_Baseline AS
SELECT b.est_id, b.baseline_year, b.baseline_emission_kg
FROM Baseline_Emission b
WHERE b.baseline_id = (SELECT q.baseline_id FROM Baseline_Emission q
                       WHERE q.est_id = b.est_id
                       ORDER BY q.baseline_year DESC, q.baseline_id DESC LIMIT 1);

CREATE VIEW Carbon_Report_View AS
SELECT e.est_id,
       e.est_name,
       e.est_type AS sector,
       COALESCE(b.baseline_emission_kg, 0) AS baseline_emission_kg,
       COALESCE(rp.reduction_percent, 0)   AS reduction_percent,
       COUNT(ad.activity_id)               AS activity_count,
       ROUND(COALESCE(SUM(er.emission_kg), 0), 2) AS actual_emission,
       ROUND(COALESCE(b.baseline_emission_kg, 0) * (1 - COALESCE(rp.reduction_percent, 0) / 100.0), 2) AS allowed_limit,
       CASE WHEN COUNT(ad.activity_id) = 0 THEN 0
            ELSE ROUND((ROUND(COALESCE(b.baseline_emission_kg, 0) * (1 - COALESCE(rp.reduction_percent, 0) / 100.0), 2)
                        - ROUND(COALESCE(SUM(er.emission_kg), 0), 2)) / 1000, 2)
       END AS carbon_credit
FROM Establishment e
LEFT JOIN Current_Baseline b          ON e.est_id = b.est_id
LEFT JOIN Current_Reduction_Policy rp ON e.est_type = rp.sector
LEFT JOIN Activity_Data ad            ON e.est_id = ad.est_id
LEFT JOIN Emission_Record er          ON ad.activity_id = er.activity_id
GROUP BY e.est_id, e.est_name, e.est_type, b.baseline_emission_kg, rp.reduction_percent;
"""

REPORT_TRIGGER_SQLITE = """
DROP TRIGGER IF EXISTS update_carbon_credit;
-- Recomputes from scratch on every emission insert, so stale stored credits heal on the next activity.
CREATE TRIGGER update_carbon_credit AFTER INSERT ON Emission_Record FOR EACH ROW
BEGIN
    UPDATE Carbon_Credit
    SET credit = (SELECT carbon_credit FROM Carbon_Report_View
                  WHERE est_id = (SELECT est_id FROM Activity_Data WHERE activity_id = NEW.activity_id))
    WHERE est_id = (SELECT est_id FROM Activity_Data WHERE activity_id = NEW.activity_id);

    UPDATE Carbon_Credit
    SET status = CASE WHEN credit > 0 THEN 'Surplus' WHEN credit < 0 THEN 'Deficit' ELSE 'Neutral' END
    WHERE est_id = (SELECT est_id FROM Activity_Data WHERE activity_id = NEW.activity_id);
END;
"""


def ensure_report_logic(conn):
    """Idempotent: replaces the report view + credit trigger with the de-duplicated versions."""
    conn.executescript(REPORT_LOGIC_SQL)
    if conn.dialect == "postgres":
        pgschema.install_triggers(conn, "credit")
    else:
        conn.executescript(REPORT_TRIGGER_SQLITE)


LEDGER_SCHEMA = """
-- Tamper-evident trade ledger: each block commits to the previous block's hash and to the trade itself.
CREATE TABLE IF NOT EXISTS Trade_Block (
    block_id       INTEGER PRIMARY KEY CHECK (block_id >= 1),
    transaction_id INTEGER NOT NULL UNIQUE REFERENCES Credit_Transaction(transaction_id),
    prev_hash      TEXT NOT NULL CHECK (length(prev_hash) = 64),
    payload        TEXT NOT NULL,
    hash           TEXT NOT NULL UNIQUE CHECK (length(hash) = 64)
);
"""

LEDGER_TRIGGERS_SQLITE = """
-- Defence in depth (verification in services/ledger.py does not rely on these):
CREATE TRIGGER IF NOT EXISTS trade_block_no_update BEFORE UPDATE ON Trade_Block
BEGIN SELECT RAISE(ABORT, 'Trade_Block is append-only'); END;

CREATE TRIGGER IF NOT EXISTS trade_block_no_delete BEFORE DELETE ON Trade_Block
BEGIN SELECT RAISE(ABORT, 'Trade_Block is append-only'); END;

-- created_at is deliberately not locked (the simulator back-dates it); the economics are.
CREATE TRIGGER IF NOT EXISTS credit_tx_locked_update
BEFORE UPDATE OF seller_est_id, buyer_est_id, credit_amount, price_per_credit, total_amount ON Credit_Transaction
WHEN EXISTS (SELECT 1 FROM Trade_Block WHERE transaction_id = OLD.transaction_id)
BEGIN SELECT RAISE(ABORT, 'Ledgered transactions cannot be modified'); END;

CREATE TRIGGER IF NOT EXISTS credit_tx_locked_delete BEFORE DELETE ON Credit_Transaction
WHEN EXISTS (SELECT 1 FROM Trade_Block WHERE transaction_id = OLD.transaction_id)
BEGIN SELECT RAISE(ABORT, 'Ledgered transactions cannot be deleted'); END;
"""


def ensure_ledger(conn):
    """Schema + one-time backfill of trades that pre-date the ledger. Idempotent."""
    from .services import ledger
    conn.executescript(LEDGER_SCHEMA)
    if conn.dialect == "postgres":
        pgschema.install_triggers(conn, "ledger")
    else:
        conn.executescript(LEDGER_TRIGGERS_SQLITE)
    ledger.backfill(conn)


OPS_SCHEMA = """
-- Operational data: what a plant is and what it consumed each month. Emissions are NOT stored here;
-- they are always computed by app/twin/accounting.py so there is exactly one definition of them.
CREATE TABLE IF NOT EXISTS Plant_Profile (
    est_id            INTEGER PRIMARY KEY REFERENCES Establishment(est_id),
    capacity_t        REAL NOT NULL CHECK (capacity_t > 0),
    commissioned_year INTEGER NOT NULL CHECK (commissioned_year BETWEEN 1900 AND 2100),
    automation_level  REAL NOT NULL DEFAULT 0.3 CHECK (automation_level BETWEEN 0 AND 1),
    mgmt_score        REAL NOT NULL DEFAULT 0.5 CHECK (mgmt_score BETWEEN 0 AND 1),
    fuel_type         TEXT NOT NULL DEFAULT 'natural_gas' CHECK (fuel_type IN ('natural_gas', 'diesel', 'coal', 'biomass')),
    grid_factor       REAL NOT NULL DEFAULT 0.82 CHECK (grid_factor >= 0),
    process_kg_per_t  REAL CHECK (process_kg_per_t IS NULL OR process_kg_per_t >= 0)
);

CREATE TABLE IF NOT EXISTS Ops_Period (
    ops_id               INTEGER PRIMARY KEY AUTOINCREMENT,
    est_id               INTEGER NOT NULL REFERENCES Establishment(est_id),
    period               TEXT NOT NULL CHECK (period GLOB '[0-9][0-9][0-9][0-9]-[0-1][0-9]' AND substr(period, 6, 2) BETWEEN '01' AND '12'),
    production_t         REAL NOT NULL CHECK (production_t >= 0),
    operating_hours      REAL NOT NULL CHECK (operating_hours BETWEEN 0 AND 744),
    electricity_kwh      REAL NOT NULL CHECK (electricity_kwh >= 0),
    renewable_share      REAL NOT NULL DEFAULT 0 CHECK (renewable_share BETWEEN 0 AND 1),
    fuel_gj              REAL NOT NULL CHECK (fuel_gj >= 0),
    raw_material_t       REAL NOT NULL DEFAULT 0 CHECK (raw_material_t >= 0),
    waste_t              REAL NOT NULL DEFAULT 0 CHECK (waste_t >= 0),
    avg_temp_c           REAL CHECK (avg_temp_c IS NULL OR avg_temp_c BETWEEN -60 AND 70),
    planned_production_t REAL CHECK (planned_production_t IS NULL OR planned_production_t >= 0),   -- the schedule, known in advance
    maintenance_flag     INTEGER NOT NULL DEFAULT 0 CHECK (maintenance_flag IN (0, 1)),
    UNIQUE (est_id, period)
);
CREATE INDEX IF NOT EXISTS idx_ops_est_period ON Ops_Period (est_id, period);

-- Observable interventions (e.g. a renewable power agreement starting in a given month).
CREATE TABLE IF NOT EXISTS Ops_Event (
    event_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    est_id     INTEGER NOT NULL REFERENCES Establishment(est_id),
    period     TEXT NOT NULL,
    event_type TEXT NOT NULL CHECK (event_type IN ('renewable_ppa', 'efficiency_retrofit', 'fuel_switch', 'other')),
    magnitude  REAL,
    note       TEXT
);

-- GROUND TRUTH, written only by the simulator. Real deployments leave these empty. Models must never read them
-- as features: they exist so that explanations, causal estimates and optimisers can be checked against the truth.
CREATE TABLE IF NOT EXISTS Sim_Plant_Truth (
    est_id             INTEGER PRIMARY KEY REFERENCES Establishment(est_id),
    treated            INTEGER NOT NULL CHECK (treated IN (0, 1)),
    adoption_period    TEXT,
    renewable_delta    REAL NOT NULL DEFAULT 0,
    propensity         REAL NOT NULL,
    latent_skill       REAL NOT NULL,
    base_renewable     REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS Sim_Degradation (          -- plants whose energy use drifted up for reasons no recorded driver explains
    est_id       INTEGER PRIMARY KEY REFERENCES Establishment(est_id),
    start_period TEXT NOT NULL,
    magnitude    REAL NOT NULL                          -- final excess consumption as a fraction (0.18 = +18%)
);
CREATE TABLE IF NOT EXISTS Sim_Truth (
    est_id             INTEGER NOT NULL REFERENCES Establishment(est_id),
    period             TEXT NOT NULL,
    factual_kg         REAL NOT NULL,      -- total (scope 1+2+3) emissions as simulated
    counterfactual_kg  REAL NOT NULL,      -- the same month had the plant never adopted renewables
    true_effect_kg     REAL NOT NULL,      -- factual - counterfactual (<= 0)
    electricity_kg REAL NOT NULL, fuel_kg REAL NOT NULL, process_kg REAL NOT NULL, material_kg REAL NOT NULL, waste_kg REAL NOT NULL,
    PRIMARY KEY (est_id, period)
);
"""


def ensure_ops_schema(conn):
    """Idempotent, so existing databases upgrade in place."""
    conn.executescript(OPS_SCHEMA)


CALC_SCHEMA = """
-- One lineage record per calculated emission figure, whichever pipeline produced it. DERIVED data: the legacy trigger and
-- twin/accounting.py remain the only definitions of the arithmetic; app/services/emission_calc.py snapshots their results with
-- the factor, methodology, scope and provenance behind each number and can re-verify them at any time.
CREATE TABLE IF NOT EXISTS Source_Scope (
    source_id INTEGER PRIMARY KEY REFERENCES Emission_Source(source_id),
    scope     INTEGER NOT NULL CHECK (scope IN (1, 2, 3))
);
CREATE TABLE IF NOT EXISTS Est_Provenance (        -- where an establishment's activity data comes from; default 'reported'
    est_id     INTEGER PRIMARY KEY REFERENCES Establishment(est_id),
    provenance TEXT NOT NULL CHECK (provenance IN ('reported', 'metered', 'simulated'))
);
CREATE TABLE IF NOT EXISTS Factor_Meta (
    factor_id  INTEGER PRIMARY KEY REFERENCES Emission_Factor(factor_id),
    version    TEXT NOT NULL,
    source_ref TEXT NOT NULL,
    geography  TEXT NOT NULL DEFAULT 'unspecified',
    note       TEXT
);
CREATE TABLE IF NOT EXISTS Emission_Calc (
    calc_id             INTEGER PRIMARY KEY AUTOINCREMENT,
    est_id              INTEGER NOT NULL REFERENCES Establishment(est_id),
    period              TEXT NOT NULL,
    origin              TEXT NOT NULL CHECK (origin IN ('legacy', 'twin')),
    ref_id              INTEGER NOT NULL,                 -- Activity_Data.activity_id (legacy) or Ops_Period.ops_id (twin)
    item                TEXT NOT NULL,                    -- the emission source: 'Coal', 'Electricity', 'fuel', 'process', ...
    scope               INTEGER NOT NULL CHECK (scope IN (1, 2, 3)),
    quantity            REAL NOT NULL,
    unit                TEXT NOT NULL,
    factor_value        REAL NOT NULL,                    -- kg CO2e per unit actually applied
    factor_id           INTEGER REFERENCES Emission_Factor(factor_id),   -- NULL when the factor is not a table row (twin constants)
    factor_ref          TEXT NOT NULL,                    -- where the factor lives: 'Emission_Factor#3' or 'twin/specs.py:FUEL_FACTORS[coal]'
    methodology         TEXT NOT NULL,
    kg_co2e             REAL NOT NULL CHECK (kg_co2e >= 0),
    provenance          TEXT NOT NULL DEFAULT 'reported' CHECK (provenance IN ('reported', 'metered', 'simulated')),
    verification_status TEXT NOT NULL DEFAULT 'unverified' CHECK (verification_status IN ('unverified', 'verified', 'rejected')),
    input_hash          TEXT NOT NULL,                    -- SHA-256 of the canonical inputs, so a later change to them is detectable
    calculated_at       TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (origin, ref_id, item)
);
CREATE INDEX IF NOT EXISTS idx_calc_est_period ON Emission_Calc (est_id, period);
CREATE TABLE IF NOT EXISTS Calc_Evidence (          -- what a verifier looked at: documents are referenced by SHA-256, never stored here
    evidence_id INTEGER PRIMARY KEY AUTOINCREMENT,
    calc_id     INTEGER NOT NULL REFERENCES Emission_Calc(calc_id),
    description TEXT NOT NULL,
    sha256      TEXT NOT NULL CHECK (length(sha256) = 64),
    attached_by TEXT NOT NULL,
    attached_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS Evidence_File (          -- the stored copy of an evidence document (optional); the bytes live in the evidence directory, named by their SHA-256
    evidence_id INTEGER PRIMARY KEY REFERENCES Calc_Evidence(evidence_id),
    sha256      TEXT NOT NULL CHECK (length(sha256) = 64),
    filename    TEXT NOT NULL,
    mime        TEXT NOT NULL,
    size_bytes  INTEGER NOT NULL CHECK (size_bytes > 0)
);
CREATE TABLE IF NOT EXISTS Calc_Review (            -- append-only decision log; a verification is only as good as the review row behind it
    review_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    calc_id     INTEGER NOT NULL REFERENCES Emission_Calc(calc_id),
    decision    TEXT NOT NULL CHECK (decision IN ('verified', 'rejected')),
    reviewer    TEXT NOT NULL,
    note        TEXT,
    input_hash  TEXT NOT NULL,                      -- the figure's input hash at the time: a later change makes the review stale
    reviewed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (decision = 'verified' OR (note IS NOT NULL AND note <> ''))
);
"""


CALC_TRIGGERS_SQLITE = """
CREATE TRIGGER IF NOT EXISTS calc_review_no_update BEFORE UPDATE ON Calc_Review BEGIN SELECT RAISE(ABORT, 'Calc_Review is append-only'); END;
CREATE TRIGGER IF NOT EXISTS calc_review_no_delete BEFORE DELETE ON Calc_Review BEGIN SELECT RAISE(ABORT, 'Calc_Review is append-only'); END;
CREATE TRIGGER IF NOT EXISTS evidence_file_no_update BEFORE UPDATE ON Evidence_File BEGIN SELECT RAISE(ABORT, 'Evidence_File is append-only'); END;
CREATE TRIGGER IF NOT EXISTS evidence_file_no_delete BEFORE DELETE ON Evidence_File BEGIN SELECT RAISE(ABORT, 'Evidence_File is append-only'); END;
CREATE TRIGGER IF NOT EXISTS calc_evidence_no_update BEFORE UPDATE ON Calc_Evidence BEGIN SELECT RAISE(ABORT, 'Calc_Evidence is append-only'); END;
CREATE TRIGGER IF NOT EXISTS calc_evidence_no_delete BEFORE DELETE ON Calc_Evidence BEGIN SELECT RAISE(ABORT, 'Calc_Evidence is append-only'); END;
"""


def ensure_calc_schema(conn):
    """Idempotent. Tables, then the one-off backfill of whatever already exists."""
    from .services import emission_calc
    conn.executescript(CALC_SCHEMA)
    if conn.dialect == "postgres":
        pgschema.install_triggers(conn, "calc")
    else:
        conn.executescript(CALC_TRIGGERS_SQLITE)
    emission_calc.seed_metadata(conn)
    emission_calc.sync(conn)


LIFECYCLE_SCHEMA = """
-- Credit lifecycle: issuance (approved by a second person) -> serial-numbered holdings -> transfer -> retirement.
-- One unit = 1 tCO2e. Holdings are immutable serial ranges: a partial transfer or retirement supersedes the old range and creates
-- new ones, so history is never edited. Every change is also a hash-chained row in Credit_Event.
CREATE TABLE IF NOT EXISTS Credit_Request (
    request_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    est_id       INTEGER NOT NULL REFERENCES Establishment(est_id),
    vintage      INTEGER NOT NULL CHECK (vintage BETWEEN 2000 AND 2200),
    quantity     INTEGER NOT NULL CHECK (quantity > 0),
    requested_by TEXT NOT NULL,
    requested_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    status       TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected')),
    decided_by   TEXT,
    decided_at   TEXT,
    note         TEXT,
    CHECK ((status = 'pending') = (decided_by IS NULL)),
    CHECK (decided_by IS NULL OR decided_by <> requested_by)          -- four eyes: nobody approves their own request
);
CREATE TABLE IF NOT EXISTS Credit_Batch (
    batch_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    est_id       INTEGER NOT NULL REFERENCES Establishment(est_id),     -- the issuer: whose emission performance backs it
    vintage      INTEGER NOT NULL CHECK (vintage BETWEEN 2000 AND 2200),
    quantity     INTEGER NOT NULL CHECK (quantity > 0),
    serial_start INTEGER NOT NULL UNIQUE CHECK (serial_start >= 1),
    serial_end   INTEGER NOT NULL UNIQUE,
    source       TEXT NOT NULL CHECK (source IN ('verified', 'simulated', 'legacy_opening')),
    request_id   INTEGER UNIQUE REFERENCES Credit_Request(request_id),
    methodology  TEXT NOT NULL,
    evidence     TEXT NOT NULL,                                          -- hash of the verified Emission_Calc records it rests on
    issued_by    TEXT NOT NULL,
    issued_at    TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (serial_end - serial_start + 1 = quantity),
    CHECK (source <> 'verified' OR request_id IS NOT NULL)               -- real issuance always has an approved request
);
CREATE TABLE IF NOT EXISTS Credit_Holding (
    holding_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id     INTEGER NOT NULL REFERENCES Credit_Batch(batch_id),
    owner_est_id INTEGER NOT NULL REFERENCES Establishment(est_id),
    serial_start INTEGER NOT NULL,
    serial_end   INTEGER NOT NULL,
    status       TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'retired', 'superseded')),
    CHECK (serial_end >= serial_start)
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_holding_active_start ON Credit_Holding (batch_id, serial_start) WHERE status = 'active';
CREATE INDEX IF NOT EXISTS idx_holding_owner ON Credit_Holding (owner_est_id, status);
CREATE TABLE IF NOT EXISTS Credit_Retirement (
    retirement_id INTEGER PRIMARY KEY AUTOINCREMENT,
    est_id        INTEGER NOT NULL REFERENCES Establishment(est_id),
    quantity      INTEGER NOT NULL CHECK (quantity > 0),
    beneficiary   TEXT NOT NULL,
    reason        TEXT NOT NULL,
    retired_by    TEXT NOT NULL,
    retired_at    TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS Integrity_Checkpoint (
    checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT NOT NULL,
    created_by    TEXT NOT NULL,
    trade_head    INTEGER NOT NULL,                  -- ledger block count covered (0 = empty)
    trade_root    TEXT NOT NULL,
    credit_head   INTEGER NOT NULL,                  -- Credit_Event id covered
    credit_root   TEXT NOT NULL,
    calc_count    INTEGER NOT NULL,
    calc_root     TEXT NOT NULL,                     -- state of Emission_Calc at that moment (mutable by design: informational once it changes)
    combined      TEXT NOT NULL UNIQUE CHECK (length(combined) = 64)
);
CREATE TABLE IF NOT EXISTS Credit_Event (
    event_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type   TEXT NOT NULL CHECK (event_type IN ('issue', 'transfer', 'retire')),
    batch_id     INTEGER NOT NULL REFERENCES Credit_Batch(batch_id),
    from_est     INTEGER REFERENCES Establishment(est_id),
    to_est       INTEGER REFERENCES Establishment(est_id),
    serial_start INTEGER NOT NULL,
    serial_end   INTEGER NOT NULL,
    quantity     INTEGER NOT NULL CHECK (quantity > 0),
    actor        TEXT NOT NULL,
    ref          TEXT,
    created_at   TEXT NOT NULL,
    prev_hash    TEXT NOT NULL CHECK (length(prev_hash) = 64),
    hash         TEXT NOT NULL UNIQUE CHECK (length(hash) = 64)
);

CREATE TABLE IF NOT EXISTS Compliance_Surrender (        -- credits surrendered (retired) to cover a year's deficit; append-only
    surrender_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    est_id        INTEGER NOT NULL REFERENCES Establishment(est_id),
    year          INTEGER NOT NULL CHECK (year BETWEEN 2000 AND 2200),
    quantity      INTEGER NOT NULL CHECK (quantity > 0),
    retirement_id INTEGER NOT NULL UNIQUE REFERENCES Credit_Retirement(retirement_id),
    surrendered_by TEXT NOT NULL,
    surrendered_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_surrender_est_year ON Compliance_Surrender (est_id, year);
CREATE TABLE IF NOT EXISTS Compliance_Statement (        -- the closed result for one establishment and year; never changed afterwards
    statement_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    est_id          INTEGER NOT NULL REFERENCES Establishment(est_id),
    year            INTEGER NOT NULL CHECK (year BETWEEN 2000 AND 2200),
    emissions_kg    REAL NOT NULL,
    allowance_kg    REAL NOT NULL,
    obligation_t    INTEGER NOT NULL,
    surrendered_t   INTEGER NOT NULL,
    unmet_t         INTEGER NOT NULL,
    surplus_t       INTEGER NOT NULL,
    carried_forward_t INTEGER NOT NULL,
    verified_share  REAL NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('compliant', 'non_compliant', 'no_report', 'no_baseline')),
    closed_by       TEXT NOT NULL,
    closed_at       TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (est_id, year)
);
CREATE TABLE IF NOT EXISTS Compliance_Penalty (          -- what a non-compliant year costs: make good in credits, pay the fee; selling is suspended meanwhile
    penalty_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    est_id        INTEGER NOT NULL REFERENCES Establishment(est_id),
    year          INTEGER NOT NULL CHECK (year BETWEEN 2000 AND 2200),
    shortfall_t   INTEGER NOT NULL CHECK (shortfall_t > 0),
    rate          REAL NOT NULL CHECK (rate >= 0),
    fee           REAL NOT NULL CHECK (fee >= 0),
    makegood_retirement_id INTEGER REFERENCES Credit_Retirement(retirement_id),
    makegood_at   TEXT,
    fee_paid_at   TEXT,
    fee_paid_by   TEXT,
    fee_note      TEXT,
    created_at    TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (est_id, year)
);
"""

LIFECYCLE_TRIGGERS_SQLITE = """
CREATE TRIGGER IF NOT EXISTS surrender_no_update BEFORE UPDATE ON Compliance_Surrender BEGIN SELECT RAISE(ABORT, 'Compliance_Surrender is immutable'); END;
CREATE TRIGGER IF NOT EXISTS surrender_no_delete BEFORE DELETE ON Compliance_Surrender BEGIN SELECT RAISE(ABORT, 'Compliance_Surrender is immutable'); END;
CREATE TRIGGER IF NOT EXISTS statement_no_update BEFORE UPDATE ON Compliance_Statement BEGIN SELECT RAISE(ABORT, 'Compliance_Statement is immutable'); END;
CREATE TRIGGER IF NOT EXISTS statement_no_delete BEFORE DELETE ON Compliance_Statement BEGIN SELECT RAISE(ABORT, 'Compliance_Statement is immutable'); END;
CREATE TRIGGER IF NOT EXISTS penalty_no_delete BEFORE DELETE ON Compliance_Penalty BEGIN SELECT RAISE(ABORT, 'penalties are never deleted'); END;
CREATE TRIGGER IF NOT EXISTS checkpoint_no_update BEFORE UPDATE ON Integrity_Checkpoint BEGIN SELECT RAISE(ABORT, 'checkpoints are immutable'); END;
CREATE TRIGGER IF NOT EXISTS checkpoint_no_delete BEFORE DELETE ON Integrity_Checkpoint BEGIN SELECT RAISE(ABORT, 'checkpoints are immutable'); END;
CREATE TRIGGER IF NOT EXISTS credit_event_no_update BEFORE UPDATE ON Credit_Event BEGIN SELECT RAISE(ABORT, 'Credit_Event is append-only'); END;
CREATE TRIGGER IF NOT EXISTS credit_event_no_delete BEFORE DELETE ON Credit_Event BEGIN SELECT RAISE(ABORT, 'Credit_Event is append-only'); END;
CREATE TRIGGER IF NOT EXISTS credit_batch_no_update BEFORE UPDATE ON Credit_Batch BEGIN SELECT RAISE(ABORT, 'Credit_Batch is immutable'); END;
CREATE TRIGGER IF NOT EXISTS credit_batch_no_delete BEFORE DELETE ON Credit_Batch BEGIN SELECT RAISE(ABORT, 'Credit_Batch is immutable'); END;
CREATE TRIGGER IF NOT EXISTS credit_retirement_no_update BEFORE UPDATE ON Credit_Retirement BEGIN SELECT RAISE(ABORT, 'Credit_Retirement is immutable'); END;
CREATE TRIGGER IF NOT EXISTS credit_retirement_no_delete BEFORE DELETE ON Credit_Retirement BEGIN SELECT RAISE(ABORT, 'Credit_Retirement is immutable'); END;
CREATE TRIGGER IF NOT EXISTS credit_holding_no_delete BEFORE DELETE ON Credit_Holding BEGIN SELECT RAISE(ABORT, 'holdings are never deleted'); END;
-- a holding can only ever go active -> retired or active -> superseded; its owner and serial range never change
CREATE TRIGGER IF NOT EXISTS credit_holding_guard BEFORE UPDATE ON Credit_Holding
WHEN OLD.status <> 'active' OR NEW.status = 'active' OR NEW.batch_id <> OLD.batch_id OR NEW.owner_est_id <> OLD.owner_est_id
     OR NEW.serial_start <> OLD.serial_start OR NEW.serial_end <> OLD.serial_end
BEGIN SELECT RAISE(ABORT, 'a holding can only be retired or superseded, once'); END;
CREATE TRIGGER IF NOT EXISTS credit_request_guard BEFORE UPDATE ON Credit_Request
WHEN OLD.status <> 'pending' OR NEW.est_id <> OLD.est_id OR NEW.vintage <> OLD.vintage OR NEW.quantity <> OLD.quantity OR NEW.requested_by <> OLD.requested_by
BEGIN SELECT RAISE(ABORT, 'a decided request cannot be changed'); END;
CREATE TRIGGER IF NOT EXISTS credit_request_no_delete BEFORE DELETE ON Credit_Request BEGIN SELECT RAISE(ABORT, 'requests are never deleted'); END;
"""


def ensure_lifecycle(conn):
    """Idempotent."""
    conn.executescript(LIFECYCLE_SCHEMA)
    if conn.dialect == "postgres":
        pgschema.install_triggers(conn, "lifecycle")
    else:
        conn.executescript(LIFECYCLE_TRIGGERS_SQLITE)
    # Balances that predate the lifecycle become labelled 'legacy_opening' batches, once; afterwards the wallet only mirrors holdings.
    from .services import credits
    if conn.in_transaction:
        conn.commit()
    conn.begin_write(credits.LOCK)
    try:
        credits.cancel_fractional_orders(conn)
        credits.adopt_legacy(conn)
    except BaseException:
        conn.rollback()
        raise
    conn.commit()


def ensure_trading_schema(conn):
    """Idempotent, so existing databases upgrade in place."""
    conn.executescript(TRADING_SCHEMA)
    if conn.dialect == "sqlite":
        # Settlement lives in services/trading.py (atomic + testable), not in a trigger; drop the old one if present.
        conn.executescript("DROP TRIGGER IF EXISTS settle_credit_transaction;")


def _schema_steps(conn):
    """Everything that brings a database to the current schema, in dependency order. Idempotent."""
    ensure_wallet_system(conn)
    ensure_report_logic(conn)
    ensure_auth_tables(conn)
    ensure_trading_schema(conn)
    ensure_ops_schema(conn)
    ensure_calc_schema(conn)
    ensure_lifecycle(conn)
    ensure_ledger(conn)
    ensure_platform_schema(conn)


def schema_fingerprint():
    """Changes whenever any schema text changes. PostgreSQL stores the value it last migrated to, so startup can tell
    'already current' (skip: DDL takes locks) from 'needs migrating'."""
    return pgschema.fingerprint(AUTH_SCHEMA, LOGIN_SCHEMA, TRADING_SCHEMA, PLATFORM_SCHEMA, ANCHOR_SCHEMA, REPORT_LOGIC_SQL,
                                LEDGER_SCHEMA, OPS_SCHEMA, CALC_SCHEMA, LIFECYCLE_SCHEMA, *[pgschema.TRIGGERS[k] for k in sorted(pgschema.TRIGGERS)])


def migrate_postgres(conn, force=False):
    """Bring a PostgreSQL database to the current schema. Safe to call from many processes at once: a session-level
    advisory lock makes the others wait, and they then find the fingerprint already current and do nothing.
    Returns True if a migration ran."""
    conn.execute("CREATE TABLE IF NOT EXISTS Schema_Meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.commit()
    want = schema_fingerprint()

    def current():
        row = conn.execute("SELECT value FROM Schema_Meta WHERE key = 'fingerprint'").fetchone()
        return row[0] if row else None

    if not force and current() == want:
        return False
    key = pgschema.lock_key("carbonx:schema")
    conn.execute_raw("SELECT pg_advisory_lock(%d)" % key)
    try:
        conn.rollback()
        if not force and current() == want:                  # someone else migrated while we waited
            return False
        _schema_steps(conn)
        pgschema.sync_sequences(conn)
        conn.execute("INSERT INTO Schema_Meta (key, value) VALUES ('fingerprint', ?) "
                     "ON CONFLICT (key) DO UPDATE SET value = excluded.value", (want,))
        conn.commit()
        return True
    finally:
        conn.rollback()
        conn.execute_raw("SELECT pg_advisory_unlock(%d)" % key)


def init_db(app):
    """Run schema safeguards once at startup."""
    path = app.config["DATABASE"]
    if dialect.is_url(path):
        missing_msg = (f"The PostgreSQL database at {dialect.redact(path)} has no CarbonX schema.\n"
                       "Create it first with:  CARBONX_DB=<url> python3 scripts/bootstrap.py   (see DEPLOY.md)")
        conn = connect(path)
        try:
            if not dialect.table_exists(conn, "Establishment"):
                raise RuntimeError(missing_msg)
            migrate_postgres(conn)
        finally:
            conn.close()
        return

    missing_msg = (f"Database not found or empty: {path}\n"
                   "Create it first with:  python3 data/seed.py --demo")
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        raise RuntimeError(missing_msg)   # don't let sqlite create a stray empty file

    conn = connect(path)
    try:
        if not dialect.table_exists(conn, "Establishment"):
            raise RuntimeError(missing_msg)
        _schema_steps(conn)
        conn.execute("PRAGMA journal_mode = WAL")   # readers don't block the single writer
    finally:
        conn.close()
