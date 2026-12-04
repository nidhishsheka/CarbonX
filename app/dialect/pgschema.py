"""PostgreSQL-only parts of the schema: triggers (as plpgsql functions), extensions, sequences, ordering of tables.

Tables, indexes and views are NOT repeated here: they are the same SQL text the SQLite path uses, run through
translate.py. Triggers cannot be translated mechanically (SQLite's `BEGIN ... END` bodies, `WHEN EXISTS (subquery)`,
`RAISE(ABORT, ...)`), so each one is written once more, in plpgsql, next to a note on how it differs.

Differences worth knowing when reading these:
  * PostgreSQL forbids sub-queries in a trigger's WHEN clause, so `credit_tx_locked_*` test for a ledger block INSIDE the
    function body instead of in WHEN. Behaviour is identical: the trigger still does nothing unless a block exists.
  * RAISE(ABORT, msg) is a constraint failure in SQLite; here it is RAISE EXCEPTION with ERRCODE 23000
    (integrity_constraint_violation) so the driver raises the same class of error (IntegrityError).
  * ROUND(x, 10) on a double needs a trip through NUMERIC in PostgreSQL; the result is cast back to double precision.
"""
import hashlib
import re

from .translate import split_statements

def lock_key(name):
    """A stable signed 64-bit key for pg_advisory_*lock, derived from a human-readable lock name."""
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "big", signed=True)


NOW_TEXT = "to_char(now() AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS')"

_AUTO_EMISSION = """
CREATE OR REPLACE FUNCTION cx_auto_emission_record() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    INSERT INTO Emission_Record (activity_id, emission_kg)
    SELECT NEW.activity_id, NEW.quantity * ef.factor_value
    FROM Emission_Factor ef
    WHERE ef.source_id = NEW.source_id AND ef.is_active = 1;
    RETURN NULL;
END $$;
DROP TRIGGER IF EXISTS auto_emission_record ON Activity_Data;
CREATE TRIGGER auto_emission_record AFTER INSERT ON Activity_Data
    FOR EACH ROW EXECUTE FUNCTION cx_auto_emission_record();
"""

_SYNC_WALLET = """
-- Retired in Phase 12: the wallet is a projection of the serial holdings, no longer minted from the allowance surplus.
DROP TRIGGER IF EXISTS sync_wallet_from_credit ON Carbon_Credit;
DROP FUNCTION IF EXISTS cx_sync_wallet_from_credit();
"""

_UPDATE_CREDIT = """
CREATE OR REPLACE FUNCTION cx_update_carbon_credit() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE target integer;
BEGIN
    SELECT est_id INTO target FROM Activity_Data WHERE activity_id = NEW.activity_id;
    UPDATE Carbon_Credit
    SET credit = (SELECT carbon_credit FROM Carbon_Report_View WHERE est_id = target)
    WHERE est_id = target;
    UPDATE Carbon_Credit
    SET status = CASE WHEN credit > 0 THEN 'Surplus' WHEN credit < 0 THEN 'Deficit' ELSE 'Neutral' END
    WHERE est_id = target;
    RETURN NULL;
END $$;
DROP TRIGGER IF EXISTS update_carbon_credit ON Emission_Record;
CREATE TRIGGER update_carbon_credit AFTER INSERT ON Emission_Record
    FOR EACH ROW EXECUTE FUNCTION cx_update_carbon_credit();
"""

_LEDGER = """
CREATE OR REPLACE FUNCTION cx_trade_block_append_only() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'Trade_Block is append-only' USING ERRCODE = '23000';
END $$;
DROP TRIGGER IF EXISTS trade_block_no_update ON Trade_Block;
CREATE TRIGGER trade_block_no_update BEFORE UPDATE ON Trade_Block
    FOR EACH ROW EXECUTE FUNCTION cx_trade_block_append_only();
DROP TRIGGER IF EXISTS trade_block_no_delete ON Trade_Block;
CREATE TRIGGER trade_block_no_delete BEFORE DELETE ON Trade_Block
    FOR EACH ROW EXECUTE FUNCTION cx_trade_block_append_only();

CREATE OR REPLACE FUNCTION cx_credit_tx_locked_update() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM Trade_Block WHERE transaction_id = OLD.transaction_id) THEN
        RAISE EXCEPTION 'Ledgered transactions cannot be modified' USING ERRCODE = '23000';
    END IF;
    RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS credit_tx_locked_update ON Credit_Transaction;
CREATE TRIGGER credit_tx_locked_update
    BEFORE UPDATE OF seller_est_id, buyer_est_id, credit_amount, price_per_credit, total_amount ON Credit_Transaction
    FOR EACH ROW EXECUTE FUNCTION cx_credit_tx_locked_update();

CREATE OR REPLACE FUNCTION cx_credit_tx_locked_delete() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM Trade_Block WHERE transaction_id = OLD.transaction_id) THEN
        RAISE EXCEPTION 'Ledgered transactions cannot be deleted' USING ERRCODE = '23000';
    END IF;
    RETURN OLD;
END $$;
DROP TRIGGER IF EXISTS credit_tx_locked_delete ON Credit_Transaction;
CREATE TRIGGER credit_tx_locked_delete BEFORE DELETE ON Credit_Transaction
    FOR EACH ROW EXECUTE FUNCTION cx_credit_tx_locked_delete();
"""

def _immutable(table, trig, fn, msg, events=("UPDATE", "DELETE")):
    out = ["CREATE OR REPLACE FUNCTION %s() RETURNS trigger LANGUAGE plpgsql AS $$\nBEGIN\n    RAISE EXCEPTION '%s' USING ERRCODE = '23000';\nEND $$;" % (fn, msg)]
    for ev in events:
        out.append("DROP TRIGGER IF EXISTS %s_no_%s ON %s;\nCREATE TRIGGER %s_no_%s BEFORE %s ON %s\n    FOR EACH ROW EXECUTE FUNCTION %s();"
                   % (trig, ev.lower(), table, trig, ev.lower(), ev, table, fn))
    return "\n".join(out)


_CALC = "\n".join([
    _immutable("Calc_Review", "calc_review", "cx_calc_review_append_only", "Calc_Review is append-only"),
    _immutable("Calc_Evidence", "calc_evidence", "cx_calc_evidence_append_only", "Calc_Evidence is append-only"),
    _immutable("Evidence_File", "evidence_file", "cx_evidence_file_append_only", "Evidence_File is append-only"),
])

_LIFECYCLE = "\n".join([
    _immutable("Integrity_Checkpoint", "checkpoint", "cx_checkpoint_immutable", "checkpoints are immutable"),
    _immutable("Credit_Event", "credit_event", "cx_credit_event_append_only", "Credit_Event is append-only"),
    _immutable("Credit_Batch", "credit_batch", "cx_credit_batch_immutable", "Credit_Batch is immutable"),
    _immutable("Credit_Retirement", "credit_retirement", "cx_credit_retirement_immutable", "Credit_Retirement is immutable"),
    _immutable("Compliance_Surrender", "surrender", "cx_surrender_immutable", "Compliance_Surrender is immutable"),
    _immutable("Compliance_Statement", "statement", "cx_statement_immutable", "Compliance_Statement is immutable"),
    _immutable("Compliance_Penalty", "penalty", "cx_penalty_nodelete", "penalties are never deleted", events=("DELETE",)),
    _immutable("Credit_Holding", "credit_holding", "cx_credit_holding_nodelete", "holdings are never deleted", events=("DELETE",)),
    _immutable("Credit_Request", "credit_request", "cx_credit_request_nodelete", "requests are never deleted", events=("DELETE",)),
    """
CREATE OR REPLACE FUNCTION cx_credit_holding_guard() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF OLD.status <> 'active' OR NEW.status = 'active' OR NEW.batch_id <> OLD.batch_id OR NEW.owner_est_id <> OLD.owner_est_id
       OR NEW.serial_start <> OLD.serial_start OR NEW.serial_end <> OLD.serial_end THEN
        RAISE EXCEPTION 'a holding can only be retired or superseded, once' USING ERRCODE = '23000';
    END IF;
    RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS credit_holding_guard ON Credit_Holding;
CREATE TRIGGER credit_holding_guard BEFORE UPDATE ON Credit_Holding FOR EACH ROW EXECUTE FUNCTION cx_credit_holding_guard();

CREATE OR REPLACE FUNCTION cx_credit_request_guard() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF OLD.status <> 'pending' OR NEW.est_id <> OLD.est_id OR NEW.vintage <> OLD.vintage OR NEW.quantity <> OLD.quantity
       OR NEW.requested_by <> OLD.requested_by THEN
        RAISE EXCEPTION 'a decided request cannot be changed' USING ERRCODE = '23000';
    END IF;
    RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS credit_request_guard ON Credit_Request;
CREATE TRIGGER credit_request_guard BEFORE UPDATE ON Credit_Request FOR EACH ROW EXECUTE FUNCTION cx_credit_request_guard();
"""])

TRIGGERS = {
    "emission": _AUTO_EMISSION,       # needs Activity_Data, Emission_Record, Emission_Factor
    "wallet": _SYNC_WALLET,           # needs Carbon_Credit, Credit_Wallet, Credit_Ledger
    "credit": _UPDATE_CREDIT,         # needs the Carbon_Report_View view
    "ledger": _LEDGER,                # needs Trade_Block, Credit_Transaction
    "calc": _CALC,                    # needs Calc_Review, Calc_Evidence
    "lifecycle": _LIFECYCLE,          # needs the Credit_* lifecycle tables
}


def install_triggers(conn, *names):
    """(Re)create the named trigger groups; with no names, all that can be created now. Idempotent."""
    for name in names or TRIGGERS:
        conn.execute_raw(TRIGGERS[name])


def ensure_extensions(conn):
    conn.execute_raw("CREATE EXTENSION IF NOT EXISTS citext")


_LEADING_NOISE = re.compile(r"^(?:\s+|--[^\n]*(?:\n|$)|/\*.*?\*/)*", re.S)


def _head(statement):
    """The statement without leading whitespace and comments (a script's comment lines attach to the next statement)."""
    return statement[_LEADING_NOISE.match(statement).end():]


def order_statements(statements):
    """SQLite lets a table reference one that is created later and (with foreign keys off) accepts rows in any order;
    PostgreSQL does neither. Returns the statements as: CREATE TABLEs in dependency order, then INSERTs sorted so a table's
    rows come after the rows of every table it references (stable within a table), then everything else."""
    creates, inserts, others = [], [], []
    for st in statements:
        st = _head(st)
        m = re.match(r"\s*CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?\"?(\w+)\"?", st, re.I)
        if m:
            deps = {d.lower() for d in re.findall(r"REFERENCES\s+\"?(\w+)\"?", st, re.I)} - {m.group(1).lower()}
            creates.append((m.group(1).lower(), deps, st))
        elif re.match(r"\s*INSERT\s+INTO", st, re.I):
            inserts.append(st)
        else:
            others.append(st)
    ordered, done, pending = [], [], list(creates)
    names = {c[0] for c in creates}
    while pending:
        progressed = False
        for item in list(pending):
            name, deps, st = item
            if (deps & names) <= set(done):
                ordered.append(st)
                done.append(name)
                pending.remove(item)
                progressed = True
        if not progressed:
            raise ValueError("circular REFERENCES between: %s" % ", ".join(sorted(c[0] for c in pending)))
    rank = {n: i for i, n in enumerate(done)}

    def table_of(st):
        m = re.match(r"\s*INSERT\s+INTO\s+\"?(\w+)\"?", st, re.I)
        return rank.get(m.group(1).lower(), len(rank))

    inserts.sort(key=table_of)                         # list.sort is stable
    return ordered + inserts + others


def load_script(conn, *scripts):
    """Run SQLite-dialect schema/data scripts on PostgreSQL as ONE transaction, in an order PostgreSQL accepts."""
    stmts = []
    for script in scripts:
        stmts.extend(split_statements(script))
    stmts = [s for s in stmts if not re.match(r"CREATE\s+TRIGGER", _head(s), re.I)]    # triggers are written per dialect
    conn.executescript(";\n".join(order_statements(stmts)))


def sync_sequences(conn):
    """After rows are inserted with explicit ids (seed data), move every identity sequence past the largest id, or the
    next INSERT without an id would collide."""
    rows = conn.execute(
        "SELECT c.relname AS t, a.attname AS col FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
        "JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum > 0 AND NOT a.attisdropped "
        "WHERE n.nspname = current_schema() AND c.relkind = 'r' AND a.attidentity <> ''").fetchall()
    for r in rows:
        t, col = r["t"], r["col"]
        conn.execute_raw(
            "SELECT setval(pg_get_serial_sequence('%s', '%s'), COALESCE((SELECT MAX(%s) FROM %s), 0) + 1, false)" % (t, col, col, t))


def fingerprint(*texts):
    """Hash of every schema text; changes whenever the schema code does (so startup knows whether to migrate)."""
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
    return h.hexdigest()[:16]
