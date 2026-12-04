"""Emission_Calc: one lineage record per calculated emission figure, whichever pipeline produced it.

The arithmetic is NOT redefined here. Two engines still own it:
  legacy   the Activity_Data -> Emission_Record trigger (quantity x the active Emission_Factor)
  twin     app/twin/accounting.emissions()
This module snapshots their results together with what a reviewer needs to trust them: the factor and where it lives,
the methodology version, the GHG scope, the provenance and verification state, and a hash of the inputs. It can then
re-derive every row from the source tables (`verify`) and detect drift in either direction:
  * an activity or operating month with no calculation record            (missing)
  * a stored figure that no longer equals a fresh recomputation           (stale: inputs or factors changed)
  * a legacy record whose factor cannot be identified in Emission_Factor  (unidentified factor)
`reconcile` compares the two pipelines for the same establishment and year, which is where they disagree today.

A recomputed figure that CHANGES resets its verification status to 'unverified': an approval is for a number, not a row.
"""
import hashlib
import json

from .. import dialect
from ..twin import specs as S
from ..twin.accounting import Activity, emissions
from . import ops

LEGACY_METHOD = "legacy-trigger-1"
TWIN_METHOD = S.METHODOLOGY_VERSION
SOURCE_REF = "illustrative default shipped with CarbonX; not an official inventory value"
SCOPE_BY_SOURCE = {"electricity": 2}          # every other legacy source is on-site combustion (scope 1)
_EPS = 1e-9


def _hash(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


def seed_metadata(conn):
    """Scope per legacy source and a version/provenance row per factor, without overwriting anything a person edited."""
    for r in conn.execute("SELECT source_id, source_name FROM Emission_Source").fetchall():
        scope = SCOPE_BY_SOURCE.get(str(r["source_name"]).strip().lower(), 1)
        conn.execute("INSERT INTO Source_Scope (source_id, scope) VALUES (?, ?) ON CONFLICT (source_id) DO NOTHING", (r["source_id"], scope))
    for r in conn.execute("SELECT factor_id, effective_year FROM Emission_Factor").fetchall():
        conn.execute("INSERT INTO Factor_Meta (factor_id, version, source_ref) VALUES (?, ?, ?) ON CONFLICT (factor_id) DO NOTHING",
                     (r["factor_id"], "legacy-%s" % r["effective_year"], SOURCE_REF))


def mark_provenance(conn, est_ids, provenance):
    """Declare where these establishments' activity data comes from (the simulators call this with 'simulated'). Caller commits."""
    for e in est_ids:
        conn.execute("INSERT INTO Est_Provenance (est_id, provenance) VALUES (?, ?) ON CONFLICT (est_id) DO UPDATE SET provenance = excluded.provenance",
                     (e, provenance))


def _provenance(conn, est_id):
    row = conn.execute("SELECT provenance FROM Est_Provenance WHERE est_id = ?", (est_id,)).fetchone()
    return row[0] if row else "reported"


# ----------------------------------------------------------------------------------------------- expected rows
def _expected_legacy(conn, est_id=None):
    out = {}
    q = """SELECT ad.activity_id, ad.est_id, ad.period, ad.quantity, er.emission_kg, s.source_id, s.source_name, s.unit,
                  COALESCE(sc.scope, 1) AS scope
           FROM Activity_Data ad
           JOIN Emission_Record er ON er.activity_id = ad.activity_id
           JOIN Emission_Source s ON s.source_id = ad.source_id
           LEFT JOIN Source_Scope sc ON sc.source_id = s.source_id"""
    args = ()
    if est_id is not None:
        q, args = q + " WHERE ad.est_id = ?", (est_id,)
    for r in conn.execute(q, args).fetchall():
        qty, kg = float(r["quantity"]), float(r["emission_kg"])
        prov = _provenance(conn, r["est_id"])
        factor = kg / qty if qty else 0.0                               # the factor that WAS applied, not the one active now
        match = conn.execute("SELECT factor_id FROM Emission_Factor WHERE source_id = ? AND ABS(factor_value - ?) < 0.000001 "
                             "ORDER BY is_active DESC, factor_id DESC LIMIT 1", (r["source_id"], factor)).fetchone()
        fid = match[0] if match else None
        out[("legacy", r["activity_id"], r["source_name"])] = dict(
            est_id=r["est_id"], period=str(r["period"]), scope=int(r["scope"]), quantity=qty, unit=r["unit"], factor_value=factor,
            factor_id=fid, factor_ref=("Emission_Factor#%d" % fid) if fid else "unidentified (no Emission_Factor row matches %.6g)" % factor,
            methodology=LEGACY_METHOD, kg_co2e=kg, provenance=prov,
            input_hash=_hash("legacy", r["activity_id"], r["source_id"], qty, kg))
    return out


def _expected_twin(conn, est_id=None):
    out = {}
    where, args = ("WHERE o.est_id = ?", (est_id,)) if est_id is not None else ("", ())
    rows = conn.execute("SELECT o.* FROM Ops_Period o %s" % where, args).fetchall()
    profiles = {}
    for r in rows:
        prof = profiles.get(r["est_id"]) or profiles.setdefault(r["est_id"], ops.get_profile(conn, r["est_id"]))
        if prof is None:
            continue
        plant = ops.plant_for(prof, prof["est_type"], r["period"])
        act = Activity(r["production_t"], r["electricity_kwh"], r["renewable_share"], r["fuel_gj"], r["raw_material_t"], r["waste_t"])
        b = emissions(act, plant)
        spec = plant.spec
        process_rate = spec.process_kg_per_t if plant.process_kg_per_t is None else plant.process_kg_per_t
        prov = _provenance(conn, r["est_id"])
        items = [("electricity", 2, act.electricity_kwh * (1 - act.renewable_share), "kWh (non-renewable)", plant.grid_factor,
                  "PlantProfile.grid_factor", b.electricity_kg),
                 ("fuel", 1, act.fuel_gj, "GJ", S.FUEL_FACTORS[plant.fuel_type], "twin/specs.py:FUEL_FACTORS[%s]" % plant.fuel_type, b.fuel_kg),
                 ("process", 1, act.production_t, "t product", process_rate, "PlantProfile.process_kg_per_t or sector default", b.process_kg),
                 ("materials", 3, act.raw_material_t, "t raw material", spec.material_kg_per_t, "twin/specs.py:sector[%s].material_kg_per_t" % spec.key, b.material_kg),
                 ("waste", 3, act.waste_t, "t waste", S.WASTE_KG_PER_T, "twin/specs.py:WASTE_KG_PER_T", b.waste_kg)]
        for item, scope, qty, unit, fv, ref, kg in items:
            out[("twin", r["ops_id"], item)] = dict(
                est_id=r["est_id"], period=r["period"], scope=scope, quantity=float(qty), unit=unit, factor_value=float(fv), factor_id=None,
                factor_ref=ref, methodology=TWIN_METHOD, kg_co2e=float(kg), provenance=prov,
                input_hash=_hash("twin", r["ops_id"], float(qty), float(fv), TWIN_METHOD))
    return out


def _stored(conn, origin=None):
    q, args = "SELECT * FROM Emission_Calc", ()
    if origin:
        q, args = q + " WHERE origin = ?", (origin,)
    return {(r["origin"], r["ref_id"], r["item"]): r for r in conn.execute(q, args).fetchall()}


def _same(row, exp):
    return (abs(row["kg_co2e"] - exp["kg_co2e"]) <= max(_EPS, 1e-9 * abs(exp["kg_co2e"])) and row["input_hash"] == exp["input_hash"]
            and row["scope"] == exp["scope"] and row["provenance"] == exp["provenance"] and row["factor_ref"] == exp["factor_ref"] and row["methodology"] == exp["methodology"])


def _diff(conn, est_id=None):
    expected = {**_expected_legacy(conn, est_id), **_expected_twin(conn, est_id)}
    stored = _stored(conn)
    if est_id is not None:
        stored = {k: v for k, v in stored.items() if v["est_id"] == est_id}
        expected = {k: v for k, v in expected.items() if v["est_id"] == est_id}
    missing = [k for k in expected if k not in stored]
    stale = [k for k in expected if k in stored and not _same(stored[k], expected[k])]
    orphans = [k for k in stored if k not in expected]
    return expected, stored, missing, stale, orphans


# ----------------------------------------------------------------------------------------------- public API
def sync(conn, est_id=None):
    """Create missing records and refresh stale ones (resetting their verification status). The caller commits.
    Returns {'created': n, 'updated': n, 'orphans': n}; orphans (a calc whose source row is gone) are reported, never deleted."""
    expected, stored, missing, stale, orphans = _diff(conn, est_id)
    cols = ("est_id", "period", "scope", "quantity", "unit", "factor_value", "factor_id", "factor_ref", "methodology", "kg_co2e",
            "provenance", "input_hash")
    for k in missing:
        e = expected[k]
        conn.execute("INSERT INTO Emission_Calc (origin, ref_id, item, %s) VALUES (?, ?, ?, %s)" % (", ".join(cols), ", ".join("?" * len(cols))),
                     (k[0], k[1], k[2], *[e[c] for c in cols]))
    for k in stale:
        e = expected[k]
        conn.execute("UPDATE Emission_Calc SET %s, verification_status = 'unverified', calculated_at = CURRENT_TIMESTAMP "
                     "WHERE origin = ? AND ref_id = ? AND item = ?" % ", ".join("%s = ?" % c for c in cols), (*[e[c] for c in cols], *k))
    return {"created": len(missing), "updated": len(stale), "orphans": len(orphans)}


def verify(conn, est_id=None):
    """Read-only audit. ok is True only when every source row has a current, identifiable calculation record."""
    expected, stored, missing, stale, orphans = _diff(conn, est_id)
    unidentified = [k for k, v in expected.items() if k[0] == "legacy" and v["factor_id"] is None]
    return {"ok": not (missing or stale or orphans or unidentified), "records": len(stored), "missing": len(missing), "stale": len(stale),
            "orphans": len(orphans), "unidentified_factor": len(unidentified),
            "examples": {"missing": missing[:3], "stale": stale[:3], "orphans": orphans[:3], "unidentified_factor": unidentified[:3]}}


def lineage(conn, calc_id):
    """Everything known about one figure, or None."""
    r = conn.execute("SELECT * FROM Emission_Calc WHERE calc_id = ?", (calc_id,)).fetchone()
    if r is None:
        return None
    d = dict(r)
    if r["factor_id"]:
        m = conn.execute("SELECT version, source_ref, geography FROM Factor_Meta WHERE factor_id = ?", (r["factor_id"],)).fetchone()
        d["factor_meta"] = dict(m) if m else None
    return d


def set_status(conn, calc_id, status):
    """Record a verifier's decision on one figure. The caller commits."""
    if status not in ("unverified", "verified", "rejected"):
        raise ValueError("status must be unverified, verified or rejected")
    cur = conn.execute("UPDATE Emission_Calc SET verification_status = ? WHERE calc_id = ?", (status, calc_id))
    if cur.rowcount != 1:
        raise ValueError("no such calculation record")


def reconcile(conn, tolerance=0.05):
    """Per establishment and year with BOTH pipelines present: scope 1+2 totals (kg CO2e) side by side.
    `agrees` is True when they differ by at most `tolerance` of the larger. The pipelines use different factor sets, so
    disagreement is expected and is the point of showing it; the twin side only covers the months recorded."""
    rows = conn.execute("""SELECT est_id, origin, SUBSTR(period, 1, 4) AS year, ROUND(SUM(kg_co2e), 2) AS kg, COUNT(*) AS n
                           FROM Emission_Calc WHERE scope IN (1, 2) GROUP BY est_id, origin, SUBSTR(period, 1, 4)""").fetchall()
    by = {}
    for r in rows:
        by.setdefault((r["est_id"], r["year"]), {})[r["origin"]] = (float(r["kg"]), int(r["n"]))
    out = []
    for (est, year), v in sorted(by.items()):
        if "legacy" in v and "twin" in v:
            a, b = v["legacy"][0], v["twin"][0]
            big = max(a, b)
            out.append({"est_id": est, "year": year, "legacy_kg": a, "twin_kg": b, "difference_kg": round(a - b, 2),
                        "relative": (abs(a - b) / big) if big else 0.0, "agrees": (abs(a - b) <= tolerance * big) if big else True})
    return out


# ----------------------------------------------------------------------------------------------- MRV: evidence and review
_HEX = set("0123456789abcdef")


class ReviewError(ValueError):
    """A refused evidence or review action (safe to show to the user)."""


def attach_evidence(conn, calc_id, description, sha256, attached_by):
    """Reference a supporting document by its SHA-256 (the file itself is kept elsewhere). Append-only. The caller commits."""
    description, attached_by, sha256 = str(description or "").strip(), str(attached_by or "").strip(), str(sha256 or "").strip().lower()
    if not description or len(description) > 300:
        raise ReviewError("a description of up to 300 characters is required")
    if not attached_by:
        raise ReviewError("an acting user is required")
    if len(sha256) != 64 or set(sha256) - _HEX:
        raise ReviewError("sha256 must be 64 hexadecimal characters")
    if conn.execute("SELECT 1 FROM Emission_Calc WHERE calc_id = ?", (calc_id,)).fetchone() is None:
        raise ReviewError("no such calculation record")
    return conn.execute("INSERT INTO Calc_Evidence (calc_id, description, sha256, attached_by) VALUES (?,?,?,?)",
                        (calc_id, description, sha256, attached_by)).lastrowid


def anomalies(conn, est_id=None, factor=3.0, min_n=6):
    """Figures far above the same establishment's own history for the same item (a prompt for the reviewer, not a verdict).
    Needs at least `min_n` figures of that item; compares with the median of the group."""
    q, args = "SELECT calc_id, est_id, origin, item, kg_co2e FROM Emission_Calc WHERE kg_co2e > 0", ()
    if est_id is not None:
        q, args = q + " AND est_id = ?", (est_id,)
    groups = {}
    for r in conn.execute(q, args).fetchall():
        groups.setdefault((r["est_id"], r["origin"], r["item"]), []).append(r)
    out = []
    for rows in groups.values():
        if len(rows) < min_n:
            continue
        vals = sorted(float(r["kg_co2e"]) for r in rows)
        mid = len(vals) // 2
        med = vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2
        out += [{"calc_id": r["calc_id"], "ratio": float(r["kg_co2e"]) / med} for r in rows if med > 0 and float(r["kg_co2e"]) > factor * med]
    return sorted(out, key=lambda a: a["calc_id"])


def review(conn, calc_id, reviewer, decision, note=None):
    """A verifier's decision on one figure. 'verified' needs supporting evidence, a reviewer who did not attach any of it, and (for a
    figure flagged by `anomalies`) an explanatory note. 'rejected' needs a note. Appends to Calc_Review and sets the status. The caller commits."""
    reviewer, note = str(reviewer or "").strip(), (str(note).strip() if note else None)
    if decision not in ("verified", "rejected"):
        raise ReviewError("decision must be verified or rejected")
    if not reviewer:
        raise ReviewError("an acting user is required")
    row = conn.execute("SELECT calc_id, input_hash, est_id FROM Emission_Calc WHERE calc_id = ?", (calc_id,)).fetchone()
    if row is None:
        raise ReviewError("no such calculation record")
    if decision == "rejected" and not note:
        raise ReviewError("a rejection needs a note")
    if decision == "verified":
        ev = conn.execute("SELECT attached_by FROM Calc_Evidence WHERE calc_id = ?", (calc_id,)).fetchall()
        if not ev:
            raise ReviewError("a figure cannot be verified without supporting evidence")
        if reviewer in {e[0] for e in ev}:
            raise ReviewError("the reviewer cannot be someone who supplied the evidence")
        if any(a["calc_id"] == calc_id for a in anomalies(conn, row["est_id"])) and not note:
            raise ReviewError("this figure is far above the establishment's own history: explain in a note why it is right")
    conn.execute("INSERT INTO Calc_Review (calc_id, decision, reviewer, note, input_hash) VALUES (?,?,?,?,?)", (calc_id, decision, reviewer, note, row["input_hash"]))
    set_status(conn, calc_id, decision)


def effectively_verified(conn, calc_id):
    """True only when the figure is marked verified AND the latest review verified exactly this figure's current inputs."""
    r = conn.execute("""SELECT c.verification_status, c.input_hash,
                               (SELECT decision FROM Calc_Review x WHERE x.calc_id = c.calc_id ORDER BY x.review_id DESC LIMIT 1) AS d,
                               (SELECT input_hash FROM Calc_Review x WHERE x.calc_id = c.calc_id ORDER BY x.review_id DESC LIMIT 1) AS h
                        FROM Emission_Calc c WHERE c.calc_id = ?""", (calc_id,)).fetchone()
    return bool(r) and r["verification_status"] == "verified" and r["d"] == "verified" and r["h"] == r["input_hash"]


# ----------------------------------------------------------------------------------------------- review queue
STATES = ("no_evidence", "awaiting", "verified", "rejected", "changed")
STATE_LABEL = {"no_evidence": "No evidence", "awaiting": "Awaiting review", "verified": "Verified", "rejected": "Rejected", "changed": "Changed since review"}

_STATE_SQL = """
SELECT c.*, e.est_name,
       (SELECT COUNT(*) FROM Calc_Evidence ev WHERE ev.calc_id = c.calc_id) AS evidence_count,
       CASE
         WHEN (SELECT x.decision FROM Calc_Review x WHERE x.calc_id = c.calc_id ORDER BY x.review_id DESC LIMIT 1) = 'verified'
              AND (SELECT x.input_hash FROM Calc_Review x WHERE x.calc_id = c.calc_id ORDER BY x.review_id DESC LIMIT 1) <> c.input_hash THEN 'changed'
         WHEN c.verification_status = 'verified'
              AND (SELECT x.decision FROM Calc_Review x WHERE x.calc_id = c.calc_id ORDER BY x.review_id DESC LIMIT 1) = 'verified' THEN 'verified'
         WHEN c.verification_status = 'rejected' THEN 'rejected'
         WHEN (SELECT COUNT(*) FROM Calc_Evidence ev WHERE ev.calc_id = c.calc_id) = 0 THEN 'no_evidence'
         ELSE 'awaiting'
       END AS state
FROM Emission_Calc c JOIN Establishment e ON e.est_id = c.est_id"""


def _filters(est_id, year, state):
    where, args = [], []
    if est_id is not None:
        where.append("est_id = ?"); args.append(est_id)
    if year:
        where.append("SUBSTR(period, 1, 4) = ?"); args.append(str(year))
    if state:
        if state not in STATES:
            raise ReviewError("unknown state")
        where.append("state = ?"); args.append(state)
    return (" WHERE " + " AND ".join(where)) if where else "", args


def queue(conn, est_id=None, year=None, state=None, limit=50, offset=0):
    """The review queue: figures with their review state, evidence count and an anomaly flag, newest first."""
    w, a = _filters(est_id, year, state)
    rows = [dict(r) for r in conn.execute("SELECT * FROM (" + _STATE_SQL + ") q" + w + " ORDER BY calc_id DESC LIMIT ? OFFSET ?", (*a, int(limit), int(offset))).fetchall()]
    flagged = {x["calc_id"] for x in anomalies(conn, est_id)}
    for r in rows:
        r["flagged"] = r["calc_id"] in flagged
        r["state_label"] = STATE_LABEL[r["state"]]
    return rows


def state_counts(conn, est_id=None, year=None):
    w, a = _filters(est_id, year, None)
    out = {s: 0 for s in STATES}
    for r in conn.execute("SELECT state, COUNT(*) FROM (" + _STATE_SQL + ") q" + w + " GROUP BY state", a).fetchall():
        out[r[0]] = int(r[1])
    return out


def attach_evidence_bulk(conn, est_id, year, description, sha256, attached_by):
    """One document that backs every figure of an establishment and year that has no evidence yet (an audit report, an annual invoice pack).
    Returns how many figures it was attached to. The caller commits."""
    ids = [r[0] for r in conn.execute("SELECT calc_id FROM (" + _STATE_SQL + ") q WHERE est_id = ? AND SUBSTR(period, 1, 4) = ? AND state = 'no_evidence' ORDER BY calc_id",
                                      (est_id, str(year))).fetchall()]
    for cid in ids:
        attach_evidence(conn, cid, description, sha256, attached_by)
    return len(ids)
