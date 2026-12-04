"""Loading real emission factors.

The factors that ship with CarbonX are illustrative (Factor_Meta.source_ref says so, and the methodology page shows it). To use a published
inventory instead - a national grid factor, an IPCC default, a supplier-specific value - import it here with its source, version and
geography. An import is all-or-nothing, never edits an old factor (the old row stays, inactive, so figures already computed keep pointing at
the value they used), and the new row becomes the active factor that new activity records pick up.

CSV columns: source_name, factor_value, effective_year, version, source_ref, geography
    source_name  must match an existing Emission_Source (electricity, diesel, ...); factor_value is kg CO2e per that source's unit
"""
import csv
import io
import math

COLUMNS = ("source_name", "factor_value", "effective_year", "version", "source_ref", "geography")


class FactorError(ValueError):
    pass


def parse_csv(text):
    rd = csv.DictReader(io.StringIO(text))
    if rd.fieldnames is None or [c.strip() for c in rd.fieldnames] != list(COLUMNS):
        raise FactorError("the first row must be exactly: " + ",".join(COLUMNS))
    return [{k.strip(): (v or "").strip() for k, v in row.items()} for row in rd]


def import_rows(conn, rows, actor):
    """Validate every row, then insert them all or none. Returns [{source, factor_id, factor_value, replaced}]. Commits."""
    if not rows:
        raise FactorError("no rows to import")
    clean, errors = [], []
    for i, r in enumerate(rows, start=2):
        try:
            name = r["source_name"].strip()
            src = conn.execute("SELECT source_id, source_name, unit FROM Emission_Source WHERE LOWER(source_name) = LOWER(?)", (name,)).fetchone()
            if src is None:
                raise FactorError(f"unknown emission source '{name[:40]}'")
            try:
                value = float(r["factor_value"])
            except (TypeError, ValueError):
                raise FactorError("factor_value must be a number")
            if not math.isfinite(value) or value <= 0 or value > 1_000_000:
                raise FactorError("factor_value must be above 0 and a plausible kg CO2e per unit")
            try:
                year = int(r["effective_year"])
            except (TypeError, ValueError):
                raise FactorError("effective_year must be a whole year")
            if not 1990 <= year <= 2200:
                raise FactorError("effective_year must be between 1990 and 2200")
            version, ref, geo = r["version"].strip(), r["source_ref"].strip(), r["geography"].strip()
            if not (1 <= len(version) <= 60 and 5 <= len(ref) <= 300 and 1 <= len(geo) <= 60):
                raise FactorError("version, source_ref (at least 5 characters, name the publication) and geography are required")
            clean.append((src, value, year, version, ref, geo))
        except FactorError as e:
            errors.append(f"line {i}: {e}")
    if errors:
        raise FactorError("; ".join(errors[:5]) + (f" (and {len(errors) - 5} more)" if len(errors) > 5 else ""))
    seen = set()
    for src, *_ in clean:
        if src["source_id"] in seen:
            raise FactorError(f"'{src['source_name']}' appears twice; import one factor per source at a time")
        seen.add(src["source_id"])
    out = []
    try:
        for src, value, year, version, ref, geo in clean:
            old = conn.execute("SELECT factor_id FROM Emission_Factor WHERE source_id = ? AND is_active = 1", (src["source_id"],)).fetchall()
            conn.execute("UPDATE Emission_Factor SET is_active = 0 WHERE source_id = ? AND is_active = 1", (src["source_id"],))
            fid = conn.execute("INSERT INTO Emission_Factor (source_id, factor_value, effective_year, is_active) VALUES (?,?,?,1)", (src["source_id"], value, year)).lastrowid
            conn.execute("INSERT INTO Factor_Meta (factor_id, version, source_ref, geography, note) VALUES (?,?,?,?,?)", (fid, version, ref, geo, f"imported by {actor}"))
            out.append({"source": src["source_name"], "unit": src["unit"], "factor_id": fid, "factor_value": value, "replaced": [r[0] for r in old]})
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    return out


def active_factors(conn):
    """What the platform is using now, with where each value comes from."""
    from .emission_calc import SOURCE_REF
    rows = conn.execute("SELECT s.source_name, s.unit, f.factor_id, f.factor_value, f.effective_year, m.version, m.source_ref, m.geography "
                        "FROM Emission_Factor f JOIN Emission_Source s ON s.source_id = f.source_id LEFT JOIN Factor_Meta m ON m.factor_id = f.factor_id "
                        "WHERE f.is_active = 1 ORDER BY s.source_name").fetchall()
    return [dict(r, illustrative=(r["source_ref"] in (None, SOURCE_REF))) for r in rows]
