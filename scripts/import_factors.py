"""Import published emission factors from a CSV file.

    python3 scripts/import_factors.py factors.csv --db cc.db [--actor name]

Columns: source_name,factor_value,effective_year,version,source_ref,geography   (see app/services/factors.py)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--db", default=os.environ.get("CARBONX_DB") or os.environ.get("DATABASE_URL") or "cc.db")
    ap.add_argument("--actor", default="import_factors")
    a = ap.parse_args()
    from app.db import connect
    from app.services import factors
    with open(a.csv, encoding="utf-8-sig") as f:
        rows = factors.parse_csv(f.read())
    conn = connect(a.db)
    try:
        for r in factors.import_rows(conn, rows, a.actor):
            print(f"{r['source']}: {r['factor_value']} kg CO2e per {r['unit']} (factor #{r['factor_id']}, replaced {r['replaced'] or 'nothing'})")
    except factors.FactorError as e:
        raise SystemExit(f"nothing imported: {e}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
