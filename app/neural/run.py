"""Command line: python -m app.neural.run --db cc.db --preset full   (writes cc.db.neural.json, which the /neural page displays)"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from app.db import connect  # noqa: E402
from app.services import neural as svc  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=os.environ.get("CARBONX_DB", "cc.db"))
    ap.add_argument("--preset", default="full", choices=sorted(svc.PRESETS))
    a = ap.parse_args()
    conn = connect(a.db)
    try:
        res = svc.run_lab(conn, a.preset, progress=lambda m, s: print(f"  {m}  [{s:.0f}s]", flush=True))
    finally:
        conn.close()
    with open(svc.cache_path(a.db), "w") as f:
        json.dump(res, f, allow_nan=False)
    print(f"{'model':16s}{'MAE':>9s}{'skill':>9s}")
    for n, m in res["pooled"].items():
        print(f"{n:16s}{m['mae']:9.4f}{m['skill_vs_persistence']:+9.3f}")
    print("wrote", svc.cache_path(a.db))


if __name__ == "__main__":
    main()
