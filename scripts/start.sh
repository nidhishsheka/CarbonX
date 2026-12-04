#!/bin/sh
# Production entry point (Render, Docker, or any Linux host).
set -eu
cd "$(dirname "$0")/.."

: "${SECRET_KEY:?SECRET_KEY must be set}"

"${PYTHON:-python3}" scripts/bootstrap.py

# Workers: one for SQLite (it allows a single writer anyway) and two for PostgreSQL (real concurrency). A small instance has
# little memory (pandas + scikit-learn are loaded), so keep it low there; threads give concurrency for page loads either way.
# --preload creates the app once (and runs the schema check once) before the workers fork.
case "${CARBONX_DB:-${DATABASE_URL:-}}" in
    postgres://*|postgresql://*) default_workers=2 ;;
    *) default_workers=1 ;;
esac
exec gunicorn wsgi:app \
    --bind "0.0.0.0:${PORT:-10000}" \
    --workers "${WEB_CONCURRENCY:-$default_workers}" \
    --threads "${GUNICORN_THREADS:-4}" \
    --timeout 60 \
    --preload \
    --access-logfile -
