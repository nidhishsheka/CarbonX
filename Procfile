web: gunicorn "app:create_app()" --bind 0.0.0.0:${PORT:-8000} --workers 2
api: gunicorn "app:create_app(service='api')" --bind 0.0.0.0:${PORT:-8001} --workers 2
worker: python -m app.platform.worker
