FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY requirements-prod.txt .
RUN pip install -r requirements-prod.txt
# Real-chain anchoring needs web3 (large). Opt in:  docker build --build-arg WITH_CHAIN=1 .
ARG WITH_CHAIN=0
COPY requirements-chain.txt .
RUN if [ "$WITH_CHAIN" = "1" ]; then pip install -r requirements-chain.txt; fi

COPY . .
RUN useradd --create-home --uid 10001 app \
 && mkdir -p /var/data && chown -R app:app /app /var/data
USER app

# Mount a volume at /var/data to keep the database. Set SECRET_KEY and ADMIN_PASSWORD at run time.
ENV CARBONX_DB=/var/data/cc.db \
    PORT=10000
EXPOSE 10000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/healthz' % os.environ.get('PORT','10000'), timeout=4)"

CMD ["sh", "scripts/start.sh"]
