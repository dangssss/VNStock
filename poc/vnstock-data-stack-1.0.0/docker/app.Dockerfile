# Image Python 3.12: producer-dnse, rest-ingest, hdfs-sink, alert-notifier, ds-api, vnstock-app
FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/opt/vnstock PIP_NO_CACHE_DIR=1
WORKDIR /opt/vnstock
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY dnse_crawl ./dnse_crawl
COPY vnstock ./vnstock
RUN useradd --create-home --uid 1000 app && mkdir -p /state && chown -R app /opt/vnstock /state
USER app
