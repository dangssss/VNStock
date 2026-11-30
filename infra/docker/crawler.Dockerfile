# syntax=docker/dockerfile:1.7
# news-crawler cần Chromium (Playwright) → image riêng, nặng ~1 GB. Không dùng chung python-service.
FROM ghcr.io/astral-sh/uv:0.13.1 AS uv

FROM python:3.12-slim-bookworm
COPY --from=uv /uv /bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 VNSTOCK_HOME=/opt/vnstock TZ=Asia/Ho_Chi_Minh
WORKDIR /src
COPY pyproject.toml uv.lock ./
COPY libs/ libs/
COPY pipelines/ pipelines/
COPY services/ services/
# libatomic1: driver Node của Playwright cần trên ARM64
RUN --mount=type=cache,target=/root/.cache/uv \
    apt-get update && apt-get install -y --no-install-recommends libatomic1 tini \
    && uv sync --frozen --no-dev --no-editable --package vnstock-ingestion --extra crawler \
    && python -m playwright install --with-deps chromium \
    && rm -rf /var/lib/apt/lists/* /src
COPY contracts/ /opt/vnstock/contracts/
COPY configs/ /opt/vnstock/configs/
WORKDIR /opt/vnstock
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["python", "-m", "vnstock_ingestion.news_crawler"]
