# syntax=docker/dockerfile:1.7
# Image chung cho MỌI service Python trong workspace (ingestion, batch sinks, notifier, api, app, ml-predict).
# Build:  docker build -f infra/docker/python-service.Dockerfile --build-arg PACKAGE=vnstock-api -t vnstock/api:dev .
# Compose truyền PACKAGE (+ EXTRAS) qua build.args — xem infra/compose/*.yml.
ARG PYTHON_VERSION=3.12
FROM ghcr.io/astral-sh/uv:0.13.1 AS uv

FROM python:${PYTHON_VERSION}-slim-bookworm AS build
COPY --from=uv /uv /bin/uv
ARG PACKAGE
ARG EXTRAS=""
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /src
# lockfile + pyproject trước để cache layer phụ thuộc
COPY pyproject.toml uv.lock ./
COPY libs/ libs/
COPY pipelines/ pipelines/
COPY services/ services/
RUN --mount=type=cache,target=/root/.cache/uv \
    test -n "$PACKAGE" || (echo "build-arg PACKAGE is required" && exit 1); \
    extra_flags=""; for e in $EXTRAS; do extra_flags="$extra_flags --extra $e"; done; \
    uv sync --frozen --no-dev --no-editable --package "$PACKAGE" $extra_flags

FROM python:${PYTHON_VERSION}-slim-bookworm
ARG EXTRAS=""
# libgomp1: OpenMP mà wheel LightGBM cần (extra train của vnstock-ml); image slim không có, service khác không cần
RUN apt-get update && apt-get install -y --no-install-recommends tini curl \
        $(case " $EXTRAS " in *" train "*) echo libgomp1 ;; esac) \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app
COPY --from=build /opt/venv /opt/venv
COPY contracts/ /opt/vnstock/contracts/
COPY configs/ /opt/vnstock/configs/
# Chỗ ghi của job (ML: manifest, snapshot DQ gate). Volume Docker mới lấy quyền sở hữu của thư mục này, nên user app
# ghi được khi Airflow gắn volume ml-state vào đây (vnstock_common_tasks.ml_job).
RUN install -d -o app -g app /opt/vnstock/data
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    VNSTOCK_HOME=/opt/vnstock TZ=Asia/Ho_Chi_Minh
WORKDIR /opt/vnstock
USER app
# Commit của code trong image (image không có .git). ml truyền vào qua build.args để ghi tag git_commit của run MLflow;
# service khác để mặc định. Đặt cuối file: đổi commit chỉ làm lại lớp này, không phá cache phụ thuộc.
ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=${GIT_COMMIT}
ENTRYPOINT ["/usr/bin/tini", "--"]
