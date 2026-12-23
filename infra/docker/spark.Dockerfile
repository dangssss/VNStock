# syntax=docker/dockerfile:1.7
# Spark 4.2 (pyspark) + Delta Lake 4.4 + code vnstock-batch/vnstock-speed — dùng cho master, worker và spark-submit.
# Không dùng apache/spark:* vì cần Python 3.12 khớp với workspace và chạy native trên ARM64.
FROM ghcr.io/astral-sh/uv:0.13.1 AS uv

FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps tini curl \
    && rm -rf /var/lib/apt/lists/* && useradd --create-home --uid 1000 spark
COPY --from=uv /uv /bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy \
    PATH=/opt/venv/bin:$PATH PYSPARK_PYTHON=/opt/venv/bin/python PYSPARK_DRIVER_PYTHON=/opt/venv/bin/python \
    PYTHONUNBUFFERED=1 VNSTOCK_HOME=/opt/vnstock TZ=Asia/Ho_Chi_Minh
WORKDIR /src
COPY pyproject.toml uv.lock ./
COPY libs/ libs/
COPY pipelines/ pipelines/
COPY services/ services/
# vnstock-ml (phần lõi: numpy, pandas) cho job Spark của khối ML (ADR-0013 mục 3, 4): pyspark.ml cần numpy.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --package vnstock-batch --package vnstock-speed --package vnstock-ml --extra spark \
    && ln -s "$(python -c 'import pyspark, os; print(os.path.dirname(pyspark.__file__))')" /opt/spark
# SPARK_HOME là site-packages/pyspark (root) → worker không tạo được $SPARK_HOME/work: dùng thư mục ghi được.
ENV SPARK_HOME=/opt/spark PATH=/opt/spark/bin:$PATH SPARK_WORKER_DIR=/tmp/spark-work
# Tải jar Delta + connector Kafka cho Structured Streaming (+ phụ thuộc) lúc build rồi chép vào $SPARK_HOME/jars → runtime không cần Internet,
# không cần spark.jars.packages. Đổi version Delta = đổi pin trong pipelines/*/pyproject.toml rồi build lại.
RUN python -c "from delta import configure_spark_with_delta_pip as c; from pyspark.sql import SparkSession as S; \
c(S.builder.master('local[1]').config('spark.jars.ivy','/tmp/ivy').config('spark.hadoop.fs.defaultFS','file:///'), \
  extra_packages=['org.apache.spark:spark-sql-kafka-0-10_2.13:4.2.0']).getOrCreate().stop()" \
    && cp /tmp/ivy/jars/*.jar /opt/spark/jars/ && rm -rf /tmp/ivy
COPY configs/spark/spark-defaults.conf /opt/spark/conf/spark-defaults.conf
COPY contracts/ /opt/vnstock/contracts/
COPY configs/ /opt/vnstock/configs/
WORKDIR /opt/vnstock
USER spark
ENTRYPOINT ["/usr/bin/tini", "--"]
