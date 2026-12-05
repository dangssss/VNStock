# Image Spark: Python 3.11 (PySpark 3.5 hỗ trợ tới 3.11) + Java 17 + jar Kafka. Dùng cho speed-stream.
FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless curl procps \
 && rm -rf /var/lib/apt/lists/* && ln -s "$(dirname "$(dirname "$(readlink -f "$(command -v java)")")")" /opt/java
ENV JAVA_HOME=/opt/java PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/opt/vnstock PIP_NO_CACHE_DIR=1 \
    PYSPARK_PYTHON=python3 HADOOP_USER_NAME=root
WORKDIR /opt/vnstock
COPY requirements-spark.txt .
RUN pip install -r requirements-spark.txt
COPY docker/spark-jars.txt /tmp/spark-jars.txt
RUN mkdir -p /opt/spark-jars && cd /opt/spark-jars && grep -v '^#' /tmp/spark-jars.txt | while IFS=: read -r g a v; do \
      p="$(echo "$g" | tr . /)/$a/$v/$a-$v.jar"; \
      curl -fsSLO "https://repo1.maven.org/maven2/$p" && curl -fsSL "https://repo1.maven.org/maven2/$p.sha1" -o "$a-$v.jar.sha1" \
      && echo "$(cut -c1-40 "$a-$v.jar.sha1")  $a-$v.jar" | sha1sum -c - && rm "$a-$v.jar.sha1" || exit 1; \
    done && ls -la /opt/spark-jars
COPY vnstock ./vnstock
RUN useradd --create-home --uid 1000 app && mkdir -p /checkpoints && chown -R app /opt/vnstock /checkpoints
USER app
