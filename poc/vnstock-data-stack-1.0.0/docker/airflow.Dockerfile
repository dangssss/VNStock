# Airflow 3.4 + Java 17 + PySpark: chạy DAG vnstock_batch (spark-submit tại chỗ, local mode)
FROM apache/airflow:3.4.0-python3.11
USER root
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless \
 && rm -rf /var/lib/apt/lists/* && ln -s "$(dirname "$(dirname "$(readlink -f "$(command -v java)")")")" /opt/java
ENV JAVA_HOME=/opt/java PYTHONPATH=/opt/vnstock VNSTOCK_HOME=/opt/vnstock HADOOP_USER_NAME=root
USER airflow
COPY requirements-spark.txt /tmp/requirements-spark.txt
RUN pip install --no-cache-dir -r /tmp/requirements-spark.txt
COPY --chown=airflow vnstock /opt/vnstock/vnstock
COPY --chown=airflow airflow/dags /opt/vnstock/dags
