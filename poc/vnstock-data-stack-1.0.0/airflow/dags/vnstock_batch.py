"""Batch layer: Airflow điều phối Spark tính lại batch views từ master dataset trên HDFS.

Lịch: 15:20 giờ VN các ngày giao dịch (sau khi rest-ingest chốt nến ngày lúc 15:05), thử lại 3 lần, mỗi lần cách 5 phút.
Chạy tay (nút Trigger) sau lần nạp dữ liệu lịch sử đầu tiên.
  wait_hdfs_sink    chờ hdfs-sink ghi hết dữ liệu nến đang có trong Kafka (tối đa 30 phút, quá thì vẫn chạy tiếp)
  spark_batch_views spark-submit vnstock/spark/batch_views.py: master -> views (Parquet) -> MongoDB Batch View
"""

from __future__ import annotations

import os
from datetime import timedelta

import pendulum
from airflow.providers.standard.operators.bash import BashOperator
from airflow.providers.standard.sensors.python import PythonSensor
from airflow.sdk import DAG

CODE = os.environ.get("VNSTOCK_HOME", "/opt/vnstock")
SPARK_SUBMIT = (
    f"cd {CODE} && spark-submit --master ${{SPARK_MASTER:-local[2]}} --driver-memory ${{SPARK_DRIVER_MEMORY:-1g}} "
    f"--conf spark.sql.session.timeZone=Asia/Ho_Chi_Minh vnstock/spark/batch_views.py"
)


def hdfs_sink_caught_up() -> bool:
    """Độ trễ của consumer group hdfs-sink trên dnse.bars bằng 0 thì master dataset đã có đủ nến."""
    from kafka import KafkaAdminClient, KafkaConsumer

    bootstrap = os.environ.get("KAFKA_BOOTSTRAP", "kafka:29092")
    committed = KafkaAdminClient(bootstrap_servers=bootstrap).list_consumer_group_offsets("hdfs-sink")
    consumer = KafkaConsumer(bootstrap_servers=bootstrap)
    parts = [tp for tp in committed if tp.topic == "dnse.bars"]
    if not parts:
        return True  # chưa có nến nào đi qua Kafka
    ends = consumer.end_offsets(parts)
    lag = sum(ends[tp] - committed[tp].offset for tp in parts)
    print(f"hdfs-sink còn {lag} bản ghi dnse.bars chưa ghi xuống master dataset")
    return lag <= 0


with DAG(
    dag_id="vnstock_batch",
    schedule="20 15 * * 1-5",
    start_date=pendulum.datetime(2026, 11, 1, tz="Asia/Ho_Chi_Minh"),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 3, "retry_delay": timedelta(minutes=5)},
    tags=["vnstock", "batch"],
    doc_md=__doc__,
) as dag:
    wait = PythonSensor(
        task_id="wait_hdfs_sink",
        python_callable=hdfs_sink_caught_up,
        poke_interval=60,
        timeout=1800,
        mode="reschedule",
        soft_fail=True,
    )
    views = BashOperator(
        task_id="spark_batch_views",
        bash_command=SPARK_SUBMIT,
        trigger_rule="none_failed",
        execution_timeout=timedelta(hours=1),
    )
    wait >> views
