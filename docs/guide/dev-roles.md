# Chạy theo role trên laptop (dev)

Cả stack cần khoảng 9 GB, trong khi VM Docker của laptop chỉ có 8 GB. Vì vậy mỗi role có một preset riêng:
`make up-<role>` dừng các service vnstock ngoài role rồi bật đúng role đó. Các stack Docker khác của bạn không bị đụng tới.

| Role | Lệnh | Bật | RAM | Mở |
|---|---|---|---|---|
| DA | `make data-pull && make up-da && make seed-da` | Mongo, API, Streamlit | ~0,6 GB | App :8501 · `uv run jupyter lab` |
| DA làm dashboard | `make up-da-kibana` | + Kafka, ES, Kibana, es-sink | ~2,4 GB | Kibana :5601 |
| DS | `make up-ds` · `make data-pull` | MLflow (SQLite) | ~0,4 GB | MLflow :5000 · `uv run jupyter lab` |
| DE ingestion | `make up-de-ingest && make topics` | Kafka, Mongo, HDFS, producer, rest-ingest (vòng lặp, profile `rest-loop`), crawler, hdfs-sink, news-processor | ~2,3 GB | HDFS `HDFS_UI_PORT` |
| DE batch | `make up-de-lake && make topics` · job: `make spark-job J=…` | Kafka, Mongo, HDFS, hdfs-sink, news-processor | ~1,4 GB (+2 GB/job) | HDFS `HDFS_UI_PORT` |
| DE kiểm DAG | `make up-de-airflow` | Mongo, HDFS, Airflow, Postgres | ~2,5 GB (ước) | Airflow :8088 (`make airflow-password`) |
| DE realtime | `make up-de-speed && make topics` | Kafka, Mongo, HDFS, Spark streaming, alert-engine, notifier, API, Streamlit | ~1,9 GB | API :8000/docs · App :8501 |
| Nạp dữ liệu lớn | `make load-mode` | như DE batch | ~1,4 GB | |

Số đo và điều kiện đo: [log 2026-12-01](../log/2026-12-01-ram-presets.md). Toàn bộ stack (`make up-all`) chỉ chạy trên
prod: [runbook prod](../runbook/prod.md).

## Lệnh hay dùng

```bash
make mem                      # RAM của VM Docker và từng container
make roles                    # bảng role → profile
make up PROFILES="ml search"  # cộng thêm profile vào role đang chạy
make spark-job J=bars         # job Spark (local mode, container --memory 2g)
make job J=sector-loader      # job một lần (profile jobs)
make help                     # mọi lệnh
```

Bảng đầy đủ theo tình huống: [lệnh make](make-commands.md).

## Spark trên laptop

Laptop chạy Spark ở **local mode** (`SPARK_MASTER=local[2]`) ngay trong container job hoặc streaming, không có master
và worker (tiết kiệm ~1,2 GB). Job Spark chạy trong container `--memory 2g` (`JOB_MEM`), heap 1 GB (`JOB_DRIVER_MEM`).
Trong lúc chạy job, preset cần thêm khoảng 2 GB.

## Dữ liệu cho role không tự chạy pipeline

- **DA:** máy chủ prod chạy `make mongo-dump`, `dvc add` rồi `make data-push`. DA chạy
  `make data-pull && make up-da && make seed-da` để có Mongo giống prod.
- **DS:** dùng Parquet export của gold qua DVC (`make data-pull`).

## Giao diện local

| Giao diện | Địa chỉ | Đăng nhập |
|---|---|---|
| Streamlit (9 trang) | http://localhost:8501 | `APP_PASSWORD` |
| API (OpenAPI) | http://localhost:8000/docs | header `X-API-Key: API_KEY` |
| MLflow | http://localhost:5000 | |
| Kibana · Airflow · Spark · HDFS | :5601 · :8088 · :8080 · `HDFS_UI_PORT` | Airflow: `make airflow-password` |

Mọi cổng chỉ bind `127.0.0.1`. Cách mở ra ngoài máy cho buổi demo: [runbook truy cập staging](../runbook/staging-access.md).
