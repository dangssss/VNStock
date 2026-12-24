# 03 — Architecture (HLD v3)

![VNStock solution architecture — HLD v3: Lambda + phạm vi điều phối của Airflow](diagrams/solution-architecture.png)

Nguồn sơ đồ: [`diagrams/solution-architecture-v3.excalidraw`](diagrams/solution-architecture-v3.excalidraw) (frame v3; bản v1/v2 giữ ở
[`solution-architecture.excalidraw`](diagrams/solution-architecture.excalidraw)), mở bằng excalidraw.com.
Quyết định công nghệ và lý do: [ADR](adr/).

## 1. Thành phần → thư mục code

| Lớp (HLD) | Thành phần | Thư mục | Compose service | Profile | Owner |
|---|---|---|---|---|---|
| Ingestion | producer-dnse | `pipelines/ingestion/…/producer_dnse` | `producer-dnse` | ingest | DE |
| | rest-ingest | `…/rest_ingest` | Airflow DAG; vòng lặp `rest-ingest` khi không có Airflow | rest-loop | DE |
| | news-crawler | `…/news_crawler` | `news-crawler` | ingest | DE |
| | sector-loader | `…/sector_loader` | `sector-loader` (job) | jobs | DE |
| Bus | Kafka (KRaft, 1 broker) | `contracts/topics.yaml` | `kafka` | (luôn) | DE |
| Speed | Spark Structured Streaming | `pipelines/speed/…/streaming` | `spark-streaming` | speed | DE |
| | Alert engine | `pipelines/speed/…/alerts` | (trong streaming) | speed | DE + DA (luật) |
| Batch | hdfs-sink, es-sink | `pipelines/batch/…/sinks` | `hdfs-sink`, `es-sink` | batch | DE |
| | news-processor | `pipelines/batch/…/enrichment` | `news-processor` | batch | DE |
| | HDFS + Delta Lake | `infra/docker/hadoop` | `namenode`, `datanode` | lake | DE |
| | Spark batch jobs | `pipelines/batch/…/jobs` | `spark-master/worker` | lake | DE + DA |
| | Airflow (9 DAG, cả 4 lớp) | `pipelines/orchestration/dags` | `airflow` | orchestration | DE |
| ML | ml-trainer, registry (ADR-0013) | `pipelines/ml/…/train`, `…/governance`, `…/tracking` | `ml-train` (job), MLflow `mlflow` | jobs, ml; Airflow `vnstock_ml_training` | DS |
| | ml-features, ml-prediction, ml-monitor | `pipelines/ml/…/features/job`, `…/predict`, `…/monitor` | `ml-features` (job Spark), `ml-predict`, `ml-monitor` (job) | jobs; Airflow `vnstock_ml_daily` | DS |
| Serving | Mongo (rt + batch + app) | `contracts/datasets/*` (serving) | `mongo` | (luôn) | DE |
| | Elasticsearch / Kibana | — | `elasticsearch`, `kibana` | search | DE |
| | FastAPI | `services/api` | `api` | serving | DE |
| | Alert Notifier | `services/notifier` | `notifier` | serving | DE |
| Output | Streamlit | `services/app` | `app` | serving | DA |
| | Kibana (admin portal) | `infra/kibana` *(sẽ thêm)* | `kibana` | search | DE + DA |
| MLOps | DVC (remote: MinIO S3, bucket `vnstock-dvc`), GitHub | `data/`, `.dvc/` | `minio` (+ `minio-init`) | dvc | DS |

## 2. Stack & phiên bản (pin)

| Hạng mục | Công nghệ | Phiên bản | Ghi chú |
|---|---|---|---|
| Ngôn ngữ | Python | 3.12 | uv workspace, `uv.lock` |
| Message bus | Apache Kafka (KRaft) | 4.3.1 | `auto.create.topics=false` |
| Lake | HDFS + **Delta Lake** | Hadoop 3.4.1, delta-spark 4.4.1 | ADR-0002 |
| Xử lý | Apache Spark (Structured Streaming + batch) | 4.2.0 | ADR-0005 |
| Điều phối | Apache Airflow | 3.4.0 | ADR-0004 |
| Serving DB | MongoDB | 9.0.8 | ADR-0006 |
| Tìm kiếm / ops | Elasticsearch + Kibana | 8.19.25 | |
| Metadata DB | PostgreSQL | 17 | Airflow (+ MLflow trên prod; dev/staging: SQLite — ADR-0011) |
| ML | MLflow (tracking + registry), DVC | 3.18.0 / 3.x | ADR-0008 |
| Object storage (DVC remote) | MinIO (`coollabsio/minio`, bản build lại từ mã nguồn; image chính thức đã ngừng) | RELEASE.2025-10-15 | ADR-0008, `make data-store` |
| API / UI | FastAPI, Streamlit | ≥ 0.115 / ≥ 1.40 | |
| CI | GitHub Actions, pre-commit, ruff | — | ADR-0007 |

Đổi phiên bản = PR sửa `.env.example` / `pyproject.toml` + ghi chú lý do trong mô tả PR.

## 3. Luồng chính

1. **Realtime:** DNSE WS → `producer-dnse` → `dnse.tick.v1` → Spark Streaming → `silver.tick` (Delta) + `serving_rt` (Mongo)
   → API → Streamlit. Song song, alert engine đánh giá luật → `alerts.fired.v1` → notifier → Slack.
2. **Batch:** Kafka → `hdfs-sink` → bronze (Delta) → Airflow 15:30 → Spark jobs → gold → `serving_batch` + Parquet exports.
3. **ML** (ADR-0013): `gold.ml_features` → train walk-forward (MLflow) → `@champion`
   → Airflow `vnstock_ml_daily` (Asset `bars_1d`) → `gold.price_predictions`, `gold.sector_predictions` + `ml.predictions.v1`.
4. **Tin tức:** Senses → `news-crawler` → `news.raw.v1` → `news-processor` → `news.tagged.v1` → ES + Mongo.

## 4. Phi chức năng (tóm tắt)

| Hạng mục | Cách đáp ứng |
|---|---|
| Độ trễ giá ≤ 3 s p95 | Streaming trigger 5 s trên prod, view rt trong Mongo |
| At-least-once, không trùng | commit offset sau khi ghi; khoá `event_id` = SHA1 nội dung; Delta `MERGE` |
| Tự phục hồi | `restart: unless-stopped`, producer backoff 1→60 s, checkpoint streaming |
| Bảo mật | Mọi cổng bind `127.0.0.1` (staging ra ngoài qua Cloudflare tunnel + Access); secret chỉ trong `.env`/`.env.staging`; API key header |
| Quan sát | Log JSON → Kibana; DQ runs; Airflow UI; Slack #stock-ops |
| Tài nguyên | Profile theo role, `deploy.resources.limits` cho service nặng |
