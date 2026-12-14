# VNStock

Theo dõi và cảnh báo thị trường chứng khoán Việt Nam theo **kiến trúc Lambda**, có lớp **ML** dự báo biến động.
Dữ liệu lấy từ DNSE (WebSocket, REST, Senses).

> Thông tin tham khảo, **không phải khuyến nghị đầu tư**.

![HLD v3 — Lambda + phạm vi điều phối của Airflow](docs/03-architecture/diagrams/solution-architecture.png)

## Stack

| Lớp | Công nghệ |
|---|---|
| Ingestion | Python collectors → **Kafka 4.3** (KRaft), topic khai báo trong `contracts/topics.yaml` |
| Speed layer | **Spark 4.2 Structured Streaming** → Delta `silver.tick` + Mongo `serving_rt` + cảnh báo |
| Batch layer | **HDFS 3.4 + Delta Lake 4.4** (bronze/silver/gold) · Spark batch · DQ + đối soát speed ↔ batch |
| Orchestration | **Airflow 3.4**: 7 DAG cho cả 4 lớp (DAG ML trở lại ở M5), nối nhau bằng Asset, chặn ngày nghỉ, pool `spark` 1 slot |
| Serving | MongoDB 9 · Elasticsearch/Kibana 8.19 · **FastAPI** |
| ML | **MLflow 3.18** (tracking + registry) · **DVC** (remote dùng chung) |
| Output | **Streamlit** · Slack (#stock-alerts, #stock-ops) · Kibana (admin) |
| Tooling | **uv** workspace · ruff · pytest · pre-commit · GitHub Actions · Docker Compose theo profile role |

## Bắt đầu

```bash
make setup        # uv + Python 3.12 + workspace + pre-commit; tạo .env
make check        # lint + validate contracts + test
make up-<role>    # da · da-kibana · ds · de-ingest · de-lake · de-airflow · de-speed (laptop 8 GB)
make airflow-check  # (khi có Airflow) nạp DagBag: lỗi import, pool
make help         # mọi lệnh
```

Ngày đầu: [onboarding](docs/guide/onboarding.md). Lệnh và RAM của từng role: [chạy theo role](docs/guide/dev-roles.md).
Bảng mọi lệnh `make` theo tình huống: [lệnh make](docs/guide/make-commands.md).
Giao diện local (cổng mặc định, đổi trong `.env` nếu bị chiếm): Streamlit :8501 · API :8000/docs · Airflow :8088 ·
Kibana :5601 · MLflow :5000 · HDFS :9870 · Spark Streaming :4040 — chi tiết ở [chạy theo role](docs/guide/dev-roles.md#giao-diện-local).

## Môi trường

| | Chạy từ | Lệnh | Tài liệu |
|---|---|---|---|
| **dev** | laptop, `main` + nhánh feature | `make up-<role>` | [chạy theo role](docs/guide/dev-roles.md) |
| **staging** | nhánh `staging` (worktree riêng), demo đồ án | `make stg-*` | [runbook demo](docs/runbook/staging-demo.md) |
| **prod** | máy chủ chung, `main` | `make up-all` | [runbook prod](docs/runbook/prod.md) |

Khác nhau ở đâu: [môi trường dev / staging / prod](docs/guide/environments.md).

## Tài liệu

| Cần | Đọc |
|---|---|
| Học hệ thống, làm việc hằng ngày | [docs/guide](docs/guide/) |
| Vận hành từng bước: demo, máy chủ, Airflow, sự cố | [docs/runbook](docs/runbook/) |
| Số đo, quan sát, sự cố đã xảy ra | [docs/log](docs/log/) |
| Bài toán, dữ liệu, kiến trúc, dashboard | [docs/01–04](docs/) · [ADR](docs/03-architecture/adr/) |
| Quy ước team (Git, Docker, API) | [working agreement](docs/team/working-agreement.md) · [CONTRIBUTING](CONTRIBUTING.md) |
| Dataset, topic, metric | [contracts](contracts/README.md) |

Bản đồ đầy đủ ("cần gì → đọc đâu"): [docs/README.md](docs/README.md).

## Cấu trúc repo

```
.
├── contracts/            # Hợp đồng dữ liệu (YAML): sources, datasets, metrics, rules, topics, api
├── configs/              # Cấu hình runtime theo môi trường (dev, staging, prod), Spark, logging — không có secret
├── docs/                 # guide · runbook · log · 01–04 thiết kế · team (xem docs/README.md)
├── infra/                # compose (theo lớp/profile), Dockerfiles, script vận hành
├── pipelines/
│   ├── ingestion/        # producer_dnse, rest_ingest, news_crawler, sector_loader
│   ├── speed/            # streaming (Spark), alerts
│   ├── batch/            # sinks, enrichment, jobs (Spark), quality
│   ├── ml/               # features, train, predict
│   └── orchestration/    # Airflow DAGs
├── services/             # api (FastAPI), app (Streamlit), notifier (Slack)
├── libs/vnstock-common/  # thư viện chung: nạp/kiểm contract, settings
├── notebooks/            # da/, ds/ — khám phá (output bị strip)
├── data/                 # dữ liệu DVC (chỉ file .dvc trong Git)
├── tests/                # test tích hợp xuyên module
└── Makefile · docker-compose.yml · pyproject.toml · uv.lock
```

## Trạng thái

Đã có đủ các tầng: ingestion, batch, speed, serving (API + Streamlit + cảnh báo), Kibana và ML (dự báo biến động 5 phiên,
MLflow `@champion`).

Airflow 3.4 điều phối cả 4 lớp bằng 7 DAG ([pipelines/orchestration](pipelines/orchestration/README.md),
vận hành: [runbook Airflow](docs/runbook/airflow.md)):
- **Ingestion:** REST DNSE hằng ngày. Vòng lặp `rest-ingest` cũ chuyển sang profile `rest-loop`, chỉ dùng khi không có Airflow.
- **Batch:** bars/market/volatility trong phiên và chốt phiên; quality và đối soát speed ↔ batch (`reconcile`).
- **Serving:** ML predict theo Asset ngay khi gold được ghi xong — DAG `vnstock_ml_daily` tạm gỡ khi dựng lại khối ML, trở lại ở M5 (ADR-0013).
- **Speed:** giám sát độ tươi `serving_rt` và lag Kafka mỗi 5 phút trong phiên.

Còn thiếu: trang Dự báo trên Streamlit.

Lịch sử (chỉ đọc):
- Tag `v0.1-poc`: PoC v1, branch `archive/v1-poc`.
- Tag `v1.0-migration`: bản đồ migrate v1 → v2. Xem bằng `git show v1.0-migration:MIGRATION.md`.
