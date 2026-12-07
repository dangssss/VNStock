# VNStock

Theo dõi và cảnh báo thị trường chứng khoán Việt Nam theo **kiến trúc Lambda**, có lớp **ML** dự báo biến động.
Dữ liệu lấy từ DNSE (WebSocket, REST, Senses).

> Thông tin tham khảo, **không phải khuyến nghị đầu tư**.

![HLD v2](docs/03-architecture/diagrams/solution-architecture.png)

## Stack

| Lớp | Công nghệ |
|---|---|
| Ingestion | Python collectors → **Kafka 4.3** (KRaft), topic khai báo trong `contracts/topics.yaml` |
| Speed layer | **Spark 4.2 Structured Streaming** → Delta `silver.tick` + Mongo `serving_rt` + cảnh báo |
| Batch layer | **HDFS 3.4 + Delta Lake 4.4** (bronze/silver/gold) · Spark batch · **Airflow 3.4** |
| Serving | MongoDB 9 · Elasticsearch/Kibana 8.19 · **FastAPI** |
| ML | **MLflow 3.18** (tracking + registry) · **DVC** (remote dùng chung) |
| Output | **Streamlit** · Slack (#stock-alerts, #stock-ops) · Kibana (admin) |
| Tooling | **uv** workspace · ruff · pytest · pre-commit · GitHub Actions · Docker Compose theo profile role |

## Bắt đầu

```bash
make setup        # uv + Python 3.12 + workspace + pre-commit; tạo .env
make check        # lint + validate contracts + test
make up-<role>    # da · da-kibana · ds · de-ingest · de-lake · de-airflow · de-speed (laptop 8 GB)
make help         # mọi lệnh
```

Ngày đầu: [onboarding](docs/guide/onboarding.md). Lệnh và RAM của từng role: [chạy theo role](docs/guide/dev-roles.md).
Bảng mọi lệnh `make` theo tình huống: [lệnh make](docs/guide/make-commands.md).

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
| Vận hành từng bước: demo, máy chủ, sự cố | [docs/runbook](docs/runbook/) |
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
MLflow `@champion`). Airflow điều phối REST ingestion, batch, ML predict hằng ngày và giám sát speed layer
([pipelines/orchestration](pipelines/orchestration/README.md)). Còn thiếu trang Dự báo trên Streamlit.

Lịch sử (chỉ đọc):
- Tag `v0.1-poc`: PoC v1, branch `archive/v1-poc`.
- Tag `v1.0-migration`: bản đồ migrate v1 → v2. Xem bằng `git show v1.0-migration:MIGRATION.md`.
