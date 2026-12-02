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

## Cấu trúc repo

```
.
├── contracts/            # Hợp đồng dữ liệu (YAML): sources, datasets (bronze/silver/gold), metrics, rules, topics, api
├── configs/              # Cấu hình runtime theo môi trường (dev, team), Spark, logging — không có secret
├── docs/
│   ├── 01-problem-framing/          # bài toán, persona, phạm vi, chỉ số thành công
│   ├── 02-data-layer/               # medallion, đặt tên, retention, DQ, data catalog (sinh tự động)
│   ├── 03-architecture/             # HLD v2, ánh xạ thành phần → code, ADR
│   ├── 04-visualization-management/ # công cụ, vòng đời dashboard, chuẩn trình bày, catalog
│   └── team/                        # vai trò, quy ước làm việc, onboarding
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

## Bắt đầu

```bash
make setup            # uv + Python 3.12 + workspace + pre-commit; tạo .env
make check            # lint + validate contracts + test
make help             # mọi lệnh
make up-<role>        # da · da-kibana · ds · de-ingest · de-lake · de-airflow · de-speed · load · all
make mem              # RAM VM Docker + từng container
```

### Laptop 8 GB: chạy theo role

`make up-<role>` dừng các service vnstock ngoài role rồi bật role đó. Ví dụ: DA ~0,6 GB, DS ~0,4 GB,
DE realtime ~1,9 GB (đo thật). Spark chạy local mode trong container job/streaming.

```bash
make data-pull && make up-da && make seed-da      # DA: Mongo + API + Streamlit, dữ liệu từ bản dump của máy chủ prod
make up-ds                                        # DS: MLflow (SQLite); dữ liệu Parquet qua DVC
make up-de-speed                                  # DE realtime: Kafka, HDFS, Spark streaming local, cảnh báo, API, app
make load-mode                                    # nạp dữ liệu lớn: chỉ Kafka, Mongo, HDFS, sink
```

Bảng RAM đầy đủ: [quy ước làm việc §2](docs/team/working-agreement.md#2-docker).

### Staging: demo đồ án (1 server, 3 người)

Nhánh `staging` chạy trong worktree riêng, project `vnstock-staging` (secret `.env.staging`, volume và image riêng),
phát lại một phiên đã chụp để demo cả ngoài giờ. Client vào Streamlit, DS vào MLflow (có đăng nhập), DE SSH; truy
cập qua Tailscale (~2,9 GB RAM).

```bash
make stg-release && make stg-worktree              # (thư mục dev) staging = main, worktree ../<repo>-staging
make stg-snapshot && make mongo-dump               # (thư mục dev, 1 lần) dữ liệu cho staging
cp .env.staging.example .env.staging               # đổi mọi change-me
cd ../<repo>-staging && make stg-init && make stg-up && make stg-tailscale
```

Runbook và kịch bản 15 phút: [staging](docs/team/staging.md). Ba môi trường dev / staging / prod:
[quy ước làm việc §1](docs/team/working-agreement.md#1-version-control-git--dvc--mlflow).

### Prod: toàn bộ stack (máy chủ chung ≥ 12 GB)

```bash
make build                                        # build mọi image vnstock/* (10 image)
make up-all                                       # ~9 GB RAM; .env: SPARK_MASTER=spark://spark-master:7077 (xem .env.example)
make init                                         # topic Kafka theo contracts/topics.yaml
make kibana                                       # dashboard Kibana (profile search)
make spark-job J=sectors                          # bảng ngành → silver.sector_map (sau khi sector-loader chạy)
make spark-job J=bars ARGS="--since 2000-01-01"   # lần đầu: nạp toàn bộ nến ngày vào Mongo cho biểu đồ
make smoke                                        # API health + xếp hạng
```

| Giao diện | Địa chỉ (máy local) |
|---|---|
| Streamlit (9 trang) | http://localhost:8501 (`APP_PASSWORD`) |
| API (OpenAPI `/docs`) | http://localhost:8000/docs (`X-API-Key: API_KEY`) |
| Kibana · Airflow · Spark · HDFS | :5601 · :8088 · :8080 · `HDFS_UI_PORT` |

Nạp dữ liệu lớn lần đầu (lịch sử nến `rest_ingest history`, ~3,5 triệu nến): chạy `make load-mode`
trước, để ES, Kibana và Spark streaming không tranh RAM với Kafka và sink.

Lịch batch (Airflow: `vnstock_batch_daily`, `_intraday`, `vnstock_sectors_weekly`, `vnstock_quality_daily`,
`vnstock_lake_maintenance`) đọc từ `configs/env/*.yaml → batch.schedules`.

Chi tiết: [onboarding](docs/team/onboarding.md) · [quy ước làm việc](docs/team/working-agreement.md) ·
[vai trò](docs/team/roles-and-ownership.md) · [contracts](contracts/README.md) · [CONTRIBUTING](CONTRIBUTING.md)

## Trạng thái

Đủ các tầng: ingestion, batch, speed, serving (API + Streamlit + cảnh báo), Kibana, ML (dự báo biến động 5 phiên,
MLflow `@champion`). Còn thiếu: DAG predict hằng ngày, trang Dự báo trên Streamlit.

Lịch sử (chỉ đọc): tag `v0.1-poc` (PoC v1, branch `archive/v1-poc`) · tag `v1.0-migration` (bản đồ migrate v1 → v2,
công cụ nạp dữ liệu v1: `git show v1.0-migration:MIGRATION.md`).
