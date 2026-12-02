# infra/ — hạ tầng cho dev, staging và prod

**Owner:** DE-1 (platform). Điểm vào duy nhất: `docker-compose.yml` ở gốc repo (include các file dưới đây) + `Makefile`.
Không chạy `docker compose up` trần: dùng `make up-<role>` (preset theo role, VM Docker 8 GB) hoặc `make stg-*` (staging).

```
infra/
├── compose/
│   ├── core.yml           # kafka [bus] · mongo [store] · elasticsearch, kibana [search] · postgres [orchestration]
│   ├── lake.yml           # namenode, datanode [lake] · spark-master, spark-worker [spark-cluster — prod]
│   ├── orchestration.yml  # airflow [orchestration]
│   ├── ml.yml             # mlflow [ml] · ml-train, ml-predict [jobs]
│   ├── pipelines.yml      # producer-dnse, rest-ingest, news-crawler [ingest] · spark-streaming, alert-engine [speed]
│   │                      # hdfs-sink, news-processor [batch] · es-sink [search] · sector-loader [jobs]
│   ├── serving.yml        # api, app [serving] · notifier [speed]
│   ├── ops.yml            # mongo-backup [ops]
│   └── staging.yml        # tick-replay [staging] · tunnel-named [staging-tunnel] · tunnel-quick [staging-share] · staging-data [jobs]
├── docker/
│   ├── python-service.Dockerfile   # 1 image cho mọi service Python (build-arg PACKAGE, EXTRAS)
│   ├── spark.Dockerfile            # Spark 4.2 + Delta 4.4 + vnstock-batch/speed
│   ├── crawler.Dockerfile          # + Chromium (Playwright)
│   └── hadoop/                     # HDFS 3.4.1 chạy trên ARM64
├── kibana/                         # make kibana — data view + dashboard
├── postgres/init/                  # tạo DB airflow, mlflow (prod)
└── scripts/
    ├── create_topics.py            # make topics — tạo topic từ contracts/topics.yaml
    ├── check_compose.py            # make check-compose (CI) — mọi service có giới hạn RAM + profile
    ├── mongo-backup.sh             # mongodump DB app mỗi ngày 02:00
    └── load/                       # đo tải (sampler + báo cáo)
```

## Profiles

Mỗi service thuộc ít nhất một profile, và mọi profile tầng đều có thêm `all`. Makefile gom profile theo role:
`make roles` in bảng, RAM đo thật ở [working-agreement §2](../docs/team/working-agreement.md#2-docker).

| Profile | Service |
|---|---|
| `bus` · `store` | kafka · mongo |
| `lake` | namenode, datanode |
| `spark-cluster` | spark-master, spark-worker (laptop dùng Spark local trong container job/streaming) |
| `search` | elasticsearch, kibana, es-sink |
| `orchestration` | postgres, airflow |
| `ml` | mlflow (SQLite; prod: `MLFLOW_BACKEND_URI` Postgres) |
| `ingest` | producer-dnse, rest-ingest, news-crawler |
| `batch` | hdfs-sink, news-processor |
| `speed` | spark-streaming, alert-engine, notifier |
| `serving` | api, app |
| `ops` | mongo-backup |
| `jobs` | sector-loader, ml-train, ml-predict, staging-data — chạy 1 lần: `make job J=<service>` |
| `staging` · `staging-tunnel` · `staging-share` | chỉ project `vnstock-staging` — [staging](../docs/team/staging.md) |

## Mạng & cổng

Network `vnstock_default` (staging: `vnstock-staging_default`). Service gọi nhau bằng tên (`kafka:29092`, `mongo:27017`,
`namenode:8020`, `api:8000`, `mlflow:5000`). Cổng host đều bind `127.0.0.1`, cấu hình trong `.env`: Kafka 9094,
Mongo 27017, ES 9200, Kibana 5601, Postgres 5432, Airflow 8088, MLflow 5000, HDFS 9870, Spark 8080, API 8000, App 8501.
Project `vnstock` và `vnstock-staging` dùng chung cổng nên không chạy cùng lúc; `make up-<role>` và `make stg-*` tự dừng
project kia.

## Ghi chú

- Kafka tắt auto-create topic: chạy `make topics` sau lần đầu bật Kafka (`make stg-up` tự chạy).
- HDFS dùng image tự build vì `apache/hadoop` chỉ có amd64.
- Airflow dùng DockerOperator (mount `docker.sock`) để chạy job bằng image dự án (`vnstock/spark:dev`,
  `vnstock/batch:dev`), job giới hạn `VNSTOCK_TASK_MEM` (mặc định 2g).
- Prod: `.env` đặt `VNSTOCK_ENV=prod`, `VNSTOCK_IMAGE_TAG=prod`, `SPARK_MASTER=spark://spark-master:7077`, ES 1g (xem `.env.example`),
  chạy `make up-all`; truy cập từ xa qua tunnel/VPN, không mở cổng ra Internet.
