# infra/ — hạ tầng chạy local & team server

**Owner:** DE-1 (platform). Điểm vào duy nhất: `docker-compose.yml` ở gốc repo (include các file dưới đây) + `Makefile`.

```
infra/
├── compose/
│   ├── core.yml           # kafka, mongo (luôn bật) · elasticsearch, kibana [search] · postgres [orchestration, ml]
│   ├── lake.yml           # namenode, datanode, spark-master, spark-worker [lake]
│   ├── orchestration.yml  # airflow [orchestration]
│   ├── ml.yml             # mlflow [ml] · ml-predict [jobs]
│   ├── pipelines.yml      # producer-dnse, rest-ingest, news-crawler [ingest] · spark-streaming [speed]
│   │                      # hdfs-sink, es-sink, news-processor [batch] · sector-loader [jobs]
│   ├── serving.yml        # api, app, notifier [serving]
│   └── ops.yml            # mongo-backup [ops] · tunnel [share]
├── docker/
│   ├── python-service.Dockerfile   # 1 image cho mọi service Python (build-arg PACKAGE, EXTRAS)
│   ├── spark.Dockerfile            # Spark 4.2 + Delta 4.4 + vnstock-batch/speed
│   ├── crawler.Dockerfile          # + Chromium (Playwright)
│   └── hadoop/                     # HDFS 3.4.1 chạy trên ARM64 (port từ v1)
├── postgres/init/                  # tạo DB airflow, mlflow
└── scripts/
    ├── create_topics.py            # make topics — tạo topic từ contracts/topics.yaml
    └── mongo-backup.sh             # mongodump DB app mỗi ngày 02:00
```

## Profiles

Mọi service (trừ Kafka, Mongo) có `profiles: [<layer>, all]`. Makefile gom layer theo role — xem
`make help` và bảng RAM ở `docs/team/working-agreement.md §2`.

| Profile | Service |
|---|---|
| *(không)* | kafka, mongo |
| `search` | elasticsearch, kibana |
| `lake` | namenode, datanode, spark-master, spark-worker |
| `orchestration` | postgres, airflow |
| `ml` | postgres, mlflow |
| `ingest` | producer-dnse, rest-ingest, news-crawler |
| `speed` | spark-streaming *(cần `lake`)* |
| `batch` | hdfs-sink, es-sink, news-processor *(cần `lake`, `search`)* |
| `serving` | api, app, notifier |
| `ops` | mongo-backup |
| `jobs` | sector-loader, ml-predict — chạy 1 lần: `make job J=<service>` |
| `share` | tunnel (link HTTPS demo) |

## Mạng & cổng

Network `vnstock_default`; service gọi nhau bằng tên (`kafka:29092`, `mongo:27017`, `namenode:8020`, `api:8000`).
Cổng host (đều `127.0.0.1`) cấu hình trong `.env`: Kafka 9094, Mongo 27017, ES 9200, Kibana 5601, Postgres 5432,
Airflow 8088, MLflow 5000, HDFS 9870, Spark 8080, API 8000, App 8501.

## Ghi chú

- Kafka tắt auto-create topic → chạy `make topics` sau lần đầu bật Kafka.
- HDFS dùng image tự build vì `apache/hadoop` chỉ có amd64.
- Airflow dùng DockerOperator (mount `docker.sock`) để chạy job bằng image dự án → cần build `vnstock/spark:dev`,
  `vnstock/batch:dev` trước (`make build S=spark-master`, `make build S=hdfs-sink`).
- Team server: đặt `VNSTOCK_ENV=team` trong `.env`, chạy `make up-all`, truy cập từ xa qua tunnel/VPN — không mở cổng ra Internet.
