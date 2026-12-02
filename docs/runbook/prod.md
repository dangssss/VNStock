# Runbook: máy chủ prod

Máy chủ chung, chạy 24/7 từ `main` (cần ≥ 12 GB RAM cho Docker). Toàn bộ stack chiếm khoảng 9 GB.

## 1. Cấu hình `.env` của máy chủ

So với `.env.example`, đặt thêm:
- `VNSTOCK_ENV=prod` (đọc `configs/env/prod.yaml`) và `VNSTOCK_IMAGE_TAG=prod`.
- `SPARK_MASTER=spark://spark-master:7077`, chạy Spark standalone (profile `spark-cluster`).
- `ES_JAVA_OPTS=-Xms1g -Xmx1g` và `ES_MEM_LIMIT=2g`. MLflow có thể dùng Postgres qua `MLFLOW_BACKEND_URI`.

Không mở cổng ra Internet. Truy cập từ xa qua tunnel hoặc VPN.

## 2. Dựng lần đầu

```bash
make build                                        # build mọi image vnstock/* (10 image)
make up-all                                       # toàn bộ stack, ~9 GB RAM
make init                                         # topic Kafka theo contracts/topics.yaml
make kibana                                       # data view + dashboard Kibana
make spark-job J=sectors                          # bảng ngành → silver.sector_map (sau khi sector-loader chạy)
make spark-job J=bars ARGS="--since 2000-01-01"   # nạp toàn bộ nến ngày vào Mongo cho biểu đồ
make smoke                                        # API health + xếp hạng
```

**Nạp lịch sử nến lần đầu** (`rest_ingest history`, ~3,5 triệu nến): chạy `make load-mode` trước, để ES, Kibana và Spark
streaming không tranh RAM với Kafka và sink. Xong thì `make up-all` lại.

## 3. Vận hành hằng ngày

- Lịch batch chạy trên Airflow (:8088). Các DAG là `vnstock_batch_daily`, `_intraday`, `vnstock_sectors_weekly`,
  `vnstock_quality_daily` và `vnstock_lake_maintenance`. Lịch đọc từ `configs/env/*.yaml → batch.schedules`.
- Sức khoẻ: Kibana, Airflow UI, Slack `#stock-ops`, `make mem`.
- Cập nhật dữ liệu cho DA: `make mongo-dump`, `dvc add data/seed`, rồi `make data-push`.

## 4. Phát hành

Cuối sprint, lead gắn tag `vMAJOR.MINOR.PATCH` trên `main` và viết GitHub Release. Prod chạy đúng tag đó:

```bash
git fetch --tags && git checkout vX.Y.Z && make build && make up-all
```

Sự cố: [troubleshooting](troubleshooting.md).
