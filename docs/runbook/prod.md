# Runbook: máy chủ prod

Máy chủ chung, chạy 24/7 từ `main` (cần ≥ 12 GB RAM cho Docker). Toàn bộ stack chiếm khoảng 9 GB.

## 1. Cấu hình `.env` của máy chủ

So với `.env.example`, đặt thêm:
- `VNSTOCK_ENV=prod` (đọc `configs/env/prod.yaml`) và `VNSTOCK_IMAGE_TAG=prod`.
- `SPARK_MASTER=spark://spark-master:7077`, chạy Spark standalone (profile `spark-cluster`).
- `ES_JAVA_OPTS=-Xms1g -Xmx1g` và `ES_MEM_LIMIT=2g`. MLflow có thể dùng Postgres qua `MLFLOW_BACKEND_URI`.
- `AIRFLOW_ADMIN_USER` / `AIRFLOW_ADMIN_PASSWORD` (đăng nhập Airflow) và `SLACK_WEBHOOK_OPS` (task fail → #stock-ops).
- `MINIO_ROOT_PASSWORD` (≥ 8 ký tự, chỉ chữ + số) và `MINIO_BIND=0.0.0.0`: MinIO là remote DVC cho cả team, chỉ mở trong LAN/VPN. Cấp cho từng thành viên endpoint `http://<máy chủ>:9010` và key ([data/README.md](../../data/README.md)).
- Cổng bị chiếm thì đổi trong `.env`: `AIRFLOW_PORT`, `HDFS_UI_PORT`, `SPARK_STREAMING_UI_PORT`…

Không mở cổng ra Internet. Truy cập từ xa qua tunnel hoặc VPN.

## 2. Dựng lần đầu

```bash
make build                                        # build mọi image vnstock/* (10 image)
make up-all                                       # toàn bộ stack, ~9 GB RAM
make init                                         # topic Kafka theo contracts/topics.yaml
make kibana                                       # data view + dashboard Kibana
make data-store                                   # chờ MinIO healthy, tạo bucket vnstock-dvc (remote DVC)
make spark-job J=sectors                          # bảng ngành → silver.sector_map (sau khi sector-loader chạy)
make spark-job J=bars ARGS="--since 2000-01-01"   # nạp toàn bộ nến ngày vào Mongo cho biểu đồ
make smoke                                        # API health + xếp hạng
make airflow-check                                # DagBag không lỗi import, pool "spark" có
```

Sau đó bật 9 DAG (Airflow tạo DAG ở trạng thái pause) và chạy tay `vnstock_ingestion_daily` lần đầu:
[runbook Airflow §1](airflow.md#1-lần-đầu-bật-airflow-hoặc-thêm-dag-mới).

**Nạp lịch sử nến lần đầu** (`rest_ingest history`, ~3,5 triệu nến): chạy `make load-mode` trước, để ES, Kibana và Spark
streaming không tranh RAM với Kafka và sink. Xong thì `make up-all` lại.

**Lake đã nạp từ trước 24/12/2026** có thể nối hai thang giá trong cùng một mã. Sau khi cập nhật code, lượt `history` đầu tiên
tự kéo lại mọi mã chưa ghi giá đóng cửa (đo trên máy DS: 1.515 mã, 3.528.820 nến, 870 giây), nên cũng cần `make load-mode`. Sau
đó `make spark-job J=bars` tính lại gold và gửi lịch sử mới của các mã đổi giá sang Mongo
([log](../log/2026-12-24-ingestion-price-scale.md)).

`make up-all` **không** bật `rest-ingest` (profile `rest-loop`): trên prod, Airflow gọi REST DNSE theo DAG. Bật cả hai thì
DNSE bị gọi hai lần và quota OHLC/secdef cạn gấp đôi.

## 3. Vận hành hằng ngày

- Mọi việc có điểm kết thúc chạy trên Airflow (`AIRFLOW_PORT`, mặc định :8088): 9 DAG `vnstock_ingestion_daily`,
  `_batch_intraday`, `_batch_daily`, `_quality_daily`, `_speed_health`, `_sectors_weekly`, `_lake_maintenance`,
  `_ml_daily`, `_ml_training`.
  Lịch đọc từ `configs/env/*.yaml → batch.schedules`; quality và `vnstock_ml_daily` chạy theo Asset sau
  `vnstock_batch_daily`.
  Kiểm tra hằng ngày và xử lý run fail: [runbook Airflow](airflow.md).
- Sức khoẻ: Airflow (lưới DAG), Slack `#stock-ops` (task fail; speed layer tối đa 1 tin/30 phút), Spark Streaming UI
  (`SPARK_STREAMING_UI_PORT`, mặc định :4040), Kibana (dashboard Pipeline), `make mem`.
- Đối soát speed ↔ batch mỗi ngày: Mongo `serving_batch.dq_runs`, `dataset = reconcile.speed_vs_batch`.
- Cập nhật dữ liệu cho DA: `make mongo-dump`, `dvc add data/seed`, rồi `make data-push`.

## 4. Phát hành

Cuối sprint, lead gắn tag `vMAJOR.MINOR.PATCH` trên `main` và viết GitHub Release. Prod chạy đúng tag đó:

```bash
git fetch --tags && git checkout vX.Y.Z && make build && make up-all
```

Sự cố: [troubleshooting](troubleshooting.md).
