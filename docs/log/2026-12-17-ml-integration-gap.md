# Khối ML so với luồng chung (Lambda, Spark): kiểm kê và thứ tự nối

- **Ngày:** 17/12/2026, sau T063 ([log T063](2026-12-17-ml-inference-t063.md))
- **Mục đích:**
  - Ghi lại khối ML hiện nối với luồng chung của hệ thống tới đâu.
  - Ghi lại chỗ nào còn lệch so với [ADR-0013](../03-architecture/adr/0013-ml-block-mlops-lifecycle.md).
  - Chốt thứ tự xử lý, để số liệu trong report và bản demo đi đúng kiến trúc chung.
- **Phạm vi:** chỉ kiểm kê, chưa sửa code.
- **Quyết định ngày 17/12:** làm xong M4 trước, sau đó nối ML vào luồng chung theo mục 5.

## 1. Luồng chung đang có

Nguồn: [kiến trúc HLD v3](../03-architecture/README.md) mục 1–3; ADR-0001 (Lambda), ADR-0002 (Delta trên HDFS), ADR-0005
(Spark Structured Streaming).

- **Speed:** DNSE WS → `producer-dnse` → Kafka `dnse.tick.v1` → Spark Structured Streaming → `silver.tick` (Delta) và
  `serving_rt` (Mongo) → API → Streamlit. Alert engine chạy trong job streaming → `alerts.fired.v1` → notifier.
- **Batch:** Kafka → `hdfs-sink` → bronze (Delta) → Airflow 15:30 → job Spark batch → gold → `serving_batch` và Parquet
  export.
- **Phiên bản pin:** Spark 4.2.0, delta-spark 4.4.1, Hadoop 3.4.1, Kafka 4.3.1 (KRaft), Airflow 3.4.0.
- **Có 8 DAG trong `pipelines/orchestration/dags`, chưa có DAG nào của ML** (`vnstock_ml_*`).

## 2. Khối ML hiện tại so với ADR-0013

| Chỗ nối | ADR-0013 quyết định | Hiện tại (bằng chứng) | Task |
|---|---|---|---|
| Nguồn nến ngày | `gold.bars_1d` trên lake | Máy DS đọc bản kéo DNSE một lượt: `configs/env/dev.yaml` đặt `ml.data.source: dnse_crawl`. staging/prod giữ `source: delta` của `base.yaml`, đọc bằng delta-rs (`DeltaSource` trong `vnstock_ml/data/sources.py`), không qua Spark | phụ thuộc DE (mục 3) |
| Tính feature | job Spark ghi `gold.ml_features` (mục 3 ADR); train và predict cùng đọc bảng này | pandas trong `vnstock_ml/features/v1.py`; chưa có bảng `gold.ml_features` | T080 (Should, M5) |
| Ứng viên Spark | Spark ML `VectorAssembler → GBTRegressor` (mục 4 ADR) | chưa có | T068 (Should, M4) |
| Contract | thêm `gold.ml_features`, `gold.ml_monitoring`; `gold.price_predictions` 1.1.0, `write_mode: merge` | `contracts/datasets/gold/` chưa có `ml_features`, `ml_monitoring`; `price_predictions.yaml` vẫn 1.0.0, `status: draft`, `write_mode: append` | T084 (Must, M5) |
| Đầu ra | `vnstock_ml_daily` (asset `bars_1d`) → `gold.price_predictions` + Kafka `ml.predictions.v1` → API, streaming | chưa có `pipelines/ml/predict`, chưa có DAG; topic `ml.predictions.v1` đã khai trong `contracts/topics.yaml` | T081 (Must), T083 (Should) |

- **Vì sao ADR-0013 chọn Spark cho feature** (bảng phương án trong ADR):
  - chỉ một logic feature cho train và predict, tránh hai đường tính bị lệch nhau;
  - tính lại được toàn lịch sử trong batch layer;
  - đúng nội dung Spark của môn học.
- **Phương án "feature tính bằng pandas trong train/predict" đã bị loại trong ADR.** Bản pandas hiện tại chỉ là bản tham
  chiếu cho parity test của T080 (so Spark với pandas trên 20 mã).

## 3. Hệ quả cho số liệu M3/M4

- Mọi số của M3 và M4 (T050–T063) tính trên bản kéo DNSE. `data_version` là
  `sha256:f1b50df1c0dd003e2325c0316f737f98eb915a3d94fb01712a13d39b87250066`, ghi trong mọi run MLflow và file meta.
  Chưa có số nào tính trên `gold.bars_1d`.
- **Lý do chưa đọc lake** (ADR-0013, phần Bối cảnh và Hệ quả):
  - lake nối lịch sử giá chưa điều chỉnh với 14 ngày gần nhất đã điều chỉnh sau ngày GDKHQ;
  - cách sửa: DE gọi lại `history(only=…)` cho các mã vừa qua GDKHQ;
  - tới 17/12 chưa có commit nào trên `main` hay `staging` nhắc tới việc này. Tình trạng lake trên máy staging chưa kiểm
    được, vì stack không chạy trên máy DS.
- **Để report khớp kiến trúc:** khi lake đã có lịch sử điều chỉnh, chạy lại các stage `baselines`, `lgbm`, `inference`
  với `source: delta`. Code đọc nguồn đã có sẵn, chỉ đổi cấu hình. Sau đó so số với bản kéo DNSE và ghi chênh lệch vào
  log.

## 4. Test Kafka thất bại ngày 17/12: không phải lỗi Kafka

- Khi chạy `pytest` toàn repo (không lọc marker), `tests/integration/test_contract_roundtrip.py::test_tick_roundtrip_through_kafka`
  lỗi `KafkaTimeoutError`.
- Đây là test integration (`pytestmark = pytest.mark.integration`). Docstring của test ghi rõ nó cần Kafka chạy
  (`make up-core && make topics`).
- Trên máy DS, stack VNStock không chạy: `docker ps -a` không có container `kafka`.
- `make test` (Makefile dòng 54–55) và CI (`.github/workflows/ci.yml` dòng 34) đều chạy `pytest -m "not integration"`.
  Chạy đúng như vậy: 392 test qua, 3 module bỏ qua vì máy không có pyspark, exit 0.
- **Kafka trên staging:** chưa kiểm. Quick tunnel không có SSH ([kịch bản demo](../runbook/staging-demo.md) mục 4).
- **Sự cố Kafka có ghi lại:** ngày 01/12, full stack hết RAM, Kafka và Mongo bị timeout
  ([log OOM](2026-12-01-oom-full-stack.md)). Cùng ngày có [log preset RAM](2026-12-01-ram-presets.md).

## 5. Thứ tự xử lý sau M4

| Bước | Việc | Vì sao đặt ở vị trí này |
|---|---|---|
| 1 | T084: soạn contract `gold.ml_features` (19 feature v1, `feature_set_version`), `gold.ml_monitoring`, `gold.price_predictions` 1.1.0; mở PR sớm | Repo làm contract trước (ADR-0003). PR cần nhóm duyệt nên cần thời gian |
| 2 | T080: job Spark `gold.ml_features` và parity test với bản pandas | Khoảng lệch lớn nhất so với ADR-0013; đưa ML lên Spark |
| 3 | Hỏi DE về việc kéo lại lịch sử cho mã qua GDKHQ; xong thì chạy lại M3/M4 trên `gold.bars_1d` (mục 3) | Để số trong report đến từ luồng chung |
| 4 | T081 predict (champion, chấm bóng challenger, fallback) và T083 DAG `vnstock_ml_daily` | Nối đầu ra: Mongo → API → Streamlit, Kafka `ml.predictions.v1` |
| 5 | Job container `ml-train`: thêm stage `lgbm`, đo RAM | Chạy được trong stack, không chỉ trên máy DS |

- T068 (Spark GBT) thuộc M4 nên làm trong M4, theo thứ tự của kế hoạch.
