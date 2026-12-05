# VNStock data-stack 1.0 · theo sơ đồ HLD (Lambda + ML)

Theo dõi và cảnh báo biến động cổ phiếu Việt Nam, dữ liệu DNSE. **Không phải khuyến nghị đầu tư.**

## 1. Thành phần theo sơ đồ

| Tầng (HLD) | Thành phần | Triển khai | Đợt |
|---|---|---|---|
| Ingestion | producer-dnse | `vnstock/producer.py`: đọc tiếp file của dnse-crawler đang treo (mặc định), hoặc tự kết nối WebSocket | 1 |
| | rest-ingest + sector-loader | `vnstock/rest_ingest.py`: dữ liệu crawl và REST (nến, danh mục, secdef, ngành) vào Kafka | 1 |
| | Kafka (KRaft) | 17 topic, 3 partition, key là mã | 1 |
| | news-crawler | Crawler DNSE Senses | 2 |
| Speed | Spark Structured Streaming | `vnstock/spark/speed_stream.py`: 6 truy vấn có trạng thái, phát hiện cảnh báo | 1 |
| Batch | hdfs-sink, HDFS master | `vnstock/hdfs_sink.py`: mọi topic thành Parquet bất biến qua WebHDFS | 1 |
| | Spark + Airflow | `vnstock/spark/batch_views.py`, DAG `vnstock_batch` (spark-submit) | 1 |
| | news-processor, es-sink | Gắn mã, chủ đề cho tin; đánh chỉ mục Elasticsearch | 2 |
| ML (cục bộ) | ml-trainer, Model Registry, ml-prediction | `vnstock/ml/`: MLflow, alias `champion`, dự báo vào Kafka `predictions` | 1 |
| Serving | Real Time View, Batch View | MongoDB (`rt_*`, `batch_*`) | 1 |
| | APIs (FastAPI) | `vnstock/api.py`: ghép batch + speed (LA-01) | 1 |
| | Alert Notifier | `vnstock/alert_notifier.py`: Slack `#stock-alerts`, `#data-ops` | 1 |
| | Search View, Admin Portal | Elasticsearch, Kibana | 2 |
| Output | End Users | Streamlit 7 trang | 1 |
| Versioning, Cloud | DVC + GitHub; Kafka sang GCS và BigQuery + PySpark | Hướng dẫn ở mục 9 | 2 |

## 2. Thiết kế pipeline

**P1. Realtime: DNSE đến màn hình trong khoảng 5–35 giây**

```
dnse-crawler --treo ─► data/raw/ws (ghi đĩa mỗi giây) ─► producer-dnse follow ─► Kafka dnse.tick / dnse.index / dnse.secdef
   ─► Spark Structured Streaming (trigger 5 giây) ─► MongoDB rt_symbols, rt_bars_1m, rt_index, rt_index_1m, rt_refs
   ─► FastAPI (cache 5 giây) ─► Streamlit (làm mới 30 giây)
```

- **Nến 1 phút:** cửa sổ tumbling 1 phút theo event time, watermark 2 phút.
- **Trạng thái phiên:** cửa sổ 1 ngày, watermark 1 giờ. Khối lượng và giá trị lấy từ tổng lũy kế trong tick, nên mất hay trùng tick vẫn đúng.
- **Khởi động lại:** checkpoint lưu offset và trạng thái, Spark chạy tiếp đúng chỗ.
- **Cửa sổ 1h:** 60 phút giao dịch gần nhất, bỏ nghỉ trưa. API tính từ `rt_bars_1m`.

**P2. Batch: dữ liệu gốc bất biến, tính lại toàn bộ mỗi ngày**

```
data/ (crawl) và REST ─► rest-ingest ─► Kafka dnse.bars / refs / instruments / sectors ─► hdfs-sink
   ─► HDFS /lake/master/<topic>/dt=<ngày nạp>/part-<partition>-<offset>.parquet
   ─► Airflow 15:20 ─► spark-submit batch_views.py ─► /lake/views/*.parquet ─► MongoDB batch_* (Batch View)
```

- **hdfs-sink:** gom lô 50.000 bản ghi hoặc 120 giây, ghi file tạm rồi đổi tên, commit offset sau khi ghi xong (at-least-once).
- **Khử trùng khi đọc:** mỗi dòng mang (topic, partition, offset); nến khử trùng theo mã và thời điểm, bản nạp mới nhất thắng.
- **Spark:** tính ATH, đỉnh/đáy 52 tuần, KL TB 20 phiên, top list, độ rộng thị trường, ngành và nến 1 năm (`batch_series`).

**P3. ML (cục bộ): dự báo biến động 5 phiên tới**

```
data/ohlc/1D ─► ml-trainer ─► MLflow (run + Model Registry, alias champion khi thắng baseline và champion cũ)
             ─► ml-prediction ─► Kafka predictions ─► Spark ─► rt_predictions ─► API /predictions + ngữ cảnh cảnh báo
```

**P4. Cảnh báo**

```
Spark (mỗi lô) ─► luật: ±3%/±5% so với TC · chạm trần/sàn (HOSE 7%, HNX 10%, UPCoM 15%) · KL ≥ 2 lần cùng thời điểm
   · vượt đỉnh lịch sử · chỉ số ±1%/±2%  ─► MongoDB alerts (_id cố định: mỗi mức báo 1 lần/ngày) ─► Kafka alerts
   ─► alert-notifier ─► Slack #stock-alerts (tối đa 20 tin/phút, vượt thì gộp); lỗi vận hành ─► #data-ops
```

## 3. Chạy

Cần Docker Desktop. Lõi realtime cần khoảng 5 GB RAM cho Docker, thêm profile batch khoảng 9–10 GB.

```powershell
copy .env.example .env
notepad .env        # CRAWL_DATA_DIR, mật khẩu, API_KEY, Slack webhook (nếu có)
docker compose --profile batch up -d --build
```

Lần build đầu mất 10–20 phút. Sau khi lên:

| Việc | Ở đâu |
|---|---|
| Xem giao diện | http://localhost:8501 |
| API | http://localhost:8000/docs |
| Spark UI (speed layer) | http://localhost:4040 |
| HDFS | http://localhost:9870 |
| Airflow | http://localhost:8088 |

**Nạp lịch sử lần đầu.** rest-ingest tự đẩy dữ liệu đã crawl vào Kafka, sau đó hdfs-sink ghi xuống HDFS. Theo dõi bằng `docker compose logs -f rest-ingest hdfs-sink`. Khi hdfs-sink thôi ghi, vào Airflow, bật DAG `vnstock_batch` và bấm Trigger. Từ đó DAG tự chạy lúc 15:20 các ngày giao dịch.

**Realtime.** Treo crawler trên máy:

```powershell
python -m dnse_crawl.ws --treo --all
```

Hoặc bấm đúp `treo.bat`. Hệ thống đọc tiếp file crawler đang ghi (`PRODUCER_MODE=follow`).

**ML** (trên máy, Python 3.12):

```powershell
pip install -r requirements-ml.txt
python -m vnstock.ml.train   --data C:/master/bigdata/dnse-crawler/dnse-crawler/data
python -m vnstock.ml.predict --data C:/master/bigdata/dnse-crawler/dnse-crawler/data
mlflow ui --backend-store-uri sqlite:///mlflow.db      # xem run và Model Registry ở http://localhost:5000
```

## 4. Kiểm tra realtime trong phiên

1. `docker compose logs -f producer-dnse` hiện `Đang đọc tiếp ...`.
2. `docker compose logs -f speed-stream` hiện `Speed layer đang chạy`; Spark UI ở http://localhost:4040 có 6 truy vấn, mỗi 5 giây một lô.
3. `curl http://localhost:8000/health` có `speed_as_of` chạy theo giờ hiện tại.
4. Trên giao diện, khung 1h có dữ liệu và trang Cảnh báo có tin trong phiên.

## 5. Kafka, MongoDB, HDFS

- **Kafka:** `dnse.tick` `dnse.quote` `dnse.index` `dnse.secdef` `dnse.foreign` `dnse.ohlc` `dnse.expected` `dnse.session` (WebSocket), `dnse.bars` `dnse.refs` `dnse.instruments` `dnse.sectors` (REST, sector-loader), `predictions`, `alerts`, `news.raw` `news.tagged`. Topic `alerts` và `news.*` giữ 30 ngày, các topic còn lại 7 ngày.
- **MongoDB `market`:**
  - **Real Time View:** `rt_symbols`, `rt_bars_1m`, `rt_index`, `rt_index_1m`, `rt_refs`, `rt_predictions`, `alerts`.
  - **Batch View:** `batch_snapshot`, `batch_stats`, `batch_refs`, `batch_series`, `top_lists`, `daily_summary`, `sectors`, `batch_meta`.
- **HDFS `/lake`:**
  - `master/<topic>/dt=<ngày nạp>/`: bất biến, chỉ ghi thêm.
  - `views/<view>/`: Spark ghi đè mỗi lần tính, là nguồn sự thật của Batch View.

## 6. Quy ước số liệu

Giá tính bằng nghìn đồng, KL tick theo lô 10 cổ phiếu, GT tính bằng tỷ đồng (đổi được trong `.env`). 24h là phiên gần nhất so với giá tham chiếu, 7d là 7 ngày lịch, 1h là 60 phút giao dịch. Giá tham chiếu lấy theo thứ tự: secdef realtime (`rt_refs`), rồi `batch_refs`, rồi giá đóng cửa phiên trước. LA-01: mã có số liệu speed mới hơn `batch_as_of` thì dùng speed.

## 7. Sự cố thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| hdfs-sink báo lỗi WebHDFS hoặc HDFS không lên | Dùng tạm thư mục dùng chung: đặt `LAKE_URI=file:///lake` trong `.env`, rồi `docker compose --profile batch up -d` |
| Muốn speed layer đọc lại từ đầu | `docker compose stop speed-stream`, xóa volume `data-stack_checkpoints`, đặt `SPEED_STARTING_OFFSETS=earliest` |
| Kafka hoặc Spark khởi động lại liên tục | Tăng RAM cho Docker Desktop, hoặc chỉ chạy lõi: `docker compose up -d` |
| Không có tin Slack | Kiểm tra `SLACK_WEBHOOK_ALERTS`; nếu để trống thì xem bằng `docker compose logs alert-notifier` |

## 8. Kiểm thử

```bash
pip install -r requirements-dev.txt -r requirements-ml.txt && pytest -q tests --ignore=tests/spark     # Python 3.12: 14 test
pip install -r requirements-spark.txt pyarrow mongomock pytest && pytest -q tests/spark                 # Python 3.11: 2 test
```

Test Spark chạy PySpark thật, với nguồn file có cùng cột `topic` và `value` như Kafka. MongoDB dùng mongomock, WebHDFS dùng máy chủ giả lập.

## 9. Đợt sau

- **Tin tức:** news-crawler (Playwright, DNSE Senses) đẩy vào `news.raw`; news-processor gắn mã và 9 chủ đề rồi đẩy vào `news.tagged`; es-sink ghi Elasticsearch 8.19; Kibana làm Admin Portal; API `/news`.
- **DVC + GitHub:**
  - Code và file `.dvc` để trên GitHub; dữ liệu crawl và bản dữ liệu huấn luyện để ở DVC remote.
  - Lệnh: `dvc init`, `dvc add data/ohlc`, `dvc remote add -d storage <thư mục hoặc gs://...>`, `dvc push`.
- **Cloud:** gcs-sink đẩy Kafka sang GCS Bucket (Parquet), BigQuery dùng external table, PySpark (Dataproc) đọc từ Bucket. Cần tài khoản GCP.
