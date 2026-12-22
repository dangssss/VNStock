# Runbook: Airflow

Airflow 3.4 chạy mọi việc **có điểm kết thúc** của cả 4 lớp (9 DAG) và giám sát các service chạy liên tục. Thiết kế,
quy ước và bảng DAG: [pipelines/orchestration](../../pipelines/orchestration/README.md). Trang này chỉ gồm các bước vận hành.

- UI: `http://localhost:${AIRFLOW_PORT}`, mặc định :8088. Cổng bị chiếm thì đặt `AIRFLOW_PORT` khác trong `.env`.
- Đăng nhập: `AIRFLOW_ADMIN_USER` / `AIRFLOW_ADMIN_PASSWORD` trong `.env`. Để trống mật khẩu thì `make airflow-password`.
- CLI chạy trong container. Các lệnh dưới đây dùng biến:

```bash
AF="docker compose --profile orchestration exec airflow airflow"
```

## 1. Lần đầu bật Airflow (hoặc thêm DAG mới)

1. Kiểm tra DAG nạp được:

   ```bash
   make airflow-check
   ```

   Kết quả mong đợi: không có lỗi import, đủ 9 `dag_id`, pool `spark` (1 slot).

2. Airflow tạo DAG mới ở trạng thái **pause**. Trên prod (`make up-all`), bật cả 9 DAG:

   ```bash
   for d in vnstock_ingestion_daily vnstock_batch_intraday vnstock_batch_daily vnstock_quality_daily \
            vnstock_speed_health vnstock_sectors_weekly vnstock_lake_maintenance \
            vnstock_ml_daily vnstock_ml_training; do
     $AF dags unpause "$d"
   done
   ```

   Kết quả mong đợi: tab **Dags** hiện 9 DAG, toggle đều bật, không DAG nào gắn nhãn *Paused*.
   Trên laptop (`make up-de-airflow`) thì giữ pause và *Trigger* tay đúng DAG đang thử, vì preset này không có Kafka
   hay Spark streaming.

3. Nạp danh mục lần đầu, không chờ 08:01 hôm sau:

   ```bash
   $AF dags trigger vnstock_ingestion_daily
   ```

   Task `refs` mất khoảng 2 giờ. Chạy tay vào ngày nghỉ thì gate `is_trading_day` bỏ qua cả run (*skipped*).

4. Hai DAG ML cần image `vnstock/ml` (`make build S=ml-predict`), image `vnstock/spark` có code ML mới
   (`make build S=ml-features`, task `ml_features` ghi `gold.ml_features`) và MLflow (profile `ml`). Registry chưa có
   `@champion` thì `predict` vẫn chạy và phát hành fallback naive. Vừa bật, `vnstock_ml_training` tự chạy bù lần Chủ nhật
   gần nhất (khoảng 6 phút, 4 GB, chiếm pool `spark`), nên không cần *Trigger* thêm; bật ngoài giờ batch.

## 2. Kiểm tra hằng ngày

Mở tab **Dags**, lọc `vnstock_`, xem cột *Last Run* và ô gần nhất của từng DAG.

| Lúc | DAG | Mong đợi |
|---|---|---|
| T2–T6 08:01 | `vnstock_ingestion_daily` | success (ngày nghỉ: skipped) |
| 9:00–14:59 | `vnstock_batch_intraday` (6 phút/lần), `vnstock_speed_health` (5 phút/lần) | xanh, ngoài giờ khớp lệnh là skipped |
| T2–T6 15:10 | `vnstock_batch_daily` | success, rồi tự kích `vnstock_quality_daily` và `vnstock_ml_daily` (Asset) |
| T2 07:00 | `vnstock_sectors_weekly` | success |
| T7 02:00 | `vnstock_lake_maintenance` | success |
| CN 03:00 | `vnstock_ml_training` | success; log ghi `đăng ký version …` hoặc `giữ challenger cũ: …` |

Sau đó kiểm tra thêm:
- Slack `#stock-ops`: mỗi task fail gửi một tin. `vnstock_speed_health` gửi tối đa một tin mỗi 30 phút khi lỗi kéo dài.
- Đối soát speed ↔ batch: Mongo `serving_batch.dq_runs`, `dataset = reconcile.speed_vs_batch`, `passed = true`.
  Đây là kiểm tra chỉ để quan sát, không làm task fail.

## 3. Đọc màu trên lưới

| Trạng thái | Nghĩa | Làm gì |
|---|---|---|
| *skipped* (hồng) | Gate `is_trading_day` / `in_session` thoát 99: ngày nghỉ hoặc ngoài giờ khớp lệnh | Không cần làm gì |
| *queued* lâu ở task Spark hoặc ML | Pool `spark` 1 slot đang có job khác | Chờ. Xem tab **Pools** |
| *up_for_reschedule* ở `wait_hdfs_sink_flush` | Đang chờ 150 giây cho `hdfs-sink` ghi bronze | Không cần làm gì |
| *failed* (đỏ) | Task lỗi | Làm theo §4 |

## 4. Xử lý run fail

1. Bấm ô đỏ → **Logs**. DockerOperator in lại log của container job, nên lỗi Python/Spark nằm ngay trong đó.
2. Tra nguyên nhân:

   | Thấy trong log | Nguyên nhân | Sửa |
   |---|---|---|
   | Không có traceback, task bị đánh dấu failed khi máy đang tải cao | Scheduler mất heartbeat, coi là zombie | `make mem`, dừng bớt ES/Kibana rồi chạy lại |
   | Container thoát `137` | Job vượt `VNSTOCK_TASK_MEM` hoặc VM hết RAM | `make mem`, `make load-mode` nếu đang nạp lớn, rồi chạy lại |
   | `Connection refused` tới `kafka`, `namenode`, `mongo` | Service phụ thuộc không chạy (thiếu profile) | `make ps`; bật đủ stack (`make up-all` trên prod) rồi chạy lại |
   | `QualityError` | Dữ liệu vi phạm luật `error`, job **không ghi gì** | Xem `serving_batch.dq_runs`, sửa nguồn. Không chạy lại khi chưa hiểu lỗi |
   | `predict`: `DQ gate fail — freshness` | Nến trong `gold.bars_1d` chưa có phiên cần chấm | Xem `vnstock_batch_daily`; chạy lại `bars`, DAG ML tự kích lại |
   | `predict` xanh nhưng `published: fallback` | Không nạp được `@champion` (MLflow tắt, sai tài khoản) hoặc điểm trượt kiểm tra | Đọc dòng `@champion: … bỏ:` trong log; bật MLflow rồi **Clear** `predict` |
   | `vnstock_speed_health` exit 1 | Tick/index cũ hơn ngưỡng hoặc lag vượt `max_lag` (log JSON ghi rõ check nào) | `make logs S=spark-streaming` hoặc `S=producer-dnse` |
   | Lỗi DNSE 401/429 | Key sai hoặc hết quota | Kiểm `.env`; nếu đang chạy `rest-ingest` (profile `rest-loop`) thì dừng nó |

3. Chạy lại phần lỗi. Trên UI: ô task → **Clear** → chọn *Downstream*. Bằng CLI:

   ```bash
   $AF tasks clear vnstock_batch_daily --only-failed --yes -s 2026-12-07 -e 2026-12-07
   ```

   Kết quả mong đợi: task chuyển *queued* → *running* → *success*, và DAG Asset phía sau (quality, ML) tự chạy lại.

4. Chạy tay với tham số, ví dụ backfill vài mã:

   ```bash
   $AF dags trigger vnstock_ingestion_daily --conf '{"symbols": ["FPT", "VNINDEX"]}'
   ```

   Không dùng `dags trigger --logical-date <ngày cũ>` để chạy bù: Airflow 3.4.0 lấy `data_interval_end` theo giờ kích, nên
   task vẫn xử lý hôm nay. Chạy bù một phiên cũ thì *Clear* run của phiên đó như mục 3.

## 5. Không làm

- Không chạy lại predict/monitor của prod bằng `make job J=ml-…`: compose ghi manifest vào `./data`, DAG đọc ở volume
  `ml-state`. Dùng **Clear** trên Airflow.
- Không bật profile `rest-loop` khi Airflow đang chạy: DNSE bị gọi hai lần, quota OHLC/secdef cạn gấp đôi.
- Không tăng slot pool `spark` trên VM 8 GB: hai driver cùng lúc sẽ làm OOM.
- Không sửa lịch trong file DAG. Lịch nằm ở `configs/env/*.yaml → batch.schedules`, sửa qua PR.
- Sửa file DAG thì không cần restart: thư mục `dags/` được mount read-only, Airflow tự nạp lại. Chạy `make airflow-check` sau khi sửa.

Sự cố khác: [troubleshooting](troubleshooting.md#airflow).
