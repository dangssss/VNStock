# vnstock-speed

Speed layer — Spark Structured Streaming: tick → silver.tick + realtime view + alerts.

**Owner:** `data-engineering` (xem `.github/CODEOWNERS`) · **Package:** `vnstock_speed`

## Module

| Module | Làm gì | Output (contract) |
|---|---|---|
| `streaming` | Spark Structured Streaming: dnse.tick.v1 → silver.tick (Delta) + Mongo serving_rt.* | silver.tick |
| `alerts` | Đánh giá AlertRuleSet trên luồng tick/news/prediction → alerts.fired.v1 | alerts.fired.v1 (topic) |
| `health` | Kiểm độ tươi serving_rt + lag Kafka, chạy từ Airflow (`vnstock_speed_health`) | exit code + #stock-ops |

## Quy ước

- Đọc/ghi dữ liệu **chỉ** theo dataset/topic đã khai báo trong `contracts/`. Cần thứ mới → PR contract trước.
- Cấu hình qua `vnstock_common.settings.load_settings()`, secret qua biến môi trường — không hard-code.
- Mỗi module có `__main__.py` để chạy `python -m vnstock_speed.<module>`; Docker service trỏ đúng lệnh này.
- Test đơn vị ở `tests/`, test cần Docker đánh dấu `@pytest.mark.integration`.

```bash
uv run --package vnstock-speed pytest pipelines/speed
```

## `streaming` — Spark Structured Streaming

```bash
python -m vnstock_speed.streaming --local     # laptop: Spark local + Delta + Kafka connector (pip), Kafka/lake theo settings
uv run pytest pipelines/speed                  # test Spark (cần `uv sync --all-packages --extra spark` + Java)
```

| Luồng | Mỗi micro-batch (`speed.trigger_interval`) | Ghi |
|---|---|---|
| `dnse.tick.v1` | parse theo contract → bỏ trùng `event_id` → `to_silver_tick` (VND, CP, % so tham chiếu, sàn + ngành từ `silver.sector_map`) → bản ghi vi phạm check `error` theo dòng của `silver_tick` → `ops.deadletter.v1` | `silver.tick` (MERGE), Mongo `serving_rt.tick` (TTL `speed.rt_ttl_days`), `serving_rt.rt_symbols` (tick mới nhất/mã, không lùi thời gian) |
| `dnse.index.v1` | giá trị mới nhất, thay đổi, độ rộng (tăng/giảm/đứng/trần/sàn), chuỗi 1 phút của phiên | `serving_rt.rt_index` |

- Checkpoint ở `lake._checkpoints/speed_*`: khởi động lại đọc tiếp từ offset đã commit; MERGE + upsert nên batch đọc lại vô hại.
- Trên cluster: `spark.cores.max=1`, executor 512 MB (compose `spark-streaming`) để job batch vẫn chạy được.
- Spark UI của driver publish ở `127.0.0.1:${SPARK_STREAMING_UI_PORT:-4040}`, tab **Structured Streaming**: query
  `speed_tick`, `speed_index`, tốc độ input/process, thời gian từng batch. Ngoài giờ giao dịch input = NaN là bình thường.

## `health` — giám sát speed layer (Airflow)

```bash
python -m vnstock_speed.health        # exit 0 = khoẻ, 1 = có check lỗi; Airflow chạy mỗi 5 phút 9–14h
```

- Độ tươi `serving_rt.tick` và `serving_rt.rt_index` (chỉ kiểm trong giờ khớp lệnh) và lag Kafka của các consumer group
  commit offset vào Kafka. `hdfs-sink` lưu offset trong Delta nên báo `n/a`, không làm fail.
- Ngưỡng: `configs/env/base.yaml → speed.health` (`max_tick_age_seconds`, `max_index_age_seconds`, `max_lag`, `groups`).
- Lỗi → #stock-ops tối đa 1 tin mỗi `cooldown_seconds` (trạng thái ở Mongo `ops.health_state`); task vẫn fail để lưới
  Airflow hiện đúng thời gian sự cố.

## `alerts` — engine cảnh báo (ADR-0010)

```bash
python -m vnstock_speed.alerts        # compose: alert-engine (image vnstock/speed, không Spark); cần MONGO_URI
```

- Vào: `dnse.tick.v1` (AL-01…05), `dnse.foreign.v1` (AL-06), `dnse.index.v1` (AL-07), `news.tagged.v1` (AL-08/09),
  `corp.results.v1` (KQKD); `serving_batch.corp_events` quét 10 phút/lần (AL-10); KL TB 20 phiên từ
  `serving_batch.market_snapshot`.
- Luật = `contracts/rules/alerts/default.yaml` (scope `watchlist` áp cho mọi mã trong watchlist, `symbols` cho mã liệt
  kê) + ngưỡng riêng trong `app.watchlists` (`alert_defaults` / `overrides[mã]`, khoá = tên luật hoặc loại; `false` =
  tắt) + luật tự đặt `app.alert_rules`. Đọc lại 30 giây/lần.
- Chống spam: cooldown theo thời gian sự kiện; `alert_id` xác định (luật, mã, chiều, cửa sổ) → ghi `app.alerts`
  trước, trùng khoá = đã bắn trước khi khởi động lại → không đẩy lại `alerts.fired.v1`.
