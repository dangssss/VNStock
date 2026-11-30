# 02 — Data layer

> Danh mục đầy đủ (dataset, metric, topic) **sinh tự động** từ `contracts/`: [data-catalog.md](data-catalog.md) (`make catalog`).

## 1. Medallion trên Delta Lake (HDFS)

```mermaid
flowchart LR
  subgraph SRC[Nguồn DNSE]
    WS[WebSocket] ; REST[REST] ; SEN[Senses HTML] ; PB[Bảng giá]
  end
  subgraph K[Kafka *.v1]
    T1[dnse.tick/quote/index] ; T2[dnse.bars] ; T3[news.raw] ; T4[news.tagged] ; T5[ml.predictions] ; T6[alerts.fired]
  end
  subgraph B[bronze · append-only]
    b1[dnse_tick/quote/index] ; b2[dnse_bars] ; b3[news_raw]
  end
  subgraph S[silver · sạch, chuẩn đơn vị]
    s1[tick] ; s2[news_tagged] ; s3[sector_map]
  end
  subgraph G[gold · phục vụ]
    g1[bars_1d] ; g2[market_snapshot] ; g3[sector_volatility] ; g4[price_predictions]
  end
  WS --> T1 --> b1 --> s1
  REST --> T2 --> b2 --> g1
  SEN --> T3 --> b3 --> s2
  T3 --> T4 --> s2
  PB --> s3
  s3 --> s1 & g1
  g1 --> g2 & g3 --> g4 --> T5
  s1 --> T6
  s1 -.-> RT[(Mongo serving_rt)]
  g2 -.-> BV[(Mongo serving_batch)]
  s2 -.-> ES[(Elasticsearch)]
  g1 & g3 -.-> PQ[[Parquet exports → DA/DS]]
```

| Tầng | Ý nghĩa | Ghi | Ai được ghi | Ai được đọc |
|---|---|---|---|---|
| **bronze** | Dữ liệu thô, giữ nguyên trường & đơn vị nguồn; **nguồn sự thật bất biến** | append | DE (sinks) | DE |
| **silver** | Khử trùng, chuẩn đơn vị (VND, CP, UTC), gắn tham chiếu (ngành, giá TC) | merge | DE (speed/batch) | DE, DA, DS |
| **gold** | Bảng phục vụ phân tích, dashboard, feature ML | overwrite/merge | DE, DA (metric), DS (prediction) | mọi role, serving |

Bất kỳ view nào ở silver/gold đều **tính lại được** từ bronze (`make job` / Airflow backfill) — đây là tính chất
cốt lõi của Lambda. Delta giữ lịch sử phiên bản (`time travel`) nên có thể so sánh trước/sau khi đổi logic.

## 2. Bố trí đường dẫn

```
hdfs://namenode:8020/lake/
├── bronze/<dataset>/trade_date=YYYY-MM-DD/   # Delta, partition theo ngày GD (giờ VN)
├── silver/<dataset>/...
├── gold/<dataset>/...
├── exports/gold/<dataset>/                   # Parquet snapshot cho DA/DS (DuckDB, pandas) — DVC theo dõi bản mẫu
└── _checkpoints/<job>/                       # Spark Structured Streaming checkpoints
```

## 3. Quy ước đặt tên

| Đối tượng | Quy ước | Ví dụ |
|---|---|---|
| Dataset | `<layer>.<entity>[_<grain>]` | `gold.bars_1d`, `silver.tick` |
| Cột | `snake_case`; bronze giữ tên gốc nguồn | `match_price_vnd`, bronze `matchPrice` |
| Đơn vị | hậu tố bắt buộc khi có đơn vị | `_vnd`, `_shares`, `_pct` (hoặc `pct_` đầu) |
| Thời gian | `ts` = UTC timestamp; `trade_date` = ngày GD giờ VN | partition luôn theo `trade_date` |
| Kafka topic | `<domain>.<entity>.v<MAJOR>` | `dnse.tick.v1` |
| Mongo | DB `serving_rt` / `serving_batch` / `app`, collection = entity | `serving_batch.market_snapshot` |
| ES index | `vnstock-<entity>[-YYYY.MM.DD]` | `vnstock-tick-2026.12.01` |

## 4. Kho phục vụ (serving)

| Kho | Nội dung | Retention | Backup |
|---|---|---|---|
| Mongo `serving_rt` | view realtime (tick nóng, nến phút) | TTL 7 ngày | không (tính lại từ Kafka/lake) |
| Mongo `serving_batch` | batch view (snapshot, xếp hạng, predictions) | 30 ngày | không (tính lại từ lake) |
| Mongo `app` | watchlist, alert rules, danh mục đầu tư, alert đã gửi | vĩnh viễn | **mongodump 02:00, giữ 7 bản** |
| Elasticsearch | tick theo ngày (ILM 30 ngày), tin tức (full-text có/không dấu) | 30 ngày / vĩnh viễn | không |
| Kafka | mọi topic | 7 ngày (deadletter 30 ngày) | — |
| HDFS `/lake` | bronze/silver/gold | vĩnh viễn | snapshot thủ công trước khi đổi MAJOR |

## 5. Chất lượng dữ liệu

- Luật khai báo ở `contracts/rules/quality/*.yaml`; runner `vnstock_batch.quality` chạy:
  - `run_on: write` → kiểm trước khi ghi gold, fail = **block** (giữ bản cũ).
  - `run_on: schedule` → kiểm định kỳ, fail = cảnh báo #stock-ops.
  - Streaming: bản ghi sai → `ops.deadletter.v1` (**quarantine**), stream không dừng.
- Kết quả mỗi lần chạy ghi `serving_batch.dq_runs` → dashboard "Data health" (Kibana).

## 6. Dữ liệu cho DA/DS (DVC)

- DA/DS **không** đọc HDFS trực tiếp khi làm notebook: dùng Parquet ở `/lake/exports` hoặc bản mẫu DVC trong `data/`.
- Dataset huấn luyện / bản mẫu cố định (để tái lập) → `dvc add data/<...>` + `make data-push`. Xem [data/README.md](../../data/README.md).
- Không commit dữ liệu vào Git (pre-commit chặn file > 1 MB).
