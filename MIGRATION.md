# MIGRATION — từ `archive/v1-poc` sang cấu trúc mới

Code PoC v1 (M0–M5, chạy dữ liệu thật từ 25/11/2026) được giữ nguyên ở branch **`archive/v1-poc`** và tag **`v0.1-poc`**.
`main` mới chỉ có khung; mỗi owner port module của mình qua PR (issue *Task*, ô "Port từ").

```bash
git show archive/v1-poc:pipeline/producer_dnse.py          # xem 1 file cũ
git worktree add ../VNStock-v1 archive/v1-poc               # mở cả bản cũ bên cạnh (chạy lại stack v1 nếu cần)
```

Nguyên tắc khi port: **đổi chỗ + chuẩn hoá, chưa đổi hành vi** (trừ chỗ ghi "viết lại"). Thứ tự: contract → code → test → compose.

## 1. Bản đồ code

| File v1 | Đích mới | Owner | Sprint | Ghi chú | Trạng thái |
|---|---|---|---|---|---|
| `pipeline/config.py` | `configs/env/base.yaml` + `vnstock_common.settings` | DE-1 | S1 | phần DNSE xong (`dnse.*`); phần sink/batch port cùng module đó | ◐ |
| `pipeline/retry.py`, `market_calendar.py`, `slack_notify.py` | `libs/vnstock-common` (`retry`, `market_calendar`, `slack`) | DE-1 | S1 | dùng chung mọi package | ☑ |
| `pipeline/producer_dnse.py`, `dnse_common.py`, `symbols.py` | `pipelines/ingestion/…/producer_dnse` + `dnse_client.py` | DE-1 | S1 | `ContractRouter` + deadletter; topic `.v1`; kênh tick/quote/index/secdef + (S2) foreign/expected/session; nến đóng tắt (§2) | ☑ |
| `pipeline/dnse_rest.py` | `pipelines/ingestion/…/dnse_client.py` (`RestClient`) | DE-1 | S1 | | ☑ |
| `pipeline/jobs.py` (snapshot, history, backfill) | `pipelines/ingestion/…/rest_ingest` | DE-1 | S1 | 1 bản ghi/nến; trạng thái ở Mongo `ops` | ☑ |
| `pipeline/jobs.py` (refs, instruments) | `pipelines/ingestion/…/rest_ingest` | DE-1 | S1 | `bronze.dnse_refs`, `bronze.dnse_instruments`; refs ưu tiên mã theo dõi rồi theo GT | ☑ |
| `pipeline/crawler.py` (news, top_search) | `pipelines/ingestion/…/news_crawler` | DE-1 | S1 | không lưu toàn văn (ADR-0009); top search → topic `senses.top_search.v1` | ☑ |
| `pipeline/corp_events.py` | `pipelines/ingestion/…/news_crawler` (tách) + `pipelines/batch/…/jobs` (gộp) | DE-1 + DE-2 | S2 | crawler gửi từng quan sát → bronze; job `corp_events` / `business_results` (Python + delta-rs) tính lại silver từ mọi quan sát: cộng đợt chi cùng ngày, bài đăng lặp (cùng điều khoản) không tính 2 lần, `complete`, lịch sử thay đổi; giá TC lý thuyết ngày GDKHQ dùng trong job `market` | ☑ |
| `pipeline/tools/fetch_sectors_dnse.py` | `…/sector_loader` → `dnse.sectors.v1` | DE-1 | S1 | đọc theo cấu trúc bảng (không theo pixel), chỉ publish khi đủ mọi ngành; CSV không còn cần | ☑ |
| `pipeline/dev/mock_dnse_server.py` | `pipelines/ingestion/tests/fixtures/` | DE-1 | S1 | test e2e trong pytest | ☑ |
| `pipeline/sink_hdfs.py`, `webhdfs.py` | `pipelines/batch/…/sinks/hdfs_sink` | DE-2 | S2 | **viết lại**: `deltalake` (delta-rs, không JVM) ghi bảng Delta theo cột contract + `_extra`; offset Kafka lưu trong commit Delta ⇒ không trùng khi chạy lại (docs/02 §1). Topic nào có `hdfs_sink` trong `consumers` là 1 bảng | ☑ |
| `pipeline/consumer_es.py` | `pipelines/batch/…/sinks/es_sink` | DE-2 | S2 | index + mapping lấy từ `serving` (elasticsearch) và schema contract (`dynamic: false`, `search: text` → vi_fold); tick 1 index/ngày `vnstock-tick-YYYY.MM.DD` (ILM 30 ngày); `_id` = primary key; ES từ chối → `ops.deadletter.v1` | ☑ |
| `pipeline/news_processor.py`, `news_tagging.py` | `pipelines/batch/…/enrichment` | DE-2 | S2 | luật v1 giữ nguyên (`tagger_version: rules-1`), chỉ đọc tiêu đề + sapo (ADR-0009); tập mã = bản `bronze.dnse_instruments` mới nhất trên lake; ghi `news.tagged.v1` + merge `silver.news_tagged`; `retag` chạy lại từ bronze. Chạy thật 65 bài Senses: mọi mã trong tiêu đề/sapo đã có sẵn trong `symbols_source`. Nhận tên công ty (NW-07) chưa làm | ☑ |
| `batch/views.py`, `pipeline/analytics.py` | `pipelines/batch/…/jobs` | DE-2 + DA-1 | S2 | `views.py`: `sectors` → `silver.sector_map`, `bars` → `gold.bars_1d` (VND, bản ingest mới nhất thắng), `market` → `gold.market_snapshot` (thay `stats` + `daily` v1), `volatility` → `gold.sector_volatility`, `compact` = OPTIMIZE + VACUUM mọi bảng Delta; ghi theo `write_mode` contract, xuất Parquet/Mongo theo `serving`. Còn: xuất nến sang Mongo cho chart (chờ port API) | ◐ |
| `batch/scheduler.py` | `pipelines/orchestration/dags/` | DE-2 | S2 | 5 DAG Airflow (DockerOperator): `vnstock_batch_daily`, `_intraday`, `vnstock_sectors_weekly`, `vnstock_quality_daily`, `vnstock_lake_maintenance`; lịch từ `batch.schedules` | ☑ |
| `pipeline/tools/seed_master.py` | `pipelines/ingestion/…/backfill_v1.py` | DE-2 | S2 | phát lại `/lake/master` v1 (WebHDFS hoặc bản copy) qua `to_bronze` + ContractRouter vào topic `.v1` → `hdfs_sink` ghi bronze (exactly-once, deadletter như dữ liệu sống); tick/quote/index/foreign/expected/session, bars, news (bỏ toàn văn) | ☑ |
| `pipeline/speed_layer.py`, `consumer_mongo.py` | `pipelines/speed/…/streaming` | DE-3 | S3 | **viết lại** trên Spark Structured Streaming (ADR-0005): `dnse.tick.v1` → kiểm DQ (lỗi → deadletter) → MERGE `silver.tick` + Mongo `serving_rt.tick` (TTL 7 ngày) + `rt_symbols`; `dnse.index.v1` → `rt_index` (giá trị, độ rộng, chuỗi 1 phút). Cửa sổ 1 giờ của v1 (`h1`) để API tính từ `serving_rt.tick` | ☑ |
| `pipeline/alert_engine.py`, `alerts.py` | `pipelines/speed/…/alerts` | DE-3 + DA-1 | S3 | service Python (ADR-0010), logic v1 giữ nguyên trên bản ghi `.v1`; luật mặc định (gồm các mặc định của v1) ở `contracts/rules/alerts/default.yaml`, ngưỡng riêng ở `app.watchlists`, luật tự đặt `app.alert_rules`; xuất `alerts.fired.v1` (`gold.alerts_fired`) + `app.alerts` | ☑ |
| `pipeline/notifier.py` | `services/notifier` (Slack client ở `vnstock_common.slack`) | DE-3 | S3 | hành vi v1 (gửi ngay alert đầu, gom 60 s, giờ im lặng, tổng hợp 15:30, trạng thái + độ trễ trong `app.alerts`, gửi nốt khi khởi động lại); gửi theo `channel` của luật (`dashboard` = không lên Slack); tham số từ `defaults` của contract luật; **mới**: `ops.deadletter.v1` → 1 tin #stock-ops / topic nguồn / 5 phút | ☑ |
| `app/api/main.py` (34 endpoint) | `services/api` (`market`, `content`, `user`) | DE-3 | S3 | `contracts/api/openapi.yaml` 1.1.0 (30 path, 37 operation, envelope `{meta, data}`); ghép batch `serving_batch.market_snapshot` + speed `serving_rt.rt_symbols` (LA-01); tiền thị trường theo VND (`*_vnd`), cấu hình người dùng giữ nghìn đ như `app.*` v1; top_search chưa có bản phục vụ | ☑ |
| `pipeline/portfolio.py` | `services/api/…/portfolio.py` + router portfolios | DE-3 | S3 | port nguyên (giá vốn nghìn đ/cp) | ☑ |
| `app/ui/streamlit_app.py` (9 trang) | `services/app` (`views/<trang>.py`) | DA-1 | S3 | chỉ gọi API v1.1 (giá nhận VND, hiển thị nghìn đ); màu theo `docs/04`; cấu hình cảnh báo watchlist theo luật contract; trang Mã: thay sổ lệnh (v2 không phục vụ quote) bằng TC/trần/sàn | ☑ |
| `pipeline/tools/kibana_setup.py` | `infra/kibana/kibana_setup.py` + `vnstock.ndjson` | DE-1 | S3 | data view `vnstock-tick-*` (`time`), `vnstock-news` (`published_at`); 3 dashboard: Thị trường (tick), Tin tức, Vận hành; deadletter giờ ở Kafka → notifier, không ở ES | ☑ |
| `ops/load_sampler.py`, `load_report.py` | `infra/scripts/load/` | DE-1 | S3 | lag theo consumer group v2, 3 DB Mongo, index `vnstock-*`, cổng từ `.env` (biến môi trường ghi đè) | ☑ |
| `tests/test_*.py` | `tests/` cạnh package tương ứng | owner module | theo module | | ☐ |
| — (mới) | `pipelines/ml/*`, `gold.sector_volatility`, `gold.price_predictions` | DS-1, DS-2 | S3–S4 | features/train (walk-forward, MLflow registry, `@champion`)/predict (Delta + Mongo + `ml.predictions.v1`); còn thiếu: DAG chạy predict hằng ngày, trang Dự báo | ◐ |
| `hadoop/*` | `infra/docker/hadoop/` | DE-1 | — | đã port | ☑ |
| `ops/mongo-backup.sh` | `infra/scripts/mongo-backup.sh` | DE-1 | — | đã port, backup DB `app` | ☑ |
| `docker-compose.yml`, `*/Dockerfile`, `requirements.txt` | `infra/compose/*`, `infra/docker/*`, `pyproject.toml` | DE-1 | — | đã dựng lại | ☑ |
| `docs/architecture/*` | `docs/03-architecture/diagrams/` | — | — | đã chuyển; bỏ `build_diagram.py` (sinh bản cũ, sẽ ghi đè HLD v2 vẽ tay) | ☑ |

## 2. Đổi tên

**Kafka topic** (v1 → mới): `dnse.tick` → `dnse.tick.v1` · `dnse.quote` → `dnse.quote.v1` · `dnse.index` → `dnse.index.v1` ·
`dnse.bars` → `dnse.bars.v1` · `news.raw` → `news.raw.v1` · `news.tagged` → `news.tagged.v1` · `alerts` → `alerts.fired.v1` ·
`dnse-deadletter` → `ops.deadletter.v1`. `dnse.foreign` → `dnse.foreign.v1` · `dnse.expected` → `dnse.expected.v1` ·
`dnse.session` → `dnse.session.v1` · `dnse.ohlc` → `dnse.ohlc.v1` · `corp.events` → `corp.events.v1` · `corp.results` → `corp.results.v1`
(contract Sprint 2). `dnse.secdef` không có topic: producer chỉ dùng nội bộ để gắn giá TC vào tick. (`dnse.refs`, `dnse.instruments` → `.v1`, đã port.)

**Kênh DNSE v1 bật lại ở Sprint 2** (contract + route `configs/env/base.yaml → dnse.routes`, kênh ở
`dnse.per_symbol_channels` / `dnse.session_markets`):

| Kênh | T | Dataset → topic | Bật? |
|---|---|---|---|
| `foreign.G1` | `f` | `bronze.dnse_foreign` → `dnse.foreign.v1` | ☑ bật |
| `expected_price.G1` | `e` | `bronze.dnse_expected` → `dnse.expected.v1` | ☑ bật |
| `session.{STO,STX,UPX}.G1` | `s` | `bronze.dnse_session` → `dnse.session.v1` | ☑ bật (kênh chung, không tốn stream theo mã) |
| `ohlc_closed.1` / `.1D` | `bc` | `bronze.dnse_ohlc_closed` → `dnse.ohlc.v1` (draft) | **không** — trùng nến REST, chỉ sớm hơn |

Mỗi kênh theo mã tốn 1 stream/mã (200 stream/kết nối): trước đây 3 kênh = 63 mã/kết nối; nay 5 kênh = 38 mã/kết nối
(380 mã với 10 kết nối); bật cả nến đóng = 7 kênh → 27 mã/kết nối.

**Mongo** (DB `market` v1 → 3 DB):

| v1 | Mới |
|---|---|
| `tick`, `quote`, `market_index`, `rt_*` | `serving_rt.*` |
| `batch_*`, `top_lists`, `daily_summary`, `sectors` | `serving_batch.*` |
| `watchlists`, `alert_rules`, `alerts`, `portfolios` | `app.*` (**giữ dữ liệu**) |

Chuyển dữ liệu người dùng (chạy 1 lần, từ bản backup v1):

```bash
docker compose exec mongo-backup mongorestore --uri="$MONGO_URI" --gzip --archive=/backups/<market-file>.archive.gz \
  --nsInclude="market.watchlists" --nsInclude="market.alert_rules" --nsInclude="market.portfolios" \
  --nsFrom="market.*" --nsTo="app.*"
```

**HDFS**: `/lake/master/<stream>/dt=…` (Parquet) → `/lake/bronze/<dataset>/…` (Delta): `python -m vnstock_ingestion.backfill_v1 --webhdfs http://<namenode v1>:9870` (hoặc `--dir` bản `hdfs dfs -get`) khi `hdfs-sink` đang chạy.

## 3. Mốc

| Sprint | Kết quả demo được |
|---|---|
| S1 | `make up-de-ingest`: tick thật → `dnse.tick.v1` có validate; tin → `news.raw.v1` |
| S2 | bronze/silver/gold Delta trên HDFS; Airflow chạy `vnstock_batch_daily`; DQ pass |
| S3 | Streaming → `serving_rt`; API v1 đủ endpoint; Streamlit 9 trang; cảnh báo Slack |
| S4 | MLflow champion; `ml.predictions.v1`; trang Dự báo; tag `v1.0.0` |
