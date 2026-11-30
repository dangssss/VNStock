# Data catalog

> Sinh tự động từ `contracts/` bằng `make catalog` — **không sửa tay**.

## Datasets

| Dataset | Owner | Consumers | Status | Lưu trữ | Khoá | Độ tươi | Mô tả |
|---|---|---|---|---|---|---|---|
| `bronze.dnse_bars` v1.1.0 | data-engineering | data-analysis, data-science | active | `/lake/bronze/dnse_bars` | symbol, resolution, bar_time, ingest_time | PT10M | Nến OHLC thô từ DNSE REST (snapshot trong phiên, lịch sử, backfill) cho mọi độ phân giải. |
| `bronze.dnse_index` v1.0.0 | data-engineering | data-analysis, data-science | active | `/lake/bronze/dnse_index` | event_id | PT5S | Giá trị chỉ số thị trường (VNINDEX, VN30, HNX, HNX30, UPCOM) thô từ DNSE. |
| `bronze.dnse_instruments` v1.0.0 | data-engineering | data-analysis, data-science | active | `/lake/bronze/dnse_instruments` | symbol, snapshot_date | P1D | Ảnh chụp hằng ngày danh mục mã của DNSE (GET /market/instruments): mọi nhóm chứng khoán — cổ phiếu, ETF, chứng quyền, trái phiếu, phái sinh, quỹ, chỉ số — kèm sàn, tên, ngày niêm yết, rổ chỉ số. Silver lọc theo nhu cầu. |
| `bronze.dnse_quote` v1.0.1 | data-engineering | data-science | active | `/lake/bronze/dnse_quote` | event_id | PT5S | Bước giá mua/bán (order book top-N) thô từ DNSE WebSocket. |
| `bronze.dnse_refs` v1.0.0 | data-engineering | data-analysis, data-science | active | `/lake/bronze/dnse_refs` | symbol, trade_date, ingest_time | P1D | Giá tham chiếu / trần / sàn CHÍNH THỨC trong ngày và trạng thái giao dịch của từng mã (DNSE REST /price/{symbol}/secdef, board G1). Cần cho UPCoM (tham chiếu = giá bình quân phiên trước, khác giá đóng cửa) và ngày GDKHQ (tham chiếu bị điều chỉnh). |
| `bronze.dnse_sectors` v1.0.0 | data-engineering | data-analysis, data-science | active | `/lake/bronze/dnse_sectors` | symbol, sector_id, snapshot_date | P8D | Ảnh chụp phân ngành của bảng giá DNSE: mỗi bản ghi = 1 mã thuộc 1 ngành tại 1 lần tải. Chỉ publish khi số mã đọc được của MỌI ngành khớp số trang ghi (thiếu là không publish, giữ ảnh chụp cũ). |
| `bronze.dnse_tick` v1.1.0 | data-engineering | data-science, data-analysis | active | `/lake/bronze/dnse_tick` | event_id | PT5S | Khớp lệnh thô từ DNSE WebSocket, giữ nguyên trường và đơn vị gốc. Nguồn sự thật bất biến. |
| `bronze.news_raw` v2.0.0 | data-engineering | data-science | active | `/lake/bronze/news_raw` | article_id | PT15M | Bài viết thô crawl từ DNSE Senses, chưa gắn mã/chủ đề. Chỉ metadata + sapo + mã Senses gắn — không có toàn văn (ADR-0009). 2.0.0: thêm published_at/symbols_source/source bắt buộc — topic news.raw.v1 chưa từng có dữ liệu hay consumer nên giữ tên topic. |
| `bronze.senses_top_search` v1.0.0 | data-engineering | data-analysis | active | `/lake/bronze/senses_top_search` | list, captured_at | PT1H | Ảnh chụp khối "Top tìm kiếm" của DNSE Senses (mã nhà đầu tư đang tìm nhiều), mỗi lần crawl 1 bản ghi. Serving ghi bản mới nhất vào Mongo serving_batch.top_lists — producer_dnse dùng để mở rộng tập mã realtime. |
| `silver.news_tagged` v1.0.0 | data-engineering | data-analysis, data-science | active | `/lake/silver/news_tagged` | article_id | PT10M | Bài viết đã gắn mã cổ phiếu và chủ đề, dùng cho tìm kiếm, cảnh báo tin và feature NLP. |
| `silver.sector_map` v1.1.0 | data-engineering | data-analysis, data-science | active | `/lake/silver/sector_map` | symbol | P8D | Bảng tham chiếu mã ↔ sàn ↔ ngành (SCD type 1, ghi đè mỗi lần tính): ảnh chụp ngành mới nhất ghép với danh mục mã mới nhất để có sàn. 1.1.0: do batch job tạo (không phải ingestion), thêm sector_id. |
| `silver.tick` v1.0.0 | data-engineering | data-analysis, data-science | active | `/lake/silver/tick` | event_id | PT10S | Khớp lệnh đã khử trùng, quy đổi đơn vị chuẩn (VND, cổ phiếu) và gắn giá tham chiếu. |
| `gold.bars_1d` v1.0.0 | data-engineering | data-analysis, data-science | active | `/lake/gold/bars_1d` | symbol, trade_date | P1D | Nến ngày chuẩn hoá (VND, CP) toàn thị trường — bản duy nhất cho mọi phân tích và feature theo ngày. |
| `gold.market_snapshot` v1.0.0 | data-analysis | data-engineering, data-science | active | `/lake/gold/market_snapshot` | symbol, trade_date | PT10M | Ảnh chụp thị trường theo mã cho dashboard — xếp hạng, nổi bật, độ rộng (batch view). |
| `gold.price_predictions` v1.0.0 | data-science | data-engineering, data-analysis | draft | `/lake/gold/price_predictions` | symbol, prediction_date, model_version | P1D | Kết quả batch prediction (biến động giá/ngành) — giao diện giữa DS và serving/alert. |
| `gold.sector_volatility` v1.0.0 | data-analysis | data-science | draft | `/lake/gold/sector_volatility` | sector, trade_date | P1D | Biến động (volatility) theo mã và theo ngành, cửa sổ 20 phiên — đầu vào feature cho ml-trainer. |

## Metrics

| Metric | Set | Owner | Dataset | Định nghĩa | Đơn vị |
|---|---|---|---|---|---|
| **Số mã tăng** (`advancers`) | market | data-analysis | `gold.market_snapshot` | `count_if(pct_change > 0)` | mã |
| **Số mã giảm** (`decliners`) | market | data-analysis | `gold.market_snapshot` | `count_if(pct_change < 0)` | mã |
| **Độ rộng thị trường** (`breadth_ratio`) | market | data-analysis | `gold.market_snapshot` | `count_if(pct_change > 0) / nullif(count_if(pct_change <> 0), 0)` | ratio |
| **Giá trị giao dịch** (`total_value`) | market | data-analysis | `gold.market_snapshot` | `sum(value_vnd)` | VND |
| **Mã đột biến KL** (`volume_spike_count`) | market | data-analysis | `gold.market_snapshot` | `count_if(volume_ratio >= 2)` | mã |
| **Top tăng giá** (`top_gainers`) | market | data-analysis | `gold.market_snapshot` | `row_number() over (partition by trade_date order by pct_change desc)` | hạng |
| **Biến động 20 phiên** (`volatility_20d`) | risk | data-science | `gold.bars_1d` | `stddev_samp(ln(close_vnd / lag(close_vnd) over w)) * sqrt(252) * 100` | % |
| **Biến động ngành** (`sector_volatility_20d`) | risk | data-science | `gold.sector_volatility` | `avg(volatility_20d)` | % |

## Kafka topics

| Topic | Dataset | Key | Producer | Consumers |
|---|---|---|---|---|
| `alerts.fired.v1` | - | symbol | `pipelines/speed/streaming` | services/notifier |
| `dnse.bars.v1` | bronze.dnse_bars | symbol | `pipelines/ingestion/rest_ingest` | pipelines/batch/sinks/hdfs_sink |
| `dnse.index.v1` | bronze.dnse_index | index_name | `pipelines/ingestion/producer_dnse` | pipelines/speed/streaming, pipelines/batch/sinks/hdfs_sink |
| `dnse.instruments.v1` | bronze.dnse_instruments | symbol | `pipelines/ingestion/rest_ingest` | pipelines/batch/sinks/hdfs_sink |
| `dnse.quote.v1` | bronze.dnse_quote | symbol | `pipelines/ingestion/producer_dnse` | pipelines/batch/sinks/hdfs_sink |
| `dnse.refs.v1` | bronze.dnse_refs | symbol | `pipelines/ingestion/rest_ingest` | pipelines/batch/sinks/hdfs_sink |
| `dnse.sectors.v1` | bronze.dnse_sectors | symbol | `pipelines/ingestion/sector_loader` | pipelines/batch/sinks/hdfs_sink |
| `dnse.tick.v1` | bronze.dnse_tick | symbol | `pipelines/ingestion/producer_dnse` | pipelines/speed/streaming, pipelines/batch/sinks/hdfs_sink, pipelines/batch/sinks/es_sink |
| `ml.predictions.v1` | gold.price_predictions | symbol | `pipelines/ml/predict` | services/api, pipelines/speed/streaming |
| `news.raw.v1` | bronze.news_raw | article_id | `pipelines/ingestion/news_crawler` | pipelines/batch/enrichment/news_processor, pipelines/batch/sinks/hdfs_sink |
| `news.tagged.v1` | silver.news_tagged | article_id | `pipelines/batch/enrichment/news_processor` | pipelines/batch/sinks/es_sink, pipelines/speed/streaming |
| `ops.deadletter.v1` | - | source_topic | `*` | services/notifier |
| `senses.top_search.v1` | bronze.senses_top_search | list | `pipelines/ingestion/news_crawler` | pipelines/batch/sinks/hdfs_sink, pipelines/batch/sinks/mongo_sink |

