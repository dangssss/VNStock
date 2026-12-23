# Data catalog

> Sinh tự động từ `contracts/` bằng `make catalog` — **không sửa tay**.

## Datasets

| Dataset | Owner | Consumers | Status | Lưu trữ | Khoá | Độ tươi | Mô tả |
|---|---|---|---|---|---|---|---|
| `bronze.business_results` v1.0.0 | data-engineering | data-analysis, data-science | active | `/lake/bronze/business_results` | article_id, parser_version | P1D | Kết quả kinh doanh tách từ bài "BCTC …" ở trang Kết quả kinh doanh của DNSE Senses: 1 bản ghi / bài. Chỉ lưu số liệu tách ra (lợi nhuận, % tăng trưởng, bảng 5 kỳ) và metadata bài, không lưu văn bản bài (ADR-0009). Nhiều bài cùng kỳ (BCTC soát xét, kiểm toán) → silver.business_results giữ bản mới nhất. |
| `bronze.corp_events` v1.0.0 | data-engineering | data-analysis, data-science | active | `/lake/bronze/corp_events` | observation_id | P1D | Sự kiện doanh nghiệp (cổ tức, thưởng/phát hành cổ phiếu, ĐHCĐ) đọc từ trang Sự kiện của DNSE Senses. Mỗi bản ghi là 1 LẦN QUAN SÁT 1 sự kiện ở 1 khối trang (danh sách, "Sự kiện sắp diễn ra", trang chi tiết); chỉ gửi khi nội dung quan sát mới hoặc đổi. Gộp nhiều đợt chi cùng ngày, lịch sử thay đổi, cờ đủ dữ liệu → silver.corp_events. |
| `bronze.dnse_bars` v1.2.0 | data-engineering | data-analysis, data-science | active | `/lake/bronze/dnse_bars` | symbol, resolution, bar_time, ingest_time | PT10M | Nến OHLC thô từ DNSE REST (snapshot trong phiên, lịch sử, backfill) cho mọi độ phân giải. |
| `bronze.dnse_expected` v1.1.0 | data-engineering | data-analysis, data-science | active | `/lake/bronze/dnse_expected` | event_id | PT5S | Giá và khối lượng khớp dự kiến trong phiên khớp lệnh định kỳ (ATO, ATC), thô từ kênh expected_price.G1 của DNSE WebSocket (T="e"). Chỉ có message trong phiên định kỳ — ngoài đó kênh im lặng (30/11/2026: bắt đầu đúng 14:30). |
| `bronze.dnse_foreign` v1.1.0 | data-engineering | data-analysis, data-science | active | `/lake/bronze/dnse_foreign` | event_id | PT2M | Giao dịch khối ngoại luỹ kế trong phiên theo mã, thô từ kênh foreign.G1 của DNSE WebSocket (T="f"), khoảng 1 bản ghi/phút/mã, đến trễ 0–85 s (trung vị 35 s) sau giờ sàn. Khác tick: tiền tính bằng ĐỒNG, khối lượng bằng CỔ PHIẾU (đối chiếu 30/11/2026: GT/KL ≈ giá khớp × 1.000). |
| `bronze.dnse_index` v1.0.0 | data-engineering | data-analysis, data-science | active | `/lake/bronze/dnse_index` | event_id | PT5S | Giá trị chỉ số thị trường (VNINDEX, VN30, HNX, HNX30, UPCOM) thô từ DNSE. |
| `bronze.dnse_instruments` v1.0.0 | data-engineering | data-analysis, data-science | active | `/lake/bronze/dnse_instruments` | symbol, snapshot_date | P1D | Ảnh chụp hằng ngày danh mục mã của DNSE (GET /market/instruments): mọi nhóm chứng khoán — cổ phiếu, ETF, chứng quyền, trái phiếu, phái sinh, quỹ, chỉ số — kèm sàn, tên, ngày niêm yết, rổ chỉ số. Silver lọc theo nhu cầu. |
| `bronze.dnse_ohlc_closed` v1.0.0 | data-engineering | data-analysis, data-science | draft | `/lake/bronze/dnse_ohlc_closed` | event_id | PT2M | Nến vừa đóng từ kênh ohlc_closed.1 / ohlc_closed.1D của DNSE WebSocket (T="bc"). Đối chiếu 30/11/2026: giá trị trùng hoàn toàn với nến REST cùng phút (bronze.dnse_bars) nhưng đến sau khi đóng nến khoảng 1 phút thay vì 6 phút. Cùng tên cột với bronze.dnse_bars để silver gộp 2 nguồn. CHƯA BẬT (30/11/2026): mỗi kênh theo mã tốn 1 stream/mã trong giới hạn 200 stream/kết nối, mà dữ liệu không thêm gì so với REST — bật khi speed layer cần nến < 6 phút. |
| `bronze.dnse_quote` v1.0.1 | data-engineering | data-science | active | `/lake/bronze/dnse_quote` | event_id | PT5S | Bước giá mua/bán (order book top-N) thô từ DNSE WebSocket. |
| `bronze.dnse_refs` v1.0.0 | data-engineering | data-analysis, data-science | active | `/lake/bronze/dnse_refs` | symbol, trade_date, ingest_time | P1D | Giá tham chiếu / trần / sàn CHÍNH THỨC trong ngày và trạng thái giao dịch của từng mã (DNSE REST /price/{symbol}/secdef, board G1). Cần cho UPCoM (tham chiếu = giá bình quân phiên trước, khác giá đóng cửa) và ngày GDKHQ (tham chiếu bị điều chỉnh). |
| `bronze.dnse_sectors` v1.0.0 | data-engineering | data-analysis, data-science | active | `/lake/bronze/dnse_sectors` | symbol, sector_id, snapshot_date | P8D | Ảnh chụp phân ngành của bảng giá DNSE: mỗi bản ghi = 1 mã thuộc 1 ngành tại 1 lần tải. Chỉ publish khi số mã đọc được của MỌI ngành khớp số trang ghi (thiếu là không publish, giữ ảnh chụp cũ). |
| `bronze.dnse_session` v1.0.1 | data-engineering | data-analysis, data-science | active | `/lake/bronze/dnse_session` | event_id | PT5S | Sự kiện chuyển phiên giao dịch theo sàn, thô từ kênh session.{STO,STX,UPX}.G1 của DNSE WebSocket (T="s"). Vài message/ngày/sàn, chỉ lúc chuyển phiên. Speed layer dùng để biết đang ATC/đóng cửa thay vì đoán theo giờ. |
| `bronze.dnse_tick` v1.2.0 | data-engineering | data-science, data-analysis | active | `/lake/bronze/dnse_tick` | event_id | PT5S | Khớp lệnh thô từ DNSE WebSocket, giữ nguyên trường và đơn vị gốc. Nguồn sự thật bất biến. |
| `bronze.news_raw` v2.0.0 | data-engineering | data-science | active | `/lake/bronze/news_raw` | article_id | PT15M | Bài viết thô crawl từ DNSE Senses, chưa gắn mã/chủ đề. Chỉ metadata + sapo + mã Senses gắn — không có toàn văn (ADR-0009). 2.0.0: thêm published_at/symbols_source/source bắt buộc — topic news.raw.v1 chưa từng có dữ liệu hay consumer nên giữ tên topic. |
| `bronze.senses_top_search` v1.0.0 | data-engineering | data-analysis | active | `/lake/bronze/senses_top_search` | list, captured_at | PT1H | Ảnh chụp khối "Top tìm kiếm" của DNSE Senses (mã nhà đầu tư đang tìm nhiều), mỗi lần crawl 1 bản ghi. Serving ghi bản mới nhất vào Mongo serving_batch.top_lists — producer_dnse dùng để mở rộng tập mã realtime. |
| `silver.business_results` v1.0.0 | data-engineering | data-analysis, data-science | draft | `/lake/silver/business_results` | symbol, period | P1D | Kết quả kinh doanh 1 dòng / (mã, kỳ). Nhiều bài cùng kỳ → giữ số của bài đăng sau cùng, không ghi đè bằng null, lưu lịch sử thay đổi (BR-02). Dùng cho trang mã, cảnh báo KQKD (BR-03) và đặc trưng cơ bản của DS. |
| `silver.corp_events` v1.0.0 | data-engineering | data-analysis, data-science | draft | `/lake/silver/corp_events` | event_key | P1D | Lịch sự kiện doanh nghiệp đã hợp nhất, 1 dòng / sự kiện (event_key). Gộp mọi lần quan sát bronze: trường mới không ghi đè giá trị cũ bằng null, nhiều đợt chi cùng ngày GDKHQ cộng dồn (vd FPT 28/05/2026: 1.000 + 1.000 đ), điều khoản mâu thuẫn → conflict_terms. Dùng để tính giá tham chiếu điều chỉnh ngày GDKHQ (EV-07) và cảnh báo AL-10. |
| `silver.news_tagged` v1.2.0 | data-engineering | data-analysis, data-science | active | `/lake/silver/news_tagged` | article_id | PT10M | Bài viết đã gắn mã cổ phiếu và chủ đề, dùng cho tìm kiếm, cảnh báo tin và feature NLP. |
| `silver.sector_map` v1.2.0 | data-engineering | data-analysis, data-science | active | `/lake/silver/sector_map` | symbol | P8D | Bảng tham chiếu mã ↔ sàn ↔ ngành (SCD type 1, ghi đè mỗi lần tính): ảnh chụp ngành mới nhất ghép với danh mục mã mới nhất để có sàn. 1.1.0: do batch job tạo (không phải ingestion), thêm sector_id. |
| `silver.tick` v1.0.0 | data-engineering | data-analysis, data-science | active | `/lake/silver/tick` | event_id | PT10S | Khớp lệnh đã khử trùng, quy đổi đơn vị chuẩn (VND, cổ phiếu) và gắn giá tham chiếu. |
| `gold.alerts_fired` v1.0.0 | data-engineering | data-analysis | active | `alerts.fired.v1` | alert_id | - | Cảnh báo đã kích hoạt (PRD-03) — mỗi bản ghi là 1 lần bắn của 1 luật cho 1 mã (hoặc 1 chỉ số / 1 bài viết). `alert_id` xác định từ (luật, mã, chiều, cửa sổ cooldown hoặc bậc trong ngày) nên đọc lại Kafka không bắn trùng. Notifier gửi Slack theo `channel` và cập nhật trạng thái gửi ở Mongo app.alerts. |
| `gold.bars_1d` v1.1.0 | data-engineering | data-analysis, data-science | active | `/lake/gold/bars_1d` | symbol, trade_date | P1D | Nến ngày chuẩn hoá (VND, CP) toàn thị trường — bản duy nhất cho mọi phân tích và feature theo ngày. |
| `gold.market_snapshot` v1.1.0 | data-analysis | data-engineering, data-science | active | `/lake/gold/market_snapshot` | symbol, trade_date | PT10M | Ảnh chụp thị trường theo mã cho dashboard — xếp hạng, nổi bật, độ rộng (batch view). |
| `gold.ml_features` v1.1.0 | data-science | - | draft | `/lake/gold/ml_features` | symbol, trade_date, feature_set_version | P1D | Feature store offline của khối ML (ADR-0013 mục 3): một dòng cho mỗi (mã, phiên) trên lưới phiên, tính bằng Spark trong batch layer. train và predict cùng đọc bảng này. Mọi feature tại phiên t chỉ dùng dữ liệu của các phiên ≤ t. Nhãn không nằm ở đây. Ngày cả thị trường nghỉ không có dòng; không reindex về lịch ngày liên tục rồi forward-fill. 1.1.0 (T080): thêm is_traded, label_excluded, after_last_bar, source_data_version để người đọc tự tính nhãn và ghi đúng data_version; mỗi lần chạy tính lại toàn lịch sử và ghi đè partition feature_set_version. |
| `gold.ml_monitoring` v1.0.0 | data-science | data-engineering | draft | `/lake/gold/ml_monitoring` | run_date, layer, metric, subject | P1D | Kết quả monitoring 5 lớp của khối ML sau mỗi lần predict (ADR-0013 mục 9): hệ thống, chất lượng dữ liệu, drift, hiệu năng trên nhãn trễ, nghiệp vụ. Dạng dài: một dòng = một chỉ số của một đối tượng trong một ngày, nên thêm chỉ số không phải đổi schema. status là trạng thái thô của từng chỉ số; luật chỉ cảnh báo khi drift đi kèm hiệu năng xấu nằm ở monitor (T082). |
| `gold.price_predictions` v1.1.0 | data-science | data-engineering, data-analysis | draft | `/lake/gold/price_predictions` | symbol, prediction_date, model_version | P1D | Kết quả batch prediction (biến động giá) — giao diện giữa DS và serving/alert. Mỗi ngày: bản champion (hoặc fallback khi không nạp được model hay DQ lỗi) và bản chấm bóng challenger (ADR-0013 mục 7). 1.1.0: thêm field lineage và phục vụ (tuỳ chọn), write_mode merge, upstream gold.ml_features, ghi rõ đơn vị score. |
| `gold.sector_predictions` v1.0.0 | data-science | data-engineering, data-analysis | draft | `/lake/gold/sector_predictions` | sector, prediction_date | P1D | Dự báo biến động theo ngành: trung bình dự báo của các mã trong ngành, gộp từ bản phát hành (champion hoặc fallback) của gold.price_predictions trong cùng lần chạy. Không phải biến động của chỉ số hay rổ ngành (rổ thấp hơn nhờ đa dạng hoá). Chỉ có ngành từ 5 mã được chấm. Không có bản challenger. |
| `gold.sector_volatility` v1.0.1 | data-analysis | data-science | draft | `/lake/gold/sector_volatility` | sector, trade_date | P1D | Biến động (volatility) theo mã và theo ngành, cửa sổ 20 phiên — đầu vào feature cho ml-trainer. |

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
| `alerts.fired.v1` | gold.alerts_fired | symbol | `pipelines/speed/alerts` | services/notifier, services/api |
| `corp.events.v1` | bronze.corp_events | symbol | `pipelines/ingestion/news_crawler` | pipelines/batch/sinks/hdfs_sink |
| `corp.results.v1` | bronze.business_results | symbol | `pipelines/ingestion/news_crawler` | pipelines/batch/sinks/hdfs_sink, pipelines/speed/streaming |
| `dnse.bars.v1` | bronze.dnse_bars | symbol | `pipelines/ingestion/rest_ingest` | pipelines/batch/sinks/hdfs_sink |
| `dnse.expected.v1` | bronze.dnse_expected | symbol | `pipelines/ingestion/producer_dnse` | pipelines/speed/streaming, pipelines/batch/sinks/hdfs_sink |
| `dnse.foreign.v1` | bronze.dnse_foreign | symbol | `pipelines/ingestion/producer_dnse` | pipelines/speed/streaming, pipelines/batch/sinks/hdfs_sink |
| `dnse.index.v1` | bronze.dnse_index | index_name | `pipelines/ingestion/producer_dnse` | pipelines/speed/streaming, pipelines/batch/sinks/hdfs_sink |
| `dnse.instruments.v1` | bronze.dnse_instruments | symbol | `pipelines/ingestion/rest_ingest` | pipelines/batch/sinks/hdfs_sink |
| `dnse.ohlc.v1` | bronze.dnse_ohlc_closed | symbol | `pipelines/ingestion/producer_dnse` | pipelines/batch/sinks/hdfs_sink |
| `dnse.quote.v1` | bronze.dnse_quote | symbol | `pipelines/ingestion/producer_dnse` | pipelines/batch/sinks/hdfs_sink |
| `dnse.refs.v1` | bronze.dnse_refs | symbol | `pipelines/ingestion/rest_ingest` | pipelines/batch/sinks/hdfs_sink |
| `dnse.sectors.v1` | bronze.dnse_sectors | symbol | `pipelines/ingestion/sector_loader` | pipelines/batch/sinks/hdfs_sink |
| `dnse.session.v1` | bronze.dnse_session | marketId | `pipelines/ingestion/producer_dnse` | pipelines/speed/streaming, pipelines/batch/sinks/hdfs_sink |
| `dnse.tick.v1` | bronze.dnse_tick | symbol | `pipelines/ingestion/producer_dnse` | pipelines/speed/streaming, pipelines/batch/sinks/hdfs_sink, pipelines/batch/sinks/es_sink |
| `ml.predictions.v1` | gold.price_predictions | symbol | `pipelines/ml/predict` | services/api, pipelines/speed/streaming |
| `news.raw.v1` | bronze.news_raw | article_id | `pipelines/ingestion/news_crawler` | pipelines/batch/enrichment/news_processor, pipelines/batch/sinks/hdfs_sink |
| `news.tagged.v1` | silver.news_tagged | article_id | `pipelines/batch/enrichment/news_processor` | pipelines/batch/sinks/es_sink, pipelines/speed/streaming |
| `ops.deadletter.v1` | - | source_topic | `*` | services/notifier |
| `senses.top_search.v1` | bronze.senses_top_search | list | `pipelines/ingestion/news_crawler` | pipelines/batch/sinks/hdfs_sink, pipelines/batch/sinks/mongo_sink |
