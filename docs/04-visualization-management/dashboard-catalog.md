# Dashboard catalog

> Mọi trang/dashboard đang có hoặc dự kiến. Thêm dòng **trước** khi làm (trạng thái `planned`). Owner: DA.
> Trạng thái: `planned` → `building` → `live` → `retired`. Cột "Port từ" chỉ nơi code cũ trong `archive/v1-poc`.

## Streamlit (`services/app`) — end-user

| Trang | Câu hỏi trả lời | Metric / dữ liệu | Endpoint | Làm mới | Owner | Trạng thái | Port từ |
|---|---|---|---|---|---|---|---|
| Thị trường | Thị trường hôm nay ra sao? | `market.*`, chỉ số | `/market/insight`, `/rankings/{kind}` | 30 s | DA | planned | `app/ui/streamlit_app.py` |
| Xu hướng | Ngành/nhóm nào đang hút tiền? | `market.total_value` theo ngành | `/categories/trending` | 1 phút | DA | planned | idem |
| Nổi bật | Mã nào bất thường hôm nay? | `volume_spike_count`, `is_ath` | `/highlights` | 1 phút | DA | planned | idem |
| Mã cổ phiếu | Diễn biến + tin + sự kiện của 1 mã | `gold.bars_1d`, tin, KQKD | `/symbols/{s}`, `/series`, `/events` | 30 s | DA | planned | idem |
| Tin tức | Tin mới theo mã/từ khoá | `silver.news_tagged` | `/news` | 1 phút | DA | planned | idem |
| Watchlist | Danh mục theo dõi của tôi | `serving_rt` | `/watchlists/*` | 10 s | DA | planned | idem |
| Danh mục đầu tư | Lãi/lỗ danh mục | `serving_rt` + `app.portfolios` | `/portfolios/*` | 30 s | DA | planned | idem |
| Sự kiện | Lịch ĐHCĐ, cổ tức, GDKHQ | corp events | `/corp-events` | 1 ngày | DA | planned | idem |
| Cảnh báo | Cảnh báo đã nhận, luật của tôi | `alerts.fired.v1` | `/alerts`, `/alert-rules` | 10 s | DA | planned | idem |
| Dự báo *(mới)* | Mã/ngành nào có thể biến động mạnh? | `gold.price_predictions` | `/predictions` | 1 ngày | DA + DS | planned | — |

## Kibana — admin portal (nội bộ)

| Dashboard | Câu hỏi | Nguồn | Owner | Trạng thái | Port từ |
|---|---|---|---|---|---|
| Thị trường (DNSE) | Dữ liệu tick có chảy đúng? | `vnstock-tick-*` | DE | planned | `pipeline/tools/kibana_setup.py` |
| Vận hành pipeline | Lag, lỗi, deadletter, throughput | log JSON, `ops.deadletter.v1` | DE | planned | idem |
| Data health *(mới)* | Check DQ nào fail? | `serving_batch.dq_runs` | DE + DA | planned | — |
