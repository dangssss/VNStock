# 01 — Problem framing

> Tài liệu này trả lời **vì sao** dự án tồn tại. Mọi tính năng/dataset/model mới phải chỉ ra được nó phục vụ
> mục tiêu nào ở §2 và đo bằng chỉ số nào ở §5. Bản PRD chi tiết giữ nội bộ (`docs/_private/`, lead quản lý).

## 1. Vấn đề

Nhà đầu tư cá nhân phải mở nhiều nơi để nắm thị trường (bảng giá, trang tin, công bố thông tin, lịch sự kiện).
Tin quan trọng về mã đang nắm giữ dễ bị bỏ lỡ; biến động bất thường (trần/sàn, khối lượng đột biến) thường
chỉ được biết khi đã muộn.

**Câu hỏi phân tích chính** (dùng để chọn kỹ thuật — xem §4):

| # | Câu hỏi | Loại phân tích | Role chính |
|---|---|---|---|
| Q1 | Thị trường/ngành/mã đang diễn biến thế nào *ngay lúc này*? | Descriptive (realtime) | DE + DA |
| Q2 | Vì sao một mã/ngành biến động mạnh hôm nay (tin, khối lượng, ngành)? | Diagnostic | DA |
| Q3 | Mã/ngành nào có khả năng biến động mạnh trong N phiên tới? | Predictive | DS |
| Q4 | Khi nào cần báo cho người dùng và báo gì? | Prescriptive (rule + model) | DA + DS |

## 2. Mục tiêu

1. **Một màn hình** cho bức tranh thị trường trong phiên: chỉ số, độ rộng, top tăng/giảm, nổi bật.
2. **Cảnh báo chủ động** khi giá/khối lượng/tin tức liên quan danh mục thay đổi.
3. **Tin tức gắn mã** để lọc theo danh mục.
4. **Dự báo biến động** giá/ngành làm tín hiệu bổ sung cho cảnh báo (ML).
5. Nền tảng **Big Data** đúng kiến trúc Lambda để học/đánh giá: ingest → lake → batch/speed → serving.

## 3. Người dùng (persona)

| Persona | Nhu cầu | Chạm hệ thống qua |
|---|---|---|
| Nhà đầu tư cá nhân | Theo dõi 10–50 mã, nhận cảnh báo, đọc tin liên quan | Streamlit app, Slack |
| Người phân tích / tự học dữ liệu | Truy vấn lịch sử, biểu đồ, xuất dữ liệu | Parquet export + DuckDB/Jupyter, API |
| Team vận hành (nội bộ) | Biết pipeline khoẻ hay không | Kibana, Airflow, #stock-ops |

## 4. Phạm vi

**Trong phạm vi:** cổ phiếu HOSE, HNX, UPCoM; chỉ số VNINDEX, VN30, HNX, HNX30, UPCOM; tin tiếng Việt từ DNSE Senses;
dashboard web; cảnh báo Slack; dự báo biến động theo mã/ngành (batch, hằng ngày).

**Ngoài phạm vi:** đặt lệnh / giao dịch tự động; **khuyến nghị đầu tư**; phái sinh, chứng quyền, trái phiếu; app mobile native.

> Hệ thống chỉ cung cấp thông tin, **không phải khuyến nghị đầu tư** — mọi dashboard phải hiển thị câu này.

## 5. Chỉ số thành công

| Chỉ số | Mục tiêu | Đo ở đâu | Owner |
|---|---|---|---|
| Độ trễ giá: sàn khớp → hiện trên dashboard | ≤ 3 s (p95) | `silver.tick.ingest_time − ts`, API `/health` | DE |
| Độ trễ cảnh báo giá | ≤ 10 s (p95) | `alerts.fired.v1` vs tick gốc | DE |
| Độ trễ tin: đăng → dashboard | ≤ 10 phút | `silver.news_tagged` | DE |
| Gắn đúng mã cho bài viết (mẫu 100 bài) | ≥ 90% | đánh giá thủ công hàng tháng | DS |
| Mất tick trong phiên (so KL khớp của sàn) | ≤ 0,5% | DQ `silver_tick` + đối chiếu `gold.bars_1d` | DE |
| Model biến động vượt baseline (naive vol 20 phiên) | ≥ 10% QLIKE tốt hơn naive **và** thắng HAR-log (Diebold–Mariano p < 0,05), theo walk-forward; MAE báo cáo kèm (ADR-0013) | MLflow | DS |
| Dashboard tải trang đầu | ≤ 2 s | đo tay mỗi release | DA |

## 6. Ràng buộc & giả định

- Nguồn duy nhất: **DNSE OpenAPI** (WebSocket + REST) + DNSE Senses. Giới hạn 200 stream/kết nối, ~270 mã realtime.
- Hạ tầng: laptop 8 GB RAM / thành viên + 1 máy chủ chung → chạy Docker theo profile role (xem `docs/team`).
- Đỉnh tải đã đo (27/11/2026, 44 mã): 293 msg/s lúc 13:00; ~0,6 GB dữ liệu/phiên.
- Dữ liệu thị trường không được phân phối lại ra ngoài team; chia sẻ demo chỉ qua Streamlit.

## 7. Rủi ro chính

| Rủi ro | Ảnh hưởng | Giảm thiểu |
|---|---|---|
| Kafka 1 broker (SPOF) | Mất dữ liệu khi broker chết | Retention 7 ngày, producer backoff, lake là nguồn sự thật, chấp nhận ở quy mô dev |
| DNSE đổi format không báo | Pipeline vỡ | `known_quirks` trong contract, bronze `allow_extra_fields`, dead-letter topic |
| Thiếu RAM khi chạy đủ stack | Service bị OOM | Profile theo role, giới hạn memory trong compose |
| Model overfit dữ liệu ngắn | Cảnh báo sai | Walk-forward validation, `@champion` chỉ đổi qua PR |

## 8. Câu hỏi mở

Theo dõi bằng GitHub issue label `question`. Khi chốt → ghi vào ADR hoặc cập nhật tài liệu này.
