# 04 — Visualization management

> Quản lý **vòng đời** của mọi dashboard/trang/biểu đồ: ai yêu cầu, ai làm, đọc metric nào, chuẩn trình bày,
> khi nào gỡ. Owner: **Data Analysis**. Danh sách hiện có: [dashboard-catalog.md](dashboard-catalog.md).

## 1. Công cụ theo mục đích

| Mục đích | Người xem | Công cụ | Nguồn dữ liệu được phép |
|---|---|---|---|
| Sản phẩm cho end-user | Nhà đầu tư, demo team | **Streamlit** (`services/app`) | **Chỉ Serving API** `/api/v1/*` |
| Vận hành / giám sát pipeline | DE, lead | **Kibana** (admin portal, nội bộ) | Elasticsearch (log, tick, DQ runs) |
| Phân tích khám phá, báo cáo | DA, DS | **Jupyter + DuckDB/pandas** (`notebooks/`) | Parquet `/lake/exports`, dataset DVC |
| ML experiment | DS | **MLflow UI** | MLflow tracking |
| Điều phối | DE | **Airflow UI** | — |
| BI tự phục vụ *(P2)* | DA | Superset/Metabase | gold exports |

**Quy tắc vàng:** một con số xuất hiện ở ≥ 2 nơi (dashboard, API, báo cáo) thì phải là **metric trong
`contracts/metrics/`** — không tự tính lại trong code UI.

## 2. Vòng đời dashboard

```
Yêu cầu (issue "task", layer=serving) → Spec (bảng ở §3) → Contract (metric/API nếu thiếu)
  → Build (PR services/app hoặc Kibana export) → Review DA + người yêu cầu → Release → Theo dõi dùng → Gỡ/Hợp nhất
```

1. **Spec trước khi code** — điền 1 dòng mới trong [dashboard-catalog.md](dashboard-catalog.md) với trạng thái `planned`.
2. Metric hoặc endpoint chưa có → mở issue *Contract change* (DA viết metric, DE làm endpoint).
3. Kibana dashboard: export `ndjson` vào `infra/kibana/` để tái tạo được (không chỉnh tay trên UI rồi bỏ đó).
4. Review: đúng metric, đúng đơn vị, có disclaimer, tải ≤ 2 s, hiển thị được khi dữ liệu rỗng / ngoài giờ GD.
5. Gỡ trang không ai dùng sau 2 sprint → trạng thái `retired`, xoá code.

## 3. Mẫu spec (1 trang/biểu đồ)

| Trường | Ví dụ |
|---|---|
| Tên / vị trí | Trang "Thị trường" › khối Độ rộng |
| Câu hỏi trả lời | Thị trường hôm nay nghiêng tăng hay giảm, ở sàn/ngành nào? |
| Người xem | Nhà đầu tư cá nhân |
| Metric | `market.advancers`, `market.decliners`, `market.breadth_ratio` |
| Endpoint | `GET /api/v1/market/insight?window=24h` |
| Dạng biểu đồ | Bar chồng 100% theo sàn + số tổng |
| Làm mới | 30 s trong phiên; ngoài giờ hiển thị phiên gần nhất + nhãn thời điểm |
| Owner | DA-1 |

## 4. Chuẩn trình bày

**Màu theo quy ước bảng giá Việt Nam** (dùng hằng số chung trong `services/app`, không hard-code từng trang):

| Trạng thái | Màu | Hex |
|---|---|---|
| Tăng | xanh lá | `#16a34a` |
| Giảm | đỏ | `#dc2626` |
| Đứng giá (tham chiếu) | vàng | `#ca8a04` |
| Trần | tím | `#9333ea` |
| Sàn | xanh lơ | `#0891b2` |

**Số liệu:**
- Giá hiển thị nghìn đồng 1 chữ số thập phân khi bảng giá (`46,9`), VND đầy đủ ở chi tiết (`46.900 ₫`).
- Giá trị lớn: `1,2 tỷ`, `350 tr`; khối lượng: `1,2 tr CP`. Phần trăm: 2 chữ số, có dấu (`+2,35%`).
- Định dạng số theo locale `vi-VN` (dấu `.` phân cách nghìn, `,` thập phân).
- Luôn ghi **thời điểm dữ liệu** (“cập nhật 14:32:05”) và **lớp** (realtime/batch) khi khác nhau.

**Biểu đồ:**
- Chuỗi giá → line/candlestick; so sánh mã/ngành → bar ngang sắp xếp; phân phối → histogram; tương quan → scatter.
- Không dùng pie > 5 phần, không 3D, không trục kép trừ giá + khối lượng (khối lượng dạng cột mờ).
- Tiêu đề biểu đồ là **câu kết luận** (“Ngân hàng dẫn dắt phiên tăng”) khi dùng cho báo cáo; là **câu hỏi** trên dashboard sản phẩm.
- Mọi trang có dòng: *“Thông tin tham khảo, không phải khuyến nghị đầu tư.”*

## 5. Quyền & chia sẻ

- Streamlit là kênh chia sẻ duy nhất ra ngoài máy (mật khẩu `APP_PASSWORD`, khoá 5 phút sau 5 lần sai; demo ra ngoài qua staging: [runbook truy cập](../runbook/staging-access.md)).
- Kibana, Airflow, API: chỉ `127.0.0.1` / máy chủ prod qua VPN-tunnel. MLflow ra ngoài chỉ qua staging, có đăng nhập (`MLFLOW_ADMIN_PASSWORD`), sau Tailscale hoặc Cloudflare Access.
- Ảnh chụp dashboard đưa vào slide/báo cáo: không chứa danh mục cá nhân thật.
