# 2026-12-23 — Kéo lại bản nến DNSE cho nguồn `dnse_crawl` (bản 10/12 bị mất)

**Loại:** số đo · **Máy:** MacBook (dev), DNSE OpenAPI · **Lệnh:** `make ml-crawl` (crawler REST của v1 trong
`poc/vnstock-data-stack-1.0.0/dnse_crawl` + `python -m vnstock_ml.data.crawl_export`)

## Bối cảnh

Notebook EDA 01–06, train dev và job `ml-train` đọc `data/interim/dnse_bars_1d_{stock,index}.parquet` (nguồn
`dnse_crawl`, `configs/env/dev.yaml`). Bản kéo ngày 10/12/2026 ([log EDA](2026-12-11-ml-eda.md)) chỉ nằm trên laptop DS,
chưa bao giờ vào DVC, và đã bị xoá khi dọn máy. Không khôi phục được: API trả giá **đã điều chỉnh tại thời điểm gọi**, nên
kéo lại sẽ ra một bản khác.

## Đã làm

- Crawl: `index-history` (5 chỉ số) rồi `ohlc --all --resolution 1D --from 2012-03-01` (1.516 mã 3 ký tự), 15:19 → 15:32,
  khoảng 13 phút. 4 lần HTTP 500 được crawler tự thử lại. 1 mã bị từ chối: `HNX` (tên chỉ số lẫn trong danh mục, `invalid
  symbol`).
- Export: chỉ giữ mã nhóm `ST`, sàn lấy từ `marketId` (STO → HOSE, STX → HNX, UPX → UPCoM), giữ nguyên hai nến cùng ngày do
  đổi giờ đóng dấu (notebook 01 khử trùng).
- Đưa vào DVC (remote MinIO): `dnse_bars_1d_stock.parquet`, `dnse_bars_1d_index.parquet`, `data/raw/dnse/instruments.csv`.

## Số đo

| | Bản 10/12 (log EDA) | Bản 23/12 |
|---|---|---|
| Nến cổ phiếu | 3.520.509 | 3.528.178 |
| Mã | 1.513 | 1.513 (HOSE 412, HNX 299, UPCoM 802) |
| Khoảng ngày | 19/03/2012 → 10/12/2026 | 19/03/2012 → 23/12/2026 |
| Giờ nến | 07:00 / 09:00 | 07:00: 2.251.722 · 09:00: 1.276.456 |
| Chỉ số | VNINDEX từ 28/07/2000 | VNINDEX 6.391 nến từ 28/07/2000; VN30, HNX, HNX30, UPCOM từ 11/05/2020 |
| `data_version` (SHA-256 file cổ phiếu) | `sha256:f1b50df1…87250066` | `sha256:d4f818b7…82c9d579` |

Notebook 01 chạy được hai cell đầu trên bản mới (mỗi mã một sàn: đúng).

## Hệ quả

- `data_version` đổi: run MLflow và số liệu trong các log từ 11/12 đến 22/12 gắn với bản 10/12, **không tái lập đúng từng
  số** trên bản này (giá điều chỉnh của mã có GDKHQ sau 10/12 khác, thêm 9 phiên). Chạy lại notebook sẽ ghi đè hình ở
  `docs/log/2026-12-11-ml-eda/`: không commit các hình đó trừ khi viết log mới.
- Từ nay bản kéo nằm trên DVC: `make data-pull`. Kéo bản mới hơn thì `make ml-crawl`, `dvc add` lại và ghi log mới.
