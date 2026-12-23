# data/ — dữ liệu được version bằng DVC (không phải Git)

Git chỉ chứa file `*.dvc` (con trỏ); nội dung nằm ở **DVC remote dùng chung** của team.

```
data/
├── reference/   # bảng tham chiếu nhỏ, ít đổi (vd. sectors_dnse.csv từ v1)
├── samples/     # bản mẫu cố định của gold exports cho DA/DS làm notebook & train (tái lập được)
├── raw/dnse/    # CSV của crawler REST DNSE (make ml-crawl): instruments.csv, ohlc/1D, ohlc_index/1D
└── interim/     # bản kéo cho nguồn dnse_crawl: dnse_bars_1d_{stock,index}.parquet + đầu ra EDA (ml_eda_*)
```

## Remote: MinIO (profile `dvc`)

`.dvc/config` đã trỏ remote `team` tới `s3://vnstock-dvc` tại `http://localhost:9010`, tức là service `minio`
trong `infra/compose/ops.yml`.

**Máy chạy MinIO** (máy chủ prod cho cả team; hoặc laptop khi thử DVC một mình):

```bash
# .env: đặt MINIO_ROOT_PASSWORD (≥ 8 ký tự, chỉ chữ + số) — xem .env.example
make data-store        # bật MinIO + tạo bucket vnstock-dvc; console: http://localhost:9011
```

`make up-all` cũng bật MinIO. `make data-pull` và `make data-push` lấy key S3 từ `MINIO_ROOT_USER` và
`MINIO_ROOT_PASSWORD` trong `.env`. Máy chủ dùng chung đặt `MINIO_BIND=0.0.0.0`, chỉ mở sau firewall hoặc VPN.

**Laptop của thành viên:** không cần chạy MinIO. Mỗi máy trỏ remote tới máy chủ một lần; cấu hình nằm trong
`.dvc/config.local`, file này gitignored và đè lên `.dvc/config` cùng key trong `.env`:

```bash
uv run --with "dvc[s3]" dvc remote modify --local team endpointurl http://<ip-máy-chủ>:9010
uv run --with "dvc[s3]" dvc remote modify --local team access_key_id <key>
uv run --with "dvc[s3]" dvc remote modify --local team secret_access_key <secret>
```

Viết IP thật vào chỗ `<ip-máy-chủ>`, bỏ cả hai dấu `< >`; zsh đọc `<` thành chuyển hướng file.

Image chính thức `minio/minio` đã ngừng phát hành và không pull được nữa. Compose dùng `coollabsio/minio`, bản build
lại từ mã nguồn MinIO, và ghim tag. Muốn đổi tag thì mở PR.

Tuỳ chọn: thay bằng Google Drive (`dvc remote add -d -f team gdrive://<folder-id>`, chạy với `--with "dvc[gdrive]"`).

## Dùng hằng ngày

```bash
make data-pull                                     # lấy dữ liệu theo .dvc hiện tại
uv run --with dvc dvc add data/samples/bars_1d_2026q4.parquet
git add data/samples/bars_1d_2026q4.parquet.dvc data/samples/.gitignore
make data-push                                     # đẩy nội dung lên remote
git commit -m "data(samples): bars_1d 2026Q4 snapshot"
```

Quy tắc: tên file có khoảng thời gian; không sửa đè file đã dùng để train — tạo file mới; ghi `data_version`
(hash trong `.dvc`) vào MLflow run.
