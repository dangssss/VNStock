# data/ — dữ liệu được version bằng DVC (không phải Git)

Git chỉ chứa file `*.dvc` (con trỏ); nội dung nằm ở **DVC remote dùng chung** của team.

```
data/
├── reference/   # bảng tham chiếu nhỏ, ít đổi (vd. sectors_dnse.csv từ v1)
└── samples/     # bản mẫu cố định của gold exports cho DA/DS làm notebook & train (tái lập được)
```

## Thiết lập remote (lead làm 1 lần)

Chọn **một**:

```bash
# A. Google Drive của team (miễn phí, đủ cho vài GB)
uv run --with "dvc[gdrive]" dvc remote add -d team gdrive://<folder-id>
uv run --with "dvc[gdrive]" dvc remote modify team gdrive_acknowledge_abuse true

# B. MinIO/S3 trên máy chủ prod
uv run --with "dvc[s3]" dvc remote add -d team s3://vnstock-dvc
uv run --with "dvc[s3]" dvc remote modify team endpointurl http://<team-server>:9000
```

Commit `.dvc/config` (không chứa secret). Credential để trong `.dvc/config.local` hoặc biến môi trường (gitignored).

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
