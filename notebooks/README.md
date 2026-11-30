# notebooks/ — khám phá & phân tích

```
notebooks/
├── da/   # Data Analysis: EDA, kiểm chứng metric, báo cáo
└── ds/   # Data Science: khám phá feature, thử model (code chính thức → pipelines/ml)
```

- Tên: `YYYYMMDD-<initials>-<chủ-đề>.ipynb`, ví dụ `20261202-son-breadth-by-sector.ipynb`.
- Output được `nbstripout` xoá khi commit (`make setup` đã cài). Kết quả cần giữ → xuất ảnh vào docs hoặc đưa thành dashboard.
- Đọc dữ liệu từ Parquet export / DVC, không đọc HDFS hay Mongo production:

  ```python
  import duckdb
  con = duckdb.connect()
  con.sql("select sector, avg(pct_change) from 'data/samples/bars_1d_*.parquet' group by 1 order by 2 desc").df()
  ```
- Logic dùng lại ≥ 2 lần → chuyển vào package (`pipelines/ml`, `libs/vnstock-common`) kèm test.
- Chạy: `uv run jupyter lab`.
