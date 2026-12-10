# Architecture Decision Records

Mỗi quyết định kiến trúc/công nghệ = 1 file. Không sửa ADR đã `accepted`; muốn đổi → ADR mới với trạng thái `supersedes ADR-XXXX`.

| ADR | Quyết định |
|---|---|
| [0001](0001-lambda-architecture.md) | Giữ kiến trúc Lambda (batch + speed + serving) |
| [0002](0002-delta-lake-on-hdfs.md) | Delta Lake trên HDFS, tổ chức bronze/silver/gold |
| [0003](0003-contract-first.md) | Contract-first: hợp đồng dữ liệu YAML trong repo |
| [0004](0004-airflow-orchestration.md) | Apache Airflow 3 thay scheduler tự viết |
| [0005](0005-spark-structured-streaming.md) | Spark Structured Streaming cho speed layer |
| [0006](0006-single-mongodb.md) | Một MongoDB, ba database (serving_rt, serving_batch, app) |
| [0007](0007-uv-monorepo-compose-profiles.md) | uv workspace monorepo + Docker Compose profile theo role |
| [0008](0008-dvc-mlflow.md) | DVC remote dùng chung + MLflow Model Registry |
| [0009](0009-no-full-text-news.md) | Không lưu toàn văn bài viết DNSE Senses |
| [0010](0010-alert-engine-python-service.md) | Engine cảnh báo là service Python (sửa hệ quả ADR-0005) |
| [0011](0011-role-presets-demo-staging.md) | Preset theo role cho VM 8 GB, demo/staging là project riêng, MLflow SQLite + champion qua PR (bổ sung ADR-0007, ADR-0008) |
| [0012](0012-environments-dev-staging-prod.md) | Ba môi trường dev / staging / prod, nhánh `staging` fast-forward từ `main` (đổi tên ADR-0011: demo → staging) |
| [0013](0013-ml-block-mlops-lifecycle.md) | *(proposed)* Dựng lại khối ML theo vòng đời MLOps: feature store offline, validation gate, champion–challenger, monitoring |

Mẫu: [0000-template.md](0000-template.md)
