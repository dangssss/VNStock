# Onboarding — ngày đầu tiên

## 1. Cài đặt (mọi role)

1. Docker Desktop (≥ 8 GB RAM cho Docker), Git, [uv](https://docs.astral.sh/uv/) ≥ 0.13, `make`.
2. Clone và cài:

   ```bash
   git clone https://github.com/sonkd/VNStock.git && cd VNStock
   make setup          # Python 3.12 + workspace + pre-commit + nbstripout, tạo .env từ .env.example
   ```
3. Điền `.env`: đổi mọi `change-me`; DE xin DNSE API key riêng (Light Speed); webhook Slack lấy từ lead (không gửi qua chat công khai).
4. Kiểm: `make check` phải xanh.

## 2. Chạy phần của mình

| Role | Lệnh | Mở |
|---|---|---|
| DE-ingest | `make up-de-ingest && make topics` | HDFS `HDFS_UI_PORT` · `make mem` |
| DE-lake | `make up-de-lake && make topics` · job: `make spark-job J=…` (Spark local) | HDFS `HDFS_UI_PORT` |
| DE (DAG) | `make up-de-airflow` | Airflow :8088 (`make airflow-password`) |
| DE-speed | `make up-de-speed && make topics` | API http://localhost:8000/docs · App :8501 |
| DA | `make data-pull && make up-da && make seed-da` (dashboard: `make up-da-kibana`) | App :8501 · Kibana :5601 · `uv run jupyter lab` |
| DS | `make up-ds` · `make data-pull` | MLflow http://localhost:5000 · `uv run jupyter lab` |

Mỗi `make up-<role>` dừng service vnstock ngoài role đó (VM Docker 8 GB). RAM từng preset: [quy ước làm việc §2](working-agreement.md#2-docker).
Môi trường dev / staging / prod và nhánh: [quy ước làm việc §1](working-agreement.md#1-version-control-git--dvc--mlflow). Demo đồ án (1 server, 3 thiết bị): [staging](staging.md).

## 3. Đọc theo thứ tự

1. [docs/01-problem-framing](../01-problem-framing/) — mục tiêu và chỉ số thành công.
2. [docs/03-architecture](../03-architecture/) — HLD v2 và ADR.
3. [contracts/README.md](../../contracts/README.md) + [data-catalog](../02-data-layer/data-catalog.md).
4. [working-agreement.md](working-agreement.md) — đặc biệt §1 (Git) và §3 (API/contract).
5. README của module mình phụ trách (`pipelines/<module>/README.md`, `services/<svc>/`).

## 4. PR đầu tiên

Nhận 1 issue *Task* của module mình → branch `<type>/<module>-<mô-tả>` → code + test → `make check` →
mở PR (template) → nhờ owner/backup review.
