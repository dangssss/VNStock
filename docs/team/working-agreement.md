# Working agreement — quy ước làm việc

Áp dụng cho mọi thành viên. Đổi quy ước = PR sửa file này, cần ≥ 3 approve.

---

## 1. Version control (Git + DVC + MLflow)

**Cái gì version ở đâu**

| Thứ | Công cụ | Không bao giờ |
|---|---|---|
| Code, contract, config, docs, DAG | **Git** (GitHub `sonkd/VNStock`) | commit `.env`, dữ liệu, model, output notebook |
| Dataset huấn luyện, bản mẫu, file tham chiếu | **DVC** (remote chung) | đẩy file > 1 MB vào Git |
| Model, metric, tham số thí nghiệm | **MLflow** (tracking + registry) | lưu `.pkl` trong repo |
| Image Docker | tag theo version / `:dev` local | dùng `:latest` |

**Branch — GitHub Flow**

- `main` luôn chạy được, được bảo vệ: cấm push thẳng, cần PR + CI xanh + ≥ 1 approve (CODEOWNERS của vùng bị sửa).
- Branch ngắn hạn (≤ 3 ngày) từ `main`: `<type>/<module>-<mô-tả-ngắn>`
  - `feat/ingestion-producer-dnse`, `fix/api-health-timeout`, `contract/gold-bars-1d-add-value`,
    `data/ml-train-2026q4`, `docs/adr-0009-…`, `infra/spark-4.2`, `chore/…`
- Rebase lên `main` trước khi xin review; merge bằng **squash merge** (1 PR = 1 commit trên `main`).
- Lịch sử chỉ đọc: tag `v0.1-poc` (PoC v1, branch `archive/v1-poc`), tag `v1.0-migration` (bản đồ migrate v1 → v2).

**Môi trường & nhánh** (ADR-0012) — 3 phiên bản làm việc, mỗi bản tách hẳn config, secret, dữ liệu, image:

| | dev | staging | prod |
|---|---|---|---|
| Dùng cho | từng thành viên code + chạy role | demo đồ án theo [runbook](staging.md) | máy chủ chung 24/7 |
| Code | `main` + nhánh feature | nhánh **`staging`** (worktree `../<repo>-staging`) | `main` |
| `VNSTOCK_ENV` · config | `dev` · `configs/env/dev.yaml` | `staging` · `staging.yaml` | `prod` · `prod.yaml` |
| Secret | `.env` | `.env` + `.env.staging` (đè) | `.env` của máy chủ |
| Compose project · lệnh | `vnstock` · `make up-<role>` | `vnstock-staging` · `make stg-*` | `vnstock` · `make up-all` |
| Image | `vnstock/*:dev` | `vnstock/*:staging` | `vnstock/*:prod` (`VNSTOCK_IMAGE_TAG`) |
| Dữ liệu | dữ liệu thật của máy | snapshot `data/staging` + tick-replay | dữ liệu thật |

- `staging` **không nhận commit/PR trực tiếp**: chỉ fast-forward tới `main` đã qua CI bằng `make stg-release`
  (không force push; tag `demo-YYYYMMDD` khi chốt bản bảo vệ đồ án). Sửa lỗi phát hiện lúc demo = PR vào `main` → release lại.
- Không có nhánh `prod`: prod chạy từ `main`; khi cần đóng băng, dùng tag `vMAJOR.MINOR.PATCH`.

**Commit — Conventional Commits**

```
<type>(<scope>): <mô tả mệnh lệnh, ≤ 72 ký tự>

feat(ingestion): port DNSE websocket producer with contract validation
fix(speed): watermark tick late events by 30s
contract(gold): add value_vnd to bars_1d (minor 1.1.0)
```
`type` ∈ feat, fix, contract, data, infra, docs, test, refactor, chore · `scope` = tên module/thư mục.

**Pull request**

- Dùng template; PR ≤ ~400 dòng thay đổi (không tính file sinh tự động). Lớn hơn → tách.
- Reviewer phản hồi trong **1 ngày làm việc**; tác giả không tự merge khi chưa đủ approve.
- PR đổi `contracts/` phải có approve của **mọi role trong `metadata.consumers`**.
- PR đổi `@champion` model: kèm link MLflow run, metric so với champion cũ, model card ngắn.

**Release**: cuối mỗi sprint lead tag `vMAJOR.MINOR.PATCH` trên `main` + ghi chú release (GitHub Release).

---

## 2. Docker

- **Không** chạy `docker compose up` trần. Dùng preset theo role. Mục tiêu: VM Docker 8 GB, chạy song song được với
  một project khác. `make up-<role>` **dừng các service vnstock ngoài role** rồi bật role đó. Muốn cộng thêm profile:
  `make up PROFILES="…"`. Xem RAM: `make mem`.

  | Lệnh | Role | Bật | RAM đo (1/12/2026) |
  |---|---|---|---|
  | `make up-da` | DA | Mongo, API, Streamlit | ~0,6 GB |
  | `make up-da-kibana` | DA làm dashboard | + Kafka, ES (heap 512 MB), Kibana, es-sink | ~2,4 GB, đỉnh 2,65 GB¹ |
  | `make up-ds` | DS | MLflow (SQLite) | ~0,4 GB |
  | `make up-de-ingest` | DE ingestion | Kafka, Mongo, HDFS, producer, rest-ingest, crawler, hdfs-sink, news-processor | ~2,3 GB, đỉnh 2,5 GB² |
  | `make up-de-lake` / `make load-mode` | DE batch, nạp dữ liệu lớn | Kafka, Mongo, HDFS, hdfs-sink, news-processor | ~1,4 GB (+2 GB khi chạy job Spark) |
  | `make up-de-airflow` | DE kiểm DAG | Mongo, HDFS, Airflow, Postgres | ~2,5 GB (ước; +2 GB/task) |
  | `make up-de-speed` | DE realtime | Kafka, Mongo, HDFS, Spark streaming (local), alert-engine, notifier, API, Streamlit | ~1,9 GB |
  | `make up-all` | **chỉ prod** (máy chủ chung ≥ 12 GB) | toàn bộ + Spark standalone (profile `spark-cluster`) | ~9 GB |

  ¹ 10 phút, 3 người xem song song (~28k truy vấn aggregation trên 475k tick): ES chạm limit 1 GB (đỉnh 1022 MB),
  Kibana 822 MB, Kafka 641 MB — không restart. Thêm người xem hoặc index lớn hơn → `ES_MEM_LIMIT=1536m`.
  ² 10 phút ngoài giờ: rest-ingest snapshot, crawler trọn một vòng (151 bài), hdfs-sink ghi bars 50k/lô — không
  restart. Đỉnh từng service: Kafka 590, crawler 429, hdfs-sink 382, news-processor 380, namenode 370 MB.
  Trong giờ giao dịch producer nhận thêm tick realtime (dưới 100 MB).

- Laptop chạy **Spark local mode** (`SPARK_MASTER=local[2]`) ngay trong container job/streaming: không có master
  và worker (~1,2 GB). Job Spark chạy trong container `--memory 2g` (`JOB_MEM`), heap 1 GB (`JOB_DRIVER_MEM`).
  Ví dụ: `bars` toàn bộ lịch sử (3,5 triệu nến) mất 161 giây. Prod đặt `SPARK_MASTER=spark://spark-master:7077`
  (xem `.env.example`).
- Dữ liệu cho role không tự chạy pipeline:
  - **DA:** máy chủ prod chạy `make mongo-dump` → `data/seed/{serving_batch,app}.archive.gz`, rồi `dvc add` và
    `make data-push`. DA chạy `make data-pull && make up-da && make seed-da`.
  - **DS:** dùng Parquet export của gold qua DVC.
- Mọi service có giới hạn RAM (`make check-compose`, CI kiểm). Khi VM hết RAM, OOM chỉ kill đúng service gây ra,
  không kill ES hay Kafka.

- Mọi cổng bind `127.0.0.1`. Ra ngoài máy chỉ qua staging (`make stg-tailscale` hoặc `make stg-tunnel`; secret riêng
  `.env.staging`) — xem [staging](staging.md). Không mở cổng ra Internet.
- Image dự án: `vnstock/<package>:dev` build từ `infra/docker/*.Dockerfile`. Service Python mới **dùng lại**
  `python-service.Dockerfile` với `PACKAGE=<tên>` — không viết Dockerfile riêng trừ khi cần hệ thống khác (Java, Chromium).
- Image bên thứ ba: pin version trong `.env.example`; nâng version = PR riêng (`infra/…`) có ghi chú kiểm thử.
- Service mới phải có: profile, `restart`, healthcheck (nếu phục vụ người khác), giới hạn RAM (`deploy.resources.limits.memory`).
- Secret chỉ qua `.env` (mỗi người một bản, không chia sẻ qua chat). DNSE key: mỗi DE dùng key riêng.
- Volume là dữ liệu cá nhân của máy; dữ liệu chung đi qua máy chủ prod hoặc DVC.

---

## 3. API & giao tiếp giữa các module

**Nguyên tắc: contract trước, code sau.** Mọi giao tiếp giữa các role đi qua một trong bốn kênh, đều có contract:

| Kênh | Dùng khi | Contract | Ai đổi |
|---|---|---|---|
| Kafka topic | Luồng sự kiện realtime giữa service | `contracts/topics.yaml` + dataset | DE (owner), consumer review |
| Bảng Delta / Parquet export | Dữ liệu lịch sử, batch, feature | `contracts/datasets/*` | owner trong metadata |
| REST API `/api/v1` | UI/role khác cần truy vấn | `contracts/api/openapi.yaml` | DE-3, DA review |
| Mongo `app.*` | Trạng thái người dùng (watchlist, luật) | schema trong OpenAPI | chỉ API được ghi |

**Kafka**
- Topic chỉ tạo bằng `make topics` (Kafka tắt auto-create). Topic name có version: `<domain>.<entity>.v<N>`.
- Key = khoá phân vùng ghi trong contract (thường `symbol`). Value = JSON UTF-8, field theo dataset contract.
- Producer **validate** bản ghi bằng `vnstock_common.contracts.record_errors`; lỗi → `ops.deadletter.v1` kèm `error`.
- Consumer commit offset **sau khi** ghi xong; ghi idempotent theo `primary_key`.
- Đổi không tương thích → topic `.v<N+1>`, chạy song song ≥ 2 tuần, consumer chuyển xong mới tắt bản cũ.

**REST API**
- Base `/api/v1`, header `X-API-Key`, JSON `snake_case`, thời gian ISO-8601 UTC, tiền VND số nguyên.
- Lỗi: `{"detail": "...", "code": "..."}` với 4xx/5xx đúng nghĩa; phân trang `limit` (≤ 500).
- Thêm endpoint/field tuỳ chọn → minor, cùng v1. Breaking → `/api/v2`, v1 giữ ≥ 2 sprint, header `Deprecation`.
- Test `test_paths_are_declared_in_contract` chặn endpoint chưa khai báo trong OpenAPI.
- Streamlit **chỉ** gọi API; không đọc Mongo/ES trực tiếp.

**Config**: tham số chạy trong `configs/env/*.yaml`; không hard-code host/port/lịch trong code.

---

## 4. Quy ước theo role

### Data Engineer
- Mọi pipeline: idempotent, chạy lại được (backfill theo `trade_date`), log JSON 1 dòng/sự kiện.
- Ghi lake bằng Delta (`MERGE` theo `primary_key` cho silver/gold); DQ `run_on: write` trước khi publish gold.
- Thêm dataset = contract + producer + test + dòng trong catalog (`make catalog`).
- Definition of Done: test đơn vị + chạy được bằng `make up-<role>` + dashboard ops thấy được service.

### Data Analyst
- Metric định nghĩa **một lần** trong `contracts/metrics/`; dashboard/API dùng tên metric, không tự tính.
- Phân tích trong `notebooks/da/` đọc Parquet export bằng DuckDB; kết luận quan trọng → docs hoặc dashboard, không để chết trong notebook.
- Mỗi dashboard có spec trong `dashboard-catalog.md` trước khi làm; tuân chuẩn màu/số ở `docs/04-*`.
- Definition of Done: spec + metric contract + trang chạy với dữ liệu rỗng và ngoài giờ + review của người yêu cầu.

### Data Scientist
- Dữ liệu huấn luyện cố định bằng DVC (`dvc add` + `make data-push`), ghi hash dataset vào MLflow run (tag `data_version`).
- Đánh giá **walk-forward theo thời gian** (không shuffle), so với baseline naive; log tham số, metric, artifact lên MLflow.
- Code train/predict trong `pipelines/ml` (test được); notebook chỉ để khám phá.
- Model lên production = PR đổi alias `@champion` (model card: dữ liệu, metric, giới hạn, ngày train).
- Definition of Done: run MLflow tái lập được từ commit + `data_version`, prediction ghi đúng `gold.price_predictions`.

### Notebook (mọi role)
- Tên: `YYYYMMDD-<initials>-<chủ-đề>.ipynb` trong `notebooks/<role>/`. Output bị `nbstripout` xoá khi commit.
- Không chứa secret, không đọc `.env` trực tiếp — dùng `load_settings()`.

---

## 5. Nhịp làm việc

- Sprint 1 tuần, planning thứ Hai, demo + retro thứ Sáu (demo bằng nhánh `staging`: `make stg-up` + `make stg-tailscale`, xem [staging](staging.md)).
- Standup async trên Slack `#vnstock-dev` trước 9:00: hôm qua / hôm nay / vướng gì.
- Kênh: `#vnstock-dev` (thảo luận), `#stock-ops` (cảnh báo tự động, sự cố), `#stock-alerts` (sản phẩm).
- Sự cố trong giờ giao dịch (S1): owner module xử lý, backup thay nếu owner vắng > 30 phút; ghi postmortem ngắn trong issue.
