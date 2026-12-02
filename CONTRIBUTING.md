# Đóng góp vào VNStock

Bản đầy đủ: [docs/team/working-agreement.md](docs/team/working-agreement.md). Tóm tắt 10 quy tắc:

1. **Contract trước, code sau.** Dataset, metric, luật, topic, endpoint mới → sửa `contracts/` trong PR riêng, consumer approve.
2. **Không push thẳng `main`.** Branch `<type>/<module>-<mô-tả>`, PR theo template, squash merge.
3. **Commit theo Conventional Commits:** `feat(ingestion): …`, `contract(gold): …`, `fix(api): …`.
4. **`make check` xanh trước khi push** (ruff + validate contracts + pytest). CI chạy lại y hệt.
5. **Mỗi thư mục có owner** (`.github/CODEOWNERS`); owner review mọi thay đổi trong vùng của mình.
6. **Không commit** `.env`, dữ liệu, model, output notebook. Dữ liệu → DVC, model → MLflow.
7. **Docker theo role:** `make up-<role>`; service Python mới dùng `infra/docker/python-service.Dockerfile`.
8. **Config ở `configs/`, secret ở `.env`.** Không hard-code host, port, lịch, ngưỡng.
9. **Streamlit chỉ gọi API; API chỉ đọc kho serving; DA/DS đọc Parquet export** — không đi tắt qua tầng khác.
10. **Đổi kiến trúc → ADR** trong `docs/03-architecture/adr/`.

Bắt đầu: [docs/guide/onboarding.md](docs/guide/onboarding.md).
