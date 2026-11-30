# ADR-0007: uv workspace monorepo + Docker Compose profile theo role

- **Trạng thái:** accepted
- **Ngày:** 2026-11-30
- **Người đề xuất / duyệt:** data-engineering (lead) / cả team

## Bối cảnh
v1 có nhiều requirements.txt không khoá version, image `latest`, một file compose 18 service — mỗi thành viên phải chạy cả stack.

## Quyết định
Monorepo **uv workspace** (1 package/module, chung `uv.lock`), ruff + pytest + pre-commit, CI GitHub Actions. Compose tách `infra/compose/*.yml`, mỗi service gắn profile theo lớp; Makefile có preset theo role (`make up-da`, `up-ds`, …). Mọi image pin version.

## Phương án đã cân nhắc
| Phương án | Ưu | Nhược |
|---|---|---|
| uv workspace (chọn) | Nhanh, lock chung, cài từng package vào image | Team phải cài uv |
| Poetry / pip-tools | Quen thuộc | Chậm, workspace kém |
| Mỗi module repo riêng | Cô lập | Khó đồng bộ contract, 5–6 người quá ít để tách |

## Hệ quả
Một Dockerfile chung `python-service.Dockerfile` với build-arg PACKAGE; Spark và crawler có image riêng.
