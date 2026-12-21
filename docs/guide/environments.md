# Môi trường dev / staging / prod

Có ba phiên bản làm việc (ADR-0012). Mỗi bản tách hẳn config, secret, dữ liệu và image, và cùng một tên được dùng ở mọi chỗ:
`VNSTOCK_ENV`, `configs/env/<env>.yaml`, tag image và Compose project.

| | dev | staging | prod |
|---|---|---|---|
| Dùng cho | từng thành viên code và chạy role | demo đồ án | máy chủ chung 24/7 |
| Code | `main` + nhánh feature | nhánh **`staging`** (worktree `../<repo>-staging`) | `main` (đóng băng bằng tag `vX.Y.Z`) |
| `VNSTOCK_ENV` · config | `dev` · `configs/env/dev.yaml` | `staging` · `staging.yaml` | `prod` · `prod.yaml` |
| Secret | `.env` | `.env` + `.env.staging` (đè lên) | `.env` của máy chủ |
| Compose project · lệnh | `vnstock` · `make up-<role>` | `vnstock-staging` · `make stg-*` | `vnstock` · `make up-all` |
| Image | `vnstock/*:dev` | `vnstock/*:staging` | `vnstock/*:prod` |
| Dữ liệu | dữ liệu thật của máy | snapshot `data/staging` + tick-replay | dữ liệu thật |
| Cách làm | [chạy theo role](dev-roles.md) | [runbook demo](../runbook/staging-demo.md) | [runbook prod](../runbook/prod.md) |

`configs/env/base.yaml` chứa giá trị chung. File của từng môi trường chỉ ghi phần khác base.

## Nhánh `staging`

- `staging` chỉ di chuyển bằng **fast-forward**, thông qua `make stg-release`. Không commit, không mở PR vào nó, không
  force push. GitHub bảo vệ nhánh này (cấm force push, cấm xoá, kể cả với admin).
- Mỗi lần release là một commit `release: staging = main@<sha>` có nội dung đúng bằng `origin/main` **trừ các thư mục chỉ
  dùng khi phát triển** (`STG_EXCLUDE`, mặc định `docs notebooks poc`), cha là staging cũ (lịch sử tuyến tính), SHA
  main ở trailer `Main-Commit:`. Tài liệu và runbook đọc trên `main`.
- Lỗi phát hiện lúc demo được sửa bằng một PR vào `main`, rồi chạy `make stg-release` lại.
- Chốt bản bảo vệ đồ án bằng tag: `make stg-release TAG=demo-YYYYMMDD`.
- Không có nhánh `prod`: prod chạy từ `main`.

## Worktree staging

Bản staging chạy trong thư mục riêng `../<repo>-staging`, nên thư mục dev không phải đổi nhánh:

```bash
make stg-release [TAG=demo-YYYYMMDD]   # (thư mục dev) staging = origin/main bỏ docs, notebooks, poc
make stg-worktree                       # (thư mục dev, 1 lần) tạo ../<repo>-staging
```

Worktree dùng chung `.env`, `.env.staging`, `data/staging` và `data/seed` với thư mục dev qua symlink, nên chỉ có một bản
secret và một bản snapshot.

Project `vnstock` và `vnstock-staging` dùng chung cổng host, nên không chạy cùng lúc. `make stg-*` tự dừng dev và
`make up-<role>` tự dừng staging.
