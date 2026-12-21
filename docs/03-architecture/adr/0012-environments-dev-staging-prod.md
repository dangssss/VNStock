# ADR-0012: Ba môi trường dev / staging / prod, nhánh `staging` fast-forward từ `main`

- **Trạng thái:** accepted (đổi tên trong ADR-0011: `demo` → `staging`, `team` → `prod`)
- **Ngày:** 2026-12-02
- **Người đề xuất / duyệt:** data-engineering (lead) / cả team

## Bối cảnh
- Tên môi trường không thống nhất: config có `dev`/`team`, project và lệnh có `demo`, `.env.demo`, `VNSTOCK_DEMO`.
- Bản demo đồ án phải đứng yên (đúng code đã chốt) trong khi `main` vẫn nhận PR hằng ngày.
- Mọi môi trường build cùng tên image `vnstock/*:dev`: build ở bản này đè image của bản kia.
- `main` cần gọn cho cả team; lịch sử migration v1 → v2 không còn cần hằng ngày (đã ở tag `v1.0-migration`).

## Quyết định
1. **Ba môi trường**, cùng một tên ở mọi chỗ (`VNSTOCK_ENV`, `configs/env/<env>.yaml`, tag image
   `VNSTOCK_IMAGE_TAG`, Compose project):
   - `dev`: laptop thành viên, `.env`, project `vnstock`, `make up-<role>`.
   - `staging`: demo đồ án, `.env` + `.env.staging`, project `vnstock-staging`, `make stg-*`.
   - `prod`: máy chủ chung, `.env` của máy chủ, project `vnstock`, `make up-all`.
2. **Nhánh:** `main` (trunk, GitHub Flow như cũ) và `staging`. `staging` chỉ được *fast-forward* tới `origin/main`
   bằng `make stg-release`; không commit, không PR, không force push. Chốt bản bảo vệ thì gắn tag `demo-YYYYMMDD`.
   *Sửa đổi 21/12/2026:* staging không chứa thư mục chỉ dùng khi phát triển (`STG_EXCLUDE` = `docs notebooks poc`).
   `stg-release` tạo một **commit release** có cây = cây của `origin/main` trừ các thư mục đó, cha duy nhất là
   `origin/staging` (nhánh bắt buộc lịch sử tuyến tính), nên push vẫn là fast-forward. SHA main ghi ở trailer
   `Main-Commit:`. Không ai commit tay vào staging; cây không đổi thì lệnh không tạo commit mới.
   Không có nhánh `prod`: prod chạy từ `main`, đóng băng bằng tag `vX.Y.Z`.
3. **Worktree:** bản staging chạy trong `git worktree` `../<repo>-staging` (`make stg-worktree`), dùng chung
   `.env*` và `data/{staging,seed}` với thư mục dev qua symlink. Dev và staging có code riêng, dùng chung một bản secret
   và snapshot.
4. Replay tick chỉ chạy khi `VNSTOCK_ENV=staging` (thay cho cờ `VNSTOCK_DEMO`).

## Phương án đã cân nhắc
| Phương án | Ưu | Nhược |
|---|---|---|
| main + staging (fast-forward) + worktree (chọn) | Bản demo đứng yên, không lệch code với main, dev không bị gián đoạn | Thêm một thư mục, phải `stg-release` khi muốn cập nhật |
| main + staging + prod | Đúng mô hình promotion 3 tầng | Chưa có máy chủ prod chạy thật; thêm một nhánh phải giữ đồng bộ |
| Chỉ main, demo bằng `git checkout` tag | Ít nhánh | Phải đổi nhánh ở thư mục đang code; image dev/demo đè nhau |
| Nhánh `staging` nhận commit riêng | Sửa nhanh lúc demo | Lệch khỏi main, merge ngược khó, demo chạy code chưa review |

## Hệ quả
- Đổi tên: `.env.demo` → `.env.staging`, `make demo-*` → `make stg-*`, `configs/env/team.yaml` → `prod.yaml`,
  `infra/compose/demo.yml` → `staging.yml`, `vnstock_batch.demo` → `vnstock_batch.staging`. Volume project
  `vnstock-demo` cũ không dùng nữa; `make stg-init` tạo lại dữ liệu staging (~2 phút).
- Từ 21/12/2026, worktree staging không có `docs/`, `notebooks/`, `poc/` (−27 MB, −133 file): đọc runbook trên `main`
  (GitHub hoặc thư mục dev). Tag `demo-*` gắn lên commit release.
- Quy ước chi tiết: [guide môi trường](../../guide/environments.md) và [runbook demo](../../runbook/staging-demo.md).
