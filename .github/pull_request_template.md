## Mục đích
<!-- 1–3 câu: vấn đề gì, giải quyết thế nào. Link issue: Closes #… -->

## Loại thay đổi
- [ ] feat — tính năng / module mới
- [ ] fix — sửa lỗi
- [ ] contract — đổi `contracts/` (schema, metric, rule, topic, OpenAPI)
- [ ] data — dataset DVC / model mới
- [ ] infra — Docker, compose, CI
- [ ] docs / refactor / test

## Phạm vi (layer · module)
<!-- ví dụ: ingestion · producer_dnse -->

## Checklist
- [ ] `make check` pass ở máy (lint + contracts + test)
- [ ] Code chỉ đọc/ghi dataset/topic **đã khai báo** trong `contracts/`
- [ ] Không có secret, dữ liệu thô, output notebook trong diff
- [ ] Đã cập nhật docs liên quan (README module / `docs/` / ADR nếu đổi kiến trúc)

### Nếu đổi contract
- [ ] Đã bump `metadata.version` đúng SemVer (MAJOR nếu không tương thích)
- [ ] Đã tag review của mọi role trong `metadata.consumers`
- [ ] Breaking: đã có kế hoạch chạy song song (topic `.v<N+1>` / `/api/v2`) — ghi ở dưới

### Nếu đổi model / dataset
- [ ] `make data-push` xong (remote MinIO), file `.dvc` trong PR
- [ ] Link MLflow run + metric so với `@champion` hiện tại

## Cách kiểm tra
<!-- lệnh đã chạy, ảnh chụp dashboard, log… -->
