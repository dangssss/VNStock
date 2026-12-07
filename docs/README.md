# VNStock — tài liệu

Tài liệu được chia theo **việc bạn đang cần làm**. Mỗi loại nội dung chỉ có một chỗ và không lặp lại ở chỗ khác.

| Loại | Đọc khi | Thư mục |
|---|---|---|
| **Guide** | học hệ thống, làm việc hằng ngày | [guide/](guide/) |
| **Runbook** | vận hành theo từng bước: demo, máy chủ, sự cố | [runbook/](runbook/) |
| **Log** | cần số đo, quan sát hoặc sự cố đã xảy ra (có ngày) | [log/](log/) |
| **Thiết kế** | vì sao và cái gì: bài toán, dữ liệu, kiến trúc, dashboard | [01](01-problem-framing/) · [02](02-data-layer/) · [03](03-architecture/) · [04](04-visualization-management/) |
| **Quy ước** | luật chung của team, vai trò và quyền sở hữu | [team/](team/) |

## Cần gì → đọc đâu

| Tình huống | Đọc |
|---|---|
| Ngày đầu vào team | [guide/onboarding](guide/onboarding.md) |
| Bật phần của mình trên laptop 8 GB | [guide/dev-roles](guide/dev-roles.md) |
| Lệnh `make` nào dùng khi nào | [guide/make-commands](guide/make-commands.md) |
| dev / staging / prod khác nhau thế nào, nhánh nào | [guide/environments](guide/environments.md) |
| Chuẩn bị và chạy buổi demo đồ án | [runbook/staging-demo](runbook/staging-demo.md) |
| Cho 3 người ngoài vào máy demo | [runbook/staging-access](runbook/staging-access.md) |
| Dựng hoặc cập nhật máy chủ prod | [runbook/prod](runbook/prod.md) |
| Bật DAG, đọc lưới Airflow, chạy lại run fail | [runbook/airflow](runbook/airflow.md) |
| Container chết, OOM, 403, Airflow không chạy… | [runbook/troubleshooting](runbook/troubleshooting.md) |
| RAM thực tế, tải đã đo, sự cố cũ | [log/](log/) |
| Đặt tên nhánh, commit, mở PR, quy tắc Docker/API | [team/working-agreement](team/working-agreement.md) |
| Ai owner module nào | [team/roles-and-ownership](team/roles-and-ownership.md) |
| Dataset, topic, metric | [contracts](../contracts/README.md) · [data-catalog](02-data-layer/data-catalog.md) |
| Vì sao chọn công nghệ X | [ADR](03-architecture/adr/) |
| Chi tiết một module | README trong `pipelines/<module>/`, `services/<svc>/` |

## Quy ước viết tài liệu

- Viết bằng tiếng Việt, thuật ngữ kỹ thuật giữ nguyên tiếng Anh (dataset, topic, contract…).
- **Guide** và **runbook** ghi *cách làm hiện tại*; khi cách làm đổi thì sửa tại chỗ. Runbook gồm các bước chạy được và
  kết quả mong đợi. Phần giải thích thiết kế thì link sang 03 hoặc ADR.
- **Log** chỉ thêm, không sửa. Mỗi mục là một file `log/YYYY-MM-DD-<chủ-đề>.md`. Guide và runbook chỉ dẫn con số kết luận
  rồi link về log.
- **Không lặp lại** thứ đã có trong `contracts/`: link tới contract hoặc tới [data-catalog](02-data-layer/data-catalog.md)
  (sinh tự động).
- Quyết định kiến trúc mới thì thêm ADR ở `03-architecture/adr/` (copy `0000-template.md`). Không sửa ADR cũ; tạo ADR mới
  "supersedes".
- Sơ đồ: nguồn `.excalidraw` và ảnh `.png` cùng tên trong `03-architecture/diagrams/`.
- Tài liệu yêu cầu gốc (PRD, TASKS) chỉ giữ ở máy lead: `docs/_private/` (đã gitignore).
