# VNStock — tài liệu

| # | Thư mục | Trả lời câu hỏi | Owner chính |
|---|---|---|---|
| 01 | [problem-framing](01-problem-framing/) | Giải bài toán gì, cho ai, thế nào là thành công? | Cả team (lead) |
| 02 | [data-layer](02-data-layer/) | Dữ liệu nằm ở đâu, tầng nào, ai sở hữu, giữ bao lâu, chất lượng ra sao? | Data Engineering |
| 03 | [architecture](03-architecture/) | Hệ thống gồm những thành phần nào, vì sao chọn công nghệ đó (ADR)? | Data Engineering |
| 04 | [visualization-management](04-visualization-management/) | Dashboard nào, cho ai, metric nào, ai duy trì, chuẩn trình bày? | Data Analysis |
| — | [team](team/) | Ai làm gì, làm việc với nhau theo quy ước nào (Git, Docker, API, data)? | Lead |

## Quy ước viết tài liệu

- Viết bằng tiếng Việt, thuật ngữ kỹ thuật giữ nguyên tiếng Anh (dataset, topic, contract…).
- **Không lặp lại** thứ đã có trong `contracts/` — link tới contract hoặc tới [data-catalog](02-data-layer/data-catalog.md) (sinh tự động).
- Quyết định kiến trúc mới → thêm ADR ở `03-architecture/adr/` (copy `0000-template.md`), không sửa ADR cũ mà tạo ADR mới “supersedes”.
- Sơ đồ: nguồn `.excalidraw` + ảnh `.png` cùng tên trong `03-architecture/diagrams/`.
- Tài liệu yêu cầu gốc (PRD, TASKS) chỉ giữ ở máy lead: `docs/_private/` (đã gitignore).
