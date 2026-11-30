# ADR-0003: Contract-first: hợp đồng dữ liệu YAML trong repo

- **Trạng thái:** accepted
- **Ngày:** 2026-11-30
- **Người đề xuất / duyệt:** data-engineering (lead) / cả team

## Bối cảnh
5–6 người làm song song nhiều module; v1 để schema topic, metric, luật cảnh báo rải trong code → sửa một chỗ làm vỡ chỗ khác mà không ai biết.

## Quyết định
Mọi dataset, metric, luật chất lượng, luật cảnh báo, Kafka topic và REST API được khai báo trong `contracts/` (YAML/OpenAPI), kiểm bằng JSON Schema + kiểm tham chiếu chéo trong CI (`vnstock-contracts validate`). Code chỉ được đọc/ghi thứ đã khai báo; đổi contract cần consumer review (CODEOWNERS).

## Phương án đã cân nhắc
| Phương án | Ưu | Nhược |
|---|---|---|
| YAML trong repo + validator (chọn) | Không thêm hạ tầng, review được bằng PR, sinh catalog tự động | Phải tự viết validator (đã có trong libs/vnstock-common) |
| Schema Registry (Confluent/Apicurio) | Kiểm ở runtime, chuẩn ngành | Thêm service ~300 MB RAM; không phủ metric/rule |
| DataHub/OpenMetadata | Catalog đầy đủ, lineage UI | Quá nặng cho laptop 8 GB |

## Hệ quả
Có thể bổ sung Schema Registry sau (P2) bằng cách sinh schema từ contract. Mọi người phải học format contract (contracts/README.md).
